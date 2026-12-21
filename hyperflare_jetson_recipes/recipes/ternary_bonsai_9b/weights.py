# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Load Ternary Bonsai 2 4B/9B weights: PTQ1_0 or PQ2_0 trunk + Q2/Q4 GPTQ ViT + Q4_0 DFlash2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

from ignition.preparation.persistent import active_core_storage, persistent_copy

from hyperflare_jetson_recipes.components.pq2_q8_linear import (
    quantize_q4_0_from_dense_persistent,
    quantize_q4_0_from_q8_0_persistent,
    repack_pq2_0_persistent,
)
from hyperflare_jetson_recipes.gguf_reader import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_PQ2_0,
    GGML_TYPE_PTQ1_0,
    GGML_TYPE_Q8_0,
    GGUFReader,
)
from .config import Bonsai9BConfig
from .vision import Bonsai9BVisionWeights, load_vision_weights_q2q4_gptq


@dataclass
class PTQ1Weight:
    name: str
    data: torch.Tensor     # persistent uint8 [N * (K // 128) * 28]
    out_features: int
    in_features: int
    hadamard: bool = False
    gdn_v_grouped: bool = False


@dataclass
class PQ2Weight:
    name: str
    qs: torch.Tensor       # persistent int32 [N * (K // 128) * 8]
    scales: torch.Tensor   # persistent float16 [N * (K // 128)]
    out_features: int
    in_features: int
    hadamard: bool = False
    gdn_v_grouped: bool = False


TrunkWeight = PQ2Weight | PTQ1Weight


@dataclass
class Q4Weight:
    name: str
    qs: torch.Tensor       # persistent int32 [N * (K // 32) * 4]
    scales: torch.Tensor   # persistent float16 [N * (K // 32)]
    out_features: int
    in_features: int


@dataclass
class Q8G128Weight:
    name: str
    qs: torch.Tensor       # persistent int8 [N, K]
    scales: torch.Tensor   # persistent float16 [N, K // 128]
    out_features: int
    in_features: int


@dataclass
class Bonsai9BLayerWeights:
    index: int
    kind: str  # "linear_attention" or "full_attention"
    attn_norm: torch.Tensor          # F32 [hidden]
    post_attn_norm: torch.Tensor     # F32 [hidden]
    ffn_up_gate: TrunkWeight         # row-interleaved [2*intermediate, hidden]
    ffn_down: TrunkWeight            # [hidden, intermediate]
    # Full attention
    attn_qkv_packed: TrunkWeight | None = None
    attn_output: TrunkWeight | None = None
    attn_q_norm: torch.Tensor | None = None
    attn_k_norm: torch.Tensor | None = None
    # Linear attention (GDN)
    attn_qkvz_packed: TrunkWeight | None = None
    ssm_out: TrunkWeight | None = None
    ssm_alpha_beta: Q8G128Weight | None = None  # Q8_G128 [2*Hv, hidden]
    ssm_a: torch.Tensor | None = None           # F32 [Hv]
    ssm_dt_bias: torch.Tensor | None = None     # F32 [Hv]
    ssm_conv1d: torch.Tensor | None = None      # F32 [conv_channels, 4]
    ssm_norm: torch.Tensor | None = None        # F32 [128]


@dataclass
class DFlashLayerWeights:
    index: int
    attn_norm: torch.Tensor          # F32 [hidden]
    attn_conv_proj: Q4Weight         # [4*(hidden//16), hidden]
    attn_conv_base: torch.Tensor     # BF16 [2, 2, hidden]
    attn_qkv_packed: Q4Weight        # [(Hq+2*Hkv)*128, hidden]
    attn_q_norm: torch.Tensor        # F32 [128]
    attn_k_norm: torch.Tensor        # F32 [128]
    attn_output: Q4Weight            # [hidden, Hq*128]
    ffn_norm: torch.Tensor           # F32 [hidden]
    ffn_conv_proj: Q4Weight          # [4*(hidden//16), hidden]
    ffn_conv_base: torch.Tensor      # BF16 [2, 2, hidden]
    ffn_up_gate: Q4Weight            # row-interleaved [2*intermediate, hidden]
    ffn_down: Q4Weight               # [hidden, intermediate]


@dataclass
class Bonsai9BDFlashWeights:
    fc: Q4Weight                         # [hidden, num_taps*hidden]
    enc_output_norm: torch.Tensor        # F32 [hidden]
    output_norm: torch.Tensor            # F32 [hidden]
    context_kv_packed: Q4Weight          # [num_layers * 2 * (Hkv*128), hidden]
    context_k_norms: torch.Tensor        # F32 [num_layers, 128]
    layers: tuple[DFlashLayerWeights, ...]
    selector_hidden: Q4Weight            # [selector_rank, hidden]
    selector_predecessor: Q4Weight       # [vocab, selector_rank]
    selector_successor: Q4Weight         # [vocab, selector_rank]
    allocated_bytes: int


@dataclass
class Bonsai9BWeights:
    config: Bonsai9BConfig
    token_embd: TrunkWeight
    token_embd_inverse_hadamard: bool
    output_norm: torch.Tensor
    output_head: TrunkWeight
    hadamard_signs: dict[int, torch.Tensor]
    layers: tuple[Bonsai9BLayerWeights, ...]
    allocated_bytes: int
    vision: Bonsai9BVisionWeights | None = None
    dflash: Bonsai9BDFlashWeights | None = None
    output_head_tied: bool = False

    @classmethod
    def load(
        cls,
        snapshot: str | Path,
        device: torch.device,
        *,
        load_vision: bool = False,
        load_dflash: bool = False,
        mmproj_path: str | Path | None = None,
        dflash_path: str | Path | None = None,
        vision_stream: torch.cuda.Stream | None = None,
        prefer_quant: str | None = None,
    ) -> Bonsai9BWeights:
        config = Bonsai9BConfig.load(
            snapshot,
            vision=load_vision,
            dflash=load_dflash,
            mmproj_path=mmproj_path,
            dflash_path=dflash_path,
            prefer_quant=prefer_quant,
        )
        total_bytes = 0

        def move_persistent(t: torch.Tensor) -> torch.Tensor:
            nonlocal total_bytes
            out = persistent_copy(t.to(device=device))
            total_bytes += out.nbytes
            return out

        def read_raw_u8(r: GGUFReader, name: str) -> torch.Tensor:
            mv = r.raw_bytes(name)
            arr = np.array(mv, dtype=np.uint8, copy=True)
            del mv
            return torch.from_numpy(arr)

        def load_ptq1(r: GGUFReader, name: str, *, hadamard_set: set[str], gdn_v_grouped: bool = False) -> PTQ1Weight:
            info = r.tensors[name]
            if info.ggml_type != GGML_TYPE_PTQ1_0:
                raise ValueError(f"Expected PTQ1_0 for {name}, got ggml_type={info.ggml_type}")
            out_f, in_f = int(info.shape[0]), int(info.shape[1])
            data = move_persistent(read_raw_u8(r, name))
            return PTQ1Weight(
                name=name,
                data=data,
                out_features=out_f,
                in_features=in_f,
                hadamard=(name in hadamard_set),
                gdn_v_grouped=gdn_v_grouped,
            )

        def load_ptq1_packed(
            r: GGUFReader, names: tuple[str, ...], packed_name: str, *, hadamard_set: set[str], interleave: bool = False
        ) -> PTQ1Weight:
            raw_parts = []
            out_dims = []
            in_f = None
            had_flags = []
            for n in names:
                info = r.tensors[n]
                if info.ggml_type != GGML_TYPE_PTQ1_0:
                    raise ValueError(f"Expected PTQ1_0 for {n}, got ggml_type={info.ggml_type}")
                n_out, n_in = int(info.shape[0]), int(info.shape[1])
                if in_f is None:
                    in_f = n_in
                elif in_f != n_in:
                    raise ValueError(f"Mismatched in_features for {names}")
                had_flags.append(n in hadamard_set)
                out_dims.append(n_out)
                raw_parts.append(read_raw_u8(r, n))
            if len(set(had_flags)) != 1:
                raise ValueError(f"Mismatched hadamard flag across packed PTQ1_0 tensors {names}")
            assert in_f is not None
            row_bytes = (in_f // 128) * 28
            if interleave:
                if len(raw_parts) != 2 or out_dims[0] != out_dims[1]:
                    raise ValueError(f"interleave requires 2 equal-height matrices, got {out_dims}")
                p0 = raw_parts[0].view(out_dims[0], row_bytes)
                p1 = raw_parts[1].view(out_dims[1], row_bytes)
                raw_cat = torch.stack((p0, p1), dim=1).reshape(-1).contiguous()
                out_features = out_dims[0]
            else:
                raw_cat = torch.cat(raw_parts, dim=0)
                out_features = sum(out_dims)
            del raw_parts
            data = move_persistent(raw_cat)
            del raw_cat
            return PTQ1Weight(
                name=packed_name,
                data=data,
                out_features=out_features,
                in_features=in_f,
                hadamard=had_flags[0],
                gdn_v_grouped=False,
            )

        def load_pq2(r: GGUFReader, name: str, *, hadamard_set: set[str], gdn_v_grouped: bool = False) -> PQ2Weight:
            nonlocal total_bytes
            info = r.tensors[name]
            if info.ggml_type != GGML_TYPE_PQ2_0:
                raise ValueError(f"Expected PQ2_0 for {name}, got ggml_type={info.ggml_type}")
            out_f, in_f = int(info.shape[0]), int(info.shape[1])
            raw = read_raw_u8(r, name).to(device=device)
            qs, scales = repack_pq2_0_persistent(raw, out_f, in_f)
            del raw
            total_bytes += qs.nbytes + scales.nbytes
            return PQ2Weight(
                name=name,
                qs=qs,
                scales=scales,
                out_features=out_f,
                in_features=in_f,
                hadamard=(name in hadamard_set),
                gdn_v_grouped=gdn_v_grouped,
            )

        def load_pq2_packed(
            r: GGUFReader, names: tuple[str, ...], packed_name: str, *, hadamard_set: set[str], interleave: bool = False
        ) -> PQ2Weight:
            nonlocal total_bytes
            raw_parts = []
            out_dims = []
            in_f = None
            had_flags = []
            for n in names:
                info = r.tensors[n]
                if info.ggml_type != GGML_TYPE_PQ2_0:
                    raise ValueError(f"Expected PQ2_0 for {n}, got ggml_type={info.ggml_type}")
                n_out, n_in = int(info.shape[0]), int(info.shape[1])
                if in_f is None:
                    in_f = n_in
                elif in_f != n_in:
                    raise ValueError(f"Mismatched in_features for {names}")
                had_flags.append(n in hadamard_set)
                out_dims.append(n_out)
                raw_parts.append(read_raw_u8(r, n))
            if len(set(had_flags)) != 1:
                raise ValueError(f"Mismatched hadamard flag across packed PQ2_0 tensors {names}")
            assert in_f is not None
            row_bytes = (in_f // 128) * 34
            if interleave:
                if len(raw_parts) != 2 or out_dims[0] != out_dims[1]:
                    raise ValueError(f"interleave requires 2 equal-height matrices, got {out_dims}")
                p0 = raw_parts[0].view(out_dims[0], row_bytes)
                p1 = raw_parts[1].view(out_dims[1], row_bytes)
                raw_cat = torch.stack((p0, p1), dim=1).reshape(-1).to(device=device)
                total_out = out_dims[0] * 2
            else:
                raw_cat = torch.cat(raw_parts, dim=0).to(device=device)
                total_out = sum(out_dims)
            del raw_parts
            qs, scales = repack_pq2_0_persistent(raw_cat, total_out, in_f)
            del raw_cat
            total_bytes += qs.nbytes + scales.nbytes
            return PQ2Weight(
                name=packed_name,
                qs=qs,
                scales=scales,
                out_features=out_dims[0] if interleave else total_out,
                in_features=in_f,
                hadamard=had_flags[0],
                gdn_v_grouped=False,
            )

        with GGUFReader(config.gguf_path) as r:
            m = r.metadata
            hadamard_weights = set(m.get("prism.hadamard.weight_names", ()))
            inverse_weights = set(m.get("prism.hadamard.inverse_weight_names", ()))
            emb_type = r.tensors["token_embd.weight"].ggml_type
            if emb_type == GGML_TYPE_PTQ1_0:
                load_w = load_ptq1
                load_w_packed = load_ptq1_packed
            elif emb_type == GGML_TYPE_PQ2_0:
                load_w = load_pq2
                load_w_packed = load_pq2_packed
            else:
                raise ValueError(f"Unsupported trunk token_embd.weight ggml_type={emb_type}")

            signs_by_width: dict[int, torch.Tensor] = {}
            if m.get("prism.hadamard.sign_mode") == "explicit":
                widths = m.get("prism.hadamard.sign_widths", [])
                values = m.get("prism.hadamard.sign_values", [])
                off = 0
                for w in widths:
                    wi = int(w)
                    vec = torch.tensor(values[off : off + wi], dtype=torch.float32)
                    signs_by_width[wi] = move_persistent(vec)
                    off += wi

            token_embd = load_w(r, "token_embd.weight", hadamard_set=hadamard_weights)
            token_embd_inv = "token_embd.weight" in inverse_weights
            output_norm = move_persistent(r.read_tensor("output_norm.weight").float())
            if "output.weight" in r.tensors:
                output_head = load_w(r, "output.weight", hadamard_set=hadamard_weights)
                output_head_tied = False
            else:
                if not config.tied_output:
                    raise ValueError("Trunk GGUF omits output.weight without prism.hadamard.tied_output=True")
                output_head_tied = True
                if isinstance(token_embd, PTQ1Weight):
                    output_head = PTQ1Weight(
                        name="output.weight",
                        data=token_embd.data,
                        out_features=token_embd.out_features,
                        in_features=token_embd.in_features,
                        hadamard=token_embd_inv,
                    )
                else:
                    output_head = PQ2Weight(
                        name="output.weight",
                        qs=token_embd.qs,
                        scales=token_embd.scales,
                        out_features=token_embd.out_features,
                        in_features=token_embd.in_features,
                        hadamard=token_embd_inv,
                    )

            layers: list[Bonsai9BLayerWeights] = []
            for idx, kind in enumerate(config.layers):
                p = f"blk.{idx}."
                attn_norm = move_persistent(r.read_tensor(p + "attn_norm.weight").float())
                post_attn_norm = move_persistent(r.read_tensor(p + "post_attention_norm.weight").float())
                ffn_up_gate = load_w_packed(
                    r,
                    (p + "ffn_up.weight", p + "ffn_gate.weight"),
                    p + "ffn_up_gate",
                    hadamard_set=hadamard_weights,
                    interleave=True,
                )
                ffn_down = load_w(r, p + "ffn_down.weight", hadamard_set=hadamard_weights)

                if kind == "full_attention":
                    attn_qkv = load_w_packed(
                        r,
                        (p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"),
                        p + "attn_qkv_packed",
                        hadamard_set=hadamard_weights,
                    )
                    attn_output = load_w(r, p + "attn_output.weight", hadamard_set=hadamard_weights)
                    attn_q_norm = move_persistent(r.read_tensor(p + "attn_q_norm.weight").float())
                    attn_k_norm = move_persistent(r.read_tensor(p + "attn_k_norm.weight").float())
                    layers.append(
                        Bonsai9BLayerWeights(
                            index=idx,
                            kind=kind,
                            attn_norm=attn_norm,
                            post_attn_norm=post_attn_norm,
                            ffn_up_gate=ffn_up_gate,
                            ffn_down=ffn_down,
                            attn_qkv_packed=attn_qkv,
                            attn_output=attn_output,
                            attn_q_norm=attn_q_norm,
                            attn_k_norm=attn_k_norm,
                        )
                    )
                else:
                    attn_qkvz = load_w_packed(
                        r,
                        (p + "attn_qkv.weight", p + "attn_gate.weight"),
                        p + "attn_qkvz_packed",
                        hadamard_set=hadamard_weights,
                    )
                    ssm_out = load_w(
                        r,
                        p + "ssm_out.weight",
                        hadamard_set=hadamard_weights,
                        gdn_v_grouped=config.gdn_v_grouped,
                    )
                    alpha_w = r.read_tensor(p + "ssm_alpha.weight").to(torch.bfloat16)
                    beta_w = r.read_tensor(p + "ssm_beta.weight").to(torch.bfloat16)
                    ab_bf16 = torch.cat((alpha_w, beta_w), dim=0).to(device=device)
                    ab_n, ab_k = ab_bf16.shape
                    ab_g = ab_bf16.float().view(ab_n, ab_k // 128, 128)
                    ab_d = (ab_g.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).to(torch.float16)
                    ab_q = torch.clamp(torch.round(ab_g / ab_d.float()), -127.0, 127.0).to(torch.int8).view(ab_n, ab_k).contiguous()
                    ssm_alpha_beta = Q8G128Weight(
                        name=p + "ssm_alpha_beta_q8",
                        qs=move_persistent(ab_q),
                        scales=move_persistent(ab_d.squeeze(-1).contiguous()),
                        out_features=ab_n,
                        in_features=ab_k,
                    )
                    del alpha_w, beta_w, ab_bf16, ab_g, ab_d, ab_q
                    ssm_a = move_persistent(r.read_tensor(p + "ssm_a").float())
                    ssm_dt_bias = move_persistent(r.read_tensor(p + "ssm_dt.bias").float())
                    ssm_conv1d = move_persistent(r.read_tensor(p + "ssm_conv1d.weight").float())
                    ssm_norm = move_persistent(r.read_tensor(p + "ssm_norm.weight").float())
                    layers.append(
                        Bonsai9BLayerWeights(
                            index=idx,
                            kind=kind,
                            attn_norm=attn_norm,
                            post_attn_norm=post_attn_norm,
                            ffn_up_gate=ffn_up_gate,
                            ffn_down=ffn_down,
                            attn_qkvz_packed=attn_qkvz,
                            ssm_out=ssm_out,
                            ssm_alpha_beta=ssm_alpha_beta,
                            ssm_a=ssm_a,
                            ssm_dt_bias=ssm_dt_bias,
                            ssm_conv1d=ssm_conv1d,
                            ssm_norm=ssm_norm,
                        )
                    )

        if device.type == "cuda":
            torch.cuda.empty_cache()
        storage = active_core_storage()
        if storage is not None:
            storage.seal_low_window()

        vision_weights = None
        if load_vision:
            assert config.vision is not None
            if vision_stream is not None and device.type == "cuda":
                with torch.cuda.stream(vision_stream):
                    vision_weights = load_vision_weights_q2q4_gptq(config.vision, device)
                vision_stream.synchronize()
            else:
                vision_weights = load_vision_weights_q2q4_gptq(config.vision, device)
            total_bytes += vision_weights.allocated_bytes

        dflash_weights = None
        if load_dflash:
            assert config.dflash is not None
            dflash_weights = _load_dflash_weights(config.dflash, device)
            total_bytes += dflash_weights.allocated_bytes

        return cls(
            config=config,
            token_embd=token_embd,
            token_embd_inverse_hadamard=token_embd_inv,
            output_norm=output_norm,
            output_head=output_head,
            hadamard_signs=signs_by_width,
            layers=tuple(layers),
            allocated_bytes=total_bytes,
            vision=vision_weights,
            dflash=dflash_weights,
            output_head_tied=output_head_tied,
        )


def tied_output_aliases(weights) -> tuple[tuple[str, str], ...]:
    """Return Heliopause declare_weights alias pairs when output_head shares token_embd storage."""
    if not getattr(weights, "output_head_tied", False):
        return ()
    if isinstance(weights.output_head, PTQ1Weight):
        return (("weights.output_head.data", "weights.token_embd.data"),)
    return (
        ("weights.output_head.qs", "weights.token_embd.qs"),
        ("weights.output_head.scales", "weights.token_embd.scales"),
    )


def _read_raw_u8(r: GGUFReader, name: str) -> torch.Tensor:
    mv = r.raw_bytes(name)
    arr = np.array(mv, dtype=np.uint8, copy=True)
    del mv
    return torch.from_numpy(arr)


_DENSE_DFLASH_TYPES = (GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32)


def _load_q4_weight(r: GGUFReader, name: str, device: torch.device) -> tuple[Q4Weight, int]:
    info = r.tensors[name]
    out_f, in_f = int(info.shape[0]), int(info.shape[1])
    if info.ggml_type == GGML_TYPE_Q8_0 and device.type == "cuda":
        raw = _read_raw_u8(r, name).to(device=device)
        qs, scales = quantize_q4_0_from_q8_0_persistent(raw, out_f, in_f)
        del raw
    elif info.ggml_type in (*_DENSE_DFLASH_TYPES, GGML_TYPE_Q8_0):
        w_bf16 = r.read_tensor(name, dtype=torch.bfloat16)
        qs, scales = quantize_q4_0_from_dense_persistent(w_bf16, device)
        del w_bf16
    else:
        raise ValueError(f"Expected Q8_0/BF16/F16/F32 for {name}, got ggml_type={info.ggml_type}")
    nbytes = qs.nbytes + scales.nbytes
    return Q4Weight(name=name, qs=qs, scales=scales, out_features=out_f, in_features=in_f), nbytes


def _load_q4_packed(
    r: GGUFReader,
    names: tuple[str, ...],
    packed_name: str,
    device: torch.device,
    *,
    interleave: bool = False,
) -> tuple[Q4Weight, int]:
    if all(r.tensors[n].ggml_type == GGML_TYPE_Q8_0 for n in names) and device.type == "cuda":
        raw_parts = []
        out_dims = []
        in_f = None
        for n in names:
            info = r.tensors[n]
            if info.ggml_type != GGML_TYPE_Q8_0:
                raise ValueError(f"Expected Q8_0 for {n}, got ggml_type={info.ggml_type}")
            n_out, n_in = int(info.shape[0]), int(info.shape[1])
            if in_f is None:
                in_f = n_in
            elif in_f != n_in:
                raise ValueError(f"Mismatched in_features for {names}")
            out_dims.append(n_out)
            raw_parts.append(_read_raw_u8(r, n))
        assert in_f is not None
        row_bytes = (in_f // 32) * 34
        if interleave:
            if len(raw_parts) != 2 or out_dims[0] != out_dims[1]:
                raise ValueError(f"interleave requires 2 equal-height matrices, got {out_dims}")
            p0 = raw_parts[0].view(out_dims[0], row_bytes)
            p1 = raw_parts[1].view(out_dims[1], row_bytes)
            raw_cat = torch.stack((p0, p1), dim=1).reshape(-1).to(device=device)
            total_out = out_dims[0] * 2
        else:
            raw_cat = torch.cat(raw_parts, dim=0).to(device=device)
            total_out = sum(out_dims)
        del raw_parts
        qs, scales = quantize_q4_0_from_q8_0_persistent(raw_cat, total_out, in_f)
        del raw_cat
    else:
        dense_parts = []
        out_dims = []
        in_f = None
        for n in names:
            info = r.tensors[n]
            if info.ggml_type not in (*_DENSE_DFLASH_TYPES, GGML_TYPE_Q8_0):
                raise ValueError(f"Expected Q8_0/BF16/F16/F32 for {n}, got ggml_type={info.ggml_type}")
            n_out, n_in = int(info.shape[0]), int(info.shape[1])
            if in_f is None:
                in_f = n_in
            elif in_f != n_in:
                raise ValueError(f"Mismatched in_features for {names}")
            out_dims.append(n_out)
            dense_parts.append(r.read_tensor(n, dtype=torch.bfloat16))
        assert in_f is not None
        if interleave:
            if len(dense_parts) != 2 or out_dims[0] != out_dims[1]:
                raise ValueError(f"interleave requires 2 equal-height matrices, got {out_dims}")
            w_cat = torch.stack((dense_parts[0], dense_parts[1]), dim=1).reshape(out_dims[0] * 2, in_f).contiguous()
        else:
            w_cat = torch.cat(dense_parts, dim=0).contiguous()
        del dense_parts
        qs, scales = quantize_q4_0_from_dense_persistent(w_cat, device)
        del w_cat
    nbytes = qs.nbytes + scales.nbytes
    return Q4Weight(
        name=packed_name,
        qs=qs,
        scales=scales,
        out_features=out_dims[0] if interleave else sum(out_dims),
        in_features=in_f,
    ), nbytes


def _load_dflash_weights(cfg, device: torch.device) -> Bonsai9BDFlashWeights:
    alloc = 0

    def move(t: torch.Tensor) -> torch.Tensor:
        nonlocal alloc
        out = persistent_copy(t.to(device=device))
        alloc += out.nbytes
        return out

    with GGUFReader(cfg.dflash_path) as r:
        fc, nb = _load_q4_weight(r, "fc.weight", device)
        alloc += nb
        enc_output_norm = move(r.read_tensor("enc.output_norm.weight").float())
        output_norm = move(r.read_tensor("output_norm.weight").float())

        ctx_names = tuple(
            f"blk.{i}.attn_{kv}.weight"
            for i in range(cfg.num_layers)
            for kv in ("k", "v")
        )
        context_kv_packed, nb = _load_q4_packed(r, ctx_names, "dflash.context_kv_packed", device)
        alloc += nb

        k_norms_list = []
        layers: list[DFlashLayerWeights] = []
        for i in range(cfg.num_layers):
            p = f"blk.{i}."
            attn_norm = move(r.read_tensor(p + "attn_norm.weight").float())
            attn_conv_proj, nb = _load_q4_weight(r, p + "attn_conv_proj.weight", device)
            alloc += nb
            attn_conv_base = move(r.read_tensor(p + "attn_conv_base").to(torch.bfloat16).contiguous())
            attn_qkv, nb = _load_q4_packed(
                r,
                (p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"),
                p + "attn_qkv_packed",
                device,
            )
            alloc += nb
            q_norm = move(r.read_tensor(p + "attn_q_norm.weight").float())
            k_norm_cpu = r.read_tensor(p + "attn_k_norm.weight").float()
            k_norms_list.append(k_norm_cpu)
            k_norm = move(k_norm_cpu)
            attn_out, nb = _load_q4_weight(r, p + "attn_output.weight", device)
            alloc += nb
            ffn_norm = move(r.read_tensor(p + "ffn_norm.weight").float())
            ffn_conv_proj, nb = _load_q4_weight(r, p + "ffn_conv_proj.weight", device)
            alloc += nb
            ffn_conv_base = move(r.read_tensor(p + "ffn_conv_base").to(torch.bfloat16).contiguous())
            ffn_up_gate, nb = _load_q4_packed(
                r,
                (p + "ffn_up.weight", p + "ffn_gate.weight"),
                p + "ffn_up_gate",
                device,
                interleave=True,
            )
            alloc += nb
            ffn_down, nb = _load_q4_weight(r, p + "ffn_down.weight", device)
            alloc += nb
            layers.append(
                DFlashLayerWeights(
                    index=i,
                    attn_norm=attn_norm,
                    attn_conv_proj=attn_conv_proj,
                    attn_conv_base=attn_conv_base,
                    attn_qkv_packed=attn_qkv,
                    attn_q_norm=q_norm,
                    attn_k_norm=k_norm,
                    attn_output=attn_out,
                    ffn_norm=ffn_norm,
                    ffn_conv_proj=ffn_conv_proj,
                    ffn_conv_base=ffn_conv_base,
                    ffn_up_gate=ffn_up_gate,
                    ffn_down=ffn_down,
                )
            )

        context_k_norms = move(torch.stack(k_norms_list, dim=0).contiguous())
        sel_hidden, nb = _load_q4_weight(r, "selector_hidden.weight", device)
        alloc += nb
        sel_pred, nb = _load_q4_weight(r, "selector_predecessor.weight", device)
        alloc += nb
        sel_succ, nb = _load_q4_weight(r, "selector_successor.weight", device)
        alloc += nb

    if device.type == "cuda":
        torch.cuda.empty_cache()
    storage = active_core_storage()
    if storage is not None:
        storage.seal_low_window()

    return Bonsai9BDFlashWeights(
        fc=fc,
        enc_output_norm=enc_output_norm,
        output_norm=output_norm,
        context_kv_packed=context_kv_packed,
        context_k_norms=context_k_norms,
        layers=tuple(layers),
        selector_hidden=sel_hidden,
        selector_predecessor=sel_pred,
        selector_successor=sel_succ,
        allocated_bytes=alloc,
    )
