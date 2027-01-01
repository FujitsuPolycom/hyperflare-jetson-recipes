# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA-guarded tests for SM87 Q4_G128 / dense LoRA & LoKR adapter core export."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
import ctypes
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

from google.protobuf import json_format
from ignition.errors import PreparationError, UsageError
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.prepared_weights import PreparedWeightViewSpec
from ignition.preparation.rebuild_manifest import declared_views
import pytest
from safetensors.torch import save_file
import torch
import torch.nn as nn

from hyperflare_jetson_recipes.cli import main as cli_main
from hyperflare_jetson_recipes.cli import parse_args
from hyperflare_jetson_recipes.components import q4_adapter as qa
from hyperflare_jetson_recipes.components.q4_adapter import (
    LokrPatch,
    LoraPatch,
    _choose_adapter_device_window,
    _compute_delta,
    _encode_adapter_cache_key,
    _kronecker_product,
    _materialize_patch_params,
    _q4_commit_seed,
    _q4_g128_begin_to_staging,
    _q4_g128_commit_from_staging,
    _view_tensor_at_va,
    compute_max_staging_elems,
    export_adapter_core,
    load_adapter_patches,
    parse_adapter_state_dict,
    resolve_adapter_checkpoint,
    resolve_base_views,
)
from hyperflare_jetson_recipes.components.sm87_int8tc import pack_q4_g128
from hyperflare_jetson_recipes.components.sm87_q4_diffusion import (
    Q4G128Linear,
    quantize_tensor_to_q4_g128,
)
from hyperflare_jetson_recipes.recipes.z_image_turbo_sm87.bootstrap import declare_z_image_turbo_weights


def _dequant(qs: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    out = torch.empty((int(qs.shape[0]), int(qs.shape[1]) * 2), dtype=torch.float32, device=qs.device)
    _q4_g128_begin_to_staging(qs, scales, out)
    return out


def _apply_q4_g128_patch_inplace(
    qs_dst: torch.Tensor,
    scales_dst: torch.Tensor,
    delta: torch.Tensor,
    adapter_scale: torch.Tensor,
    *,
    seed: int = qa._Q4_COMMIT_DEFAULT_SEED,
) -> None:
    staged = _dequant(qs_dst, scales_dst)
    staged.addcmul_(delta, adapter_scale)
    _q4_g128_commit_from_staging(staged, qs_dst, scales_dst, seed=seed)


def _q4_view_pair(
    stem: str,
    out_features: int,
    in_features: int,
    offset: int,
    *,
    qs_suffix: str = ".qs",
    scales_suffix: str = ".scales",
    scales_dtype: str = "float16",
    alloc_name: str = "device-0",
) -> tuple[list[dict[str, Any]], int]:
    qs_bytes = out_features * (in_features // 2)
    sc_groups = in_features // 128
    sc_bytes = out_features * sc_groups * 2
    views = [
        {
            "name": f"{stem}{qs_suffix}",
            "dtype": "uint8",
            "shape": [out_features, in_features // 2],
            "stride": [in_features // 2, 1],
            "allocation_name": alloc_name,
            "memory": "device",
            "offset": offset,
            "nbytes": qs_bytes,
            "storage_class": "weights",
            "packing": None,
        },
        {
            "name": f"{stem}{scales_suffix}",
            "dtype": scales_dtype,
            "shape": [out_features, sc_groups],
            "stride": [sc_groups, 1],
            "allocation_name": alloc_name,
            "memory": "device",
            "offset": offset + qs_bytes,
            "nbytes": sc_bytes,
            "storage_class": "weights",
            "packing": None,
        },
    ]
    return views, offset + qs_bytes + sc_bytes


def _dense_view(
    name: str,
    shape: Sequence[int],
    offset: int,
    *,
    dtype: str = "bfloat16",
    stride: Sequence[int] | None = None,
    nbytes: int | None = None,
    alloc_name: str = "device-0",
    memory: str = "device",
    storage_class: str = "weights",
    packing: Any = None,
) -> dict[str, Any]:
    shape_list = [int(d) for d in shape]
    if stride is None:
        stride_list: list[int] = []
        acc = 1
        for d in reversed(shape_list):
            stride_list.append(acc)
            acc *= max(d, 1)
        stride_list.reverse()
    else:
        stride_list = [int(s) for s in stride]
    itemsize = {"bfloat16": 2, "float16": 2, "float32": 4}.get(dtype, 2)
    if nbytes is None:
        elem_span = 1 + sum((d - 1) * s for d, s in zip(shape_list, stride_list) if d > 1)
        nbytes = elem_span * itemsize
    return {
        "name": name,
        "dtype": dtype,
        "shape": shape_list,
        "stride": stride_list,
        "allocation_name": alloc_name,
        "memory": memory,
        "offset": offset,
        "nbytes": nbytes,
        "storage_class": storage_class,
        "packing": packing,
    }


# ---------------------------------------------------------------------------
# 1. Adapter Parsing, Cache Keys, SM87 Device Windows, & Base-View Resolution
# ---------------------------------------------------------------------------


def test_parse_lora_and_lokr_variants_and_metadata_alpha(tmp_path: Path):
    tensors = {
        "base_model.model.diffusion_model.layers.0.attention.to_q.lora_A.default.weight": torch.randn(16, 256),
        "base_model.model.diffusion_model.layers.0.attention.to_q.lora_B.default.weight": torch.randn(128, 16),
        "lora_unet_layers_0_feed_forward_w1.lora_down.weight": torch.randn(8, 256),
        "lora_unet_layers_0_feed_forward_w1.lora_up.weight": torch.randn(128, 8),
        "lora_unet_layers_0_feed_forward_w1.alpha": torch.tensor(4.0),
        "transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lokr_w1": torch.randn(4, 4),
        "transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lokr_w2": torch.randn(32, 64),
        "transformer.transformer_blocks.0.ff.linear_in.lokr_w1_a": torch.randn(4, 2),
        "transformer.transformer_blocks.0.ff.linear_in.lokr_w1_b": torch.randn(2, 4),
        "transformer.transformer_blocks.0.ff.linear_in.lokr_w2_a": torch.randn(32, 4),
        "transformer.transformer_blocks.0.ff.linear_in.lokr_w2_b": torch.randn(4, 64),
        "transformer.transformer_blocks.0.ff.linear_in.alpha": torch.tensor(2.0),
    }
    st_path = tmp_path / "adapter.safetensors"
    save_file(tensors, str(st_path), metadata={"alpha": "8"})
    patches = {p.target_key: p for p in load_adapter_patches(st_path)}
    assert len(patches) == 4

    p_lora = patches["diffusion_model.layers.0.attention.to_q"]
    assert isinstance(p_lora, LoraPatch)
    assert p_lora.delta_shape == (128, 256)
    assert p_lora.alpha_scale == pytest.approx(8.0 / 16.0)

    p_kohya = patches["lora_unet_layers_0_feed_forward_w1"]
    assert isinstance(p_kohya, LoraPatch)
    assert p_kohya.alpha_scale == pytest.approx(0.5)

    p_lokr_full = patches["transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj"]
    assert isinstance(p_lokr_full, LokrPatch)
    assert p_lokr_full.delta_shape == (128, 256)
    assert p_lokr_full.alpha_scale == 1.0

    p_lokr_fact = patches["transformer.transformer_blocks.0.ff.linear_in"]
    assert isinstance(p_lokr_fact, LokrPatch)
    assert p_lokr_fact.delta_shape == (128, 256)
    assert p_lokr_fact.alpha_scale == pytest.approx(0.5)


def test_parse_materialize_and_compute_delta_for_lora4d_lokr_factor_and_tucker():
    torch.manual_seed(7)

    def _persist(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        return t.to(dtype=dt).contiguous()

    # 1. 4-D conv LoRA end-to-end
    la4 = torch.randn(4, 8, 3, 3)
    lb4 = torch.randn(16, 4, 1, 1)
    p4 = parse_adapter_state_dict({
        "vae.decoder.conv_in.lora_A.weight": la4,
        "vae.decoder.conv_in.lora_B.weight": lb4,
        "vae.decoder.conv_in.alpha": torch.tensor(2.0),
    })[0]
    assert isinstance(p4, LoraPatch) and p4.delta_shape == (16, 8, 3, 3) and p4.alpha_scale == pytest.approx(0.5)
    op4, params4 = _materialize_patch_params(p4, torch.float32, _persist)
    assert op4 == "lora_4d"
    delta4 = _compute_delta(op4, params4, p4.delta_shape)
    ref4 = 0.5 * torch.mm(lb4.flatten(1), la4.flatten(1)).reshape(16, 8, 3, 3)
    assert torch.allclose(delta4, ref4, atol=1e-5)

    # 2. Factorized LoKR (w1_a/w1_b + w2_a/w2_b) end-to-end
    w1_a, w1_b = torch.randn(4, 2), torch.randn(2, 4)
    w2_a, w2_b = torch.randn(8, 3), torch.randn(3, 16)
    pf = parse_adapter_state_dict({
        "transformer.layers.0.ff.w1.lokr_w1_a": w1_a,
        "transformer.layers.0.ff.w1.lokr_w1_b": w1_b,
        "transformer.layers.0.ff.w1.lokr_w2_a": w2_a,
        "transformer.layers.0.ff.w1.lokr_w2_b": w2_b,
        "transformer.layers.0.ff.w1.alpha": torch.tensor(1.5),
    })[0]
    assert isinstance(pf, LokrPatch) and pf.delta_shape == (32, 64) and pf.alpha_scale == pytest.approx(0.5)
    opf, paramsf = _materialize_patch_params(pf, torch.float32, _persist)
    assert opf == "lokr_2_factor"
    deltaf = _compute_delta(opf, paramsf)
    reff = 0.5 * _kronecker_product(w1_a @ w1_b, w2_a @ w2_b)
    assert torch.allclose(deltaf, reff, atol=1e-5)

    # 3. Tucker 4-D LoKR (`lokr_t2`) end-to-end
    w1 = torch.randn(2, 2)
    t2 = torch.randn(3, 4, 3, 3)
    tw2_a = torch.randn(8, 3)
    tw2_b = torch.randn(6, 4)
    pt = parse_adapter_state_dict({
        "vae.decoder.conv_out.lokr_w1": w1,
        "vae.decoder.conv_out.lokr_w2_a": tw2_a,
        "vae.decoder.conv_out.lokr_w2_b": tw2_b,
        "vae.decoder.conv_out.lokr_t2": t2,
        "vae.decoder.conv_out.alpha": torch.tensor(6.0),
    })[0]
    assert isinstance(pt, LokrPatch) and pt.delta_shape == (16, 12, 3, 3) and pt.alpha_scale == pytest.approx(2.0)
    opt, paramst = _materialize_patch_params(pt, torch.float32, _persist)
    assert opt == "lokr_1_tucker"
    deltat = _compute_delta(opt, paramst)
    reft = 2.0 * _kronecker_product(w1, torch.einsum("ijkl,oi,pj->opkl", t2, tw2_a, tw2_b))
    assert deltat.shape == (16, 12, 3, 3)
    assert torch.allclose(deltat, reft, atol=1e-5)


def test_parse_adapter_state_dict_fails_closed_on_invalid_inputs(tmp_path: Path):
    # Empty checkpoint
    with pytest.raises(UsageError, match="no supported LoRA or LoKR"):
        parse_adapter_state_dict({})

    # Duplicate role (lora_A and lora_down on same module)
    with pytest.raises(UsageError, match="duplicate adapter tensor role"):
        parse_adapter_state_dict({
            "transformer.layers.0.to_q.lora_A.weight": torch.zeros(4, 16),
            "transformer.layers.0.to_q.lora_down.weight": torch.zeros(4, 16),
            "transformer.layers.0.to_q.lora_B.weight": torch.zeros(16, 4),
        })

    # Non-scalar alpha tensor
    with pytest.raises(UsageError, match="must be scalar"):
        parse_adapter_state_dict({
            "transformer.layers.0.to_q.lora_A.weight": torch.zeros(4, 16),
            "transformer.layers.0.to_q.lora_B.weight": torch.zeros(16, 4),
            "transformer.layers.0.to_q.alpha": torch.tensor([1.0, 2.0]),
        })

    # Non-finite metadata alpha & non-finite adapter tensors
    with pytest.raises(UsageError, match="must be finite"):
        parse_adapter_state_dict({}, default_alpha=float("inf"))
    with pytest.raises(UsageError, match="non-finite"):
        parse_adapter_state_dict({
            "transformer.layers.0.to_q.lora_A.weight": torch.tensor([[float("nan"), 1.0]]),
            "transformer.layers.0.to_q.lora_B.weight": torch.ones(2, 1),
        })
    with pytest.raises(UsageError, match="non-finite"):
        parse_adapter_state_dict({
            "transformer.layers.0.to_q.lora_A.weight": torch.ones(1, 2),
            "transformer.layers.0.to_q.lora_B.weight": torch.ones(2, 1),
            "transformer.layers.0.to_q.alpha": torch.tensor(float("inf")),
        })

    # Incomplete LoRA group & rank/shape mismatch
    with pytest.raises(UsageError, match="unsupported or incomplete"):
        parse_adapter_state_dict({"transformer.layers.0.to_q.lora_A.weight": torch.zeros(4, 16)})
    with pytest.raises(UsageError, match="shape mismatch"):
        parse_adapter_state_dict({
            "transformer.layers.0.to_q.lora_A.weight": torch.zeros(8, 16),
            "transformer.layers.0.to_q.lora_B.weight": torch.zeros(16, 4),
        })

    # lokr_t2 without factorized (w2_a, w2_b) & zero-sized LoKR factor
    with pytest.raises(UsageError, match="lokr_t2 requires factorized"):
        parse_adapter_state_dict({
            "m.lokr_w1": torch.ones(2, 2),
            "m.lokr_w2": torch.ones(4, 4),
            "m.lokr_t2": torch.ones(2, 2, 3, 3),
        })
    with pytest.raises(UsageError, match="non-positive dimension"):
        parse_adapter_state_dict({
            "m.lokr_w1_a": torch.zeros(4, 0),
            "m.lokr_w1_b": torch.zeros(0, 4),
            "m.lokr_w2": torch.ones(4, 4),
        })

    # Invalid metadata alpha string in safetensors file
    bad_meta = tmp_path / "bad_meta.safetensors"
    save_file(
        {
            "m.lora_A.weight": torch.ones(2, 4),
            "m.lora_B.weight": torch.ones(4, 2),
        },
        str(bad_meta),
        metadata={"alpha": "not-a-number"},
    )
    with pytest.raises(UsageError, match="invalid adapter metadata alpha"):
        load_adapter_patches(bad_meta)


def test_adapter_cache_key_encoding_matches_helios_rules():
    assert _encode_adapter_cache_key("org/z-image-lora") == "org_2Fz-image-lora"
    assert _encode_adapter_cache_key("lora_01") == "lora_5F01"
    assert _encode_adapter_cache_key("lora_2F") == "lora_5F2F"
    assert _encode_adapter_cache_key("lora/") == "lora_2F"
    assert _encode_adapter_cache_key("lora_2F") != _encode_adapter_cache_key("lora/")

    for bad in ("", ".", "..", "refs", ".hidden", "a" * 129, "/" * 43):
        with pytest.raises(UsageError, match="cache key"):
            _encode_adapter_cache_key(bad)


def test_choose_adapter_device_window_sm87_and_discrete(monkeypatch):
    # Integrated SM87 (Jetson Orin): picks compact 1 GiB-aligned disjoint window in [36 GiB, 96 GiB)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(is_integrated=True, major=8, minor=7),
    )
    orin_allocs = [
        {"name": "device-0", "address": 0x0C_0000_0000, "nbytes": 2 << 30},
        {"name": "device-1", "address": 0x12_0000_0000, "nbytes": 6 << 30},
    ]
    orin_res = [
        {"address": 0x0A_0000_0000, "nbytes": 8 << 30},
        {"address": 0x0C_0000_0000, "nbytes": 2 << 30},
        {"address": 0x12_0000_0000, "nbytes": 6 << 30},
    ]
    base, extent = _choose_adapter_device_window(orin_allocs, orin_res, device=0)
    assert qa._SM87_EXTERNAL_FLOOR <= base
    assert base + extent <= qa._SM87_VMM_CEILING
    assert base % qa._SM87_WINDOW_ALIGN == 0
    assert extent in qa._SM87_ADAPTER_EXTENTS
    for rng in (*orin_allocs, *orin_res):
        assert (
            base + extent <= rng["address"] - qa._SM87_VA_GUARD_MARGIN
            or rng["address"] + rng["nbytes"] + qa._SM87_VA_GUARD_MARGIN <= base
        )

    # When [48 GiB, 96 GiB) is full, still finds a disjoint slot in [36 GiB, 48 GiB)
    base_low, ext_low = _choose_adapter_device_window(
        [], [{"address": 0x0C_0000_0000, "nbytes": 48 << 30}], device=0
    )
    assert qa._SM87_EXTERNAL_FLOOR <= base_low < 0x0C_0000_0000
    assert base_low + ext_low <= 0x0C_0000_0000 - qa._SM87_VA_GUARD_MARGIN

    # When all of [36 GiB, 96 GiB) is occupied, fails closed with PreparationError
    with pytest.raises(PreparationError, match="disjoint SM87"):
        _choose_adapter_device_window(
            [], [{"address": qa._SM87_EXTERNAL_FLOOR, "nbytes": qa._SM87_VMM_CEILING - qa._SM87_EXTERNAL_FLOOR}], device=0
        )

    # Discrete non-SM87 GPU delegates cleanly to choose_disjoint_device_window
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(is_integrated=False, major=12, minor=0),
    )
    disc_base, disc_ext = _choose_adapter_device_window(
        [{"name": "device-0", "address": 0x800_0000_0000, "nbytes": 1 << 30}],
        [{"address": 0x800_0000_0000, "nbytes": 1 << 40}],
        device=0,
    )
    assert disc_base >= CoreStorage.EXTERNAL_FLOOR
    assert disc_ext == CoreStorage.RESERVATION_BYTES


def test_choose_adapter_device_window_sm87_skips_va_guard_bookends(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(is_integrated=True, major=8, minor=7),
    )
    # Upper va_guard bookend: [0xc00000000, 0xc40000000) excludes 0xc40000000, forcing >= 0xc80000000
    base_above, ext_above = _choose_adapter_device_window(
        [], [{"address": 0x0C_0000_0000, "nbytes": 1 << 30}], device=0
    )
    assert base_above >= 0x0C_8000_0000
    assert ext_above in qa._SM87_ADAPTER_EXTENTS

    # Below-base reservation whose top abuts _SM87_DEFAULT_BASE excludes 0xc00000000
    base_after_low, _ = _choose_adapter_device_window(
        [], [{"address": 0x0B_C000_0000, "nbytes": 1 << 30}], device=0
    )
    assert base_after_low >= 0x0C_4000_0000

    # Lower va_guard bookend: [44 GiB, 96 GiB) leaves [36 GiB, 44 GiB), whose top abuts 44 GiB;
    # the 8 GiB candidate must be skipped in favor of a 4 GiB slot staying >= 32 MiB below base start
    base_below, ext_below = _choose_adapter_device_window(
        [], [{"address": 0x0B_0000_0000, "nbytes": 52 << 30}], device=0
    )
    assert base_below == qa._SM87_EXTERNAL_FLOOR
    assert ext_below == 4 << 30
    assert base_below + ext_below <= 0x0B_0000_0000 - qa._SM87_VA_GUARD_MARGIN

    # When only [36 GiB, 40 GiB) remains below a base starting at 40 GiB, its top abuts the lower
    # va_guard bookend so no legal 4 GiB SM87 window exists
    with pytest.raises(PreparationError, match="disjoint SM87"):
        _choose_adapter_device_window(
            [], [{"address": 0x0A_0000_0000, "nbytes": 56 << 30}], device=0
        )


def test_resolve_base_views_z_image_and_flux2_mixed_q4_and_bf16():
    base_allocs = [{"index": 0, "name": "device-0", "address": 0x800_0000_0000, "nbytes": 1 << 30}]
    base_views: list[dict[str, Any] | PreparedWeightViewSpec] = []
    off = 0

    for stem, n, k, qs_suf, sc_suf, sc_dt in (
        ("transformer.layers[0].attention.to_q", 131, 256, ".qs", ".scales", "float16"),
        ("transformer.layers[0].attention.to_out[0]", 128, 256, ".qs", ".scales", "bfloat16"),
        ("transformer.noise_refiner[0].feed_forward.w1", 256, 256, ".q4_qs", ".q4_scales", "float16"),
        ("text_encoder.layers[0].self_attn.q_proj", 128, 256, ".qs", ".scales", "float16"),
        ("transformer.context_embedder", 128, 256, ".qs", ".scales", "float16"),
        ("transformer.transformer_blocks[0].attn.add_q_proj", 128, 256, ".qs", ".scales", "float16"),
        ("transformer.single_transformer_blocks[0].attn.to_qkv_mlp_proj", 384, 256, ".qs", ".scales", "float16"),
    ):
        pair, off = _q4_view_pair(stem, n, k, off, qs_suffix=qs_suf, scales_suffix=sc_suf, scales_dtype=sc_dt)
        base_views.extend(pair)

    base_views.append(
        PreparedWeightViewSpec(
            name="transformer.all_x_embedder['2-1'].weight",
            group="transformer",
            dtype="bfloat16",
            element_bytes=2,
            shape=(128, 64),
            stride=(64, 1),
            layout_type="dense",
            allocation=0,
            allocation_name="device-0",
            memory="device",
            offset=off,
            nbytes=128 * 64 * 2,
            storage_class="weights",
            packing=None,
        )
    )

    patches = parse_adapter_state_dict({
        "diffusion_model.layers.0.attention.to_q.lora_A.weight": torch.zeros(8, 256),
        "diffusion_model.layers.0.attention.to_q.lora_B.weight": torch.zeros(131, 8),
        "lora_unet_layers_0_attention_to_out_0.lora_down.weight": torch.zeros(4, 256),
        "lora_unet_layers_0_attention_to_out_0.lora_up.weight": torch.zeros(128, 4),
        "dit.noise_refiner.0.feed_forward.w1.lora_A.weight": torch.zeros(8, 256),
        "dit.noise_refiner.0.feed_forward.w1.lora_B.weight": torch.zeros(256, 8),
        "te1.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(8, 256),
        "te1.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(128, 8),
        "transformer.context_embedder.lora_A.weight": torch.zeros(4, 256),
        "transformer.context_embedder.lora_B.weight": torch.zeros(128, 4),
        "lora_transformer_transformer_blocks_0_attn_add_q_proj.lora_down.weight": torch.zeros(4, 256),
        "lora_transformer_transformer_blocks_0_attn_add_q_proj.lora_up.weight": torch.zeros(128, 4),
        "diffusion_model.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lokr_w1": torch.zeros(3, 2),
        "diffusion_model.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lokr_w2": torch.zeros(128, 128),
        "transformer.all_x_embedder.2-1.lora_A.weight": torch.zeros(4, 64),
        "transformer.all_x_embedder.2-1.lora_B.weight": torch.zeros(128, 4),
    })

    matched = resolve_base_views(patches, base_views, base_allocs)
    assert len(matched) == 8
    q4_matched = [m for m in matched if m.q4 is not None]
    dense_matched = [m for m in matched if m.q4 is None]
    assert len(q4_matched) == 7
    assert len(dense_matched) == 1
    assert dense_matched[0].view["name"] == "transformer.all_x_embedder['2-1'].weight"
    assert len(dense_matched[0].base_spans) == 1
    for item in q4_matched:
        assert len(item.base_spans) == 2
        assert item.q4 is not None
        assert item.base_spans[0].base_va != item.base_spans[1].base_va
    by_name = {m.view["name"]: m for m in q4_matched}
    assert by_name["transformer.layers[0].attention.to_out[0].qs"].q4.scales_dtype == torch.bfloat16
    assert by_name["transformer.layers[0].attention.to_q.qs"].q4.scales_dtype == torch.float16
    assert compute_max_staging_elems(matched) == 384 * 256


def test_resolve_base_views_against_real_z_image_turbo_declared_views():
    def _mk_q4(out_f: int, in_f: int) -> Q4G128Linear:
        qs, sc = quantize_tensor_to_q4_g128(torch.randn(out_f, in_f) * 0.05, mse_clip=False)
        return Q4G128Linear(qs, sc, out_f, in_f)

    class _MiniAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = _mk_q4(128, 256)
            self.to_out = nn.ModuleList([_mk_q4(128, 256)])

    class _MiniFF(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = _mk_q4(256, 256)

    class _MiniBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = _MiniAttn()
            self.feed_forward = _MiniFF()

    class _MiniTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.x_pad_token = nn.Parameter(torch.zeros(1, 1, 128, dtype=torch.bfloat16))
            self.cap_pad_token = nn.Parameter(torch.zeros(1, 1, 128, dtype=torch.bfloat16))
            self.all_x_embedder = nn.ModuleDict({"2-1": nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)})
            self.all_final_layer = nn.ModuleDict({"2-1": nn.Linear(128, 64, bias=False, dtype=torch.bfloat16)})
            self.noise_refiner = nn.ModuleList([_MiniBlock()])
            self.context_refiner = nn.ModuleList([_MiniBlock()])
            self.t_embedder = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
            self.cap_embedder = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
            self.layers = nn.ModuleList([_MiniBlock()])

    class _MiniTextEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 128, dtype=torch.bfloat16)
            attn = nn.Module()
            attn.q_proj = _mk_q4(128, 256)
            layer = nn.Module()
            layer.self_attn = attn
            self.layers = nn.ModuleList([layer])

    class _MiniVae(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_quant_conv = nn.Conv2d(4, 4, 1, bias=False, dtype=torch.bfloat16)
            self.decoder = nn.Conv2d(4, 4, 1, bias=False, dtype=torch.bfloat16)

    decl = declare_z_image_turbo_weights(_MiniTextEnc(), _MiniTransformer(), _MiniVae())
    storage_map = {"stable": "weights", "tuned": "tuned_weights"}
    base_views: list[dict[str, Any]] = []
    off = 0
    for name, _owner, tensor, _group, storage_class in declared_views(decl):
        nbytes = int(tensor.numel() * tensor.element_size())
        base_views.append({
            "name": name,
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "allocation_name": "device-0",
            "memory": "device",
            "offset": off,
            "nbytes": nbytes,
            "storage_class": storage_map.get(storage_class, storage_class),
            "packing": None,
        })
        off += nbytes
    emitted_names = {v["name"] for v in base_views}
    assert "transformer.noise_refiner.0.feed_forward.w1.qs" in emitted_names
    assert "transformer.all_x_embedder.2-1.weight" in emitted_names

    base_allocs = [{"index": 0, "name": "device-0", "address": 0x12_0000_0000, "nbytes": off + 4096}]
    patches = parse_adapter_state_dict({
        "diffusion_model.layers.0.attention.to_q.lora_A.weight": torch.zeros(4, 256),
        "diffusion_model.layers.0.attention.to_q.lora_B.weight": torch.zeros(128, 4),
        "lora_unet_layers_0_attention_to_out_0.lora_down.weight": torch.zeros(4, 256),
        "lora_unet_layers_0_attention_to_out_0.lora_up.weight": torch.zeros(128, 4),
        "dit.noise_refiner.0.feed_forward.w1.lora_A.weight": torch.zeros(4, 256),
        "dit.noise_refiner.0.feed_forward.w1.lora_B.weight": torch.zeros(256, 4),
        "transformer.all_x_embedder.2-1.lora_A.weight": torch.zeros(4, 64),
        "transformer.all_x_embedder.2-1.lora_B.weight": torch.zeros(128, 4),
        "te1.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(4, 256),
        "te1.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(128, 4),
    })
    matched = resolve_base_views(patches, base_views, base_allocs)
    assert len(matched) == 5
    assert sum(1 for m in matched if m.q4 is not None) == 4
    assert sum(1 for m in matched if m.q4 is None) == 1


def test_resolve_base_views_fails_closed_on_malformed_q4_dense_and_ambiguity():
    base_allocs = [{"index": 0, "name": "device-0", "address": 0x800_0000_0000, "nbytes": 1 << 30}]
    patch_128x256 = parse_adapter_state_dict({
        "transformer.layers.0.attention.to_q.lora_A.weight": torch.zeros(4, 256),
        "transformer.layers.0.attention.to_q.lora_B.weight": torch.zeros(128, 4),
    })

    # 1. Missing scales (.q4_scales / .scales absent)
    qs_only, _ = _q4_view_pair("transformer.layers[0].attention.to_q", 128, 256, 0, qs_suffix=".q4_qs", scales_suffix=".q4_scales")
    with pytest.raises(UsageError, match="incomplete Q4_G128"):
        resolve_base_views(patch_128x256, [qs_only[0]], base_allocs)

    # 2. Mismatched suffix families (.qs + .q4_scales)
    mixed_family = [{**qs_only[0], "name": "transformer.layers[0].attention.to_q.qs"}, qs_only[1]]
    with pytest.raises(UsageError, match="matched multiple base views"):
        resolve_base_views(patch_128x256, mixed_family, base_allocs)

    # 3. Wrong qs dtype
    bad_qs_dtype, _ = _q4_view_pair("transformer.layers[0].attention.to_q", 128, 256, 0)
    bad_qs_dtype[0]["dtype"] = "int32"
    with pytest.raises(UsageError, match="expected dtype 'uint8'"):
        resolve_base_views(patch_128x256, bad_qs_dtype, base_allocs)

    # 4. Wrong scales dtype (float32)
    bad_sc_dtype, _ = _q4_view_pair("transformer.layers[0].attention.to_q", 128, 256, 0, scales_dtype="float32")
    with pytest.raises(UsageError, match="expected dtype 'float16' or 'bfloat16'"):
        resolve_base_views(patch_128x256, bad_sc_dtype, base_allocs)

    # 5. Wrong group size
    bad_group, _ = _q4_view_pair("transformer.layers[0].attention.to_q", 128, 256, 0)
    bad_group[1]["shape"] = [128, 4]
    bad_group[1]["stride"] = [4, 1]
    bad_group[1]["nbytes"] = 128 * 4 * 2
    with pytest.raises(UsageError, match="group_size=128"):
        resolve_base_views(patch_128x256, bad_group, base_allocs)

    # 6. Ambiguous suffix across transformer.* and dit.*
    p1, off1 = _q4_view_pair("transformer.layers[0].attention.to_q", 128, 256, 0)
    p2, _ = _q4_view_pair("dit.layers[0].attention.to_q", 128, 256, off1)
    bare_patch = parse_adapter_state_dict({
        "layers.0.attention.to_q.lora_A.weight": torch.zeros(4, 256),
        "layers.0.attention.to_q.lora_B.weight": torch.zeros(128, 4),
    })
    with pytest.raises(UsageError, match="matched multiple base views"):
        resolve_base_views(bare_patch, p1 + p2, base_allocs)

    # 7. Overlapping VA spans
    overlap, _ = _q4_view_pair("transformer.layers[0].attention.to_q", 128, 256, 0)
    overlap[1]["offset"] = 16
    with pytest.raises(UsageError, match="overlapping base weight VA spans"):
        resolve_base_views(patch_128x256, overlap, base_allocs)

    # 8. Span exceeds allocation nbytes
    tiny_alloc = [{"index": 0, "name": "device-0", "address": 0x800_0000_0000, "nbytes": 1024}]
    with pytest.raises(UsageError, match="exceeds allocation"):
        resolve_base_views(patch_128x256, p1, tiny_alloc)

    # 9. Dense view bounds: mismatched stride length, overlapping stride, strided extent > nbytes, non-positive shape
    dense_patch = parse_adapter_state_dict({
        "transformer.x_embedder.lora_A.weight": torch.zeros(2, 4),
        "transformer.x_embedder.lora_B.weight": torch.zeros(4, 2),
    })
    dense_base = _dense_view("transformer.x_embedder.weight", [4, 4], 0)
    with pytest.raises(UsageError, match="invalid stride"):
        resolve_base_views(dense_patch, [{**dense_base, "stride": [4]}], base_allocs)
    with pytest.raises(UsageError, match="overlapping stride"):
        resolve_base_views(dense_patch, [{**dense_base, "stride": [2, 1]}], base_allocs)
    with pytest.raises(UsageError, match="strided byte extent"):
        resolve_base_views(dense_patch, [{**dense_base, "stride": [8, 1]}], base_allocs)
    with pytest.raises(UsageError, match="non-positive shape"):
        resolve_base_views(dense_patch, [{**dense_base, "shape": [0, 4]}], base_allocs)

    # 10. Duplicate targets, unmatched targets, packed dense views, non-device/non-weight spans, & non-2D/unaligned Q4 deltas
    dup_patches = parse_adapter_state_dict({
        "transformer.layers.0.attention.to_q.lora_A.weight": torch.zeros(4, 256),
        "transformer.layers.0.attention.to_q.lora_B.weight": torch.zeros(128, 4),
        "diffusion_model.layers.0.attention.to_q.lora_A.weight": torch.zeros(4, 256),
        "diffusion_model.layers.0.attention.to_q.lora_B.weight": torch.zeros(128, 4),
    })
    with pytest.raises(UsageError, match="multiple adapter patches target the same base weight"):
        resolve_base_views(dup_patches, p1, base_allocs)

    unmatched_patch = parse_adapter_state_dict({
        "transformer.nonexistent.lora_A.weight": torch.zeros(2, 4),
        "transformer.nonexistent.lora_B.weight": torch.zeros(4, 2),
    })
    with pytest.raises(UsageError, match="does not match any prepared weight view"):
        resolve_base_views(unmatched_patch, [dense_base], base_allocs)

    for bad_packing in ("fp8_block", {"format": "q4_packed"}, SimpleNamespace(format="mxfp4")):
        with pytest.raises(UsageError, match="unsupported packed layout"):
            resolve_base_views(dense_patch, [{**dense_base, "packing": bad_packing}], base_allocs)

    with pytest.raises(UsageError, match="not stored in device memory"):
        resolve_base_views(dense_patch, [{**dense_base, "memory": "host"}], base_allocs)
    with pytest.raises(UsageError, match="non-weight storage_class"):
        resolve_base_views(dense_patch, [{**dense_base, "storage_class": "activations"}], base_allocs)

    conv_patch_on_q4 = parse_adapter_state_dict({
        "transformer.layers.0.attention.to_q.lora_A.weight": torch.zeros(4, 256, 3, 3),
        "transformer.layers.0.attention.to_q.lora_B.weight": torch.zeros(128, 4, 1, 1),
    })
    with pytest.raises(UsageError, match="requires 2-D 128-aligned delta"):
        resolve_base_views(conv_patch_on_q4, p1, base_allocs)

    unaligned_q4_patch = parse_adapter_state_dict({
        "transformer.layers.0.attention.to_q.lora_A.weight": torch.zeros(4, 64),
        "transformer.layers.0.attention.to_q.lora_B.weight": torch.zeros(128, 4),
    })
    with pytest.raises(UsageError, match="requires 2-D 128-aligned delta"):
        resolve_base_views(unaligned_q4_patch, p1, base_allocs)


# ---------------------------------------------------------------------------
# 2. Q4_G128 Numerical Round-Trip, Stacking, Expansion, Non-Pow2 N, Unbiased SR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale_dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("mse_clip", (True, False))
def test_q4_g128_zero_scale_preserves_exact_bits_including_non_pow2_rows(
    scale_dtype: torch.dtype, mse_clip: bool
):
    torch.manual_seed(11)
    out_f, in_f = 131, 384
    w0 = torch.randn((out_f, in_f), dtype=torch.float32) * 0.08
    w0[0, :128] = 0.0
    w0[1, 128:256] = -0.32
    if scale_dtype == torch.float16:
        qs, scales = quantize_tensor_to_q4_g128(w0, mse_clip=mse_clip)
    else:
        qs, scales = pack_q4_g128(w0, scale_dtype=scale_dtype, mse_clip=mse_clip)

    qs_zero, scales_zero = qs.clone(), scales.clone()
    delta = torch.randn((out_f, in_f), dtype=torch.bfloat16) * 0.05
    _apply_q4_g128_patch_inplace(qs_zero, scales_zero, delta, torch.tensor([0.0], dtype=torch.float32))
    assert torch.equal(qs_zero, qs)
    assert torch.equal(scales_zero, scales)


def test_q4_g128_lora_lokr_roundtrip_stacking_and_scale_expansion():
    torch.manual_seed(23)
    out_f, in_f = 131, 256
    w0 = torch.randn((out_f, in_f), dtype=torch.float32) * 0.06
    w0[3, :128] = 0.0
    qs_base, scales_base = quantize_tensor_to_q4_g128(w0, mse_clip=True)
    base_deq = _dequant(qs_base, scales_base)

    # LoRA patch
    lora_a = torch.randn((8, in_f), dtype=torch.bfloat16) * 0.04
    lora_b = torch.randn((out_f, 8), dtype=torch.bfloat16) * 0.04
    delta_lora = _compute_delta("lora_2d", (lora_a, lora_b))
    qs_p, scales_p = qs_base.clone(), scales_base.clone()
    _apply_q4_g128_patch_inplace(qs_p, scales_p, delta_lora, torch.tensor([0.75], dtype=torch.float32))
    patched_deq = _dequant(qs_p, scales_p)
    expected = base_deq + 0.75 * delta_lora.float()
    assert (patched_deq - expected).norm().item() / expected.norm().item() < 0.15
    assert abs((patched_deq - expected).mean().item()) < 0.005
    assert scales_p[3, 0].item() > 0.0

    # LoKR patch on 128x256
    w1_a = torch.randn((4, 2), dtype=torch.bfloat16) * 0.1
    w1_b = torch.randn((2, 4), dtype=torch.bfloat16) * 0.1
    w2 = torch.randn((32, 64), dtype=torch.bfloat16) * 0.1
    delta_lokr = _compute_delta("lokr_2_full", (w1_a, w1_b, w2))
    assert torch.allclose(delta_lokr.float(), _kronecker_product(w1_a @ w1_b, w2).float())
    qs_k, scales_k = quantize_tensor_to_q4_g128(w0[:128], mse_clip=True)
    base_k_deq = _dequant(qs_k, scales_k)
    _apply_q4_g128_patch_inplace(qs_k, scales_k, delta_lokr, torch.tensor([1.0], dtype=torch.float32))
    after_k = _dequant(qs_k, scales_k)
    exp_k = base_k_deq + delta_lokr.float()
    assert (after_k - exp_k).norm().item() / exp_k.norm().item() < 0.15
    assert abs((after_k - exp_k).mean().item()) < 0.005

    # Multi-adapter stacked staging bit-exactness (4 adapters)
    adapters = [
        (torch.randn((4, in_f), dtype=torch.bfloat16) * 0.03, torch.randn((out_f, 4), dtype=torch.bfloat16) * 0.03, 0.25 + 0.15 * i)
        for i in range(4)
    ]
    seed = _q4_commit_seed("transformer.layers[0].attention.to_q.qs")
    qs_s, scales_s = qs_base.clone(), scales_base.clone()
    staging = _dequant(qs_s, scales_s)
    for a, b, sc in adapters:
        staging.addcmul_(torch.mm(b, a), torch.tensor([sc], dtype=torch.float32))
    _q4_g128_commit_from_staging(staging, qs_s, scales_s, seed=seed)

    qs_ref, scales_ref = qs_base.clone(), scales_base.clone()
    ref_st = _dequant(qs_ref, scales_ref)
    for a, b, sc in adapters:
        ref_st = ref_st + torch.mm(b, a).float() * sc
    _q4_g128_commit_from_staging(ref_st, qs_ref, scales_ref, seed=seed)
    assert torch.equal(qs_s, qs_ref)
    assert torch.equal(scales_s, scales_ref)

    # Large-delta scale expansion (10x base magnitude)
    qs_big, scales_big = qs_base.clone(), scales_base.clone()
    big_delta = torch.full((out_f, in_f), 1.5, dtype=torch.bfloat16)
    _apply_q4_g128_patch_inplace(qs_big, scales_big, big_delta, torch.tensor([1.0], dtype=torch.float32))
    assert (scales_big.float() > scales_base.float() * 4.0).all()
    big_deq = _dequant(qs_big, scales_big)
    big_exp = base_deq + big_delta.float()
    assert (big_deq - big_exp).abs().mean().item() < 0.15


def test_q4_g128_stochastic_commit_unbiased_for_sub_ulp_deltas():
    torch.manual_seed(77)
    out_f, in_f = 512, 512
    w0 = torch.randn((out_f, in_f), dtype=torch.float32) * 0.08
    qs_base, scales_base = quantize_tensor_to_q4_g128(w0, mse_clip=True)
    deq0 = _dequant(qs_base, scales_base)

    a = torch.randn((16, in_f), dtype=torch.bfloat16) * 0.008
    b = torch.randn((out_f, 16), dtype=torch.bfloat16) * 0.004
    delta = torch.mm(b, a)

    qs_p, scales_p = qs_base.clone(), scales_base.clone()
    _apply_q4_g128_patch_inplace(qs_p, scales_p, delta, torch.tensor([1.0], dtype=torch.float32))
    deq1 = _dequant(qs_p, scales_p)

    eff_delta = deq1 - deq0
    true_delta = delta.float()
    proj_gain = (eff_delta * true_delta).sum().item() / (true_delta * true_delta).sum().item()
    assert 0.90 <= proj_gain <= 1.10, f"expected unbiased unit gain, got {proj_gain:.4f}"


# ---------------------------------------------------------------------------
# 3. _view_tensor_at_va, Contract Manifest, & Mock-Capture export_adapter_core
# ---------------------------------------------------------------------------


def _install_mock_export_env(
    monkeypatch,
    *,
    base_allocs: list[dict[str, Any]],
    all_views: list[dict[str, Any]],
    base_core_hex: str = "ab" * 32,
    tensor_parallel: int = 1,
    fail_on_capture_idx: int | None = None,
    storage_init_error: Exception | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {"events": [], "graphs": []}

    class _FakeImporter:
        model_identity = "Tongyi-MAI/Z-Image-Turbo"
        core_id = base_core_hex
        hardware_identity = "ga10b"

        def __init__(self):
            self.tensor_parallel = tensor_parallel

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def rank_allocations(self, rank: int):
            return base_allocs

        def rank_reservations(self, rank: int):
            return [{"address": 0x800_0000_0000, "nbytes": 1 << 40}]

        def rank_catalog(self, rank: int):
            return SimpleNamespace(views={v["name"]: v for v in all_views})

        def adapter_span_commitment(self, rank: int, alloc: str, offset: int, length: int) -> bytes:
            return bytes([(offset % 251)]) * 32

    class _FakeAliasGuard:
        def __init__(self, device: int, spans):
            self.reservation_ranges = ((0x800_0000_0000, 0x800_4000_0000),)

        def close(self):
            state["events"].append("alias_close")

    class _FakeStorage:
        EXTERNAL_FLOOR = CoreStorage.EXTERNAL_FLOOR

        def __init__(self, device: int, device_window):
            if storage_init_error is not None:
                raise storage_init_error
            self.device_window = device_window
            self.numeric_storage = SimpleNamespace(record=lambda t: None)
            self.graph_pool = SimpleNamespace(id=(0, 1))
            self.staging_shapes: list[tuple[int, ...]] = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            state["events"].append("storage_exit")
            return False

        def warmup_pool(self):
            return nullcontext()

        def isolated_zero_buffer(self, shape, dtype):
            self.staging_shapes.append(tuple(shape))
            return torch.zeros(shape, dtype=dtype), (0xA00_0000_0000, shape[0] * 4), object()

        def close(self):
            state["events"].append("storage_close")

    class _FakeGraph:
        def __init__(self, keep_graph: bool = True):
            self.idx = len(state["graphs"])
            self.instantiated = False
            self.reset_called = False
            state["graphs"].append(self)

        def instantiate(self):
            if fail_on_capture_idx is not None and self.idx == fail_on_capture_idx:
                raise RuntimeError("simulated mid-capture failure")
            self.instantiated = True

        def reset(self):
            self.reset_called = True
            state["events"].append(f"graph_reset_{self.idx}")

    def _fake_tfp(ptr, *, shape, dtype, device, nbytes):
        raw = torch.zeros(nbytes // dtype.itemsize, dtype=dtype)
        t = raw[: math.prod(shape)].view(shape)
        state.setdefault("target_tensors", []).append((ptr, t))
        return t

    def _fake_graph_ctx(g, pool=None, stream=None):
        assert isinstance(pool, tuple) and len(pool) == 2
        return nullcontext()

    monkeypatch.setattr(qa, "tensor_from_pointer", _fake_tfp)
    monkeypatch.setattr(qa.PreparedWeightImporter, "open", classmethod(lambda cls, *a, **kw: _FakeImporter()))
    monkeypatch.setattr(qa, "ModuleImages", nullcontext)
    monkeypatch.setattr(qa, "AliasedFixedVaGuard", _FakeAliasGuard)
    monkeypatch.setattr(qa, "CoreStorage", _FakeStorage)
    monkeypatch.setattr(qa, "persistent_empty", lambda shape, dtype, dev: torch.empty(shape, dtype=dtype))
    monkeypatch.setattr(qa, "export_options", lambda cache: nullcontext())
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d=None: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.cuda, "use_mem_pool", lambda p: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", _fake_graph_ctx)

    def _fake_export_core(prepared, images, storage, destination, **kwargs):
        state["prepared"] = prepared
        state["captured_graphs"] = dict(prepared.graphs)
        state["captured_buffers"] = dict(prepared.buffers)
        state["storage"] = storage
        state["destination"] = destination
        assert not getattr(prepared, "closed", False)
        prepared.close()
        assert prepared.closed is True
        assert len(prepared.graphs) == 0
        assert len(prepared.buffers) == 0
        assert prepared.resources == ()
        events_after_first_close = len(state["events"])
        prepared.close()
        assert len(state["events"]) == events_after_first_close
        return SimpleNamespace(form=kwargs["form"])

    monkeypatch.setattr(qa, "export_core", _fake_export_core)
    return state


def test_view_tensor_at_va_and_mock_export_adapter_core_contract(tmp_path: Path, monkeypatch):
    base_allocs = [{"index": 0, "name": "device-0", "address": 0x800_0000_0000, "nbytes": 1 << 30}]
    q4_views_a, off1 = _q4_view_pair("transformer.layers[0].attention.to_q", 131, 256, 0, scales_dtype="float16")
    q4_views_b, off2 = _q4_view_pair("transformer.layers[0].attention.to_k", 256, 384, off1, scales_dtype="bfloat16")
    dense_view = _dense_view("transformer.x_embedder.weight", [64, 32], off2)
    all_views = q4_views_a + q4_views_b + [dense_view]

    st_path = tmp_path / "lora.safetensors"
    save_file(
        {
            "diffusion_model.layers.0.attention.to_q.lora_A.weight": torch.randn(4, 256),
            "diffusion_model.layers.0.attention.to_q.lora_B.weight": torch.randn(131, 4),
            "diffusion_model.layers.0.attention.to_k.lora_A.weight": torch.randn(4, 384),
            "diffusion_model.layers.0.attention.to_k.lora_B.weight": torch.randn(256, 4),
            "transformer.x_embedder.lora_A.weight": torch.randn(4, 32),
            "transformer.x_embedder.lora_B.weight": torch.randn(64, 4),
        },
        str(st_path),
    )

    # Verify _view_tensor_at_va pointer/shape/dtype wiring without CUDA
    recorded_ptrs: list[tuple[int, tuple[int, ...], torch.dtype, int]] = []

    def _fake_tfp(ptr, *, shape, dtype, device, nbytes):
        recorded_ptrs.append((ptr, tuple(shape), dtype, nbytes))
        return torch.zeros(nbytes // dtype.itemsize, dtype=dtype)[: math.prod(shape)].view(shape)

    monkeypatch.setattr(qa, "tensor_from_pointer", _fake_tfp)
    matched = resolve_base_views(load_adapter_patches(st_path), all_views, base_allocs)
    views_out = [_view_tensor_at_va(m, torch.device("cpu")) for m in matched]
    assert isinstance(views_out[0], tuple) and views_out[0][0].shape == (131, 128) and views_out[0][1].dtype == torch.float16
    assert isinstance(views_out[1], tuple) and views_out[1][0].shape == (256, 192) and views_out[1][1].dtype == torch.bfloat16
    assert isinstance(views_out[2], torch.Tensor) and views_out[2].shape == (64, 32) and views_out[2].dtype == torch.bfloat16
    assert recorded_ptrs[0][0] == 0x800_0000_0000
    assert recorded_ptrs[1][0] == 0x800_0000_0000 + 131 * 128

    # Exercise full export_adapter_core orchestration & validate prep.server_config via json_format.ParseDict
    state = _install_mock_export_env(monkeypatch, base_allocs=base_allocs, all_views=all_views)
    out_dir = tmp_path / "exported_adapter"
    res = export_adapter_core(
        base_core=tmp_path / "base", adapter_source=st_path, publisher=object(), source_profiles=(),
        output_path=out_dir, adapter_name="z-img-q4-style", default_scale=0.7,
    )
    assert res["patched_weights"] == 3
    assert res["adapter_name"] == "z-img-q4-style"
    assert state["storage"].staging_shapes == [(256 * 384,)]
    prep = state["prepared"]
    assert prep.closed is True
    assert set(state["captured_graphs"].keys()) == {
        "patch_accumulate",
        "patch_begin_0", "patch_accumulate_0", "patch_commit_0",
        "patch_begin_1", "patch_accumulate_1", "patch_commit_1",
    }
    assert set(state["captured_buffers"].keys()) == {"adapter_scale", "adapter_staging"}
    assert prep.export_zero_ranges == ((0xA00_0000_0000, 256 * 384 * 4),)
    assert prep.export_excluded_external_ranges == ((0x800_0000_0000, 0x800_4000_0000),)

    cfg = prep.server_config
    assert cfg["adapter"]["staging_buffer"] == "adapter_staging"
    assert len(cfg["adapter_base_spans"]) == 5

    mc_pb = json_format.ParseDict(cfg["model_contract"], pb.ModelContract())
    roundtrip = pb.ModelContract()
    roundtrip.ParseFromString(mc_pb.SerializeToString())
    by_graph = {g.graph: g for g in roundtrip.graphs}
    assert by_graph["patch_begin_0"].kind == pb.PATCH_BEGIN
    assert by_graph["patch_accumulate_0"].kind == pb.PATCH_ACCUMULATE
    assert by_graph["patch_commit_0"].kind == pb.PATCH_COMMIT
    assert by_graph["patch_begin_0"].patch_target == "transformer.layers[0].attention.to_q.qs"
    assert by_graph["patch_begin_1"].patch_target == "transformer.layers[0].attention.to_k.qs"
    assert by_graph["patch_accumulate"].patch_target == ""
    assert by_graph["patch_accumulate_0"].inputs[0].source == pb.ADAPTER_SCALE
    assert by_graph["patch_accumulate_0"].inputs[0].buffer == "adapter_scale"

    info_pb = json_format.ParseDict(cfg["adapter"], pb.AdapterInfo())
    info_rt = pb.AdapterInfo()
    info_rt.ParseFromString(info_pb.SerializeToString())
    assert info_rt.adapter_name == "z-img-q4-style"
    assert info_rt.staging_buffer == "adapter_staging"
    assert len(info_rt.source_base_core_id) == 32

    expected_spans = [s for m in matched for s in m.base_spans]
    for sp_dict, exp_s in zip(cfg["adapter_base_spans"], expected_spans):
        sp_pb = json_format.ParseDict(sp_dict, pb.AdapterBaseSpan())
        assert sp_pb.allocation == exp_s.allocation_name
        assert sp_pb.fixed_va == exp_s.allocation_fixed_va
        assert sp_pb.byte_offset == exp_s.byte_offset
        assert sp_pb.byte_length == exp_s.byte_length
        assert sp_pb.base_payload_sha256 == bytes([exp_s.byte_offset % 251]) * 32


def test_dense_mixed_dtypes_and_strided_views_and_apply_dense(tmp_path: Path, monkeypatch):
    base_allocs = [{"index": 0, "name": "device-0", "address": 0x800_0000_0000, "nbytes": 1 << 30}]
    v_fp16 = _dense_view("transformer.proj_fp16.weight", [8, 4], 0, dtype="float16")
    off1 = v_fp16["offset"] + v_fp16["nbytes"]
    v_fp32 = _dense_view("transformer.proj_fp32.weight", [8, 4], off1, dtype="float32")
    off2 = v_fp32["offset"] + v_fp32["nbytes"]
    # Valid non-contiguous strided dense view (padded row stride 16 > width 4)
    v_strided = _dense_view("transformer.proj_strided.weight", [8, 4], off2, dtype="float16", stride=[16, 1])
    all_views = [v_fp16, v_fp32, v_strided]

    st_path = tmp_path / "mixed_dense.safetensors"
    torch.manual_seed(17)
    a16, b16 = torch.randn(2, 4), torch.randn(8, 2)
    a32, b32 = torch.randn(2, 4), torch.randn(8, 2)
    as_, bs_ = torch.randn(2, 4), torch.randn(8, 2)
    save_file(
        {
            "transformer.proj_fp16.lora_A.weight": a16,
            "transformer.proj_fp16.lora_B.weight": b16,
            "transformer.proj_fp32.lora_A.weight": a32,
            "transformer.proj_fp32.lora_B.weight": b32,
            "transformer.proj_strided.lora_A.weight": as_,
            "transformer.proj_strided.lora_B.weight": bs_,
        },
        str(st_path),
    )

    # Verify resolve_base_views and _view_tensor_at_va preserve dtypes and non-contiguous stride
    def _fake_tfp(ptr, *, shape, dtype, device, nbytes):
        return torch.zeros(nbytes // dtype.itemsize, dtype=dtype)[: math.prod(shape)].view(shape)

    monkeypatch.setattr(qa, "tensor_from_pointer", _fake_tfp)
    matched = resolve_base_views(load_adapter_patches(st_path), all_views, base_allocs)
    assert [m.dtype for m in matched] == [torch.float16, torch.float32, torch.float16]
    assert matched[2].stride == (16, 1)
    strided_view = _view_tensor_at_va(matched[2], torch.device("cpu"))
    assert isinstance(strided_view, torch.Tensor)
    assert strided_view.shape == (8, 4) and strided_view.stride() == (16, 1) and not strided_view.is_contiguous()

    # Exercise mixed-dtype + strided _apply_dense through export_adapter_core (warmup + capture run _apply_dense twice)
    state = _install_mock_export_env(monkeypatch, base_allocs=base_allocs, all_views=all_views)
    res = export_adapter_core(
        base_core=tmp_path / "base", adapter_source=st_path, publisher=object(), source_profiles=(),
        output_path=tmp_path / "mixed_dense_out",
    )
    assert res["patched_weights"] == 3
    assert set(state["captured_graphs"].keys()) == {"patch_accumulate"}
    assert set(state["captured_buffers"].keys()) == {"adapter_scale"}
    # Warmup + capture ran _apply_dense twice at scale=1.0 on initially zeroed target views
    t_fp16 = state["target_tensors"][0][1]
    t_fp32 = state["target_tensors"][1][1]
    t_strided_raw = state["target_tensors"][2][1].untyped_storage()
    t_strided_full = torch.empty(0, dtype=torch.float16).set_(t_strided_raw, 0, (8, 4), (16, 1))
    assert t_fp16.dtype == torch.float16
    assert torch.allclose(t_fp16.float(), 2.0 * (b16.half().float() @ a16.half().float()), atol=5e-2)
    assert t_fp32.dtype == torch.float32
    assert torch.allclose(t_fp32, 2.0 * (b32 @ a32), atol=1e-4)
    assert torch.allclose(t_strided_full.float(), 2.0 * (bs_.half().float() @ as_.half().float()), atol=5e-2)
    t_strided_pad = torch.empty(0, dtype=torch.float16).set_(t_strided_raw, 4, (7, 12), (16, 1))
    assert torch.equal(t_strided_pad, torch.zeros_like(t_strided_pad))


def test_export_adapter_core_dense_only_lokr_cache_ref_and_error_guards(tmp_path: Path, monkeypatch):
    base_allocs = [{"index": 0, "name": "device-0", "address": 0x800_0000_0000, "nbytes": 1 << 30}]
    q4_views, off1 = _q4_view_pair("transformer.layers[0].attention.to_q", 128, 256, 0)
    dense_view = _dense_view("transformer.x_embedder.weight", [64, 32], off1)
    all_views = q4_views + [dense_view]

    dense_st = tmp_path / "dense_only.safetensors"
    save_file(
        {
            "transformer.x_embedder.lora_A.weight": torch.randn(4, 32),
            "transformer.x_embedder.lora_B.weight": torch.randn(64, 4),
        },
        str(dense_st),
    )

    def _run_export(src: Path, **kw: Any) -> dict[str, Any]:
        return export_adapter_core(
            base_core=tmp_path / "base", adapter_source=src, publisher=object(), source_profiles=(), **kw
        )

    # 1. Packed form without --output fails closed
    with pytest.raises(UsageError, match="packed adapter export requires --output"):
        _run_export(dense_st, output_path=None, core_cache=tmp_path / "cache", form="packed")

    # 2. Dense-only export via core_cache writes lossless encoded cache key + ref file
    state = _install_mock_export_env(monkeypatch, base_allocs=base_allocs, all_views=all_views)
    cache_dir = tmp_path / "core_cache"
    res = _run_export(dense_st, output_path=None, core_cache=cache_dir, adapter_name="org/dense_01")
    prep = state["prepared"]
    assert prep.closed is True
    assert set(state["captured_graphs"].keys()) == {"patch_accumulate"}
    assert set(state["captured_buffers"].keys()) == {"adapter_scale"}
    assert prep.export_zero_ranges == ()
    assert "staging_buffer" not in prep.server_config["adapter"]
    ref_file = cache_dir / "adapters" / "refs" / "org_2Fdense_5F01"
    assert ref_file.is_file()
    entry_id = ref_file.read_text(encoding="utf-8").strip()
    assert Path(res["path"]) == cache_dir / "adapters" / "org_2Fdense_5F01" / entry_id

    # 3. LoKR export through export_adapter_core
    lokr_st = tmp_path / "lokr.safetensors"
    save_file(
        {
            "transformer.layers.0.attention.to_q.lokr_w1": torch.randn(4, 4),
            "transformer.layers.0.attention.to_q.lokr_w2": torch.randn(32, 64),
        },
        str(lokr_st),
    )
    state_lokr = _install_mock_export_env(monkeypatch, base_allocs=base_allocs, all_views=all_views)
    _run_export(lokr_st, output_path=tmp_path / "lokr_out")
    assert set(state_lokr["captured_graphs"].keys()) == {"patch_begin_0", "patch_accumulate_0", "patch_commit_0"}

    # 4. Existing destination fails with FileExistsError
    existing = tmp_path / "already_exists"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        _run_export(dense_st, output_path=existing)

    # 5. TP != 1 base core fails closed
    _install_mock_export_env(monkeypatch, base_allocs=base_allocs, all_views=all_views, tensor_parallel=2)
    with pytest.raises(UsageError, match="supports TP=1"):
        _run_export(dense_st, output_path=tmp_path / "tp2_out")

    # 6. Mid-capture exception resets already-captured graphs BEFORE storage.__exit__
    fail_state = _install_mock_export_env(monkeypatch, base_allocs=base_allocs, all_views=all_views, fail_on_capture_idx=1)
    with pytest.raises(RuntimeError, match="simulated mid-capture failure"):
        _run_export(lokr_st, output_path=tmp_path / "fail_capture_out")
    assert fail_state["graphs"][0].reset_called is True
    assert fail_state["events"].index("graph_reset_0") < fail_state["events"].index("storage_exit")

    # 7. Actionable error when installed CoreStorage rejects SM87 window below default floor
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=True, major=8, minor=7)
    )
    _install_mock_export_env(
        monkeypatch,
        base_allocs=[{"index": 0, "name": "device-0", "address": 0x12_0000_0000, "nbytes": 1 << 30}],
        all_views=all_views,
        storage_init_error=ValueError("device window below 0x4000000000"),
    )
    with pytest.raises(PreparationError, match="SM87 EXTERNAL_FLOOR"):
        _run_export(dense_st, output_path=tmp_path / "sm87_floor_err")


# ---------------------------------------------------------------------------
# 4. Checkpoint Resolution, Full CLI Parsing, & Zero-Torch Subcommand Discovery
# ---------------------------------------------------------------------------


def test_resolve_adapter_checkpoint_local_paths_and_errors(tmp_path: Path):
    f_one = tmp_path / "single.safetensors"
    f_one.write_bytes(b"")
    p, name = resolve_adapter_checkpoint(f_one)
    assert p == f_one.resolve() and name == "single"

    bad_ext = tmp_path / "weights.bin"
    bad_ext.write_bytes(b"")
    with pytest.raises(UsageError, match=r"must be \.safetensors"):
        resolve_adapter_checkpoint(bad_ext)

    d_one = tmp_path / "dir_one"
    d_one.mkdir()
    (d_one / "adapter_model.safetensors").write_bytes(b"")
    p, name = resolve_adapter_checkpoint(d_one)
    assert p == (d_one / "adapter_model.safetensors").resolve() and name == "dir_one"

    d_two = tmp_path / "dir_two"
    d_two.mkdir()
    (d_two / "a.safetensors").write_bytes(b"")
    (d_two / "b.safetensors").write_bytes(b"")
    with pytest.raises(UsageError, match="pass --weight-name"):
        resolve_adapter_checkpoint(d_two)
    p, name = resolve_adapter_checkpoint(d_two, filename="b.safetensors")
    assert p == (d_two / "b.safetensors").resolve() and name == "b"
    with pytest.raises(UsageError, match="not found"):
        resolve_adapter_checkpoint(d_two, filename="missing.safetensors")
    with pytest.raises(UsageError, match=r"must be \.safetensors"):
        resolve_adapter_checkpoint(d_two, filename="weights.bin")

    for bad_source in (tmp_path / "nonexistent_adapter_name", "nonexistent_adapter_name", "./missing/adapter"):
        with pytest.raises(UsageError, match="does not exist and is not a Hugging Face repo ID"):
            resolve_adapter_checkpoint(bad_source)


def test_resolve_adapter_checkpoint_hf_retry_and_peft_adapter_config(tmp_path: Path, monkeypatch):
    # A5: non-.safetensors --weight-name fails closed for HF repo IDs too
    with pytest.raises(UsageError, match=r"must be \.safetensors"):
        resolve_adapter_checkpoint("org/peft-lora", filename="adapter_model.bin")

    # A3: partial local snapshot (no .safetensors) retries online snapshot_download with adapter_config.json
    partial_dir = tmp_path / "partial_snap"
    partial_dir.mkdir()
    (partial_dir / "README.md").write_text("partial cache", encoding="utf-8")

    online_dir = tmp_path / "online_snap"
    online_dir.mkdir()
    st_online = online_dir / "adapter_model.safetensors"
    save_file(
        {
            "base_model.model.transformer.layers.0.attention.to_q.lora_A.default.weight": torch.randn(16, 256),
            "base_model.model.transformer.layers.0.attention.to_q.lora_B.default.weight": torch.randn(128, 16),
        },
        str(st_online),
    )
    (online_dir / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 32, "use_rslora": False, "use_dora": False, "alpha_pattern": {}}),
        encoding="utf-8",
    )

    calls: list[dict[str, Any]] = []
    dl_calls: list[tuple[str, str]] = []

    def _fake_snapshot_download(*, repo_id, allow_patterns, cache_dir, local_files_only=False):
        calls.append({"repo_id": repo_id, "allow_patterns": list(allow_patterns), "local_files_only": local_files_only})
        return str(partial_dir if local_files_only else online_dir)

    def _fake_hf_hub_download(*, repo_id, filename, cache_dir):
        dl_calls.append((repo_id, filename))
        if filename.endswith("adapter_config.json"):
            return str(online_dir / "adapter_config.json")
        return str(st_online)

    class _FakeHfApi:
        def list_repo_files(self, repo_id: str) -> list[str]:
            return ["a.safetensors", "b.safetensors"]

    fake_hub = SimpleNamespace(
        HfApi=_FakeHfApi,
        hf_hub_download=_fake_hf_hub_download,
        snapshot_download=_fake_snapshot_download,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    resolved_path, resolved_name = resolve_adapter_checkpoint("org/peft-lora", hub_cache=tmp_path / "hub")
    assert resolved_name == "org/peft-lora"
    assert resolved_path == st_online.parent.resolve() / st_online.name
    assert len(calls) == 2
    assert calls[0]["local_files_only"] is True
    assert calls[1]["local_files_only"] is False
    assert set(calls[0]["allow_patterns"]) == {"*.safetensors", "adapter_config.json"}

    # A4: PEFT adapter_config.json supplies lora_alpha fallback when safetensors header lacks "alpha"
    patches = load_adapter_patches(resolved_path)
    assert len(patches) == 1 and patches[0].alpha_scale == pytest.approx(32.0 / 16.0)

    # Explicit --weight-name on HF downloads weight and best-effort sibling adapter_config.json
    p_named, name_named = resolve_adapter_checkpoint("org/peft-lora", filename="adapter_model.safetensors")
    assert name_named == "org/peft-lora" and p_named == st_online.parent.resolve() / st_online.name
    assert ("org/peft-lora", "adapter_model.safetensors") in dl_calls
    assert ("org/peft-lora", "adapter_config.json") in dl_calls

    # Safetensors header "alpha" takes precedence over adapter_config.json lora_alpha
    hdr_dir = tmp_path / "hdr_override"
    hdr_dir.mkdir()
    st_hdr = hdr_dir / "adapter_model.safetensors"
    save_file(
        {"m.lora_A.weight": torch.randn(16, 32), "m.lora_B.weight": torch.randn(32, 16)},
        str(st_hdr),
        metadata={"alpha": "8"},
    )
    (hdr_dir / "adapter_config.json").write_text(json.dumps({"lora_alpha": 32}), encoding="utf-8")
    assert load_adapter_patches(st_hdr)[0].alpha_scale == pytest.approx(8.0 / 16.0)

    # A4 fail-closed: reject use_rslora, use_dora, non-empty alpha_pattern (even with header alpha), & invalid lora_alpha/JSON
    for bad_cfg, pattern in (
        ({"lora_alpha": 16, "use_rslora": True}, "use_rslora"),
        ({"lora_alpha": 16, "use_dora": True}, "use_dora"),
        ({"lora_alpha": 16, "alpha_pattern": {"to_q": 8}}, "alpha_pattern"),
    ):
        (hdr_dir / "adapter_config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(UsageError, match=pattern):
            load_adapter_patches(st_hdr)

    for bad_cfg, pattern in (
        ({"lora_alpha": True}, "lora_alpha"),
        ({"lora_alpha": "bad"}, "lora_alpha"),
    ):
        (online_dir / "adapter_config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(UsageError, match=pattern):
            load_adapter_patches(st_online)

    (online_dir / "adapter_config.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(UsageError, match="invalid adapter_config.json"):
        load_adapter_patches(st_online)

    # HF repo with 0 safetensors after online download fails closed listing repo files
    empty_snap = tmp_path / "empty_snap"
    empty_snap.mkdir()
    fake_hub.snapshot_download = lambda **kw: str(empty_snap)
    with pytest.raises(UsageError, match="pass --weight-name"):
        resolve_adapter_checkpoint("org/multi-lora")


def test_cli_export_adapter_all_flags_dispatch_and_zero_torch_help(tmp_path: Path, monkeypatch, capsys):
    args = parse_args([
        "export-adapter",
        "--config", str(tmp_path / "flare.toml"),
        "--base-core", "/tmp/base-core",
        "--adapter", "org/z-image-lora",
        "--name", "style-v1",
        "--weight-name", "lora_fp16.safetensors",
        "--default-scale", "0.75",
        "--output", str(tmp_path / "out_core"),
        "--form", "packed",
        "--deployment", "dep-0",
        "--gpu", "1",
        "--official-source", "https://example.invalid/repo",
        "--publisher-key", str(tmp_path / "k1.toml"),
        "--publisher-key", str(tmp_path / "k2.toml"),
        "--development-publisher", str(tmp_path / "dev.toml"),
    ])
    assert args.command == "export-adapter"
    assert args.config == tmp_path / "flare.toml"
    assert args.base_core == "/tmp/base-core"
    assert args.adapter == "org/z-image-lora"
    assert args.name == "style-v1"
    assert args.weight_name == "lora_fp16.safetensors"
    assert args.default_scale == pytest.approx(0.75)
    assert args.output == tmp_path / "out_core"
    assert args.form == "packed"
    assert args.deployment == "dep-0"
    assert args.gpu == 1
    assert args.official_source == "https://example.invalid/repo"
    assert args.publisher_keys == [tmp_path / "k1.toml", tmp_path / "k2.toml"]
    assert args.development_publisher == tmp_path / "dev.toml"

    # Dispatch through cli_main(["export-adapter", ...]) with monkeypatched export_adapter_core
    import ignition.cli.config as cfg_mod
    import ignition.cli.publishing as pub_mod
    import ignition.cli.serve as serve_mod

    called: dict[str, Any] = {}
    fake_cfg = SimpleNamespace(directory=lambda key: tmp_path / key)
    monkeypatch.setattr(cfg_mod.Configuration, "load", classmethod(lambda cls, path: fake_cfg))
    monkeypatch.setattr(serve_mod, "signing_publisher", lambda cfg, a: "pub-handle")
    monkeypatch.setattr(pub_mod, "public_profiles", lambda a, cfg: ({"id": "p"},))

    def _fake_export(**kwargs):
        called.update(kwargs)
        return {"adapter_name": "style-v1", "path": str(kwargs["output_path"]), "patched_weights": 2, "touched_bytes": 2 * 1024 * 1024}

    monkeypatch.setattr(qa, "export_adapter_core", _fake_export)
    rc = cli_main([
        "export-adapter", "--base-core", "/tmp/base-core", "--adapter", "org/z-image-lora",
        "--name", "style-v1", "--weight-name", "w.safetensors", "--output", str(tmp_path / "out"),
        "--form", "packed", "--deployment", "d0", "--gpu", "0", "--default-scale", "0.5",
    ])
    assert rc == 0
    assert called["adapter_name"] == "style-v1"
    assert called["weight_name"] == "w.safetensors"
    assert called["form"] == "packed"
    assert called["deployment"] == "d0"
    assert called["default_scale"] == pytest.approx(0.5)
    assert "Exported adapter 'style-v1'" in capsys.readouterr().out

    script = (
        "import sys\n"
        "from hyperflare_jetson_recipes.cli import main\n"
        "try:\n"
        "    main(['export-adapter', '--help'])\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0\n"
        "forbidden = {'torch', 'triton', 'diffusers', 'transformers', 'safetensors', 'b12x'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "export-adapter" in proc.stdout


# ---------------------------------------------------------------------------
# 5. CUDA-Guarded SM87 Triton Kernel, Zero-MEMCPY Graph Capture, & IMMA Parity
# ---------------------------------------------------------------------------


def _inspect_cuda_graph_node_types(graph: torch.cuda.CUDAGraph) -> list[int]:
    """Query CUDA driver node types for a captured CUDAGraph (`1 == MEMCPY`)."""
    raw_graph = graph.raw_cuda_graph()
    loaders = ((ctypes.WinDLL, ("nvcuda.dll",)) if sys.platform == "win32" else (ctypes.CDLL, ("libcuda.so.1", "libcuda.so")))
    loader, names = loaders
    for lib_name in names:
        try:
            lib = loader(lib_name)
        except OSError:
            continue
        get_nodes = lib.cuGraphGetNodes
        get_nodes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        get_nodes.restype = ctypes.c_int
        get_type = lib.cuGraphNodeGetType
        get_type.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        get_type.restype = ctypes.c_int
        num = ctypes.c_size_t(0)
        assert get_nodes(ctypes.c_void_p(raw_graph), None, ctypes.byref(num)) == 0
        arr = (ctypes.c_void_p * num.value)()
        assert get_nodes(ctypes.c_void_p(raw_graph), arr, ctypes.byref(num)) == 0
        node_types: list[int] = []
        for idx in range(num.value):
            nt = ctypes.c_int(-1)
            assert get_type(arr[idx], ctypes.byref(nt)) == 0
            node_types.append(int(nt.value))
        return node_types
    raise RuntimeError("CUDA driver library not available to inspect CUDA graph node types")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("scale_dtype", (torch.float16, torch.bfloat16))
def test_cuda_triton_q4_g128_matches_cpu_bit_exact_and_poisoned_staging(scale_dtype: torch.dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(41)
    out_f, in_f = 131, 384
    w0 = torch.randn((out_f, in_f), dtype=torch.float32) * 0.08
    w0[0, :128] = 0.0  # all-zero base group exercises ~valid_old expansion on GPU
    qs_cpu, scales_cpu = pack_q4_g128(w0, scale_dtype=scale_dtype, mse_clip=True)

    # Zero-scale retention on GPU
    qs_g0, sc_g0 = qs_cpu.to(device), scales_cpu.to(device)
    delta_cpu = torch.randn((out_f, in_f), dtype=torch.bfloat16) * 0.04
    _apply_q4_g128_patch_inplace(qs_g0, sc_g0, delta_cpu.to(device), torch.tensor([0.0], device=device))
    assert torch.equal(qs_g0.cpu(), qs_cpu)
    assert torch.equal(sc_g0.cpu(), scales_cpu)

    # Isolate begin bit-exactness with NaN-poisoned staging, then commit identical FP32 staging
    # including zero-scale group, large-delta scale expansion (needs_new), and +inf old_s recovery.
    seed = _q4_commit_seed("cuda_parity_target")
    qs_ref, sc_ref = qs_cpu.clone(), scales_cpu.clone()
    qs_gpu, sc_gpu = qs_cpu.to(device), scales_cpu.to(device)

    st_ref = torch.full((out_f, in_f), float("nan"), dtype=torch.float32)
    st_gpu = torch.full((out_f, in_f), float("nan"), dtype=torch.float32, device=device)
    _q4_g128_begin_to_staging(qs_ref, sc_ref, st_ref)
    _q4_g128_begin_to_staging(qs_gpu, sc_gpu, st_gpu)
    torch.cuda.synchronize(device)
    assert not torch.isnan(st_gpu).any()
    assert torch.equal(st_gpu.cpu(), st_ref)

    delta_pre = torch.randn((out_f, in_f), dtype=torch.bfloat16) * 0.05
    delta_pre[0, :128] = 0.25  # expands all-zero group
    delta_pre[1, 128:256] = 2.0  # triggers needs_new scale expansion on non-zero group
    st_ref.add_(delta_pre.float())
    st_gpu.copy_(st_ref.to(device))
    sc_ref[2, 0] = float("inf")  # exercises +inf old_s rejection on CPU and GPU
    sc_gpu[2, 0] = float("inf")

    _q4_g128_commit_from_staging(st_ref, qs_ref, sc_ref, seed=seed)
    _q4_g128_commit_from_staging(st_gpu, qs_gpu, sc_gpu, seed=seed)
    torch.cuda.synchronize(device)
    assert torch.isfinite(sc_gpu.float()).all()
    assert sc_gpu[0, 0].item() > 0.0
    assert sc_gpu[1, 1].item() > scales_cpu[1, 1].item() * 2.0
    assert torch.equal(qs_gpu.cpu(), qs_ref)
    assert torch.equal(sc_gpu.cpu(), sc_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_graph_capture_has_zero_memcpy_nodes_and_q4_imma_parity():
    device = torch.device("cuda:0")
    torch.manual_seed(59)
    out_f, in_f = 256, 256
    w0 = torch.randn((out_f, in_f), dtype=torch.float32) * 0.08
    qs_base, scales_base = quantize_tensor_to_q4_g128(w0, mse_clip=True)
    qs_gpu, sc_gpu = qs_base.to(device), scales_base.to(device)
    dense_base = torch.randn((64, 64), dtype=torch.bfloat16, device=device) * 0.05
    dense_w = dense_base.clone()
    conv_base = torch.randn((16, 12, 3, 3), dtype=torch.bfloat16, device=device) * 0.05
    conv_w = conv_base.clone()

    a1 = torch.randn((8, in_f), dtype=torch.bfloat16, device=device) * 0.05
    b1 = torch.randn((out_f, 8), dtype=torch.bfloat16, device=device) * 0.05
    w1_a = torch.randn((4, 2), dtype=torch.bfloat16, device=device) * 0.08
    w1_b = torch.randn((2, 4), dtype=torch.bfloat16, device=device) * 0.08
    w2_a = torch.randn((64, 4), dtype=torch.bfloat16, device=device) * 0.08
    w2_b = torch.randn((4, 64), dtype=torch.bfloat16, device=device) * 0.08
    da = torch.randn((4, 64), dtype=torch.bfloat16, device=device) * 0.05
    db = torch.randn((64, 4), dtype=torch.bfloat16, device=device) * 0.05
    la4 = torch.randn((4, 12, 3, 3), dtype=torch.bfloat16, device=device) * 0.05
    lb4 = torch.randn((16, 4, 1, 1), dtype=torch.bfloat16, device=device) * 0.05
    tw1 = torch.randn((2, 2), dtype=torch.bfloat16, device=device) * 0.05
    t2 = torch.randn((3, 4, 3, 3), dtype=torch.bfloat16, device=device) * 0.05
    tw2_a = torch.randn((8, 3), dtype=torch.bfloat16, device=device) * 0.05
    tw2_b = torch.randn((6, 4), dtype=torch.bfloat16, device=device) * 0.05

    scale_buf = torch.tensor([0.8], dtype=torch.float32, device=device)
    staging = torch.empty((out_f, in_f), dtype=torch.float32, device=device)
    seed = _q4_commit_seed("graph_capture_target")

    ops = {
        "begin": lambda: _q4_g128_begin_to_staging(qs_gpu, sc_gpu, staging),
        "acc_lora": lambda: staging.addcmul_(_compute_delta("lora_2d", (a1, b1)), scale_buf),
        "acc_lokr_factor": lambda: staging.addcmul_(_compute_delta("lokr_2_factor", (w1_a, w1_b, w2_a, w2_b)), scale_buf),
        "commit": lambda: _q4_g128_commit_from_staging(staging, qs_gpu, sc_gpu, seed=seed),
        "dense_lora": lambda: dense_w.addcmul_(_compute_delta("lora_2d", (da, db)), scale_buf.to(dense_w.dtype)),
        "dense_lora4d": lambda: conv_w.addcmul_(_compute_delta("lora_4d", (la4, lb4), conv_w.shape), scale_buf.to(conv_w.dtype)),
        "dense_tucker": lambda: conv_w.addcmul_(_compute_delta("lokr_1_tucker", (tw1, t2, tw2_a, tw2_b)), scale_buf.to(conv_w.dtype)),
    }

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        for fn in ops.values():
            fn()
    stream.synchronize()

    qs_gpu.copy_(qs_base.to(device))
    sc_gpu.copy_(scales_base.to(device))
    dense_w.copy_(dense_base)
    conv_w.copy_(conv_base)
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    for label, fn in ops.items():
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g, stream=stream):
            fn()
        graphs[label] = g
    torch.cuda.synchronize(device)

    for label, g in graphs.items():
        node_types = _inspect_cuda_graph_node_types(g)
        assert len(node_types) >= 1, f"{label} graph captured 0 nodes"
        assert 1 not in node_types, f"{label} graph contains forbidden CU_GRAPH_NODE_TYPE_MEMCPY: {node_types}"

    # Replay at scale == 0.0 must preserve exact base bits for Q4, 2-D dense, 4-D conv LoRA, and Tucker LoKR
    qs_gpu.copy_(qs_base.to(device))
    sc_gpu.copy_(scales_base.to(device))
    dense_w.copy_(dense_base)
    conv_w.copy_(conv_base)
    scale_buf.fill_(0.0)
    graphs["begin"].replay()
    graphs["acc_lora"].replay()
    graphs["acc_lokr_factor"].replay()
    graphs["commit"].replay()
    graphs["dense_lora"].replay()
    graphs["dense_lora4d"].replay()
    graphs["dense_tucker"].replay()
    torch.cuda.synchronize(device)
    assert torch.equal(qs_gpu.cpu(), qs_base)
    assert torch.equal(sc_gpu.cpu(), scales_base)
    assert torch.equal(dense_w, dense_base)
    assert torch.equal(conv_w, conv_base)

    # Dense 2-D, 4-D LoRA, and Tucker LoKR replays with nonzero scale match reference
    scale_buf.fill_(0.8)
    graphs["dense_lora"].replay()
    torch.cuda.synchronize(device)
    assert torch.allclose(dense_w.float(), dense_base.float() + 0.8 * torch.mm(db, da).float(), atol=2e-2)

    conv_w.copy_(conv_base)
    graphs["dense_lora4d"].replay()
    torch.cuda.synchronize(device)
    assert torch.allclose(
        conv_w.float(), conv_base.float() + 0.8 * _compute_delta("lora_4d", (la4, lb4), conv_w.shape).float(), atol=2e-2
    )

    conv_w.copy_(conv_base)
    graphs["dense_tucker"].replay()
    torch.cuda.synchronize(device)
    assert torch.allclose(
        conv_w.float(), conv_base.float() + 0.8 * _compute_delta("lokr_1_tucker", (tw1, t2, tw2_a, tw2_b)).float(), atol=2e-2
    )

    # Stacked 2-adapter Q4 replay (LoRA + factorized LoKR) against Q4G128Linear IMMA on SM80+
    major, _ = torch.cuda.get_device_capability(device)
    if major < 8:
        pytest.skip("Q4G128Linear IMMA GEMM requires SM80+")
    qs_gpu.copy_(qs_base.to(device))
    sc_gpu.copy_(scales_base.to(device))
    linear = Q4G128Linear(qs_gpu, sc_gpu, out_f, in_f)
    x = torch.randn((4, in_f), dtype=torch.bfloat16, device=device)

    deq_before = _dequant(qs_gpu, sc_gpu)
    y_before = linear(x).float()
    graphs["begin"].replay()
    graphs["acc_lora"].replay()
    graphs["acc_lokr_factor"].replay()
    graphs["commit"].replay()
    torch.cuda.synchronize(device)
    y_after = linear(x).float()
    deq_after = _dequant(qs_gpu, sc_gpu)

    ref_after = torch.mm(x.float(), deq_after.t())
    imma_rel_err = (y_after - ref_after).norm().item() / ref_after.norm().item()
    assert imma_rel_err < 0.02, f"Q4G128Linear IMMA forward rel_err too high: {imma_rel_err:.4f}"

    deq_delta = deq_after - deq_before
    ref_delta = torch.mm(x.float(), deq_delta.t())
    actual_delta = y_after - y_before
    imma_delta_rel_err = (actual_delta - ref_delta).norm().item() / ref_delta.norm().item()
    assert imma_delta_rel_err < 0.05, (
        f"Q4G128Linear stacked IMMA delta rel_err vs committed Q4 weights too high: {imma_delta_rel_err:.4f}"
    )

    d_total = 0.8 * (
        _compute_delta("lora_2d", (a1, b1)).float()
        + _compute_delta("lokr_2_factor", (w1_a, w1_b, w2_a, w2_b)).float()
    )
    proj_gain = ((deq_delta * d_total).sum() / (d_total * d_total).sum()).item()
    assert 0.85 <= proj_gain <= 1.15, (
        f"Q4 stochastic-rounding projection gain out of range: {proj_gain:.4f}"
    )
