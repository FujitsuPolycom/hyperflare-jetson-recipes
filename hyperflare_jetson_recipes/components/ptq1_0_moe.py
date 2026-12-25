# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 native packed PTQ1_0 (28 B / 128 weights) Top-K MoE component."""

from __future__ import annotations

from functools import lru_cache
import importlib
import os
from pathlib import Path
import platform
import torch
from torch.utils.cpp_extension import load as load_cpp_extension


@lru_cache(maxsize=1)
def _ptq1_moe_ext():
    try:
        return importlib.import_module("hyperflare_ptq1_0_moe_cuda")
    except ImportError:
        pass
    src = Path(__file__).resolve().parents[1] / "csrc" / "ptq1_0_moe_ops.cu"
    extra_cuda_cflags = ["-O3", "--use_fast_math", "-std=c++20"]
    if platform.machine().lower() in ("aarch64", "arm64") or "aarch64" in os.environ.get("CXX", "").lower():
        extra_cuda_cflags.append("-Xcompiler=-mno-outline-atomics")
    return load_cpp_extension(
        name="hyperflare_ptq1_0_moe_cuda",
        sources=[str(src)],
        extra_cuda_cflags=extra_cuda_cflags,
        verbose=False,
    )


def q8_128_moe_bytes(num_rows: int, K: int) -> int:
    """Byte size of MoE Q8_128 buffer (128 B data + 8 B float2 {d, bias} per 128-elem block)."""
    return num_rows * (K // 128) * 136


DEFAULT_PREFILL_V35_FLAGS = 3  # bit0=MaxShared, bit1=V3_Adapt_16_32 (bit-exact real-silicon winner on Base_P1)
SCALE_MODE_FP16 = 0
SCALE_MODE_U8_AFFINE = 1
SCALE_MODE_U4_AFFINE = 2


def moe_max_tiles(M: int, K_top: int, num_experts: int, bm: int) -> int:
    """Tight CUDA-graph-safe upper bound on active (expert, M-tile) blocks."""
    total = M * K_top
    return min(total, (total + num_experts * (bm - 1)) // bm)


def moe_max_adaptive_tiles(M: int, K_top: int, num_experts: int) -> tuple[int, int]:
    """Tight CUDA-graph-safe upper bounds (max_t16, max_t32) for adaptive 16/32 bucketing."""
    total = M * K_top
    return max(1, min(num_experts, total)), max(1, total // 17)


def moe_max_adaptive_tiles_3b(M: int, K_top: int, num_experts: int) -> tuple[int, int, int]:
    """Tight CUDA-graph-safe upper bounds (max_t16, max_t32, max_t64) for adaptive 16/32/64 bucketing."""
    total = M * K_top
    return (
        max(1, min(num_experts, total)),
        max(1, min(num_experts, total // 17)),
        # Each expert can leave at most 31 rows unused in one final 64-row tile.
        max(1, min(total // 33, (total + 31 * num_experts) // 64)),
    )


@torch.library.custom_op("bonsai::fwht_128_bf16", mutates_args=("dst",))
def op_fwht_128_bf16(
    src: torch.Tensor, signs: torch.Tensor | None, inverse: bool, dst: torch.Tensor
) -> None:
    _ptq1_moe_ext().fwht_128_bf16(src, signs, inverse, dst)


@torch.library.custom_op("bonsai::pack_ptq1_0_from_trits", mutates_args=("out_ptq1",))
def op_pack_ptq1_0_from_trits(
    trits: torch.Tensor, scales: torch.Tensor, out_ptq1: torch.Tensor
) -> None:
    _ptq1_moe_ext().pack_ptq1_0_from_trits(trits, scales, out_ptq1)


@torch.library.custom_op("bonsai::quantize_pack_ptq1_0_bf16", mutates_args=("out_ptq1",))
def op_quantize_pack_ptq1_0_bf16(
    w_bf16: torch.Tensor, use_fwht128: bool, signs: torch.Tensor | None, out_ptq1: torch.Tensor
) -> None:
    _ptq1_moe_ext().quantize_pack_ptq1_0_bf16(w_bf16, use_fwht128, signs, out_ptq1)


@torch.library.custom_op("bonsai::dequantize_ptq1_0_moe_bf16", mutates_args=("out_bf16",))
def op_dequantize_ptq1_0_moe_bf16(w_ptq1: torch.Tensor, out_bf16: torch.Tensor) -> None:
    _ptq1_moe_ext().dequantize_ptq1_0_bf16(w_ptq1, out_bf16)


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_decode_bf16",
    mutates_args=("q8_in", "inter_bf16", "q8_inter", "down_slot", "out"),
)
def op_moe_ptq1_0_decode_bf16(
    x: torch.Tensor,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    w13_mode: int,
    w2_mode: int,
    q8_in: torch.Tensor,
    inter_bf16: torch.Tensor,
    q8_inter: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
    skip_quant_in: bool = False,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_decode_bf16(
        x, w13_bank, w2_bank, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128,
        gate_softcap, up_softcap, w13_mode, w2_mode,
        q8_in, inter_bf16, q8_inter, down_slot, out, skip_quant_in,
    )


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_grouped_decode_bf16",
    mutates_args=(
        "sorted_slot_ids", "tile_expert", "tile_start", "tile_len",
        "q8_in", "inter_bf16", "q8_inter", "down_slot", "out",
    ),
)
def op_moe_ptq1_0_grouped_decode_bf16(
    x: torch.Tensor,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    chunk_mode: int,
    sorted_slot_ids: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_len: torch.Tensor,
    q8_in: torch.Tensor,
    inter_bf16: torch.Tensor,
    q8_inter: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
    skip_quant_in: bool = False,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_grouped_decode_bf16(
        x, w13_bank, w2_bank, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128,
        gate_softcap, up_softcap, chunk_mode,
        sorted_slot_ids, tile_expert, tile_start, tile_len,
        q8_in, inter_bf16, q8_inter, down_slot, out, skip_quant_in,
    )


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_prefill_bf16",
    mutates_args=(
        "sorted_slot_ids", "tile_expert", "tile_start", "tile_len",
        "q8_in_tc", "inter_sorted", "q8_inter_tc", "down_slot", "out",
    ),
)
def op_moe_ptq1_0_prefill_bf16(
    x: torch.Tensor,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    bm: int,
    sorted_slot_ids: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_len: torch.Tensor,
    q8_in_tc: torch.Tensor,
    inter_sorted: torch.Tensor,
    q8_inter_tc: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
    skip_quant_in: bool = False,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_prefill_bf16(
        x, w13_bank, w2_bank, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128,
        gate_softcap, up_softcap, bm,
        sorted_slot_ids, tile_expert, tile_start, tile_len,
        q8_in_tc, inter_sorted, q8_inter_tc, down_slot, out, skip_quant_in,
    )


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_prefill_v35_bf16",
    mutates_args=(
        "sorted_slot_ids",
        "t16_expert", "t16_start", "t16_len",
        "t32_expert", "t32_start", "t32_len",
        "q8_in_tc", "inter_sorted", "q8_inter_tc", "reduce_buf", "out",
    ),
)
def op_moe_ptq1_0_prefill_v35_bf16(
    x: torch.Tensor,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    bm: int,
    mode_flags: int,
    sorted_slot_ids: torch.Tensor,
    t16_expert: torch.Tensor,
    t16_start: torch.Tensor,
    t16_len: torch.Tensor,
    t32_expert: torch.Tensor,
    t32_start: torch.Tensor,
    t32_len: torch.Tensor,
    q8_in_tc: torch.Tensor,
    inter_sorted: torch.Tensor,
    q8_inter_tc: torch.Tensor,
    reduce_buf: torch.Tensor,
    out: torch.Tensor,
    skip_quant_in: bool = False,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_prefill_v35_bf16(
        x, w13_bank, w2_bank, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128,
        gate_softcap, up_softcap, bm, mode_flags,
        sorted_slot_ids,
        t16_expert, t16_start, t16_len,
        t32_expert, t32_start, t32_len,
        q8_in_tc, inter_sorted, q8_inter_tc, reduce_buf, out, skip_quant_in,
    )


def fwht_128(
    x: torch.Tensor,
    signs: torch.Tensor | None = None,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    out = torch.empty_like(x)
    op_fwht_128_bf16(x.contiguous(), signs, inverse, out)
    return out


def pack_ptq1_0_from_trits(trits: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack exact int8 trits in {-1, 0, +1} and fp16 scales into native block_ptq1_0 bytes."""
    shape = (*trits.shape[:-1], (trits.shape[-1] // 128) * 28)
    out = torch.empty(shape, dtype=torch.uint8, device=trits.device)
    op_pack_ptq1_0_from_trits(trits.contiguous(), scales.contiguous(), out)
    return out


def quantize_pack_ptq1_0(
    w_bf16: torch.Tensor,
    *,
    use_fwht128: bool = False,
    signs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantize BF16 weight tensor (+ optional FWHT-128) into native block_ptq1_0 bytes."""
    shape = (*w_bf16.shape[:-1], (w_bf16.shape[-1] // 128) * 28)
    out = torch.empty(shape, dtype=torch.uint8, device=w_bf16.device)
    op_quantize_pack_ptq1_0_bf16(w_bf16.contiguous(), use_fwht128, signs, out)
    return out


def dequantize_ptq1_0(w_ptq1: torch.Tensor) -> torch.Tensor:
    """Dequantize native block_ptq1_0 bytes back to BF16."""
    shape = (*w_ptq1.shape[:-1], (w_ptq1.shape[-1] // 28) * 128)
    out = torch.empty(shape, dtype=torch.bfloat16, device=w_ptq1.device)
    op_dequantize_ptq1_0_moe_bf16(w_ptq1.contiguous(), out)
    return out



@torch.library.custom_op("bonsai::repack_b4_w13_into", mutates_args=("dst_q26", "dst_scales"))
def op_repack_b4_w13_into(
    w13_bank: torch.Tensor, dst_q26: torch.Tensor, dst_scales: torch.Tensor, layout_mode: int = 1
) -> None:
    _ptq1_moe_ext().repack_b4_w13_into(w13_bank, dst_q26, dst_scales, layout_mode)


@torch.library.custom_op("bonsai::repack_b4_w2_into", mutates_args=("dst_q26", "dst_scales"))
def op_repack_b4_w2_into(
    w2_bank: torch.Tensor, dst_q26: torch.Tensor, dst_scales: torch.Tensor, layout_mode: int = 1
) -> None:
    _ptq1_moe_ext().repack_b4_w2_into(w2_bank, dst_q26, dst_scales, layout_mode)


def extract_ptq1_0_scales(bank: torch.Tensor) -> torch.Tensor:
    """View the FP16 scale header (bytes 26..27 of each 28-byte block_ptq1_0) without copying."""
    if bank.dtype != torch.uint8 or bank.ndim < 2 or int(bank.shape[-1]) % 28 != 0:
        raise ValueError(f"Expected uint8 block_ptq1_0 tensor with trailing dim % 28 == 0, got {bank.dtype} {tuple(bank.shape)}")
    blocks = bank.reshape(*bank.shape[:-1], int(bank.shape[-1]) // 28, 28)
    return blocks[..., 26:28].contiguous().view(torch.float16).squeeze(-1)


def quantize_pack_b4b10_scales(
    raw_scales: torch.Tensor,
    scale_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize per-expert PTQ1_0 group scales into packed b4b_10_u8s (int16) or b4b_10_u4s (uint8) + [E, 2] affine headers."""
    mode = int(scale_mode)
    if mode not in (SCALE_MODE_U8_AFFINE, SCALE_MODE_U4_AFFINE):
        raise ValueError(f"Unsupported scale_mode={scale_mode!r}; expected {SCALE_MODE_U8_AFFINE} or {SCALE_MODE_U4_AFFINE}")
    if raw_scales.ndim < 2:
        raise ValueError(f"raw_scales must have shape [E, ...], got {tuple(raw_scales.shape)}")
    if not torch.isfinite(raw_scales).all():
        raise ValueError("MoE block_ptq1_0 scales must be finite")

    num_experts = int(raw_scales.shape[0])
    flat_f32 = raw_scales.to(torch.float32).reshape(num_experts, -1)
    if int(flat_f32.shape[1]) == 0 or int(flat_f32.shape[1]) % 2 != 0:
        raise ValueError(f"Per-expert group count must be positive and even, got {int(flat_f32.shape[1])}")

    s_min = flat_f32.amin(dim=1)
    s_max = flat_f32.amax(dim=1)
    device = raw_scales.device

    if mode == SCALE_MODE_U8_AFFINE:
        step = torch.where(s_max > s_min, (s_max - s_min) * (1.0 / 255.0), torch.zeros_like(s_min))
        inv = torch.where(step > 0.0, 1.0 / step.clamp_min(1e-30), torch.zeros_like(step))
        q = torch.round((flat_f32 - s_min[:, None]) * inv[:, None]).clamp(0.0, 255.0).to(torch.int32)
        packed = (q[:, 0::2] | (q[:, 1::2] << 8)).to(torch.int16)
        affine = torch.stack((s_min, step), dim=1).contiguous()
        return packed.to(device=device), affine.to(device=device)

    s64 = flat_f32.to(torch.float64)
    gmin64 = s_min.to(torch.float64)
    gmax64 = s_max.to(torch.float64)
    gmean64 = s64.mean(dim=1)
    lo_cap = torch.where(gmin64 >= 0.0, gmin64 * 1.15, gmin64 * 0.85)
    hi_floor = torch.where(gmax64 >= 0.0, gmax64 * 0.85, gmax64 * 1.15)
    span = gmax64 - gmin64
    non_const = s_max > s_min

    best_err = torch.full((num_experts,), float("inf"), dtype=torch.float64, device=flat_f32.device)
    best_base = s_min.clone()
    best_step = torch.where(non_const, (s_max - s_min) * (1.0 / 15.0), torch.zeros_like(s_min))

    for a_lo, a_hi in (
        (0.00, 1.00),
        (0.02, 0.96),
        (0.05, 0.92),
        (0.08, 0.88),
        (0.10, 0.85),
        (0.00, 0.90),
        (0.00, 0.85),
    ):
        cur_base = torch.minimum(gmin64 + a_lo * span, lo_cap).to(torch.float32)
        hi0 = torch.maximum(gmin64 + a_hi * span, hi_floor)
        cur_step = (torch.clamp(hi0 - cur_base.to(torch.float64), min=0.0) * (1.0 / 15.0)).to(torch.float32)
        cur_step = torch.where(non_const, cur_step, torch.zeros_like(cur_step))
        for _ in range(8):
            inv = torch.where(cur_step > 0.0, 1.0 / cur_step.clamp_min(1e-30), torch.zeros_like(cur_step))
            q = torch.round((flat_f32 - cur_base[:, None]) * inv[:, None]).clamp(0.0, 15.0)
            sh = (q * cur_step[:, None] + cur_base[:, None]).to(torch.float64)
            err = ((sh - s64) ** 2).sum(dim=1)
            improved = non_const & (err < best_err)
            best_err = torch.where(improved, err, best_err)
            best_base = torch.where(improved, cur_base, best_base)
            best_step = torch.where(improved, cur_step, best_step)
            q64 = q.to(torch.float64)
            qm = q64.mean(dim=1)
            vq = (q64 * q64).mean(dim=1) - qm * qm
            cqs = (q64 * (s64 - gmean64[:, None])).mean(dim=1)
            nst = torch.where(vq > 1e-12, torch.clamp(cqs / vq.clamp_min(1e-30), min=0.0), torch.zeros_like(vq))
            nb = torch.minimum(torch.maximum(gmean64 - nst * qm, gmin64), lo_cap)
            nhi = torch.maximum(nb + 15.0 * nst, hi_floor)
            cur_base = torch.where(non_const, nb.to(torch.float32), s_min)
            cur_step = torch.where(
                non_const,
                (torch.clamp(nhi - nb, min=0.0) * (1.0 / 15.0)).to(torch.float32),
                torch.zeros_like(s_min),
            )

    inv_b = torch.where(best_step > 0.0, 1.0 / best_step.clamp_min(1e-30), torch.zeros_like(best_step))
    q_u4 = torch.round((flat_f32 - best_base[:, None]) * inv_b[:, None]).clamp(0.0, 15.0).to(torch.uint8)
    packed_u8 = (q_u4[:, 0::2] | (q_u4[:, 1::2] << 4)).contiguous()
    affine = torch.stack((best_base, best_step), dim=1).contiguous()
    return packed_u8.to(device=device), affine.to(device=device)


@torch.library.custom_op(
    "bonsai::repack_b4_w13_quant_scales_into",
    mutates_args=("dst_q26", "dst_scales", "dst_affine"),
)
def op_repack_b4_w13_quant_scales_into(
    w13_bank: torch.Tensor,
    dst_q26: torch.Tensor,
    dst_scales: torch.Tensor,
    dst_affine: torch.Tensor,
    scale_mode: int,
) -> None:
    if not torch.isfinite(extract_ptq1_0_scales(w13_bank)).all():
        raise ValueError("MoE w13 block_ptq1_0 scales must be finite")
    _ptq1_moe_ext().repack_b4_w13_quant_scales_into(
        w13_bank, dst_q26, dst_scales, dst_affine, int(scale_mode)
    )


@torch.library.custom_op(
    "bonsai::repack_b4_w2_quant_scales_into",
    mutates_args=("dst_q26", "dst_scales", "dst_affine"),
)
def op_repack_b4_w2_quant_scales_into(
    w2_bank: torch.Tensor,
    dst_q26: torch.Tensor,
    dst_scales: torch.Tensor,
    dst_affine: torch.Tensor,
    scale_mode: int,
) -> None:
    if not torch.isfinite(extract_ptq1_0_scales(w2_bank)).all():
        raise ValueError("MoE w2 block_ptq1_0 scales must be finite")
    _ptq1_moe_ext().repack_b4_w2_quant_scales_into(
        w2_bank, dst_q26, dst_scales, dst_affine, int(scale_mode)
    )


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_b4b10_decode_bf16",
    mutates_args=(
        "sorted_slot_ids", "tile_expert", "tile_start", "tile_len",
        "q8_in", "inter_bf16", "q8_inter", "down_slot", "out",
    ),
)
def op_moe_ptq1_0_b4b10_decode_bf16(
    x: torch.Tensor,
    w13_q26: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_q26: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    m2_imad: int,
    sorted_slot_ids: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_len: torch.Tensor,
    q8_in: torch.Tensor,
    inter_bf16: torch.Tensor,
    q8_inter: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
    skip_quant_in: bool = False,
    w13_scale_affine: torch.Tensor | None = None,
    w2_scale_affine: torch.Tensor | None = None,
    scale_mode: int = SCALE_MODE_FP16,
) -> None:
    if int(scale_mode) == SCALE_MODE_FP16:
        _ptq1_moe_ext().moe_ptq1_0_b4b10_decode_bf16(
            x, w13_q26, w13_scales, w2_q26, w2_scales, topk_ids, topk_weights,
            signs_in, signs_down, use_fwht128, gate_softcap, up_softcap, m2_imad,
            sorted_slot_ids, tile_expert, tile_start, tile_len,
            q8_in, inter_bf16, q8_inter, down_slot, out, skip_quant_in,
        )
    else:
        _ptq1_moe_ext().moe_ptq1_0_b4b10_decode_bf16(
            x, w13_q26, w13_scales, w2_q26, w2_scales, topk_ids, topk_weights,
            signs_in, signs_down, use_fwht128, gate_softcap, up_softcap, m2_imad,
            sorted_slot_ids, tile_expert, tile_start, tile_len,
            q8_in, inter_bf16, q8_inter, down_slot, out, skip_quant_in,
            w13_scale_affine, w2_scale_affine, int(scale_mode),
        )


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_b4b10_prefill_v35_bf16",
    mutates_args=(
        "sorted_slot_ids",
        "t16_expert", "t16_start", "t16_len",
        "t32_expert", "t32_start", "t32_len",
        "q8_in", "inter_sorted", "q8_inter", "down_slot", "out",
        "t64_expert", "t64_start", "t64_len",
    ),
)
def op_moe_ptq1_0_b4b10_prefill_v35_bf16(
    x: torch.Tensor,
    w13_q26: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_q26: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    sorted_slot_ids: torch.Tensor,
    t16_expert: torch.Tensor,
    t16_start: torch.Tensor,
    t16_len: torch.Tensor,
    t32_expert: torch.Tensor,
    t32_start: torch.Tensor,
    t32_len: torch.Tensor,
    q8_in: torch.Tensor,
    inter_sorted: torch.Tensor,
    q8_inter: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
    skip_quant_in: bool = False,
    d_active_m: torch.Tensor | None = None,
    t64_expert: torch.Tensor | None = None,
    t64_start: torch.Tensor | None = None,
    t64_len: torch.Tensor | None = None,
    w13_scale_affine: torch.Tensor | None = None,
    w2_scale_affine: torch.Tensor | None = None,
    scale_mode: int = SCALE_MODE_FP16,
) -> None:
    if int(scale_mode) == SCALE_MODE_FP16:
        _ptq1_moe_ext().moe_ptq1_0_b4b10_prefill_v35_bf16(
            x, w13_q26, w13_scales, w2_q26, w2_scales, topk_ids, topk_weights,
            signs_in, signs_down, use_fwht128, gate_softcap, up_softcap,
            sorted_slot_ids, t16_expert, t16_start, t16_len,
            t32_expert, t32_start, t32_len,
            q8_in, inter_sorted, q8_inter, down_slot, out, skip_quant_in, d_active_m,
            t64_expert, t64_start, t64_len,
        )
    else:
        _ptq1_moe_ext().moe_ptq1_0_b4b10_prefill_v35_bf16(
            x, w13_q26, w13_scales, w2_q26, w2_scales, topk_ids, topk_weights,
            signs_in, signs_down, use_fwht128, gate_softcap, up_softcap,
            sorted_slot_ids, t16_expert, t16_start, t16_len,
            t32_expert, t32_start, t32_len,
            q8_in, inter_sorted, q8_inter, down_slot, out, skip_quant_in, d_active_m,
            t64_expert, t64_start, t64_len,
            w13_scale_affine, w2_scale_affine, int(scale_mode),
        )

class PTQ1MoE:
    """CUDA-graph-safe SM87 native packed PTQ1_0 Top-K MoE layer.

    Weight contracts (zero PTQ2 expansion):
      - w13_bank: uint8 [E, 2*I, (H // 128) * 28], row-interleaved gate first
        (row 2*r = gate[r], row 2*r+1 = up[r]).
      - w2_bank:  uint8 [E, H, (I // 128) * 28].
    """

    def __init__(
        self,
        w13_bank: torch.Tensor | None = None,
        w2_bank: torch.Tensor | None = None,
        *,
        hidden_size: int,
        intermediate_size: int,
        use_fwht128: bool = False,
        signs_in: torch.Tensor | None = None,
        signs_down: torch.Tensor | None = None,
        gate_softcap: float = 4.0,
        up_softcap: float = 25.0,
        decode_w13_mode: int = 0,
        decode_w2_mode: int = 3,
        w13_q26: torch.Tensor | None = None,
        w13_scales: torch.Tensor | None = None,
        w2_q26: torch.Tensor | None = None,
        w2_scales: torch.Tensor | None = None,
        w13_scale_affine: torch.Tensor | None = None,
        w2_scale_affine: torch.Tensor | None = None,
        moe_b4_m2_imad: int = 100,
    ):
        self.w13_bank = w13_bank
        self.w2_bank = w2_bank
        self.w13_q26 = w13_q26
        self.w13_scales = w13_scales
        self.w2_q26 = w2_q26
        self.w2_scales = w2_scales
        self.w13_scale_affine = w13_scale_affine
        self.w2_scale_affine = w2_scale_affine
        self.moe_b4_m2_imad = int(moe_b4_m2_imad)
        if w13_q26 is not None:
            if w13_scales is None or w2_q26 is None or w2_scales is None:
                raise ValueError("B4b_10 MoE requires w13_q26, w13_scales, w2_q26, and w2_scales")
            self.num_experts = int(w13_q26.shape[0])
            if (w13_scale_affine is None) != (w2_scale_affine is None):
                raise ValueError("w13_scale_affine and w2_scale_affine must both be set or both be None")
            if w13_scale_affine is None:
                self.scale_mode = SCALE_MODE_FP16
            else:
                elem_b = int(w13_scales.element_size())
                if elem_b != int(w2_scales.element_size()):
                    raise ValueError("w13_scales and w2_scales must have matching element size")
                if elem_b == 2:
                    self.scale_mode = SCALE_MODE_U8_AFFINE
                elif elem_b == 1:
                    self.scale_mode = SCALE_MODE_U4_AFFINE
                else:
                    raise ValueError(f"Unsupported quantized scale element size {elem_b}; expected 2 (u8s) or 1 (u4s)")
        else:
            if w13_bank is None or w2_bank is None:
                raise ValueError("Legacy MoE requires w13_bank and w2_bank")
            self.num_experts = int(w13_bank.shape[0])
            self.scale_mode = SCALE_MODE_FP16
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.use_fwht128 = bool(use_fwht128)
        self.signs_in = signs_in
        self.signs_down = signs_down
        self.gate_softcap = float(gate_softcap)
        self.up_softcap = float(up_softcap)
        self.decode_w13_mode = int(decode_w13_mode)
        self.decode_w2_mode = int(decode_w2_mode)

    def __call__(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        force_prefill: bool = False,
        prefill_bm: int | None = None,
        prefill_v35_flags: int | None = None,
        grouped_chunk_mode: int | None = None,
        pre_q8_in: torch.Tensor | None = None,
        d_active_m: torch.Tensor | None = None,
        return_fp32: bool = False,
    ) -> torch.Tensor:
        M = int(x.shape[0])
        H = self.hidden_size
        inter_dim = self.intermediate_size
        K_top = int(topk_ids.shape[1])
        device = x.device
        x_c = x.contiguous()
        ids_c = topk_ids.to(torch.int32).contiguous()
        wts_c = topk_weights.to(torch.float32).contiguous()
        skip_q = pre_q8_in is not None
        if skip_q:
            assert not force_prefill and grouped_chunk_mode is None, "pre_q8_in assumes default M>8 TC / M<=8 decode layout"
        want_fp32_out = bool(return_fp32 and (self.w13_q26 is not None) and (force_prefill or M > 8) and out is None)
        if out is None:
            out = (
                torch.empty((1,), dtype=torch.bfloat16, device=device)
                if want_fp32_out
                else torch.empty((M, H), dtype=torch.bfloat16, device=device)
            )

        # B4b_10 zero-expansion split-weight fast path (decode + verify + zero-LUT prefill):
        if self.w13_q26 is not None:
            assert self.w13_scales is not None and self.w2_q26 is not None and self.w2_scales is not None
            T = M * K_top
            if not force_prefill and M <= 8:
                grouped = M > 1
                max_tiles = T if grouped else 1
                sorted_slot_ids = torch.empty((T if grouped else 1,), dtype=torch.int32, device=device)
                tile_expert = torch.empty((max_tiles,), dtype=torch.int32, device=device)
                tile_start = torch.empty((max_tiles,), dtype=torch.int32, device=device)
                tile_len = torch.empty((max_tiles,), dtype=torch.int32, device=device)
                q8_in = pre_q8_in if skip_q else torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
                inter_bf16 = torch.empty((T, inter_dim), dtype=torch.bfloat16, device=device)
                q8_inter = torch.empty((q8_128_moe_bytes(T, inter_dim),), dtype=torch.uint8, device=device)
                down_slot = torch.empty((T, H), dtype=torch.bfloat16, device=device)
                op_moe_ptq1_0_b4b10_decode_bf16(
                    x_c, self.w13_q26, self.w13_scales, self.w2_q26, self.w2_scales,
                    ids_c, wts_c, self.signs_in, self.signs_down, self.use_fwht128,
                    self.gate_softcap, self.up_softcap, self.moe_b4_m2_imad,
                    sorted_slot_ids, tile_expert, tile_start, tile_len,
                    q8_in, inter_bf16, q8_inter, down_slot, out, skip_q,
                    w13_scale_affine=self.w13_scale_affine,
                    w2_scale_affine=self.w2_scale_affine,
                    scale_mode=self.scale_mode,
                )
                return out
            if M >= 128:
                max_t16, max_t32, max_t64 = moe_max_adaptive_tiles_3b(M, K_top, self.num_experts)
                t64_expert = torch.empty((max_t64,), dtype=torch.int32, device=device)
                t64_start = torch.empty((max_t64,), dtype=torch.int32, device=device)
                t64_len = torch.empty((max_t64,), dtype=torch.int32, device=device)
            else:
                max_t16, max_t32 = moe_max_adaptive_tiles(M, K_top, self.num_experts)
                t64_expert = t64_start = t64_len = None
            sorted_slot_ids = torch.empty((T,), dtype=torch.int32, device=device)
            t16_expert = torch.empty((max_t16,), dtype=torch.int32, device=device)
            t16_start = torch.empty((max_t16,), dtype=torch.int32, device=device)
            t16_len = torch.empty((max_t16,), dtype=torch.int32, device=device)
            t32_expert = torch.empty((max_t32,), dtype=torch.int32, device=device)
            t32_start = torch.empty((max_t32,), dtype=torch.int32, device=device)
            t32_len = torch.empty((max_t32,), dtype=torch.int32, device=device)
            q8_in_tc = pre_q8_in if skip_q else torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
            use_v6_fused = (
                M >= 128
                and self.use_fwht128
                and self.signs_down is not None
                and (inter_dim % 128 == 0)
                and (H % 128 == 0)
                and (inter_dim // 128 <= 11)
            )
            inter_sorted = (
                torch.empty((1,), dtype=torch.bfloat16, device=device)
                if use_v6_fused
                else torch.empty((T, inter_dim), dtype=torch.bfloat16, device=device)
            )
            q8_inter_tc = torch.empty((q8_128_moe_bytes(T, inter_dim),), dtype=torch.uint8, device=device)
            down_slot = torch.empty((M, H), dtype=torch.float32, device=device)
            op_moe_ptq1_0_b4b10_prefill_v35_bf16(
                x_c, self.w13_q26, self.w13_scales, self.w2_q26, self.w2_scales,
                ids_c, wts_c, self.signs_in, self.signs_down, self.use_fwht128,
                self.gate_softcap, self.up_softcap,
                sorted_slot_ids, t16_expert, t16_start, t16_len,
                t32_expert, t32_start, t32_len,
                q8_in_tc, inter_sorted, q8_inter_tc, down_slot, out, skip_q, d_active_m,
                t64_expert, t64_start, t64_len,
                w13_scale_affine=self.w13_scale_affine,
                w2_scale_affine=self.w2_scale_affine,
                scale_mode=self.scale_mode,
            )
            return down_slot if want_fp32_out else out

        if not force_prefill and (grouped_chunk_mode is not None or (2 <= M <= 8)):
            cm = int(grouped_chunk_mode) if grouped_chunk_mode is not None else 1
            T = M * K_top
            sorted_slot_ids = torch.empty((T,), dtype=torch.int32, device=device) if M > 1 else torch.empty((1,), dtype=torch.int32, device=device)
            tile_expert = torch.empty((T,), dtype=torch.int32, device=device) if M > 1 else torch.empty((1,), dtype=torch.int32, device=device)
            tile_start = torch.empty((T,), dtype=torch.int32, device=device) if M > 1 else torch.empty((1,), dtype=torch.int32, device=device)
            tile_len = torch.empty((T,), dtype=torch.int32, device=device) if M > 1 else torch.empty((1,), dtype=torch.int32, device=device)
            q8_in = pre_q8_in if skip_q else torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
            inter_bf16 = torch.empty((T, inter_dim), dtype=torch.bfloat16, device=device)
            q8_inter = torch.empty((q8_128_moe_bytes(T, inter_dim),), dtype=torch.uint8, device=device)
            down_slot = torch.empty((T, H), dtype=torch.bfloat16, device=device)
            op_moe_ptq1_0_grouped_decode_bf16(
                x_c, self.w13_bank, self.w2_bank, ids_c, wts_c,
                self.signs_in, self.signs_down, self.use_fwht128,
                self.gate_softcap, self.up_softcap, cm,
                sorted_slot_ids, tile_expert, tile_start, tile_len,
                q8_in, inter_bf16, q8_inter, down_slot, out, skip_q,
            )
            return out

        if M <= 4 and not force_prefill:
            q8_in = pre_q8_in if skip_q else torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
            inter_bf16 = (
                torch.empty((1,), dtype=torch.bfloat16, device=device)
                if self.decode_w13_mode == 2
                else torch.empty((M * K_top, inter_dim), dtype=torch.bfloat16, device=device)
            )
            q8_inter = torch.empty((q8_128_moe_bytes(M * K_top, inter_dim),), dtype=torch.uint8, device=device)
            down_slot = (
                torch.empty((M * K_top, H), dtype=torch.bfloat16, device=device)
                if self.decode_w2_mode in (1, 2, 3, 9, 13)
                else torch.empty((1,), dtype=torch.bfloat16, device=device)
            )
            op_moe_ptq1_0_decode_bf16(
                x_c, self.w13_bank, self.w2_bank, ids_c, wts_c,
                self.signs_in, self.signs_down, self.use_fwht128,
                self.gate_softcap, self.up_softcap,
                self.decode_w13_mode, self.decode_w2_mode,
                q8_in, inter_bf16, q8_inter, down_slot, out, skip_q,
            )
            return out

        # SM87 arithmetic slab kernels: Phase 3.5 graft (+MaxShared / +V3 Adapt 16/32).
        bm = prefill_bm if prefill_bm is not None else (16 if M <= 320 else 32)
        flags = DEFAULT_PREFILL_V35_FLAGS if prefill_v35_flags is None else int(prefill_v35_flags)
        T = M * K_top
        if flags > 0 and (H // 128) <= 24 and (inter_dim // 128) <= 16:
            if flags & 4:
                raise ValueError("prefill_v35_flags bit 4 (atomic reduce) is not supported on legacy B0 layout")
            use_adapt = bool(flags & 2)
            if use_adapt:
                max_t16, max_t32 = moe_max_adaptive_tiles(M, K_top, self.num_experts)
            else:
                max_tiles = moe_max_tiles(M, K_top, self.num_experts, bm)
                max_t16 = max_tiles if bm == 16 else 1
                max_t32 = max_tiles if bm == 32 else 1
            sorted_slot_ids = torch.empty((T,), dtype=torch.int32, device=device)
            t16_expert = torch.empty((max_t16,), dtype=torch.int32, device=device)
            t16_start = torch.empty((max_t16,), dtype=torch.int32, device=device)
            t16_len = torch.empty((max_t16,), dtype=torch.int32, device=device)
            t32_expert = torch.empty((max_t32,), dtype=torch.int32, device=device)
            t32_start = torch.empty((max_t32,), dtype=torch.int32, device=device)
            t32_len = torch.empty((max_t32,), dtype=torch.int32, device=device)
            q8_in_tc = pre_q8_in if skip_q else torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
            inter_sorted = torch.empty((T, inter_dim), dtype=torch.bfloat16, device=device)
            q8_inter_tc = torch.empty((q8_128_moe_bytes(T, inter_dim),), dtype=torch.uint8, device=device)
            reduce_buf = torch.empty((T, H), dtype=torch.bfloat16, device=device)
            op_moe_ptq1_0_prefill_v35_bf16(
                x_c, self.w13_bank, self.w2_bank, ids_c, wts_c,
                self.signs_in, self.signs_down, self.use_fwht128,
                self.gate_softcap, self.up_softcap, bm, flags,
                sorted_slot_ids,
                t16_expert, t16_start, t16_len,
                t32_expert, t32_start, t32_len,
                q8_in_tc, inter_sorted, q8_inter_tc, reduce_buf, out, skip_q,
            )
            return out
        max_tiles = moe_max_tiles(M, K_top, self.num_experts, bm)
        sorted_slot_ids = torch.empty((T,), dtype=torch.int32, device=device)
        tile_expert = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        tile_start = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        tile_len = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        q8_in_tc = pre_q8_in if skip_q else torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
        inter_sorted = torch.empty((T, inter_dim), dtype=torch.bfloat16, device=device)
        q8_inter_tc = torch.empty((q8_128_moe_bytes(T, inter_dim),), dtype=torch.uint8, device=device)
        down_slot = torch.empty((T, H), dtype=torch.bfloat16, device=device)
        op_moe_ptq1_0_prefill_bf16(
            x_c, self.w13_bank, self.w2_bank, ids_c, wts_c,
            self.signs_in, self.signs_down, self.use_fwht128,
            self.gate_softcap, self.up_softcap, bm,
            sorted_slot_ids, tile_expert, tile_start, tile_len,
            q8_in_tc, inter_sorted, q8_inter_tc, down_slot, out, skip_q,
        )
        return out
