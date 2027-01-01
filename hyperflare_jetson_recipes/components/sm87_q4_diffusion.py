# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared SM87 Q4_G128 / Q4_0 diffusion quantization, streaming, and tiled VAE helpers.

Provides one consolidated SM87 diffusion primitive layer reused across SM87
diffusion recipes and `tools/pack_diffusion_q4_sm87.py`:

- `Q4G128Linear`: CUDA-graph-safe group-128 W4A8 INT8 Tensor Core linear layer
  backed directly by `components/sm87_int8tc.py` (`IMMA.16832`) on SM80+ CUDA
  with an exact integer-dot CPU reference.
- `Q4Embedding`: CUDA-graph-safe group-32 aligned Q4_0 embedding table backed
  directly by `components/pq2_q8_linear.py` (`q4_0_embedding`) on CUDA.
- `stream_component_weights` and `load_qwen3_diffusion_components`: shard-by-shard
  meta-to-persistent streaming loader for both `q4_g128` and `bf16` checkpoints
  with `POSIX_FADV_DONTNEED`, strict `q4_manifest["embed_tokens_quantized"]`
  handling, and single-allocation bias materialization.
- `Qwen3TruncatedTextEncoder`: shared truncated-Qwen3 encoder with 4-D `-inf`
  causal masking.
- `feathered_tiled_2d`: single feathered 2-D tiling helper shared by tiled VAE
  decoders (`scale_num=8, scale_den=1`) and encoders (`scale_num=1, scale_den=8`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import gc
import json
import os
from pathlib import Path
import types
from typing import Any

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion_params import DEFAULT_QUANTIZATION, QUANTIZATION_CHOICES
from .pq2_q8_linear import _pq2_q8_ext, q4_0_embedding
from .sm87_int8tc import (
    _sm87_int8tc_ext,
    pack_q4_g128,
    q4_g128_w4a8_gemm_bf16,
    quantize_per_row_s8_bf16,
    unpack_q4_nibbles,
)

Q4_0_GROUP_SIZE = 32
Q4_0_WORDS_PER_GROUP = 4  # 4 x int32 = 16 bytes of packed 4-bit nibbles.
Q4_0_BYTES_PER_GROUP = 18  # 16 B nibbles + 2 B float16 scale = 0.5625 B/weight.
Q4_0_FORMAT_VERSION = "hyperflare_q4_0_aligned_v1"

Q4_G128_GROUP_SIZE = 128
Q4_G128_FORMAT_VERSION = "hyperflare_q4_g128_v1"

_ZIMG_DIT_BLOCK_ROOTS = frozenset({"layers", "noise_refiner", "context_refiner"})
_ZIMG_ATTN_LEAF = frozenset({"to_q", "to_k", "to_v"})
_ZIMG_FFN_LEAF = frozenset({"w1", "w2", "w3"})
_FLUX2_DOUBLE_ATTN_LEAF = frozenset(
    {"to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"}
)
_FLUX2_DOUBLE_FF_LEAF = frozenset({"linear_in", "linear_out"})
_FLUX2_SINGLE_ATTN_LEAF = frozenset({"to_qkv_mlp_proj", "to_out"})
_QWEN3_ATTN_LEAF = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
_QWEN3_MLP_LEAF = frozenset({"gate_proj", "up_proj", "down_proj"})


# ---------------------------------------------------------------------------
# Model Linear & Qwen3 Key Predicates (single source of truth)
# ---------------------------------------------------------------------------


def is_z_image_transformer_q4_linear(module_name: str) -> bool:
    """Return True when `module_name` is a Z-Image DiT block linear eligible for Q4_G128."""
    parts = module_name.split(".")
    if len(parts) < 4 or parts[0] not in _ZIMG_DIT_BLOCK_ROOTS or not parts[1].isdigit():
        return False
    if parts[2] == "attention":
        return (len(parts) == 4 and parts[3] in _ZIMG_ATTN_LEAF) or (
            len(parts) == 5 and parts[3] == "to_out" and parts[4] == "0"
        )
    if parts[2] == "feed_forward":
        return len(parts) == 4 and parts[3] in _ZIMG_FFN_LEAF
    if parts[2] == "adaLN_modulation":
        return len(parts) == 4 and parts[3] == "0"
    return False


def is_flux2_transformer_q4_linear(module_name: str) -> bool:
    """Return True when `module_name` is a FLUX.2-klein DiT linear eligible for Q4_G128."""
    if module_name == "context_embedder":
        return True
    parts = module_name.split(".")
    if len(parts) < 4 or not parts[1].isdigit():
        return False
    if parts[0] == "transformer_blocks":
        if parts[2] == "attn":
            return (len(parts) == 4 and parts[3] in _FLUX2_DOUBLE_ATTN_LEAF) or (
                len(parts) == 5 and parts[3] == "to_out" and parts[4] == "0"
            )
        if parts[2] in ("ff", "ff_context"):
            return len(parts) == 4 and parts[3] in _FLUX2_DOUBLE_FF_LEAF
        return False
    if parts[0] == "single_transformer_blocks":
        return parts[2] == "attn" and len(parts) == 4 and parts[3] in _FLUX2_SINGLE_ATTN_LEAF
    return False


def is_qwen3_text_encoder_q4_linear(module_name: str, *, max_text_layers: int | None = None) -> bool:
    """Return True when `module_name` is a Qwen3 text-encoder layer linear eligible for Q4_G128."""
    parts = module_name.split(".")
    if len(parts) != 4 or parts[0] != "layers" or not parts[1].isdigit():
        return False
    if max_text_layers is not None and int(parts[1]) >= max_text_layers:
        return False
    if parts[2] == "self_attn":
        return parts[3] in _QWEN3_ATTN_LEAF
    if parts[2] == "mlp":
        return parts[3] in _QWEN3_MLP_LEAF
    return False


def is_dropped_qwen3_key(norm_key: str, max_retained_layers: int) -> bool:
    """Return True for Qwen3 keys outside layers `0..max_retained_layers - 1` (final norm, lm_head, upper layers)."""
    if norm_key.startswith(("norm.", "lm_head.")):
        return True
    if norm_key.startswith("layers."):
        parts = norm_key.split(".")
        if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) >= max_retained_layers:
            return True
    return False


# ---------------------------------------------------------------------------
# Fail-Closed SM80+ CUDA Admission & Tensor Size Accounting
# ---------------------------------------------------------------------------


def assert_sm87_q4_cuda_ready(device: torch.device | str, *, require_q4_embed: bool = True) -> None:
    """Fail closed before weight streaming if CUDA compute capability < SM80 or kernels fail to load."""
    torch_device = torch.device(device)
    if torch_device.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA Q4_G128 execution requested but torch.cuda.is_available() is False")
    dev_idx = torch_device.index if torch_device.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(dev_idx)
    if major < 8:
        raise RuntimeError(
            f"SM87 Q4_G128 INT8 Tensor Core GEMM requires SM80+ CUDA device, got sm_{major}{minor}"
        )
    _sm87_int8tc_ext()
    if require_q4_embed:
        _pq2_q8_ext()


def q4_0_tensor_bytes(out_features: int, in_features: int) -> int:
    """Return exact aligned Q4_0 storage bytes (`qs` + `scales`) for a 2-D matrix."""
    if out_features <= 0 or in_features <= 0 or in_features % Q4_0_GROUP_SIZE != 0:
        raise ValueError(
            f"Q4_0 requires positive out_features and {Q4_0_GROUP_SIZE}-aligned in_features, "
            f"got ({out_features}, {in_features})"
        )
    return out_features * (in_features // Q4_0_GROUP_SIZE) * Q4_0_BYTES_PER_GROUP


def q4_g128_tensor_bytes(out_features: int, in_features: int) -> int:
    """Return exact SM87 group-128 Q4 storage bytes (`uint8[N, K//2]` + `float16[N, K//128]`)."""
    if out_features <= 0 or in_features <= 0 or in_features % Q4_G128_GROUP_SIZE != 0:
        raise ValueError(
            f"Q4_G128 requires positive out_features and {Q4_G128_GROUP_SIZE}-aligned in_features, "
            f"got ({out_features}, {in_features})"
        )
    return out_features * (in_features // 2) + out_features * (in_features // Q4_G128_GROUP_SIZE) * 2


# ---------------------------------------------------------------------------
# Quantization Helpers (reusing sm87_int8tc.pack_q4_g128 / unpack_q4_nibbles)
# ---------------------------------------------------------------------------


def quantize_tensor_to_q4_g128(
    weight: torch.Tensor,
    *,
    mse_clip: bool = True,
    mse_grid_steps: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate finiteness and quantize 2-D float weight `(N, K)` via `sm87_int8tc.pack_q4_g128`."""
    if not weight.is_floating_point():
        raise ValueError(f"Q4_G128 quantization requires a floating-point weight, got {weight.dtype}")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("Q4_G128 quantization requires finite weight values")
    return pack_q4_g128(
        weight,
        scale_dtype=torch.float16,
        mse_clip=mse_clip,
        mse_grid_steps=mse_grid_steps,
    )


def quantize_tensor_to_q4_0(
    weight: torch.Tensor,
    *,
    row_chunk: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a finite 2-D float matrix `(N, K)` into aligned Q4_0 `(qs, scales)` for `Q4Embedding`."""
    if weight.ndim != 2 or min(weight.shape) <= 0 or weight.shape[1] % Q4_0_GROUP_SIZE != 0:
        raise ValueError(
            f"Q4_0 quantization requires a 2-D matrix with {Q4_0_GROUP_SIZE}-aligned columns, "
            f"got shape={tuple(weight.shape)}"
        )
    if not weight.is_floating_point():
        raise ValueError(f"Q4_0 quantization requires a floating-point weight, got {weight.dtype}")
    if row_chunk <= 0:
        raise ValueError(f"row_chunk must be positive, got {row_chunk}")

    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    nb32_per_row = in_features // Q4_0_GROUP_SIZE
    qs_out = torch.empty(
        (out_features, nb32_per_row * Q4_0_WORDS_PER_GROUP),
        dtype=torch.int32,
        device=weight.device,
    )
    scales_out = torch.empty((out_features, nb32_per_row), dtype=torch.float16, device=weight.device)

    for start in range(0, out_features, row_chunk):
        end = min(start + row_chunk, out_features)
        chunk = weight[start:end].detach().to(torch.float32)
        if not bool(torch.isfinite(chunk).all()):
            raise ValueError("Q4_0 quantization requires finite weight values")
        blocks = chunk.reshape(end - start, nb32_per_row, Q4_0_GROUP_SIZE)
        amax = blocks.abs().amax(dim=-1)
        d_fp16 = (amax * (1.0 / 7.0)).to(torch.float16)
        d_f32 = d_fp16.to(torch.float32)
        inv_d = torch.where(d_f32 > 0.0, 1.0 / d_f32, torch.zeros_like(d_f32))
        q = torch.round(blocks * inv_d.unsqueeze(-1)).clamp_(-8.0, 7.0).to(torch.int32)
        u = (q + 8).to(torch.uint8)
        packed_u8 = (u[..., :16] | (u[..., 16:] << 4)).contiguous()
        qs_out[start:end].copy_(
            packed_u8.view(torch.int32).reshape(end - start, nb32_per_row * Q4_0_WORDS_PER_GROUP)
        )
        scales_out[start:end].copy_(d_fp16)

    return qs_out, scales_out


def _validate_q4_0_buffers(
    qs: torch.Tensor, scales: torch.Tensor, rows: int, cols: int, label: str
) -> int:
    if rows <= 0 or cols <= 0 or cols % Q4_0_GROUP_SIZE != 0:
        raise ValueError(
            f"{label} requires positive rows and {Q4_0_GROUP_SIZE}-aligned cols, got ({rows}, {cols})"
        )
    nb32 = rows * (cols // Q4_0_GROUP_SIZE)
    if qs.dtype != torch.int32 or qs.numel() != nb32 * Q4_0_WORDS_PER_GROUP:
        raise ValueError(
            f"{label} qs expected int32[{nb32 * Q4_0_WORDS_PER_GROUP}], "
            f"got dtype={qs.dtype} shape={tuple(qs.shape)}"
        )
    if scales.dtype != torch.float16 or scales.numel() != nb32:
        raise ValueError(
            f"{label} scales expected float16[{nb32}], got dtype={scales.dtype} shape={tuple(scales.shape)}"
        )
    return nb32


def dequantize_q4_0_tensor(
    qs: torch.Tensor,
    scales: torch.Tensor,
    out_features: int,
    in_features: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize aligned Q4_0 `(qs, scales)` back to `(out_features, in_features)`."""
    nb32 = _validate_q4_0_buffers(qs, scales, out_features, in_features, "Q4_0 dequantization")
    packed_u8 = qs.contiguous().view(torch.uint8).reshape(nb32, 16)
    u_lo = (packed_u8 & 0x0F).to(torch.float32) - 8.0
    u_hi = ((packed_u8 >> 4) & 0x0F).to(torch.float32) - 8.0
    d = scales.contiguous().reshape(nb32, 1).to(torch.float32)
    return torch.cat((u_lo * d, u_hi * d), dim=-1).reshape(out_features, in_features).to(dtype=dtype)


def quantize_per_row_s8_for_q4_g128(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D activation matrix `[M, K]` into per-row INT8 `(int8[M, K], float32[M])`."""
    x_bf16 = (x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)).contiguous()
    if x_bf16.is_cuda:
        return quantize_per_row_s8_bf16(x_bf16)
    x_f32 = x_bf16.to(torch.float32)
    x_amax = x_f32.abs().amax(dim=-1)
    x_scale = (x_amax * (1.0 / 127.0)).to(torch.float32)
    x_inv = torch.where(x_amax > 0.0, 127.0 / x_amax, torch.zeros_like(x_amax))
    x_q8 = torch.round(x_f32 * x_inv.unsqueeze(-1)).clamp_(-127.0, 127.0).to(torch.int8)
    return x_q8.contiguous(), x_scale.contiguous()


def _cpu_q4_g128_w4a8_linear(
    x_2d: torch.Tensor,
    qs: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    pre_q8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact CPU reference matching `sm87_int8tc_ops.cu` (`q4_g128_w4a8_gemm_bf16`)."""
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(qs.shape[0])
    num_groups = k // Q4_G128_GROUP_SIZE
    x_q8_raw, x_scale = pre_q8 if pre_q8 is not None else quantize_per_row_s8_for_q4_g128(x_2d)
    xq_g = x_q8_raw.to(torch.int64).reshape(m, num_groups, Q4_G128_GROUP_SIZE)
    w_s8 = unpack_q4_nibbles(qs).to(torch.int64).reshape(n, num_groups, Q4_G128_GROUP_SIZE)
    w_sc = scales.to(torch.float32)

    acc = torch.zeros((m, n), dtype=torch.float32, device=x_2d.device)
    for g in range(num_groups):
        dots = torch.matmul(xq_g[:, g, :], w_s8[:, g, :].t()).to(torch.float32)
        acc = acc + dots * w_sc[:, g].unsqueeze(0)
    y = acc * x_scale.to(torch.float32).unsqueeze(-1)
    if bias is not None:
        y = y + bias.to(torch.float32).unsqueeze(0)
    return y.to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Persistent-Arena Materialization (single-allocation guarantee, zero leaks)
# ---------------------------------------------------------------------------


def register_numeric_buffers(
    tensors: Sequence[torch.Tensor | None], *, core_storage: Any = None, non_floating_only: bool = True
) -> None:
    """Record integer/packed tensors in Ignition numeric metadata and optional `core_storage`."""
    numeric_storage = None if core_storage is None else getattr(core_storage, "numeric_storage", None)
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor) or tensor.is_meta or tensor.numel() == 0:
            continue
        if non_floating_only and (tensor.is_floating_point() or tensor.is_complex()):
            continue
        record_numeric_tensor(tensor)
        if numeric_storage is not None:
            numeric_storage.record(tensor)


def _is_in_persistent_arena(tensor: torch.Tensor, core_storage: Any) -> bool:
    if core_storage is None or tensor.is_meta or tensor.numel() == 0:
        return False
    regions = getattr(core_storage, "persistent_regions", None)
    if not regions:
        return False
    ptr = int(tensor.data_ptr())
    end_ptr = ptr + int(tensor.nbytes)
    for region in regions:
        if getattr(region, "closed", False):
            continue
        start = int(region.address)
        end = start + int(region.nbytes)
        if start <= ptr and end_ptr <= end:
            return True
    return False


def materialize_persistent_tensor(
    src: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    core_storage: Any = None,
    record_numeric: bool = False,
) -> torch.Tensor:
    """Materialize `src` onto `device` / `persistent_empty` once without double-allocating."""
    if (
        src.device == device
        and src.dtype == dtype
        and src.is_contiguous()
        and (core_storage is None or device.type != "cuda" or _is_in_persistent_arena(src, core_storage))
    ):
        dst = src
    else:
        contig = src.detach().to(dtype=dtype).contiguous()
        if core_storage is not None and device.type == "cuda":
            dst = persistent_empty(contig.shape, dtype, device)
            dst.copy_(contig)
        else:
            dst = contig.to(device=device)
    if record_numeric:
        register_numeric_buffers((dst,), core_storage=core_storage, non_floating_only=False)
    return dst


def move_module_persistent(
    module: nn.Module,
    *,
    device: torch.device | str,
    core_storage: Any = None,
) -> None:
    """Move non-persistent module parameters/buffers onto `device`, preserving aliased storage."""
    torch_device = torch.device(device)
    memo: dict[tuple[torch.device, int, tuple[int, ...], tuple[int, ...], torch.dtype], torch.Tensor] = {}
    keepalive: list[torch.Tensor] = []

    def _tensor_key(t: torch.Tensor) -> tuple[torch.device, int, tuple[int, ...], tuple[int, ...], torch.dtype]:
        return (t.device, int(t.data_ptr()), tuple(t.shape), tuple(t.stride()), t.dtype)

    for sub in module.modules():
        for name, param in list(sub._parameters.items()):
            if param is None or param.is_meta:
                continue
            src = param.data
            keepalive.append(src)
            key = _tensor_key(src)
            if key in memo:
                sub._parameters[name] = nn.Parameter(memo[key], requires_grad=False)
                continue
            moved = materialize_persistent_tensor(
                src, device=torch_device, dtype=param.dtype, core_storage=core_storage
            )
            memo[key] = moved
            sub._parameters[name] = nn.Parameter(moved, requires_grad=False)
        for name, buf in list(sub._buffers.items()):
            if buf is None or buf.is_meta:
                continue
            keepalive.append(buf)
            key = _tensor_key(buf)
            if key in memo:
                sub._buffers[name] = memo[key]
                continue
            moved = materialize_persistent_tensor(
                buf,
                device=torch_device,
                dtype=buf.dtype,
                core_storage=core_storage,
                record_numeric=(not buf.is_floating_point() and not buf.is_complex()),
            )
            memo[key] = moved
            sub._buffers[name] = moved


# ---------------------------------------------------------------------------
# CUDA-Graph-Safe Q4_G128 Linear & Q4_0 Embedding Modules
# ---------------------------------------------------------------------------


@weight_container(("qs", "scales", "bias"))
class Q4G128Linear(nn.Module):
    """Drop-in CUDA-graph-safe linear backed by SM87 group-128 W4A8 INT8 TC GEMM."""

    def __init__(
        self,
        qs: torch.Tensor,
        scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        bias: torch.Tensor | None = None,
        core_storage: Any = None,
    ) -> None:
        super().__init__()
        if out_features <= 0 or in_features <= 0 or in_features % Q4_G128_GROUP_SIZE != 0:
            raise ValueError(
                f"Q4G128Linear requires positive out_features and {Q4_G128_GROUP_SIZE}-aligned in_features, "
                f"got ({out_features}, {in_features})"
            )
        expected_qs = (out_features, in_features // 2)
        expected_scales = (out_features, in_features // Q4_G128_GROUP_SIZE)
        if qs.dtype != torch.uint8 or tuple(qs.shape) != expected_qs:
            raise ValueError(
                f"Q4G128Linear qs expected uint8{expected_qs}, got dtype={qs.dtype} shape={tuple(qs.shape)}"
            )
        if scales.dtype not in (torch.float16, torch.bfloat16) or tuple(scales.shape) != expected_scales:
            raise ValueError(
                f"Q4G128Linear scales expected f16/bf16{expected_scales}, "
                f"got dtype={scales.dtype} shape={tuple(scales.shape)}"
            )

        self.out_features = int(out_features)
        self.in_features = int(in_features)
        qs_c = qs.contiguous()
        scales_c = scales.contiguous()
        self.register_buffer("qs", qs_c)
        self.register_buffer("scales", scales_c)
        register_numeric_buffers((self.qs, self.scales), core_storage=core_storage, non_floating_only=False)

        if bias is not None:
            bias_t = materialize_persistent_tensor(
                bias, device=qs_c.device, dtype=torch.bfloat16, core_storage=core_storage
            )
            self.bias: nn.Parameter | None = nn.Parameter(bias_t, requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_prepacked(
        cls,
        qs: torch.Tensor,
        scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        bias: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        core_storage: Any = None,
    ) -> Q4G128Linear:
        target_device = torch.device(device) if device is not None else qs.device
        qs_dev = materialize_persistent_tensor(
            qs.reshape(out_features, in_features // 2),
            device=target_device,
            dtype=torch.uint8,
            core_storage=core_storage,
            record_numeric=True,
        )
        scale_dtype = scales.dtype if scales.dtype in (torch.float16, torch.bfloat16) else torch.float16
        scales_dev = materialize_persistent_tensor(
            scales.reshape(out_features, in_features // Q4_G128_GROUP_SIZE),
            device=target_device,
            dtype=scale_dtype,
            core_storage=core_storage,
            record_numeric=True,
        )
        return cls(
            qs_dev,
            scales_dev,
            out_features,
            in_features,
            bias=bias,
            core_storage=core_storage,
        )

    @classmethod
    def from_float_tensor(
        cls,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        mse_clip: bool = True,
        core_storage: Any = None,
    ) -> Q4G128Linear:
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        target_device = device if device is not None else weight.device
        qs_cpu, scales_cpu = quantize_tensor_to_q4_g128(weight.detach().to("cpu"), mse_clip=mse_clip)
        return cls.from_prepacked(
            qs_cpu,
            scales_cpu,
            out_features,
            in_features,
            bias=bias,
            device=target_device,
            core_storage=core_storage,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        device: torch.device | str | None = None,
        mse_clip: bool = True,
        core_storage: Any = None,
    ) -> Q4G128Linear:
        return cls.from_float_tensor(
            linear.weight,
            bias=linear.bias,
            device=device,
            mse_clip=mse_clip,
            core_storage=core_storage,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        pre_q8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Q4G128Linear expected trailing width {self.in_features}, got {tuple(x.shape)}")
        orig_dtype = x.dtype
        leading_shape = x.shape[:-1]
        rows = x.numel() // self.in_features
        if rows == 0:
            return torch.empty((*leading_shape, self.out_features), dtype=orig_dtype, device=x.device)

        x_2d = x.reshape(rows, self.in_features)
        if not x_2d.is_cuda:
            out_2d = _cpu_q4_g128_w4a8_linear(x_2d, self.qs, self.scales, self.bias, pre_q8=pre_q8)
        else:
            x_q8, x_scale = pre_q8 if pre_q8 is not None else quantize_per_row_s8_for_q4_g128(x_2d)
            out_2d = q4_g128_w4a8_gemm_bf16(x_q8, x_scale, self.qs, self.scales, self.bias)
        out = out_2d.reshape(*leading_shape, self.out_features)
        return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)


@weight_container(("qs", "scales"))
class Q4Embedding(nn.Module):
    """Drop-in CUDA-graph-safe embedding table backed by SM87 aligned Q4_0 rows."""

    def __init__(
        self,
        qs: torch.Tensor,
        scales: torch.Tensor,
        num_embeddings: int,
        embedding_dim: int,
        *,
        core_storage: Any = None,
    ) -> None:
        super().__init__()
        _validate_q4_0_buffers(qs, scales, num_embeddings, embedding_dim, "Q4Embedding")
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.register_buffer("qs", qs.reshape(-1).contiguous())
        self.register_buffer("scales", scales.reshape(-1).contiguous())
        register_numeric_buffers((self.qs, self.scales), core_storage=core_storage, non_floating_only=False)

    @classmethod
    def from_prepacked(
        cls,
        qs: torch.Tensor,
        scales: torch.Tensor,
        num_embeddings: int,
        embedding_dim: int,
        *,
        device: torch.device | str,
        core_storage: Any = None,
    ) -> Q4Embedding:
        torch_device = torch.device(device)
        qs_dev = materialize_persistent_tensor(
            qs.reshape(-1),
            device=torch_device,
            dtype=torch.int32,
            core_storage=core_storage,
            record_numeric=True,
        )
        scales_dev = materialize_persistent_tensor(
            scales.reshape(-1),
            device=torch_device,
            dtype=torch.float16,
            core_storage=core_storage,
            record_numeric=True,
        )
        return cls(qs_dev, scales_dev, num_embeddings, embedding_dim, core_storage=core_storage)

    @classmethod
    def from_float_tensor(
        cls,
        weight: torch.Tensor,
        *,
        device: torch.device | str,
        core_storage: Any = None,
    ) -> Q4Embedding:
        num_embeddings, embedding_dim = int(weight.shape[0]), int(weight.shape[1])
        qs_cpu, scales_cpu = quantize_tensor_to_q4_0(weight.detach().to("cpu"))
        return cls.from_prepacked(
            qs_cpu,
            scales_cpu,
            num_embeddings,
            embedding_dim,
            device=device,
            core_storage=core_storage,
        )

    @classmethod
    def from_embedding(
        cls,
        embedding: nn.Embedding,
        *,
        device: torch.device | str,
        core_storage: Any = None,
    ) -> Q4Embedding:
        return cls.from_float_tensor(embedding.weight, device=device, core_storage=core_storage)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.numel() == 0:
            return torch.empty((*input_ids.shape, self.embedding_dim), dtype=torch.bfloat16, device=self.qs.device)
        if not self.qs.is_cuda:
            flat_ids = input_ids.reshape(-1).contiguous()
            nb32_per_row = self.embedding_dim // Q4_0_GROUP_SIZE
            qs_rows = self.qs.view(self.num_embeddings, nb32_per_row * Q4_0_WORDS_PER_GROUP)
            sc_rows = self.scales.view(self.num_embeddings, nb32_per_row)
            valid = (flat_ids >= 0) & (flat_ids < self.num_embeddings)
            safe_ids = flat_ids.to(torch.long).clamp(0, self.num_embeddings - 1)
            gathered_qs = qs_rows.index_select(0, safe_ids).contiguous()
            gathered_sc = sc_rows.index_select(0, safe_ids).contiguous()
            out_2d = dequantize_q4_0_tensor(
                gathered_qs,
                gathered_sc,
                int(flat_ids.numel()),
                self.embedding_dim,
                dtype=torch.bfloat16,
            )
            out_2d = torch.where(valid.unsqueeze(-1), out_2d, torch.zeros_like(out_2d))
            return out_2d.view(*input_ids.shape, self.embedding_dim)

        return q4_0_embedding(
            self.qs,
            self.scales,
            input_ids,
            vocab_size=self.num_embeddings,
            hidden_size=self.embedding_dim,
        )


def quantize_module_linears_to_q4_g128(
    module: nn.Module,
    *,
    device: torch.device | str | None = None,
    predicate: Callable[[str, nn.Linear], bool] | None = None,
    core_storage: Any = None,
) -> int:
    """Replace matching `nn.Linear` submodules with `Q4G128Linear`."""
    replacements: list[tuple[nn.Module, str, nn.Linear]] = []
    for full_name, child in module.named_modules():
        if not isinstance(child, nn.Linear) or child.in_features % Q4_G128_GROUP_SIZE != 0:
            continue
        if predicate is not None and not predicate(full_name, child):
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        replacements.append((parent, attr, child))

    for parent, attr, linear in replacements:
        setattr(parent, attr, Q4G128Linear.from_linear(linear, device=device, core_storage=core_storage))
    return len(replacements)


# ---------------------------------------------------------------------------
# Shard Discovery, Manifest Validation, & Leak-Free Streaming Loader
# ---------------------------------------------------------------------------


def drop_file_page_cache(path: Path) -> None:
    """Advise the OS to evict read-once shard pages on unified-memory hosts."""
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def discover_component_shards(component_dir: Path, *, index_names: tuple[str, ...]) -> list[Path]:
    """Resolve ordered safetensors shard paths in a Diffusers/Transformers component directory."""
    for index_name in index_names:
        index_path = component_dir / index_name
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            shard_names = sorted(set(weight_map.values()))
            if not shard_names:
                raise FileNotFoundError(f"safetensors index {index_path} lists no weight shards")
            shards = [component_dir / name for name in shard_names]
            missing = [str(p) for p in shards if not p.is_file()]
            if missing:
                raise FileNotFoundError(f"missing safetensors shard(s) in {component_dir}: {missing}")
            return shards

    discovered = sorted(component_dir.glob("*.safetensors"))
    if not discovered:
        raise FileNotFoundError(f"no .safetensors files found in {component_dir}")
    return discovered


def load_q4_manifest(snapshot_path: Path) -> dict[str, Any] | None:
    """Load and validate optional `q4_manifest.json` from a pre-packed SM87 Q4_G128 snapshot."""
    manifest_path = snapshot_path / "q4_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fmt = manifest.get("format")
    if fmt != Q4_G128_FORMAT_VERSION:
        raise ValueError(
            f"unsupported pre-packed Q4 manifest format {fmt!r} in {manifest_path}; "
            f"expected {Q4_G128_FORMAT_VERSION!r}"
        )
    return manifest


def resolve_quantization_and_embed_flag(
    snapshot_path: Path,
    *,
    quantization: str,
    quantize_embed_tokens: bool = True,
) -> tuple[dict[str, Any] | None, bool]:
    """Validate `q4_manifest.json` against `--quantization` and resolve `embed_tokens_quantized`."""
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(f"unsupported quantization {quantization!r}; expected one of {QUANTIZATION_CHOICES}")
    manifest = load_q4_manifest(snapshot_path)
    if quantization == "bf16":
        if manifest is not None:
            raise ValueError(
                f"snapshot {snapshot_path} is a pre-packed Q4_G128 checkpoint ({manifest.get('format')}); "
                "pass `--quantization q4_g128` to load it"
            )
        return None, False
    if manifest is not None and "embed_tokens_quantized" in manifest:
        embed_flag = bool(manifest["embed_tokens_quantized"])
    else:
        embed_flag = bool(quantize_embed_tokens)
    return manifest, embed_flag


def _install_prepacked_q4_module(
    root: nn.Module,
    module_path: str,
    qs: torch.Tensor,
    scales: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    quantize_embed_tokens: bool,
    device: torch.device,
    core_storage: Any,
) -> None:
    parent_path, _, attr = module_path.rpartition(".")
    parent_mod = root.get_submodule(parent_path) if parent_path else root
    target_mod = getattr(parent_mod, attr)
    if isinstance(target_mod, nn.Embedding):
        if not quantize_embed_tokens:
            raise ValueError(
                f"checkpoint contains pre-packed Q4 embedding at {module_path!r} "
                "but embed_tokens_quantized is False"
            )
        setattr(
            parent_mod,
            attr,
            Q4Embedding.from_prepacked(
                qs,
                scales,
                num_embeddings=target_mod.num_embeddings,
                embedding_dim=target_mod.embedding_dim,
                device=device,
                core_storage=core_storage,
            ),
        )
        return
    if not isinstance(target_mod, nn.Linear):
        raise RuntimeError(f"expected nn.Linear at {module_path!r}, found {type(target_mod).__name__}")
    setattr(
        parent_mod,
        attr,
        Q4G128Linear.from_prepacked(
            qs,
            scales,
            out_features=target_mod.out_features,
            in_features=target_mod.in_features,
            bias=bias,
            device=device,
            core_storage=core_storage,
        ),
    )


def stream_component_weights(
    root: nn.Module,
    shards: Sequence[Path],
    *,
    component_label: str,
    device: torch.device,
    dtype: torch.dtype,
    quantization: str = DEFAULT_QUANTIZATION,
    is_q4_linear: Callable[[str], bool] | None = None,
    core_storage: Any = None,
    is_dropped_key: Callable[[str], bool] | None = None,
    strip_prefix: str = "",
    quantize_embed_tokens: bool = False,
) -> None:
    """Stream safetensors shards onto `device`/persistent arena with zero bias double-allocation."""
    quant_active = quantization == "q4_g128"
    pending_pair: dict[str, tuple[str, torch.Tensor]] = {}
    pending_biases: dict[str, torch.Tensor] = {}

    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                norm_key = key.removeprefix(strip_prefix) if strip_prefix else key
                if is_dropped_key is not None and is_dropped_key(norm_key):
                    continue
                module_path, attr_name = norm_key.rsplit(".", 1) if "." in norm_key else ("", norm_key)

                if attr_name in ("q4_qs", "q4_scales"):
                    if not quant_active:
                        raise ValueError(
                            f"unexpected pre-packed Q4 tensor {key!r} while loading {component_label} in bf16"
                        )
                    cpu_part = reader.get_tensor(key)
                    other = pending_pair.pop(module_path, None)
                    if other is not None and other[0] != attr_name:
                        qs_t, sc_t = (cpu_part, other[1]) if attr_name == "q4_qs" else (other[1], cpu_part)
                        _install_prepacked_q4_module(
                            root,
                            module_path,
                            qs_t,
                            sc_t,
                            bias=pending_biases.pop(module_path, None),
                            quantize_embed_tokens=quantize_embed_tokens,
                            device=device,
                            core_storage=core_storage,
                        )
                    else:
                        pending_pair[module_path] = (attr_name, cpu_part)
                    continue

                if quant_active and quantize_embed_tokens and module_path == "embed_tokens" and attr_name == "weight":
                    cpu_tensor = reader.get_tensor(key)
                    if cpu_tensor.shape[1] % Q4_0_GROUP_SIZE == 0:
                        root.embed_tokens = Q4Embedding.from_float_tensor(
                            cpu_tensor, device=device, core_storage=core_storage
                        )
                        del cpu_tensor
                        continue

                if quant_active and is_q4_linear is not None and is_q4_linear(module_path):
                    parent_path, _, linear_attr = module_path.rpartition(".")
                    parent_mod = root.get_submodule(parent_path) if parent_path else root
                    target_mod = getattr(parent_mod, linear_attr)
                    if (
                        attr_name == "weight"
                        and isinstance(target_mod, nn.Linear)
                        and target_mod.in_features % Q4_G128_GROUP_SIZE == 0
                    ):
                        cpu_tensor = reader.get_tensor(key)
                        q4_mod = Q4G128Linear.from_float_tensor(
                            cpu_tensor,
                            bias=pending_biases.pop(module_path, None),
                            device=device,
                            core_storage=core_storage,
                        )
                        del cpu_tensor
                        setattr(parent_mod, linear_attr, q4_mod)
                        continue
                    if attr_name == "bias":
                        if isinstance(target_mod, Q4G128Linear):
                            # Weight arrived first: materialize BF16 bias once into persistent arena.
                            cpu_tensor = reader.get_tensor(key)
                            bias_t = materialize_persistent_tensor(
                                cpu_tensor, device=device, dtype=torch.bfloat16, core_storage=core_storage
                            )
                            del cpu_tensor
                            target_mod.bias = nn.Parameter(bias_t, requires_grad=False)
                            continue
                        if isinstance(target_mod, nn.Linear) and target_mod.in_features % Q4_G128_GROUP_SIZE == 0:
                            # Bias arrived before weight/q4_qs: stage CPU copy only so Q4G128Linear.__init__
                            # allocates persistent storage exactly once (zero arena leak).
                            pending_biases[module_path] = reader.get_tensor(key)
                            continue

                owner = root.get_submodule(module_path) if module_path else root
                is_param = owner._parameters.get(attr_name) is not None
                if not is_param and attr_name not in owner._buffers:
                    raise KeyError(f"unexpected {component_label} tensor {key!r}")
                existing = owner._parameters[attr_name] if is_param else owner._buffers[attr_name]
                cpu_tensor = reader.get_tensor(key)
                if existing is not None and tuple(cpu_tensor.shape) != tuple(existing.shape):
                    kind = "param" if is_param else "buffer"
                    raise RuntimeError(
                        f"shape mismatch for {component_label} {kind} {key!r}: checkpoint has "
                        f"{tuple(cpu_tensor.shape)}, model expects {tuple(existing.shape)}"
                    )
                target_dtype = dtype if (is_param or cpu_tensor.is_floating_point()) else cpu_tensor.dtype
                materialized = materialize_persistent_tensor(
                    cpu_tensor,
                    device=device,
                    dtype=target_dtype,
                    core_storage=core_storage,
                    record_numeric=(not is_param and not target_dtype.is_floating_point and not target_dtype.is_complex),
                )
                del cpu_tensor
                if is_param:
                    owner._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)
                else:
                    owner._buffers[attr_name] = materialized
        drop_file_page_cache(shard_path)

    if pending_pair or pending_biases:
        raise RuntimeError(
            f"unpaired {component_label} Q4 tensors: pairs={sorted(pending_pair)}, biases={sorted(pending_biases)}"
        )


def assert_no_meta_tensors(
    module: nn.Module,
    label: str,
    *,
    ignore: Callable[[str], bool] | None = None,
) -> None:
    meta_params = [n for n, p in module.named_parameters() if p.is_meta and (ignore is None or not ignore(n))]
    meta_buffers = [n for n, b in module.named_buffers() if b.is_meta and (ignore is None or not ignore(n))]
    if meta_params or meta_buffers:
        raise RuntimeError(f"unmaterialized meta tensors remain on {label}: params={meta_params}, buffers={meta_buffers}")


# ---------------------------------------------------------------------------
# Shared 3-Component Qwen3+DiT+VAE Loader, Finalizer, & Truncated Qwen3 Encoder
# ---------------------------------------------------------------------------


def load_qwen3_diffusion_components(
    snapshot: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    quantization: str,
    transformer_cls: type[nn.Module],
    is_dit_q4_linear: Callable[[str], bool],
    vae_cls: type[nn.Module],
    include_vae_encoder: bool,
    quantize_embed_tokens: bool = True,
    max_retained_layers: int | None = None,
    core_storage: Any = None,
    post_q4_hook: Callable[[Any, Any], None] | None = None,
) -> tuple[Any, Any, Any]:
    """Stream `Qwen3Model`, DiT transformer, and BF16 VAE from a raw or pre-packed snapshot."""
    from transformers import Qwen3Config, Qwen3Model
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    snapshot_path = Path(snapshot)
    torch_device = torch.device(device)
    _, effective_quantize_embed = resolve_quantization_and_embed_flag(
        snapshot_path, quantization=quantization, quantize_embed_tokens=quantize_embed_tokens
    )
    if quantization == "q4_g128":
        assert_sm87_q4_cuda_ready(torch_device, require_q4_embed=effective_quantize_embed)

    # 1. Text encoder (retained layers only).
    te_dir = snapshot_path / "text_encoder"
    qwen_config = Qwen3Config.from_json_file(str(te_dir / "config.json"))
    retained = (
        int(qwen_config.num_hidden_layers) - 1 if max_retained_layers is None else int(max_retained_layers)
    )
    def _drop_qwen(key: str) -> bool:
        return is_dropped_qwen3_key(key, retained)

    with torch.device("meta"):
        text_encoder = Qwen3Model(qwen_config)
    rotary_emb = Qwen3RotaryEmbedding(config=qwen_config)
    move_module_persistent(rotary_emb, device=torch_device, core_storage=core_storage)
    text_encoder.rotary_emb = rotary_emb
    stream_component_weights(
        text_encoder,
        discover_component_shards(
            te_dir, index_names=("model.safetensors.index.json", "pytorch_model.safetensors.index.json")
        ),
        component_label="text_encoder",
        device=torch_device,
        dtype=dtype,
        quantization=quantization,
        is_q4_linear=lambda path: is_qwen3_text_encoder_q4_linear(path, max_text_layers=retained),
        core_storage=core_storage,
        is_dropped_key=_drop_qwen,
        strip_prefix="model.",
        quantize_embed_tokens=effective_quantize_embed,
    )
    assert_no_meta_tensors(text_encoder, f"Qwen3Model (layers 0..{retained - 1})", ignore=_drop_qwen)
    text_encoder.eval()

    # 2. Transformer.
    tr_dir = snapshot_path / "transformer"
    with torch.device("meta"):
        transformer = transformer_cls.from_config(json.loads((tr_dir / "config.json").read_text(encoding="utf-8")))
    stream_component_weights(
        transformer,
        discover_component_shards(
            tr_dir, index_names=("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json")
        ),
        component_label="transformer",
        device=torch_device,
        dtype=dtype,
        quantization=quantization,
        is_q4_linear=is_dit_q4_linear,
        core_storage=core_storage,
    )
    assert_no_meta_tensors(transformer, transformer_cls.__name__)
    transformer.eval()
    gc.collect()

    # 3. VAE (BF16; optionally dropping encoder + quant_conv).
    vae_dir = snapshot_path / "vae"
    with torch.device("meta"):
        vae = vae_cls.from_config(json.loads((vae_dir / "config.json").read_text(encoding="utf-8")))
    skip_vae: tuple[str, ...] = () if include_vae_encoder else ("encoder.", "quant_conv.")
    drop_vae = (lambda k: k.startswith(skip_vae)) if skip_vae else None
    stream_component_weights(
        vae,
        discover_component_shards(
            vae_dir, index_names=("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json")
        ),
        component_label="vae",
        device=torch_device,
        dtype=dtype,
        quantization="bf16",
        core_storage=core_storage,
        is_dropped_key=drop_vae,
    )
    if include_vae_encoder:
        meta_enc = [n for n, p in vae.named_parameters() if p.is_meta and n.startswith(("encoder.", "quant_conv."))]
        if meta_enc:
            raise RuntimeError(
                f"{vae_cls.__name__} encoder weights missing in {vae_dir} ({len(meta_enc)} meta tensors); "
                "pass `--no-enable-edits` for T2I-only export"
            )
    else:
        vae.encoder = None
        vae.quant_conv = None
    assert_no_meta_tensors(vae, vae_cls.__name__, ignore=drop_vae)
    vae.eval()

    if quantization == "q4_g128" and post_q4_hook is not None:
        post_q4_hook(transformer, vae)
    return text_encoder, transformer, vae


def finalize_q4_or_bf16_components(
    encode_stage: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
    *,
    quantization: str,
    is_dit_q4_linear: Callable[[str], bool],
    post_q4_hook: Callable[[Any, Any], None],
    device: torch.device | str,
    core_storage: Any = None,
) -> None:
    """Validate/apply Q4 quantization when requested, move all 3 modules to persistent storage, and eval()."""
    torch_device = torch.device(device)
    already_q4 = any(isinstance(m, Q4G128Linear) for m in transformer.modules())
    embed_mod = getattr(encode_stage, "embed_tokens", None)
    will_quantize_embed = (
        not already_q4
        and isinstance(embed_mod, nn.Embedding)
        and embed_mod.embedding_dim % Q4_0_GROUP_SIZE == 0
    )
    require_q4_embed = isinstance(embed_mod, Q4Embedding) or will_quantize_embed

    if quantization == "q4_g128":
        assert_sm87_q4_cuda_ready(torch_device, require_q4_embed=require_q4_embed)
        if not already_q4:
            quantize_module_linears_to_q4_g128(
                encode_stage,
                device=torch_device,
                predicate=lambda name, _lin: is_qwen3_text_encoder_q4_linear(name),
                core_storage=core_storage,
            )
            if will_quantize_embed and isinstance(embed_mod, nn.Embedding):
                encode_stage.embed_tokens = Q4Embedding.from_embedding(
                    embed_mod, device=torch_device, core_storage=core_storage
                )
            quantize_module_linears_to_q4_g128(
                transformer,
                device=torch_device,
                predicate=lambda name, _lin: is_dit_q4_linear(name),
                core_storage=core_storage,
            )
        post_q4_hook(transformer, vae)
    elif already_q4:
        raise ValueError("received Q4G128Linear modules while --quantization bf16 is selected")

    if torch_device.type == "cuda":
        torch.cuda.set_device(torch_device)
    move_module_persistent(encode_stage, device=torch_device, core_storage=core_storage)
    move_module_persistent(transformer, device=torch_device, core_storage=core_storage)
    move_module_persistent(vae, device=torch_device, core_storage=core_storage)
    gc.collect()
    encode_stage.eval()
    transformer.eval()
    vae.eval()


class Qwen3TruncatedTextEncoder(nn.Module):
    """Truncated Qwen3 text encoder returning one or stacked intermediate hidden states."""

    def __init__(
        self,
        text_encoder: nn.Module,
        *,
        out_layers: Sequence[int] | None = None,
        pad_token_id: int | None = None,
    ) -> None:
        super().__init__()
        backbone = text_encoder.model if hasattr(text_encoder, "model") else text_encoder
        if not hasattr(backbone, "layers") or not hasattr(backbone, "embed_tokens"):
            raise ValueError("Qwen3TruncatedTextEncoder requires a Qwen3Model or Qwen3ForCausalLM")
        if out_layers is None:
            if len(backbone.layers) < 2:
                raise ValueError("Qwen3TruncatedTextEncoder requires a Qwen3Model with at least 2 layers")
            resolved_layers = (len(backbone.layers) - 1,)
        else:
            resolved_layers = tuple(int(k) for k in out_layers)
            if not resolved_layers or min(resolved_layers) < 1 or len(backbone.layers) < max(resolved_layers):
                raise ValueError(f"invalid out_layers={out_layers!r} for {len(backbone.layers)}-layer Qwen3Model")
        self.out_layers = resolved_layers
        self._capture_zero_based = frozenset(k - 1 for k in resolved_layers)
        self.pad_token_id = None if pad_token_id is None else int(pad_token_id)
        self.base_hidden_size = int(backbone.config.hidden_size)
        self.hidden_size = self.base_hidden_size * len(resolved_layers)
        self.embed_tokens = backbone.embed_tokens
        self.rotary_emb = backbone.rotary_emb
        self.layers = nn.ModuleList(list(backbone.layers[: max(resolved_layers)]))

    def forward(
        self,
        input_ids: torch.Tensor,
        text_length: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError(f"expected 2-D input_ids (B, L), got {tuple(input_ids.shape)}")
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        positions = torch.arange(seq_len, device=device, dtype=torch.long)
        ids = input_ids
        valid_key: torch.Tensor | None = None
        if text_length is not None:
            lengths = text_length.to(device=device, dtype=torch.long).reshape(-1).clamp(1, seq_len)
            if lengths.numel() == 1 and batch_size > 1:
                lengths = lengths.expand(batch_size)
            valid_key = positions.unsqueeze(0) < lengths.unsqueeze(1)
            if self.pad_token_id is not None:
                ids = torch.where(
                    valid_key, input_ids, torch.full((1,), self.pad_token_id, dtype=input_ids.dtype, device=device)
                )
        elif attention_mask is not None:
            valid_key = attention_mask.to(device=device) > 0

        hidden_states = self.embed_tokens(ids)
        position_ids = positions.unsqueeze(0).expand(batch_size, seq_len)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        causal_mask: torch.Tensor | None = None
        if valid_key is not None:
            allowed = ((positions.unsqueeze(0) <= positions.unsqueeze(1)).unsqueeze(0) & valid_key.unsqueeze(1)).unsqueeze(1)
            causal_mask = torch.zeros(allowed.shape, dtype=hidden_states.dtype, device=device).masked_fill(
                ~allowed, float("-inf")
            )

        captured: dict[int, torch.Tensor] = {}
        for idx, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=None,
                position_embeddings=position_embeddings,
            )
            if idx in self._capture_zero_based:
                captured[idx + 1] = hidden_states
        if len(self.out_layers) == 1:
            return captured[self.out_layers[0]]
        return (
            torch.stack([captured[k] for k in self.out_layers], dim=1)
            .permute(0, 2, 1, 3)
            .reshape(batch_size, seq_len, self.hidden_size)
            .contiguous()
        )


# ---------------------------------------------------------------------------
# Shared Q4 Optimization Hooks (Fused RMSNorm, In-Place VAE SiLU, Shared Q8)
# ---------------------------------------------------------------------------


def enable_fused_rms_norm(module: nn.Module) -> None:
    """Replace unfused FP32-casting Diffusers RMSNorm with fused `F.rms_norm`."""
    from diffusers.models.normalization import RMSNorm

    def _rms_forward_fused(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        out = F.rms_norm(hidden_states, (hidden_states.shape[-1],), self.weight, self.eps)
        if getattr(self, "bias", None) is not None:
            out = out + self.bias
        return out

    for sub in module.modules():
        if isinstance(sub, RMSNorm) and getattr(sub, "elementwise_affine", True):
            sub.forward = types.MethodType(_rms_forward_fused, sub)


def enable_inplace_vae_silu(vae: nn.Module) -> None:
    """Switch VAE decoder (and encoder when present) `nn.SiLU` layers to in-place execution."""
    for branch_name in ("decoder", "encoder"):
        branch = getattr(vae, branch_name, None)
        if branch is None:
            continue
        for sub in branch.modules():
            if isinstance(sub, nn.SiLU) and not sub.inplace:
                sub.inplace = True


def maybe_prequant_q4_g128(
    x: torch.Tensor, linear: nn.Module
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Pre-quantize a shared activation once across parallel `Q4G128Linear` projections."""
    if not isinstance(linear, Q4G128Linear):
        return None
    rows = x.numel() // linear.in_features
    if rows <= 0:
        return None
    return quantize_per_row_s8_for_q4_g128(x.reshape(rows, linear.in_features))


def project_qkv_shared(
    x: torch.Tensor, q_proj: nn.Module, k_proj: nn.Module, v_proj: nn.Module
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Q/K/V projections sharing one per-row INT8 activation quantization across Q4G128Linear."""
    shared_q8 = maybe_prequant_q4_g128(x, q_proj)
    if shared_q8 is not None and isinstance(k_proj, Q4G128Linear) and isinstance(v_proj, Q4G128Linear):
        return q_proj(x, pre_q8=shared_q8), k_proj(x, pre_q8=shared_q8), v_proj(x, pre_q8=shared_q8)
    return q_proj(x), k_proj(x), v_proj(x)


# ---------------------------------------------------------------------------
# Single Shared Feathered 2-D Tiled VAE Helper (Decode & Encode)
# ---------------------------------------------------------------------------


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    stride = max(1, tile - overlap)
    starts: list[int] = []
    pos = 0
    while pos + tile < length:
        starts.append(pos)
        pos += stride
    last = length - tile
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _feather_weights_1d(
    count: int,
    tile_out: int,
    blend_out: int,
    device: torch.device,
) -> list[torch.Tensor]:
    ramp = (
        torch.arange(1, blend_out + 1, device=device, dtype=torch.float32) / float(blend_out + 1)
        if blend_out > 0
        else None
    )
    weights: list[torch.Tensor] = []
    for idx in range(count):
        w = torch.ones((tile_out,), dtype=torch.float32, device=device)
        if ramp is not None:
            if idx > 0:
                w[:blend_out] = ramp
            if idx + 1 < count:
                w[-blend_out:] = torch.minimum(w[-blend_out:], ramp.flip(0))
        weights.append(w)
    return weights


def feathered_tiled_2d(
    x: torch.Tensor,
    tile_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    tile_latent_size: int | None,
    tile_latent_overlap: int,
    scale_num: int,
    scale_den: int,
    out_channels: int,
) -> torch.Tensor:
    """Execute static-shape feathered 2-D tiled VAE decode (`8/1`) or encode (`1/8`).

    When `tile_latent_size is None` or the input fits within a single tile, calls
    `tile_fn(x)` directly. All tiling coordinates are specified in latent grid
    units (`h_lat, w_lat`).
    """
    if tile_latent_overlap < 0:
        raise ValueError(f"tile_latent_overlap must be non-negative, got {tile_latent_overlap}")
    if scale_num <= 0 or scale_den <= 0:
        raise ValueError(f"scale_num and scale_den must be positive, got ({scale_num}, {scale_den})")
    if tile_latent_size is None:
        return tile_fn(x)
    if tile_latent_size <= 0:
        raise ValueError(f"tile_latent_size must be positive, got {tile_latent_size}")

    batch_size, _, in_h, in_w = x.shape
    if in_h % scale_den != 0 or in_w % scale_den != 0:
        raise ValueError(f"input spatial shape ({in_h}, {in_w}) must be divisible by scale_den={scale_den}")
    h_lat = in_h // scale_den
    w_lat = in_w // scale_den
    tile_lat = int(tile_latent_size)
    if h_lat <= tile_lat and w_lat <= tile_lat:
        return tile_fn(x)
    overlap_lat = min(int(tile_latent_overlap), tile_lat // 2)
    tile_h = min(tile_lat, h_lat)
    tile_w = min(tile_lat, w_lat)
    y_starts = _tile_starts(h_lat, tile_h, overlap_lat)
    x_starts = _tile_starts(w_lat, tile_w, overlap_lat)

    out_h = h_lat * scale_num
    out_w = w_lat * scale_num
    tile_h_out = tile_h * scale_num
    tile_w_out = tile_w * scale_num
    blend_out = overlap_lat * scale_num
    device = x.device

    wy_list = _feather_weights_1d(len(y_starts), tile_h_out, blend_out, device)
    wx_list = _feather_weights_1d(len(x_starts), tile_w_out, blend_out, device)

    acc = torch.zeros((batch_size, out_channels, out_h, out_w), dtype=torch.float32, device=device)
    weight_acc = torch.zeros((1, 1, out_h, out_w), dtype=torch.float32, device=device)

    for yi, y0 in enumerate(y_starts):
        y1 = y0 + tile_h
        wy = wy_list[yi]
        iy0, iy1 = y0 * scale_den, y1 * scale_den
        oy0, oy1 = y0 * scale_num, y1 * scale_num
        for xi, x0 in enumerate(x_starts):
            x1 = x0 + tile_w
            ix0, ix1 = x0 * scale_den, x1 * scale_den
            ox0, ox1 = x0 * scale_num, x1 * scale_num
            tile_in = x[:, :, iy0:iy1, ix0:ix1].contiguous()
            tile_out = tile_fn(tile_in).to(torch.float32)
            mask = (wy[:, None] * wx_list[xi][None, :]).view(1, 1, tile_h_out, tile_w_out)
            acc[:, :, oy0:oy1, ox0:ox1].add_(tile_out * mask)
            weight_acc[:, :, oy0:oy1, ox0:ox1].add_(mask)

    return (acc / weight_acc.clamp_min(1e-6)).to(x.dtype)
