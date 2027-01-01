# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Lean self-contained Helios diffusion graph-capture, RNG, flow-matching, and vision glue.

Provides the exact Helios `STATE_ROWS`, 17-word `completion_records`, Philox 4x32-10
stateless Gaussian noise, rectified-flow Euler schedule, Qwen-layout vision upload/publish,
and CUDA graph capture helpers shared across SM87 diffusion recipes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from ignition.components.capacity import request_capacity
from ignition.components.completion import COMPLETION_FRAMES, VECTOR_TOKENS_FIELD
from ignition.components.sampling import ERROR, FINISHED, INACTIVE, RUNNING
from ignition.components.state import StateLayout, StateStorage, gather_rows, scatter_rows
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.diffusion import diffusion_server_config
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import (
    PromptEncoder,
    frontend_assets,
    prepare_frontend,
    verified_text_asset,
)
from ignition.preparation.model import PreparedModel
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    capture_graph,
    instantiate_graph,
    record_export_graph,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion_params import (
    QWEN_UNPATCH_MAX_GRID_SIDE,
    QWEN_UNPATCH_MAX_PIXELS_SIDE,
    QWEN_UNPATCH_PATCH_SIZE,
    QWEN_VISION_PATCHES_PER_FEATURE,
    QWEN_VISION_PIXEL_WIDTH,
    QWEN_VISION_POSITION_EMBEDDINGS,
    Resolution,
    diffusion_text_buckets,
)
from .sm87_q4_diffusion import register_numeric_buffers

COMPLETION_RECORD_FIELDS = VECTOR_TOKENS_FIELD + 1
STATUS_INACTIVE = INACTIVE
STATUS_RUNNING = RUNNING
STATUS_FINISHED = FINISHED
STATUS_ERROR = ERROR

DIFFUSION_ENCODE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
    "token_ids",
    "query_lengths",
)
DIFFUSION_DENOISE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
    "diffusion_step_index",
)
DIFFUSION_DECODE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
)

# Random123 Philox 4x32-10 constants.
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_M0_LO, _M0_HI = _PHILOX_M0 & 0xFFFF, _PHILOX_M0 >> 16
_M1_LO, _M1_HI = _PHILOX_M1 & 0xFFFF, _PHILOX_M1 >> 16
_MASK32 = 0xFFFFFFFF
_INV_2_24 = 1.0 / 16777216.0
_TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Flow-Matching Schedule, RoPE Resolution Selector, & RGB Output Conversion
# ---------------------------------------------------------------------------


def flow_match_shifted_sigmas(
    num_inference_steps: int,
    *,
    shift: float = 3.0,
    use_dynamic_shifting: bool = False,
    mu: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build shifted rectified-flow float32 `(sigmas, timesteps)` matching Diffusers."""
    if type(num_inference_steps) is not int or num_inference_steps < 1:
        raise ValueError(f"num_inference_steps must be a positive integer, got {num_inference_steps}")
    raw = torch.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps, dtype=torch.float64)
    if use_dynamic_shifting:
        if mu is None:
            raise ValueError("mu is required when use_dynamic_shifting is True")
        exp_mu = torch.exp(torch.tensor(float(mu), dtype=torch.float64))
        shifted = exp_mu / (exp_mu + (1.0 / raw - 1.0))
    else:
        if shift <= 0:
            raise ValueError(f"shift must be positive, got {shift}")
        s = float(shift)
        shifted = s * raw / (1.0 + (s - 1.0) * raw)
    sigmas_active = shifted.to(torch.float32)
    sigmas = torch.cat((sigmas_active, torch.zeros(1, dtype=torch.float32)))
    model_timesteps = (1000.0 - sigmas_active * 1000.0) / 1000.0
    return sigmas, model_timesteps


def normalize_step_index(step_index: int | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(step_index, int):
        return torch.full((1,), step_index, dtype=torch.int64, device=device)
    if not isinstance(step_index, torch.Tensor):
        raise TypeError(f"step_index must be int or torch.Tensor, got {type(step_index).__name__}")
    if step_index.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"step_index tensor must be int32 or int64, got {step_index.dtype}")
    return step_index.to(device=device, dtype=torch.int64).reshape(-1)


class FixedSigmaSchedule(nn.Module):
    """Device-resident sigma and timestep table with clamped zero-sync indexing."""

    def __init__(self, sigmas: torch.Tensor, timesteps: torch.Tensor, *, data_ward: bool = True) -> None:
        super().__init__()
        if sigmas.ndim != 1 or timesteps.ndim != 1 or sigmas.numel() != timesteps.numel() + 1:
            raise ValueError("sigmas must have length len(timesteps) + 1")
        self.num_steps = int(timesteps.numel())
        self.data_ward = bool(data_ward)
        self.register_buffer("sigmas", sigmas.to(torch.float32).contiguous(), persistent=True)
        self.register_buffer("timesteps", timesteps.to(torch.float32).contiguous(), persistent=True)

    def clamped_step_index(self, step_index: int | torch.Tensor) -> torch.Tensor:
        return normalize_step_index(step_index, self.timesteps.device).clamp(0, self.num_steps - 1)

    def timestep_at(self, step_index: int | torch.Tensor) -> torch.Tensor:
        idx = self.clamped_step_index(step_index)
        return self.timesteps.index_select(0, idx)

    def step(
        self,
        latents: torch.Tensor,
        velocity: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        idx = self.clamped_step_index(step_index)
        sigma = self.sigmas.index_select(0, idx).to(device=latents.device, dtype=torch.float32)
        sigma_next = self.sigmas.index_select(0, idx + 1).to(device=latents.device, dtype=torch.float32)
        dt = (sigma - sigma_next) if self.data_ward else (sigma_next - sigma)
        dt_view = dt.reshape(1) if dt.numel() == 1 else dt.reshape(latents.shape[0], *([1] * (latents.ndim - 1)))
        x_next = latents.to(torch.float32) + dt_view * velocity.to(torch.float32)
        return x_next.to(dtype=latents.dtype if out_dtype is None else out_dtype)


def select_resolution_pair(
    table_a: torch.Tensor,
    table_b: torch.Tensor,
    resolution_widths: torch.Tensor,
    resolution_heights: torch.Tensor,
    image_width: torch.Tensor | None,
    image_height: torch.Tensor | None,
    *,
    keep_leading_dim: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select one `(table_a[i], table_b[i])` pair matching `(image_width, image_height)` without host sync."""
    count = int(resolution_widths.shape[0])
    out_a = table_a[0:1] if keep_leading_dim else table_a[0]
    out_b = table_b[0:1] if keep_leading_dim else table_b[0]
    if count == 1 or image_width is None or image_height is None:
        return out_a, out_b
    w = image_width.to(device=resolution_widths.device, dtype=torch.int32).reshape(1)
    h = image_height.to(device=resolution_heights.device, dtype=torch.int32).reshape(1)
    matches = (resolution_widths == w) & (resolution_heights == h)
    for idx in range(1, count):
        entry_a = table_a[idx : idx + 1] if keep_leading_dim else table_a[idx]
        entry_b = table_b[idx : idx + 1] if keep_leading_dim else table_b[idx]
        out_a = torch.where(matches[idx], entry_a, out_a)
        out_b = torch.where(matches[idx], entry_b, out_b)
    return out_a, out_b


def unit_range_rgb_to_uint8_hwc(rgb: torch.Tensor) -> torch.Tensor:
    """Convert `[-1, 1]` `(B, 3, H, W)` RGB tensor to contiguous `uint8[B, H, W, 3]`."""
    scaled = torch.round((rgb.to(torch.float32) * 0.5 + 0.5).clamp_(0.0, 1.0) * 255.0)
    return scaled.to(torch.uint8).permute(0, 2, 3, 1).contiguous()


# ---------------------------------------------------------------------------
# Deterministic Stateless Philox 4x32-10 Gaussian Noise
# ---------------------------------------------------------------------------


def _mulhilo32(x: torch.Tensor, mult_lo: int, mult_hi: int) -> tuple[torch.Tensor, torch.Tensor]:
    p_lo = x * mult_lo
    p_hi = x * mult_hi
    combined = p_lo + ((p_hi & 0xFFFF) << 16)
    return ((p_hi >> 16) + (combined >> 32)) & _MASK32, combined & _MASK32


def _unpack_uint64_words(value: int | torch.Tensor, *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(value, int):
        return (
            torch.full((1,), value & _MASK32, dtype=torch.int64, device=device),
            torch.full((1,), (value >> 32) & _MASK32, dtype=torch.int64, device=device),
        )
    if value.dtype == torch.int32:
        flat = value.to(device=device, dtype=torch.int64).reshape(-1)
        return flat & _MASK32, torch.zeros_like(flat)
    words = value.to(device=device).reshape(-1, 1).contiguous().view(torch.int32)
    return words[:, 0].to(torch.int64) & _MASK32, words[:, 1].to(torch.int64) & _MASK32


def philox_normal(
    shape: tuple[int, ...],
    seed: int | torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Generate deterministic `N(0, 1)` Gaussian noise keyed by explicit `seed` without host sync."""
    shape = tuple(shape)
    dev = (
        torch.device(device)
        if device is not None
        else (seed.device if isinstance(seed, torch.Tensor) else torch.device("cpu"))
    )
    k0, k1 = _unpack_uint64_words(seed, device=dev)
    elems = math.prod(shape)
    num_blocks = (elems + 3) // 4
    c0 = torch.arange(num_blocks, dtype=torch.int64, device=dev).unsqueeze(0)
    c1 = torch.zeros_like(c0)
    c2 = torch.zeros_like(c0)
    c3 = torch.zeros_like(c0)
    key0 = k0.reshape(1, 1) & _MASK32
    key1 = k1.reshape(1, 1) & _MASK32
    x0, x1, x2, x3 = c0 & _MASK32, c1, c2, c3
    for _ in range(10):
        hi0, lo0 = _mulhilo32(x0, _M0_LO, _M0_HI)
        hi1, lo1 = _mulhilo32(x2, _M1_LO, _M1_HI)
        x0 = hi1 ^ x1 ^ key0
        x1 = lo1
        x2 = hi0 ^ x3 ^ key1
        x3 = lo0
        key0 = (key0 + _PHILOX_W0) & _MASK32
        key1 = (key1 + _PHILOX_W1) & _MASK32
    u1a = ((x0 >> 8).to(torch.float32) + 1.0) * _INV_2_24
    u2a = (x1 >> 8).to(torch.float32) * _INV_2_24
    u1b = ((x2 >> 8).to(torch.float32) + 1.0) * _INV_2_24
    u2b = (x3 >> 8).to(torch.float32) * _INV_2_24
    ra = torch.sqrt(-2.0 * torch.log(u1a))
    rb = torch.sqrt(-2.0 * torch.log(u1b))
    flat = torch.stack(
        (ra * torch.cos(_TWO_PI * u2a), ra * torch.sin(_TWO_PI * u2a), rb * torch.cos(_TWO_PI * u2b), rb * torch.sin(_TWO_PI * u2b)),
        dim=-1,
    ).reshape(-1)[:elems]
    return flat.reshape(shape).to(dtype=dtype)


# ---------------------------------------------------------------------------
# Helios STATE_ROWS Layout & Arena (backed directly by ignition.components.state)
# ---------------------------------------------------------------------------


def diffusion_state_layout(
    *,
    prompt_shape: tuple[int, ...],
    latent_shape: tuple[int, ...],
    prompt_dtype: torch.dtype = torch.bfloat16,
    latent_dtype: torch.dtype = torch.float32,
    extra_regions: Sequence[tuple[str, tuple[int, ...], torch.dtype]] = (),
) -> StateLayout:
    """Build a 256-byte-aligned Ignition `StateLayout` for diffusion request state."""
    return StateLayout.from_specs(
        (
            ("prompt_embeds", tuple(prompt_shape), prompt_dtype),
            ("text_length", (1,), torch.int32),
            ("latents", tuple(latent_shape), latent_dtype),
            ("step_index", (1,), torch.int32),
            ("seed", (1,), torch.int64),
            *extra_regions,
        )
    )


@dataclass(frozen=True)
class DiffusionStateArena(StateStorage):
    """Thin diffusion wrapper over `ignition.components.state.StateStorage`."""

    @property
    def slots(self) -> int:
        return int(self.backing.shape[0])

    @classmethod
    def allocate_diffusion(
        cls,
        layout: StateLayout,
        slots: int,
        device: torch.device | str,
        *,
        storage: Any = None,
        backed_slots: int | None = None,
    ) -> DiffusionStateArena:
        base = StateStorage.allocate(layout, slots, device, storage=storage, backed_slots=backed_slots)
        return cls(backing=base.backing, layout=base.layout, memory_capacity=base.memory_capacity)

    def slot_view(self, slot: int, name: str) -> torch.Tensor:
        return self.region(name)[slot]

    def gather_region(self, name: str, rows: torch.Tensor, destination: torch.Tensor) -> torch.Tensor:
        return gather_rows(self.region(name), rows, destination)

    def scatter_region(
        self,
        name: str,
        source: torch.Tensor,
        rows: torch.Tensor,
        active: torch.Tensor,
    ) -> None:
        destination = self.region(name)
        src = source if source.dtype == destination.dtype else source.to(device=destination.device, dtype=destination.dtype)
        scatter_rows(src, rows, destination, active, memory_capacity=self.memory_capacity)


# ---------------------------------------------------------------------------
# Execution Buffers, Completion Writer, & Stage Graph Forwards
# ---------------------------------------------------------------------------


class DiffusionSession:
    def __init__(self) -> None:
        self.frozen = False
        self.closed = False

    def freeze(self) -> None:
        self.frozen = True

    def close(self) -> None:
        self.closed = True


@dataclass(frozen=True)
class DiffusionResolutionSpec:
    width: int
    height: int
    patch_tokens: int

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height}"

    @property
    def output_buffer_name(self) -> str:
        return f"rgb_output_{self.width}x{self.height}"


def resolution_specs_from_canvas(
    resolutions: Sequence[Resolution], *, patch_stride: int
) -> tuple[DiffusionResolutionSpec, ...]:
    specs: list[DiffusionResolutionSpec] = []
    for res in resolutions:
        if res.width % patch_stride or res.height % patch_stride:
            raise ValueError(f"resolution {res.label} must be divisible by patch stride {patch_stride}")
        specs.append(
            DiffusionResolutionSpec(
                width=res.width,
                height=res.height,
                patch_tokens=(res.width // patch_stride) * (res.height // patch_stride),
            )
        )
    return tuple(specs)


@dataclass(frozen=True)
class DiffusionExecutionBuffers:
    frame_index: torch.Tensor
    submission_sequence: torch.Tensor
    completion_records: torch.Tensor
    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    sampling_seed: torch.Tensor
    image_width: torch.Tensor
    image_height: torch.Tensor
    diffusion_step_count: torch.Tensor
    diffusion_step_index: torch.Tensor
    token_ids: torch.Tensor
    query_lengths: torch.Tensor
    arena: DiffusionStateArena
    rgb_outputs: Mapping[str, torch.Tensor]

    @classmethod
    def allocate(
        cls,
        *,
        max_active: int,
        max_text_tokens: int,
        layout: StateLayout,
        resolutions: Sequence[DiffusionResolutionSpec],
        device: torch.device,
        core_storage: Any = None,
    ) -> DiffusionExecutionBuffers:
        slots = request_capacity(max_active)
        state_rows = 1 + slots
        arena = DiffusionStateArena.allocate_diffusion(
            layout, state_rows, device, storage=core_storage, backed_slots=state_rows
        )

        def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            frame_index=zeros((1,), torch.int32),
            submission_sequence=zeros((1,), torch.int64),
            completion_records=zeros((COMPLETION_FRAMES, slots, COMPLETION_RECORD_FIELDS), torch.int64),
            request_state_rows=zeros((slots, 1), torch.int32),
            row_slot_ids=torch.full((slots,), -1, dtype=torch.int32, device=device),
            row_generations=zeros((slots,), torch.int64),
            live_rows=zeros((1,), torch.int32),
            sampling_seed=zeros((slots,), torch.int64),
            image_width=zeros((slots,), torch.int32),
            image_height=zeros((slots,), torch.int32),
            diffusion_step_count=zeros((slots,), torch.int32),
            diffusion_step_index=zeros((slots,), torch.int32),
            token_ids=zeros((max_text_tokens,), torch.int32),
            query_lengths=zeros((slots,), torch.int32),
            arena=arena,
            rgb_outputs={
                spec.output_buffer_name: zeros((1, spec.height, spec.width, 3), torch.uint8)
                for spec in resolutions
            },
        )

    @property
    def slots(self) -> int:
        return int(self.completion_records.shape[1])

    def as_buffer_dict(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {
            "frame_index": self.frame_index,
            "submission_sequence": self.submission_sequence,
            "completion_records": self.completion_records,
            "request_state_rows": self.request_state_rows,
            "row_slot_ids": self.row_slot_ids,
            "row_generations": self.row_generations,
            "live_rows": self.live_rows,
            "sampling_seed": self.sampling_seed,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "diffusion_step_count": self.diffusion_step_count,
            "diffusion_step_index": self.diffusion_step_index,
            "token_ids": self.token_ids,
            "query_lengths": self.query_lengths,
            "state_pool": self.arena.backing,
            "memory_capacity": self.arena.memory_capacity,
        }
        result.update(self.rgb_outputs)
        return result

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.frame_index,
            self.submission_sequence,
            self.completion_records,
            self.request_state_rows,
            self.row_slot_ids,
            self.row_generations,
            self.live_rows,
            self.sampling_seed,
            self.image_width,
            self.image_height,
            self.diffusion_step_count,
            self.diffusion_step_index,
            self.token_ids,
            self.query_lengths,
            *self.rgb_outputs.values(),
        )

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        return storage_ranges(list(self.zero_tensors()))


def register_module_numeric_buffers(modules: Sequence[nn.Module], *, core_storage: Any = None) -> None:
    """Record non-floating module buffers (such as packed Q4 `qs` and index tables) as numeric."""
    collected = [buf for module in modules for buf in module.buffers()]
    register_numeric_buffers(collected, core_storage=core_storage)


def write_diffusion_completion(
    *,
    completion_records: torch.Tensor,
    frame_index: torch.Tensor,
    submission_sequence: torch.Tensor,
    row_slot_ids: torch.Tensor,
    row_generations: torch.Tensor,
    live_rows: torch.Tensor,
    consumed_tokens: torch.Tensor,
    generated_tokens: torch.Tensor,
    status_value: int | torch.Tensor,
    slot_indices: torch.Tensor,
    error_code: int | torch.Tensor = 0,
) -> None:
    """Write 17-field Helios `completion_records` for the single-row active frame without host sync."""
    device = completion_records.device
    slots = completion_records.shape[1]
    slot_id = row_slot_ids[:1].to(torch.int64)
    generation = row_generations[:1].to(torch.int64)
    active = (live_rows[0].to(torch.int64) > 0) & (slot_id >= 0) & (slot_id < slots)

    seq = submission_sequence[0].to(torch.int64).reshape(1)
    consumed = consumed_tokens[:1].to(torch.int64)
    generated = generated_tokens[:1].to(torch.int64)
    zeros = torch.zeros((1,), dtype=torch.int64, device=device)
    neg_ones = torch.full((1,), -1, dtype=torch.int64, device=device)
    ones = torch.ones((1,), dtype=torch.int64, device=device)
    status = (
        status_value.to(device=device, dtype=torch.int64).reshape(1)
        if isinstance(status_value, torch.Tensor)
        else torch.full((1,), int(status_value), dtype=torch.int64, device=device)
    )
    err = (
        error_code.to(device=device, dtype=torch.int64).reshape(1)
        if isinstance(error_code, torch.Tensor)
        else torch.full((1,), int(error_code), dtype=torch.int64, device=device)
    )
    candidate = torch.stack(
        (
            generation, seq, consumed, generated, neg_ones, status, err, zeros,
            zeros, zeros, zeros, zeros, neg_ones, zeros, zeros, ones, neg_ones,
        ),
        dim=-1,
    )
    match = active & (slot_id == slot_indices)
    per_slot = torch.where(match.unsqueeze(-1), candidate, 0)
    completion_records.index_copy_(0, frame_index.to(torch.long).reshape(1), per_slot.unsqueeze(0))


def resolve_active_state_rows(
    buffers: DiffusionExecutionBuffers,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    slots = buffers.slots
    slot_id = buffers.row_slot_ids[:1].to(torch.long)
    safe_slot = slot_id.clamp(0, slots - 1)
    state_rows = buffers.request_state_rows.index_select(0, safe_slot).squeeze(1).to(torch.long)
    limit = buffers.arena.memory_capacity[0].to(torch.long)
    active = (
        (buffers.live_rows[0].to(torch.long) > 0)
        & (slot_id >= 0)
        & (slot_id < slots)
        & (state_rows > 0)
        & (state_rows < limit)
    )
    return state_rows, torch.where(active, state_rows, torch.zeros_like(state_rows)), active.to(torch.int32)


class EncodeGraphForward(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        buffers: DiffusionExecutionBuffers,
        *,
        token_capacity: int,
        max_text_tokens: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.max_text_tokens = int(max_text_tokens)
        self.prompt_dtype = prompt_dtype
        device = buffers.frame_index.device
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("zero_generated", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("token_positions", torch.arange(token_capacity, dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("zero_token", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        state_rows, _, active_i32 = resolve_active_state_rows(self.exec_buffers)
        text_length = self.exec_buffers.query_lengths[:1].clamp(1, self.token_capacity).reshape(1, 1).to(torch.int32)
        raw_ids = self.exec_buffers.token_ids[: self.token_capacity].to(torch.long)
        input_ids = torch.where(self.token_positions < text_length.reshape(1), raw_ids, self.zero_token).unsqueeze(0)
        encoded = self.encoder(input_ids, text_length=text_length.reshape(1)).to(dtype=self.prompt_dtype)
        if encoded.shape[1] < self.max_text_tokens:
            pad = torch.zeros(
                (1, self.max_text_tokens - encoded.shape[1], *encoded.shape[2:]),
                dtype=self.prompt_dtype,
                device=encoded.device,
            )
            prompt_embeds = torch.cat((encoded, pad), dim=1).contiguous()
        else:
            prompt_embeds = encoded[:, : self.max_text_tokens].contiguous()

        seed = self.exec_buffers.sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=encoded.device)
        self.exec_buffers.arena.scatter_region("prompt_embeds", prompt_embeds, state_rows, active_i32)
        self.exec_buffers.arena.scatter_region("text_length", text_length, state_rows, active_i32)
        self.exec_buffers.arena.scatter_region("step_index", zero_step, state_rows, active_i32)
        self.exec_buffers.arena.scatter_region("seed", seed, state_rows, active_i32)
        write_diffusion_completion(
            completion_records=self.exec_buffers.completion_records,
            frame_index=self.exec_buffers.frame_index,
            submission_sequence=self.exec_buffers.submission_sequence,
            row_slot_ids=self.exec_buffers.row_slot_ids,
            row_generations=self.exec_buffers.row_generations,
            live_rows=self.exec_buffers.live_rows,
            consumed_tokens=self.exec_buffers.query_lengths[:1],
            generated_tokens=self.zero_generated,
            status_value=STATUS_RUNNING,
            slot_indices=self.slot_indices,
        )


class DenoiseGraphForward(nn.Module):
    def __init__(
        self,
        denoiser: nn.Module,
        buffers: DiffusionExecutionBuffers,
        *,
        patch_tokens: int,
        patch_dim: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.exec_buffers = buffers
        self.patch_tokens = int(patch_tokens)
        self.patch_dim = int(patch_dim)
        self.prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.prompt_dtype = prompt_dtype
        region_names = {r.name for r in buffers.arena.layout.regions}
        self._has_ref_region = "ref_latents" in region_names
        if self._has_ref_region:
            missing = {"ref_grid", "has_ref_image"} - region_names
            if missing:
                raise ValueError(f"StateLayout with 'ref_latents' also requires {sorted(missing)}")
            ref_region = buffers.arena.layout.region("ref_latents")
            self.ref_shape = ref_region.shape
            self.ref_dtype = ref_region.dtype
        else:
            self.ref_shape = ()
            self.ref_dtype = prompt_dtype
        device = buffers.frame_index.device
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        device = self.exec_buffers.frame_index.device
        state_rows, safe_state_rows, active_i32 = resolve_active_state_rows(self.exec_buffers)
        prompt_embeds = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        text_length = torch.empty((1, 1), dtype=torch.int32, device=device)
        stored_latents = torch.empty((1, self.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)
        self.exec_buffers.arena.gather_region("prompt_embeds", safe_state_rows, prompt_embeds)
        self.exec_buffers.arena.gather_region("text_length", safe_state_rows, text_length)
        self.exec_buffers.arena.gather_region("latents", safe_state_rows, stored_latents)

        step_index = self.exec_buffers.diffusion_step_index[:1]
        initial_noise = philox_normal(
            (1, self.patch_tokens, self.patch_dim),
            self.exec_buffers.sampling_seed[:1],
            dtype=torch.float32,
            device=device,
        )
        current_latents = torch.where((step_index == 0).view(1, 1, 1), initial_noise, stored_latents)

        kwargs: dict[str, Any] = {
            "text_length": text_length.reshape(1),
            "image_width": self.exec_buffers.image_width[:1],
            "image_height": self.exec_buffers.image_height[:1],
        }
        if self._has_ref_region:
            ref_latents = torch.empty((1, *self.ref_shape), dtype=self.ref_dtype, device=device)
            ref_grid = torch.empty((1, 2), dtype=torch.int32, device=device)
            has_ref = torch.empty((1, 1), dtype=torch.int32, device=device)
            self.exec_buffers.arena.gather_region("ref_latents", safe_state_rows, ref_latents)
            self.exec_buffers.arena.gather_region("ref_grid", safe_state_rows, ref_grid)
            self.exec_buffers.arena.gather_region("has_ref_image", safe_state_rows, has_ref)
            kwargs.update({"ref_latents": ref_latents, "ref_grid": ref_grid.squeeze(0), "has_ref": has_ref.reshape(1)})

        next_latents = self.denoiser(current_latents, prompt_embeds, step_index, **kwargs)
        next_step = (step_index + 1).reshape(1, 1).to(torch.int32)
        self.exec_buffers.arena.scatter_region("latents", next_latents, state_rows, active_i32)
        self.exec_buffers.arena.scatter_region("step_index", next_step, state_rows, active_i32)
        progress = next_step.reshape(1).to(torch.int64)
        write_diffusion_completion(
            completion_records=self.exec_buffers.completion_records,
            frame_index=self.exec_buffers.frame_index,
            submission_sequence=self.exec_buffers.submission_sequence,
            row_slot_ids=self.exec_buffers.row_slot_ids,
            row_generations=self.exec_buffers.row_generations,
            live_rows=self.exec_buffers.live_rows,
            consumed_tokens=progress,
            generated_tokens=progress,
            status_value=STATUS_RUNNING,
            slot_indices=self.slot_indices,
        )


class DecodeGraphForward(nn.Module):
    def __init__(
        self,
        decoder: nn.Module,
        buffers: DiffusionExecutionBuffers,
        *,
        resolution: DiffusionResolutionSpec,
        patch_dim: int,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.exec_buffers = buffers
        self.resolution = resolution
        self.patch_dim = int(patch_dim)
        self.rgb_output = buffers.rgb_outputs[resolution.output_buffer_name]
        device = buffers.frame_index.device
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        device = self.exec_buffers.frame_index.device
        _, safe_state_rows, _ = resolve_active_state_rows(self.exec_buffers)
        latents = torch.empty((1, self.resolution.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)
        self.exec_buffers.arena.gather_region("latents", safe_state_rows, latents)
        self.rgb_output.copy_(self.decoder(latents))
        step_count = self.exec_buffers.diffusion_step_count[:1].to(torch.int64)
        write_diffusion_completion(
            completion_records=self.exec_buffers.completion_records,
            frame_index=self.exec_buffers.frame_index,
            submission_sequence=self.exec_buffers.submission_sequence,
            row_slot_ids=self.exec_buffers.row_slot_ids,
            row_generations=self.exec_buffers.row_generations,
            live_rows=self.exec_buffers.live_rows,
            consumed_tokens=step_count,
            generated_tokens=step_count,
            status_value=STATUS_FINISHED,
            slot_indices=self.slot_indices,
        )


# ---------------------------------------------------------------------------
# Qwen-Layout Vision Helpers (for /v1/images/edits diffusion recipes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QwenVisionInputs:
    vision_pixel_values: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(
        cls, device: torch.device | str, *, max_patches: int = 2304, pixel_width: int = QWEN_VISION_PIXEL_WIDTH
    ) -> QwenVisionInputs:
        def zeros(shape: tuple[int, ...] | int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            vision_pixel_values=zeros((max_patches, pixel_width), torch.float32),
            vision_interpolation_indices=zeros((max_patches, 4), torch.int64),
            vision_interpolation_weights=zeros((max_patches, 4), torch.float32),
            vision_position_ids=zeros((max_patches, 2), torch.int64),
            vision_cu_seqlens=zeros(2, torch.int32),
            vision_num_patches=zeros(1, torch.int32),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=zeros(1, torch.int64),
            vision_feature_offset=zeros(1, torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    def seed_for_capture(self, token_capacity: int) -> None:
        n_patches = min(16, int(token_capacity))
        self.vision_slot.fill_(0)
        self.vision_generation.fill_(1)
        self.vision_num_patches.fill_(n_patches)
        self.vision_cu_seqlens[0] = 0
        self.vision_cu_seqlens[1] = n_patches
        self.vision_feature_offset.fill_(0)
        self.vision_pixel_values.zero_()
        self.vision_interpolation_indices.zero_()
        self.vision_interpolation_weights.zero_()
        self.vision_interpolation_weights[:n_patches, 0] = 1.0
        self.vision_position_ids.zero_()
        for idx in range(n_patches):
            self.vision_position_ids[idx, 0] = idx // 4
            self.vision_position_ids[idx, 1] = idx % 4

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.vision_pixel_values,
            self.vision_interpolation_indices,
            self.vision_interpolation_weights,
            self.vision_position_ids,
            self.vision_cu_seqlens,
            self.vision_num_patches,
            self.vision_generation,
            self.vision_feature_offset,
        )


def unpatch_qwen_patches_to_canvas(
    pixels: torch.Tensor,
    position_ids: torch.Tensor,
    num_patches: torch.Tensor,
    patch_arange: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = pixels.device
    cap = int(patch_arange.shape[0])
    valid = patch_arange < num_patches.reshape(1).to(torch.int64)
    rows = torch.where(valid, position_ids[:, 0].clamp(0, QWEN_UNPATCH_MAX_GRID_SIDE - 1), 0)
    cols = torch.where(valid, position_ids[:, 1].clamp(0, QWEN_UNPATCH_MAX_GRID_SIDE - 1), 0)
    grid_h = (torch.where(valid, rows, 0).amax() + 1).clamp(1, QWEN_UNPATCH_MAX_GRID_SIDE)
    grid_w = (torch.where(valid, cols, 0).amax() + 1).clamp(1, QWEN_UNPATCH_MAX_GRID_SIDE)

    frame0 = pixels.view(cap, 3, 2, QWEN_UNPATCH_PATCH_SIZE, QWEN_UNPATCH_PATCH_SIZE)[:, :, 0, :, :]
    frame0 = torch.where(valid.view(cap, 1, 1, 1), frame0, 0.0)
    sink = QWEN_UNPATCH_MAX_GRID_SIDE * QWEN_UNPATCH_MAX_GRID_SIDE
    grid_buf = torch.zeros((sink + 1, 3, QWEN_UNPATCH_PATCH_SIZE, QWEN_UNPATCH_PATCH_SIZE), dtype=torch.float32, device=device)
    grid_buf.index_copy_(0, torch.where(valid, rows * QWEN_UNPATCH_MAX_GRID_SIDE + cols, sink), frame0)
    canvas = (
        grid_buf[:sink]
        .view(QWEN_UNPATCH_MAX_GRID_SIDE, QWEN_UNPATCH_MAX_GRID_SIDE, 3, QWEN_UNPATCH_PATCH_SIZE, QWEN_UNPATCH_PATCH_SIZE)
        .permute(2, 0, 3, 1, 4)
        .reshape(1, 3, QWEN_UNPATCH_MAX_PIXELS_SIDE, QWEN_UNPATCH_MAX_PIXELS_SIDE)
        .contiguous()
    )
    return canvas, (grid_h * QWEN_UNPATCH_PATCH_SIZE).to(torch.float32), (grid_w * QWEN_UNPATCH_PATCH_SIZE).to(torch.float32)


def sample_active_canvas_region(
    canvas: torch.Tensor, act_h: torch.Tensor, act_w: torch.Tensor, gy: torch.Tensor, gx: torch.Tensor
) -> torch.Tensor:
    max_side = float(QWEN_UNPATCH_MAX_PIXELS_SIDE)
    iy = torch.minimum((gy * act_h - 0.5).clamp_min(0.0), (act_h - 1.0).clamp_min(0.0))
    ix = torch.minimum((gx * act_w - 0.5).clamp_min(0.0), (act_w - 1.0).clamp_min(0.0))
    grid = torch.stack(
        ((((ix + 0.5) / max_side) * 2.0 - 1.0).expand(1, gy.shape[1], gx.shape[2]),
         (((iy + 0.5) / max_side) * 2.0 - 1.0).expand(1, gy.shape[1], gx.shape[2])),
        dim=-1,
    )
    return F.grid_sample(canvas, grid, mode="bilinear", padding_mode="border", align_corners=False)


class PreparedQwenVisionGeneration(nn.Module):
    """Validate uploaded Qwen-layout patches, run vision encoder, and publish completion."""

    def __init__(
        self,
        encoder: nn.Module,
        inputs: QwenVisionInputs,
        state: Any,
        *,
        completion_records: torch.Tensor,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        slots: int,
        patches_per_feature: int = QWEN_VISION_PATCHES_PER_FEATURE,
        position_embeddings: int = QWEN_VISION_POSITION_EMBEDDINGS,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.completion_records = completion_records
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.slots = int(slots)
        self.patches_per_feature = int(patches_per_feature)
        self.position_embeddings = int(position_embeddings)

        device = frame_index.device
        self.register_buffer("slot_indices", torch.arange(self.slots, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("one_live", torch.ones((1,), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("zero_gen", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("error_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("error_invalid", torch.tensor([1], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("patch_arange", torch.arange(encoder.patch_capacity, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("fslot_arange", torch.arange(state.feature_slots, dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        e, i, s = self.encoder, self.inputs, self.state
        cap = int(e.patch_capacity)
        raw_slot = i.vision_slot.to(torch.int64).reshape(1)
        safe_slot = raw_slot.clamp(0, self.slots - 1)
        gen = i.vision_generation.to(torch.int64).reshape(1)
        count = i.vision_num_patches.to(torch.int32).reshape(1)
        offset = i.vision_feature_offset.to(torch.int32).reshape(1)
        features = count // self.patches_per_feature
        fslot_raw = s.feature_slot.to(torch.int64).reshape(1)
        safe_fslot = fslot_raw.clamp(0, s.feature_slots - 1)

        valid = (
            (raw_slot >= 0) & (raw_slot < self.slots) & (gen > 0) & (count > 0)
            & (count <= cap) & (count % self.patches_per_feature == 0) & (offset == 0)
            & (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count[0])
            & (fslot_raw >= 0) & (fslot_raw < s.feature_slots)
        )
        live = self.patch_arange < count.to(torch.int64)
        pixels = i.vision_pixel_values[:cap]
        indices = i.vision_interpolation_indices[:cap]
        weights = i.vision_interpolation_weights[:cap]
        positions = i.vision_position_ids[:cap]
        valid = (
            valid
            & (~live[:, None] | torch.isfinite(pixels)).all()
            & (~live[:, None] | ((indices >= 0) & (indices < self.position_embeddings))).all()
            & (~live[:, None] | ((weights >= 0.0) & (weights <= 1.0))).all()
            & (~live[:, None] | ((positions >= 0) & (positions < QWEN_UNPATCH_MAX_GRID_SIDE))).all()
        )
        safe_mask = valid & live[:, None]
        encoded_outputs = e(
            torch.where(safe_mask, pixels, 0.0),
            torch.where(safe_mask, positions, 0),
            torch.where(valid, count, torch.ones_like(count)),
        )
        ok = valid
        for t in encoded_outputs:
            if t.is_floating_point():
                ok = ok & torch.isfinite(t).all()

        s.write_feature_slot((self.fslot_arange == safe_fslot[0]) & ok[0], encoded_outputs)
        slot_mask = (self.slot_indices == safe_slot[0]) & ok[0]
        s.generation.copy_(torch.where(slot_mask, gen.expand(self.slots), s.generation))
        s.count.copy_(torch.where(slot_mask, features.expand(self.slots), s.count))

        write_diffusion_completion(
            completion_records=self.completion_records,
            frame_index=self.frame_index,
            submission_sequence=self.submission_sequence,
            row_slot_ids=i.vision_slot.reshape(1),
            row_generations=i.vision_generation.reshape(1),
            live_rows=self.one_live,
            consumed_tokens=self.zero_gen,
            generated_tokens=self.zero_gen,
            status_value=torch.where(ok, self.status_running, self.status_error),
            error_code=torch.where(ok, self.error_none, self.error_invalid),
            slot_indices=self.slot_indices,
        )


# ---------------------------------------------------------------------------
# Frontend, Graph Registration, Capture, & PreparedModel Assembly
# ---------------------------------------------------------------------------


def qwen_image_frontend_contract(*, image_token_id: int) -> dict[str, Any]:
    """Build the pure-diffusion `FrontendContract` enabling Helios `Qwen` image preparation."""
    return dict(
        tools=None,
        reasoning=None,
        image_preparation=pb.QWEN_IMAGE_PREPARATION,
        image_layout=pb.QWEN_IMAGE_LAYOUT,
        position_dimensions=3,
        rejected_tokens=[],
        assistant_marker="",
        message_end_markers=[],
        prefix_boundary=None,
        image_tokens=dict(feature_token=int(image_token_id), span=None),
    )


def prepare_diffusion_frontend_and_assets(
    tokenizer_dir: str | Path,
    *,
    prompt_encoder: PromptEncoder | str,
    chat_template_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    tok_path = Path(tokenizer_dir)
    encoder = prompt_encoder if isinstance(prompt_encoder, PromptEncoder) else PromptEncoder[prompt_encoder]
    frontend = prepare_frontend(tok_path, eos_token_ids=(), prompt_encoder=encoder, encode_only=True)
    chat_template_asset = None
    if chat_template_override is not None:
        chat_template_asset = verified_text_asset(chat_template_override)
    elif not (tok_path / "chat_template.jinja").is_file():
        cfg_file = tok_path / "tokenizer_config.json"
        if cfg_file.is_file():
            raw_template = json.loads(cfg_file.read_text(encoding="utf-8")).get("chat_template")
            if isinstance(raw_template, str) and raw_template:
                chat_template_asset = verified_text_asset(raw_template)
    return frontend, frontend_assets(tok_path, prompt_encoder=encoder, chat_template=chat_template_asset)


def seed_buffers_for_capture(
    buffers: DiffusionExecutionBuffers, *, resolution: DiffusionResolutionSpec, token_capacity: int, steps: int
) -> None:
    buffers.frame_index.fill_(0)
    buffers.submission_sequence.fill_(1)
    buffers.live_rows.fill_(1)
    buffers.row_slot_ids.fill_(-1)
    buffers.row_slot_ids[0] = 0
    buffers.row_generations.fill_(0)
    buffers.row_generations[0] = 1
    buffers.request_state_rows.fill_(0)
    buffers.request_state_rows[0, 0] = 1
    buffers.sampling_seed.fill_(0)
    buffers.sampling_seed[0] = 42
    buffers.image_width.fill_(resolution.width)
    buffers.image_height.fill_(resolution.height)
    buffers.diffusion_step_count.fill_(steps)
    buffers.diffusion_step_index.fill_(0)
    buffers.token_ids.fill_(1)
    buffers.query_lengths.fill_(min(8, token_capacity))


def order_diffusion_capture_forwards(
    forwards: Mapping[str, nn.Module],
    signatures: Mapping[str, GraphSignature],
    decode_resolutions: Mapping[str, DiffusionResolutionSpec],
) -> list[tuple[str, nn.Module]]:
    """Order graphs largest-first so the shared graph pool peaks on the first capture."""
    def _key(item: tuple[str, nn.Module]) -> tuple[int, int, int]:
        name, _ = item
        sig = signatures[name]
        if sig.kind == "diffusion_denoise":
            return (0, -sig.token_capacity, 0)
        if sig.kind == "vision":
            return (1, -sig.token_capacity, 0)
        if sig.kind == "diffusion_decode":
            res = decode_resolutions[name]
            return (2, -(res.width * res.height), -sig.token_capacity)
        return (3, -sig.token_capacity, 0)

    return sorted(forwards.items(), key=_key)


def capture_prepared_graphs(
    ordered_forwards: Sequence[tuple[str, nn.Module]],
    *,
    seed_for_graph: Callable[[str], None],
    torch_device: torch.device,
    core_storage: Any = None,
    retain_graphs: bool = False,
) -> tuple[dict[str, torch.cuda.CUDAGraph], torch.cuda.Stream, Any]:
    stream = torch.cuda.Stream(device=torch_device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs: dict[str, torch.cuda.CUDAGraph] = {}

    with torch.no_grad(), torch.cuda.device(torch_device):
        for name, forward_mod in ordered_forwards:
            seed_for_graph(name)
            warmup_ctx = (
                torch.cuda.use_mem_pool(core_storage.graph_pool, device=torch_device)
                if core_storage is not None
                else nullcontext()
            )
            with warmup_ctx, torch.cuda.stream(stream):
                forward_mod()
                forward_mod()
            stream.synchronize()

            graph = capture_graph(retain_graphs=retain_graphs)
            with torch.cuda.graph(graph, pool=graph_pool, stream=stream):
                forward_mod()

            if core_storage is not None:
                has_meta = getattr(graph, "_flare_graph_metadata", None) is not None
                inst_flags = None if (has_meta or not retain_graphs) else CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
                graph = record_export_graph(graph, core_storage, owners=(forward_mod,), instantiation_flags=inst_flags)
            elif retain_graphs:
                instantiate_graph(graph)
            graphs[name] = graph
    return graphs, stream, graph_pool


def build_diffusion_identity(payload: Mapping[str, Any]) -> str:
    """Hash a canonical JSON descriptor so distinct quantization/mode configs get unique identities."""
    return hashlib.sha256(json.dumps(dict(payload), sort_keys=True).encode("utf-8")).hexdigest()


def register_denoise_decode_graphs(
    *,
    resolutions: Sequence[DiffusionResolutionSpec],
    resolutions_by_patches: Mapping[int, Sequence[DiffusionResolutionSpec]],
    denoise_modules: Mapping[int, nn.Module],
    decode_modules: Mapping[str, nn.Module],
    buffers: DiffusionExecutionBuffers,
    patch_dim: int,
    prompt_dtype: torch.dtype,
    forwards: dict[str, nn.Module],
    signatures: dict[str, GraphSignature],
) -> tuple[dict[str, DiffusionResolutionSpec], dict[str, list[dict[str, Any]]]]:
    """Register `denoise_b1_p*` and `decode_b1_*` forwards, signatures, and RGB outputs."""
    for pt in resolutions_by_patches:
        name = f"denoise_b1_p{pt}"
        forwards[name] = DenoiseGraphForward(
            denoise_modules[pt], buffers, patch_tokens=pt, patch_dim=patch_dim, prompt_dtype=prompt_dtype
        )
        signatures[name] = GraphSignature(
            kind="diffusion_denoise", batch_capacity=1, token_capacity=pt, inputs=DIFFUSION_DENOISE_INPUTS
        )
    decode_resolutions: dict[str, DiffusionResolutionSpec] = {}
    graph_outputs: dict[str, list[dict[str, Any]]] = {}
    for idx, spec in enumerate(resolutions):
        name = f"decode_b1_{spec.label}"
        decode_resolutions[name] = spec
        forwards[name] = DecodeGraphForward(decode_modules[spec.label], buffers, resolution=spec, patch_dim=patch_dim)
        signatures[name] = GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=spec.patch_tokens,
            inputs=DIFFUSION_DECODE_INPUTS,
            output_bindings=(OutputReadback(buffer_name=spec.output_buffer_name, rank_zero_only=True),),
        )
        graph_outputs[name] = [
            contract_lib.output_binding(spec.output_buffer_name, pb.IMAGE_RGB_U8, default_variant=(idx == 0))
        ]
    return decode_resolutions, graph_outputs


def finalize_diffusion_prepared_model(
    *,
    device: int,
    buffers: DiffusionExecutionBuffers,
    signatures: Mapping[str, GraphSignature],
    forwards: Mapping[str, nn.Module],
    decode_resolutions: Mapping[str, DiffusionResolutionSpec],
    resolutions: Sequence[DiffusionResolutionSpec],
    text_buckets: Sequence[int],
    modules_for_numeric: Sequence[nn.Module],
    seed_for_graph: Callable[[str], None],
    server_config: dict[str, Any],
    max_active: int,
    core_storage: Any = None,
    retain_graphs: bool = False,
    headroom_bytes: int = 0,
    rebuild_weights: Any = None,
    resources: Sequence[Any] = (),
    extra_numeric_tensors: Sequence[torch.Tensor] = (),
    extra_memory_report: Mapping[str, Any] | None = None,
    post_capture_reset: Callable[[], None] | None = None,
    clear_cache_before_capture: bool = False,
) -> PreparedModel:
    """Register numeric buffers, capture CUDA graphs, zero volatile state, and build `PreparedModel`."""
    torch_device = torch.device("cuda", device)
    buffer_dict = buffers.as_buffer_dict()
    register_numeric_buffers([*buffer_dict.values(), *extra_numeric_tensors], core_storage=core_storage)
    register_module_numeric_buffers(modules_for_numeric, core_storage=core_storage)

    ordered_forwards = order_diffusion_capture_forwards(forwards, signatures, decode_resolutions)
    if clear_cache_before_capture:
        gc.collect()
        torch.cuda.empty_cache()
    graphs, stream, graph_pool = capture_prepared_graphs(
        ordered_forwards,
        seed_for_graph=seed_for_graph,
        torch_device=torch_device,
        core_storage=core_storage,
        retain_graphs=bool(retain_graphs or core_storage is not None),
    )
    with torch.no_grad(), torch.cuda.device(torch_device):
        buffers.arena.backing.zero_()
        if post_capture_reset is not None:
            post_capture_reset()
        buffers.completion_records.zero_()
        for rgb_buf in buffers.rgb_outputs.values():
            rgb_buf.zero_()
        torch.cuda.synchronize(torch_device)

    free_bytes, total_bytes = torch.cuda.mem_get_info(torch_device)
    session = DiffusionSession()
    session.freeze()
    memory_report: dict[str, Any] = {
        "rank": 0,
        "world_size": 1,
        "device": device,
        "pages": 0,
        "page_tokens": 0,
        "page_bytes": 0,
        "kv_bytes": 0,
        "state_rows": buffers.slots,
        "state_row_bytes": buffers.arena.layout.row_bytes,
        "continuation_bytes": buffers.arena.backing.nbytes,
        "rgb_output_bytes": sum(t.nbytes for t in buffers.rgb_outputs.values()),
        "completion_output_bytes": buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "resolutions": [spec.label for spec in resolutions],
        "text_buckets": list(text_buckets),
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": headroom_bytes,
    }
    if extra_memory_report:
        memory_report.update(extra_memory_report)
    return PreparedModel(
        device=device,
        graphs=graphs,
        buffers=buffer_dict,
        signatures=dict(signatures),
        max_active=max_active,
        session=session,
        server_config=server_config,
        memory_report=memory_report,
        forwards=dict(forwards),
        export_zero_ranges=buffers.zero_ranges(),
        rebuild_weights=rebuild_weights,
        resources=(buffers, forwards, stream, graph_pool, session, *resources),
    )


def prepare_diffusion_model(
    *,
    model_id: str,
    served_model_name: str,
    input_vocabulary: int,
    max_active: int,
    max_text_tokens: int,
    text_embed_dim: int,
    patch_dim: int,
    resolutions: Sequence[DiffusionResolutionSpec],
    default_steps: int,
    min_steps: int,
    max_steps: int,
    encode_module: nn.Module,
    denoise_builder: Callable[[int, tuple[tuple[int, int], ...]], nn.Module],
    decode_builder: Callable[[DiffusionResolutionSpec], nn.Module],
    frontend: Mapping[str, Any],
    assets: Mapping[str, Any],
    device: int = 0,
    prompt_dtype: torch.dtype = torch.bfloat16,
    text_buckets: Sequence[int] | None = None,
    core_storage: Any = None,
    retain_graphs: bool = False,
    identity: str,
    headroom_bytes: int = 0,
    extra_resources: Sequence[Any] = (),
    rebuild_weights: Any = None,
) -> PreparedModel:
    """Capture `ENCODE`, `DENOISE`, and `DECODE` CUDA graphs and assemble a `PreparedModel`."""
    if not resolutions:
        raise ValueError("prepare_diffusion_model requires at least one resolution")
    torch_device = torch.device("cuda", device)
    torch.cuda.set_device(torch_device)
    resolved_buckets = (
        diffusion_text_buckets(max_text_tokens)
        if text_buckets is None
        else tuple(sorted(set(text_buckets)))
    )
    max_patch_tokens = max(spec.patch_tokens for spec in resolutions)
    layout = diffusion_state_layout(
        prompt_shape=(max_text_tokens, text_embed_dim),
        latent_shape=(max_patch_tokens, patch_dim),
        prompt_dtype=prompt_dtype,
        latent_dtype=torch.float32,
    )
    buffers = DiffusionExecutionBuffers.allocate(
        max_active=max_active,
        max_text_tokens=max_text_tokens,
        layout=layout,
        resolutions=resolutions,
        device=torch_device,
        core_storage=core_storage,
    )

    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]] = {}
    for spec in resolutions:
        resolutions_by_patches.setdefault(spec.patch_tokens, []).append(spec)

    encode_module = encode_module.to(torch_device).eval()
    denoise_modules = {
        pt: denoise_builder(pt, tuple((r.width, r.height) for r in grp)).to(torch_device).eval()
        for pt, grp in resolutions_by_patches.items()
    }
    decode_modules = {spec.label: decode_builder(spec).to(torch_device).eval() for spec in resolutions}

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    for bucket in resolved_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = EncodeGraphForward(
            encode_module, buffers, token_capacity=bucket, max_text_tokens=max_text_tokens, prompt_dtype=prompt_dtype
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode", batch_capacity=1, token_capacity=bucket, inputs=DIFFUSION_ENCODE_INPUTS
        )
    decode_resolutions, graph_outputs = register_denoise_decode_graphs(
        resolutions=resolutions,
        resolutions_by_patches=resolutions_by_patches,
        denoise_modules=denoise_modules,
        decode_modules=decode_modules,
        buffers=buffers,
        patch_dim=patch_dim,
        prompt_dtype=prompt_dtype,
        forwards=forwards,
        signatures=signatures,
    )

    def _seed_for_graph(graph_name: str) -> None:
        sig = signatures[graph_name]
        if sig.kind == "diffusion_decode":
            sample_res, sample_tok = decode_resolutions[graph_name], resolved_buckets[0]
        elif sig.kind == "diffusion_denoise":
            sample_res, sample_tok = resolutions_by_patches[sig.token_capacity][0], resolved_buckets[0]
        else:
            sample_res, sample_tok = resolutions[0], sig.token_capacity
        seed_buffers_for_capture(buffers, resolution=sample_res, token_capacity=sample_tok, steps=default_steps)
        buffers.arena.slot_view(1, "text_length").fill_(min(8, sample_tok))

    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=input_vocabulary,
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=contract_lib.graph_contracts(
            signatures,
            {
                "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
                "diffusion_denoise": contract_lib.diffusion_inputs("diffusion_denoise"),
                "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
            },
            continuation=contract_lib.state_view("state_pool", layout.row_bytes),
            rows=1,
            outputs=graph_outputs,
        ),
        frontend=contract_lib.diffusion_frontend(),
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=default_steps, min_steps=min_steps, max_steps=max_steps
        ),
    )
    server_config = diffusion_server_config(
        model_id=model_id,
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=max_text_tokens,
        state_rows=buffers.slots,
        frontend=frontend,
        assets=assets,
        max_active=max_active,
        served_names=(served_model_name,),
    )
    return finalize_diffusion_prepared_model(
        device=device,
        buffers=buffers,
        signatures=signatures,
        forwards=forwards,
        decode_resolutions=decode_resolutions,
        resolutions=resolutions,
        text_buckets=resolved_buckets,
        modules_for_numeric=[encode_module, *denoise_modules.values(), *decode_modules.values(), *forwards.values()],
        seed_for_graph=_seed_for_graph,
        server_config=server_config,
        max_active=max_active,
        core_storage=core_storage,
        retain_graphs=retain_graphs,
        headroom_bytes=headroom_bytes,
        rebuild_weights=rebuild_weights,
        resources=(encode_module, denoise_modules, decode_modules, *extra_resources),
    )
