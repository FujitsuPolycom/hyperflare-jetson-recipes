# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe VISION, ENCODE, DENOISE, and DECODE modules for FLUX.2-klein-4B SM87."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_flux2 import (
    Flux2Modulation,
    Flux2Transformer2DModel,
)
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_jetson_recipes.components.diffusion_runtime import (
    FixedSigmaSchedule,
    flow_match_shifted_sigmas,
    sample_active_canvas_region,
    select_resolution_pair,
    unit_range_rgb_to_uint8_hwc,
    unpatch_qwen_patches_to_canvas,
)
from hyperflare_jetson_recipes.components.sm87_q4_diffusion import (
    Qwen3TruncatedTextEncoder,
    feathered_tiled_2d,
    project_qkv_shared,
)

from .recipe import (
    DEFAULT_PAD_TOKEN_ID,
    DEFAULT_STEPS,
    MAX_REF_LATENT_TOKENS,
    PACKED_LATENT_DIM,
    PATCH_SIZE,
    QWEN_IMAGE_TOKEN_ID,
    QWEN_VISION_END_TOKEN_ID,
    QWEN_VISION_START_TOKEN_ID,
    REF_IMAGE_T_SCALE,
    TEXT_OUT_LAYERS,
    TILE_LATENT_OVERLAP,
    VAE_REFERENCE_CANVASES,
    VAE_SPATIAL_COMPRESSION,
)

_MAX_REF_ROPE_COORD = 128
_SINGLE_BLOCK_CHUNK_TOKENS = 2048

try:
    from torch.nn.attention.varlen import varlen_attn_out as _VARLEN_ATTN_OUT
except ImportError:  # pragma: no cover
    _VARLEN_ATTN_OUT = None


def _apply_rotary_emb_chunked(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if x.shape[1] <= _SINGLE_BLOCK_CHUNK_TOKENS:
        return apply_rotary_emb(x, (cos, sin), sequence_dim=1)
    out = torch.empty_like(x)
    for s0 in range(0, x.shape[1], _SINGLE_BLOCK_CHUNK_TOKENS):
        s1 = min(s0 + _SINGLE_BLOCK_CHUNK_TOKENS, x.shape[1])
        out[:, s0:s1].copy_(apply_rotary_emb(x[:, s0:s1], (cos[s0:s1], sin[s0:s1]), sequence_dim=1))
    return out


def flux2_klein_sigmas(
    image_seq_len: int, num_inference_steps: int = DEFAULT_STEPS
) -> tuple[torch.Tensor, torch.Tensor]:
    mu = compute_empirical_mu(image_seq_len, num_inference_steps)
    sigmas, _ = flow_match_shifted_sigmas(num_inference_steps, use_dynamic_shifting=True, mu=mu)
    model_timesteps = (sigmas[:-1] * 1000.0) / 1000.0
    return sigmas, model_timesteps


def build_flux2_text_ids(text_seq_len: int) -> torch.Tensor:
    if text_seq_len <= 0:
        raise ValueError(f"text_seq_len must be positive, got {text_seq_len}")
    return torch.cartesian_prod(
        torch.arange(1, dtype=torch.long),
        torch.arange(1, dtype=torch.long),
        torch.arange(1, dtype=torch.long),
        torch.arange(text_seq_len, dtype=torch.long),
    )


def build_flux2_latent_ids(grid_h: int, grid_w: int) -> torch.Tensor:
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"grid_h and grid_w must be positive, got ({grid_h}, {grid_w})")
    return torch.cartesian_prod(
        torch.arange(1, dtype=torch.long),
        torch.arange(grid_h, dtype=torch.long),
        torch.arange(grid_w, dtype=torch.long),
        torch.arange(1, dtype=torch.long),
    )


def patchify_flux2_latents(latents: torch.Tensor, *, patch_size: int = PATCH_SIZE) -> torch.Tensor:
    b, c, h, w = latents.shape
    p = int(patch_size)
    if h % p != 0 or w % p != 0:
        raise ValueError(f"latent spatial shape ({h}, {w}) must be divisible by patch_size={p}")
    return (
        latents.view(b, c, h // p, p, w // p, p)
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(b, c * p * p, h // p, w // p)
        .contiguous()
    )


def pack_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
    b, c, h, w = latents.shape
    return latents.reshape(b, c, h * w).permute(0, 2, 1).contiguous()


@dataclass
class Flux2KleinVisionState:
    feature_slots: int
    request_slots: int
    generation: torch.Tensor
    count: torch.Tensor
    feature_slot: torch.Tensor
    vae_latents: torch.Tensor
    vae_grid: torch.Tensor

    @classmethod
    def allocate(
        cls,
        *,
        feature_slots: int,
        request_slots: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
        max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
        packed_latent_dim: int = PACKED_LATENT_DIM,
    ) -> Flux2KleinVisionState:
        return cls(
            feature_slots=int(feature_slots),
            request_slots=int(request_slots),
            generation=torch.zeros((request_slots,), dtype=torch.int64, device=device),
            count=torch.zeros((request_slots,), dtype=torch.int32, device=device),
            feature_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vae_latents=torch.zeros((feature_slots, max_ref_tokens, packed_latent_dim), dtype=dtype, device=device),
            vae_grid=torch.zeros((feature_slots, 2), dtype=torch.int32, device=device),
        )

    def clear(self) -> None:
        self.generation.zero_()
        self.count.zero_()
        self.feature_slot.fill_(-1)
        self.vae_latents.zero_()
        self.vae_grid.zero_()

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.generation, self.count, self.feature_slot, self.vae_grid)

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.generation, self.count, self.vae_latents, self.vae_grid)

    def write_feature_slot(self, fslot_mask: torch.Tensor, encoded_outputs: tuple[torch.Tensor, ...]) -> None:
        vae_latents, vae_grid = encoded_outputs
        self.vae_latents.copy_(
            torch.where(fslot_mask.view(self.feature_slots, 1, 1), vae_latents.unsqueeze(0), self.vae_latents)
        )
        self.vae_grid.copy_(
            torch.where(fslot_mask.view(self.feature_slots, 1), vae_grid.unsqueeze(0), self.vae_grid)
        )


class Flux2KleinVisionEncoder(nn.Module):
    """CUDA-graph-safe `AutoencoderKLFlux2` reference encoder with optional feathered tiling."""

    def __init__(
        self,
        vae: AutoencoderKLFlux2,
        *,
        patch_capacity: int,
        vae_canvases: tuple[tuple[int, int], ...] = VAE_REFERENCE_CANVASES,
        max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
        tile_latent_size: int | None = None,
        tile_latent_overlap: int = TILE_LATENT_OVERLAP,
    ) -> None:
        super().__init__()
        if not vae_canvases:
            raise ValueError("vae_canvases must be nonempty")
        self.patch_capacity = int(patch_capacity)
        self.max_ref_tokens = int(max_ref_tokens)
        self.patch_size = int(patch_size)
        self.vae_spatial_compression = int(vae_spatial_compression)
        self.patch_stride = self.vae_spatial_compression * self.patch_size
        self.vae_canvases = tuple((int(w), int(h)) for w, h in vae_canvases)
        self.latent_channels = int(vae.config.latent_channels)
        self.packed_latent_dim = self.latent_channels * self.patch_size * self.patch_size
        self.batch_norm_eps = float(getattr(vae.config, "batch_norm_eps", 1e-4))
        self.tile_latent_size = tile_latent_size
        self.tile_latent_overlap = int(tile_latent_overlap)
        self.encoder = vae.encoder
        self.quant_conv = vae.quant_conv
        self.bn = vae.bn

        for w, h in self.vae_canvases:
            if w % self.patch_stride != 0 or h % self.patch_stride != 0:
                raise ValueError(f"reference canvas {w}x{h} must be divisible by {self.patch_stride}")
            if (h // self.patch_stride) * (w // self.patch_stride) > self.max_ref_tokens:
                raise ValueError(f"reference canvas {w}x{h} exceeds max_ref_tokens={self.max_ref_tokens}")

        device = next(vae.encoder.parameters()).device
        self.register_buffer(
            "canvas_log_aspects",
            torch.tensor([math.log(float(w) / float(h)) for w, h in self.vae_canvases], dtype=torch.float32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "vae_packed_grids",
            torch.tensor([[h // self.patch_stride, w // self.patch_stride] for w, h in self.vae_canvases], dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer("patch_arange", torch.arange(self.patch_capacity, dtype=torch.int64, device=device), persistent=False)
        for idx, (w, h) in enumerate(self.vae_canvases):
            self.register_buffer(f"vae_gy_{idx}", ((torch.arange(h, dtype=torch.float32, device=device) + 0.5) / float(h)).view(1, h, 1), persistent=False)
            self.register_buffer(f"vae_gx_{idx}", ((torch.arange(w, dtype=torch.float32, device=device) + 0.5) / float(w)).view(1, 1, w), persistent=False)

    def _encode_raw_mode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        if self.quant_conv is not None:
            h = self.quant_conv(h)
        raw_mu, _ = torch.chunk(h, 2, dim=1)
        return raw_mu

    def encode_image_tensor(self, img_m11: torch.Tensor) -> torch.Tensor:
        vae_dtype = next(self.encoder.parameters()).dtype
        x = img_m11.to(dtype=vae_dtype).contiguous()
        raw_mu = feathered_tiled_2d(
            x,
            self._encode_raw_mode,
            tile_latent_size=self.tile_latent_size,
            tile_latent_overlap=self.tile_latent_overlap,
            scale_num=1,
            scale_den=self.vae_spatial_compression,
            out_channels=self.latent_channels,
        )
        patchified = patchify_flux2_latents(raw_mu, patch_size=self.patch_size)
        bn_mean = self.bn.running_mean.view(1, -1, 1, 1).to(device=patchified.device, dtype=patchified.dtype)
        bn_std = torch.sqrt(
            self.bn.running_var.view(1, -1, 1, 1).to(device=patchified.device, dtype=patchified.dtype)
            + self.batch_norm_eps
        )
        return pack_flux2_latents((patchified - bn_mean) / bn_std)

    def _encode_vae_canvas_padded(self, img_m11: torch.Tensor) -> torch.Tensor:
        packed = self.encode_image_tensor(img_m11).squeeze(0)
        n_tok = packed.shape[0]
        if n_tok < self.max_ref_tokens:
            pad = torch.zeros((self.max_ref_tokens - n_tok, self.packed_latent_dim), dtype=packed.dtype, device=packed.device)
            return torch.cat((packed, pad), dim=0)
        return packed[: self.max_ref_tokens]

    def forward(
        self, pixels: torch.Tensor, position_ids: torch.Tensor, num_patches: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        canvas, act_h, act_w = unpatch_qwen_patches_to_canvas(pixels, position_ids, num_patches, self.patch_arange)
        best_idx = torch.argmin((self.canvas_log_aspects - torch.log(act_w / act_h.clamp_min(1.0))).abs()).reshape(1)
        vae_dtype = next(self.encoder.parameters()).dtype
        selected_vae = torch.zeros((self.max_ref_tokens, self.packed_latent_dim), dtype=vae_dtype, device=pixels.device)
        for idx in range(len(self.vae_canvases)):
            vae_img = sample_active_canvas_region(
                canvas, act_h, act_w, getattr(self, f"vae_gy_{idx}"), getattr(self, f"vae_gx_{idx}")
            )
            selected_vae = torch.where((best_idx == idx).view(1, 1), self._encode_vae_canvas_padded(vae_img), selected_vae)
        return selected_vae, self.vae_packed_grids.index_select(0, best_idx).squeeze(0)


class Flux2KleinTextEncoder(Qwen3TruncatedTextEncoder):
    """Qwen3 text encoder truncated to layers `0..max(out_layers) - 1` with vision-token compaction."""

    def __init__(
        self,
        text_encoder: nn.Module,
        *,
        out_layers: Sequence[int] = TEXT_OUT_LAYERS,
        pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
        image_token_id: int = QWEN_IMAGE_TOKEN_ID,
        vision_start_token_id: int | None = QWEN_VISION_START_TOKEN_ID,
        vision_end_token_id: int | None = QWEN_VISION_END_TOKEN_ID,
    ) -> None:
        super().__init__(text_encoder, out_layers=out_layers, pad_token_id=pad_token_id)
        self.image_token_id = int(image_token_id)
        self.vision_start_token_id = None if vision_start_token_id is None else int(vision_start_token_id)
        self.vision_end_token_id = None if vision_end_token_id is None else int(vision_end_token_id)

    def compact_input_ids(
        self,
        raw_ids: torch.Tensor,
        raw_len: torch.Tensor,
        raw_vis_idx: torch.Tensor | None = None,
        *,
        max_text_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.pad_token_id is not None
        ids_1d = raw_ids.reshape(-1).to(torch.long)
        device = ids_1d.device
        live = torch.arange(ids_1d.shape[0], dtype=torch.int64, device=device) < raw_len.to(device=device, dtype=torch.int64).reshape(1)
        is_vision = ids_1d == self.image_token_id
        if self.vision_start_token_id is not None:
            is_vision = is_vision | (ids_1d == self.vision_start_token_id)
        if self.vision_end_token_id is not None:
            is_vision = is_vision | (ids_1d == self.vision_end_token_id)
        if raw_vis_idx is not None:
            is_vision = is_vision | (raw_vis_idx.reshape(-1).to(device=device) >= 0)
        keep = live & (~is_vision)
        dst_pos = torch.cumsum(keep.to(torch.int64), dim=0) - 1
        kept_len = keep.sum(dtype=torch.int64).clamp(0, int(max_text_tokens))
        compacted = torch.full((int(max_text_tokens) + 1,), self.pad_token_id, dtype=torch.long, device=device)
        safe_dst = torch.where(keep & (dst_pos < int(max_text_tokens)), dst_pos.clamp(0, int(max_text_tokens) - 1), int(max_text_tokens))
        compacted.scatter_(0, safe_dst, ids_1d)
        return compacted[: int(max_text_tokens)].unsqueeze(0).contiguous(), kept_len.clamp_min(1).to(torch.int32).reshape(1)


class Flux2KleinDenoiser(nn.Module):
    """Single-step CUDA-graph-safe FLUX.2-klein denoiser with single-round BF16 timesteps and chunked DiT."""

    def __init__(
        self,
        transformer: Flux2Transformer2DModel,
        *,
        width: int,
        height: int,
        text_seq_len: int,
        resolutions: tuple[tuple[int, int], ...] | None = None,
        num_steps: int = DEFAULT_STEPS,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
        max_ref_tokens: int = 0,
        ref_t_scale: int = REF_IMAGE_T_SCALE,
    ) -> None:
        super().__init__()
        if text_seq_len <= 0 or max_ref_tokens < 0:
            raise ValueError(f"invalid text_seq_len={text_seq_len} or max_ref_tokens={max_ref_tokens}")
        canvas_list = ((width, height),) if resolutions is None else tuple(resolutions)
        patch_stride = int(vae_spatial_compression) * int(patch_size)
        for res_w, res_h in canvas_list:
            if res_w % patch_stride or res_h % patch_stride:
                raise ValueError(f"canvas {res_w}x{res_h} must be divisible by {patch_stride}")

        self.transformer = transformer
        self.width, self.height = canvas_list[0]
        self.resolutions = canvas_list
        self.text_seq_len = int(text_seq_len)
        self.patch_stride = patch_stride
        self.packed_channels = int(transformer.config.in_channels)
        self.image_tokens = (self.height // patch_stride) * (self.width // patch_stride)
        self.max_ref_tokens = int(max_ref_tokens)
        self.ref_t_scale = int(ref_t_scale)
        self.total_seq_len = self.text_seq_len + self.image_tokens + self.max_ref_tokens
        self.axes_dims_rope = tuple(int(d) for d in transformer.config.axes_dims_rope)

        sigmas, timesteps = flux2_klein_sigmas(self.image_tokens, num_steps)
        self.schedule = FixedSigmaSchedule(sigmas, timesteps, data_ward=False)

        txt_cos, txt_sin = transformer.pos_embed(build_flux2_text_ids(self.text_seq_len))
        cos_list, sin_list = [], []
        for res_w, res_h in canvas_list:
            gh, gw = res_h // patch_stride, res_w // patch_stride
            if gh * gw != self.image_tokens:
                raise ValueError(f"resolution {res_w}x{res_h} has {gh * gw} patches, expected {self.image_tokens}")
            img_cos, img_sin = transformer.pos_embed(build_flux2_latent_ids(gh, gw))
            cos_list.append(torch.cat((txt_cos, img_cos), dim=0))
            sin_list.append(torch.cat((txt_sin, img_sin), dim=0))
        self.register_buffer("rotary_cos_table", torch.stack(cos_list, dim=0).contiguous(), persistent=False)
        self.register_buffer("rotary_sin_table", torch.stack(sin_list, dim=0).contiguous(), persistent=False)
        self.register_buffer("resolution_widths", torch.tensor([w for w, _ in canvas_list], dtype=torch.int32), persistent=False)
        self.register_buffer("resolution_heights", torch.tensor([h for _, h in canvas_list], dtype=torch.int32), persistent=False)

        if self.max_ref_tokens > 0:
            max_coord = max(_MAX_REF_ROPE_COORD, self.ref_t_scale + 1)
            self.max_ref_coord = max_coord
            diag_cos, diag_sin = transformer.pos_embed(torch.arange(max_coord, dtype=torch.long).unsqueeze(1).expand(max_coord, 4))
            d0, d1, d2, d3 = self.axes_dims_rope
            c0, c1, c2, c3 = diag_cos.split((d0, d1, d2, d3), dim=-1)
            s0, s1, s2, s3 = diag_sin.split((d0, d1, d2, d3), dim=-1)
            self.register_buffer("ref_t_cos", c0[self.ref_t_scale : self.ref_t_scale + 1].contiguous(), persistent=False)
            self.register_buffer("ref_t_sin", s0[self.ref_t_scale : self.ref_t_scale + 1].contiguous(), persistent=False)
            self.register_buffer("ref_axis1_cos", c1.contiguous(), persistent=False)
            self.register_buffer("ref_axis1_sin", s1.contiguous(), persistent=False)
            self.register_buffer("ref_axis2_cos", c2.contiguous(), persistent=False)
            self.register_buffer("ref_axis2_sin", s2.contiguous(), persistent=False)
            self.register_buffer("ref_l0_cos", c3[0:1].contiguous(), persistent=False)
            self.register_buffer("ref_l0_sin", s3[0:1].contiguous(), persistent=False)
            self.register_buffer("ref_arange", torch.arange(self.max_ref_tokens, dtype=torch.int64), persistent=False)
            self.register_buffer("total_arange", torch.arange(self.total_seq_len, dtype=torch.int64), persistent=False)
            self.register_buffer("zero_cu", torch.zeros((1,), dtype=torch.int32), persistent=False)

    def _build_ref_rotary_emb(self, ref_grid: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.ref_arange.device
        if ref_grid is None:
            ref_gh = ref_gw = torch.ones((), dtype=torch.int64, device=device)
        else:
            rg = ref_grid.reshape(-1).to(device=device, dtype=torch.int64)
            ref_gh, ref_gw = rg[0].clamp(1, self.max_ref_coord), rg[1].clamp(1, self.max_ref_coord)
        ref_h = torch.minimum(self.ref_arange // ref_gw, ref_gh - 1).clamp_min(0)
        ref_w = torch.minimum(self.ref_arange % ref_gw, ref_gw - 1).clamp_min(0)
        ref_cos = torch.cat(
            (self.ref_t_cos.expand(self.max_ref_tokens, -1), self.ref_axis1_cos.index_select(0, ref_h),
             self.ref_axis2_cos.index_select(0, ref_w), self.ref_l0_cos.expand(self.max_ref_tokens, -1)),
            dim=-1,
        )
        ref_sin = torch.cat(
            (self.ref_t_sin.expand(self.max_ref_tokens, -1), self.ref_axis1_sin.index_select(0, ref_h),
             self.ref_axis2_sin.index_select(0, ref_w), self.ref_l0_sin.expand(self.max_ref_tokens, -1)),
            dim=-1,
        )
        return ref_cos, ref_sin

    def _attend_unified(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
        cu_seqlens: torch.Tensor | None, additive_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if cu_seqlens is not None and _VARLEN_ATTN_OUT is not None:
            q_3d, k_3d, v_3d = query.squeeze(0).contiguous(), key.squeeze(0).contiguous(), value.squeeze(0).contiguous()
            out_3d = torch.zeros_like(q_3d)
            _VARLEN_ATTN_OUT(out_3d, q_3d, k_3d, v_3d, cu_seqlens, cu_seqlens, self.total_seq_len, self.total_seq_len)
            return out_3d.unsqueeze(0)
        return F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=additive_mask, is_causal=False
        ).transpose(1, 2)

    def _run_double_block_unified(
        self, block: nn.Module, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor,
        temb_mod_img: torch.Tensor, temb_mod_txt: torch.Tensor, image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
        *, cu_seqlens: torch.Tensor | None, additive_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Flux2Modulation.split(temb_mod_img, 2)
        (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = Flux2Modulation.split(temb_mod_txt, 2)
        norm_h = block.norm1(hidden_states) * (1 + scale_msa) + shift_msa
        norm_c = block.norm1_context(encoder_hidden_states) * (1 + c_scale_msa) + c_shift_msa

        attn = block.attn
        q_raw, k_raw, v_raw = project_qkv_shared(norm_h, attn.to_q, attn.to_k, attn.to_v)
        eq_raw, ek_raw, ev_raw = project_qkv_shared(norm_c, attn.add_q_proj, attn.add_k_proj, attn.add_v_proj)
        query = torch.cat((attn.norm_added_q(eq_raw.unflatten(-1, (-1, attn.head_dim))), attn.norm_q(q_raw.unflatten(-1, (-1, attn.head_dim)))), dim=1)
        key = torch.cat((attn.norm_added_k(ek_raw.unflatten(-1, (-1, attn.head_dim))), attn.norm_k(k_raw.unflatten(-1, (-1, attn.head_dim)))), dim=1)
        value = torch.cat((ev_raw.unflatten(-1, (-1, attn.head_dim)), v_raw.unflatten(-1, (-1, attn.head_dim))), dim=1)
        del q_raw, k_raw, v_raw, eq_raw, ek_raw, ev_raw, norm_h, norm_c

        cos_r, sin_r = image_rotary_emb
        query = _apply_rotary_emb_chunked(query, cos_r, sin_r)
        key = _apply_rotary_emb_chunked(key, cos_r, sin_r)
        joint_out = self._attend_unified(query, key, value, cu_seqlens=cu_seqlens, additive_mask=additive_mask).flatten(2, 3).to(query.dtype)
        del query, key, value

        txt_len = encoder_hidden_states.shape[1]
        enc_out, img_out = joint_out.split_with_sizes([txt_len, joint_out.shape[1] - txt_len], dim=1)
        enc_out = attn.to_add_out(enc_out)
        img_out = attn.to_out[1](attn.to_out[0](img_out))

        hidden_states = hidden_states + gate_msa * img_out
        hidden_states = hidden_states + gate_mlp * block.ff(block.norm2(hidden_states) * (1 + scale_mlp) + shift_mlp)
        encoder_hidden_states = encoder_hidden_states + c_gate_msa * enc_out
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp * block.ff_context(
            block.norm2_context(encoder_hidden_states) * (1 + c_scale_mlp) + c_shift_mlp
        )
        return encoder_hidden_states, hidden_states

    def _run_single_block_unified(
        self, block: nn.Module, hidden_states: torch.Tensor, temb_mod: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor], *,
        cu_seqlens: torch.Tensor | None, additive_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        mod_shift, mod_scale, mod_gate = Flux2Modulation.split(temb_mod, 1)[0]
        norm_h = block.norm(hidden_states) * (1 + mod_scale) + mod_shift
        attn = block.attn
        batch_size, seq_len = norm_h.shape[:2]
        model_dtype, device = norm_h.dtype, norm_h.device
        qkv_dim = 3 * attn.inner_dim
        num_heads = attn.inner_dim // attn.head_dim
        cos_r, sin_r = image_rotary_emb

        def _proj_slice(h_s: torch.Tensor, c_s: torch.Tensor, s_s: torch.Tensor):
            proj = attn.to_qkv_mlp_proj(h_s)
            qkv, mlp = torch.split(proj, [qkv_dim, proj.shape[-1] - qkv_dim], dim=-1)
            q, k, v = qkv.chunk(3, dim=-1)
            q = apply_rotary_emb(attn.norm_q(q.unflatten(-1, (-1, attn.head_dim))), (c_s, s_s), sequence_dim=1)
            k = apply_rotary_emb(attn.norm_k(k.unflatten(-1, (-1, attn.head_dim))), (c_s, s_s), sequence_dim=1)
            return q, k, v.unflatten(-1, (-1, attn.head_dim)), attn.mlp_act_fn(mlp)

        chunk = _SINGLE_BLOCK_CHUNK_TOKENS
        if seq_len > chunk:
            query = torch.empty((batch_size, seq_len, num_heads, attn.head_dim), dtype=model_dtype, device=device)
            key = torch.empty((batch_size, seq_len, num_heads, attn.head_dim), dtype=model_dtype, device=device)
            value = torch.empty((batch_size, seq_len, num_heads, attn.head_dim), dtype=model_dtype, device=device)
            mlp_out = torch.empty((batch_size, seq_len, attn.mlp_hidden_dim), dtype=model_dtype, device=device)
            for s0 in range(0, seq_len, chunk):
                s1 = min(s0 + chunk, seq_len)
                q_c, k_c, v_c, m_c = _proj_slice(norm_h[:, s0:s1, :], cos_r[s0:s1], sin_r[s0:s1])
                query[:, s0:s1], key[:, s0:s1], value[:, s0:s1], mlp_out[:, s0:s1] = q_c, k_c, v_c, m_c
        else:
            query, key, value, mlp_out = _proj_slice(norm_h, cos_r, sin_r)
        del norm_h

        attn_out = self._attend_unified(query, key, value, cu_seqlens=cu_seqlens, additive_mask=additive_mask).flatten(2, 3).to(model_dtype)
        del query, key, value

        if seq_len > chunk:
            out = torch.empty((batch_size, seq_len, attn.to_out.out_features), dtype=model_dtype, device=device)
            for s0 in range(0, seq_len, chunk):
                s1 = min(s0 + chunk, seq_len)
                out[:, s0:s1, :].copy_(attn.to_out(torch.cat((attn_out[:, s0:s1, :], mlp_out[:, s0:s1, :]), dim=-1)))
        else:
            out = attn.to_out(torch.cat((attn_out, mlp_out), dim=-1))
        del attn_out, mlp_out
        return hidden_states + mod_gate * out

    def predict_velocity(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        ref_latents: torch.Tensor | None = None,
        ref_grid: torch.Tensor | None = None,
        has_ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del text_length
        if latents.ndim != 3 or tuple(latents.shape[1:]) != (self.image_tokens, self.packed_channels):
            raise ValueError(f"expected latents (B, {self.image_tokens}, {self.packed_channels}), got {tuple(latents.shape)}")
        if prompt_embeds.ndim != 3 or prompt_embeds.shape[1] != self.text_seq_len:
            raise ValueError(f"expected prompt_embeds (B, {self.text_seq_len}, D), got {tuple(prompt_embeds.shape)}")

        batch_size = latents.shape[0]
        model_dtype = self.transformer.x_embedder.weight.dtype
        hidden_states = latents.to(model_dtype)
        encoder_hidden_states = prompt_embeds.to(model_dtype)

        safe_step = self.schedule.clamped_step_index(step_index)
        # Single-round BF16 timestep matching Flux2KleinPipeline.
        t_val = (self.schedule.timestep_at(safe_step) * 1000.0).to(hidden_states.dtype)
        if t_val.numel() == 1:
            t_val = t_val.expand(batch_size)
        temb = self.transformer.time_guidance_embed(t_val, None)

        double_mod_img = self.transformer.double_stream_modulation_img(temb)
        double_mod_txt = self.transformer.double_stream_modulation_txt(temb)
        single_mod = self.transformer.single_stream_modulation(temb)
        base_cos, base_sin = select_resolution_pair(
            self.rotary_cos_table,
            self.rotary_sin_table,
            self.resolution_widths,
            self.resolution_heights,
            image_width,
            image_height,
        )
        encoder_hidden_states = self.transformer.context_embedder(encoder_hidden_states)

        cu_seqlens: torch.Tensor | None = None
        additive_mask: torch.Tensor | None = None
        if self.max_ref_tokens == 0:
            hidden_states = self.transformer.x_embedder(hidden_states)
            rotary_emb = (base_cos, base_sin)
        else:
            device = hidden_states.device
            if ref_latents is None:
                ref_in = torch.zeros((batch_size, self.max_ref_tokens, self.packed_channels), dtype=model_dtype, device=device)
            else:
                if tuple(ref_latents.shape[1:]) != (self.max_ref_tokens, self.packed_channels):
                    raise ValueError(f"expected ref_latents (B, {self.max_ref_tokens}, {self.packed_channels}), got {tuple(ref_latents.shape)}")
                ref_in = ref_latents.to(device=device, dtype=model_dtype)

            if has_ref is None or ref_latents is None or ref_grid is None:
                n_ref_act = torch.zeros((), dtype=torch.int64, device=device)
            else:
                rg = ref_grid.reshape(-1).to(device=device, dtype=torch.int64)
                n_ref_act = torch.where(
                    has_ref.reshape(()).to(device=device).bool(),
                    (rg[0] * rg[1]).clamp(0, self.max_ref_tokens),
                    torch.zeros((), dtype=torch.int64, device=device),
                )

            hidden_states = self.transformer.x_embedder(torch.cat((hidden_states, ref_in), dim=1))
            ref_cos, ref_sin = self._build_ref_rotary_emb(ref_grid)
            rotary_emb = (torch.cat((base_cos, ref_cos), dim=0), torch.cat((base_sin, ref_sin), dim=0))

            active_len = (self.text_seq_len + self.image_tokens) + n_ref_act
            use_cuda_varlen = (
                hidden_states.is_cuda
                and hidden_states.dtype in (torch.float16, torch.bfloat16)
                and batch_size == 1
                and _VARLEN_ATTN_OUT is not None
            )
            if use_cuda_varlen:
                cu_seqlens = torch.cat((self.zero_cu, active_len.to(torch.int32).reshape(1)), dim=0)
            else:
                additive_mask = torch.where(
                    self.total_arange < active_len,
                    torch.zeros((self.total_seq_len,), dtype=model_dtype, device=device),
                    torch.full((self.total_seq_len,), float("-inf"), dtype=model_dtype, device=device),
                ).view(1, 1, 1, self.total_seq_len)

        for block in self.transformer.transformer_blocks:
            encoder_hidden_states, hidden_states = self._run_double_block_unified(
                block, hidden_states, encoder_hidden_states, double_mod_img, double_mod_txt, rotary_emb,
                cu_seqlens=cu_seqlens, additive_mask=additive_mask,
            )
        hidden_states = torch.cat((encoder_hidden_states, hidden_states), dim=1)
        for block in self.transformer.single_transformer_blocks:
            hidden_states = self._run_single_block_unified(
                block, hidden_states, single_mod, rotary_emb, cu_seqlens=cu_seqlens, additive_mask=additive_mask
            )

        hidden_states = hidden_states[:, self.text_seq_len : self.text_seq_len + self.image_tokens, ...]
        return self.transformer.proj_out(self.transformer.norm_out(hidden_states, temb)).contiguous()

    def forward(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        ref_latents: torch.Tensor | None = None,
        ref_grid: torch.Tensor | None = None,
        has_ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        safe_step = self.schedule.clamped_step_index(step_index)
        velocity = self.predict_velocity(
            latents, prompt_embeds, safe_step, text_length=text_length, image_width=image_width,
            image_height=image_height, ref_latents=ref_latents, ref_grid=ref_grid, has_ref=has_ref,
        )
        return self.schedule.step(latents, velocity, safe_step, out_dtype=torch.float32)


class Flux2KleinDecoder(nn.Module):
    """FLUX.2 `AutoencoderKLFlux2` decoder with optional feathered 2-D tiling."""

    def __init__(
        self,
        vae: AutoencoderKLFlux2,
        *,
        width: int,
        height: int,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
        tile_latent_size: int | None = None,
        tile_latent_overlap: int = TILE_LATENT_OVERLAP,
    ) -> None:
        super().__init__()
        self.latent_channels = int(vae.config.latent_channels)
        self.patch_size = int(patch_size)
        self.packed_channels = self.latent_channels * self.patch_size * self.patch_size
        self.vae_spatial_compression = int(vae_spatial_compression)
        patch_stride = self.vae_spatial_compression * self.patch_size
        if width <= 0 or height <= 0 or width % patch_stride != 0 or height % patch_stride != 0:
            raise ValueError(f"canvas {width}x{height} must be positive and divisible by {patch_stride}")
        self.batch_norm_eps = float(getattr(vae.config, "batch_norm_eps", 1e-4))
        self.width, self.height = int(width), int(height)
        self.grid_h, self.grid_w = self.height // patch_stride, self.width // patch_stride
        self.tile_latent_size = tile_latent_size
        self.tile_latent_overlap = int(tile_latent_overlap)
        self.bn = vae.bn
        self.post_quant_conv = vae.post_quant_conv
        self.decoder = vae.decoder

    def unnormalize_and_unpatchify(self, latents: torch.Tensor) -> torch.Tensor:
        expected_tokens = self.grid_h * self.grid_w
        if latents.ndim != 3 or tuple(latents.shape[1:]) != (expected_tokens, self.packed_channels):
            raise ValueError(f"expected packed latents (B, {expected_tokens}, {self.packed_channels}), got {tuple(latents.shape)}")
        b = latents.shape[0]
        lat4d = latents.view(b, self.grid_h, self.grid_w, self.packed_channels).permute(0, 3, 1, 2).contiguous()
        bn_mean = self.bn.running_mean.view(1, -1, 1, 1).to(device=lat4d.device, dtype=lat4d.dtype)
        bn_std = torch.sqrt(self.bn.running_var.view(1, -1, 1, 1).to(device=lat4d.device, dtype=lat4d.dtype) + self.batch_norm_eps)
        denorm = lat4d * bn_std + bn_mean
        p = self.patch_size
        return (
            denorm.reshape(b, self.latent_channels, p, p, self.grid_h, self.grid_w)
            .permute(0, 1, 4, 2, 5, 3)
            .reshape(b, self.latent_channels, self.grid_h * p, self.grid_w * p)
            .contiguous()
        )

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        decode_dtype = next(self.decoder.parameters()).dtype
        unpatchified = self.unnormalize_and_unpatchify(latents).to(decode_dtype)
        scaled = self.post_quant_conv(unpatchified) if self.post_quant_conv is not None else unpatchified
        rgb = feathered_tiled_2d(
            scaled,
            self.decoder,
            tile_latent_size=self.tile_latent_size,
            tile_latent_overlap=self.tile_latent_overlap,
            scale_num=self.vae_spatial_compression,
            scale_den=1,
            out_channels=3,
        )
        return unit_range_rgb_to_uint8_hwc(rgb)
