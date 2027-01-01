# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe ENCODE, DENOISE, and feathered tiled DECODE modules for Z-Image-Turbo SM87."""

from __future__ import annotations

from diffusers.models.autoencoders import AutoencoderKL
from diffusers.models.transformers.transformer_z_image import SEQ_MULTI_OF, ZImageTransformer2DModel
import torch
import torch.nn as nn

from hyperflare_jetson_recipes.components.diffusion_runtime import (
    FixedSigmaSchedule,
    flow_match_shifted_sigmas,
    select_resolution_pair,
    unit_range_rgb_to_uint8_hwc,
)
from hyperflare_jetson_recipes.components.sm87_q4_diffusion import (
    Qwen3TruncatedTextEncoder,
    feathered_tiled_2d,
)

from .recipe import (
    CANVAS_MULTIPLE,
    DEFAULT_SHIFT,
    DEFAULT_STEPS,
    PATCH_SIZE,
    TILE_LATENT_OVERLAP,
    VAE_SPATIAL_COMPRESSION,
)


class ZImageTurboTextEncoder(Qwen3TruncatedTextEncoder):
    """Qwen3 text encoder truncated to penultimate `hidden_states[-2]` (layers `0..N-2`)."""

    def __init__(self, text_encoder: nn.Module) -> None:
        super().__init__(text_encoder)


class ZImageTurboDenoiser(nn.Module):
    """Single-step CUDA-graph-safe Z-Image-Turbo denoiser on packed 3-D latents."""

    def __init__(
        self,
        transformer: ZImageTransformer2DModel,
        *,
        width: int,
        height: int,
        text_seq_len: int,
        resolutions: tuple[tuple[int, int], ...] | None = None,
        num_steps: int = DEFAULT_STEPS,
        shift: float = DEFAULT_SHIFT,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        if text_seq_len <= 0 or text_seq_len % SEQ_MULTI_OF != 0:
            raise ValueError(f"text_seq_len must be a positive multiple of {SEQ_MULTI_OF}, got {text_seq_len}")
        if patch_size not in transformer.all_patch_size or 1 not in transformer.all_f_patch_size:
            raise ValueError(f"patch ({patch_size}, 1) not configured in ZImageTransformer2DModel")
        canvas_list = ((width, height),) if resolutions is None else tuple(resolutions)
        if not canvas_list:
            raise ValueError("resolutions must contain at least one (width, height) pair")
        for res_w, res_h in canvas_list:
            if res_w % CANVAS_MULTIPLE or res_h % CANVAS_MULTIPLE:
                raise ValueError(f"canvas {res_w}x{res_h} must be divisible by {CANVAS_MULTIPLE}")

        self.transformer = transformer
        self.width, self.height = canvas_list[0]
        self.resolutions = canvas_list
        self.text_seq_len = int(text_seq_len)
        self.patch_size = int(patch_size)
        self.patch_key = f"{patch_size}-1"
        self.latent_channels = int(transformer.in_channels)
        self.patch_dim = patch_size * patch_size * self.latent_channels
        self.latent_height = self.height // vae_spatial_compression
        self.latent_width = self.width // vae_spatial_compression
        self.grid_h = self.latent_height // patch_size
        self.grid_w = self.latent_width // patch_size
        self.ori_image_tokens = self.grid_h * self.grid_w
        self.image_pad_len = (-self.ori_image_tokens) % SEQ_MULTI_OF
        self.total_image_tokens = self.ori_image_tokens + self.image_pad_len

        sigmas, timesteps = flow_match_shifted_sigmas(num_steps, shift=shift, use_dynamic_shifting=False)
        self.schedule = FixedSigmaSchedule(sigmas, timesteps, data_ward=True)

        cap_pos_ids = ZImageTransformer2DModel.create_coordinate_grid(
            size=(text_seq_len, 1, 1), start=(1, 0, 0), device=torch.device("cpu")
        ).flatten(0, 2)
        freqs_table = transformer.rope_embedder.precompute_freqs_cis(
            transformer.rope_embedder.axes_dims,
            transformer.rope_embedder.axes_lens,
            theta=transformer.rope_embedder.theta,
        )
        cap_freqs = torch.cat([freqs_table[a][cap_pos_ids[:, a]] for a in range(3)], dim=-1).unsqueeze(0)

        img_freqs_list: list[torch.Tensor] = []
        unified_freqs_list: list[torch.Tensor] = []
        for res_w, res_h in canvas_list:
            grid_h = (res_h // vae_spatial_compression) // patch_size
            grid_w = (res_w // vae_spatial_compression) // patch_size
            if grid_h * grid_w != self.ori_image_tokens:
                raise ValueError(
                    f"resolution {res_w}x{res_h} has {grid_h * grid_w} patches, expected {self.ori_image_tokens}"
                )
            img_pos = ZImageTransformer2DModel.create_coordinate_grid(
                size=(1, grid_h, grid_w), start=(text_seq_len + 1, 0, 0), device=torch.device("cpu")
            ).flatten(0, 2)
            if self.image_pad_len > 0:
                img_pos = torch.cat((img_pos, torch.zeros((self.image_pad_len, 3), dtype=torch.int32)), dim=0)
            entry_img = torch.cat([freqs_table[a][img_pos[:, a]] for a in range(3)], dim=-1).unsqueeze(0)
            img_freqs_list.append(entry_img)
            unified_freqs_list.append(torch.cat((entry_img, cap_freqs), dim=1))

        img_pad_mask = (
            torch.cat(
                (torch.zeros((self.ori_image_tokens,), dtype=torch.bool), torch.ones((self.image_pad_len,), dtype=torch.bool))
            )
            if self.image_pad_len > 0
            else torch.zeros((self.ori_image_tokens,), dtype=torch.bool)
        )

        self.register_buffer("cap_freqs", cap_freqs.contiguous(), persistent=False)
        self.register_buffer("img_freqs_table", torch.cat(img_freqs_list, dim=0).contiguous(), persistent=False)
        self.register_buffer("unified_freqs_table", torch.cat(unified_freqs_list, dim=0).contiguous(), persistent=False)
        self.register_buffer("resolution_widths", torch.tensor([w for w, _ in canvas_list], dtype=torch.int32), persistent=False)
        self.register_buffer("resolution_heights", torch.tensor([h for _, h in canvas_list], dtype=torch.int32), persistent=False)
        self.register_buffer("img_pad_mask", img_pad_mask.view(1, -1, 1).contiguous(), persistent=False)
        self.register_buffer("cap_indices", torch.arange(text_seq_len, dtype=torch.long), persistent=False)

    def predict_velocity(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if latents.ndim != 3 or tuple(latents.shape[1:]) != (self.ori_image_tokens, self.patch_dim):
            raise ValueError(
                f"expected packed latents (B, {self.ori_image_tokens}, {self.patch_dim}), got {tuple(latents.shape)}"
            )
        if prompt_embeds.ndim != 3 or prompt_embeds.shape[1] != self.text_seq_len:
            raise ValueError(f"expected prompt_embeds (B, {self.text_seq_len}, D), got {tuple(prompt_embeds.shape)}")

        batch_size = latents.shape[0]
        model_dtype = self.transformer.all_x_embedder[self.patch_key].weight.dtype
        safe_step = self.schedule.clamped_step_index(step_index)
        t_val = self.schedule.timestep_at(safe_step)
        if t_val.numel() == 1:
            t_val = t_val.expand(batch_size)
        adaln_input = self.transformer.t_embedder((t_val * self.transformer.t_scale).to(model_dtype)).to(model_dtype)

        x_patches = latents.to(model_dtype)
        if self.image_pad_len > 0:
            x_patches = torch.cat(
                (x_patches, x_patches[:, -1:, :].expand(batch_size, self.image_pad_len, self.patch_dim)), dim=1
            )

        img_freqs_base, unified_freqs_base = select_resolution_pair(
            self.img_freqs_table,
            self.unified_freqs_table,
            self.resolution_widths,
            self.resolution_heights,
            image_width,
            image_height,
            keep_leading_dim=True,
        )
        x = self.transformer.all_x_embedder[self.patch_key](x_patches)
        if self.image_pad_len > 0:
            x = torch.where(self.img_pad_mask, self.transformer.x_pad_token.to(x.dtype), x)
        x_freqs = img_freqs_base.expand(batch_size, -1, -1)
        for layer in self.transformer.noise_refiner:
            x = layer(x, None, x_freqs, adaln_input)

        cap = self.transformer.cap_embedder(prompt_embeds.to(model_dtype))
        if text_length is not None:
            live_len = text_length.to(device=cap.device, dtype=torch.long).reshape(-1)
            if live_len.numel() == 1:
                live_len = live_len.expand(batch_size)
            cap = torch.where(
                (self.cap_indices.unsqueeze(0) >= live_len.unsqueeze(1)).unsqueeze(-1),
                self.transformer.cap_pad_token.to(cap.dtype),
                cap,
            )
        cap_freqs = self.cap_freqs.expand(batch_size, -1, -1)
        for layer in self.transformer.context_refiner:
            cap = layer(cap, None, cap_freqs)

        unified = torch.cat((x, cap), dim=1)
        unified_freqs = unified_freqs_base.expand(batch_size, -1, -1)
        for layer in self.transformer.layers:
            unified = layer(unified, None, unified_freqs, adaln_input)
        unified = self.transformer.all_final_layer[self.patch_key](unified, c=adaln_input)
        return unified[:, : self.ori_image_tokens, :].contiguous()

    def forward(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
    ) -> torch.Tensor:
        safe_step = self.schedule.clamped_step_index(step_index)
        velocity = self.predict_velocity(
            latents,
            prompt_embeds,
            safe_step,
            text_length=text_length,
            image_width=image_width,
            image_height=image_height,
        )
        return self.schedule.step(latents, velocity, safe_step, out_dtype=torch.float32)


class ZImageTurboDecoder(nn.Module):
    """Z-Image-Turbo `AutoencoderKL` decoder for packed 3-D latents with optional feathered 2-D tiling."""

    def __init__(
        self,
        vae: AutoencoderKL,
        *,
        width: int,
        height: int,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
        tile_latent_size: int | None = None,
        tile_latent_overlap: int = TILE_LATENT_OVERLAP,
    ) -> None:
        super().__init__()
        self.scaling_factor = float(vae.config.scaling_factor)
        self.shift_factor = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
        self.latent_channels = int(vae.config.latent_channels)
        self.patch_size = int(patch_size)
        self.vae_spatial_compression = int(vae_spatial_compression)
        patch_stride = self.vae_spatial_compression * self.patch_size
        if width <= 0 or height <= 0 or width % patch_stride != 0 or height % patch_stride != 0:
            raise ValueError(f"canvas {width}x{height} must be positive and divisible by {patch_stride}")
        self.width = int(width)
        self.height = int(height)
        self.latent_height = self.height // self.vae_spatial_compression
        self.latent_width = self.width // self.vae_spatial_compression
        self.tile_latent_size = tile_latent_size
        self.tile_latent_overlap = int(tile_latent_overlap)
        self.post_quant_conv = vae.post_quant_conv
        self.decoder = vae.decoder

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        if latents.ndim != 3:
            raise ValueError(f"expected packed 3-D latents (B, N, D), got {tuple(latents.shape)}")
        batch_size = latents.shape[0]
        p = self.patch_size
        grid_h, grid_w = self.latent_height // p, self.latent_width // p
        spatial = (
            latents.view(batch_size, 1, grid_h, grid_w, 1, p, p, self.latent_channels)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .reshape(batch_size, self.latent_channels, self.latent_height, self.latent_width)
            .contiguous()
        )
        decode_dtype = next(self.decoder.parameters()).dtype
        rescaled = (spatial.to(torch.float32) / self.scaling_factor + self.shift_factor).to(decode_dtype)
        scaled = self.post_quant_conv(rescaled) if self.post_quant_conv is not None else rescaled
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
