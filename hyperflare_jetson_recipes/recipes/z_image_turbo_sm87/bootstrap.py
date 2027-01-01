# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap and SM87 Q4_G128 streaming loader for Z-Image-Turbo."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import types
from typing import Any

from diffusers.models.autoencoders import AutoencoderKL
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Model

from hyperflare_jetson_recipes.components.diffusion_runtime import (
    DiffusionResolutionSpec,
    build_diffusion_identity,
    prepare_diffusion_frontend_and_assets,
    prepare_diffusion_model,
    resolution_specs_from_canvas,
)
from hyperflare_jetson_recipes.components.sm87_q4_diffusion import (
    DEFAULT_QUANTIZATION,
    Q4G128Linear,
    enable_fused_rms_norm,
    enable_inplace_vae_silu,
    finalize_q4_or_bf16_components,
    is_z_image_transformer_q4_linear,
    load_qwen3_diffusion_components,
    maybe_prequant_q4_g128,
    project_qkv_shared,
)

from .model import ZImageTurboDecoder, ZImageTurboDenoiser, ZImageTurboTextEncoder
from .recipe import (
    PATCH_SIZE,
    RECIPE,
    TILE_LATENT_OVERLAP,
    TILE_LATENT_SIZE,
    VAE_SPATIAL_COMPRESSION,
    ZImageTurboSM87Parameters,
)


class ZImageTurboFastAttnProcessor:
    """CUDA-graph-safe Z-Image SDPA processor with working-dtype RoPE and shared Q4_G128 QKV."""

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        freqs_cis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del encoder_hidden_states
        query, key, value = project_qkv_shared(hidden_states, attn.to_q, attn.to_k, attn.to_v)
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if freqs_cis is not None:
            dtype = query.dtype
            cos = freqs_cis.real.to(dtype=dtype).unsqueeze(2)
            sin = freqs_cis.imag.to(dtype=dtype).unsqueeze(2)
            q_even, q_odd = query[..., 0::2], query[..., 1::2]
            query = torch.stack((q_even * cos - q_odd * sin, q_even * sin + q_odd * cos), dim=-1).flatten(3)
            k_even, k_odd = key[..., 0::2], key[..., 1::2]
            key = torch.stack((k_even * cos - k_odd * sin, k_even * sin + k_odd * cos), dim=-1).flatten(3)

        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]

        attn_out = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        hidden_states = attn_out.transpose(1, 2).flatten(2, 3)
        output = attn.to_out[0](hidden_states)
        if len(attn.to_out) > 1:
            output = attn.to_out[1](output)
        return output


def _enable_inplace_ffn_silu_gating(transformer: ZImageTransformer2DModel) -> None:
    """Chunk Z-Image FFN above 1,536 tokens with in-place SiLU gating and shared Q4_G128 w1/w3."""

    def _run_ffn_slice(self: Any, xc: torch.Tensor) -> torch.Tensor:
        shared_q8 = maybe_prequant_q4_g128(xc, self.w1)
        if shared_q8 is not None and isinstance(self.w3, Q4G128Linear):
            x1 = self.w1(xc, pre_q8=shared_q8)
            F.silu(x1, inplace=True)
            x3 = self.w3(xc, pre_q8=shared_q8)
        else:
            x1 = self.w1(xc)
            F.silu(x1, inplace=True)
            x3 = self.w3(xc)
        x1.mul_(x3)
        del x3
        return self.w2(x1)

    def _ffn_forward_inplace(self: Any, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3 and x.shape[1] > 1536:
            out = torch.empty_like(x)
            for start in range(0, x.shape[1], 1536):
                end = min(start + 1536, x.shape[1])
                out[:, start:end, :].copy_(_run_ffn_slice(self, x[:, start:end, :]))
            return out
        return _run_ffn_slice(self, x)

    for module in transformer.modules():
        if all(hasattr(module, attr) for attr in ("w1", "w2", "w3", "_forward_silu_gating")):
            module.forward = types.MethodType(_ffn_forward_inplace, module)


def apply_z_image_q4_optimizations(transformer: ZImageTransformer2DModel, vae: AutoencoderKL) -> None:
    """Idempotently install low-peak SM87 Q4 hooks on Z-Image transformer and VAE decoder."""
    _enable_inplace_ffn_silu_gating(transformer)
    enable_fused_rms_norm(transformer)
    proc = ZImageTurboFastAttnProcessor()
    for module in transformer.modules():
        if hasattr(module, "set_processor") and hasattr(module, "to_q") and hasattr(module, "to_out"):
            module.set_processor(proc)
    enable_inplace_vae_silu(vae)


def load_z_image_turbo_components(
    snapshot: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    quantization: str = DEFAULT_QUANTIZATION,
    quantize_embed_tokens: bool = True,
    core_storage: Any = None,
) -> tuple[Qwen3Model, ZImageTransformer2DModel, AutoencoderKL]:
    """Stream `text_encoder`, `transformer`, and `vae` from a raw or pre-packed Q4_G128 snapshot."""
    return load_qwen3_diffusion_components(
        snapshot,
        device=device,
        dtype=dtype,
        quantization=quantization,
        transformer_cls=ZImageTransformer2DModel,
        is_dit_q4_linear=is_z_image_transformer_q4_linear,
        vae_cls=AutoencoderKL,
        include_vae_encoder=False,
        quantize_embed_tokens=quantize_embed_tokens,
        max_retained_layers=None,
        core_storage=core_storage,
        post_q4_hook=apply_z_image_q4_optimizations,
    )


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for Z-Image-Turbo SM87 graph capture."""

    parameters: ZImageTurboSM87Parameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, ZImageTurboSM87Parameters):
            raise TypeError("Z-Image-Turbo SM87 PreparationConfig requires ZImageTurboSM87Parameters")


def declare_z_image_turbo_weights(
    encode_stage: nn.Module, transformer: nn.Module, vae: nn.Module
) -> WeightDeclaration:
    roots: dict[str, object] = {"text_encoder": encode_stage, "transformer": transformer, "vae": vae}
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "transformer.x_pad_token": "transformer",
        "transformer.cap_pad_token": "transformer",
        "transformer.all_x_embedder": "transformer",
        "transformer.all_final_layer": "transformer",
        "transformer.noise_refiner": "transformer",
        "transformer.context_refiner": "transformer",
        "transformer.t_embedder": "transformer",
        "transformer.cap_embedder": "transformer",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    return declare_weights(roots, components=components, layers=("layers",))


def z_image_identity(
    *,
    model_id: str,
    resolutions: tuple[DiffusionResolutionSpec, ...],
    steps: int,
    max_text_tokens: int,
    quantization: str,
) -> str:
    return build_diffusion_identity(
        {
            "model_id": model_id,
            "resolutions": [[r.width, r.height, r.patch_tokens] for r in resolutions],
            "steps": int(steps),
            "max_text_tokens": int(max_text_tokens),
            "quantization": quantization,
            "contract": "z-image-turbo-sm87.v1",
        }
    )


def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    transformer: ZImageTransformer2DModel,
    vae: AutoencoderKL,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = "Tongyi-MAI/Z-Image-Turbo",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: tuple[int, ...] | None = None,
    vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
) -> PreparedModel:
    """Capture Z-Image-Turbo SM87 graphs from already-loaded Diffusers/Transformers modules."""
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    patch_stride = vae_spatial_compression * PATCH_SIZE
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_text_tokens = params.max_text_tokens
    patch_dim = PATCH_SIZE * PATCH_SIZE * int(transformer.in_channels)
    backbone = text_encoder.model if hasattr(text_encoder, "model") else text_encoder
    input_vocabulary = int(backbone.config.vocab_size)
    encode_stage = ZImageTurboTextEncoder(text_encoder)
    vae.encoder = None
    vae.quant_conv = None

    finalize_q4_or_bf16_components(
        encode_stage,
        transformer,
        vae,
        quantization=params.quantization,
        is_dit_q4_linear=is_z_image_transformer_q4_linear,
        post_q4_hook=apply_z_image_q4_optimizations,
        device=torch_device,
        core_storage=core_storage,
    )

    tile_size = TILE_LATENT_SIZE if params.quantization == "q4_g128" else None
    frontend, assets = prepare_diffusion_frontend_and_assets(tokenizer_dir, prompt_encoder=params.prompt_encoder)
    identity = z_image_identity(
        model_id=model_id,
        resolutions=resolutions,
        steps=params.steps,
        max_text_tokens=max_text_tokens,
        quantization=params.quantization,
    )
    return prepare_diffusion_model(
        model_id=model_id,
        served_model_name=served_model_name,
        input_vocabulary=input_vocabulary,
        max_active=config.max_active,
        max_text_tokens=max_text_tokens,
        text_embed_dim=encode_stage.hidden_size,
        patch_dim=patch_dim,
        resolutions=resolutions,
        default_steps=params.steps,
        min_steps=params.steps,
        max_steps=params.steps,
        encode_module=encode_stage,
        denoise_builder=lambda _pt, grp: ZImageTurboDenoiser(
            transformer,
            width=grp[0][0],
            height=grp[0][1],
            text_seq_len=max_text_tokens,
            resolutions=grp,
            num_steps=params.steps,
            shift=params.shift,
            patch_size=PATCH_SIZE,
            vae_spatial_compression=vae_spatial_compression,
        ),
        decode_builder=lambda spec: ZImageTurboDecoder(
            vae,
            width=spec.width,
            height=spec.height,
            patch_size=PATCH_SIZE,
            vae_spatial_compression=vae_spatial_compression,
            tile_latent_size=tile_size,
            tile_latent_overlap=TILE_LATENT_OVERLAP,
        ),
        frontend=frontend,
        assets=assets,
        device=config.device,
        prompt_dtype=config.dtype,
        text_buckets=text_buckets,
        core_storage=core_storage,
        retain_graphs=config.retain_graphs,
        identity=identity,
        headroom_bytes=config.headroom_bytes,
        extra_resources=(transformer, vae),
        rebuild_weights=declare_z_image_turbo_weights(encode_stage, transformer, vae),
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any = None,
    core_storage: Any = None,
) -> PreparedModel:
    del progress
    snapshot_path = Path(snapshot)
    torch_device = torch.device("cuda", config.device)
    text_encoder, transformer, vae = load_z_image_turbo_components(
        snapshot_path,
        device=torch_device,
        dtype=config.dtype,
        quantization=config.parameters.quantization,
        quantize_embed_tokens=True,
        core_storage=core_storage,
    )
    tokenizer_dir = snapshot_path / "tokenizer"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = snapshot_path
    return prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tokenizer_dir,
        config=config,
        core_storage=core_storage,
    )
