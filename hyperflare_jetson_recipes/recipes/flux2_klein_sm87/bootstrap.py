# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap and SM87 Q4_G128 streaming loader for FLUX.2-klein-4B."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import types
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from ignition.components.capacity import image_capacity
from ignition.components.state import StateLayout
from ignition.preparation import contract as contract_lib
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.diffusion import diffusion_server_config
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import PromptEncoder, image_settings
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Model

from hyperflare_jetson_recipes.components.diffusion_runtime import (
    DIFFUSION_ENCODE_INPUTS,
    STATUS_ERROR,
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    DiffusionResolutionSpec,
    PreparedQwenVisionGeneration,
    QwenVisionInputs,
    build_diffusion_identity,
    diffusion_state_layout,
    finalize_diffusion_prepared_model,
    prepare_diffusion_frontend_and_assets,
    prepare_diffusion_model,
    qwen_image_frontend_contract,
    register_denoise_decode_graphs,
    resolution_specs_from_canvas,
    resolve_active_state_rows,
    seed_buffers_for_capture,
    write_diffusion_completion,
)
from hyperflare_jetson_recipes.components.image_specs import FLUX2_KLEIN_IMAGE_SPEC
from hyperflare_jetson_recipes.components.sm87_q4_diffusion import (
    DEFAULT_QUANTIZATION,
    enable_fused_rms_norm,
    enable_inplace_vae_silu,
    finalize_q4_or_bf16_components,
    is_flux2_transformer_q4_linear,
    load_qwen3_diffusion_components,
)

from .model import (
    Flux2KleinDecoder,
    Flux2KleinDenoiser,
    Flux2KleinTextEncoder,
    Flux2KleinVisionEncoder,
    Flux2KleinVisionState,
)
from .recipe import (
    DEFAULT_PAD_TOKEN_ID,
    FLUX2_KLEIN_CHAT_TEMPLATE,
    MAX_REF_LATENT_TOKENS,
    PATCH_SIZE,
    RECIPE,
    REF_IMAGE_T_SCALE,
    TEXT_OUT_LAYERS,
    TILE_LATENT_OVERLAP,
    TILE_LATENT_SIZE,
    VAE_REFERENCE_CANVASES,
    VAE_REFERENCE_CANVASES_SMALL,
    VAE_SPATIAL_COMPRESSION,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_PATCH_CAPACITIES,
    VISION_PATCHES_PER_FEATURE,
    VISION_PIXEL_WIDTH,
    Flux2KleinSM87Parameters,
)

_EDIT_ENCODE_INPUTS: tuple[str, ...] = (
    *DIFFUSION_ENCODE_INPUTS,
    "prefill_positions",
    "vision_token_indices",
    "vision_feature_slot",
)


def _resolve_pad_token_id(snapshot_path: Path) -> int:
    tok_cfg = snapshot_path / "tokenizer" / "tokenizer_config.json"
    if not tok_cfg.is_file():
        tok_cfg = snapshot_path / "tokenizer_config.json"
    if not tok_cfg.is_file():
        return DEFAULT_PAD_TOKEN_ID
    raw = json.loads(tok_cfg.read_text(encoding="utf-8"))
    pad_tok = raw.get("pad_token")
    if isinstance(pad_tok, str):
        for tid_str, meta in raw.get("added_tokens_decoder", {}).items():
            if isinstance(meta, dict) and meta.get("content") == pad_tok and tid_str.isdigit():
                return int(tid_str)
    return DEFAULT_PAD_TOKEN_ID


def extract_flux2_vision_token_ids(
    tokenizer_dir: str | Path, *, vocab_size: int | None = None
) -> tuple[int, int, int | None, int | None]:
    tok_path = Path(tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_path / "tokenizer.json"))

    def _single(token: str, *, required: bool) -> int | None:
        if not required:
            tid = tokenizer.token_to_id(token)
            if tid is None or tokenizer.encode(token, add_special_tokens=False).ids != [tid]:
                return None
            return None if (vocab_size is not None and not 0 <= tid < vocab_size) else int(tid)
        ids = tokenizer.encode(token, add_special_tokens=False).ids
        if len(ids) != 1:
            raise ValueError(f"tokenizer {token!r} must encode to one token ID in {tok_path}, got {ids!r}")
        tid = int(ids[0])
        if vocab_size is not None and not 0 <= tid < vocab_size:
            raise ValueError(f"token {token!r} ID {tid} outside vocab_size={vocab_size}")
        return tid

    image_id = _single("<|image_pad|>", required=True)
    video_id = _single("<|video_pad|>", required=True)
    assert image_id is not None and video_id is not None
    if image_id == video_id:
        raise ValueError(f"<|image_pad|> and <|video_pad|> must map to distinct token IDs in {tok_path}")
    return image_id, video_id, _single("<|vision_start|>", required=False), _single("<|vision_end|>", required=False)


def prepare_flux2_edit_frontend_and_assets(
    tokenizer_dir: str | Path,
    *,
    image_token_id: int,
    video_token_id: int,
    prompt_encoder: PromptEncoder | str = PromptEncoder.PROMPT_JINJA,
    chat_template: str = FLUX2_KLEIN_CHAT_TEMPLATE,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    frontend, assets = prepare_diffusion_frontend_and_assets(
        tokenizer_dir, prompt_encoder=prompt_encoder, chat_template_override=chat_template
    )
    frontend["image"] = image_settings(
        {}, {"image_token_id": int(image_token_id), "video_token_id": int(video_token_id)}, FLUX2_KLEIN_IMAGE_SPEC
    )
    return frontend, assets


def _enable_inplace_swiglu_and_chunked_ffn(transformer: Flux2Transformer2DModel) -> None:
    """Apply in-place SwiGLU gating and 1,536-token chunking on Flux2 double-stream FFN blocks."""

    def _swiglu_inplace(self: Any, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        x1 = x1.contiguous()
        F.silu(x1, inplace=True)
        return x1.mul_(x2)

    def _ffn_chunked(self: Any, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3 and x.shape[1] > 1536:
            out = torch.empty_like(x)
            for s0 in range(0, x.shape[1], 1536):
                s1 = min(s0 + 1536, x.shape[1])
                out[:, s0:s1, :].copy_(self.linear_out(self.act_fn(self.linear_in(x[:, s0:s1, :]))))
            return out
        return self.linear_out(self.act_fn(self.linear_in(x)))

    for module in transformer.modules():
        if hasattr(module, "linear_in") and hasattr(module, "linear_out") and hasattr(module, "act_fn"):
            module.act_fn.forward = types.MethodType(_swiglu_inplace, module.act_fn)
            module.forward = types.MethodType(_ffn_chunked, module)


def apply_flux2_q4_optimizations(transformer: Flux2Transformer2DModel, vae: AutoencoderKLFlux2) -> None:
    """Idempotently install low-peak SM87 Q4 hooks on FLUX.2-klein transformer and VAE."""
    _enable_inplace_swiglu_and_chunked_ffn(transformer)
    enable_fused_rms_norm(transformer)
    enable_inplace_vae_silu(vae)


def load_flux2_klein_components(
    snapshot: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    quantization: str = DEFAULT_QUANTIZATION,
    include_vae_encoder: bool = True,
    quantize_embed_tokens: bool = True,
    max_retained_layers: int = max(TEXT_OUT_LAYERS),
    core_storage: Any = None,
) -> tuple[Qwen3Model, Flux2Transformer2DModel, AutoencoderKLFlux2]:
    """Stream `text_encoder` (layers `0..26`), `transformer`, and `vae` onto `device`."""
    return load_qwen3_diffusion_components(
        snapshot,
        device=device,
        dtype=dtype,
        quantization=quantization,
        transformer_cls=Flux2Transformer2DModel,
        is_dit_q4_linear=is_flux2_transformer_q4_linear,
        vae_cls=AutoencoderKLFlux2,
        include_vae_encoder=include_vae_encoder,
        quantize_embed_tokens=quantize_embed_tokens,
        max_retained_layers=max_retained_layers,
        core_storage=core_storage,
        post_q4_hook=apply_flux2_q4_optimizations,
    )


@dataclass(frozen=True)
class _Flux2EditExecutionBuffers(DiffusionExecutionBuffers):
    prefill_positions: torch.Tensor
    vision_token_indices: torch.Tensor
    vision_inputs: QwenVisionInputs
    vision_state: Flux2KleinVisionState

    @classmethod
    def allocate_edit(
        cls,
        *,
        max_active: int,
        max_input_tokens: int,
        max_patches: int,
        default_steps: int,
        layout: StateLayout,
        resolutions: Sequence[DiffusionResolutionSpec],
        device: torch.device,
        prompt_dtype: torch.dtype,
        max_ref_tokens: int,
        patch_dim: int,
        image_slots: int,
        core_storage: Any = None,
    ) -> _Flux2EditExecutionBuffers:
        base = DiffusionExecutionBuffers.allocate(
            max_active=max_active,
            max_text_tokens=max_input_tokens,
            layout=layout,
            resolutions=resolutions,
            device=device,
            core_storage=core_storage,
        )
        base.diffusion_step_count.fill_(default_steps)
        return cls(
            **{name: getattr(base, name) for name in DiffusionExecutionBuffers.__dataclass_fields__},
            prefill_positions=torch.zeros((max_input_tokens, 3), dtype=torch.int32, device=device),
            vision_token_indices=torch.full((max_input_tokens,), -1, dtype=torch.int32, device=device),
            vision_inputs=QwenVisionInputs.allocate(device, max_patches=max_patches, pixel_width=VISION_PIXEL_WIDTH),
            vision_state=Flux2KleinVisionState.allocate(
                feature_slots=image_slots,
                request_slots=base.slots,
                device=device,
                dtype=prompt_dtype,
                max_ref_tokens=max_ref_tokens,
                packed_latent_dim=patch_dim,
            ),
        )

    def as_buffer_dict(self) -> dict[str, torch.Tensor]:
        result = super().as_buffer_dict()
        result.update(
            {
                "prefill_positions": self.prefill_positions,
                "vision_token_indices": self.vision_token_indices,
                "vision_feature_slot": self.vision_state.feature_slot,
                **self.vision_inputs.buffers(),
            }
        )
        return result

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            *super().zero_tensors(),
            self.prefill_positions,
            self.vision_token_indices,
            *self.vision_inputs.zero_tensors(),
            *self.vision_state.zero_tensors(),
        )


class _Flux2EditEncodeForward(nn.Module):
    def __init__(
        self,
        encoder: Flux2KleinTextEncoder,
        buffers: _Flux2EditExecutionBuffers,
        *,
        token_capacity: int,
        max_text_tokens: int,
        features_per_request: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.max_text_tokens = int(max_text_tokens)
        self.features_per_request = int(features_per_request)
        device = buffers.frame_index.device
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("zero_generated", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("token_positions", torch.arange(self.token_capacity, dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("error_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("error_invalid_vision", torch.tensor([1], dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        b = self.exec_buffers
        vs = b.vision_state
        state_rows, _, active_i32 = resolve_active_state_rows(b)
        raw_len = b.query_lengths[:1].clamp(1, self.token_capacity).to(torch.int32)
        raw_ids = b.token_ids[: self.token_capacity].to(torch.long)
        raw_vis = b.vision_token_indices[: self.token_capacity].to(torch.int32)

        fslot = vs.feature_slot.reshape(1).to(torch.long)
        has_vision_slot = fslot >= 0
        raw_slot = b.row_slot_ids[:1].to(torch.long)
        slot = raw_slot.clamp(0, b.slots - 1)
        vision_owned = (
            (raw_slot >= 0)
            & (raw_slot < b.slots)
            & (fslot < vs.feature_slots)
            & (vs.generation[slot] == b.row_generations[:1].to(torch.int64))
            & (vs.count[slot] > 0)
        )
        cond_live = self.token_positions < raw_len
        max_vis = vs.count[slot].clamp(0, self.features_per_request)
        vis_valid = (
            ~cond_live | (raw_vis == -1) | (has_vision_slot & vision_owned & (raw_vis >= 0) & (raw_vis < max_vis))
        ).all()
        vision_valid = (~has_vision_slot | vision_owned) & vis_valid
        has_ref_image = (has_vision_slot & vision_valid & (cond_live & (raw_vis >= 0)).any()).reshape(1)

        safe_fslot = fslot.clamp(0, vs.feature_slots - 1)
        ref_latents = torch.where(has_ref_image.view(1, 1, 1), vs.vae_latents.index_select(0, safe_fslot), 0).contiguous()
        ref_grid = torch.where(has_ref_image.view(1, 1), vs.vae_grid.index_select(0, safe_fslot), 0).to(torch.int32).contiguous()

        clean_ids, clean_len = self.encoder.compact_input_ids(
            raw_ids, raw_len, torch.where(has_ref_image, raw_vis, -1), max_text_tokens=self.max_text_tokens
        )
        prompt_embeds = self.encoder(clean_ids, text_length=clean_len)

        write_active = active_i32 * vision_valid.to(torch.int32)
        arena = b.arena
        arena.scatter_region("prompt_embeds", prompt_embeds, state_rows, write_active)
        arena.scatter_region("text_length", clean_len.reshape(1, 1), state_rows, write_active)
        arena.scatter_region("ref_latents", ref_latents, state_rows, write_active)
        arena.scatter_region("ref_grid", ref_grid, state_rows, write_active)
        arena.scatter_region("has_ref_image", has_ref_image.to(torch.int32).reshape(1, 1), state_rows, write_active)
        arena.scatter_region("step_index", torch.zeros((1, 1), dtype=torch.int32, device=prompt_embeds.device), state_rows, write_active)
        arena.scatter_region("seed", b.sampling_seed[:1].reshape(1, 1).to(torch.int64), state_rows, write_active)

        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=b.query_lengths[:1],
            generated_tokens=self.zero_generated,
            status_value=torch.where(vision_valid, self.status_running, self.status_error),
            error_code=torch.where(vision_valid, self.error_none, self.error_invalid_vision),
            slot_indices=self.slot_indices,
        )


@dataclass(frozen=True)
class Flux2EditRuntimeModules:
    image_slots: int
    buffers: _Flux2EditExecutionBuffers
    vision_encoders: dict[int, Flux2KleinVisionEncoder]
    denoise_modules: dict[int, Flux2KleinDenoiser]
    decode_modules: dict[str, Flux2KleinDecoder]
    forwards: dict[str, nn.Module]
    signatures: dict[str, GraphSignature]
    vision_input_fields: tuple[str, ...]
    decode_resolutions: dict[str, DiffusionResolutionSpec]
    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]]
    graph_outputs: dict[str, list[dict[str, Any]]]
    patch_capacities: tuple[int, ...]
    text_buckets: tuple[int, ...]


def flux2_klein_identity(
    *,
    model_id: str,
    resolutions: Sequence[DiffusionResolutionSpec],
    default_steps: int,
    max_text_tokens: int,
    quantization: str,
    enable_edits: bool,
    patch_capacities: Sequence[int] = (),
    text_buckets: Sequence[int] = (),
    max_ref_tokens: int = 0,
) -> str:
    return build_diffusion_identity(
        {
            "model_id": model_id,
            "resolutions": [[r.width, r.height, r.patch_tokens] for r in resolutions],
            "default_steps": int(default_steps),
            "max_text_tokens": int(max_text_tokens),
            "quantization": quantization,
            "enable_edits": bool(enable_edits),
            "patch_capacities": [int(c) for c in patch_capacities],
            "text_buckets": [int(t) for t in text_buckets],
            "max_ref_tokens": int(max_ref_tokens),
            "contract": "flux2-klein-4b-sm87.v1",
        }
    )


def build_flux2_edit_runtime_graph_modules(
    *,
    encode_stage: Flux2KleinTextEncoder,
    transformer: Flux2Transformer2DModel,
    vae: AutoencoderKLFlux2,
    resolutions: Sequence[DiffusionResolutionSpec],
    max_active: int,
    max_text_tokens: int,
    default_steps: int,
    prompt_dtype: torch.dtype,
    device: torch.device | str,
    core_storage: Any = None,
    tile_latent_size: int | None = None,
    patch_capacities: tuple[int, ...] = VISION_PATCH_CAPACITIES,
    features_per_request: int = VISION_FEATURES_PER_REQUEST,
    vae_canvases: tuple[tuple[int, int], ...] = VAE_REFERENCE_CANVASES,
    vae_canvases_small: tuple[tuple[int, int], ...] = VAE_REFERENCE_CANVASES_SMALL,
    max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
    text_buckets: tuple[int, ...] | None = None,
    vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
) -> Flux2EditRuntimeModules:
    torch_device = torch.device(device)
    patch_dim = int(transformer.config.in_channels)
    resolved_patch_caps = tuple(sorted(set(int(c) for c in patch_capacities)))
    resolved_text_buckets = (
        tuple(sorted({int(max_text_tokens), int(max_text_tokens + features_per_request + 64)}))
        if text_buckets is None
        else tuple(sorted(set(int(b) for b in text_buckets)))
    )
    image_slots = image_capacity(max_active)
    max_out_patches = max(r.patch_tokens for r in resolutions)

    layout = diffusion_state_layout(
        prompt_shape=(max_text_tokens, encode_stage.hidden_size),
        latent_shape=(max_out_patches, patch_dim),
        prompt_dtype=prompt_dtype,
        latent_dtype=torch.float32,
        extra_regions=(
            ("ref_latents", (max_ref_tokens, patch_dim), prompt_dtype),
            ("ref_grid", (2,), torch.int32),
            ("has_ref_image", (1,), torch.int32),
        ),
    )
    buffers = _Flux2EditExecutionBuffers.allocate_edit(
        max_active=max_active,
        max_input_tokens=resolved_text_buckets[-1],
        max_patches=resolved_patch_caps[-1],
        default_steps=default_steps,
        layout=layout,
        resolutions=resolutions,
        device=torch_device,
        prompt_dtype=prompt_dtype,
        max_ref_tokens=max_ref_tokens,
        patch_dim=patch_dim,
        image_slots=image_slots,
        core_storage=core_storage,
    )

    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]] = {}
    for spec in resolutions:
        resolutions_by_patches.setdefault(spec.patch_tokens, []).append(spec)

    vision_encoders = {
        cap: Flux2KleinVisionEncoder(
            vae,
            patch_capacity=cap,
            vae_canvases=vae_canvases_small if (cap <= 1024 and vae_canvases_small) else vae_canvases,
            max_ref_tokens=max_ref_tokens,
            patch_size=PATCH_SIZE,
            vae_spatial_compression=vae_spatial_compression,
            tile_latent_size=tile_latent_size,
            tile_latent_overlap=TILE_LATENT_OVERLAP,
        ).to(torch_device).eval()
        for cap in resolved_patch_caps
    }
    denoise_modules = {
        pt: Flux2KleinDenoiser(
            transformer,
            width=grp[0].width,
            height=grp[0].height,
            text_seq_len=max_text_tokens,
            resolutions=tuple((r.width, r.height) for r in grp),
            num_steps=default_steps,
            patch_size=PATCH_SIZE,
            vae_spatial_compression=vae_spatial_compression,
            max_ref_tokens=max_ref_tokens,
            ref_t_scale=REF_IMAGE_T_SCALE,
        ).to(torch_device).eval()
        for pt, grp in resolutions_by_patches.items()
    }
    decode_modules = {
        spec.label: Flux2KleinDecoder(
            vae,
            width=spec.width,
            height=spec.height,
            patch_size=PATCH_SIZE,
            vae_spatial_compression=vae_spatial_compression,
            tile_latent_size=tile_latent_size,
            tile_latent_overlap=TILE_LATENT_OVERLAP,
        ).to(torch_device).eval()
        for spec in resolutions
    }

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    vision_input_fields = (*buffers.vision_inputs.buffers(), "vision_feature_slot")
    for cap in reversed(resolved_patch_caps):
        name = f"vision_p{cap}"
        forwards[name] = PreparedQwenVisionGeneration(
            vision_encoders[cap],
            buffers.vision_inputs,
            buffers.vision_state,
            completion_records=buffers.completion_records,
            frame_index=buffers.frame_index,
            submission_sequence=buffers.submission_sequence,
            slots=buffers.slots,
        )
        signatures[name] = GraphSignature(
            kind="vision", batch_capacity=1, token_capacity=cap, inputs=vision_input_fields, speculation_enabled=False
        )
    for bucket in resolved_text_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _Flux2EditEncodeForward(
            encode_stage, buffers, token_capacity=bucket, max_text_tokens=max_text_tokens, features_per_request=features_per_request
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode", batch_capacity=1, token_capacity=bucket, inputs=_EDIT_ENCODE_INPUTS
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

    return Flux2EditRuntimeModules(
        image_slots=image_slots,
        buffers=buffers,
        vision_encoders=vision_encoders,
        denoise_modules=denoise_modules,
        decode_modules=decode_modules,
        forwards=forwards,
        signatures=signatures,
        vision_input_fields=vision_input_fields,
        decode_resolutions=decode_resolutions,
        resolutions_by_patches=resolutions_by_patches,
        graph_outputs=graph_outputs,
        patch_capacities=resolved_patch_caps,
        text_buckets=resolved_text_buckets,
    )


def build_flux2_edit_contract_and_config(
    *,
    built: Flux2EditRuntimeModules,
    model_id: str,
    served_model_name: str,
    input_vocabulary: int,
    max_active: int,
    resolutions: Sequence[DiffusionResolutionSpec],
    max_text_tokens: int,
    max_ref_tokens: int,
    features_per_request: int,
    max_images: int,
    image_token_id: int,
    default_steps: int,
    quantization: str,
    frontend: dict[str, Any],
    assets: dict[str, dict[str, str]],
) -> dict[str, Any]:
    vision_sigs = {k: v for k, v in built.signatures.items() if v.kind == "vision"}
    diff_sigs = {k: v for k, v in built.signatures.items() if v.kind.startswith("diffusion_")}
    continuation = contract_lib.state_view("state_pool", built.buffers.arena.layout.row_bytes)
    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=input_vocabulary,
        vision=dict(
            features_per_request=int(features_per_request),
            max_images=int(max_images),
            patches_per_feature=VISION_PATCHES_PER_FEATURE,
            patch_capacities=[int(c) for c in built.patch_capacities],
            feature_slots=int(built.image_slots),
        ),
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=[
            *contract_lib.graph_contracts(
                vision_sigs, {"vision": contract_lib.vision_inputs(built.vision_input_fields)}, continuation=None, pending=None
            ),
            *contract_lib.graph_contracts(
                diff_sigs,
                {
                    "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
                    "diffusion_denoise": contract_lib.diffusion_inputs("diffusion_denoise"),
                    "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
                },
                continuation=continuation,
                rows=1,
                outputs=dict(built.graph_outputs),
            ),
        ],
        frontend=qwen_image_frontend_contract(image_token_id=image_token_id),
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=default_steps, min_steps=default_steps, max_steps=default_steps
        ),
    )
    identity = flux2_klein_identity(
        model_id=model_id,
        resolutions=resolutions,
        default_steps=default_steps,
        max_text_tokens=max_text_tokens,
        quantization=quantization,
        enable_edits=True,
        patch_capacities=built.patch_capacities,
        text_buckets=built.text_buckets,
        max_ref_tokens=max_ref_tokens,
    )
    return diffusion_server_config(
        model_id=model_id,
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=max(built.text_buckets),
        state_rows=built.buffers.slots,
        frontend=frontend,
        assets=assets,
        max_active=max_active,
        served_names=(served_model_name,),
    )


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Flux2KleinSM87Parameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Flux2KleinSM87Parameters):
            raise TypeError("FLUX.2-klein-4B SM87 PreparationConfig requires Flux2KleinSM87Parameters")


def declare_flux2_klein_weights(
    encode_stage: nn.Module, transformer: nn.Module, vae: nn.Module, *, include_vae_encoder: bool
) -> WeightDeclaration:
    roots: dict[str, object] = {
        "text_encoder": encode_stage, "transformer": transformer, "vae": vae, "vae_bn": vae.bn
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "transformer.time_guidance_embed": "transformer",
        "transformer.double_stream_modulation_img": "transformer",
        "transformer.double_stream_modulation_txt": "transformer",
        "transformer.single_stream_modulation": "transformer",
        "transformer.x_embedder": "transformer",
        "transformer.context_embedder": "transformer",
        "transformer.norm_out": "transformer",
        "transformer.proj_out": "transformer",
        "vae_bn.running_mean": "vae",
        "vae_bn.running_var": "vae",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    if include_vae_encoder:
        components["vae.encoder"] = "vae"
        if getattr(vae, "quant_conv", None) is not None:
            components["vae.quant_conv"] = "vae"
    return declare_weights(
        roots, components=components, layers=("layers", "transformer_blocks", "single_transformer_blocks")
    )


def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    transformer: Flux2Transformer2DModel,
    vae: AutoencoderKLFlux2,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = "black-forest-labs/FLUX.2-klein-4B",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: tuple[int, ...] | None = None,
    patch_capacities: tuple[int, ...] = VISION_PATCH_CAPACITIES,
    features_per_request: int = VISION_FEATURES_PER_REQUEST,
    max_images: int = VISION_MAX_IMAGES,
    vae_canvases: tuple[tuple[int, int], ...] = VAE_REFERENCE_CANVASES,
    vae_canvases_small: tuple[tuple[int, int], ...] = VAE_REFERENCE_CANVASES_SMALL,
    max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
    vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    out_layers: Sequence[int] = TEXT_OUT_LAYERS,
    pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
) -> PreparedModel:
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    patch_stride = vae_spatial_compression * PATCH_SIZE
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_text_tokens = params.max_text_tokens
    patch_dim = int(transformer.config.in_channels)
    backbone = text_encoder.model if hasattr(text_encoder, "model") else text_encoder
    input_vocabulary = int(backbone.config.vocab_size)

    if params.enable_edits:
        image_id, video_id, vs_id, ve_id = extract_flux2_vision_token_ids(tokenizer_dir, vocab_size=input_vocabulary)
        encode_stage = Flux2KleinTextEncoder(
            text_encoder, out_layers=out_layers, pad_token_id=pad_token_id,
            image_token_id=image_id, vision_start_token_id=vs_id, vision_end_token_id=ve_id,
        )
    else:
        encode_stage = Flux2KleinTextEncoder(text_encoder, out_layers=out_layers, pad_token_id=pad_token_id)
        vae.encoder = None
        vae.quant_conv = None

    finalize_q4_or_bf16_components(
        encode_stage,
        transformer,
        vae,
        quantization=params.quantization,
        is_dit_q4_linear=is_flux2_transformer_q4_linear,
        post_q4_hook=apply_flux2_q4_optimizations,
        device=torch_device,
        core_storage=core_storage,
    )

    tile_size = TILE_LATENT_SIZE if params.quantization == "q4_g128" else None

    if not params.enable_edits:
        frontend, assets = prepare_diffusion_frontend_and_assets(
            tokenizer_dir, prompt_encoder=params.prompt_encoder, chat_template_override=FLUX2_KLEIN_CHAT_TEMPLATE
        )
        resolved_buckets = (max_text_tokens,) if text_buckets is None else text_buckets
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
            denoise_builder=lambda _pt, grp: Flux2KleinDenoiser(
                transformer, width=grp[0][0], height=grp[0][1], text_seq_len=max_text_tokens, resolutions=grp,
                num_steps=params.steps, patch_size=PATCH_SIZE, vae_spatial_compression=vae_spatial_compression,
                max_ref_tokens=0, ref_t_scale=REF_IMAGE_T_SCALE,
            ),
            decode_builder=lambda spec: Flux2KleinDecoder(
                vae, width=spec.width, height=spec.height, patch_size=PATCH_SIZE,
                vae_spatial_compression=vae_spatial_compression,
                tile_latent_size=tile_size, tile_latent_overlap=TILE_LATENT_OVERLAP,
            ),
            frontend=frontend,
            assets=assets,
            device=config.device,
            prompt_dtype=config.dtype,
            text_buckets=resolved_buckets,
            core_storage=core_storage,
            retain_graphs=bool(config.retain_graphs or core_storage is not None),
            identity=flux2_klein_identity(
                model_id=model_id, resolutions=resolutions, default_steps=params.steps,
                max_text_tokens=max_text_tokens, quantization=params.quantization, enable_edits=False,
                text_buckets=resolved_buckets,
            ),
            headroom_bytes=config.headroom_bytes,
            extra_resources=(transformer, vae),
            rebuild_weights=declare_flux2_klein_weights(encode_stage, transformer, vae, include_vae_encoder=False),
        )

    built = build_flux2_edit_runtime_graph_modules(
        encode_stage=encode_stage, transformer=transformer, vae=vae, resolutions=resolutions,
        max_active=config.max_active, max_text_tokens=max_text_tokens, default_steps=params.steps,
        prompt_dtype=config.dtype, device=torch_device, core_storage=core_storage, tile_latent_size=tile_size,
        patch_capacities=patch_capacities, features_per_request=features_per_request,
        vae_canvases=vae_canvases, vae_canvases_small=vae_canvases_small,
        max_ref_tokens=max_ref_tokens, text_buckets=text_buckets, vae_spatial_compression=vae_spatial_compression,
    )
    buffers = built.buffers

    def _seed_for_graph(graph_name: str) -> None:
        sig = built.signatures[graph_name]
        if sig.kind == "vision":
            buffers.frame_index.fill_(0)
            buffers.submission_sequence.fill_(1)
            buffers.vision_inputs.seed_for_capture(sig.token_capacity)
            buffers.vision_state.feature_slot.fill_(0)
            return
        if sig.kind == "diffusion_decode":
            sample_res, sample_tok = built.decode_resolutions[graph_name], built.text_buckets[0]
        elif sig.kind == "diffusion_denoise":
            sample_res, sample_tok = built.resolutions_by_patches[sig.token_capacity][0], built.text_buckets[0]
        else:
            sample_res, sample_tok = resolutions[0], sig.token_capacity
        seed_buffers_for_capture(buffers, resolution=sample_res, token_capacity=sample_tok, steps=params.steps)
        buffers.prefill_positions.zero_()
        buffers.vision_token_indices.fill_(-1)
        buffers.vision_state.feature_slot.fill_(-1)
        buffers.arena.slot_view(1, "text_length").fill_(4)
        buffers.arena.slot_view(1, "has_ref_image").fill_(0)
        buffers.arena.slot_view(1, "ref_grid").fill_(1)

    def _reset_vision_state() -> None:
        buffers.vision_state.clear()
        buffers.vision_inputs.vision_slot.fill_(-1)

    frontend, assets = prepare_flux2_edit_frontend_and_assets(
        tokenizer_dir, image_token_id=image_id, video_token_id=video_id, prompt_encoder=params.prompt_encoder
    )
    server_config = build_flux2_edit_contract_and_config(
        built=built, model_id=model_id, served_model_name=served_model_name, input_vocabulary=input_vocabulary,
        max_active=config.max_active, resolutions=resolutions, max_text_tokens=max_text_tokens,
        max_ref_tokens=max_ref_tokens, features_per_request=features_per_request, max_images=max_images,
        image_token_id=image_id, default_steps=params.steps, quantization=params.quantization,
        frontend=frontend, assets=assets,
    )
    return finalize_diffusion_prepared_model(
        device=config.device,
        buffers=buffers,
        signatures=built.signatures,
        forwards=built.forwards,
        decode_resolutions=built.decode_resolutions,
        resolutions=resolutions,
        text_buckets=built.text_buckets,
        modules_for_numeric=[
            encode_stage, transformer, vae,
            *built.vision_encoders.values(), *built.denoise_modules.values(),
            *built.decode_modules.values(), *built.forwards.values(),
        ],
        extra_numeric_tensors=buffers.vision_state.numeric_tensors(),
        seed_for_graph=_seed_for_graph,
        server_config=server_config,
        max_active=config.max_active,
        core_storage=core_storage,
        retain_graphs=config.retain_graphs,
        headroom_bytes=config.headroom_bytes,
        rebuild_weights=declare_flux2_klein_weights(encode_stage, transformer, vae, include_vae_encoder=True),
        resources=(
            encode_stage, transformer, vae,
            built.vision_encoders, built.denoise_modules, built.decode_modules,
        ),
        extra_memory_report={
            "vision_feature_slots": built.image_slots,
            "vision_vae_bytes": buffers.vision_state.vae_latents.nbytes,
            "vision_patch_capacities": list(built.patch_capacities),
        },
        post_capture_reset=_reset_vision_state,
        clear_cache_before_capture=True,
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any = None,
    core_storage: Any = None,
    model_id: str = "black-forest-labs/FLUX.2-klein-4B",
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    del progress
    snapshot_path = Path(snapshot)
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    text_encoder, transformer, vae = load_flux2_klein_components(
        snapshot_path,
        device=torch_device,
        dtype=config.dtype,
        quantization=params.quantization,
        include_vae_encoder=params.enable_edits,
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
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
        pad_token_id=_resolve_pad_token_id(snapshot_path),
    )
