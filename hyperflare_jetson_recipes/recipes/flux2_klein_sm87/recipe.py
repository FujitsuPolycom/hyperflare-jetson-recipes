# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FLUX.2-klein-4B SM87 Q4_G128 unified T2I and image-editing recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
offline memory planning run without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.components.capacity import image_capacity
from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.parameters import ParameterContext, ParameterScope, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_jetson_recipes.components.diffusion_params import (
    DEFAULT_QUANTIZATION,
    QUANTIZATION_CHOICES,
    QWEN_IMAGE_TOKEN_ID,
    QWEN_VISION_END_TOKEN_ID,
    QWEN_VISION_PATCHES_PER_FEATURE,
    QWEN_VISION_PIXEL_WIDTH,
    QWEN_VISION_START_TOKEN_ID,
    DiffusionResolutionsParameters,
    SM87DiffusionParameters,
    align_up,
    diffusion_max_text_tokens_param,
    diffusion_steps_param,
    estimate_diffusion_state_row_bytes,
)

DEFAULT_RESOLUTIONS = (
    "512x512,768x768,1024x1024,1280x720,720x1280,"
    "1344x768,768x1344,640x1408,1344x576,1536x864,864x1536"
)
DEFAULT_STEPS = 4
MIN_STEPS = 1
MAX_STEPS = 50
CANVAS_MULTIPLE = 16
VAE_SPATIAL_COMPRESSION = 8
PATCH_SIZE = 2
SEQ_MULTI_OF = 32
LATENT_CHANNELS = 32
PACKED_LATENT_DIM = PATCH_SIZE * PATCH_SIZE * LATENT_CHANNELS  # 128.
TEXT_HIDDEN_SIZE = 2560
TEXT_OUT_LAYERS: tuple[int, ...] = (9, 18, 27)
TEXT_EMBED_DIM = len(TEXT_OUT_LAYERS) * TEXT_HIDDEN_SIZE  # 7680.
DEFAULT_MAX_TEXT_TOKENS = 512
MAX_TEXT_TOKENS = 512
DEFAULT_PAD_TOKEN_ID = 151643
TILE_LATENT_SIZE = 64
TILE_LATENT_OVERLAP = 16

# Helios ImageSettings::Qwen geometry (16x16 patches, 2x2 merge, [-1, 1] normalization).
VISION_PATCH_CAPACITIES: tuple[int, ...] = (1024, 2304)
VISION_FEATURES_PER_REQUEST = 576
VISION_PATCHES_PER_FEATURE = QWEN_VISION_PATCHES_PER_FEATURE
VISION_MAX_IMAGES = 1
VISION_MIN_PIXELS = 65536
VISION_MAX_PIXELS = 768 * 768
VISION_PIXEL_WIDTH = QWEN_VISION_PIXEL_WIDTH
MAX_INPUT_TOKENS = MAX_TEXT_TOKENS + VISION_FEATURES_PER_REQUEST + 64  # 1,152.

VAE_REFERENCE_CANVASES_SMALL: tuple[tuple[int, int], ...] = (
    (512, 512),
    (640, 384),
    (384, 640),
)
VAE_REFERENCE_CANVASES: tuple[tuple[int, int], ...] = (
    (768, 768),
    (1024, 576),
    (576, 1024),
)
MAX_REF_LATENT_TOKENS = 2304
REF_IMAGE_T_SCALE = 10

FLUX2_KLEIN_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message.role == 'system' -%}"
    "{{- '<|im_start|>system\\n' + message.content + '<|im_end|>\\n' -}}"
    "{%- elif message.role == 'user' -%}"
    "{{- '<|im_start|>user\\n' -}}"
    "{%- if message.content is string -%}"
    "{{- message.content -}}"
    "{%- else -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'image_url' or item.type == 'image' or 'image' in item or 'image_url' in item -%}"
    "{{- '<|image_pad|>' -}}"
    "{%- elif 'text' in item -%}"
    "{{- item.text -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{{- '<|im_end|>\\n' -}}"
    "{%- elif message.role == 'assistant' -%}"
    "{{- '<|im_start|>assistant\\n' + message.content + '<|im_end|>\\n' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' -}}"
    "{%- endif -%}"
)

# Exact safetensors bytes in black-forest-labs/FLUX.2-klein-4B (14.87 GiB raw):
_FLUX2_KLEIN_4B_STORED_BYTES = 15_964_212_614
_FLUX2_KLEIN_4B_VAE_ENCODER_BF16_BYTES = 68_851_712
_FLUX2_KLEIN_4B_VAE_DECODER_BF16_BYTES = 99_241_038
_FLUX2_KLEIN_4B_BF16_T2I_BYTES = 14_078_506_574
_FLUX2_KLEIN_4B_BF16_UNIFIED_BYTES = _FLUX2_KLEIN_4B_BF16_T2I_BYTES + _FLUX2_KLEIN_4B_VAE_ENCODER_BF16_BYTES

# Exact SM87 Q4_G128 resident weight breakdown for black-forest-labs/FLUX.2-klein-4B:
# DiT (2,252,823,552) + Qwen3 layers 0..26 (1,405,361,664) + Q4_0 embed_tokens (218,787,840)
# + BF16 VAE decoder/bn (99,241,038) [+ BF16 VAE encoder/quant_conv (68,851,712) when edits enabled].
_FLUX2_KLEIN_4B_Q4G128_T2I_BYTES = (
    2_252_823_552 + 1_405_361_664 + 218_787_840 + _FLUX2_KLEIN_4B_VAE_DECODER_BF16_BYTES
)  # 3,976,214,094 B (3.70 GiB).
_FLUX2_KLEIN_4B_Q4G128_UNIFIED_BYTES = (
    _FLUX2_KLEIN_4B_Q4G128_T2I_BYTES + _FLUX2_KLEIN_4B_VAE_ENCODER_BF16_BYTES
)  # 4,045,065,806 B (3.77 GiB).

_FLUX2_KLEIN_4B_Q4_GRAPH_OVERHEAD_BYTES = 160 << 20
_FLUX2_KLEIN_4B_BF16_GRAPH_OVERHEAD_BYTES = 4352 << 20
_FLUX2_KLEIN_4B_BF16_EDIT_OVERHEAD_BYTES = 320 << 20
_FLUX2_KLEIN_4B_BF16_PER_RES_BYTES = 64 << 20
_FLUX2_KLEIN_4B_VISION_BYTES = 16 << 20
_FLUX2_KLEIN_4B_VISION_SLOT_BYTES = 1 << 20

_EDIT_EXTRA_REGIONS: tuple[tuple[str, tuple[int, ...], str], ...] = (
    ("ref_latents", (MAX_REF_LATENT_TOKENS, PACKED_LATENT_DIM), "bfloat16"),
    ("ref_grid", (2,), "int32"),
    ("has_ref_image", (1,), "int32"),
)

__all__ = [
    "DEFAULT_QUANTIZATION",
    "QUANTIZATION_CHOICES",
    "QWEN_IMAGE_TOKEN_ID",
    "QWEN_VISION_END_TOKEN_ID",
    "QWEN_VISION_START_TOKEN_ID",
    "Flux2KleinSM87Parameters",
    "RECIPE",
]


def _estimate_graph_bytes(
    *,
    resolutions: tuple[tuple[int, int], ...],
    max_text_tokens: int,
    enable_edits: bool,
    quantization: str,
) -> int:
    max_patches = max((w // CANVAS_MULTIPLE) * (h // CANVAS_MULTIPLE) for w, h in resolutions)
    max_pixels = max(w * h for w, h in resolutions)
    ref_tokens = MAX_REF_LATENT_TOKENS if enable_edits else 0
    rgb_outputs_bytes = sum(w * h * 3 for w, h in resolutions)

    if quantization == "bf16":
        vae_dec = max_pixels * 128 * 2 * 4
        vae_enc = (VISION_MAX_PIXELS * 128 * 2 * 4) if enable_edits else 0
        denoise = (max_patches + ref_tokens + max_text_tokens) * 192 * 1024
        return align_up(
            max(vae_dec, vae_enc, denoise)
            + rgb_outputs_bytes
            + len(resolutions) * _FLUX2_KLEIN_4B_BF16_PER_RES_BYTES
            + _FLUX2_KLEIN_4B_BF16_GRAPH_OVERHEAD_BYTES
            + (_FLUX2_KLEIN_4B_BF16_EDIT_OVERHEAD_BYTES if enable_edits else 0),
            1 << 20,
        )

    tile_side_px = TILE_LATENT_SIZE * VAE_SPATIAL_COMPRESSION
    tile_pixels = min(max_pixels, tile_side_px * tile_side_px)
    vae_dec = tile_pixels * 128 * 2 * 4 + max_pixels * 16
    vae_enc = (tile_side_px * tile_side_px * 128 * 2 * 4) if enable_edits else 0
    denoise = (max_patches + ref_tokens + max_text_tokens) * 96 * 1024
    return align_up(
        max(vae_dec, vae_enc, denoise) + rgb_outputs_bytes + _FLUX2_KLEIN_4B_Q4_GRAPH_OVERHEAD_BYTES,
        1 << 20,
    )


def _rank_costs_for(
    *,
    resolutions: tuple[tuple[int, int], ...],
    max_text_tokens: int,
    max_concurrency: int,
    enable_edits: bool,
    quantization: str,
) -> RankCosts:
    max_patches = max((w // CANVAS_MULTIPLE) * (h // CANVAS_MULTIPLE) for w, h in resolutions)
    state_row_bytes = estimate_diffusion_state_row_bytes(
        prompt_shape=(max_text_tokens, TEXT_EMBED_DIM),
        latent_shape=(max_patches, PACKED_LATENT_DIM),
        prompt_dtype="bfloat16",
        latent_dtype="float32",
        extra_regions=_EDIT_EXTRA_REGIONS if enable_edits else (),
    )
    costs = RankCosts(
        state_row_bytes=state_row_bytes,
        page_bytes=0,
        graph_bytes=_estimate_graph_bytes(
            resolutions=resolutions,
            max_text_tokens=max_text_tokens,
            enable_edits=enable_edits,
            quantization=quantization,
        ),
        vision_bytes=_FLUX2_KLEIN_4B_VISION_BYTES if enable_edits else 0,
        vision_slot_bytes=_FLUX2_KLEIN_4B_VISION_SLOT_BYTES if enable_edits else 0,
    )
    return costs.with_image_slots(image_capacity(max_concurrency)) if enable_edits else costs


@dataclass(frozen=True)
class Flux2KleinSM87Parameters(SM87DiffusionParameters):
    """Preparation parameters for SM87 FLUX.2-klein-4B unified T2I and image editing."""

    resolutions: DiffusionResolutionsParameters = DiffusionResolutionsParameters(
        catalog=DEFAULT_RESOLUTIONS,
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=256,
        max_side=2048,
    )
    steps: int = diffusion_steps_param(DEFAULT_STEPS, min_value=MIN_STEPS, max_value=MAX_STEPS)
    max_text_tokens: int = diffusion_max_text_tokens_param(
        DEFAULT_MAX_TEXT_TOKENS,
        max_value=MAX_TEXT_TOKENS,
        multiple_of=SEQ_MULTI_OF,
        help_text="maximum chat-templated prompt tokens encoded by Qwen3 layers (9, 18, 27)",
    )
    enable_edits: bool = param(
        True,
        flag="--enable-edits",
        group="diffusion options",
        value_type=bool,
        boolean_optional=True,
        manifest_key="enable_edits",
        dict_key="enable_edits",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="prepare unified /v1/images/generations and /v1/images/edits graphs (default: true; --no-enable-edits for T2I-only)",
        status_label=lambda v: "edits" if v else "t2i-only",
    )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        del weights_bytes, context
        if self.quantization == "q4_g128":
            return _FLUX2_KLEIN_4B_Q4G128_UNIFIED_BYTES if self.enable_edits else _FLUX2_KLEIN_4B_Q4G128_T2I_BYTES
        return _FLUX2_KLEIN_4B_BF16_UNIFIED_BYTES if self.enable_edits else _FLUX2_KLEIN_4B_BF16_T2I_BYTES

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        del costs, context
        dims = tuple((res.width, res.height) for res in self.resolutions.parsed())
        return _rank_costs_for(
            resolutions=dims,
            max_text_tokens=self.max_text_tokens,
            max_concurrency=self.max_concurrency,
            enable_edits=self.enable_edits,
            quantization=self.quantization,
        )


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("FLUX.2-klein-4B SM87 preparation supports one local GPU")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(
        snapshot,
        config,
        progress=progress,
        core_storage=core_storage,
        model_id=plan.checkpoint.repository,
        served_model_name=plan.checkpoint.served_model_name or RECIPE.served_model_name,
    )


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


_DEFAULT_PARAMETERS = Flux2KleinSM87Parameters(
    max_concurrency=1,
    max_concurrency_limit=8,
    prefill_chunk=MAX_INPUT_TOKENS,
)

RECIPE = Recipe(
    name="flux2_klein_sm87",
    served_model_name="FLUX.2-klein-4B",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="flux2-klein-4b-sm87",
            repository="black-forest-labs/FLUX.2-klein-4B",
            revision="e7b7dc27f91deacad38e78976d1f2b499d76a294",
            architecture="Flux2KleinPipeline",
            stored_bytes=_FLUX2_KLEIN_4B_STORED_BYTES,
            device_bytes=_FLUX2_KLEIN_4B_Q4G128_UNIFIED_BYTES,
        ),
    ),
    context=MAX_INPUT_TOKENS,
    page_tokens=0,
    parameters=_DEFAULT_PARAMETERS,
    ranks=MappingProxyType(
        {
            1: _rank_costs_for(
                resolutions=tuple((r.width, r.height) for r in _DEFAULT_PARAMETERS.resolutions.parsed()),
                max_text_tokens=_DEFAULT_PARAMETERS.max_text_tokens,
                max_concurrency=_DEFAULT_PARAMETERS.max_concurrency,
                enable_edits=_DEFAULT_PARAMETERS.enable_edits,
                quantization=_DEFAULT_PARAMETERS.quantization,
            ),
        }
    ),
    max_images=VISION_MAX_IMAGES,
    image_bytes=_FLUX2_KLEIN_4B_VISION_BYTES,
)
