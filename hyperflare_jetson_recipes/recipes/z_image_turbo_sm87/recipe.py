# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Z-Image-Turbo SM87 Q4_G128 text-to-image recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
offline memory planning run without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.parameters import ParameterContext, ParameterScope, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_jetson_recipes.components.diffusion_params import (
    DEFAULT_QUANTIZATION,
    QUANTIZATION_CHOICES,
    DiffusionResolutionsParameters,
    SM87DiffusionParameters,
    align_up,
    diffusion_max_text_tokens_param,
    diffusion_steps_param,
    estimate_diffusion_state_row_bytes,
)

DEFAULT_RESOLUTIONS = (
    "512x512,768x768,1024x1024,1024x576,576x1024,1280x720,720x1280,1344x768,640x1408"
)
DEFAULT_STEPS = 8
DEFAULT_SHIFT = 3.0
CANVAS_MULTIPLE = 16
VAE_SPATIAL_COMPRESSION = 8
PATCH_SIZE = 2
SEQ_MULTI_OF = 32
LATENT_CHANNELS = 16
TEXT_EMBED_DIM = 2560
DEFAULT_MAX_TEXT_TOKENS = 512
MAX_TEXT_TOKENS = 1024
TILE_LATENT_SIZE = 32
TILE_LATENT_OVERLAP = 8

# Exact safetensors bytes in Tongyi-MAI/Z-Image-Turbo (30.58 GiB raw):
# text_encoder (8,044,982,000) + transformer (24,619,690,888) + vae (167,666,902).
_Z_IMAGE_TURBO_STORED_BYTES = 32_832_339_790
# Single-GPU BF16 resident weights after dropping Qwen3 final layer/norm and VAE encoder.
_Z_IMAGE_TURBO_BF16_DEVICE_BYTES = 32_600_000_000

# Exact SM87 Q4_G128 resident weight breakdown for Tongyi-MAI/Z-Image-Turbo:
# - ZImageTransformer2DModel (30 main + 2 noise_refiner + 2 context_refiner blocks in Q4_G128): 3,192,735,872 B.
# - Qwen3-4B layers 0..34 (Q4_G128 attention/MLP linears + BF16 norms; layer 35 & norm dropped): 1,821,765,120 B.
# - Qwen3-4B embed_tokens (151,936 x 2,560) in Q4_0: 218,787,840 B.
# - AutoencoderKL decoder (BF16; encoder dropped): 99,090,950 B.
_Z_IMAGE_TURBO_Q4G128_DEVICE_BYTES = (
    3_192_735_872 + 1_821_765_120 + 218_787_840 + 99_090_950
)  # 5,332,379,782 B (4.97 GiB).
_Z_IMAGE_TURBO_Q4_GRAPH_OVERHEAD_BYTES = 160 << 20
_Z_IMAGE_TURBO_BF16_GRAPH_BYTES = 4 << 30
_PATCH_DIM = PATCH_SIZE * PATCH_SIZE * LATENT_CHANNELS

__all__ = [
    "DEFAULT_QUANTIZATION",
    "QUANTIZATION_CHOICES",
    "ZImageTurboSM87Parameters",
    "RECIPE",
]


def _rank_costs_for(
    *,
    resolutions: tuple[tuple[int, int], ...],
    max_text_tokens: int,
    quantization: str,
) -> RankCosts:
    max_patches = max((w // CANVAS_MULTIPLE) * (h // CANVAS_MULTIPLE) for w, h in resolutions)
    state_row_bytes = estimate_diffusion_state_row_bytes(
        prompt_shape=(max_text_tokens, TEXT_EMBED_DIM),
        latent_shape=(max_patches, _PATCH_DIM),
        prompt_dtype="bfloat16",
        latent_dtype="float32",
    )
    if quantization == "bf16":
        return RankCosts(state_row_bytes=state_row_bytes, page_bytes=0, graph_bytes=_Z_IMAGE_TURBO_BF16_GRAPH_BYTES)

    max_pixels = max(w * h for w, h in resolutions)
    tile_side_px = TILE_LATENT_SIZE * VAE_SPATIAL_COMPRESSION
    tile_pixels = min(max_pixels, tile_side_px * tile_side_px)
    vae_peak_bytes = tile_pixels * 128 * 2 * 4 + max_pixels * 16
    denoise_peak_bytes = (max_patches + max_text_tokens) * 96 * 1024
    rgb_outputs_bytes = sum(w * h * 3 for w, h in resolutions)
    graph_bytes = align_up(
        max(vae_peak_bytes, denoise_peak_bytes) + rgb_outputs_bytes + _Z_IMAGE_TURBO_Q4_GRAPH_OVERHEAD_BYTES,
        1 << 20,
    )
    return RankCosts(state_row_bytes=state_row_bytes, page_bytes=0, graph_bytes=graph_bytes)


@dataclass(frozen=True)
class ZImageTurboSM87Parameters(SM87DiffusionParameters):
    """Preparation parameters for SM87 Z-Image-Turbo text-to-image serving."""

    resolutions: DiffusionResolutionsParameters = DiffusionResolutionsParameters(
        catalog=DEFAULT_RESOLUTIONS,
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=256,
        max_side=2048,
    )
    steps: int = diffusion_steps_param(DEFAULT_STEPS)
    max_text_tokens: int = diffusion_max_text_tokens_param(
        DEFAULT_MAX_TEXT_TOKENS,
        max_value=MAX_TEXT_TOKENS,
        multiple_of=SEQ_MULTI_OF,
        help_text="maximum chat-templated prompt tokens encoded by Qwen3 penultimate layer",
    )
    shift: float = param(
        DEFAULT_SHIFT,
        cli=False,
        value_type=float,
        manifest_key="flow_shift",
        dict_key="flow_shift",
        scope=ParameterScope.COMBINE,
    )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        del weights_bytes, context
        return (
            _Z_IMAGE_TURBO_Q4G128_DEVICE_BYTES
            if self.quantization == "q4_g128"
            else _Z_IMAGE_TURBO_BF16_DEVICE_BYTES
        )

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        del costs, context
        dims = tuple((res.width, res.height) for res in self.resolutions.parsed())
        return _rank_costs_for(
            resolutions=dims,
            max_text_tokens=self.max_text_tokens,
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
        raise ValueError("Z-Image-Turbo SM87 preparation supports one local GPU")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


_DEFAULT_PARAMETERS = ZImageTurboSM87Parameters(
    max_concurrency=1,
    max_concurrency_limit=8,
    prefill_chunk=DEFAULT_MAX_TEXT_TOKENS,
)

RECIPE = Recipe(
    name="z_image_turbo_sm87",
    served_model_name="Z-Image-Turbo",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="z-image-turbo-sm87",
            repository="Tongyi-MAI/Z-Image-Turbo",
            revision="f332072aa78be7aecdf3ee76d5c247082da564a6",
            architecture="ZImagePipeline",
            stored_bytes=_Z_IMAGE_TURBO_STORED_BYTES,
            device_bytes=_Z_IMAGE_TURBO_Q4G128_DEVICE_BYTES,
        ),
    ),
    context=MAX_TEXT_TOKENS,
    page_tokens=0,
    parameters=_DEFAULT_PARAMETERS,
    ranks=MappingProxyType(
        {
            1: _rank_costs_for(
                resolutions=tuple((r.width, r.height) for r in _DEFAULT_PARAMETERS.resolutions.parsed()),
                max_text_tokens=_DEFAULT_PARAMETERS.max_text_tokens,
                quantization=_DEFAULT_PARAMETERS.quantization,
            ),
        }
    ),
)
