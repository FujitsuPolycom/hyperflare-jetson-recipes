# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python diffusion preparation parameters and state-row helpers.

Imports no GPU, PyTorch, or Diffusers libraries so Jetson diffusion recipe
declarations, CLI help, and offline memory planning run without CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, ClassVar

from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    RecipeParameters,
    param,
)

STATE_ROW_ALIGNMENT = 256
PROMPT_ENCODER_JINJA = "PROMPT_JINJA"

DEFAULT_QUANTIZATION = "q4_g128"
QUANTIZATION_CHOICES: tuple[str, ...] = ("q4_g128", "bf16")

# Qwen-layout vision geometry (ImageSettings::Qwen).
QWEN_UNPATCH_MAX_GRID_SIDE = 128
QWEN_UNPATCH_PATCH_SIZE = 16
QWEN_UNPATCH_MAX_PIXELS_SIDE = QWEN_UNPATCH_MAX_GRID_SIDE * QWEN_UNPATCH_PATCH_SIZE
QWEN_VISION_PIXEL_WIDTH = 1536
QWEN_VISION_PATCHES_PER_FEATURE = 4
QWEN_VISION_POSITION_EMBEDDINGS = 2304
QWEN_VISION_START_TOKEN_ID = 151652
QWEN_VISION_END_TOKEN_ID = 151653
QWEN_IMAGE_TOKEN_ID = 151655

_DTYPE_BYTES: dict[str, int] = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "float32": 4,
    "int32": 4,
    "float64": 8,
    "int64": 8,
    "uint64": 8,
}


def align_up(value: int, alignment: int = STATE_ROW_ALIGNMENT) -> int:
    """Round a non-negative integer up to the next multiple of `alignment`."""
    if type(value) is not int or value < 0:
        raise ValueError("value must be a non-negative integer")
    if type(alignment) is not int or alignment <= 0:
        raise ValueError("alignment must be a positive integer")
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class Resolution:
    """One prepared output canvas expressed as `(width, height)` in pixels."""

    width: int
    height: int

    def __post_init__(self) -> None:
        if type(self.width) is not int or self.width <= 0 or type(self.height) is not int or self.height <= 0:
            raise ValueError(f"resolution dimensions must be positive integers, got {self.width}x{self.height}")

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height}"


def parse_resolution(spec: str) -> Resolution:
    """Parse one `WIDTHxHEIGHT` resolution token."""
    if not isinstance(spec, str):
        raise UsageError(f"resolution must be a WIDTHxHEIGHT string, got {spec!r}")
    parts = spec.strip().lower().split("x")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise UsageError(f"invalid resolution {spec!r}; expected WIDTHxHEIGHT such as 1024x1024")
    width, height = int(parts[0]), int(parts[1])
    if width <= 0 or height <= 0:
        raise UsageError(f"resolution dimensions must be positive: {spec!r}")
    return Resolution(width=width, height=height)


def parse_resolutions(
    spec: str, *, multiple: int = 16, min_side: int = 64, max_side: int = 4096
) -> tuple[Resolution, ...]:
    """Parse and validate a comma-separated list of unique `WIDTHxHEIGHT` canvases."""
    if not isinstance(spec, str) or not spec.strip():
        raise UsageError("resolutions must be a non-empty comma-separated list of WIDTHxHEIGHT entries")
    seen: set[Resolution] = set()
    parsed: list[Resolution] = []
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            raise UsageError(f"empty entry in resolution list {spec!r}")
        res = parse_resolution(item)
        if res.width < min_side or res.height < min_side or res.width > max_side or res.height > max_side:
            raise UsageError(f"resolution {res.label} is outside supported bounds [{min_side}, {max_side}]")
        if res.width % multiple or res.height % multiple:
            raise UsageError(f"resolution {res.label} must have width and height divisible by {multiple}")
        if res not in seen:
            seen.add(res)
            parsed.append(res)
    return tuple(parsed)


def diffusion_text_buckets(max_text_tokens: int, *, min_bucket: int = 64) -> tuple[int, ...]:
    """Return ascending prompt token capacities up to `max_text_tokens`."""
    if type(max_text_tokens) is not int or max_text_tokens <= 0:
        raise ValueError(f"max_text_tokens must be positive, got {max_text_tokens}")
    buckets: list[int] = []
    size = min(min_bucket, max_text_tokens)
    while size < max_text_tokens:
        buckets.append(size)
        size *= 2
    buckets.append(max_text_tokens)
    return tuple(sorted(set(buckets)))


def estimate_diffusion_state_row_bytes(
    *,
    prompt_shape: tuple[int, ...],
    latent_shape: tuple[int, ...],
    prompt_dtype: str = "bfloat16",
    latent_dtype: str = "float32",
    extra_regions: tuple[tuple[str, tuple[int, ...], str], ...] = (),
) -> int:
    """Compute exact 256-byte-aligned `STATE_ROWS` stride for a diffusion slot."""
    regions: list[tuple[tuple[int, ...], str]] = [
        (prompt_shape, prompt_dtype),
        ((1,), "int32"),  # text_length
        (latent_shape, latent_dtype),
        ((1,), "int32"),  # step_index
        ((1,), "int64"),  # seed
    ]
    for _name, shape, dtype_name in extra_regions:
        regions.append((shape, dtype_name))
    offset = 0
    for shape, dtype_name in regions:
        if dtype_name not in _DTYPE_BYTES:
            raise ValueError(f"unsupported dtype {dtype_name!r}")
        offset = align_up(offset, STATE_ROW_ALIGNMENT)
        offset += math.prod(shape) * _DTYPE_BYTES[dtype_name]
    return align_up(offset, STATE_ROW_ALIGNMENT)


def diffusion_steps_param(default: int, *, min_value: int = 1, max_value: int = 50) -> Any:
    """Build the shared `--steps` `ParamSpec` field with a recipe-specific default."""
    return param(
        default,
        flag="--steps",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=min_value,
        max_value=max_value,
        manifest_key="diffusion_steps",
        dict_key="diffusion_steps",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help=f"fixed number of rectified-flow Euler denoising steps (default: {default})",
        status_label=lambda v: f"steps {v}",
    )


def diffusion_max_text_tokens_param(
    default: int, *, max_value: int, multiple_of: int = 32, help_text: str
) -> Any:
    """Build the shared `--max-text-tokens` `ParamSpec` field."""
    return param(
        default,
        flag="--max-text-tokens",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=multiple_of,
        max_value=max_value,
        multiple_of=multiple_of,
        manifest_key="max_text_tokens",
        dict_key="max_text_tokens",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help=help_text,
        status_label=lambda v: f"max text tokens {v}",
    )


@dataclass(frozen=True)
class DiffusionResolutionsParameters(ParameterGroup):
    """CLI parameter group for comma-separated `WIDTHxHEIGHT` output canvases."""

    group_name: ClassVar[str] = "diffusion options"

    catalog: str = param(
        "1024x1024",
        flag="--resolutions",
        group="diffusion options",
        metavar="WxH[,WxH...]",
        value_type=str,
        manifest_key="resolutions",
        dict_key="resolutions",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="comma-separated output resolutions WIDTHxHEIGHT to capture",
        status_label=lambda v: f"resolutions {v}",
    )
    spatial_multiple: int = param(16, cli=False)
    min_side: int = param(256, cli=False)
    max_side: int = param(2048, cli=False)

    def parsed(self) -> tuple[Resolution, ...]:
        return parse_resolutions(
            self.catalog,
            multiple=self.spatial_multiple,
            min_side=self.min_side,
            max_side=self.max_side,
        )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        self.parsed()


@dataclass(frozen=True)
class SM87DiffusionParameters(RecipeParameters):
    """Shared SM87 diffusion preparation parameters (`--quantization` and prompt encoder)."""

    quantization: str = param(
        DEFAULT_QUANTIZATION,
        flag="--quantization",
        group="diffusion options",
        metavar="MODE",
        choices=QUANTIZATION_CHOICES,
        manifest_key="quantization",
        dict_key="quantization",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="linear weight format: q4_g128 (default, SM87 group-128 W4A8 INT8 TC) or bf16",
        status_label=lambda v: f"quant {v}",
    )
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )
