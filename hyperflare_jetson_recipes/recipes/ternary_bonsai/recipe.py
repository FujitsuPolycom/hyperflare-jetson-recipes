# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ternary Bonsai 2.5 27B (Qwen3.8-27B PTQ1_0 GGUF) recipe declaration."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.parameters import RecipeParameters, SpeculationParameters, VisionParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

PAGE_TOKENS = 128
FEATURES = 512
PATCHES = 2048
MAX_IMAGES = 2


@dataclass(frozen=True)
class TernaryBonsaiParameters(RecipeParameters):
    """Preparation parameters for Ternary Bonsai 2.5 27B on Jetson SM87."""

# Image feature slot: 512 BF16 vectors (2,048 patches / 4 merge) at width 5,120 = 5 MiB.
VISION_SLOT_BYTES = FEATURES * 5_120 * 2
# Float32 patch upload (2048 * 1536 * 4) + interpolation/position metadata (~12.13 MiB).
VISION_INPUT_BYTES = PATCHES * (1536 * 4 + 4 * 8 + 4 * 4 + 2 * 8) + 64
# Minimal GPTQ Q4_A64 (blocks 0..4, 26) + Q2_K16 (blocks 5..25 + merger) mmproj weights (~180.6 MiB).
VISION_TOWER_BYTES = 190_000_000
VISION_BYTES = VISION_TOWER_BYTES + VISION_INPUT_BYTES


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False, core_storage=None, ranks=None):
    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Ternary Bonsai Jetson preparation supports one local GPU")
    from .bootstrap import PreparationConfig, prepare as prepare_model

    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="ternary_bonsai",
    served_model_name="Ternary-Bonsai-2.5-27B",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        ranges={
            "temperature": SamplingRange(0.7, 1.0),
            "top_p": SamplingRange(0.8, 0.95),
            "presence_penalty": SamplingRange(0.0, 2.0),
        },
    ),
    checkpoints=(
        Checkpoint(
            alias="ternary-bonsai-2.5-27b",
            repository="prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
            revision="main",
            architecture="qwen35",
            stored_bytes=6_233_000_000,
            device_bytes=6_400_000_000,
            draft_bytes=245_000_000,
            expansion_bytes=256_000_000,
        ),
    ),
    context=262144,
    page_tokens=PAGE_TOKENS,
    parameters=TernaryBonsaiParameters(
        max_concurrency=1,
        max_concurrency_limit=8,
        prefill_chunk=256,
        speculation=SpeculationParameters(draft_tokens=4, max_draft_tokens=7, token_capacity=16, mtp_only=True),
        vision=VisionParameters(separable_encoder=True, image_concurrency=1),
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    max_images=MAX_IMAGES,
    image_bytes=16 << 20,
    # 48 GDN layers * (3*10240*2 + 48*128*128*2) + partial K4V8 KV ~= 78.3 MiB/state row;
    # 16 GQA (+1 draft) layers * 128*4*(128+16+256) = 3.32 MiB/page (3.125 MiB plain).
    ranks=MappingProxyType({
        1: RankCosts(
            82_143_488,
            3_481_600,
            2 << 30,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=82_144_000,
        ),
    }),
    plain_ranks=MappingProxyType({
        1: RankCosts(
            81_733_888,
            3_276_800,
            2 << 30,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=81_734_400,
        ),
    }),
)
