# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ternary Bonsai 2 4B & 9B (PTQ1_0 / PQ2_0 + Q2/Q4 GPTQ ViT + Q4_0 DFlash2) recipe declaration for Jetson SM87."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.parameters import RecipeParameters, SpeculationParameters, VisionParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

PAGE_TOKENS = 128


@dataclass(frozen=True)
class TernaryBonsai9BParameters(RecipeParameters):
    """Preparation parameters for Ternary Bonsai 2 4B & 9B on Jetson SM87."""

# Image feature slot (9B): 512 BF16 vectors (2,048 patches / 4 merge) at width 4,096 = 4 MiB.
VISION_SLOT_BYTES = 512 * 4_096 * 2
# Image feature slot (4B): 512 BF16 vectors at width 2,560 = 2.5 MiB.
VISION_SLOT_BYTES_4B = 512 * 2_560 * 2
# Float32 patch upload (2048 * 1536 * 4) + interpolation/position metadata (~12.1 MiB).
VISION_INPUT_BYTES = 12_714_048
# 9B Q2_K16 / Q4_A64 GPTQ mmproj weights (~179 MiB).
VISION_TOWER_BYTES = 188_000_000
VISION_BYTES = VISION_TOWER_BYTES + VISION_INPUT_BYTES
# 4B Q2_K16 / Q4_A64 GPTQ mmproj weights (~128.2 MiB).
VISION_TOWER_BYTES_4B = 136_000_000
VISION_BYTES_4B = VISION_TOWER_BYTES_4B + VISION_INPUT_BYTES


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
    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Ternary Bonsai 2 Jetson preparation supports one local GPU")
    from .bootstrap import PreparationConfig, prepare as prepare_model

    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    arch = plan.checkpoint.architecture
    prefer_quant = "ptq1" if arch == "qwen35_ptq1" else ("pq2" if arch == "qwen35_pq2" else None)
    config = PreparationConfig(**kwargs, prefer_quant=prefer_quant)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="ternary_bonsai_9b",
    served_model_name="Ternary-Bonsai-2-9B",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=1.0,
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
            alias="ternary-bonsai-2-9b",
            repository="prism-ml/Ternary-Bonsai-2-9B-gguf",
            revision="main",
            architecture="qwen35_pq2",
            stored_bytes=2_417_000_000,
            device_bytes=2_500_000_000,
            draft_bytes=870_000_000,
            expansion_bytes=256_000_000,
        ),
        Checkpoint(
            alias="ternary-bonsai-2-4b",
            repository="prism-ml/Ternary-Bonsai-2-4B-gguf",
            revision="50ebba61be85e5be07e8083db468ace0fc1bac43",
            architecture="qwen35_ptq1",
            served_model_name="Ternary-Bonsai-2-4B",
            stored_bytes=3_200_397_312,
            device_bytes=1_390_000_000,
            draft_bytes=460_000_000,
            expansion_bytes=16_000_000,
            ranks=MappingProxyType({
                1: RankCosts(
                    29_218_048,
                    2_867_200,
                    384 << 20,
                    vision_bytes=VISION_BYTES_4B,
                    vision_slot_bytes=VISION_SLOT_BYTES_4B,
                    image_state_row_bytes=29_218_304,
                ),
            }),
            plain_ranks=MappingProxyType({
                1: RankCosts(
                    27_989_248,
                    1_638_400,
                    384 << 20,
                    vision_bytes=VISION_BYTES_4B,
                    vision_slot_bytes=VISION_SLOT_BYTES_4B,
                    image_state_row_bytes=27_989_504,
                ),
            }),
        ),
    ),
    context=262144,
    page_tokens=PAGE_TOKENS,
    parameters=TernaryBonsai9BParameters(
        max_concurrency=1,
        max_concurrency_limit=8,
        prefill_chunk=256,
        speculation=SpeculationParameters(
            draft_tokens=15,
            max_draft_tokens=15,
            token_capacity=16,
            mtp_only=True,
            method="dflash2",
            supported_methods=("dflash2",),
        ),
        vision=VisionParameters(separable_encoder=True, image_concurrency=1),
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    max_images=2,
    image_bytes=32 << 20,
    # 24 GDN layers * (3*8192*2 + 32*128*128*2) + partial K4V8 trunk (1.56 MiB) + draft (1.17 MiB) KV ~= 27.9 MiB/row;
    # 8 GQA trunk (1.5625 MiB) + 6 GQA draft (1.171875 MiB) = 2.734 MiB/page (1.5625 MiB plain).
    ranks=MappingProxyType({
        1: RankCosts(
            29_229_568,
            2_867_200,
            512 << 20,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=29_229_824,
        ),
    }),
    plain_ranks=MappingProxyType({
        1: RankCosts(
            28_000_768,
            1_638_400,
            512 << 20,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=28_001_024,
        ),
    }),
)
