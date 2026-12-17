# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 CUDA-graph-safe fused BF16 target scoring and sparse Philox chain verification."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load as load_cpp_extension

DFLASH_VERIFY_WORK_BYTES_PER_COL = 36864


def _try_load_prebuilt_ext(name: str):
    import importlib.machinery
    import importlib.util
    import os
    import sys

    ext_dir = os.environ.get("HYPERFLARE_PREBUILT_EXT_DIR", "").strip()
    if not ext_dir:
        return None
    d = Path(ext_dir)
    if not d.is_dir():
        return None
    for suffix in importlib.machinery.EXTENSION_SUFFIXES + [".so", ".py"]:
        cand = d / f"{name}{suffix}"
        if cand.is_file():
            spec = importlib.util.spec_from_file_location(name, str(cand))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
                return mod
    return None


@lru_cache(maxsize=1)
def _dflash_verify_ext():
    prebuilt = _try_load_prebuilt_ext("hyperflare_dflash_verify_cuda")
    if prebuilt is not None:
        return prebuilt
    src = Path(__file__).resolve().parents[1] / "csrc" / "dflash_verify_ops.cu"
    return load_cpp_extension(
        name="hyperflare_dflash_verify_cuda",
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


@torch.library.custom_op(
    "bonsai::sm87_dflash_verify_es",
    mutates_args=(
        "work_u8",
        "out_token_ids",
        "out_proposed_count",
        "out_accepted_drafts",
        "out_offered_drafts",
        "out_valid",
        "out_rng_increment",
        "out_survival",
    ),
)
def op_sm87_dflash_verify_es(
    logits_bw: torch.Tensor,
    draft_sup_ids: torch.Tensor,
    draft_sup_probs: torch.Tensor,
    drafts: torch.Tensor,
    draft_valid: torch.Tensor,
    histogram: torch.Tensor,
    params: torch.Tensor,
    top_k: torch.Tensor,
    gmask: torch.Tensor,
    gram_enabled: torch.Tensor,
    req_gen: torch.Tensor,
    req_status: torch.Tensor,
    req_seed_i64: torch.Tensor,
    rng_gen: torch.Tensor,
    rng_off: torch.Tensor,
    slots: torch.Tensor,
    generations: torch.Tensor,
    live_rows: torch.Tensor,
    token_limits: torch.Tensor,
    work_u8: torch.Tensor,
    out_token_ids: torch.Tensor,
    out_proposed_count: torch.Tensor,
    out_accepted_drafts: torch.Tensor,
    out_offered_drafts: torch.Tensor,
    out_valid: torch.Tensor,
    out_rng_increment: torch.Tensor,
    out_survival: torch.Tensor,
) -> None:
    _dflash_verify_ext().sm87_dflash_verify_es(
        logits_bw,
        draft_sup_ids,
        draft_sup_probs,
        drafts,
        draft_valid,
        histogram,
        params,
        top_k,
        gmask,
        gram_enabled,
        req_gen,
        req_status,
        req_seed_i64,
        rng_gen,
        rng_off,
        slots,
        generations,
        live_rows,
        token_limits,
        work_u8,
        out_token_ids,
        out_proposed_count,
        out_accepted_drafts,
        out_offered_drafts,
        out_valid,
        out_rng_increment,
        out_survival,
    )
