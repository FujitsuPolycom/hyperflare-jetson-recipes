# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the unified Inkling-2-Mini SM87 C1/C2 (512/2K/4K) export pipeline."""

from __future__ import annotations

import argparse
import importlib
from types import SimpleNamespace

import pytest

from ignition.parameters import ParameterContext

from hyperflare_jetson_recipes.components import (
    fa2_sm87,
    inkling2_sm87,
    pq2_q8_linear,
    ptq1_0_linear,
    ptq1_0_moe,
    vit_q2q4,
)
from hyperflare_jetson_recipes.recipes.inkling2_mini.config import (
    DraftConfig,
    Inkling2MiniConfig,
    LoopConfig,
    local_prefill_rows,
)
from hyperflare_jetson_recipes.recipes.inkling2_mini.pool import continuation_layout, draft_kv_layout
from hyperflare_jetson_recipes.recipes.inkling2_mini.recipe import RECIPE


def _resolve_cli(argv: list[str]):
    params = RECIPE.parameters
    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=params, defaults=params)
    parser = argparse.ArgumentParser(add_help=False)
    params.add_arguments(parser, ctx, include_multi_host=False)
    args = parser.parse_args(argv)
    return params.resolve(args, None, RECIPE.checkpoints[0].alias, ctx)


def _inkling_cfg() -> Inkling2MiniConfig:
    return Inkling2MiniConfig(
        name="Inkling-2-Mini",
        architecture="inkling2_loop_ptq1_fwht128",
        hidden=2304,
        intermediate=1152,
        layers=24,
        num_heads=24,
        num_kv_heads=8,
        head_dim=128,
        d_rel=16,
        rel_extent=1024,
        sliding_window=1024,
        local_layers=frozenset(i for i in range(24) if i % 6 != 5),
        num_experts=128,
        experts_per_token=8,
        route_scale=8.0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        final_logit_softcapping=30.0,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        log_scaling_alpha=0.1,
        log_scaling_n_floor=8192.0,
        residual_block=6,
        sconv_kernel_size=4,
        rms_norm_eps=1e-6,
        vocab_size=200192,
        valid_vocabulary=200058,
        eos_token_id=200006,
        context_length=262144,
        loop=LoopConfig(core_start=6, core_end=18, num_passes=3, gate_rank=64),
        expert_rotation="fwht_128",
        draft=DraftConfig(
            hidden=2304,
            intermediate=4608,
            num_layers=3,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
            local_layers=frozenset({0, 2}),
            sliding_window=1024,
            block_size=8,
            markov_rank=256,
            target_layers=(6, 24, 42, 48),
            rope_theta=1_000_000.0,
            rms_norm_eps=1e-6,
            max_position_embeddings=1048576,
        ),
    )


@pytest.mark.parametrize(
    ("chunk", "concurrency", "tailskip", "draft_tokens", "expected_local_rows", "expected_state_row_bytes"),
    [
        # 512-token prefill chunk C1/C2 profiles with Auto-TailSkip, vision, and ring_all draft KV.
        (512, 1, "auto", 5, 512, 108_422_400),
        (512, 2, "auto", 5, 512, 108_422_400),
        # 2048-token prefill chunk C1/C2 geometry (92,038,400 B/row; 184,076,800 B at C=1, 276,115,200 B at C=2).
        (2048, 1, "off", 3, 256, 92_038_400),
        (2048, 2, "off", 3, 256, 92_038_400),
        (2048, 2, "auto", 3, 256, 92_038_400),
        # 4096-token prefill chunk C1/C2 geometry (111,699,200 B/row; 223,398,400 B at C=1, 335,097,600 B at C=2).
        (4096, 1, "off", 3, 512, 111_699_200),
        (4096, 2, "off", 3, 512, 111_699_200),
        (4096, 2, "auto", 3, 512, 111_699_200),
    ],
)
def test_unified_c1_c2_export_profiles_preserve_vision_kv_and_speculation(
    chunk: int,
    concurrency: int,
    tailskip: str,
    draft_tokens: int,
    expected_local_rows: int,
    expected_state_row_bytes: int,
):
    cfg = _inkling_cfg()
    assert local_prefill_rows(chunk) == expected_local_rows
    assert cfg.ring_len(chunk) == 1024 + expected_local_rows

    dl = draft_kv_layout(cfg, prefill_chunk=chunk, dspark=True, draft_kv_mode="ring_all", draft_global_ring_len=2048)
    assert dl.ring_local_len == 1024
    assert dl.ring_global_len == max(2048, chunk)

    layout = continuation_layout(
        cfg, prefill_chunk=chunk, dspark=True, draft_kv_mode="ring_all", draft_global_ring_len=2048
    )
    assert layout.row_bytes == expected_state_row_bytes

    argv = [
        "--max-concurrency",
        str(concurrency),
        "--image-concurrency",
        "1",
        "--prefill-chunk-size",
        str(chunk),
        "--moe-weight-layout",
        "b4b_10",
        "--moe-b4-m2-imad",
        "100",
        "--offload-embed-disk",
        "--draft-kv-mode",
        "ring_all",
        "--draft-global-ring-len",
        "2048",
        "--tailskip",
        tailskip,
        "--mtp-draft-tokens",
        str(draft_tokens),
        "--speculative-token-capacity",
        "8",
        "--speculative-method",
        "dspark",
    ]
    resolved = _resolve_cli(argv)
    assert resolved.enable_vision is True
    assert resolved.vision.image_concurrency == 1
    assert resolved.offload_embed_disk is True
    assert resolved.draft_kv_mode == "ring_all"
    assert resolved.tailskip == tailskip
    assert resolved.speculation is not None
    assert resolved.speculation.adaptive is True
    assert resolved.speculation.draft_tokens == draft_tokens
    assert resolved.speculation.method == "dspark"

    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=resolved, defaults=RECIPE.parameters)
    costs = resolved.adjust_rank_costs(RECIPE.ranks[1], ctx)
    assert costs.page_bytes == 1_638_400
    assert costs.state_row_bytes == expected_state_row_bytes
    assert costs.image_state_row_bytes == costs.state_row_bytes


def test_unified_c1_c2_no_vision_export_still_resolves_for_2k_and_4k():
    for chunk in (512, 2048, 4096):
        resolved = _resolve_cli(
            [
                "--max-concurrency",
                "2",
                "--no-vision",
                "--prefill-chunk-size",
                str(chunk),
                "--moe-weight-layout",
                "b4b_10",
                "--offload-embed-disk",
                "--draft-kv-mode",
                "ring_all",
                "--tailskip",
                "auto",
            ]
        )
        assert resolved.enable_vision is False
        assert resolved.prefill_chunk == chunk
        assert resolved.tailskip == "auto"


_SM87_LOADERS = [
    (inkling2_sm87, "_inkling2_ext", "hyperflare_inkling2_sm87_cuda"),
    (ptq1_0_moe, "_ptq1_moe_ext", "hyperflare_ptq1_0_moe_cuda"),
    (pq2_q8_linear, "_pq2_q8_ext", "hyperflare_pq2_q8_cuda"),
    (ptq1_0_linear, "_ptq1_ext", "hyperflare_ptq1_0_cuda"),
    (fa2_sm87, "_fa2_sm87_ext", "hyperflare_fa2_sm87_cuda"),
    (vit_q2q4, "_vit_q2q4_ext", "hyperflare_vit_q2q4_cuda"),
]


@pytest.mark.parametrize(("module", "loader_name", "ext_name"), _SM87_LOADERS)
def test_sm87_cuda_loaders_prefer_prebuilt_module_and_guard_aarch64_atomics(
    monkeypatch, module, loader_name: str, ext_name: str
):
    loader = getattr(module, loader_name)
    loader.cache_clear()
    try:
        # 1. Pre-built module on sys.path loads directly without invoking load_cpp_extension.
        sentinel = SimpleNamespace(name=ext_name)
        real_import = importlib.import_module

        def fake_import_found(name: str, package=None):
            if name == ext_name:
                return sentinel
            return real_import(name, package)

        def fail_jit(*args, **kwargs):
            raise AssertionError("load_cpp_extension must not run when prebuilt module is importable")

        monkeypatch.setattr(module.importlib, "import_module", fake_import_found)
        monkeypatch.setattr(module, "load_cpp_extension", fail_jit)
        assert loader() is sentinel
        loader.cache_clear()

        # 2. JIT fallback adds -Xcompiler=-mno-outline-atomics strictly on/for aarch64.
        def fake_import_missing(name: str, package=None):
            if name == ext_name:
                raise ImportError(name)
            return real_import(name, package)

        monkeypatch.setattr(module.importlib, "import_module", fake_import_missing)
        captured: dict[str, list[str]] = {}

        def fake_jit(*, name, sources, extra_cuda_cflags, **kwargs):
            captured["cflags"] = list(extra_cuda_cflags)
            return SimpleNamespace(name=name, cflags=captured["cflags"])

        monkeypatch.setattr(module, "load_cpp_extension", fake_jit)
        for arch, cxx, expect_flag in [
            ("x86_64", "g++", False),
            ("aarch64", "g++", True),
            ("x86_64", "aarch64-linux-gnu-g++", True),
        ]:
            loader.cache_clear()
            monkeypatch.setattr(module.platform, "machine", lambda a=arch: a)
            monkeypatch.setenv("CXX", cxx)
            loader()
            assert ("-Xcompiler=-mno-outline-atomics" in captured["cflags"]) is expect_flag
    finally:
        loader.cache_clear()


def test_tailskip_help_uses_plain_capability_prose():
    params = RECIPE.parameters
    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=params, defaults=params)
    parser = argparse.ArgumentParser(add_help=True)
    params.add_arguments(parser, ctx, include_multi_host=False)
    help_text = parser.format_help()
    assert "flare-local-inference" not in help_text
    assert "negative economic-cut proposal_confidence sentinels" in help_text
