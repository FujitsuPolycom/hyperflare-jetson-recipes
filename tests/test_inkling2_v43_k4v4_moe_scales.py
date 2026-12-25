# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests and SM87 CUDA parity tests for Inkling-2-Mini K4V4 KV and affine MoE scales."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

from google.protobuf.json_format import ParseDict
import numpy as np
import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, fit as plan_fit
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as wire
from ignition.preparation.rebuild_manifest import declare_weights, declared_views

from hyperflare_jetson_recipes.components.disk_embed import q4_0_embed_row_bytes
from hyperflare_jetson_recipes.components.ptq1_0_moe import (
    PTQ1MoE,
    SCALE_MODE_FP16,
    SCALE_MODE_U4_AFFINE,
    SCALE_MODE_U8_AFFINE,
    op_repack_b4_w13_quant_scales_into,
    op_repack_b4_w2_quant_scales_into,
    quantize_pack_b4b10_scales,
)
from hyperflare_jetson_recipes.recipes.inkling2_mini import contract as inkling2_contract
from hyperflare_jetson_recipes.recipes.inkling2_mini.config import (
    DraftConfig,
    Inkling2MiniConfig,
    LoopConfig,
    PAGE_TOKENS,
)
from hyperflare_jetson_recipes.recipes.inkling2_mini.pool import (
    ContinuationPool,
    continuation_layout,
    draft_kv_layout,
    k4v4_layer_bytes,
    page_bytes,
    page_specs,
    trunk_kv_layer_bytes,
)
from hyperflare_jetson_recipes.recipes.inkling2_mini.recipe import RECIPE
from hyperflare_jetson_recipes.recipes.inkling2_mini.weights import (
    GateControllerWeights,
    Inkling2MiniLayerWeights,
    Inkling2MiniWeights,
    LayerControllers,
    Q4Weight,
)


def _make_cfg(*, with_draft: bool = True) -> Inkling2MiniConfig:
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
        draft=(
            DraftConfig(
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
                rope_theta=1000000.0,
                rms_norm_eps=1e-6,
                max_position_embeddings=1048576,
            )
            if with_draft
            else None
        ),
    )


def _resolve_cli(argv: list[str]):
    params = RECIPE.parameters
    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=params, defaults=params)
    parser = argparse.ArgumentParser(add_help=False)
    params.add_arguments(parser, ctx, include_multi_host=False)
    args = parser.parse_args(argv)
    return params.resolve(args, None, RECIPE.checkpoints[0].alias, ctx)


def _assert_selene_plan_invariants(contract_dict: dict, pool) -> wire.ModelContract:
    parsed = ParseDict(contract_dict, wire.ModelContract())
    assert parsed.cache.HasField("codec_layout")
    layout = parsed.cache.codec_layout
    assert layout.revision == 1
    expected_planes = {
        region.storage.buffer: region.storage.nbytes
        for region in parsed.cache.regions
        if region.kind != wire.CONTINUATION_STATE
    }
    by_buffer: dict[str, list] = {}
    for field in layout.fields:
        by_buffer.setdefault(field.buffer, []).append(field)
    assert set(by_buffer) == {"state_pool", *expected_planes}
    for buf_name, fields in by_buffer.items():
        unit_bytes = pool.layout.row_bytes if buf_name == "state_pool" else expected_planes[buf_name]
        prev_end = 0
        for field in fields:
            enc = c.CodecEncoding(field.encoding)
            assert field.length > 0
            assert field.offset >= prev_end
            if buf_name != "state_pool":
                assert field.offset == prev_end
            assert field.offset + field.length <= unit_bytes
            assert field.length % enc.block_bytes == 0
            assert field.offset % enc.offset_alignment == 0
            prev_end = field.offset + field.length
        if buf_name != "state_pool":
            assert prev_end == unit_bytes
        else:
            covered = [(f.offset, f.offset + f.length) for f in fields]
            idx = 0
            for region in sorted(pool.layout.regions, key=lambda item: item.offset):
                cursor = region.offset
                end = region.offset + region.nbytes
                while idx < len(covered) and covered[idx][0] == cursor and covered[idx][1] <= end:
                    cursor = covered[idx][1]
                    idx += 1
                assert cursor == end, f"uncovered bytes in state_pool region {region.name}: {cursor} != {end}"
            assert idx == len(covered)
    return parsed


def test_k4v4_geometry_page_bytes_and_k4v8_regression():
    cfg = _make_cfg(with_draft=True)

    # Per-layer global page footprint: 128 tokens * 8 kv_heads * (64 K4 + 8 KSF + 64 V4 + 8 VSF) = 147,456 B.
    assert k4v4_layer_bytes(PAGE_TOKENS, 8, 128) == 147_456
    assert 147_456 % 4096 == 0
    assert trunk_kv_layer_bytes(PAGE_TOKENS, 8, 128, kv_mode="k4v8") == 204_800
    assert trunk_kv_layer_bytes(PAGE_TOKENS, 8, 128, kv_mode="k4v4") == 147_456
    with pytest.raises(ValueError, match="Unsupported kv_mode"):
        trunk_kv_layer_bytes(PAGE_TOKENS, 8, 128, kv_mode="fp8")

    # Plain trunk page: 8 * 147,456 = 1,179,648 B (1.125 MiB/page vs 1.5625 MiB/page, -28.0%).
    assert page_bytes(cfg, kv_mode="k4v4", dspark=False) == 1_179_648
    assert page_bytes(cfg, kv_mode="k4v8", dspark=False) == 1_638_400

    # DSpark draft layers stay on K4V8 (204,800 B/layer) so fa2_sm87 is untouched.
    assert page_bytes(cfg, kv_mode="k4v4", dspark=True, draft_kv_mode="paged") == 1_179_648 + 3 * 204_800
    assert page_bytes(cfg, kv_mode="k4v4", dspark=True, draft_kv_mode="swa_ring") == 1_179_648 + 1 * 204_800
    assert page_bytes(cfg, kv_mode="k4v4", dspark=True, draft_kv_mode="ring_all") == 1_179_648

    # K4V8 byte-identical regression check.
    assert page_bytes(cfg, kv_mode="k4v8", dspark=True, draft_kv_mode="paged") == 2_252_800
    assert page_bytes(cfg, kv_mode="k4v8", dspark=True, draft_kv_mode="swa_ring") == 1_843_200
    assert page_bytes(cfg, kv_mode="k4v8", dspark=True, draft_kv_mode="ring_all") == 1_638_400

    # Group-16 symmetric INT4 reference round-trip (zeros and signed values).
    z_q4, z_sf, z_deq = _ref_k4v4_quant_dequant(torch.zeros((2, 128), dtype=torch.float32))
    assert int(z_sf.max().item()) == 0 and float(z_deq.abs().max().item()) == 0.0
    sample = torch.linspace(-1.5, 1.5, 128, dtype=torch.float32).unsqueeze(0)
    _, _, s_deq = _ref_k4v4_quant_dequant(sample)
    assert float((s_deq - sample).norm().item() / sample.norm().item()) < 0.09


def test_k4v4_continuation_layout_and_pool_plane_views():
    cfg = _make_cfg(with_draft=True)

    for chunk in (128, 512, 1024, 2048, 4096):
        ring_len = cfg.ring_len(chunk)
        for dspark in (False, True):
            modes = ("paged", "swa_ring", "ring_all") if dspark else ("paged",)
            for dmode in modes:
                l_v8 = continuation_layout(
                    cfg, kv_mode="k4v8", prefill_chunk=chunk, dspark=dspark, draft_kv_mode=dmode
                )
                l_v4 = continuation_layout(
                    cfg, kv_mode="k4v4", prefill_chunk=chunk, dspark=dspark, draft_kv_mode=dmode
                )
                # 40 local rings * ring_len * (1152 - 1600) + 8 partial global pages * 128 * (1152 - 1600).
                expected_delta = (40 * ring_len + 8 * PAGE_TOKENS) * (1152 - 1600)
                assert l_v4.row_bytes - l_v8.row_bytes == expected_delta

    # Verify ContinuationPool plane slicing & mode guards on CPU across all 48 visits.
    pool_v4 = ContinuationPool.for_model(
        cfg, 2, 3, torch.device("cpu"), kv_mode="k4v4", prefill_chunk=2048, dspark=True, draft_kv_mode="ring_all"
    )
    assert pool_v4.kv_mode == "k4v4"
    with pytest.raises(ValueError, match="kv_caches requires kv_mode='k4v8'"):
        pool_v4.kv_caches(0)

    for visit, (phys, _) in enumerate(cfg.visits):
        k4, ksf, v4, vsf, rlen = pool_v4.kv_caches_k4v4(visit)
        if cfg.is_local(phys):
            assert rlen == 1280
            assert k4.shape == (2, 1280, 8, 64)
            assert ksf.shape == (2, 1280, 8, 8)
            assert v4.shape == (2, 1280, 8, 64)
            assert vsf.shape == (2, 1280, 8, 8)
        else:
            assert rlen == 0
            assert k4.shape == (3, 128, 8, 64)
            assert ksf.shape == (3, 128, 8, 8)
            assert v4.shape == (3, 128, 8, 64)
            assert vsf.shape == (3, 128, 8, 8)
        # Ensure planes do not alias each other by writing distinct markers into slot 0.
        k4[0].fill_(0x11)
        ksf[0].fill_(0x22)
        v4[0].fill_(0x33)
        vsf[0].fill_(0x44)
        assert int(k4[0].min().item()) == 0x11 and int(k4[0].max().item()) == 0x11
        assert int(ksf[0].min().item()) == 0x22 and int(ksf[0].max().item()) == 0x22
        assert int(v4[0].min().item()) == 0x33 and int(v4[0].max().item()) == 0x33
        assert int(vsf[0].min().item()) == 0x44 and int(vsf[0].max().item()) == 0x44

    pool_v8 = ContinuationPool.for_model(cfg, 2, 2, torch.device("cpu"), kv_mode="k4v8", prefill_chunk=128)
    with pytest.raises(ValueError, match="kv_caches_k4v4 requires kv_mode='k4v4'"):
        pool_v8.kv_caches_k4v4(0)


def test_k4v4_codec_layout_selene_invariants_and_dspark_k4v8_preservation():
    E = c.CodecEncoding
    cfg = _make_cfg(with_draft=True)

    for chunk in (128, 512, 2048, 4096):
        ring_len = cfg.ring_len(chunk)
        local_q4 = ring_len * 8 * 64
        local_sf = ring_len * 8 * 8
        for dspark in (False, True):
            modes = ("paged", "swa_ring", "ring_all") if dspark else ("paged",)
            for dmode in modes:
                dl = draft_kv_layout(cfg, prefill_chunk=chunk, dspark=dspark, draft_kv_mode=dmode)
                layout = continuation_layout(
                    cfg, kv_mode="k4v4", prefill_chunk=chunk, dspark=dspark, draft_kv_mode=dmode
                )
                pages = {
                    name: torch.zeros((2, *shape), dtype=torch.uint8)
                    for name, shape in page_specs(
                        cfg, kv_mode="k4v4", dspark=dspark, draft_kv_mode=dmode, prefill_chunk=chunk
                    )
                }
                pool = SimpleNamespace(
                    layout=layout, pages=pages, config=cfg, ring_len=ring_len, kv_mode="k4v4", draft_kv=dl
                )
                pool.codec_layout = lambda regions, buffers, _p=pool: ContinuationPool.codec_layout(
                    _p, regions, buffers
                )
                buffers: dict[str, torch.Tensor] = {}
                parsed = _assert_selene_plan_invariants(
                    inkling2_contract.prepare({}, buffers, pool, vocabulary=cfg.valid_vocabulary, drafting=dspark),
                    pool,
                )
                by_key = {(f.buffer, f.offset): (f.length, f.encoding) for f in parsed.cache.codec_layout.fields}

                # Trunk local_kv layer 0: 4 CodecEncoding.BYTES planes (K4, KSF, V4, VSF).
                loff = layout.region("local_kv").offset
                assert by_key[("state_pool", loff)] == (local_q4, E.BYTES)
                assert by_key[("state_pool", loff + local_q4)] == (local_sf, E.BYTES)
                assert by_key[("state_pool", loff + local_q4 + local_sf)] == (local_q4, E.BYTES)
                assert by_key[("state_pool", loff + 2 * local_q4 + local_sf)] == (local_sf, E.BYTES)

                # Trunk cache.global_kv layer 0: 65,536 + 8,192 + 65,536 + 8,192 = 147,456 B, all BYTES.
                assert by_key[("cache.global_kv", 0)] == (65_536, E.BYTES)
                assert by_key[("cache.global_kv", 65_536)] == (8_192, E.BYTES)
                assert by_key[("cache.global_kv", 73_728)] == (65_536, E.BYTES)
                assert by_key[("cache.global_kv", 139_264)] == (8_192, E.BYTES)
                assert by_key[("cache.global_kv", 147_456)] == (65_536, E.BYTES)

                # DSpark draft KV stays K4V8 (FP8_PAGE_512 on V plane).
                if dspark and dmode in ("paged", "swa_ring"):
                    assert by_key[("cache.draft_kv", 0)] == (65_536, E.BYTES)
                    assert by_key[("cache.draft_kv", 65_536)] == (8_192, E.BYTES)
                    assert by_key[("cache.draft_kv", 73_728)] == (131_072, E.FP8_PAGE_512)


def test_parameters_adjust_rank_costs_weights_bytes_and_orin_planner():
    cfg = _make_cfg(with_draft=True)

    # Default CLI preserves v42 defaults 100%.
    default = _resolve_cli([])
    assert default.kv_mode == "k4v8"
    assert default.moe_weight_layout is None

    for valid_kv in ("k4v8", "k4v4"):
        assert _resolve_cli(["--kv-mode", valid_kv]).kv_mode == valid_kv
    with pytest.raises(UsageError, match="--kv-mode"):
        _resolve_cli(["--kv-mode", "k8v8"])

    for valid_moe in ("b0", "b4b_10", "b4b_10_u8s", "b4b_10_u4s"):
        assert _resolve_cli(["--moe-weight-layout", valid_moe]).moe_weight_layout == valid_moe
    with pytest.raises(UsageError, match="--moe-weight-layout"):
        _resolve_cli(["--moe-weight-layout", "b4b_10_u2s"])

    # Exact byte match between adjust_rank_costs and continuation_layout / page_bytes across all modes.
    for kv_mode in ("k4v8", "k4v4"):
        for chunk in (128, 512, 2048, 4096):
            for mtp_toks in (0, 7):
                dspark = mtp_toks > 0
                dmodes = ("paged", "swa_ring", "ring_all") if dspark else ("paged",)
                base_costs = RECIPE.ranks[1] if dspark else RECIPE.plain_ranks[1]
                for dmode in dmodes:
                    argv = [
                        "--kv-mode",
                        kv_mode,
                        "--prefill-chunk-size",
                        str(chunk),
                        *(["--mtp-draft-tokens", str(mtp_toks), "--draft-kv-mode", dmode] if dspark else ["--no-mtp"]),
                    ]
                    resolved = _resolve_cli(argv)
                    ctx = ParameterContext(
                        recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=resolved, defaults=RECIPE.parameters
                    )
                    adj = resolved.adjust_rank_costs(base_costs, ctx)
                    exp_layout = continuation_layout(
                        cfg, kv_mode=kv_mode, prefill_chunk=chunk, dspark=dspark, draft_kv_mode=dmode
                    )
                    exp_page = page_bytes(
                        cfg, kv_mode=kv_mode, prefill_chunk=chunk, dspark=dspark, draft_kv_mode=dmode
                    )
                    assert adj.state_row_bytes == exp_layout.row_bytes
                    assert adj.image_state_row_bytes == exp_layout.row_bytes
                    assert adj.page_bytes == exp_page

    # Exact adjust_weights_bytes accounting (including +49,152 B float2[128] affine headers across 24 layers).
    base_w = RECIPE.checkpoints[0].device_bytes
    for layout_name, expected_sub in (
        ("b4b_10", 0),
        ("b4b_10_u8s", 191_102_976 - 49_152),
        ("b4b_10_u4s", 286_654_464 - 49_152),
    ):
        res = _resolve_cli(["--moe-weight-layout", layout_name])
        ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=res, defaults=RECIPE.parameters)
        assert res.adjust_weights_bytes(base_w, ctx) == base_w - expected_sub

    # Combined --offload-embed-disk + --moe-weight-layout b4b_10_u4s stacks additively.
    qs_b, sc_b = q4_0_embed_row_bytes(2304)
    embed_sub = 200_058 * (qs_b + sc_b)
    res_combo = _resolve_cli(["--offload-embed-disk", "--moe-weight-layout", "b4b_10_u4s"])
    ctx_combo = ParameterContext(
        recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=res_combo, defaults=RECIPE.parameters
    )
    assert res_combo.adjust_weights_bytes(base_w, ctx_combo) == base_w - embed_sub - (286_654_464 - 49_152)

    # Verify Ignition 8 GB Orin Nano memory planner produces strictly increasing KV pages across v42 -> v43 levers.
    ckpt = RECIPE.checkpoints[0]
    orin_8gb = (
        Gpu(
            index=0,
            name="Orin",
            uuid="GPU-00000000-0000-0000-0000-000000000087",
            total_bytes=8_326_324_224,
            free_bytes=7_850_000_000,
            capability=(8, 7),
            integrated=True,
        ),
    )
    base_flags = ["--no-vision", "--offload-embed-disk", "--embed-gpu-cache-slots", "16384", "--draft-kv-mode", "ring_all"]
    p_v42 = plan_fit(
        RECIPE, ckpt, orin_8gb, parameters=_resolve_cli([*base_flags, "--kv-mode", "k4v8", "--moe-weight-layout", "b4b_10"])
    )
    p_k4v4 = plan_fit(
        RECIPE, ckpt, orin_8gb, parameters=_resolve_cli([*base_flags, "--kv-mode", "k4v4", "--moe-weight-layout", "b4b_10"])
    )
    p_u8s = plan_fit(
        RECIPE, ckpt, orin_8gb, parameters=_resolve_cli([*base_flags, "--kv-mode", "k4v4", "--moe-weight-layout", "b4b_10_u8s"])
    )
    p_u4s = plan_fit(
        RECIPE, ckpt, orin_8gb, parameters=_resolve_cli([*base_flags, "--kv-mode", "k4v4", "--moe-weight-layout", "b4b_10_u4s"])
    )
    assert p_v42.pages < p_k4v4.pages < p_u8s.pages < p_u4s.pages


def test_moe_scale_quantization_reference_math_and_weight_containers():
    # Simulate realistic 128-expert Inkling-2-Mini scale bank [E=128, G=2048] matching Step 1 audit quantiles + 0.0827 outlier tail.
    num_e = 128
    rng = np.random.default_rng(20261224)
    s_bulk = rng.normal(loc=0.0251, scale=0.0022, size=(num_e, 2048)).clip(0.0185, 0.0360)
    s_bulk[0, 0] = 0.0827
    s_bulk[3, 17] = 0.0784
    s_fp16 = s_bulk.astype(np.float16)
    s_f32 = s_fp16.astype(np.float32)

    # 1) u8s exact [min, max] affine quantization + 2-byte int16 packing (low byte = d0, high byte = d1).
    s_min = s_f32.min(axis=1, keepdims=True)
    s_max = s_f32.max(axis=1, keepdims=True)
    u8_step = ((s_max - s_min) / 255.0).astype(np.float32)
    q_u8 = np.clip(np.rint((s_f32 - s_min) / np.maximum(u8_step, 1e-30)), 0, 255).astype(np.uint16)
    packed_i16 = (q_u8[:, 0::2] | (q_u8[:, 1::2] << 8)).view(np.int16)
    unpacked_lo = (packed_i16.view(np.uint16) & 0xFF).astype(np.float32)
    unpacked_hi = (packed_i16.view(np.uint16) >> 8).astype(np.float32)
    s_hat_u8 = np.empty_like(s_f32)
    s_hat_u8[:, 0::2] = unpacked_lo * u8_step + s_min
    s_hat_u8[:, 1::2] = unpacked_hi * u8_step + s_min
    u8_rel_rms = float(np.sqrt(np.mean(((s_hat_u8 - s_f32) / s_f32) ** 2)))
    assert u8_rel_rms < 0.0010

    # 2) u4s outlier-guarded (15%) L2-OLS vs raw min..max + 1-byte uint8 nibble packing.
    u4_mm_step = ((s_max - s_min) / 15.0).astype(np.float32)
    q_mm = np.clip(np.rint((s_f32 - s_min) / np.maximum(u4_mm_step, 1e-30)), 0, 15).astype(np.float32)
    sh_mm = q_mm * u4_mm_step + s_min
    mm_l2 = float(np.sum((sh_mm.astype(np.float64) - s_f32.astype(np.float64)) ** 2))
    mm_rel_rms = float(np.sqrt(np.mean(((sh_mm - s_f32) / s_f32) ** 2)))

    s64 = s_f32.astype(np.float64)
    lo_cap = s64.min(axis=1) * 1.15
    hi_floor = s64.max(axis=1) * 0.85
    s_mean = s64.mean(axis=1)
    best_err = np.full(num_e, np.inf, dtype=np.float64)
    best_b = s_min[:, 0].copy()
    best_st = u4_mm_step[:, 0].copy()
    for a_lo, a_hi in ((0.0, 1.0), (0.02, 0.96), (0.05, 0.92), (0.08, 0.88), (0.10, 0.85), (0.0, 0.90), (0.0, 0.85)):
        base = np.minimum(s64.min(axis=1) + a_lo * (s64.max(axis=1) - s64.min(axis=1)), lo_cap)
        hi = np.maximum(s64.min(axis=1) + a_hi * (s64.max(axis=1) - s64.min(axis=1)), hi_floor)
        step = np.maximum((hi - base) / 15.0, 0.0)
        for _ in range(8):
            b32, st32 = base.astype(np.float32)[:, None], step.astype(np.float32)[:, None]
            q = np.clip(np.rint((s_f32 - b32) / np.maximum(st32, 1e-30)), 0.0, 15.0).astype(np.float32)
            sh = (q * st32 + b32).astype(np.float64)
            err = np.sum((sh - s64) ** 2, axis=1)
            imp = err < best_err
            best_err[imp] = err[imp]
            best_b[imp] = base[imp].astype(np.float32)
            best_st[imp] = step[imp].astype(np.float32)
            q64 = q.astype(np.float64)
            qm = q64.mean(axis=1)
            dq = q64 - qm[:, None]
            vq = (dq * dq).mean(axis=1)
            cqs = (dq * (s64 - s_mean[:, None])).mean(axis=1)
            nst = np.where(vq > 1e-12, np.maximum(cqs / np.maximum(vq, 1e-30), 0.0), 0.0)
            nb = np.clip(s_mean - nst * qm, s64.min(axis=1), lo_cap)
            nhi = np.maximum(nb + 15.0 * nst, hi_floor)
            base, step = nb, np.maximum((nhi - nb) / 15.0, 0.0)

    q_u4 = np.clip(np.rint((s_f32 - best_b[:, None]) / np.maximum(best_st[:, None], 1e-30)), 0, 15).astype(np.uint8)
    packed_u8 = q_u4[:, 0::2] | (q_u4[:, 1::2] << 4)
    s_hat_u4 = np.empty_like(s_f32)
    s_hat_u4[:, 0::2] = (packed_u8 & 0xF).astype(np.float32) * best_st[:, None] + best_b[:, None]
    s_hat_u4[:, 1::2] = (packed_u8 >> 4).astype(np.float32) * best_st[:, None] + best_b[:, None]
    opt_l2 = float(np.sum((s_hat_u4.astype(np.float64) - s64) ** 2))
    opt_rel_rms = float(np.sqrt(np.mean(((s_hat_u4 - s_f32) / s_f32) ** 2)))
    opt_max_rel = float(np.max(np.abs(s_hat_u4 - s_f32) / s_f32))
    assert opt_l2 < mm_l2
    assert opt_rel_rms < 0.85 * mm_rel_rms
    assert opt_rel_rms < 0.0108
    assert opt_max_rel <= 0.1501

    # 3) PTQ1MoE scale_mode auto-detection & validation on CPU tensors.
    q26_13 = torch.zeros((4, 2, 2, 1664), dtype=torch.uint8)
    q26_2 = torch.zeros((4, 2, 2, 1664), dtype=torch.uint8)
    aff = torch.zeros((4, 2), dtype=torch.float32)
    assert PTQ1MoE(
        hidden_size=256, intermediate_size=256,
        w13_q26=q26_13, w13_scales=torch.zeros((4, 2, 2, 32), dtype=torch.int32),
        w2_q26=q26_2, w2_scales=torch.zeros((4, 2, 2, 32), dtype=torch.int32),
    ).scale_mode == SCALE_MODE_FP16
    assert PTQ1MoE(
        hidden_size=256, intermediate_size=256,
        w13_q26=q26_13, w13_scales=torch.zeros((4, 2, 2, 32), dtype=torch.int16),
        w2_q26=q26_2, w2_scales=torch.zeros((4, 2, 2, 32), dtype=torch.int16),
        w13_scale_affine=aff, w2_scale_affine=aff,
    ).scale_mode == SCALE_MODE_U8_AFFINE
    assert PTQ1MoE(
        hidden_size=256, intermediate_size=256,
        w13_q26=q26_13, w13_scales=torch.zeros((4, 2, 2, 32), dtype=torch.uint8),
        w2_q26=q26_2, w2_scales=torch.zeros((4, 2, 2, 32), dtype=torch.uint8),
        w13_scale_affine=aff, w2_scale_affine=aff,
    ).scale_mode == SCALE_MODE_U4_AFFINE
    with pytest.raises(ValueError, match="both be set or both be None"):
        PTQ1MoE(
            hidden_size=256, intermediate_size=256,
            w13_q26=q26_13, w13_scales=torch.zeros((4, 2, 2, 32), dtype=torch.int16),
            w2_q26=q26_2, w2_scales=torch.zeros((4, 2, 2, 32), dtype=torch.int16),
            w13_scale_affine=aff, w2_scale_affine=None,
        )

    # 4) Verify Inkling2MiniLayerWeights @weight_container & allocated_bytes include w13/w2_scale_affine.
    cfg = _make_cfg(with_draft=False)
    q4_stub = Q4Weight("stub", torch.zeros((4,), dtype=torch.int32), torch.zeros((1,), dtype=torch.float16), 32, 32)
    z = torch.zeros((4,), dtype=torch.float32)
    zb = torch.zeros((4, 4), dtype=torch.bfloat16)
    g_stub = GateControllerWeights(zb, zb)
    lw = Inkling2MiniLayerWeights(
        index=0, is_local=True, attn_query=None, mlp_query=z, input_norms=(z,), mlp_norm=z,
        wq_gate=q4_stub, wk_dv=q4_stub, wv_dv=q4_stub, wo_ud=q4_stub,
        wr_sink=zb, q_l2_clip=z, rel_l2_clip=z, rpb_rows=zb,
        k_sconv_static=z, v_sconv_static=z, k_sconv_proj=None, v_sconv_proj=None,
        attn_sconv=z, mlp_sconv=z, router_w=zb, router_bias=z,
        fwht128_signs_in=z, fwht128_signs_down=z,
        controllers=LayerControllers(g_stub, g_stub, g_stub, g_stub),
        w13_q26=q26_13, w13_scales=torch.zeros((4, 2, 2, 32), dtype=torch.uint8),
        w2_q26=q26_2, w2_scales=torch.zeros((4, 2, 2, 32), dtype=torch.uint8),
        w13_scale_affine=aff, w2_scale_affine=aff,
    )
    mw = Inkling2MiniWeights(
        config=cfg, embed=q4_stub, unembed=q4_stub, embed_norm=z, final_norm=z,
        output_query=z, cross_pass_queries_t=z, layers=(lw,),
    )
    declared = declare_weights(
        mw,
        components=("embed", "unembed", "embed_norm", "final_norm", "output_query", "cross_pass_queries_t"),
        layers=("layers",),
    )
    declared_names = {name for name, *_ in declared_views(declared)}
    assert "weights.layers[0].w13_scale_affine" in declared_names
    assert "weights.layers[0].w2_scale_affine" in declared_names
    mw_no_aff = Inkling2MiniWeights(
        config=cfg, embed=q4_stub, unembed=q4_stub, embed_norm=z, final_norm=z,
        output_query=z, cross_pass_queries_t=z,
        layers=(
            Inkling2MiniLayerWeights(
                **{**lw.__dict__, "w13_scale_affine": None, "w2_scale_affine": None}
            ),
        ),
    )
    assert mw.allocated_bytes - mw_no_aff.allocated_bytes == 2 * aff.nbytes


def test_quantize_pack_b4b10_scales_rejects_non_finite_scales():
    valid = torch.linspace(0.015, 0.065, 128, dtype=torch.float16).reshape(4, 32)
    p_u8, aff_u8 = quantize_pack_b4b10_scales(valid, SCALE_MODE_U8_AFFINE)
    p_u4, aff_u4 = quantize_pack_b4b10_scales(valid, SCALE_MODE_U4_AFFINE)
    assert p_u8.dtype == torch.int16 and p_u8.shape == (4, 16)
    assert p_u4.dtype == torch.uint8 and p_u4.shape == (4, 16)
    assert aff_u8.shape == (4, 2) and torch.isfinite(aff_u8).all()
    assert aff_u4.shape == (4, 2) and torch.isfinite(aff_u4).all()

    # Constant / zero scale banks produce finite zero step without division by zero.
    _, aff_zero = quantize_pack_b4b10_scales(torch.zeros((2, 16), dtype=torch.float16), SCALE_MODE_U4_AFFINE)
    assert torch.equal(aff_zero, torch.zeros((2, 2), dtype=torch.float32))

    # Non-finite (+inf, -inf, nan) raw_scales must raise ValueError across both modes.
    for bad_val in (float("inf"), float("-inf"), float("nan")):
        for mode in (SCALE_MODE_U8_AFFINE, SCALE_MODE_U4_AFFINE):
            bad = valid.clone()
            bad[2, 7] = torch.tensor(bad_val, dtype=torch.float16)
            with pytest.raises(ValueError, match="finite"):
                quantize_pack_b4b10_scales(bad, mode)

    # Corrupted block_ptq1_0 byte banks (FP16 scale at bytes 26..27) must fail closed before launching CUDA repack.
    bad_bank = torch.zeros((2, 32, 2 * 28), dtype=torch.uint8)
    nan_bytes = torch.tensor([float("nan")], dtype=torch.float16).view(torch.uint8)
    bad_bank[1, 3, 26:28] = nan_bytes
    with pytest.raises(ValueError, match="finite"):
        op_repack_b4_w13_quant_scales_into(
            bad_bank,
            torch.zeros((2, 1, 1, 1664), dtype=torch.uint8),
            torch.zeros((2, 1, 1, 32), dtype=torch.uint8),
            torch.zeros((2, 2), dtype=torch.float32),
            SCALE_MODE_U4_AFFINE,
        )
    with pytest.raises(ValueError, match="finite"):
        op_repack_b4_w2_quant_scales_into(
            bad_bank,
            torch.zeros((2, 1, 1, 1664), dtype=torch.uint8),
            torch.zeros((2, 1, 1, 32), dtype=torch.int16),
            torch.zeros((2, 2), dtype=torch.float32),
            SCALE_MODE_U8_AFFINE,
        )

    # Verify CLI --help MiB rounding matches adjust_weights_bytes after 48 KiB affine header deduction.
    params = RECIPE.parameters
    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=params, defaults=params)
    parser = argparse.ArgumentParser(add_help=True)
    params.add_arguments(parser, ctx, include_multi_host=False)
    help_text = parser.format_help()
    assert "[-182.20 MiB]" in help_text and "[-273.33 MiB]" in help_text


def _dequant_k4_group16_fp32(q4: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    lo = q4 & 0x0F
    hi = (q4 >> 4) & 0x0F
    nib = torch.stack((lo, hi), dim=-1).flatten(-2)
    mag = (nib & 0x07).to(torch.float32) + 0.5
    signed = torch.where((nib & 0x08) != 0, -mag, mag)
    scales = sf.view(torch.float8_e4m3fn).to(torch.float32).repeat_interleave(16, dim=-1)
    return signed * scales


def _ref_k4v4_quant_dequant(x_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = x_f32.view(*x_f32.shape[:-1], x_f32.shape[-1] // 16, 16)
    amax = g.abs().amax(dim=-1)
    sf_fp8 = (amax * (1.0 / 7.5)).to(torch.float8_e4m3fn)
    sf_q = sf_fp8.to(torch.float32)
    inv_sf = torch.where(sf_q > 0.0, 1.0 / sf_q, torch.zeros_like(sf_q))
    mag = (g.abs() * inv_sf.unsqueeze(-1)).to(torch.int32).clamp(0, 7).to(torch.uint8)
    sign = torch.where(
        torch.signbit(g),
        torch.tensor(0x8, dtype=torch.uint8, device=g.device),
        torch.tensor(0x0, dtype=torch.uint8, device=g.device),
    )
    nib = sign | mag
    q4 = (nib[..., 0::2] | (nib[..., 1::2] << 4)).flatten(-2)
    sf = sf_fp8.view(torch.uint8)
    return q4, sf, _dequant_k4_group16_fp32(q4, sf)


def _reference_attention_fp32(
    q: torch.Tensor,          # [T, Hq, D]
    rel: torch.Tensor,        # [T, Hq, Dr]
    rpb_rows: torch.Tensor,   # [rel_extent, Dr]
    sinks: torch.Tensor,      # [T, Hq]
    k_hist: torch.Tensor,     # [B, L_max, Hkv, D]
    v_hist: torch.Tensor,     # [B, L_max, Hkv, D]
    starts: list[int],
    lengths: list[int],
    window_size: int,
    qk_scale: float,
    qg_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    device = q.device
    Hq, D = int(q.shape[1]), int(q.shape[2])
    Hkv = int(k_hist.shape[2])
    gqa = Hq // Hkv
    rel_extent = int(rpb_rows.shape[0])
    rpb_f = rpb_rows.float()
    out = torch.zeros_like(q, dtype=torch.float32)
    t_cursor = 0
    for b, (st, qlen) in enumerate(zip(starts, lengths, strict=True)):
        if qlen <= 0:
            continue
        rows = slice(t_cursor, t_cursor + qlen)
        q_pos = torch.arange(st, st + qlen, device=device, dtype=torch.int64).unsqueeze(1)
        k_start = max(0, st - window_size + 1) if window_size > 0 else 0
        k_end = st + qlen
        k_pos = torch.arange(k_start, k_end, device=device, dtype=torch.int64).unsqueeze(0)
        diff = q_pos - k_pos
        valid = (diff >= 0) & (diff < window_size) if window_size > 0 else (diff >= 0)
        dist = diff.clamp(0, rel_extent - 1)
        for h in range(Hq):
            kv_h = h // gqa
            qm = q[rows, h].float()
            rm = rel[rows, h].float()
            km = k_hist[b, k_start:k_end, kv_h].float()
            vm = v_hist[b, k_start:k_end, kv_h].float()
            rpb_logits = torch.where(
                (diff >= 0) & (diff < rel_extent),
                (rm @ rpb_f.T).gather(1, dist),
                0.0,
            )
            logits = (qm @ km.T) * qk_scale + rpb_logits
            logits = logits.masked_fill(~valid, float("-inf"))
            all_logits = torch.cat((logits, sinks[rows, h : h + 1].float()), dim=1)
            probs = torch.softmax(all_logits, dim=-1)[:, :-1]
            val = probs @ vm
            if qg_gate is not None:
                gate = torch.sigmoid(qg_gate[rows, Hq * D + h * D : Hq * D + (h + 1) * D].float())
                val = val * gate
            out[rows, h] = val
        t_cursor += qlen
    return out.to(torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SM87 K4V4 kernel parity test")
def test_sm87_cuda_k4v4_write_prefill_and_verify_parity():
    from hyperflare_jetson_recipes.components.inkling2_sm87 import (
        op_attn_prefill_k4v4,
        op_attn_prefill_k4v8,
        op_attn_verify_k4v4,
        op_attn_verify_k4v8,
        op_qkv_prep_write_k4v4_fused,
        op_qkv_prep_write_k4v8_fused,
    )

    torch.manual_seed(2026)
    device = torch.device("cuda")
    Hq, Hkv, D, Dr = 24, 8, 128, 16
    rel_extent = 1024
    qk_clip, rel_clip = 22.627416997969522, 8.0
    n_floor, alpha, eps = 8192.0, 0.1, 1e-6
    qk_scale = D ** -0.5

    q_l2_clip = (torch.ones((Hq, D), device=device, dtype=torch.float32) * 1.1).contiguous()
    rel_l2_clip = (torch.ones((Hq, Dr), device=device, dtype=torch.float32) * 0.9).contiguous()
    rpb_rows = (torch.randn((rel_extent, Dr), device=device, dtype=torch.float32) * 0.15).to(torch.bfloat16).contiguous()

    # 1) Verify op_qkv_prep_write_k4v4_fused directly against _ref_k4v4_quant_dequant (including inactive pos=-1 rows).
    T_w = 12
    qg_w = torch.randn((T_w, 2 * Hq * D), device=device, dtype=torch.bfloat16)
    rel_w = torch.randn((T_w, Hq * Dr), device=device, dtype=torch.bfloat16)
    k_w = torch.randn((T_w, Hkv, D), device=device, dtype=torch.bfloat16)
    v_w = torch.randn((T_w, Hkv, D), device=device, dtype=torch.bfloat16)
    pos_w = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, -1, -1, 8, 9], device=device, dtype=torch.int64)
    req_w = torch.zeros((T_w,), device=device, dtype=torch.int32)
    sr_w = torch.tensor([1], device=device, dtype=torch.int32)
    pt_w = torch.tensor([[0, 1]], device=device, dtype=torch.int32)

    q_out_v8 = torch.empty((T_w, Hq, D), device=device, dtype=torch.bfloat16)
    r_out_v8 = torch.empty((T_w, Hq, Dr), device=device, dtype=torch.bfloat16)
    k_v8 = torch.zeros((2, PAGE_TOKENS, Hkv, D // 2), device=device, dtype=torch.uint8)
    ksf_v8 = torch.zeros((2, PAGE_TOKENS, Hkv, D // 16), device=device, dtype=torch.uint8)
    v_v8 = torch.zeros((2, PAGE_TOKENS, Hkv, D), device=device, dtype=torch.uint8)
    op_qkv_prep_write_k4v8_fused(
        qg_w, q_l2_clip, rel_w, rel_l2_clip, k_w, v_w,
        q_out_v8, r_out_v8, k_v8, ksf_v8, v_v8,
        pos_w, req_w, sr_w, pt_w, 0, qk_clip, rel_clip, True, n_floor, alpha, eps,
    )

    q_out_b = torch.empty_like(q_out_v8)
    r_out_b = torch.empty_like(r_out_v8)
    k_cb = torch.zeros_like(k_v8)
    ksf_cb = torch.zeros_like(ksf_v8)
    v4_cb = torch.zeros((2, PAGE_TOKENS, Hkv, D // 2), device=device, dtype=torch.uint8)
    vsf_cb = torch.zeros((2, PAGE_TOKENS, Hkv, D // 16), device=device, dtype=torch.uint8)
    op_qkv_prep_write_k4v4_fused(
        qg_w, q_l2_clip, rel_w, rel_l2_clip, k_w, v_w,
        q_out_b, r_out_b, k_cb, ksf_cb, v4_cb, vsf_cb,
        pos_w, req_w, sr_w, pt_w, 0, qk_clip, rel_clip, True, n_floor, alpha, eps,
    )
    assert torch.equal(q_out_v8, q_out_b)
    assert torch.equal(r_out_v8, r_out_b)
    assert torch.equal(k_v8, k_cb)
    assert torch.equal(ksf_v8, ksf_cb)

    active_mask = pos_w >= 0
    active_pos = pos_w[active_mask]
    k_act = k_w[active_mask].float()
    k_clipped = k_act * torch.clamp(qk_clip / (k_act.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
    v_act = v_w[active_mask].float()
    v_normed = v_act * torch.rsqrt(v_act.pow(2).mean(dim=-1, keepdim=True) + eps)
    _, ref_ksf, ref_k_deq = _ref_k4v4_quant_dequant(k_clipped)
    _, ref_vsf, ref_v_deq = _ref_k4v4_quant_dequant(v_normed)
    assert torch.equal(ksf_cb[0, active_pos], ref_ksf)
    assert torch.equal(vsf_cb[0, active_pos], ref_vsf)
    assert torch.allclose(_dequant_k4_group16_fp32(k_cb[0, active_pos], ksf_cb[0, active_pos]), ref_k_deq, rtol=1e-2, atol=2e-3)
    assert torch.allclose(_dequant_k4_group16_fp32(v4_cb[0, active_pos], vsf_cb[0, active_pos]), ref_v_deq, rtol=1e-2, atol=2e-3)
    assert int(v4_cb[0, 10:].abs().max().item()) == 0 and int(vsf_cb[0, 10:].abs().max().item()) == 0
    assert int(v4_cb[1].abs().max().item()) == 0 and int(vsf_cb[1].abs().max().item()) == 0

    # 2) Prefill + Verify across Paged (global causal, L=16..2048) and Ring (local SWA wrap, L=16..2048),
    #    B in {1, 2}, T_q in {1, 2, 4, 8}, plus inactive rows.
    for is_ring in (False, True):
        ring_len = 1280 if is_ring else 0
        window_size = 1024 if is_ring else 0
        max_pages = 20
        n_Pool = 3 if is_ring else max_pages
        seq_dim = ring_len if is_ring else PAGE_TOKENS

        for L in (16, 192, 2048):
            k4_v4 = torch.zeros((n_Pool, seq_dim, Hkv, D // 2), device=device, dtype=torch.uint8)
            ksf_v4 = torch.zeros((n_Pool, seq_dim, Hkv, D // 16), device=device, dtype=torch.uint8)
            v4_v4 = torch.zeros((n_Pool, seq_dim, Hkv, D // 2), device=device, dtype=torch.uint8)
            vsf_v4 = torch.zeros((n_Pool, seq_dim, Hkv, D // 16), device=device, dtype=torch.uint8)

            k4_v8 = torch.zeros((n_Pool, seq_dim, Hkv, D // 2), device=device, dtype=torch.uint8)
            ksf_v8 = torch.zeros((n_Pool, seq_dim, Hkv, D // 16), device=device, dtype=torch.uint8)
            v8_v8 = torch.zeros((n_Pool, seq_dim, Hkv, D), device=device, dtype=torch.uint8)

            qg_all = (torch.randn((L, 2 * Hq * D), device=device, dtype=torch.float32) * 0.6).to(torch.bfloat16)
            rel_all = (torch.randn((L, Hq * Dr), device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            sinks_all = (torch.randn((L, Hq), device=device, dtype=torch.float32) * 0.4).to(torch.bfloat16)
            k_all = (torch.randn((L, Hkv, D), device=device, dtype=torch.float32) * 0.7).to(torch.bfloat16)
            v_all = (torch.randn((L, Hkv, D), device=device, dtype=torch.float32) * 0.7).to(torch.bfloat16)

            sr_1 = torch.tensor([1], device=device, dtype=torch.int32)
            pt_1 = torch.arange(max_pages, device=device, dtype=torch.int32).view(1, max_pages)

            # Write in 256-token chunks when is_ring and L > 256 (matching decoder._sliced_local_attention).
            step = 256 if (is_ring and L > 256) else L
            out_prefill_v4 = torch.empty((L, Hq, D), device=device, dtype=torch.bfloat16)
            out_prefill_v8 = torch.empty((L, Hq, D), device=device, dtype=torch.bfloat16)
            qr_4_all = torch.empty((L, Hq, D), device=device, dtype=torch.bfloat16)
            rr_4_all = torch.empty((L, Hq, Dr), device=device, dtype=torch.bfloat16)
            k_deq_hist = torch.empty((L, Hkv, D), device=device, dtype=torch.float32)
            v_deq_hist = torch.empty((L, Hkv, D), device=device, dtype=torch.float32)
            for off in range(0, L, step):
                sl = slice(off, off + step)
                n_s = off + step - off
                pos_s = torch.arange(off, off + n_s, device=device, dtype=torch.int64)
                req_s = torch.zeros((n_s,), device=device, dtype=torch.int32)
                st_s = torch.tensor([off], device=device, dtype=torch.int32)
                ln_s = torch.tensor([n_s], device=device, dtype=torch.int32)
                cu_s = torch.tensor([0, n_s], device=device, dtype=torch.int32)
                qr_4 = torch.empty((n_s, Hq, D), device=device, dtype=torch.bfloat16)
                rr_4 = torch.empty((n_s, Hq, Dr), device=device, dtype=torch.bfloat16)
                qr_8 = torch.empty((n_s, Hq, D), device=device, dtype=torch.bfloat16)
                rr_8 = torch.empty((n_s, Hq, Dr), device=device, dtype=torch.bfloat16)
                op_qkv_prep_write_k4v4_fused(
                    qg_all[sl], q_l2_clip, rel_all[sl], rel_l2_clip, k_all[sl], v_all[sl],
                    qr_4, rr_4, k4_v4, ksf_v4, v4_v4, vsf_v4,
                    pos_s, req_s, sr_1, pt_1, ring_len,
                    qk_clip, rel_clip, not is_ring, n_floor, alpha, eps,
                )
                op_qkv_prep_write_k4v8_fused(
                    qg_all[sl], q_l2_clip, rel_all[sl], rel_l2_clip, k_all[sl], v_all[sl],
                    qr_8, rr_8, k4_v8, ksf_v8, v8_v8,
                    pos_s, req_s, sr_1, pt_1, ring_len,
                    qk_clip, rel_clip, not is_ring, n_floor, alpha, eps,
                )
                qr_4_all[sl] = qr_4
                rr_4_all[sl] = rr_4
                if is_ring:
                    ring_slots = pos_s % ring_len
                    k_deq_hist[sl] = _dequant_k4_group16_fp32(k4_v4[1, ring_slots], ksf_v4[1, ring_slots])
                    v_deq_hist[sl] = _dequant_k4_group16_fp32(v4_v4[1, ring_slots], vsf_v4[1, ring_slots])
                else:
                    pg_idx = pt_1[0, pos_s >> 7].to(torch.int64)
                    in_idx = pos_s & (PAGE_TOKENS - 1)
                    k_deq_hist[sl] = _dequant_k4_group16_fp32(k4_v4[pg_idx, in_idx], ksf_v4[pg_idx, in_idx])
                    v_deq_hist[sl] = _dequant_k4_group16_fp32(v4_v4[pg_idx, in_idx], vsf_v4[pg_idx, in_idx])
                op_attn_prefill_k4v4(
                    qr_4, rr_4, rpb_rows, sinks_all[sl], k4_v4, ksf_v4, v4_v4, vsf_v4,
                    sr_1, st_s, ln_s, cu_s, pt_1, out_prefill_v4[sl],
                    ring_len, window_size, n_s, qk_scale, qg_gate=qg_all[sl],
                )
                op_attn_prefill_k4v8(
                    qr_8, rr_8, rpb_rows, sinks_all[sl], k4_v8, ksf_v8, v8_v8,
                    sr_1, st_s, ln_s, cu_s, pt_1, out_prefill_v8[sl],
                    ring_len, window_size, n_s, qk_scale, qg_gate=qg_all[sl],
                )

            assert torch.isfinite(out_prefill_v4).all()
            diff_pf = (out_prefill_v4.float() - out_prefill_v8.float()).norm() / out_prefill_v8.float().norm().clamp_min(1e-6)
            assert float(diff_pf.item()) < 0.105, f"prefill L={L} ring={is_ring} rel_l2={diff_pf.item():.4f}"

            # Exact dequantized-(K4, V4) FP32 reference parity (< 0.005) on both Paged and Ring across all L.
            exact_ref_pf = _reference_attention_fp32(
                qr_4_all, rr_4_all, rpb_rows, sinks_all,
                k_deq_hist.unsqueeze(0), v_deq_hist.unsqueeze(0),
                [0], [L], window_size, qk_scale, qg_gate=qg_all,
            )
            exact_pf_err = (out_prefill_v4.float() - exact_ref_pf.float()).norm() / exact_ref_pf.float().norm().clamp_min(1e-6)
            assert float(exact_pf_err.item()) < 0.005, (
                f"exact dequant prefill L={L} ring={is_ring} rel_l2={exact_pf_err.item():.5f}"
            )

            # Check unquantized FP32 reference sanity on L=16.
            if L == 16:
                k_f = k_all.float()
                k_clipped = k_f * torch.clamp(qk_clip / (k_f.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
                v_normed = v_all.float() * torch.rsqrt(v_all.float().pow(2).mean(dim=-1, keepdim=True) + eps)
                ref_pf = _reference_attention_fp32(
                    qr_4_all, rr_4_all, rpb_rows, sinks_all,
                    k_clipped.unsqueeze(0), v_normed.unsqueeze(0),
                    [0], [L], window_size, qk_scale, qg_gate=qg_all,
                )
                ref_err = (out_prefill_v4.float() - ref_pf.float()).norm() / ref_pf.float().norm().clamp_min(1e-6)
                assert float(ref_err.item()) < 0.135

            # Test Verify (T_q in {1, 2, 4, 8}) + B=2 batch with an inactive row (q_len=0)!
            for tq in (1, 2, 4, 8):
                if L < tq + 4:
                    continue
                st_v = L - tq
                # Re-run last tq tokens through verify against the already-populated KV cache.
                sl_v = slice(st_v, L)
                qr_v = torch.empty((tq + 2, Hq, D), device=device, dtype=torch.bfloat16)
                rr_v = torch.empty((tq + 2, Hq, Dr), device=device, dtype=torch.bfloat16)
                # Poison trailing padded token slots with NaNs to verify inactive-row safety!
                qr_v[tq:].fill_(float("nan"))
                rr_v[tq:].fill_(float("nan"))
                pos_v = torch.cat((
                    torch.arange(st_v, L, device=device, dtype=torch.int64),
                    torch.tensor([-1, -1], device=device, dtype=torch.int64),
                ))
                req_v = torch.zeros((tq + 2,), device=device, dtype=torch.int32)
                qg_v = torch.cat((qg_all[sl_v], torch.zeros((2, 2 * Hq * D), device=device, dtype=torch.bfloat16)), dim=0)
                rel_v = torch.cat((rel_all[sl_v], torch.zeros((2, Hq * Dr), device=device, dtype=torch.bfloat16)), dim=0)
                sinks_v = torch.cat((sinks_all[sl_v], torch.full((2, Hq), float("nan"), device=device, dtype=torch.bfloat16)), dim=0)
                k_v = torch.cat((k_all[sl_v], torch.zeros((2, Hkv, D), device=device, dtype=torch.bfloat16)), dim=0)
                v_v = torch.cat((v_all[sl_v], torch.zeros((2, Hkv, D), device=device, dtype=torch.bfloat16)), dim=0)

                # B=2: row 0 active (len=tq), row 1 inactive (len=0)!
                sr_b2 = torch.tensor([1, 2], device=device, dtype=torch.int32)
                pt_b2 = torch.cat((pt_1, torch.full_like(pt_1, -1)), dim=0)
                starts_b2 = torch.tensor([st_v, 0], device=device, dtype=torch.int32)
                lens_b2 = torch.tensor([tq, 0], device=device, dtype=torch.int32)
                cu_b2 = torch.tensor([0, tq, tq], device=device, dtype=torch.int32)

                op_qkv_prep_write_k4v4_fused(
                    qg_v, q_l2_clip, rel_v, rel_l2_clip, k_v, v_v,
                    qr_v, rr_v, k4_v4, ksf_v4, v4_v4, vsf_v4,
                    pos_v, req_v, sr_b2, pt_b2, ring_len,
                    qk_clip, rel_clip, not is_ring, n_floor, alpha, eps,
                )
                splits = 2 if tq <= 4 else 4
                po_4 = torch.empty((tq + 2, Hq, splits, D), device=device, dtype=torch.float32)
                pml_4 = torch.empty((tq + 2, Hq, splits, 2), device=device, dtype=torch.float32)
                out_v4 = torch.zeros((tq + 2, Hq, D), device=device, dtype=torch.bfloat16)
                out_v8 = torch.zeros((tq + 2, Hq, D), device=device, dtype=torch.bfloat16)

                op_attn_verify_k4v4(
                    qr_v, rr_v, rpb_rows, sinks_v, k4_v4, ksf_v4, v4_v4, vsf_v4,
                    sr_b2, starts_b2, lens_b2, cu_b2, pt_b2,
                    po_4, pml_4, out_v4, ring_len, window_size, tq, splits, qk_scale,
                )
                op_attn_verify_k4v8(
                    qr_v, rr_v, rpb_rows, sinks_v, k4_v8, ksf_v8, v8_v8,
                    sr_b2, starts_b2, lens_b2, cu_b2, pt_b2,
                    po_4, pml_4, out_v8, ring_len, window_size, tq, splits, qk_scale,
                )
                assert torch.isfinite(out_v4).all(), f"non-finite output in verify tq={tq} L={L} ring={is_ring}"
                assert float(out_v4[tq:].abs().max().item()) == 0.0
                v_diff = (out_v4[:tq].float() - out_v8[:tq].float()).norm() / out_v8[:tq].float().norm().clamp_min(1e-6)
                assert float(v_diff.item()) < 0.105, f"verify tq={tq} L={L} ring={is_ring} rel_l2={v_diff.item():.4f}"

                exact_ref_v = _reference_attention_fp32(
                    qr_v[:tq], rr_v[:tq], rpb_rows, sinks_v[:tq],
                    k_deq_hist.unsqueeze(0), v_deq_hist.unsqueeze(0),
                    [st_v], [tq], window_size, qk_scale, qg_gate=None,
                )
                exact_v_err = (
                    (out_v4[:tq].float() - exact_ref_v.float()).norm() / exact_ref_v.float().norm().clamp_min(1e-6)
                )
                assert float(exact_v_err.item()) < 0.005, (
                    f"exact dequant verify tq={tq} L={L} ring={is_ring} rel_l2={exact_v_err.item():.5f}"
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SM87 quantized MoE scale parity test")
def test_sm87_cuda_ptq1_0_moe_b4b10_u8s_and_u4s_parity():
    from hyperflare_jetson_recipes.components.ptq1_0_moe import (
        op_repack_b4_w13_into,
        op_repack_b4_w13_quant_scales_into,
        op_repack_b4_w2_into,
        op_repack_b4_w2_quant_scales_into,
        pack_ptq1_0_from_trits,
    )

    torch.manual_seed(4321)
    device = torch.device("cuda")
    E, H, inter_dim, K_top = 16, 2304, 1152, 8
    bpr_H, bpr_I = H // 128, inter_dim // 128

    # Construct realistic PTQ1_0 expert banks with Inkling-like positive scale distribution [0.015..0.065].
    trits_13 = torch.randint(-1, 2, (E, 2 * inter_dim, H), device=device, dtype=torch.int8)
    sc_13 = (0.025 + 0.004 * torch.randn((E, 2 * inter_dim, bpr_H), device=device)).clamp(0.014, 0.065).to(torch.float16)
    sc_13[0, 0, 0] = torch.tensor(0.082, dtype=torch.float16, device=device)
    w13_bank = pack_ptq1_0_from_trits(trits_13, sc_13)

    trits_2 = torch.randint(-1, 2, (E, H, inter_dim), device=device, dtype=torch.int8)
    sc_2 = (0.035 + 0.005 * torch.randn((E, H, bpr_I), device=device)).clamp(0.018, 0.072).to(torch.float16)
    w2_bank = pack_ptq1_0_from_trits(trits_2, sc_2)
    del trits_13, trits_2, sc_13, sc_2

    signs_in = torch.where(torch.randint(0, 2, (H,), device=device) == 0, -1.0, 1.0).to(torch.float32)
    signs_dn = torch.where(torch.randint(0, 2, (inter_dim,), device=device) == 0, -1.0, 1.0).to(torch.float32)

    # Repack FP16 baseline (b4b_10), UINT8 affine (b4b_10_u8s), and UINT4 affine (b4b_10_u4s).
    w13_q26_ref = torch.empty((E, inter_dim // 16, bpr_H // 2, 1664), device=device, dtype=torch.uint8)
    w13_sc_ref = torch.empty((E, inter_dim // 16, bpr_H // 2, 32), device=device, dtype=torch.int32)
    op_repack_b4_w13_into(w13_bank, w13_q26_ref, w13_sc_ref, 1)

    w2_q26_ref = torch.empty((E, H // 64, bpr_I, 1664), device=device, dtype=torch.uint8)
    w2_sc_ref = torch.empty((E, H // 64, bpr_I, 32), device=device, dtype=torch.int32)
    op_repack_b4_w2_into(w2_bank, w2_q26_ref, w2_sc_ref, 1)

    w13_q26_u8 = torch.empty_like(w13_q26_ref)
    w13_sc_u8 = torch.empty((E, inter_dim // 16, bpr_H // 2, 32), device=device, dtype=torch.int16)
    w13_aff_u8 = torch.empty((E, 2), device=device, dtype=torch.float32)
    op_repack_b4_w13_quant_scales_into(w13_bank, w13_q26_u8, w13_sc_u8, w13_aff_u8, SCALE_MODE_U8_AFFINE)

    w2_q26_u8 = torch.empty_like(w2_q26_ref)
    w2_sc_u8 = torch.empty((E, H // 64, bpr_I, 32), device=device, dtype=torch.int16)
    w2_aff_u8 = torch.empty((E, 2), device=device, dtype=torch.float32)
    op_repack_b4_w2_quant_scales_into(w2_bank, w2_q26_u8, w2_sc_u8, w2_aff_u8, SCALE_MODE_U8_AFFINE)

    w13_q26_u4 = torch.empty_like(w13_q26_ref)
    w13_sc_u4 = torch.empty((E, inter_dim // 16, bpr_H // 2, 32), device=device, dtype=torch.uint8)
    w13_aff_u4 = torch.empty((E, 2), device=device, dtype=torch.float32)
    op_repack_b4_w13_quant_scales_into(w13_bank, w13_q26_u4, w13_sc_u4, w13_aff_u4, SCALE_MODE_U4_AFFINE)

    w2_q26_u4 = torch.empty_like(w2_q26_ref)
    w2_sc_u4 = torch.empty((E, H // 64, bpr_I, 32), device=device, dtype=torch.uint8)
    w2_aff_u4 = torch.empty((E, 2), device=device, dtype=torch.float32)
    op_repack_b4_w2_quant_scales_into(w2_bank, w2_q26_u4, w2_sc_u4, w2_aff_u4, SCALE_MODE_U4_AFFINE)

    # Ternary q26 payload must stay 100% bit-identical across all 3 scale modes!
    assert torch.equal(w13_q26_ref, w13_q26_u8)
    assert torch.equal(w13_q26_ref, w13_q26_u4)
    assert torch.equal(w2_q26_ref, w2_q26_u8)
    assert torch.equal(w2_q26_ref, w2_q26_u4)

    for imad in (100, 0):
        moe_b0 = PTQ1MoE(
            w13_bank, w2_bank, hidden_size=H, intermediate_size=inter_dim,
            use_fwht128=True, signs_in=signs_in, signs_down=signs_dn,
            decode_w13_mode=7, decode_w2_mode=13,
        )
        moe_fp16 = PTQ1MoE(
            hidden_size=H, intermediate_size=inter_dim, use_fwht128=True, signs_in=signs_in, signs_down=signs_dn,
            w13_q26=w13_q26_ref, w13_scales=w13_sc_ref, w2_q26=w2_q26_ref, w2_scales=w2_sc_ref,
            moe_b4_m2_imad=imad,
        )
        moe_u8 = PTQ1MoE(
            hidden_size=H, intermediate_size=inter_dim, use_fwht128=True, signs_in=signs_in, signs_down=signs_dn,
            w13_q26=w13_q26_u8, w13_scales=w13_sc_u8, w2_q26=w2_q26_u8, w2_scales=w2_sc_u8,
            w13_scale_affine=w13_aff_u8, w2_scale_affine=w2_aff_u8, moe_b4_m2_imad=imad,
        )
        moe_u4 = PTQ1MoE(
            hidden_size=H, intermediate_size=inter_dim, use_fwht128=True, signs_in=signs_in, signs_down=signs_dn,
            w13_q26=w13_q26_u4, w13_scales=w13_sc_u4, w2_q26=w2_q26_u4, w2_scales=w2_sc_u4,
            w13_scale_affine=w13_aff_u4, w2_scale_affine=w2_aff_u4, moe_b4_m2_imad=imad,
        )

        # Cover M=1 (single), M=2 (imad=0/100), M=4,8 (v9 unified dp4a + TC), M=16,64 (v35 DB-W13 + v34 slab W2),
        # and M=512 (v6 16/32/64 fused W13 + bn128 stream-K W2 + t16 DB W2).
        m_list = (1, 2, 4, 8, 16, 64, 512) if imad == 100 else (2,)
        for M in m_list:
            x = (torch.randn((M, H), device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            logits = torch.randn((M, E), device=device, dtype=torch.float32)
            vals, ids = torch.topk(logits, K_top, dim=-1)
            wts = torch.softmax(vals, dim=-1)

            y_ref = moe_fp16(x, ids.to(torch.int32), wts)
            if M == 1 and imad == 100:
                y_b0 = moe_b0(x, ids.to(torch.int32), wts)
                assert torch.equal(y_ref, y_b0), "b4b_10 FP16 decode M=1 must remain bit-identical to B0"

            y_u8 = moe_u8(x, ids.to(torch.int32), wts)
            y_u4 = moe_u4(x, ids.to(torch.int32), wts)
            assert torch.isfinite(y_u8).all() and torch.isfinite(y_u4).all()

            denom = y_ref.float().norm().clamp_min(1e-6)
            rel_u8 = float(((y_u8.float() - y_ref.float()).norm() / denom).item())
            rel_u4 = float(((y_u4.float() - y_ref.float()).norm() / denom).item())
            assert rel_u8 < 0.010, f"b4b_10_u8s M={M} imad={imad} rel_err={rel_u8:.5f} >= 1.0%"
            assert rel_u4 < 0.038, f"b4b_10_u4s M={M} imad={imad} rel_err={rel_u4:.5f} >= 3.8%"

    # Exact dyadic scale-grid proof: U8Affine and U4Affine must match FP16 b4b_10 bit-for-bit on exact grid scales.
    trits_13_g = torch.randint(-1, 2, (E, 2 * inter_dim, H), device=device, dtype=torch.int8)
    trits_2_g = torch.randint(-1, 2, (E, H, inter_dim), device=device, dtype=torch.int8)

    for scale_mode, sc_dtype, q_max, base_val, step_val in (
        (SCALE_MODE_U8_AFFINE, torch.int16, 255, 2.0**-6, 2.0**-14),
        (SCALE_MODE_U4_AFFINE, torch.uint8, 15, 2.0**-6, 2.0**-10),
    ):
        q13 = torch.randint(0, q_max + 1, (E, 2 * inter_dim, bpr_H), device=device, dtype=torch.float32)
        q13[:, 0, 0] = 0.0
        q13[:, 0, 1] = float(q_max)
        sc13_grid = (base_val + q13 * step_val).to(torch.float16)

        q2 = torch.randint(0, q_max + 1, (E, H, bpr_I), device=device, dtype=torch.float32)
        q2[:, 0, 0] = 0.0
        q2[:, 0, 1] = float(q_max)
        sc2_grid = (base_val + q2 * step_val).to(torch.float16)

        b13_g = pack_ptq1_0_from_trits(trits_13_g, sc13_grid)
        b2_g = pack_ptq1_0_from_trits(trits_2_g, sc2_grid)

        w13_q_fp = torch.empty((E, inter_dim // 16, bpr_H // 2, 1664), device=device, dtype=torch.uint8)
        w13_s_fp = torch.empty((E, inter_dim // 16, bpr_H // 2, 32), device=device, dtype=torch.int32)
        op_repack_b4_w13_into(b13_g, w13_q_fp, w13_s_fp, 1)

        w2_q_fp = torch.empty((E, H // 64, bpr_I, 1664), device=device, dtype=torch.uint8)
        w2_s_fp = torch.empty((E, H // 64, bpr_I, 32), device=device, dtype=torch.int32)
        op_repack_b4_w2_into(b2_g, w2_q_fp, w2_s_fp, 1)

        w13_q_qt = torch.empty_like(w13_q_fp)
        w13_s_qt = torch.empty((E, inter_dim // 16, bpr_H // 2, 32), device=device, dtype=sc_dtype)
        w13_a_qt = torch.empty((E, 2), device=device, dtype=torch.float32)
        op_repack_b4_w13_quant_scales_into(b13_g, w13_q_qt, w13_s_qt, w13_a_qt, scale_mode)

        w2_q_qt = torch.empty_like(w2_q_fp)
        w2_s_qt = torch.empty((E, H // 64, bpr_I, 32), device=device, dtype=sc_dtype)
        w2_a_qt = torch.empty((E, 2), device=device, dtype=torch.float32)
        op_repack_b4_w2_quant_scales_into(b2_g, w2_q_qt, w2_s_qt, w2_a_qt, scale_mode)

        moe_grid_fp = PTQ1MoE(
            hidden_size=H, intermediate_size=inter_dim, use_fwht128=True, signs_in=signs_in, signs_down=signs_dn,
            w13_q26=w13_q_fp, w13_scales=w13_s_fp, w2_q26=w2_q_fp, w2_scales=w2_s_fp, moe_b4_m2_imad=100,
        )
        moe_grid_qt = PTQ1MoE(
            hidden_size=H, intermediate_size=inter_dim, use_fwht128=True, signs_in=signs_in, signs_down=signs_dn,
            w13_q26=w13_q_qt, w13_scales=w13_s_qt, w2_q26=w2_q_qt, w2_scales=w2_s_qt,
            w13_scale_affine=w13_a_qt, w2_scale_affine=w2_a_qt, moe_b4_m2_imad=100,
        )

        for M in (1, 2, 4, 8, 16, 64, 512):
            x_g = (torch.randn((M, H), device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            logits_g = torch.randn((M, E), device=device, dtype=torch.float32)
            vals_g, ids_g = torch.topk(logits_g, K_top, dim=-1)
            wts_g = torch.softmax(vals_g, dim=-1)
            y_g_fp = moe_grid_fp(x_g, ids_g.to(torch.int32), wts_g)
            y_g_qt = moe_grid_qt(x_g, ids_g.to(torch.int32), wts_g)
            max_abs = float((y_g_qt.float() - y_g_fp.float()).abs().max().item())
            if M <= 16:
                assert torch.equal(y_g_qt, y_g_fp), f"dyadic grid mode={scale_mode} M={M} max_abs={max_abs:.3e}"
            else:
                assert max_abs < 1e-5, f"dyadic grid stream-K mode={scale_mode} M={M} max_abs={max_abs:.3e}"
