# SPDX-License-Identifier: Apache-2.0

"""Unit tests verifying lossless KV codec_layout declarations for Jetson recipes."""

from types import SimpleNamespace

from google.protobuf.json_format import ParseDict
import torch

from ignition.components.state import StateLayout
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as wire

from hyperflare_jetson_recipes.recipes.inkling2_mini import contract as inkling2_contract
from hyperflare_jetson_recipes.recipes.inkling2_mini.config import DraftConfig, Inkling2MiniConfig, LoopConfig
from hyperflare_jetson_recipes.recipes.inkling2_mini.pool import ContinuationPool, continuation_layout, page_specs
from hyperflare_jetson_recipes.recipes.ternary_bonsai import contract as bonsai_contract
from hyperflare_jetson_recipes.recipes.ternary_bonsai_9b import contract as bonsai9b_contract


def _assert_selene_plan_invariants(contract_dict, pool):
    parsed = ParseDict(contract_dict, wire.ModelContract())
    assert parsed.cache.HasField("codec_layout")
    layout = parsed.cache.codec_layout
    assert layout.revision == 1
    expected_planes = {
        region.storage.buffer: region.storage.nbytes
        for region in parsed.cache.regions
        if region.kind != wire.CONTINUATION_STATE
    }
    by_buffer = {}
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
            # Every declared StateRegion must be covered contiguously with zero uncovered bytes.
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


def test_ternary_bonsai_and_9b_emit_valid_codec_layouts():
    E = c.CodecEncoding
    layout = StateLayout.from_specs([
        ("layer0.convolution", (3, 6144), torch.bfloat16),
        ("layer0.recurrent", (32, 128, 128), torch.bfloat16),
        ("trunk_kv", (65536,), torch.uint8),
        ("draft_kv", (8192,), torch.uint8),
        ("last_hidden", (3584,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pages = {
        "trunk_kv": torch.zeros((2, 65536), dtype=torch.uint8),
        "draft_kv": torch.zeros((2, 8192), dtype=torch.uint8),
    }
    pool = SimpleNamespace(layout=layout, pages=pages)

    for module, kwargs in (
        (bonsai_contract, dict(vocabulary=248320, draft_lag=1)),
        (bonsai9b_contract, dict(vocabulary=248320)),
    ):
        buffers = {}
        parsed = _assert_selene_plan_invariants(
            module.prepare({}, buffers, pool, **kwargs),
            pool,
        )
        by_key = {(f.buffer, f.offset): f.encoding for f in parsed.cache.codec_layout.fields}
        # BF16 GDN recurrent state must select BFLOAT16, not FLOAT32_MATRIX_128.
        assert by_key[("state_pool", layout.region("layer0.recurrent").offset)] == E.BFLOAT16
        assert by_key[("state_pool", layout.region("layer0.convolution").offset)] == E.BFLOAT16
        assert by_key[("state_pool", layout.region("last_hidden").offset)] == E.BFLOAT16
        assert by_key[("state_pool", layout.region("consumed_tokens").offset)] == E.BYTES
        assert by_key[("cache.trunk_kv", 0)] == E.BYTES
        assert by_key[("cache.draft_kv", 0)] == E.BYTES


def test_inkling2_mini_emits_valid_per_plane_k4v8_codec_layout():
    E = c.CodecEncoding
    cfg = Inkling2MiniConfig(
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
            hidden=2304, intermediate=4608, num_layers=3, num_heads=16, num_kv_heads=8,
            head_dim=128, local_layers=frozenset({0, 2}), sliding_window=1024, block_size=8,
            markov_rank=256, target_layers=(6, 24, 42, 48), rope_theta=1000000.0,
            rms_norm_eps=1e-6, max_position_embeddings=1048576,
        ),
    )
    for prefill_chunk in (128, 384, 512, 768, 1024, 1536, 2048, 3072, 4096):
        ring_len = cfg.ring_len(prefill_chunk)
        assert ring_len == 1024 + {2048: 256, 3072: 512, 4096: 512}.get(prefill_chunk, prefill_chunk)
        local_k_plane = ring_len * cfg.num_kv_heads * (cfg.head_dim // 2)
        local_ksf_plane = ring_len * cfg.num_kv_heads * (cfg.head_dim // 16)
        local_v_plane = ring_len * cfg.num_kv_heads * cfg.head_dim
        for dspark in (False, True):
            layout = continuation_layout(cfg, prefill_chunk=prefill_chunk, dspark=dspark)
            pages = {name: torch.zeros((2, *shape), dtype=torch.uint8) for name, shape in page_specs(cfg, dspark=dspark)}
            pool = SimpleNamespace(layout=layout, pages=pages, config=cfg, ring_len=ring_len)
            pool.codec_layout = lambda regions, buffers, _p=pool: ContinuationPool.codec_layout(_p, regions, buffers)
            buffers = {}
            parsed = _assert_selene_plan_invariants(
                inkling2_contract.prepare({}, buffers, pool, vocabulary=cfg.valid_vocabulary, drafting=dspark),
                pool,
            )
            by_key = {(f.buffer, f.offset): (f.length, f.encoding) for f in parsed.cache.codec_layout.fields}
            assert by_key[("state_pool", layout.region("kv_sconv").offset)][1] == E.BFLOAT16
            assert by_key[("state_pool", layout.region("out_sconv").offset)][1] == E.BFLOAT16
            local_off = layout.region("local_kv").offset
            assert by_key[("state_pool", local_off)] == (local_k_plane, E.BYTES)
            assert by_key[("state_pool", local_off + local_k_plane)] == (local_ksf_plane, E.BYTES)
            assert by_key[("state_pool", local_off + local_k_plane + local_ksf_plane)] == (local_v_plane, E.FP8_PAGE_512)
            assert by_key[("cache.global_kv", 0)] == (65_536, E.BYTES)
            assert by_key[("cache.global_kv", 65_536)] == (8_192, E.BYTES)
            assert by_key[("cache.global_kv", 73_728)] == (131_072, E.FP8_PAGE_512)
            if dspark:
                assert by_key[("cache.draft_kv", 0)] == (65_536, E.BYTES)
                assert by_key[("cache.draft_kv", 65_536)] == (8_192, E.BYTES)
                assert by_key[("cache.draft_kv", 73_728)] == (131_072, E.FP8_PAGE_512)

    from hyperflare_jetson_recipes.recipes.inkling2_mini.pool import draft_kv_layout

    for prefill_chunk in (128, 384, 512, 768, 1024, 1536, 2048, 3072, 4096):
        ring_len = cfg.ring_len(prefill_chunk)
        for mode in ("swa_ring", "ring_all"):
            dl = draft_kv_layout(cfg, prefill_chunk=prefill_chunk, dspark=True, draft_kv_mode=mode)
            assert dl.ring_local_len == 1024
            if mode == "ring_all":
                assert dl.ring_global_len == max(2048, prefill_chunk)
            layout = continuation_layout(cfg, prefill_chunk=prefill_chunk, dspark=True, draft_kv_mode=mode)
            pages = {
                name: torch.zeros((2, *shape), dtype=torch.uint8)
                for name, shape in page_specs(cfg, dspark=True, draft_kv_mode=mode, prefill_chunk=prefill_chunk)
            }
            pool = SimpleNamespace(layout=layout, pages=pages, config=cfg, ring_len=ring_len, draft_kv=dl)
            pool.codec_layout = lambda regions, buffers, _p=pool: ContinuationPool.codec_layout(_p, regions, buffers)
            buffers = {}
            parsed = _assert_selene_plan_invariants(
                inkling2_contract.prepare({}, buffers, pool, vocabulary=cfg.valid_vocabulary, drafting=True),
                pool,
            )
            by_key = {(f.buffer, f.offset): (f.length, f.encoding) for f in parsed.cache.codec_layout.fields}
            dl_off = layout.region("draft_local_kv").offset
            assert by_key[("state_pool", dl_off)] == (65_536, E.BYTES)
            assert by_key[("state_pool", dl_off + 65_536)] == (8_192, E.BYTES)
            assert by_key[("state_pool", dl_off + 73_728)] == (131_072, E.FP8_PAGE_512)
            if mode == "swa_ring":
                assert "draft_kv" in pages
                assert pages["draft_kv"].shape == (2, 204_800)
                assert by_key[("cache.draft_kv", 0)] == (65_536, E.BYTES)
            else:
                assert "draft_kv" not in pages
                dg_off = layout.region("draft_global_kv").offset
                assert by_key[("state_pool", dg_off)] == (65_536, E.BYTES)
                assert by_key[("state_pool", dg_off + 73_728)] == (131_072, E.FP8_PAGE_512)


def test_local_draft_ring_preserves_the_final_window_across_wrap_and_padding():
    from hyperflare_jetson_recipes.recipes.inkling2_mini.dspark import _local_ring_positions

    window = 1024
    for chunk in (128, 1024, 1536, 2048, 4096):
        offset = torch.arange(chunk)
        for start in (0, 103, 1023, 1024, 17801):
            for count in (0, 1, min(chunk, 1023), min(chunk, 1025), chunk - 1, chunk):
                pos = torch.where(offset < count, start + offset, -1)
                selected = _local_ring_positions(pos, offset, torch.full_like(offset, count), window)
                actual = selected[selected >= 0]
                expected = torch.arange(start + max(0, count - window), start + count)
                assert torch.equal(actual, expected)
                slots = actual % window
                assert len(set(slots.tolist())) == len(actual)
                ring = torch.full((window,), -1, dtype=torch.long)
                previous = torch.arange(max(0, start - window), start)
                ring[previous % window] = previous
                ring[slots] = actual
                history = torch.arange(max(0, start + count - window), start + count)
                assert torch.equal(ring[history % window], history)
