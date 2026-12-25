# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unmocked pure-CPU regression tests for Inkling-2-Mini v42 4-way GPU Q4_0 embedding cache."""

from __future__ import annotations

import argparse

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, fit as plan_fit
from ignition.preparation import runtime_core_pb2 as wire
from ignition.preparation.disposable import storage_ranges
from ignition.components.sampling import DeviceRequestState
from ignition.components.vision_state import PrefillVisionInputs, VisionState

from hyperflare_jetson_recipes.components.disk_embed import (
    DiskQ4EmbedCoreData,
    DiskQ4EmbedGpuCache,
    DiskQ4EmbedState,
    embed_gpu_cache_bytes,
    q4_0_embed_row_bytes,
)
from hyperflare_jetson_recipes.components.pq2_q8_linear import (
    _cpu_embed_cache_set,
    op_q4_0_gpu_cache_insert,
    op_q4_0_gpu_cache_lookup,
    op_q4_0_hybrid_embed_dequant_bf16,
    q4_0_embedding,
)
from hyperflare_jetson_recipes.components.runtime_helpers import Metadata, SingleTableBatchInputs
from hyperflare_jetson_recipes.recipes.inkling2_mini.frontend import IMAGE_TOKEN_ID
from hyperflare_jetson_recipes.recipes.inkling2_mini.recipe import RECIPE


def _resolve_cli(argv: list[str]):
    params = RECIPE.parameters
    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=params, defaults=params)
    parser = argparse.ArgumentParser(add_help=False)
    params.add_arguments(parser, ctx, include_multi_host=False)
    args = parser.parse_args(argv)
    return params.resolve(args, None, RECIPE.checkpoints[0].alias, ctx)


def _make_q4_table(vocab_size: int, hidden_size: int, seed: int = 1234) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    nb32 = hidden_size // 32
    full_qs = torch.randint(0, 256, (vocab_size, hidden_size // 2), generator=g, dtype=torch.uint8)
    # Non-zero finite FP16 scales including row 0 so tid=0 has a distinctive non-zero embedding vector.
    raw_sc = (torch.randn((vocab_size, nb32), generator=g, dtype=torch.float32) * 0.15)
    raw_sc[0].fill_(0.125)
    full_qs[0].fill_(0xD3)
    full_sc = raw_sc.to(torch.float16).view(torch.uint8)
    return full_qs, full_sc


def _assert_bf16_bit_exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == torch.bfloat16 and expected.dtype == torch.bfloat16
    assert actual.shape == expected.shape
    diff_bits = (actual.view(torch.int16) ^ expected.view(torch.int16)).ne(0).sum().item()
    assert diff_bits == 0, f"expected 0 differing BF16 bits, got {diff_bits}"


def test_cold_start_tid_zero_never_aliases_empty_zero_tags():
    """Guard against A1 zero-init sentinel aliasing: token ID 0 must miss on cold zero-filled tags."""
    v, h = 512, 2304
    full_qs, full_sc = _make_q4_table(v, h, seed=7)
    cache = DiskQ4EmbedGpuCache.allocate(16, vocab_size=v, hidden_size=h, device=torch.device("cpu"))
    assert int(cache.tags.abs().sum().item()) == 0
    assert int(cache.qs.abs().sum().item()) == 0

    # Step 0: query token 0 on freshly zero-initialized cache (`export_zero_ranges` initial state).
    ids0 = torch.tensor([0, 0, -1], dtype=torch.int64)
    cold_ids, hit_slots = cache.lookup(ids0, total_rows=4)
    assert hit_slots.tolist() == [-1, -1, -1]
    assert cold_ids.tolist() == [0, 0, -1, -1]

    # Simulate Helios staging row 0 into cold positions 0 and 1, while poisoning non-cold rows.
    staged_qs = torch.full((4, h // 2), 0xFF, dtype=torch.uint8)
    staged_sc = torch.full((4, h // 16), 0x7E, dtype=torch.uint8)
    for tok in (0, 1):
        staged_qs[tok].copy_(full_qs[0])
        staged_sc[tok].copy_(full_sc[0])

    out0 = torch.empty((3, h), dtype=torch.bfloat16)
    op_q4_0_hybrid_embed_dequant_bf16(
        cache.qs, cache.scales, staged_qs, staged_sc, hit_slots, cold_ids, out0, cache.slots
    )
    op_q4_0_gpu_cache_insert(
        cold_ids, staged_qs, staged_sc, cache.qs, cache.scales, cache.tags, cache.rr, 3, h, cache.num_sets
    )

    ref0 = q4_0_embedding(
        full_qs.view(torch.int32).reshape(-1),
        full_sc.view(torch.float16).reshape(-1),
        ids0,
        vocab_size=v,
        hidden_size=h,
    )
    assert float(ref0[0].abs().max().item()) > 0.0
    _assert_bf16_bit_exact(out0, ref0)
    assert float(out0[2].abs().max().item()) == 0.0

    # Exactly 1 way in tid=0's set must hold key = 0 + 1 = 1 (no duplicate ways from [0, 0] in batch).
    set0 = _cpu_embed_cache_set(0, cache.num_sets - 1)
    assert cache.tags[set0].tolist() == [1, 0, 0, 0]
    assert int(cache.rr[set0].item()) == 1

    # Step 1: warm lookup for tid=0 hits slot (set0 * 4 + 0), publishes -1, and ignores poisoned staging!
    cold1, hits1 = cache.lookup(ids0, total_rows=4)
    assert hits1.tolist() == [set0 * 4 + 0, set0 * 4 + 0, -1]
    assert cold1.tolist() == [-1, -1, -1, -1]
    poison_qs = torch.full((4, h // 2), 0xAA, dtype=torch.uint8)
    poison_sc = torch.full((4, h // 16), 0x7F, dtype=torch.uint8)  # FP16 NaN poison!
    out1 = torch.empty((3, h), dtype=torch.bfloat16)
    op_q4_0_hybrid_embed_dequant_bf16(
        cache.qs, cache.scales, poison_qs, poison_sc, hits1, cold1, out1, cache.slots
    )
    _assert_bf16_bit_exact(out1, ref0)

    # Resetting cache (used after warmup/capture in bootstrap.py) restores cold-miss behavior for tid=0.
    cache.reset()
    cold_reset, hits_reset = cache.lookup(torch.tensor([0], dtype=torch.int32), total_rows=1)
    assert hits_reset.tolist() == [-1]
    assert cold_reset.tolist() == [0]


def test_four_way_collisions_round_robin_eviction_and_batch_dedup():
    """Verify 4-way set fill, 5th/6th way round-robin eviction, and same-batch collision safety."""
    v, h = 2048, 2304
    full_qs, full_sc = _make_q4_table(v, h, seed=99)
    slots = 16  # 4 sets x 4 ways
    num_sets = slots // 4
    set_mask = num_sets - 1

    # Pick 6 distinct token IDs that all hash to set 2.
    colliding = [tid for tid in range(v) if _cpu_embed_cache_set(tid, set_mask) == 2][:6]
    assert len(colliding) == 6

    cache = DiskQ4EmbedGpuCache.allocate(slots, vocab_size=v, hidden_size=h, device=torch.device("cpu"))

    def step(batch_ids: list[int], total_rows: int | None = None) -> tuple[list[int], list[int]]:
        t_ids = torch.tensor(batch_ids, dtype=torch.int64)
        tr = len(batch_ids) if total_rows is None else total_rows
        cold_ids, hit_slots = cache.lookup(t_ids, total_rows=tr)
        # Poison non-staged rows with FP16 NaN scales to prove hits never read staging.
        staged_qs = torch.full((tr, h // 2), 0x55, dtype=torch.uint8)
        staged_sc = torch.full((tr, h // 16), 0x7F, dtype=torch.uint8)
        for idx, cid in enumerate(cold_ids[: len(batch_ids)].tolist()):
            if cid >= 0:
                staged_qs[idx].copy_(full_qs[cid])
                staged_sc[idx].copy_(full_sc[cid])
        out = torch.empty((len(batch_ids), h), dtype=torch.bfloat16)
        op_q4_0_hybrid_embed_dequant_bf16(
            cache.qs, cache.scales, staged_qs, staged_sc, hit_slots, cold_ids, out, slots
        )
        op_q4_0_gpu_cache_insert(
            cold_ids, staged_qs, staged_sc, cache.qs, cache.scales, cache.tags, cache.rr,
            len(batch_ids), h, num_sets,
        )
        ref = q4_0_embedding(
            full_qs.view(torch.int32).reshape(-1),
            full_sc.view(torch.float16).reshape(-1),
            t_ids,
            vocab_size=v,
            hidden_size=h,
        )
        _assert_bf16_bit_exact(out, ref)
        # Invariant: non-zero tags within every set are strictly unique.
        for s in range(num_sets):
            nz = [t for t in cache.tags[s].tolist() if t != 0]
            assert len(nz) == len(set(nz)), f"duplicate tags in set {s}: {cache.tags[s].tolist()}"
        return hit_slots.tolist(), cold_ids.tolist()

    # Insert first 4 colliding IDs one at a time -> ways 0, 1, 2, 3 all populated.
    for way, tid in enumerate(colliding[:4]):
        hits, cold = step([tid])
        assert hits == [-1] and cold == [tid]
        assert cache.tags[2, way].item() == tid + 1
    assert int(cache.rr[2].item()) == 0

    # All 4 ways now hit simultaneously in one batch with 0 disk reads!
    hits4, cold4 = step(colliding[:4])
    assert hits4 == [2 * 4 + 0, 2 * 4 + 1, 2 * 4 + 2, 2 * 4 + 3]
    assert cold4 == [-1, -1, -1, -1]

    # Same-batch hit + two colliding misses ([colliding[0], colliding[4], colliding[5]]):
    # - colliding[0] hits way 0 and dequants intact BEFORE insert evicts way 0!
    # - colliding[4] and colliding[5] both miss on set 2; colliding[4] still dequants bit-exact
    #   from staged_qs[1], while last-writer colliding[5] evicts ONLY way 0 (preserving ways 1, 2, 3!).
    hits_mix, cold_mix = step([colliding[0], colliding[4], colliding[5]])
    assert hits_mix == [2 * 4 + 0, -1, -1]
    assert cold_mix == [-1, colliding[4], colliding[5]]
    assert cache.tags[2].tolist() == [
        colliding[5] + 1,
        colliding[1] + 1,
        colliding[2] + 1,
        colliding[3] + 1,
    ]
    assert int(cache.rr[2].item()) == 1


def test_c2_ragged_speculative_two_stage_oob_and_packed_alignment(tmp_path):
    """Verify C=2 two-stage DSpark pending+draft lookup, OOB/inactive safety, and Metadata.pack alignment."""
    v, h = 1024, 2304
    full_qs, full_sc = _make_q4_table(v, h, seed=2026)
    b, w = 2, 8
    total_rows = b * w  # 16

    frame = torch.zeros(1, dtype=torch.int32)
    sequence = torch.tensor([1], dtype=torch.int64)
    state = DiskQ4EmbedState.allocate(
        vocab_size=v,
        hidden_size=h,
        max_tokens=512,
        device=torch.device("cpu"),
        frame=frame,
        dspark=True,
        gpu_cache_slots=64,
    )
    assert state.gpu_cache is not None and state.stage1 is not None
    # Verify export zero_ranges covers stage0 + stage1 + gpu_cache tensors cleanly.
    zr = storage_ranges(state.zero_tensors())
    assert len(state.zero_tensors()) == 12
    assert sum(nb for _, nb in zr) == sum(t.nbytes for t in state.zero_tensors())

    def stage_helios_rows(stage, total: int) -> int:
        """Simulate Helios Engram gather worker reading stage.mailbox[:total] from disk."""
        reqs = stage.mailbox[:total].tolist()
        stage.staged_qs.fill_(0xEE)
        stage.staged_scales.fill_(0x7F)
        reads = 0
        for idx, rid in enumerate(reqs):
            if rid >= 0:
                assert 0 <= rid < v, f"Helios received OOB row ID {rid}"
                stage.staged_qs[idx].copy_(full_qs[rid])
                stage.staged_scales[idx].copy_(full_sc[rid])
                reads += 1
        return reads

    # Round 1: C=2 asymmetric TailSkip lengths: lane 0 eff_limit=3 (1 pending + 2 drafts),
    # lane 1 eff_limit=5 (1 pending + 4 drafts), plus OOB/negative sentinels on pruned/inactive slots.
    pending_ids = torch.tensor([0, 317], dtype=torch.int64)
    draft_ids = torch.tensor(
        [
            [12, 0, -1, -99, v, v + 50, -1],       # lane 0: 2 valid drafts (12, 0), 5 pruned/OOB
            [317, 511, 777, 12, -1, -1, 999_999],  # lane 1: 4 valid drafts, 3 pruned/OOB
        ],
        dtype=torch.int64,
    )

    # Execute stage 0 (pending) via state.gpu_cache + stage0 scratch (zero dynamic allocs).
    cold0, hits0 = state.gpu_cache.lookup(
        pending_ids,
        total_rows=total_rows,
        cold_ids=state.stage0.cold_ids_scratch,
        hit_slots=state.stage0.hit_slots_scratch,
    )
    state.stage0.publish_sanitized(cold0, sequence=sequence)
    reads0 = stage_helios_rows(state.stage0, total_rows)
    assert reads0 == 2
    assert state.stage0.mailbox[2:total_rows].tolist() == [-1] * (total_rows - 2)
    emb_pending = state.gpu_cache.dequant_and_insert(state.stage0, pending_ids, cold0, hits0)
    assert emb_pending.shape == (2, h)

    # Execute stage 1 (drafts): note tokens `0` and `317` were ALREADY inserted by stage 0 in this round,
    # so they hit immediately in VRAM during stage 1 (`reads1` skips `0` and `317`!).
    cold1, hits1 = state.gpu_cache.lookup(
        draft_ids,
        total_rows=total_rows,
        cold_ids=state.stage1.cold_ids_scratch,
        hit_slots=state.stage1.hit_slots_scratch,
    )
    state.stage1.publish_sanitized(cold1, sequence=sequence)
    reads1 = stage_helios_rows(state.stage1, total_rows)
    # Only {12, 511, 777, 12} miss (4 row reads; 0 and 317 hit stage0's inserts, and all OOB/-1 are masked to -1!).
    assert reads1 == 4
    emb_drafts = state.gpu_cache.dequant_and_insert(state.stage1, draft_ids, cold1, hits1)
    assert emb_drafts.shape == (2, 7, h)

    # Re-index unpacked [2, 8, H] into Metadata.pack's contiguous [0 .. live_counts[0]-1] layout (exact dspark.py logic).
    precomputed = torch.cat((emb_pending[:, None, :], emb_drafts), dim=1).reshape(b * w, h)
    candidates = torch.tensor(
        [
            [0, 12, 0, 99, 99, 99, 99, 99],
            [317, 317, 511, 777, 12, 88, 88, 88],
        ],
        dtype=torch.int64,
    )
    target_meta = Metadata.pack(
        starts=torch.tensor([10, 40], dtype=torch.int64),
        lengths=torch.tensor([3, 5], dtype=torch.int32),
        state_rows=torch.tensor([1, 2], dtype=torch.int64),
        pages=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        tokens=candidates,
        live_rows=torch.tensor([2], dtype=torch.int32),
        token_capacity=b * w,
        sample_count=b * w,
        max_query_tokens=w,
    )
    offsets = torch.arange(b * w)
    begins = target_meta.query_start_loc[:-1]
    req_idx = target_meta.requests
    col_idx = offsets - begins[req_idx]
    packed_idx = (req_idx * w + col_idx).clamp(0, b * w - 1)
    live_mask = offsets < target_meta.live_counts[0]
    packed_embed = torch.where(live_mask[:, None], precomputed[packed_idx], torch.zeros_like(precomputed))

    expected_packed_ids = torch.tensor([0, 12, 0, 317, 317, 511, 777, 12] + [-1] * 8, dtype=torch.int64)
    assert target_meta.token_ids[:8].tolist() == [0, 12, 0, 317, 317, 511, 777, 12]
    ref_packed = q4_0_embedding(
        full_qs.view(torch.int32).reshape(-1),
        full_sc.view(torch.float16).reshape(-1),
        expected_packed_ids,
        vocab_size=v,
        hidden_size=h,
    )
    _assert_bf16_bit_exact(packed_embed, ref_packed)

    # Round 2 with the exact same tokens: 100% warm cache hits -> 0 Helios disk reads!
    cold0_warm, _ = state.gpu_cache.lookup(pending_ids, total_rows=total_rows)
    cold1_warm, _ = state.gpu_cache.lookup(draft_ids, total_rows=total_rows)
    assert (cold0_warm == -1).all()
    assert (cold1_warm == -1).all()

    # Also verify DiskQ4EmbedCoreData wire Engram metadata validates cleanly.
    q_file = tmp_path / "q.bin"
    s_file = tmp_path / "s.bin"
    q_file.write_bytes(b"\x00" * (v * (h // 2)))
    s_file.write_bytes(b"\x00" * (v * (h // 16)))
    cd = DiskQ4EmbedCoreData(tmp_path, q_file, s_file, v, h, v * (h // 2), v * (h // 16))
    state.core_data = cd
    meta_dict = state.export_metadata()
    assert meta_dict is not None
    engram_msg = wire.Engram(
        token_map=meta_dict["token_map"],
        pad_token_id=meta_dict["pad_token_id"],
        compressed_vocabulary=meta_dict["compressed_vocabulary"],
        tables=[
            wire.EngramTable(
                layer=t["layer"],
                rows=t["rows"],
                embedding_width=t["embedding_width"],
                scale_block=t["scale_block"],
                hash=wire.EngramHash(method=t["hash"]["method"]),
                weight_buffer=t["weight_buffer"],
                scale_buffer=t["scale_buffer"],
                hash_buffer=t["hash_buffer"],
                request_buffer=t["request_buffer"],
                ready_event=t["ready_event"],
                encoding=t["encoding"],
                global_scale=t["global_scale"],
            )
            for t in meta_dict["tables"]
        ],
    )
    assert len(engram_msg.tables) == 2
    assert engram_msg.tables[0].hash.method == wire.EngramHash.IDENTITY


def test_vision_placeholder_injection_coexists_with_gpu_q4_cache():
    """Verify Vision `<image>` placeholder tokens inject cleanly after cached Q4_0 lookup + RMSNorm."""
    v, h = 200_058, 2304
    nb32 = h // 32
    device = torch.device("cpu")

    # Build sparse rows for text tokens {0, 42, 199999} and IMAGE_TOKEN_ID (200054).
    cache = DiskQ4EmbedGpuCache.allocate(64, vocab_size=v, hidden_size=h, device=device)
    g = torch.Generator(device="cpu").manual_seed(77)
    row_bank: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for tid in (0, 42, 199_999, IMAGE_TOKEN_ID):
        rq = torch.randint(0, 256, (h // 2,), generator=g, dtype=torch.uint8)
        rs = (torch.randn((nb32,), generator=g) * 0.1).to(torch.float16).view(torch.uint8)
        row_bank[tid] = (rq, rs)

    # Prefill batch of 8 tokens: [42, IMAGE, IMAGE, IMAGE, 0, 199999, pad(-1), pad(-1)]
    raw_token_ids = torch.tensor([42, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 0, 199_999, 0, 0], dtype=torch.int64)
    positions = torch.tensor([0, 1, 2, 3, 4, 5, -1, -1], dtype=torch.int64)
    req_ids = torch.where(positions >= 0, raw_token_ids, -1)

    for pass_idx in range(2):
        cold_ids, hit_slots = cache.lookup(req_ids, total_rows=8)
        if pass_idx == 0:
            # First pass: 4 unique cold IDs (3x IMAGE_TOKEN_ID deduplicated by last_writer into 1 slot!).
            assert (hit_slots == -1).all()
        else:
            # Second pass: all 6 active tokens (including 3x IMAGE_TOKEN_ID and tid=0) hit in GPU cache!
            assert (cold_ids == -1).all()
            assert (hit_slots[:6] >= 0).all() and (hit_slots[6:] == -1).all()

        staged_qs = torch.zeros((8, h // 2), dtype=torch.uint8)
        staged_sc = torch.zeros((8, h // 16), dtype=torch.uint8)
        for i, cid in enumerate(cold_ids.tolist()):
            if cid >= 0:
                staged_qs[i].copy_(row_bank[cid][0])
                staged_sc[i].copy_(row_bank[cid][1])

        emb = torch.empty((8, h), dtype=torch.bfloat16)
        op_q4_0_hybrid_embed_dequant_bf16(cache.qs, cache.scales, staged_qs, staged_sc, hit_slots, cold_ids, emb, 64)
        op_q4_0_gpu_cache_insert(cold_ids, staged_qs, staged_sc, cache.qs, cache.scales, cache.tags, cache.rr, 8, h, 16)

        # RMSNorm + VisionState.inject (exact decoder.py sequence)
        rms = (emb.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
        partial = (emb.float() * rms).to(torch.bfloat16)
        pre_inject_text0 = partial[0].clone()
        pre_inject_text4 = partial[4].clone()
        pre_inject_text5 = partial[5].clone()

        requests = DeviceRequestState.allocate(device, vocab_size=v, capacity=2)
        inputs = SingleTableBatchInputs.allocate(8, 4, device, capacity=2)
        vision_prefill = PrefillVisionInputs.allocate(8, device)
        vision_state = VisionState(
            inputs, vision_prefill, requests, image_token=IMAGE_TOKEN_ID, features=16, hidden=h, image_slots=1
        )
        inputs.row_slot_ids[0] = 0
        inputs.row_generations[0] = 1
        requests.generation[0] = 1
        vision_state.generation[0] = 1
        vision_state.count[0] = 3
        vision_prefill.vision_feature_slot[0] = 0
        vision_prefill.vision_token_indices.copy_(torch.tensor([-1, 0, 1, 2, -1, -1, -1, -1], dtype=torch.int32))
        vis_feats = torch.randn((3, h), generator=g, dtype=torch.bfloat16)
        vision_state.arena[0, :3].copy_(vis_feats)

        assert bool(vision_state.validate_prefill(raw_token_ids, torch.tensor([6], dtype=torch.int32)))
        dummy_meta = Metadata(
            token_ids=raw_token_ids,
            sample_indices=torch.tensor([5]),
            query_start_loc=torch.tensor([0, 6], dtype=torch.int32),
            state_rows=torch.tensor([1]),
            starts=torch.tensor([0]),
            lengths=torch.tensor([6], dtype=torch.int32),
            requests=torch.zeros(8, dtype=torch.int64),
            positions=positions,
            page_table=torch.zeros((1, 4), dtype=torch.int32),
            token_page_table=torch.zeros((8, 4), dtype=torch.int32),
            live_counts=torch.tensor([6, 1], dtype=torch.int32),
            max_query_tokens=8,
        )
        vision_state.inject(dummy_meta, partial)
        partial = torch.where((positions >= 0)[:, None], partial, torch.zeros_like(partial))

        _assert_bf16_bit_exact(partial[1:4], vis_feats)
        _assert_bf16_bit_exact(partial[0], pre_inject_text0)
        _assert_bf16_bit_exact(partial[4], pre_inject_text4)
        _assert_bf16_bit_exact(partial[5], pre_inject_text5)
        assert float(partial[6:].abs().max().item()) == 0.0


@pytest.mark.parametrize("concurrency", [1, 2])
@pytest.mark.parametrize("enable_vision", [True, False])
@pytest.mark.parametrize("chunk", [512, 2048, 4096])
@pytest.mark.parametrize("slots", [0, 8192, 16384])
def test_v42_planner_rank_costs_and_weights_bytes_accounting(
    concurrency: int,
    enable_vision: bool,
    chunk: int,
    slots: int,
):
    """Verify exact VRAM / RankCosts / Plan accounting across C1/C2, Vision/Text-Only, and 512/2K/4K chunks."""
    base_argv = [
        "--max-concurrency",
        str(concurrency),
        "--prefill-chunk-size",
        str(chunk),
        "--moe-weight-layout",
        "b4b_10",
        "--draft-kv-mode",
        "ring_all",
        "--tailskip",
        "auto",
        "--mtp-draft-tokens",
        "5",
        "--speculative-token-capacity",
        "8",
    ]
    if enable_vision:
        base_argv.extend(["--image-concurrency", "1"])
    else:
        base_argv.append("--no-vision")

    res_resident = _resolve_cli(base_argv)
    argv_offload = [*base_argv, "--offload-embed-disk"]
    if slots > 0:
        argv_offload.extend(["--embed-gpu-cache-slots", str(slots)])
    res_offload = _resolve_cli(argv_offload)

    ckpt = RECIPE.checkpoints[0]
    w_resident = RECIPE.weights_bytes(ckpt, 1, res_resident)
    w_offload = RECIPE.weights_bytes(ckpt, 1, res_offload)
    qs_b, sc_b = q4_0_embed_row_bytes(2304)
    expected_offload_delta = 200_058 * (qs_b + sc_b)  # 259,275,168 B (247.26 MiB)
    assert w_resident - w_offload == expected_offload_delta

    ctx_res = ParameterContext(recipe=RECIPE, checkpoint=ckpt, root=res_resident, defaults=RECIPE.parameters)
    ctx_off = ParameterContext(recipe=RECIPE, checkpoint=ckpt, root=res_offload, defaults=RECIPE.parameters)
    costs_res = res_resident.adjust_rank_costs(RECIPE.ranks[1], ctx_res)
    costs_off = res_offload.adjust_rank_costs(RECIPE.ranks[1], ctx_off)

    expected_cache_b = embed_gpu_cache_bytes(slots, 2304)
    if slots == 8192:
        assert expected_cache_b == 10_651_648
    elif slots == 16384:
        assert expected_cache_b == 21_303_296
    assert costs_off.graph_bytes - costs_res.graph_bytes == expected_cache_b
    assert costs_off.page_bytes == 1_638_400

    # End-to-end Ignition planner fit check on synthetic 8 GiB SM87 Jetson Orin Nano GPU.
    jetson_gpu = Gpu(
        index=0,
        name="Orin",
        uuid="GPU-00000000-0000-0000-0000-000000000087",
        total_bytes=8_326_324_224,
        free_bytes=7_850_000_000,
        capability=(8, 7),
        integrated=True,
    )
    plan_res = plan_fit(RECIPE, ckpt, (jetson_gpu,), parameters=res_resident)
    plan_off = plan_fit(RECIPE, ckpt, (jetson_gpu,), parameters=res_offload)
    assert plan_res.fixed_bytes - plan_off.fixed_bytes == expected_offload_delta - expected_cache_b
    assert plan_off.pages > plan_res.pages


def test_embed_gpu_cache_slots_rejects_invalid_combinations():
    with pytest.raises(UsageError, match="--offload-embed-disk"):
        _resolve_cli(["--max-concurrency", "2", "--embed-gpu-cache-slots", "16384"])
    for bad in ("1", "2", "3", "5", "12288", "524288"):
        with pytest.raises(UsageError, match="power of 2"):
            _resolve_cli(["--offload-embed-disk", "--embed-gpu-cache-slots", bad])


def test_lookup_int32_and_int64_dtype_parity_and_trailing_padding():
    tags = torch.zeros((4, 4), dtype=torch.int32)
    s0 = _cpu_embed_cache_set(0, 3)
    s9 = _cpu_embed_cache_set(9, 3)
    tags[s0, 1] = 1
    tags[s9, 3] = 10

    ids_i32 = torch.tensor([0, 9, 15, -1, 100], dtype=torch.int32)
    ids_i64 = ids_i32.to(torch.int64)
    c32 = torch.full((8,), 999, dtype=torch.int64)
    h32 = torch.full((5,), 999, dtype=torch.int32)
    c64 = torch.full((8,), 999, dtype=torch.int64)
    h64 = torch.full((5,), 999, dtype=torch.int32)
    op_q4_0_gpu_cache_lookup(ids_i32, tags, c32, h32, 32, 4)
    op_q4_0_gpu_cache_lookup(ids_i64, tags, c64, h64, 32, 4)
    assert torch.equal(c32, c64) and torch.equal(h32, h64)
    assert h32.tolist() == [s0 * 4 + 1, s9 * 4 + 3, -1, -1, -1]
    assert c32.tolist() == [-1, -1, 15, -1, -1, -1, -1, -1]
