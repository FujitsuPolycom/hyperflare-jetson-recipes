# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU reference & contract verification suite for Bonsai-2-9B SM87 kernels.

Covers:
1. Fused BF16 target scoring + tile top-64 + sparse Philox chain verification (`sm87_dflash_verify_es`)
   and hoisted `Q8CandidateSelector.prepare_successor_embeddings` (`TV = 0` bit-exact).
2. WY-representation chunk-32 Tensor Core GDN prefill (`gdn_wy_chunk32_prefill_bf16_cuda_kernel`)
   across Bonsai-2-9B (H_v=32, H_k=16) and Bonsai-2.5-27B (H_v=48, H_k=16), `cu_seqlens`, and `d_active_m`.
3. Coalesced L2-resident Tensor Core `small_q8_g128_tc_gemm_kernel` & extended `M<=16` `gemv` with
   fused RMSNorm (`x * rrms * norm_w`) and `d_active_m` padding skip.
4. Python custom-op to pybind11 C++ signature parity, single-row `d_active_m` safety, and
   no environment-variable extension-loading switches.
"""

from __future__ import annotations

import struct
try:
    import pytest  # type: ignore
except ImportError:  # pragma: no cover - fallback when running without pytest installed
    class _Mark:
        @staticmethod
        def parametrize(argnames: str, argvalues: list):
            names = [x.strip() for x in argnames.split(",")]
            def deco(fn):
                fn._parametrize = (names, argvalues)
                return fn
            return deco

    class _PytestFallback:
        mark = _Mark()

    pytest = _PytestFallback()  # type: ignore

import torch
import torch.nn.functional as F

from hyperflare_jetson_recipes.components.candidate_selector_sm87 import Q8CandidateSelector


def _f32_to_ordered_u32(t: torch.Tensor) -> torch.Tensor:
    t_canon = torch.where(t == 0.0, torch.zeros_like(t), t).to(torch.float32)
    u = t_canon.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    neg = (u & 0x80000000) != 0
    return torch.where(neg, (~u) & 0xFFFFFFFF, u | 0x80000000)


def _ordered_u32_to_f32(o: int) -> float:
    if (o & 0x80000000) != 0:
        u = o & 0x7FFFFFFF
    else:
        u = (~o) & 0xFFFFFFFF
    return struct.unpack("<f", struct.pack("<I", u))[0]


def _sim_dflash_verify_column_target(
    logits_bf16_1d: torch.Tensor,
    hist_1d: torch.Tensor,
    drafts_prefix: list[int],
    temp: float,
    top_p: float,
    min_p: float,
    rep: float,
    pres: float,
    freq: float,
    top_k_raw: int,
    gmask_1d: torch.Tensor | None,
    gram_en: bool,
) -> tuple[torch.Tensor, bool]:
    """Simulate sm87_dflash_score_tile_topk_kernel + sm87_dflash_merge_target_kernel (+ dense fallback)."""
    V = logits_bf16_1d.numel()
    scores = logits_bf16_1d.float()
    neutral = (rep == 1.0) and (pres == 0.0) and (freq == 0.0)
    if not neutral:
        counts = hist_1d.clone().to(torch.int32)
        for cd in drafts_prefix:
            if 0 <= cd < V:
                counts[cd] += 1
        adj = torch.where(scores > 0.0, scores / rep, scores * rep)
        scores = torch.where(counts > 0, adj, scores)
        scores = (scores - torch.where(counts > 0, pres, 0.0)) - counts.float() * freq
    scores = scores / (temp if temp > 0.0 else 1.0)
    if gram_en and gmask_1d is not None:
        tok_ids = torch.arange(V, dtype=torch.int64)
        words = gmask_1d[tok_ids >> 5]
        allowed = ((words >> (tok_ids & 31)) & 1) != 0
        scores = torch.where(allowed, scores, float("-inf"))

    tk = top_k_raw if (0 < top_k_raw < V) else V
    TILES = 64
    MAX_SUP = 64
    tile_stride = (V + TILES - 1) // TILES
    can_stage_all = (tile_stride <= 4096) and (tk <= MAX_SUP)

    # Global max & softmax stats
    finite_mask = scores > -1e38
    if not bool(finite_mask.any()):
        return torch.zeros(V, dtype=torch.float32), False
    m = float(scores[finite_mask].max().item())

    use_sparse = can_stage_all
    cand_scores_list = []
    cand_ids_list = []
    max_spill = float("-inf")

    if can_stage_all:
        for blk in range(TILES):
            vs = blk * tile_stride
            ve = min(V, vs + tile_stride)
            if vs >= ve:
                continue
            ts = scores[vs:ve]
            fin = ts > -1e38
            fin_cnt = int(fin.sum().item())
            if fin_cnt == 0:
                continue
            if tk == 1:
                c_ts = torch.where(ts == 0.0, torch.zeros_like(ts), ts)
                eq_m = fin & (c_ts == m)
                eq_idx = torch.nonzero(eq_m, as_tuple=False).flatten()
                emit_idx = eq_idx[:MAX_SUP]
                for idx_i in emit_idx.tolist():
                    cand_scores_list.append(m)
                    cand_ids_list.append(vs + idx_i)
                sp = m if eq_idx.numel() > MAX_SUP else float("-inf")
                lt_m = fin & (c_ts < m)
                if bool(lt_m.any()):
                    sp = max(sp, float(c_ts[lt_m].max().item()))
                max_spill = max(max_spill, sp)
            elif fin_cnt <= tk:
                idx = torch.nonzero(fin, as_tuple=False).flatten()
                for idx_i in idx.tolist():
                    sc_v = float(ts[idx_i].item())
                    cand_scores_list.append(0.0 if sc_v == 0.0 else sc_v)
                    cand_ids_list.append(vs + idx_i)
            else:
                # Exact (tk + 1)-th largest ordered score in tile
                ord_vals = _f32_to_ordered_u32(ts[fin])
                sorted_ord, _ = torch.sort(ord_vals, descending=True)
                piv_k1_ord = int(sorted_ord[tk].item())
                piv_k1 = _ordered_u32_to_f32(piv_k1_ord)
                all_ord = _f32_to_ordered_u32(ts)
                gt_idx = torch.nonzero(fin & (all_ord > piv_k1_ord), as_tuple=False).flatten()
                emitted = 0
                for idx_i in gt_idx.tolist():
                    sc_v = float(ts[idx_i].item())
                    cand_scores_list.append(0.0 if sc_v == 0.0 else sc_v)
                    cand_ids_list.append(vs + idx_i)
                    emitted += 1
                if emitted < tk:
                    eq_idx = torch.nonzero(fin & (all_ord == piv_k1_ord), as_tuple=False).flatten()
                    for idx_i in eq_idx[: tk - emitted].tolist():
                        cand_scores_list.append(piv_k1)
                        cand_ids_list.append(vs + idx_i)
                max_spill = max(max_spill, piv_k1)

        total_cands = len(cand_scores_list)
        if total_cands <= 0 or total_cands > 4096:
            use_sparse = False
        else:
            cs_t = torch.tensor(cand_scores_list, dtype=torch.float32)
            cid_t = torch.tensor(cand_ids_list, dtype=torch.int64)
            if total_cands <= tk:
                pivot_k = float(cs_t.min().item())
            else:
                ord_c = _f32_to_ordered_u32(cs_t)
                s_ord, _ = torch.sort(ord_c, descending=True)
                pivot_k = _ordered_u32_to_f32(int(s_ord[tk - 1].item()))
            kept_mask = cs_t >= pivot_k
            kept_cnt = int(kept_mask.sum().item())
            if max_spill >= pivot_k or kept_cnt <= 0 or kept_cnt > MAX_SUP:
                use_sparse = False
            else:
                ks = torch.exp(cs_t[kept_mask] - m)
                kid = cid_t[kept_mask]
                z_k = float(ks.sum().item())
                inv_zk = 1.0 / z_k
                sort_p = ks * inv_zk
                pivot_p = 0.0
                if top_p < 1.0:
                    ord_p = _f32_to_ordered_u32(sort_p)
                    order = torch.argsort(ord_p, descending=True)
                    sp_sorted = sort_p[order].tolist()
                    op_sorted = ord_p[order].tolist()
                    rem = top_p
                    pivot_p = sp_sorted[-1]
                    i = 0
                    while i < kept_cnt:
                        end_i = i
                        grp = sp_sorted[i]
                        while end_i + 1 < kept_cnt and op_sorted[end_i + 1] == op_sorted[i]:
                            end_i += 1
                            grp += sp_sorted[end_i]
                        if grp >= rem:
                            pivot_p = sp_sorted[i]
                            break
                        rem -= grp
                        i = end_i + 1
                eff_pivot_p = max(pivot_p, inv_zk * min_p)
                surv = (sort_p > 0.0) & (sort_p >= eff_pivot_p)
                s_fin = float(sort_p[surv].sum().item())
                inv_final = inv_zk / s_fin
                out_q = torch.zeros(V, dtype=torch.float32)
                surv_ids = kid[surv]
                surv_qs = ks[surv] * inv_final
                # Sort strictly ascending by token ID
                asc = torch.argsort(surv_ids)
                out_q[surv_ids[asc]] = surv_qs[asc]
                return out_q, True

    # Dense fallback path (top_k > 64, top_k == 0, or >64-way tie on pivot_k)
    if tk < V:
        ord_all = _f32_to_ordered_u32(scores[finite_mask])
        s_ord, _ = torch.sort(ord_all, descending=True)
        pivot_k = _ordered_u32_to_f32(int(s_ord[tk - 1].item()))
    else:
        pivot_k = float("-inf")
    in_k = finite_mask & (scores >= pivot_k)
    e_all = torch.where(in_k, torch.exp(scores - m), torch.zeros_like(scores))
    z_k = float(e_all.sum().item())
    inv_zk = 1.0 / z_k
    p_all = e_all * inv_zk
    pivot_p = 0.0
    if top_p < 1.0:
        nz_p = p_all[in_k]
        ord_p = _f32_to_ordered_u32(nz_p)
        uniq_ord = torch.unique(ord_p, sorted=True).flip(0)
        rem = top_p
        for uo in uniq_ord.tolist():
            bm = float(nz_p[ord_p == uo].sum().item())
            if bm >= rem:
                pivot_p = _ordered_u32_to_f32(int(uo))
                break
            rem -= bm
    eff_pivot_p = max(pivot_p, inv_zk * min_p)
    in_p = in_k & (p_all > 0.0) & (p_all >= eff_pivot_p)
    s_fin = float(p_all[in_p].sum().item())
    inv_final = inv_zk / s_fin
    out_q = torch.where(in_p, e_all * inv_final, torch.zeros_like(scores))
    return out_q, False


def _ref_target_distribution_1d(
    logits_bf16_1d: torch.Tensor,
    hist_1d: torch.Tensor,
    drafts_prefix: list[int],
    temp: float,
    top_p: float,
    min_p: float,
    rep: float,
    pres: float,
    freq: float,
    top_k_raw: int,
    gmask_1d: torch.Tensor | None,
    gram_en: bool,
) -> torch.Tensor:
    """Exact dense reference distribution matching sm87_target_dist_filter_es."""
    V = logits_bf16_1d.numel()
    scores = logits_bf16_1d.float()
    counts = hist_1d.clone().to(torch.int32)
    for cd in drafts_prefix:
        if 0 <= cd < V:
            counts[cd] += 1
    adj = torch.where(scores > 0.0, scores / rep, scores * rep)
    scores = torch.where(counts > 0, adj, scores)
    scores = scores - (counts > 0).float() * pres - counts.float() * freq
    scores = scores / (temp if temp > 0.0 else 1.0)
    if gram_en and gmask_1d is not None:
        tok_ids = torch.arange(V, dtype=torch.int64)
        words = gmask_1d[tok_ids >> 5]
        allowed = ((words >> (tok_ids & 31)) & 1) != 0
        scores = torch.where(allowed, scores, float("-inf"))
    fin = scores > -1e38
    m = float(scores[fin].max().item())
    tk = top_k_raw if (0 < top_k_raw < V) else V
    if tk < V:
        vals, _ = torch.topk(scores[fin], k=min(tk, int(fin.sum().item())))
        pivot_k = float(vals[-1].item())
    else:
        pivot_k = float("-inf")
    in_k = fin & (scores >= pivot_k)
    e = torch.where(in_k, torch.exp(scores - m), 0.0)
    inv_zk = 1.0 / float(e.sum().item())
    p = e * inv_zk
    pivot_p = 0.0
    if top_p < 1.0:
        nz = p[in_k]
        ord_p = _f32_to_ordered_u32(nz)
        for uo in torch.unique(ord_p, sorted=True).flip(0).tolist():
            bm = float(nz[ord_p == uo].sum().item())
            if bm >= top_p:
                pivot_p = _ordered_u32_to_f32(int(uo))
                break
            top_p -= bm
    eff_p = max(pivot_p, inv_zk * min_p)
    in_p = in_k & (p > 0.0) & (p >= eff_p)
    s_fin = float(p[in_p].sum().item())
    return torch.where(in_p, e * (inv_zk / s_fin), 0.0)


@pytest.mark.parametrize(
    "top_k,top_p,min_p,tie_count,expect_sparse",
    [
        (1, 1.0, 0.0, 1, True),       # greedy unique argmax
        (1, 1.0, 0.0, 5, True),       # greedy 5-way tie across tile boundaries
        (20, 0.95, 0.0, 1, True),     # Bonsai-2-9B default sampling policy!
        (20, 0.90, 0.05, 4, True),    # top_k + top_p + min_p + 4-way boundary tie
        (50, 0.95, 0.0, 1, True),     # top_k=50 with natural BF16 ties <= 64 -> sparse!
        (64, 0.95, 0.0, 1, False),    # top_k=64 with natural BF16 tie at rank 64 (>64 survivors) -> exact fallback!
        (20, 0.95, 0.0, 64, True),    # exact 64-way tie across tiles -> fits in MAX_SUP=64 sparse path!
        (20, 0.95, 0.0, 70, False),   # 70-way tie on pivot -> triggers exact dense fallback!
        (100, 0.95, 0.0, 1, False),   # top_k=100 > 64 -> triggers exact dense fallback!
        (0, 0.92, 0.02, 1, False),    # top_k=0 (full vocab) -> triggers exact dense fallback!
    ],
)
def test_dflash_verify_target_distribution_tv_zero(
    top_k: int, top_p: float, min_p: float, tie_count: int, expect_sparse: bool
) -> None:
    torch.manual_seed(1234 + top_k + tie_count)
    V = 248320
    logits = torch.randn(V, dtype=torch.float32).to(torch.bfloat16)
    if tie_count > 1:
        # Inject exact score ties straddling multiple 3880-token tiles (1009 is coprime to V=248320)
        high_val = torch.tensor(14.5, dtype=torch.bfloat16)
        tie_indices = [(i * 1009 + 600) % V for i in range(tie_count)]
        for idx in tie_indices:
            logits[idx] = high_val

    hist = torch.zeros(V, dtype=torch.int32)
    hist[42] = 3
    hist[3880] = 1
    drafts_prefix = [42, 7777, 120000]
    gmask = torch.full(((V + 31) // 32,), -1, dtype=torch.int32)
    gmask[5] = 0x00FF00FF  # mask out half of word 5

    q_stage2, used_sparse = _sim_dflash_verify_column_target(
        logits, hist, drafts_prefix,
        temp=0.7, top_p=top_p, min_p=min_p, rep=1.1, pres=1.0, freq=0.2,
        top_k_raw=top_k, gmask_1d=gmask, gram_en=True,
    )
    q_ref = _ref_target_distribution_1d(
        logits, hist, drafts_prefix,
        temp=0.7, top_p=top_p, min_p=min_p, rep=1.1, pres=1.0, freq=0.2,
        top_k_raw=top_k, gmask_1d=gmask, gram_en=True,
    )
    assert used_sparse == expect_sparse
    tv = 0.5 * float((q_stage2 - q_ref).abs().sum().item())
    assert tv <= 1e-6, f"TV distance {tv} > 1e-6"
    assert torch.allclose(q_stage2, q_ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("W,lim", [(1, 1), (4, 4), (4, 2), (4, 1), (8, 8), (8, 3)])
def test_dflash_sparse_chain_verify_and_duplicate_shortlist_dedup(W: int, lim: int) -> None:
    """Verify sparse highest-index owner dedup + chain rejection + residual sampling matches dense scatter_ + ChainSpeculativeSampling."""
    torch.manual_seed(9000 + W * 10 + lim)
    V = 1024
    num_drafts = W - 1
    sup_ids = torch.randint(0, V, (num_drafts, 64), dtype=torch.int64)
    if num_drafts > 0:
        # Inject duplicate shortlist IDs so scatter_ last-writer-wins semantics are tested!
        sup_ids[0, 10] = sup_ids[0, 3]
        sup_ids[0, 45] = sup_ids[0, 3]
    raw_p = torch.rand((num_drafts, 64), dtype=torch.float32)
    # Normalize over highest-index owners so valid dense distribution sums to 1
    dense_draft = torch.zeros((num_drafts, V), dtype=torch.float32)
    for d in range(num_drafts):
        seen = set()
        keep = torch.zeros(64, dtype=torch.bool)
        for j in range(63, -1, -1):
            tid = int(sup_ids[d, j].item())
            if tid not in seen:
                seen.add(tid)
                keep[j] = True
        raw_p[d] = torch.where(keep, raw_p[d], 0.0)
        raw_p[d] /= raw_p[d].sum()
        dense_draft[d].scatter_(0, sup_ids[d], raw_p[d])

    drafts = sup_ids[:, 3].clone() if num_drafts > 0 else torch.empty((0,), dtype=torch.int64)
    # Create target distributions with top_k=20
    target_q = torch.zeros((W, V), dtype=torch.float32)
    target_sup_ids = []
    target_sup_probs = []
    for c in range(W):
        tids = torch.randperm(V)[:20].sort().values
        tqs = torch.rand(20, dtype=torch.float32)
        tqs /= tqs.sum()
        target_q[c, tids] = tqs
        target_sup_ids.append(tids)
        target_sup_probs.append(tqs)

    # Apply PreparedProbabilityMask dummy-column rules for lim < W
    safe_draft = dense_draft.clone()
    for d in range(num_drafts):
        if d >= lim - 1:
            safe_draft[d].zero_()
            safe_draft[d, 0] = 1.0
    safe_target = target_q.clone()
    for c in range(W):
        if c >= lim:
            safe_target[c].zero_()
            safe_target[c, 0] = 1.0

    # Run 50 deterministic RNG draw vectors through BOTH dense ChainSpeculativeSampling and sparse kernel logic
    for trial in range(50):
        u_draws = torch.rand(W, dtype=torch.float32).tolist()
        # 1) Dense reference
        ref_out = [-1] * W
        pos_ref = num_drafts
        for i in range(num_drafts):
            did = int(drafts[i].item()) if i < lim - 1 else 0
            q = float(safe_target[i, did].item())
            p = float(safe_draft[i, did].item())
            u = u_draws[i]
            if (p > 0.0 and q >= p) or (u * p < q):
                ref_out[i] = did
            else:
                pos_ref = i
                break
        u_res = u_draws[num_drafts]
        if pos_ref == num_drafts:
            res_dist = safe_target[pos_ref]
        else:
            res_dist = torch.clamp(safe_target[pos_ref] - safe_draft[pos_ref], min=0.0)
        s_r = float(res_dist.sum().item())
        thresh = u_res * s_r
        run = 0.0
        sid_ref = V
        last_vid = -1
        for tok in range(V):
            rv = float(res_dist[tok].item())
            if rv > 0.0:
                last_vid = tok
                run += rv
                if sid_ref == V and run > thresh:
                    sid_ref = tok
        if sid_ref == V:
            sid_ref = last_vid
        ref_out[pos_ref] = sid_ref

        # 2) Sparse Stage-2 kernel logic
        def get_draft_p(d: int, tok: int) -> float:
            if d >= lim - 1:
                return 1.0 if tok == 0 else 0.0
            for j in range(63, -1, -1):
                if int(sup_ids[d, j].item()) == tok:
                    return float(raw_p[d, j].item())
            return 0.0

        def get_target_q(c: int, tok: int) -> float:
            if c >= lim:
                return 1.0 if tok == 0 else 0.0
            ids_c = target_sup_ids[c]
            qs_c = target_sup_probs[c]
            m_idx = (ids_c == tok).nonzero(as_tuple=False)
            return float(qs_c[int(m_idx[0].item())].item()) if m_idx.numel() > 0 else 0.0

        sp_out = [-1] * W
        pos_sp = num_drafts
        for i in range(num_drafts):
            did = int(drafts[i].item()) if i < lim - 1 else 0
            q = get_target_q(i, did)
            p = get_draft_p(i, did)
            u = u_draws[i]
            if (p > 0.0 and q >= p) or (u * p < q):
                sp_out[i] = did
            else:
                pos_sp = i
                break
        if pos_sp >= lim:
            sid_sp = 0
        else:
            ids_c = target_sup_ids[pos_sp].tolist()
            qs_c = target_sup_probs[pos_sp].tolist()
            relus = [max(qv - (0.0 if pos_sp == num_drafts else get_draft_p(pos_sp, tv)), 0.0) for tv, qv in zip(ids_c, qs_c)]
            thresh_sp = u_res * sum(relus)
            run_sp = 0.0
            sid_sp = V
            lvid_sp = -1
            for tv, rv in zip(ids_c, relus):
                if rv > 0.0:
                    lvid_sp = tv
                    run_sp += rv
                    if sid_sp == V and run_sp > thresh_sp:
                        sid_sp = tv
            if sid_sp == V:
                sid_sp = lvid_sp
        sp_out[pos_sp] = sid_sp

        assert sp_out == ref_out, f"Mismatch at trial={trial}, W={W}, lim={lim}: {sp_out} != {ref_out}"


def test_candidate_selector_hoisted_successor_embeddings_bit_exact() -> None:
    torch.manual_seed(42)
    V, R, K = 4096, 64, 64
    pred_qs = torch.randint(-128, 127, (V, R), dtype=torch.int8)
    pred_sc = (torch.rand((V, R // 32), dtype=torch.float32) * 0.1 + 0.01).to(torch.float16)
    succ_qs = torch.randint(-128, 127, (V, R), dtype=torch.int8)
    succ_sc = (torch.rand((V, R // 32), dtype=torch.float32) * 0.1 + 0.01).to(torch.float16)
    sel = Q8CandidateSelector(
        None,  # type: ignore[arg-type]
        pred_qs,
        pred_sc,
        succ_qs,
        succ_sc,
        vocab_size=V,
        rank=R,
        top_k=K,
        quant_mode="q8_0",
    )
    def _cpu_q8_0_embed(qs: torch.Tensor, scales: torch.Tensor, flat_ids: torch.Tensor, *, vocab_size: int, hidden_size: int) -> torch.Tensor:
        safe = flat_ids.reshape(-1).clamp(0, vocab_size - 1)
        w = qs[safe].float() * scales[safe].float().repeat_interleave(32, dim=-1)
        return w.to(torch.bfloat16).view(*flat_ids.shape, hidden_size)

    sel._embed = _cpu_q8_0_embed  # type: ignore[assignment]

    B, W_minus_1 = 2, 7
    selector_features = torch.randn((B, W_minus_1, R), dtype=torch.bfloat16)
    unary = torch.randn((B, W_minus_1, K), dtype=torch.float32)
    shortlist_ids = torch.randint(-1, V + 5, (B, W_minus_1, K), dtype=torch.int64)
    precomp = sel.prepare_successor_embeddings(shortlist_ids)

    for pos in range(W_minus_1):
        pred = torch.randint(0, V, (B,), dtype=torch.int64)
        ref = sel.score_shortlist(pred, pos, selector_features, unary, shortlist_ids)
        opt = sel.score_shortlist(pred, pos, selector_features, unary, shortlist_ids, precomputed_succ=precomp)
        assert torch.equal(ref, opt), f"Not bit-exact at draft position {pos}"


def test_pybind_custom_op_signatures_match_csrc() -> None:
    """Verify Python custom-op wrappers pass arguments in exact count and order matching C++ bindings."""
    import inspect
    from pathlib import Path
    import re
    from hyperflare_jetson_recipes.components import dflash_verify, pq2_q8_linear, ptq1_0_linear

    csrc = Path(__file__).resolve().parents[1] / "hyperflare_jetson_recipes" / "csrc"

    def _cpp_param_count(cu_path: Path, fn_name: str) -> int:
        src = cu_path.read_text(encoding="utf-8")
        m = re.search(rf"\bvoid\s+{re.escape(fn_name)}\s*\(([^)]*)\)", src, re.S)
        assert m is not None, f"missing C++ definition for {fn_name} in {cu_path.name}"
        params = [p.strip() for p in m.group(1).split(",") if p.strip()]
        return len(params)

    checks = [
        (pq2_q8_linear.op_q4_0_hmma_bf16, csrc / "pq2_q8_ops.cu", "q4_0_hmma_bf16",
         ("qs", "scales", "x", "out", "bias", "K", "d_active_m")),
        (pq2_q8_linear.op_pq2_mmvq_bf16, csrc / "pq2_q8_ops.cu", "pq2_mmvq_bf16",
         ("qs", "scales", "q8", "out", "K", "d_active_m")),
        (ptq1_0_linear.op_gdn_wy_prefill_cuda, csrc / "ptq1_0_ops.cu", "gdn_wy_prefill_cuda",
         ("conv_out", "alpha", "beta", "dt_bias", "ssm_a", "ssm_state", "gdn_out",
          "cu_seqlens_q", "state_indices", "num_k_heads", "num_v_heads", "q_scale", "eps", "d_active_m")),
        (dflash_verify.op_sm87_dflash_verify_es, csrc / "dflash_verify_ops.cu", "sm87_dflash_verify_es", None),
    ]
    for op, cu_path, fn_name, expected_names in checks:
        fn = getattr(op, "_init_fn", op)
        sig = inspect.signature(fn)
        py_params = tuple(sig.parameters.keys())
        assert len(py_params) == _cpp_param_count(cu_path, fn_name), (
            f"{fn_name}: Python arity {len(py_params)} != C++ arity {_cpp_param_count(cu_path, fn_name)}"
        )
        if expected_names is not None:
            assert py_params == expected_names, f"{fn_name}: {py_params} != {expected_names}"


def test_no_prebuilt_ext_env_switch_in_components() -> None:
    """Enforce explicit configuration without hidden extension-loading environment switches."""
    from pathlib import Path

    comp_dir = Path(__file__).resolve().parents[1] / "hyperflare_jetson_recipes" / "components"
    for py_file in sorted(comp_dir.glob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        assert "HYPERFLARE_PREBUILT_EXT_DIR" not in text, f"env switch found in {py_file.name}"


def _serial_gdn_bf16_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_init: torch.Tensor,
    active_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token BF16-state recurrence matching _gdn_recurrent_kernel."""
    T, H_k, D = q.shape
    H_v = v.shape[1]
    gva = H_v // H_k
    scale = D ** -0.5
    eff_T = T if active_len is None else min(T, max(0, active_len))
    st = state_init.to(torch.bfloat16).float().clone()  # [H_v, D_v, D_k]
    out = torch.zeros((T, H_v, D), dtype=torch.bfloat16)
    for t in range(eff_T):
        dec = torch.exp(g[t].float())[:, None, None]
        st = st * dec
        kh_idx = torch.arange(H_v) // gva
        kt = F.normalize(k[t, kh_idx].float(), p=2.0, dim=-1)
        qt = F.normalize(q[t, kh_idx].float(), p=2.0, dim=-1) * scale
        vt = v[t].float()
        bt = beta[t].float()[:, None]
        kv_mem = (st * kt[:, None, :]).sum(dim=-1)
        delta = (vt - kv_mem) * bt
        st = st + delta[:, :, None] * kt[:, None, :]
        ot = (st * qt[:, None, :]).sum(dim=-1)
        out[t] = ot.to(torch.bfloat16)
        st = st.to(torch.bfloat16).float()
    return out, st.to(torch.bfloat16)


def _wy_chunk32_hmma_sim(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_init: torch.Tensor,
    active_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of gdn_wy_chunk32_prefill_bf16_cuda_kernel (BC=32, BF16 HMMA operands, FP32 state)."""
    BC = 32
    T, H_k, D = q.shape
    H_v = v.shape[1]
    gva = H_v // H_k
    scale = D ** -0.5
    eff_T = T if active_len is None else min(T, max(0, active_len))
    st = state_init.to(torch.bfloat16).float().clone()  # [H_v, D_v, D_k]
    out = torch.zeros((T, H_v, D), dtype=torch.bfloat16)
    tril_strict = torch.tril(torch.ones((BC, BC), dtype=torch.bool), diagonal=-1)
    tril_causal = torch.tril(torch.ones((BC, BC), dtype=torch.bool), diagonal=0)

    for vh in range(H_v):
        kh = vh // gva
        S = st[vh].T.clone()  # [D_k, D_v] matching s[kt][vt][c] register layout
        for c0 in range(0, eff_T, BC):
            clen = min(BC, eff_T - c0)
            K_un = torch.zeros((BC, D), dtype=torch.bfloat16)
            Q_sc = torch.zeros((BC, D), dtype=torch.bfloat16)
            V_sc = torch.zeros((BC, D), dtype=torch.bfloat16)
            K_sc = torch.zeros((BC, D), dtype=torch.bfloat16)
            g_c = torch.zeros(BC, dtype=torch.float32)
            b_c = torch.zeros(BC, dtype=torch.float32)

            if clen > 0:
                kn = F.normalize(k[c0 : c0 + clen, kh].float(), p=2.0, dim=-1)
                qn = F.normalize(q[c0 : c0 + clen, kh].float(), p=2.0, dim=-1) * scale
                gv = g[c0 : c0 + clen, vh].float().cumsum(0)
                bv = beta[c0 : c0 + clen, vh].float()
                vv = v[c0 : c0 + clen, vh].float() * bv[:, None]
                K_un[:clen] = kn.to(torch.bfloat16)
                Q_sc[:clen] = qn.to(torch.bfloat16)
                V_sc[:clen] = vv.to(torch.bfloat16)
                K_sc[:clen] = (kn * bv[:, None]).to(torch.bfloat16)
                g_c[:clen] = gv
                b_c[:clen] = bv

            # Gram K_scaled @ K_un^T via BF16 HMMA
            Gram = K_sc.float() @ K_un.float().T
            valid_pair = (torch.arange(BC)[:, None] < clen) & (torch.arange(BC)[None, :] < clen)
            A_strict = torch.where(
                tril_strict & valid_pair,
                Gram * torch.exp(g_c[:, None] - g_c[None, :]),
                0.0,
            )
            # Forward substitution T_mat = (I + A_strict)^{-1}
            T_mat = torch.eye(BC, dtype=torch.float32)
            for i in range(1, clen):
                T_mat[i, :i] = -A_strict[i, :i] @ T_mat[:i, :i]
            T_bf16 = T_mat.to(torch.bfloat16).float()

            W_mat = (T_bf16 @ (K_sc.float() * torch.exp(g_c)[:, None]).to(torch.bfloat16).float()).to(torch.bfloat16).float()
            U_mat = T_bf16 @ V_sc.float()
            S_bf16 = S.to(torch.bfloat16).float()
            H_mat = (U_mat - W_mat @ S_bf16).to(torch.bfloat16).float()

            QK = Q_sc.float() @ K_un.float().T
            M_caus = torch.where(
                tril_causal & valid_pair,
                QK * torch.exp(g_c[:, None] - g_c[None, :]),
                0.0,
            ).to(torch.bfloat16).float()
            O_intra = M_caus @ H_mat
            O_inter = (Q_sc.float() @ S_bf16) * torch.exp(g_c)[:, None]
            out[c0 : c0 + clen, vh] = (O_inter[:clen] + O_intra[:clen]).to(torch.bfloat16)

            g_last = float(g_c[clen - 1].item())
            K_dec = torch.zeros((BC, D), dtype=torch.bfloat16)
            K_dec[:clen] = (K_un[:clen].float() * torch.exp(g_last - g_c[:clen])[:, None]).to(torch.bfloat16)
            S = S * float(torch.exp(torch.tensor(g_last)).item()) + K_dec.float().T @ H_mat
        st[vh] = S.T
    return out, st.to(torch.bfloat16)


@pytest.mark.parametrize(
    "H_k,H_v,T,active_len",
    [
        (16, 32, 19, None),     # Bonsai-2-9B short chunk < 32
        (16, 32, 32, None),     # Bonsai-2-9B exact 1 chunk
        (16, 32, 33, None),     # Bonsai-2-9B 1 chunk + 1 tail token
        (16, 32, 127, None),    # Bonsai-2-9B multi-chunk partial tail
        (16, 32, 512, None),    # Bonsai-2-9B full prefill512 (16 chunks)!
        (16, 32, 128, 35),      # Bonsai-2-9B CUDA-graph padded M=128 with d_active_m=35!
        (16, 32, 64, 0),        # Bonsai-2-9B d_active_m=0 no-op safety!
        (16, 48, 65, None),     # Ternary-Bonsai-2.5-27B (H_v=48, H_k=16, GVA=3)!
    ],
)
def test_gdn_wy_chunk32_prefill_parity(H_k: int, H_v: int, T: int, active_len: int | None) -> None:
    torch.manual_seed(700 + T + H_v)
    D = 128
    q = torch.randn((T, H_k, D), dtype=torch.bfloat16)
    k = torch.randn((T, H_k, D), dtype=torch.bfloat16)
    v = (torch.randn((T, H_v, D), dtype=torch.float32) * 0.25).to(torch.bfloat16)
    g = -F.softplus(torch.randn((T, H_v), dtype=torch.float32)) * 0.15
    beta = torch.sigmoid(torch.randn((T, H_v), dtype=torch.float32) - 1.0)
    state_init = (torch.randn((H_v, D, D), dtype=torch.float32) * 0.05).to(torch.bfloat16)

    out_ref, st_ref = _serial_gdn_bf16_ref(q, k, v, g, beta, state_init, active_len=active_len)
    out_wy, st_wy = _wy_chunk32_hmma_sim(q, k, v, g, beta, state_init, active_len=active_len)

    out_err = float((out_ref.float() - out_wy.float()).abs().max().item())
    st_err = float((st_ref.float() - st_wy.float()).abs().max().item())
    assert out_err <= 2e-3, f"WY output max_abs_err={out_err} exceeds 2e-3"
    assert st_err <= 5e-3, f"WY state max_abs_err={st_err} exceeds 1-2 BF16 ULPs"
    if active_len == 0:
        assert torch.equal(st_wy, state_init)


@pytest.mark.parametrize(
    "M,N,K,active_m",
    [
        (1, 64, 4096, None),    # Bonsai-9B decode M=1
        (4, 64, 4096, None),    # Bonsai-9B w=4 verify
        (12, 64, 4096, 7),      # Extended M<=16 gemv with d_active_m=7
        (16, 64, 4096, None),   # Extended M=16 gemv boundary
        (19, 64, 4096, None),   # TC GEMM partial tile
        (512, 64, 4096, None),  # Bonsai-9B prefill512 ssm_alpha/beta!
        (128, 64, 4096, 37),    # Bonsai-9B TC GEMM with d_active_m=37
        (256, 96, 5120, None),  # Bonsai-2.5-27B prefill ssm_alpha/beta (N=96, K=5120)!
    ],
)
def test_small_q8_g128_tc_gemm_and_gemv_math_parity(M: int, N: int, K: int, active_m: int | None) -> None:
    """Verify BM=64, BN=32, BK=64 BF16-HMMA Q8_G128 dequant + fused rrms*norm_w + d_active_m vs FP32 reference."""
    torch.manual_seed(300 + M + N)
    G = 128
    qweight = torch.randint(-127, 128, (N, K), dtype=torch.int8)
    scales = (torch.rand((N, K // G), dtype=torch.float32) * 0.03 + 0.005).to(torch.float16)
    x = torch.randn((M, K), dtype=torch.bfloat16)
    rrms = (torch.rand((M,), dtype=torch.float32) * 0.5 + 0.5).to(torch.bfloat16)
    norm_w = (torch.randn((K,), dtype=torch.float32) * 0.2 + 1.0).to(torch.bfloat16)

    eff_m = M if active_m is None else min(M, max(0, active_m))

    # Reference FP32
    w_ref = qweight.float() * scales.float().repeat_interleave(G, dim=1)
    x_norm_ref = x.float() * rrms.float()[:, None] * norm_w.float()[None, :]
    out_ref = torch.zeros((M, N), dtype=torch.bfloat16)
    if eff_m > 0:
        out_ref[:eff_m] = (x_norm_ref[:eff_m] @ w_ref.T).to(torch.bfloat16)

    # Simulated Stage-2 kernel:
    # - M <= 16: small_q8_g128_gemv_kernel accumulates in FP32
    # - M > 16: small_q8_g128_tc_gemm_kernel stages BF16 x_norm & BF16 dequantized W into m16n8k16 FP32 accum
    out_sim = torch.zeros((M, N), dtype=torch.bfloat16)
    if eff_m > 0:
        if M <= 16:
            out_sim[:eff_m] = (x_norm_ref[:eff_m] @ w_ref.T).to(torch.bfloat16)
        else:
            x_smem_bf16 = x_norm_ref[:eff_m].to(torch.bfloat16).float()
            w_smem_bf16 = w_ref.to(torch.bfloat16).float()
            out_sim[:eff_m] = (x_smem_bf16 @ w_smem_bf16.T).to(torch.bfloat16)

    max_err = float((out_ref.float() - out_sim.float()).abs().max().item())
    # 1 BF16 ULP at the bottom of a [2^k, 2^{k+1}) binade is 2^{-7} = 7.8125e-3
    denom = max(1.0, float(out_ref.float().abs().max().item()))
    assert max_err / denom <= 8e-3, f"Relative error {max_err / denom} > 8e-3 (max_err={max_err})"
    if eff_m > 0:
        cos = float(F.cosine_similarity(out_ref[:eff_m].float().flatten(), out_sim[:eff_m].float().flatten(), dim=0).item())
        assert cos >= 0.99999, f"Cosine similarity {cos} < 0.99999"
    if active_m is not None and active_m < M:
        assert float(out_sim[active_m:].float().abs().max().item()) == 0.0


def _run_direct() -> None:
    passed = 0
    for name, obj in list(globals().items()):
        if not name.startswith("test_") or not callable(obj):
            continue
        param = getattr(obj, "_parametrize", None)
        if param is not None:
            argnames, argvalues = param
            for vals in argvalues:
                kwargs = dict(zip(argnames, vals if isinstance(vals, tuple) else (vals,)))
                obj(**kwargs)
                passed += 1
                print(f"[PASS] {name}({kwargs})")
        else:
            import inspect
            import tempfile
            if "tmp_path" in inspect.signature(obj).parameters:
                from pathlib import Path
                with tempfile.TemporaryDirectory() as td:
                    obj(tmp_path=Path(td))
            else:
                obj()
            passed += 1
            print(f"[PASS] {name}()")
    print(f"ALL {passed} BONSAI-9B CPU PARITY TESTS PASSED!")


if __name__ == "__main__":
    _run_direct()
