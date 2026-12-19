// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 (ga10b) CUDA kernels for zero-dense-allocation fused BF16 target scoring
// and sparse-support Philox4x32-10 chain verification (op_sm87_dflash_verify_es):
//   - Parallel 64xBxW-CTA BF16 target scoring + tile top-64 extraction with exact
//     (tk+1)-th ordered spill bound and 0-pass top_k=1 fast path.
//   - Exact global top_k/top_p/min_p renormalization + ascending-ID support sort.
//   - Sparse highest-index-owner draft support deduplication and bit-exact
//     curandStatePhilox4_32_10_t chain rejection + residual sampling (TV = 0).
//   - Multi-CTA tiled zero-dense-allocation GPU-predicated fallback kernels for
//     top_k > 64 / top_k == 0 / >64-way score ties.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int WARP_SIZE = 32;

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off, WARP_SIZE));
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off, WARP_SIZE);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off, WARP_SIZE);
    }
    return val;
}

__device__ __forceinline__ bool is_finite_bits(const float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(const float x_raw) {
    const float x = (x_raw == 0.0f) ? 0.0f : x_raw; // canonicalize -0.0f == +0.0f
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(const uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return __uint_as_float(u);
}

__device__ __forceinline__ void update_max_softmax_idx(
    float & m, float & z, int & c_max, int & argmax_id, int & poisoned,
    const float val_raw, const int idx
) {
    const uint32_t bits = __float_as_uint(val_raw);
    if (bits == 0xFF800000u) return; // -INFINITY
    if ((bits & 0x7F800000u) == 0x7F800000u) { poisoned = 1; return; }
    const float val = (val_raw == 0.0f) ? 0.0f : val_raw;
    if (z <= 0.0f) {
        m = val; z = 1.0f; c_max = 1; argmax_id = idx;
        return;
    }
    if (val > m) {
        const float dm = m - val;
        z = (dm > -80.0f) ? (__expf(dm) * z + 1.0f) : 1.0f;
        m = val; c_max = 1; argmax_id = idx;
    } else if (val == m) {
        z += 1.0f;
        c_max += 1;
        if (idx < argmax_id) argmax_id = idx;
    } else {
        const float d = val - m;
        if (d > -80.0f) z += __expf(d);
    }
}

__device__ __forceinline__ void merge_max_softmax_idx(
    float & m, float & z, int & c_max, int & argmax_id, int & poisoned,
    const float om, const float oz, const int oc, const int oa, const int op
) {
    poisoned |= op;
    if (poisoned) return;
    if (oz <= 0.0f) return;
    if (z <= 0.0f) {
        m = om; z = oz; c_max = oc; argmax_id = oa;
        return;
    }
    if (om > m) {
        const float da = m - om;
        z = ((da > -80.0f) ? (__expf(da) * z) : 0.0f) + oz;
        m = om; c_max = oc; argmax_id = oa;
    } else if (om == m) {
        z += oz;
        c_max += oc;
        if (oa < argmax_id) argmax_id = oa;
    } else {
        const float db = om - m;
        if (db > -80.0f) z += __expf(db) * oz;
    }
}

__device__ __forceinline__ void warp_reduce_max_softmax_idx(
    float & m, float & z, int & c_max, int & argmax_id, int & poisoned
) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, m, off);
        const float oz = __shfl_xor_sync(0xFFFFFFFFu, z, off);
        const int oc   = __shfl_xor_sync(0xFFFFFFFFu, c_max, off);
        const int oa   = __shfl_xor_sync(0xFFFFFFFFu, argmax_id, off);
        const int op   = __shfl_xor_sync(0xFFFFFFFFu, poisoned, off);
        merge_max_softmax_idx(m, z, c_max, argmax_id, poisoned, om, oz, oc, oa, op);
    }
}


// ===========================================================================
// Fused BF16 Target Scoring + Sparse-Support Philox Chain Verify
//   - Eliminates dense [B, W, V] FP32 scores/target_probs/draft_probs
//     allocations (~11 MiB at w=4, ~22 MiB at w=8 -> 36 KiB/col workspace)
//   - Bit-identical score rounding (__fdiv_rn/__fmul_rn/__fsub_rn) and Philox4x32-10
//     ChainSpeculativeSampling sequence; 0-allocation multi-CTA fallback for tk>64 / tk==0.
// ===========================================================================
constexpr int DFLASH_TILES = 64;
constexpr int DFLASH_MAX_SUP = 64;
constexpr int DFLASH_FB_TILES = 16;
constexpr int DFLASH_FB_BINS = 2048;
constexpr int DFLASH_FB_MAX_CANDS = 4096;
constexpr uint64_t DFLASH_TARGET_RNG_DOMAIN = 0x4D54505F56455249ULL;

struct __align__(16) DFlashTileStat {
    float m;
    float z;
    int32_t c_max;
    int32_t argmax_id; // -1 if poisoned
    float spill_max;
    int32_t cand_cnt;  // -1 if tile > 4096
    int64_t pad;
};

struct __align__(16) DFlashColMeta {
    float m;
    float inv_zk;
    float pivot_k;
    float eff_pivot_p;
    float inv_final;
    int32_t sup_cnt;
    uint8_t col_valid;
    uint8_t col_ok;
    uint8_t use_sparse;
    uint8_t pad0;
};

struct __align__(16) DFlashFBColState {
    float z_k;
    float z_gt;
    float s_minp;
    float sum_gt;
    float rem_p;
    float sc_lo;
    float sc_hi;
    uint32_t chosen0;
    int32_t rem_k;
    uint32_t bin_cnt;
    uint32_t cand_cnt;
    uint32_t need_tk;
    uint32_t p_done;
    uint32_t pad[3];
};
static_assert(sizeof(DFlashFBColState) == 64, "DFlashFBColState must be 64B");

struct __align__(16) DFlashFBReqState {
    int32_t pos;
    float u_res;
    int32_t pad[2];
};
static_assert(sizeof(DFlashFBReqState) == 16, "DFlashFBReqState must be 16B");

__device__ __forceinline__ float * fb_hist_f32_ptr(float * tile_cs, const int rc) {
    return tile_cs + (int64_t)rc * (DFLASH_TILES * DFLASH_MAX_SUP);
}

__device__ __forceinline__ uint32_t * fb_hist_u32_ptr(float * tile_cs, const int rc) {
    return reinterpret_cast<uint32_t *>(tile_cs + (int64_t)rc * (DFLASH_TILES * DFLASH_MAX_SUP) + DFLASH_FB_BINS);
}

__device__ __forceinline__ float * fb_cands_ptr(float * tile_cs, const int rc) {
    return tile_cs + (int64_t)rc * (DFLASH_TILES * DFLASH_MAX_SUP);
}

__device__ __forceinline__ DFlashFBColState * fb_col_state_ptr(int32_t * tile_cid, const int rc) {
    return reinterpret_cast<DFlashFBColState *>(tile_cid + (int64_t)rc * (DFLASH_TILES * DFLASH_MAX_SUP));
}

__device__ __forceinline__ DFlashFBReqState * fb_req_state_ptr(int32_t * tile_cid, const int b, const int W) {
    return reinterpret_cast<DFlashFBReqState *>(tile_cid + (int64_t)(b * W) * (DFLASH_TILES * DFLASH_MAX_SUP) + 16);
}

__device__ __forceinline__ float * fb_res_tile_sum_ptr(int32_t * tile_cid, const int b, const int W) {
    return reinterpret_cast<float *>(tile_cid + (int64_t)(b * W) * (DFLASH_TILES * DFLASH_MAX_SUP) + 32);
}

__device__ __forceinline__ int32_t * fb_res_tile_last_ptr(int32_t * tile_cid, const int b, const int W) {
    return tile_cid + (int64_t)(b * W) * (DFLASH_TILES * DFLASH_MAX_SUP) + 96;
}

__device__ __forceinline__ void init_fb_col_state(
    const int rc,
    const float m,
    const float z,
    const int tk,
    const int V,
    const float tp,
    const float mp,
    DFlashColMeta * __restrict__ col_meta,
    float * __restrict__ tile_cs,
    int32_t * __restrict__ tile_cid,
    const int tid
) {
    const float inv_z = 1.0f / z;
    const bool inv_ok = (inv_z > 0.0f) && is_finite_bits(inv_z);
    const bool need_tk = (tk < V);
    const bool trivial_p = (!need_tk) && (tp >= 1.0f) && (mp <= 0.0f);
    if (tid == 0) {
        DFlashColMeta cm{};
        cm.m = m;
        cm.inv_zk = inv_ok ? inv_z : 0.0f;
        cm.pivot_k = -INFINITY;
        cm.eff_pivot_p = 0.0f;
        cm.inv_final = (trivial_p && inv_ok) ? inv_z : 0.0f;
        cm.sup_cnt = 0;
        cm.col_valid = (inv_ok || need_tk) ? 1u : 0u;
        cm.col_ok = (trivial_p && inv_ok) ? 1u : 0u;
        cm.use_sparse = 0u;
        col_meta[rc] = cm;

        DFlashFBColState st{};
        st.z_k = z;
        st.z_gt = 0.0f;
        st.s_minp = 0.0f;
        st.sum_gt = 0.0f;
        st.rem_p = tp;
        st.sc_lo = -INFINITY;
        st.sc_hi = INFINITY;
        st.chosen0 = 0u;
        st.rem_k = tk;
        st.bin_cnt = 0u;
        st.cand_cnt = 0u;
        st.need_tk = need_tk ? 1u : 0u;
        st.p_done = (trivial_p || (!need_tk && !inv_ok)) ? 1u : 0u;
        *fb_col_state_ptr(tile_cid, rc) = st;
    }
    if (!trivial_p && (need_tk || inv_ok)) {
        uint32_t * h = reinterpret_cast<uint32_t *>(tile_cs + (int64_t)rc * (DFLASH_TILES * DFLASH_MAX_SUP));
        for (int i = tid; i < DFLASH_TILES * DFLASH_MAX_SUP; i += 256) h[i] = 0u;
    }
}

__device__ __forceinline__ float eval_dflash_target_score(
    const __nv_bfloat16 * __restrict__ logits_row,
    const int32_t * __restrict__ hist_row,
    const int32_t * __restrict__ gmask_row,
    const int64_t * __restrict__ drafts_row,
    const int col,
    const int tok,
    const int V,
    const float temp,
    const float rep,
    const float pres,
    const float freq,
    const bool neutral,
    const bool gram_en
) {
    float score = __bfloat162float(__ldg(logits_row + tok));
    if (!neutral) {
        int count = __ldg(hist_row + tok);
        for (int p = 0; p < col; ++p) {
            const int64_t cd = drafts_row[p];
            if (cd >= 0 && cd < V && static_cast<int>(cd) == tok) count += 1;
        }
        const float adj = (score > 0.0f) ? __fdiv_rn(score, rep) : __fmul_rn(score, rep);
        if (count > 0) score = adj;
        score = __fsub_rn(__fsub_rn(score, (count > 0 ? pres : 0.0f)), __fmul_rn(static_cast<float>(count), freq));
    }
    score = __fdiv_rn(score, (temp > 0.0f) ? temp : 1.0f);
    if (gram_en) {
        const int32_t gw = __ldg(gmask_row + (tok >> 5));
        if (((gw >> (tok & 31)) & 1) == 0) score = -INFINITY;
    }
    return score;
}

__launch_bounds__(128, 2)
__global__ void sm87_dflash_score_tile_topk_kernel(
    const __nv_bfloat16 * __restrict__ logits_bw, // [B, W, V]
    const int32_t * __restrict__ histogram,       // [cap, hist_stride]
    const int64_t * __restrict__ drafts,          // [B, W-1] or nullptr
    const int32_t * __restrict__ slots,           // [B]
    const float * __restrict__ params,            // [cap, 6]
    const int32_t * __restrict__ top_k,           // [cap]
    const int32_t * __restrict__ gmask,           // [cap, mask_stride]
    const int32_t * __restrict__ gram_enabled,    // [cap]
    const int32_t * __restrict__ token_limits,    // [B]
    DFlashTileStat * __restrict__ tile_stats,     // [B*W, DFLASH_TILES]
    float * __restrict__ tile_cand_s,             // [B*W, DFLASH_TILES, 64]
    int32_t * __restrict__ tile_cand_id,          // [B*W, DFLASH_TILES, 64]
    const int64_t hist_stride,
    const int64_t mask_stride,
    const int32_t capacity,
    const int32_t W,
    const int32_t V
) {
    const int blk = blockIdx.x; // 0..63
    const int rc  = blockIdx.y; // 0..B*W-1
    const int row = rc / W;
    const int col = rc - row * W;
    if (col >= __ldg(token_limits + row)) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;

    int32_t safe = __ldg(slots + row);
    if (safe < 0) safe = 0;
    if (safe >= capacity) safe = capacity - 1;

    const float temp = __ldg(params + safe * 6 + 0);
    const float rep  = __ldg(params + safe * 6 + 3);
    const float pres = __ldg(params + safe * 6 + 4);
    const float freq = __ldg(params + safe * 6 + 5);
    const bool neutral = (rep == 1.0f) && (__float_as_int(pres) == 0) && (__float_as_int(freq) == 0);
    const bool gram_en = (__ldg(gram_enabled + safe) != 0);
    const int tk_raw = __ldg(top_k + safe);
    const int tk = (tk_raw > 0 && tk_raw < V) ? tk_raw : V;

    const __nv_bfloat16 * logits_row = logits_bw + (int64_t)rc * V;
    const int32_t * hist_row = histogram + (int64_t)safe * hist_stride;
    const int32_t * gmask_row = gmask + (int64_t)safe * mask_stride;
    const int64_t * drafts_row = (W > 1 && drafts != nullptr) ? (drafts + (int64_t)row * (W - 1)) : nullptr;

    const int tile_stride = (V + DFLASH_TILES - 1) / DFLASH_TILES;
    const int v_start = blk * tile_stride;
    const int v_end   = min(V, v_start + tile_stride);
    const int tile_len = max(0, v_end - v_start);
    const bool can_stage = (tile_len <= 4096) && (tk <= DFLASH_MAX_SUP);

    __shared__ float sm_s[4096];
    __shared__ uint32_t sm_wcnt[4][256];
    __shared__ float sm_m[4], sm_z[4], sm_sp[4];
    __shared__ int sm_c[4], sm_a[4], sm_p[4], sm_fin[4];
    __shared__ uint32_t sm_prefix;
    __shared__ int32_t sm_rem_k;
    __shared__ int32_t sm_emit_cnt;

    float m = -INFINITY;
    float z = 0.0f;
    int c_max = 0;
    int argmax_id = V;
    int poisoned = 0;
    int fin_cnt = 0;

    for (int i = tid; i < tile_len; i += 128) {
        const int tok = v_start + i;
        const float sc = eval_dflash_target_score(
            logits_row, hist_row, gmask_row, drafts_row,
            col, tok, V, temp, rep, pres, freq, neutral, gram_en
        );
        if (can_stage) sm_s[i] = sc;
        update_max_softmax_idx(m, z, c_max, argmax_id, poisoned, sc, tok);
        const uint32_t bits = __float_as_uint(sc);
        if (bits != 0xFF800000u && (bits & 0x7F800000u) != 0x7F800000u) fin_cnt += 1;
    }

    warp_reduce_max_softmax_idx(m, z, c_max, argmax_id, poisoned);
    fin_cnt = warp_reduce_sum_i32(fin_cnt);
    if (lane == 0) {
        sm_m[warp] = m; sm_z[warp] = z;
        sm_c[warp] = c_max; sm_a[warp] = argmax_id;
        sm_p[warp] = poisoned; sm_fin[warp] = fin_cnt;
    }
    __syncthreads();

    if (warp == 0) {
        m = (lane < 4) ? sm_m[lane] : -INFINITY;
        z = (lane < 4) ? sm_z[lane] : 0.0f;
        c_max = (lane < 4) ? sm_c[lane] : 0;
        argmax_id = (lane < 4) ? sm_a[lane] : V;
        poisoned = (lane < 4) ? sm_p[lane] : 0;
        int fsum = warp_reduce_sum_i32((lane < 4) ? sm_fin[lane] : 0);
        warp_reduce_max_softmax_idx(m, z, c_max, argmax_id, poisoned);
        if (lane == 0) {
            sm_m[0] = m; sm_z[0] = z;
            sm_c[0] = c_max; sm_a[0] = argmax_id;
            sm_p[0] = poisoned; sm_fin[0] = fsum;
        }
    }
    __syncthreads();

    m = sm_m[0]; z = sm_z[0]; c_max = sm_c[0]; argmax_id = sm_a[0];
    poisoned = sm_p[0]; fin_cnt = sm_fin[0];

    const int64_t stat_idx = (int64_t)rc * DFLASH_TILES + blk;
    float * out_cs = tile_cand_s + stat_idx * DFLASH_MAX_SUP;
    int32_t * out_cid = tile_cand_id + stat_idx * DFLASH_MAX_SUP;

    if (poisoned || !can_stage) {
        if (tid == 0) {
            DFlashTileStat st;
            st.m = m; st.z = z; st.c_max = c_max;
            st.argmax_id = poisoned ? -1 : argmax_id;
            st.spill_max = INFINITY;
            st.cand_cnt = can_stage ? 0 : -1;
            st.pad = 0;
            tile_stats[stat_idx] = st;
        }
        return;
    }

    if (fin_cnt == 0 || !(z > 0.0f)) {
        if (tid == 0) {
            DFlashTileStat st;
            st.m = m; st.z = z; st.c_max = c_max; st.argmax_id = argmax_id;
            st.spill_max = -INFINITY; st.cand_cnt = 0; st.pad = 0;
            tile_stats[stat_idx] = st;
        }
        return;
    }

    if (tk == 1) {
        if (tid == 0) sm_emit_cnt = 0;
        __syncthreads();
        float sp_loc = -INFINITY;
        for (int i = tid; i < tile_len; i += 128) {
            const float sc = sm_s[i];
            if (is_finite_bits(sc)) {
                const float c_sc = (sc == 0.0f) ? 0.0f : sc;
                if (c_sc == m) {
                    const int pos = atomicAdd(&sm_emit_cnt, 1);
                    if (pos < DFLASH_MAX_SUP) {
                        out_cs[pos] = m;
                        out_cid[pos] = v_start + i;
                    } else {
                        sp_loc = m;
                    }
                } else if (c_sc > sp_loc) {
                    sp_loc = c_sc;
                }
            }
        }
        sp_loc = warp_reduce_max(sp_loc);
        if (lane == 0) sm_sp[warp] = sp_loc;
        __syncthreads();
        if (tid == 0) {
            float sp = fmaxf(fmaxf(sm_sp[0], sm_sp[1]), fmaxf(sm_sp[2], sm_sp[3]));
            int ec = min(sm_emit_cnt, DFLASH_MAX_SUP);
            DFlashTileStat st;
            st.m = m; st.z = z; st.c_max = c_max; st.argmax_id = argmax_id;
            st.spill_max = sp; st.cand_cnt = ec; st.pad = 0;
            tile_stats[stat_idx] = st;
        }
        return;
    }

    if (fin_cnt <= tk) {
        if (tid == 0) sm_emit_cnt = 0;
        __syncthreads();
        for (int i = tid; i < tile_len; i += 128) {
            const float sc = sm_s[i];
            if (is_finite_bits(sc)) {
                const int pos = atomicAdd(&sm_emit_cnt, 1);
                if (pos < tk) {
                    out_cs[pos] = (sc == 0.0f) ? 0.0f : sc;
                    out_cid[pos] = v_start + i;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            DFlashTileStat st;
            st.m = m; st.z = z; st.c_max = c_max; st.argmax_id = argmax_id;
            st.spill_max = -INFINITY;
            st.cand_cnt = min(sm_emit_cnt, tk);
            st.pad = 0;
            tile_stats[stat_idx] = st;
        }
        return;
    }

    // fin_cnt >= tk + 1: find exact (tk + 1)-th largest ordered score in SMEM (4 passes, 0 global reads!)
    if (tid == 0) { sm_prefix = 0u; sm_rem_k = tk + 1; }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
#pragma unroll
        for (int b2 = tid; b2 < 256; b2 += 128) {
            sm_wcnt[0][b2] = 0u; sm_wcnt[1][b2] = 0u;
            sm_wcnt[2][b2] = 0u; sm_wcnt[3][b2] = 0u;
        }
        __syncthreads();
        const uint32_t cur_pref = sm_prefix;
        uint32_t * my_cnt = sm_wcnt[warp];
        for (int i = tid; i < tile_len; i += 128) {
            const float sc = sm_s[i];
            if (is_finite_bits(sc)) {
                const uint32_t o = float_to_ordered_u32(sc);
                if ((o & mask) == cur_pref) atomicAdd(&my_cnt[(o >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        for (int b2 = tid; b2 < 256; b2 += 128) {
            sm_wcnt[0][b2] += sm_wcnt[1][b2] + sm_wcnt[2][b2] + sm_wcnt[3][b2];
        }
        __syncthreads();
        if (tid == 0) {
            int rem = sm_rem_k;
            uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const int c = static_cast<int>(sm_wcnt[0][bin]);
                if (c >= rem) { chosen = static_cast<uint32_t>(bin); break; }
                rem -= c;
            }
            sm_prefix = cur_pref | (chosen << shift);
            sm_rem_k = rem;
        }
        __syncthreads();
    }

    const uint32_t piv_k1_ord = sm_prefix;
    const float piv_k1 = ordered_u32_to_float(piv_k1_ord);
    if (tid == 0) sm_emit_cnt = 0;
    __syncthreads();

    // Pass 1: emit all strictly > piv_k1_ord (guaranteed <= tk items)
    for (int i = tid; i < tile_len; i += 128) {
        const float sc = sm_s[i];
        if (is_finite_bits(sc)) {
            const uint32_t o = float_to_ordered_u32(sc);
            if (o > piv_k1_ord) {
                const int pos = atomicAdd(&sm_emit_cnt, 1);
                out_cs[pos] = (sc == 0.0f) ? 0.0f : sc;
                out_cid[pos] = v_start + i;
            }
        }
    }
    __syncthreads();

    // Pass 2: fill remaining slots up to tk with == piv_k1_ord
    if (sm_emit_cnt < tk) {
        for (int i = tid; i < tile_len; i += 128) {
            if (sm_emit_cnt >= tk) break;
            const float sc = sm_s[i];
            if (is_finite_bits(sc) && float_to_ordered_u32(sc) == piv_k1_ord) {
                const int pos = atomicAdd(&sm_emit_cnt, 1);
                if (pos < tk) {
                    out_cs[pos] = piv_k1;
                    out_cid[pos] = v_start + i;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        // Exact identity: since fin_cnt >= tk + 1, at least 1 token with score == piv_k1 remains un-emitted!
        DFlashTileStat st;
        st.m = m; st.z = z; st.c_max = c_max; st.argmax_id = argmax_id;
        st.spill_max = piv_k1;
        st.cand_cnt = min(sm_emit_cnt, tk);
        st.pad = 0;
        tile_stats[stat_idx] = st;
    }
}

__launch_bounds__(256, 2)
__global__ void sm87_dflash_merge_target_kernel(
    const DFlashTileStat * __restrict__ tile_stats, // [B*W, 64]
    float * __restrict__ tile_cs,                   // [B*W, 64, 64] (reused as FB hist/cands)
    int32_t * __restrict__ tile_cid,                // [B*W, 64, 64] (reused as FB state)
    const int64_t * __restrict__ drafts,            // [B, W-1] or nullptr
    const int32_t * __restrict__ slots,             // [B]
    const int64_t * __restrict__ generations,       // [B]
    const int32_t * __restrict__ live_rows,         // [1]
    const int64_t * __restrict__ req_gen,           // [cap]
    const int32_t * __restrict__ req_status,        // [cap]
    const int32_t * __restrict__ top_k,             // [cap]
    const float * __restrict__ params,              // [cap, 6]
    const int32_t * __restrict__ gram_enabled,      // [cap]
    const int32_t * __restrict__ token_limits,      // [B]
    DFlashColMeta * __restrict__ col_meta,          // [B*W]
    int32_t * __restrict__ target_sup_ids,          // [B*W, 64]
    float * __restrict__ target_sup_probs,          // [B*W, 64]
    const int32_t capacity,
    const int32_t B,
    const int32_t W,
    const int32_t V
) {
    const int rc  = blockIdx.x;
    const int row = rc / W;
    const int col = rc - row * W;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int lim = __ldg(token_limits + row);
    if (col >= lim) {
        if (tid == 0) {
            DFlashColMeta cm{};
            cm.col_valid = 0u; cm.col_ok = 1u; cm.use_sparse = 1u;
            col_meta[rc] = cm;
        }
        return;
    }

    int32_t slot = __ldg(slots + row);
    int32_t safe = (slot < 0) ? 0 : ((slot >= capacity) ? (capacity - 1) : slot);
    const int lr = __ldg(live_rows);
    auto is_selected = [&](const int r) -> bool {
        const int32_t sl = __ldg(slots + r);
        const int32_t sf = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);
        return (r < lr) && (lr >= 0) && (lr <= B) && (sl >= 0) && (sl < capacity)
            && (__ldg(req_gen + sf) == __ldg(generations + r));
    };

    // Reduce 64 DFlashTileStat entries across warps 0 and 1
    __shared__ float sm_m[2], sm_z[2], sm_sp[2];
    __shared__ int sm_c[2], sm_a[2], sm_p[2], sm_cant[2];
    __shared__ int sm_tile_off[DFLASH_TILES + 1];
    __shared__ float sm_cs[4096];
    __shared__ int32_t sm_cid[4096];
    __shared__ uint32_t sm_wcnt[8][256];
    __shared__ uint32_t sm_prefix;
    __shared__ int32_t sm_rem_k;
    __shared__ int32_t sm_kept_cnt;
    __shared__ float sm_ks[64];
    __shared__ int32_t sm_kid[64];
    __shared__ float sm_sort_p[64];

    if (tid < DFLASH_TILES) {
        const DFlashTileStat st = tile_stats[(int64_t)rc * DFLASH_TILES + tid];
        float m = st.m;
        float z = st.z;
        int c_max = st.c_max;
        int poisoned = (st.argmax_id < 0) ? 1 : 0;
        int argmax_id = poisoned ? V : st.argmax_id;
        float sp = st.spill_max;
        int cant = (st.cand_cnt < 0) ? 1 : 0;
        warp_reduce_max_softmax_idx(m, z, c_max, argmax_id, poisoned);
        sp = warp_reduce_max(sp);
        cant = (__ballot_sync(0xFFFFFFFFu, cant != 0) != 0u) ? 1 : 0;
        if (lane == 0) {
            sm_m[warp] = m; sm_z[warp] = z; sm_c[warp] = c_max;
            sm_a[warp] = argmax_id; sm_p[warp] = poisoned;
            sm_sp[warp] = sp; sm_cant[warp] = cant;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float m = sm_m[0], z = sm_z[0];
        int c_max = sm_c[0], argmax_id = sm_a[0], poisoned = sm_p[0];
        merge_max_softmax_idx(m, z, c_max, argmax_id, poisoned, sm_m[1], sm_z[1], sm_c[1], sm_a[1], sm_p[1]);
        sm_m[0] = m; sm_z[0] = z; sm_c[0] = c_max; sm_a[0] = argmax_id; sm_p[0] = poisoned;
        sm_sp[0] = fmaxf(sm_sp[0], sm_sp[1]);
        sm_cant[0] = sm_cant[0] | sm_cant[1];

        int off = 0;
        for (int t = 0; t < DFLASH_TILES; ++t) {
            sm_tile_off[t] = off;
            const int cc = tile_stats[(int64_t)rc * DFLASH_TILES + t].cand_cnt;
            if (cc > 0) off += cc;
        }
        sm_tile_off[DFLASH_TILES] = off;
    }
    __syncthreads();

    const float m = sm_m[0];
    const float z = sm_z[0];
    const int poisoned = sm_p[0];
    const float max_spill = sm_sp[0];
    const int cant_tile = sm_cant[0];
    const int total_cands = sm_tile_off[DFLASH_TILES];

    // Check _target_scores_finish validity rules
    bool col_valid = false;
    if (tid == 0) {
        const bool sel = is_selected(row);
        int sharing = 0;
        for (int other = 0; other < B; ++other) {
            if (is_selected(other) && __ldg(slots + other) == slot) sharing += 1;
        }
        const bool live = sel && (sharing <= 1) && (__ldg(req_status + safe) == 1);
        bool prefix_valid = true;
        if (W > 1 && drafts != nullptr) {
            for (int p = 0; p < col; ++p) {
                const int64_t cd = __ldg(drafts + (int64_t)row * (W - 1) + p);
                prefix_valid = prefix_valid && (cd >= 0 && cd < V);
            }
        }
        const bool finite = (!poisoned) && is_finite_bits(m) && (z > 0.0f) && is_finite_bits(z);
        const bool gram_en = (__ldg(gram_enabled + safe) != 0);
        const bool gram_ok = (W <= 1) || (!gram_en) || (col == 0);
        col_valid = live && prefix_valid && finite && (col < lim) && gram_ok;
        sm_c[1] = col_valid ? 1 : 0;
    }
    __syncthreads();
    col_valid = (sm_c[1] != 0);

    if (!col_valid) {
        if (tid == 0) {
            DFlashColMeta cm{};
            cm.m = m; cm.col_valid = 0u; cm.col_ok = 0u; cm.use_sparse = 1u;
            col_meta[rc] = cm;
        }
        return;
    }

    const int tk_raw = __ldg(top_k + safe);
    const int tk = (tk_raw > 0 && tk_raw < V) ? tk_raw : V;
    const float tp = __ldg(params + safe * 6 + 1);
    const float mp = __ldg(params + safe * 6 + 2);

    if (tk > DFLASH_MAX_SUP || cant_tile != 0 || total_cands <= 0 || total_cands > 4096) {
        init_fb_col_state(rc, m, z, tk, V, tp, mp, col_meta, tile_cs, tile_cid, tid);
        return;
    }

    // Load tile candidates into sm_cs / sm_cid
    for (int t = warp; t < DFLASH_TILES; t += 8) {
        const int base = sm_tile_off[t];
        const int cnt  = sm_tile_off[t + 1] - base;
        const int64_t sidx = ((int64_t)rc * DFLASH_TILES + t) * DFLASH_MAX_SUP;
        for (int j = lane; j < cnt; j += 32) {
            sm_cs[base + j]  = tile_cs[sidx + j];
            sm_cid[base + j] = tile_cid[sidx + j];
        }
    }
    __syncthreads();

    // Find exact pivot_k across sm_cs[0 .. total_cands - 1]
    float pivot_k = -INFINITY;
    if (total_cands <= tk) {
        float loc_min = INFINITY;
        for (int i = tid; i < total_cands; i += 256) loc_min = fminf(loc_min, sm_cs[i]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) loc_min = fminf(loc_min, __shfl_xor_sync(0xFFFFFFFFu, loc_min, off));
        if (lane == 0) sm_sort_p[warp] = loc_min;
        __syncthreads();
        if (tid == 0) {
            float g = sm_sort_p[0];
            for (int w = 1; w < 8; ++w) g = fminf(g, sm_sort_p[w]);
            sm_sort_p[0] = g;
        }
        __syncthreads();
        pivot_k = sm_sort_p[0];
    } else {
        if (tid == 0) { sm_prefix = 0u; sm_rem_k = tk; }
        __syncthreads();
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
#pragma unroll
            for (int w = 0; w < 8; ++w) sm_wcnt[w][tid] = 0u;
            __syncthreads();
            const uint32_t cur_pref = sm_prefix;
            uint32_t * my_cnt = sm_wcnt[warp];
            for (int i = tid; i < total_cands; i += 256) {
                const uint32_t o = float_to_ordered_u32(sm_cs[i]);
                if ((o & mask) == cur_pref) atomicAdd(&my_cnt[(o >> shift) & 255u], 1u);
            }
            __syncthreads();
            const uint32_t btot = sm_wcnt[0][tid] + sm_wcnt[1][tid] + sm_wcnt[2][tid] + sm_wcnt[3][tid]
                                + sm_wcnt[4][tid] + sm_wcnt[5][tid] + sm_wcnt[6][tid] + sm_wcnt[7][tid];
            __syncthreads();
            sm_wcnt[0][tid] = btot;
            __syncthreads();
            if (tid == 0) {
                int rem = sm_rem_k;
                uint32_t chosen = 0u;
                for (int bin = 255; bin >= 0; --bin) {
                    const int c = static_cast<int>(sm_wcnt[0][bin]);
                    if (c >= rem) { chosen = static_cast<uint32_t>(bin); break; }
                    rem -= c;
                }
                sm_prefix = cur_pref | (chosen << shift);
                sm_rem_k = rem;
            }
            __syncthreads();
        }
        pivot_k = ordered_u32_to_float(sm_prefix);
    }

    if (tid == 0) sm_kept_cnt = 0;
    __syncthreads();
    for (int i = tid; i < total_cands; i += 256) {
        const float sc = sm_cs[i];
        if (sc >= pivot_k) {
            const int pos = atomicAdd(&sm_kept_cnt, 1);
            if (pos < DFLASH_MAX_SUP) {
                sm_ks[pos] = sc;
                sm_kid[pos] = sm_cid[i];
            }
        }
    }
    __syncthreads();

    const int kept_k = sm_kept_cnt;
    // Exact completeness check: no un-emitted tile element >= pivot_k AND <= 64 total top-k survivors!
    if (max_spill >= pivot_k || kept_k <= 0 || kept_k > DFLASH_MAX_SUP) {
        init_fb_col_state(rc, m, z, tk, V, tp, mp, col_meta, tile_cs, tile_cid, tid);
        return;
    }

    // Solve z_k, top_p, min_p, inv_final, and ascending-ID sort on the <= 64 survivors!
    if (tid < 64) {
        const float e = (tid < kept_k) ? __expf(sm_ks[tid] - m) : 0.0f;
        sm_ks[tid] = e;
    }
    __syncthreads();

    if (tid == 0) {
        float z_k = 0.0f;
        for (int i = 0; i < kept_k; ++i) z_k += sm_ks[i];
        if (!(z_k > 0.0f) || !is_finite_bits(z_k)) {
            DFlashColMeta cm{};
            cm.m = m; cm.col_valid = 0u; cm.col_ok = 0u; cm.use_sparse = 1u;
            col_meta[rc] = cm;
            return;
        }
        const float inv_zk = 1.0f / z_k;
        for (int i = 0; i < kept_k; ++i) sm_sort_p[i] = sm_ks[i] * inv_zk;

        float pivot_p = 0.0f;
        if (tp < 1.0f) {
            // Insertion sort <= 64 probabilities descending (kept_k <= 64, typically 20!)
            float * sorted = reinterpret_cast<float *>(&sm_wcnt[0][0]);
            for (int i = 0; i < kept_k; ++i) {
                const float v = sm_sort_p[i];
                int j = i - 1;
                while (j >= 0 && float_to_ordered_u32(sorted[j]) < float_to_ordered_u32(v)) {
                    sorted[j + 1] = sorted[j];
                    --j;
                }
                sorted[j + 1] = v;
            }
            float rem = tp;
            pivot_p = sorted[kept_k - 1];
            for (int i = 0; i < kept_k; ++i) {
                const float v = sorted[i];
                // Group identical ordered probabilities just like radix bins
                int end_i = i;
                float grp = v;
                const uint32_t vo = float_to_ordered_u32(v);
                while (end_i + 1 < kept_k && float_to_ordered_u32(sorted[end_i + 1]) == vo) {
                    ++end_i;
                    grp += sorted[end_i];
                }
                if (grp >= rem) { pivot_p = v; break; }
                rem -= grp;
                i = end_i;
            }
        }

        const float eff_pivot_p = fmaxf(pivot_p, inv_zk * mp);
        float s_fin = 0.0f;
        for (int i = 0; i < kept_k; ++i) {
            const float p = sm_sort_p[i];
            if (p > 0.0f && p >= eff_pivot_p) s_fin += p;
        }
        if (!(s_fin > 0.0f) || !is_finite_bits(s_fin)) {
            DFlashColMeta cm{};
            cm.m = m; cm.col_valid = 0u; cm.col_ok = 0u; cm.use_sparse = 1u;
            col_meta[rc] = cm;
            return;
        }
        const float inv_final = inv_zk / s_fin;

        // Collect surviving (id, q) sorted in strictly ascending token_id order!
        int out_n = 0;
        float sum_q = 0.0f;
        bool all_ok = true;
        int32_t * out_ids = reinterpret_cast<int32_t *>(&sm_wcnt[1][0]);
        float * out_qs = reinterpret_cast<float *>(&sm_wcnt[2][0]);
        for (int i = 0; i < kept_k; ++i) {
            const float p = sm_sort_p[i];
            if (p > 0.0f && p >= eff_pivot_p) {
                const float q = sm_ks[i] * inv_final;
                if (!(q >= 0.0f && is_finite_bits(q))) all_ok = false;
                sum_q += q;
                const int32_t id = sm_kid[i];
                int j = out_n - 1;
                while (j >= 0 && out_ids[j] > id) {
                    out_ids[j + 1] = out_ids[j];
                    out_qs[j + 1] = out_qs[j];
                    --j;
                }
                out_ids[j + 1] = id;
                out_qs[j + 1] = q;
                ++out_n;
            }
        }
        for (int i = 0; i < out_n; ++i) {
            target_sup_ids[(int64_t)rc * DFLASH_MAX_SUP + i] = out_ids[i];
            target_sup_probs[(int64_t)rc * DFLASH_MAX_SUP + i] = out_qs[i];
        }
        DFlashColMeta cm{};
        cm.m = m; cm.inv_zk = inv_zk; cm.pivot_k = pivot_k;
        cm.eff_pivot_p = eff_pivot_p; cm.inv_final = inv_final;
        cm.sup_cnt = out_n;
        cm.col_valid = 1u;
        cm.col_ok = (all_ok && is_finite_bits(sum_q) && (fabsf(sum_q - 1.0f) <= 1e-4f)) ? 1u : 0u;
        cm.use_sparse = 1u;
        col_meta[rc] = cm;
    }
}

__launch_bounds__(64, 8)
__global__ void sm87_dflash_sparse_verify_kernel(
    const DFlashColMeta * __restrict__ col_meta,       // [B*W]
    const int32_t * __restrict__ target_sup_ids,       // [B*W, 64]
    const float * __restrict__ target_sup_probs,       // [B*W, 64]
    const int64_t * __restrict__ draft_sup_ids,        // [B, W-1, 64] or nullptr
    const float * __restrict__ draft_sup_probs,        // [B, W-1, 64] or nullptr
    const int64_t * __restrict__ drafts,               // [B, W-1] or nullptr
    const uint8_t * __restrict__ draft_valid,          // [B, W-1] or nullptr
    const int32_t * __restrict__ slots,                // [B]
    const int64_t * __restrict__ generations,          // [B]
    const int32_t * __restrict__ live_rows,            // [1]
    const int64_t * __restrict__ req_gen,              // [cap]
    const int32_t * __restrict__ req_status,           // [cap]
    const uint64_t * __restrict__ req_seed,            // [cap]
    const int64_t * __restrict__ rng_gen,              // [cap]
    const int64_t * __restrict__ rng_off,              // [cap]
    const int32_t * __restrict__ token_limits,         // [B]
    int32_t * __restrict__ need_fallback,              // [B]
    int64_t * __restrict__ out_token_ids,              // [B, W]
    int32_t * __restrict__ out_proposed_count,         // [B]
    int32_t * __restrict__ out_accepted_drafts,        // [B]
    int32_t * __restrict__ out_offered_drafts,         // [B]
    uint8_t * __restrict__ out_valid,                  // [B]
    int64_t * __restrict__ out_rng_increment,          // [B]
    float * __restrict__ out_survival,                 // [B, W-1] or nullptr
    const int32_t capacity,
    const int32_t B,
    const int32_t W,
    const int32_t V
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..63
    const int lim = __ldg(token_limits + b);
    const int eff_lim = min(W, max(0, lim));

    __shared__ int sm_any_fb;
    __shared__ int32_t sm_did[16][64];
    __shared__ float sm_dp[16][64];
    __shared__ uint8_t sm_downer[16][64];
    __shared__ uint8_t sm_dcol_ok[16];
    __shared__ float sm_relu[64];
    __shared__ int32_t sm_tid[64];

    if (tid == 0) sm_any_fb = 0;
    __syncthreads();
    if (tid < eff_lim) {
        if (col_meta[b * W + tid].use_sparse == 0u) atomicOr(&sm_any_fb, 1);
    }
    __syncthreads();
    if (sm_any_fb != 0) {
        if (tid == 0) need_fallback[b] = 1;
        return;
    }
    if (tid == 0) need_fallback[b] = 0;

    // Load & deduplicate sparse draft supports for active draft columns [0 .. min(W-1, lim-1) - 1]
    const int num_drafts = W - 1;
    const int active_drafts = min(num_drafts, max(0, lim - 1));
    for (int d = 0; d < active_drafts; ++d) {
        const int64_t base = ((int64_t)b * num_drafts + d) * DFLASH_MAX_SUP;
        const int64_t id64 = draft_sup_ids[base + tid];
        const float pv = draft_sup_probs[base + tid];
        sm_did[d][tid] = (id64 >= 0 && id64 < V) ? static_cast<int32_t>(id64) : -1;
        sm_dp[d][tid] = pv;
        __syncthreads();
        bool owner = (sm_did[d][tid] >= 0);
        if (owner) {
            const int32_t my_id = sm_did[d][tid];
            for (int j = tid + 1; j < DFLASH_MAX_SUP; ++j) {
                if (sm_did[d][j] == my_id) { owner = false; break; }
            }
        }
        sm_downer[d][tid] = owner ? 1u : 0u;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            bool ok = true;
            for (int j = 0; j < DFLASH_MAX_SUP; ++j) {
                if (sm_downer[d][j]) {
                    const float v = sm_dp[d][j];
                    if (!(v >= 0.0f && is_finite_bits(v))) ok = false;
                    s += v;
                }
            }
            sm_dcol_ok[d] = (ok && is_finite_bits(s) && (fabsf(s - 1.0f) <= 1e-4f)) ? 1u : 0u;
        }
        __syncthreads();
    }

    if (tid != 0) return;

    // Thread 0 evaluates exact PreparedStochasticVerification validity & Philox chain sampling!
    const int32_t slot = __ldg(slots + b);
    const int32_t safe = (slot < 0) ? 0 : ((slot >= capacity) ? (capacity - 1) : slot);
    const int lr = __ldg(live_rows);
    auto is_sel = [&](const int r) -> bool {
        const int32_t sl = __ldg(slots + r);
        const int32_t sf = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);
        return (r < lr) && (lr >= 0) && (lr <= B) && (sl >= 0) && (sl < capacity)
            && (__ldg(req_gen + sf) == __ldg(generations + r));
    };
    int sharing = 0;
    for (int r = 0; r < B; ++r) {
        if (is_sel(r) && __ldg(slots + r) == slot) sharing += 1;
    }
    const bool live = is_sel(b) && (sharing <= 1) && (__ldg(req_status + safe) == 1);
    bool valid = live && (lim >= 1) && (lim <= W);
    for (int d = 0; d < active_drafts; ++d) {
        const int64_t did = drafts[(int64_t)b * num_drafts + d];
        valid = valid && (draft_valid[(int64_t)b * num_drafts + d] != 0u)
                      && (did >= 0 && did < V)
                      && (sm_dcol_ok[d] != 0u);
    }
    for (int c = 0; c < eff_lim; ++c) {
        const DFlashColMeta cm = col_meta[b * W + c];
        valid = valid && (cm.col_valid != 0u) && (cm.col_ok != 0u);
    }

    const int32_t offered = min(max(lim - 1, 0), num_drafts);
    out_valid[b] = valid ? 1u : 0u;
    out_offered_drafts[b] = offered;

    if (!valid) {
        out_accepted_drafts[b] = 0;
        out_proposed_count[b] = 0;
        out_rng_increment[b] = 0;
        for (int c = 0; c < W; ++c) out_token_ids[(int64_t)b * W + c] = -1;
        if (out_survival != nullptr) { for (int d = 0; d < num_drafts; ++d) out_survival[(int64_t)b * num_drafts + d] = -1.0f; }
        return;
    }

    auto get_draft_p = [&](const int d, const int32_t tok) -> float {
        if (d >= lim - 1) return (tok == 0) ? 1.0f : 0.0f;
        for (int j = 0; j < DFLASH_MAX_SUP; ++j) {
            if (sm_downer[d][j] && sm_did[d][j] == tok) return sm_dp[d][j];
        }
        return 0.0f;
    };

    auto get_target_q = [&](const int c, const int32_t tok) -> float {
        if (c >= lim) return (tok == 0) ? 1.0f : 0.0f;
        const int n = col_meta[b * W + c].sup_cnt;
        const int32_t * ids = target_sup_ids + (int64_t)(b * W + c) * DFLASH_MAX_SUP;
        const float * qs = target_sup_probs + (int64_t)(b * W + c) * DFLASH_MAX_SUP;
        for (int j = 0; j < n; ++j) {
            if (ids[j] == tok) return qs[j];
        }
        return 0.0f;
    };

    const uint64_t philox_seed = __ldg(req_seed + safe) ^ DFLASH_TARGET_RNG_DOMAIN;
    const uint64_t philox_off  = (__ldg(rng_gen + safe) == __ldg(generations + b))
        ? static_cast<uint64_t>(__ldg(rng_off + safe)) : 0ULL;
    curandStatePhilox4_32_10_t rng_st;
    curand_init(philox_seed, 0, philox_off, &rng_st);

    int pos = num_drafts;
    for (int i = 0; i < num_drafts; ++i) {
        const int32_t did = (i < lim - 1) ? static_cast<int32_t>(drafts[(int64_t)b * num_drafts + i]) : 0;
        const float q = get_target_q(i, did);
        const float p = get_draft_p(i, did);
        const float u = curand_uniform(&rng_st);
        if ((p > 0.0f && q >= p) || u * p < q) {
            out_token_ids[(int64_t)b * W + i] = static_cast<int64_t>(did);
        } else {
            pos = i;
            break;
        }
    }
    for (int i = pos; i < num_drafts; ++i) {
        (void)curand_uniform(&rng_st);
    }

    // Residual sampling at `pos` over ascending target support IDs
    int sampled_id = 0;
    if (pos >= lim) {
        (void)curand_uniform(&rng_st);
        sampled_id = 0;
    } else {
        const int M_q = col_meta[b * W + pos].sup_cnt;
        const int32_t * tids = target_sup_ids + (int64_t)(b * W + pos) * DFLASH_MAX_SUP;
        const float * tqs = target_sup_probs + (int64_t)(b * W + pos) * DFLASH_MAX_SUP;
        float sum_r = 0.0f;
        for (int j = 0; j < M_q; ++j) {
            const float p = (pos == num_drafts) ? 0.0f : get_draft_p(pos, tids[j]);
            const float r = fmaxf(tqs[j] - p, 0.0f);
            sm_relu[j] = r;
            sm_tid[j] = tids[j];
            sum_r += r;
        }
        const float u = curand_uniform(&rng_st) * sum_r;
        float run = 0.0f;
        sampled_id = V;
        int last_valid_id = -1;
        for (int j = 0; j < M_q; ++j) {
            const float r = sm_relu[j];
            if (r > 0.0f) {
                last_valid_id = sm_tid[j];
                run += r;
                if (sampled_id == V && run > u) {
                    sampled_id = sm_tid[j];
                }
            }
        }
        if (sampled_id == V) sampled_id = last_valid_id;
    }

    out_token_ids[(int64_t)b * W + pos] = static_cast<int64_t>(sampled_id);
    for (int c = pos + 1; c < W; ++c) {
        out_token_ids[(int64_t)b * W + c] = -1;
    }

    const int32_t accepted = min(pos, offered);
    out_accepted_drafts[b] = accepted;
    out_proposed_count[b]  = accepted + 1;
    out_rng_increment[b]   = static_cast<int64_t>(4 * ((W + 1 + 3) / 4));

    if (num_drafts > 0 && out_survival != nullptr) {
        float surv = 1.0f;
        for (int d = 0; d < num_drafts; ++d) {
            const int32_t did = (d < lim - 1) ? static_cast<int32_t>(drafts[(int64_t)b * num_drafts + d]) : 0;
            const float p = get_draft_p(d, did);
            const float q = get_target_q(d, did);
            const float ratio = (p > 0.0f) ? fminf(q / p, 1.0f) : ((q > 0.0f) ? 1.0f : 0.0f);
            surv = (d == 0) ? ratio : (surv * ratio);
            out_survival[(int64_t)b * num_drafts + d] = surv;
        }
    }
}

// ===========================================================================
// Multi-CTA tiled zero-dense-allocation GPU-predicated fallback kernels for
// top_k > 64 / top_k == 0 / >64-way score ties.
// All kernels exit in 2 instructions whenever use_sparse != 0 or need_fb == 0.
// Reuses tile_cs (16 KiB/col) and tile_cid (16 KiB/col) inside work_u8.
// ===========================================================================

__device__ __forceinline__ int warp_reduce_max_i32(int val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = max(val, __shfl_xor_sync(0xFFFFFFFFu, val, off, WARP_SIZE));
    }
    return val;
}

__device__ __forceinline__ void fb_finalize_col_p(
    DFlashColMeta & cm,
    DFlashFBColState * st,
    const float eff_pivot_p,
    const float s_fin
) {
    const float inv_zk = cm.inv_zk;
    const bool ok_s = (s_fin > 0.0f) && is_finite_bits(s_fin);
    const float inv_final = ok_s ? (inv_zk / s_fin) : 0.0f;
    const bool ok_f = ok_s && (inv_final > 0.0f) && is_finite_bits(inv_final);
    cm.eff_pivot_p = eff_pivot_p;
    cm.inv_final = ok_f ? inv_final : 0.0f;
    cm.col_valid = ok_f ? 1u : 0u;
    cm.col_ok = ok_f ? 1u : 0u;
    st->p_done = 1u;
}

__launch_bounds__(256, 2)
__global__ void sm87_dflash_fb_tk_hist0_kernel(
    const __nv_bfloat16 * __restrict__ logits_bw,
    const int32_t * __restrict__ histogram,
    const int32_t * __restrict__ gmask,
    const int32_t * __restrict__ gram_enabled,
    const float * __restrict__ params,
    const int64_t * __restrict__ drafts,
    const int32_t * __restrict__ slots,
    const DFlashColMeta * __restrict__ col_meta,
    float * __restrict__ tile_cs,
    int32_t * __restrict__ tile_cid,
    const int64_t hist_stride,
    const int64_t mask_stride,
    const int32_t capacity,
    const int32_t W,
    const int32_t V
) {
    const int rc = blockIdx.y;
    const DFlashColMeta cm = col_meta[rc];
    if (cm.use_sparse != 0u || cm.col_valid == 0u) return;
    const DFlashFBColState * st = fb_col_state_ptr(tile_cid, rc);
    if (st->need_tk == 0u) return;

    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int row = rc / W;
    const int col = rc - row * W;
    const int32_t sl = __ldg(slots + row);
    const int32_t safe = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);

    const float temp = __ldg(params + safe * 6 + 0);
    const float rep  = __ldg(params + safe * 6 + 3);
    const float pres = __ldg(params + safe * 6 + 4);
    const float freq = __ldg(params + safe * 6 + 5);
    const bool neutral = (rep == 1.0f) && (__float_as_int(pres) == 0) && (__float_as_int(freq) == 0);
    const bool gram_en = (__ldg(gram_enabled + safe) != 0);

    const __nv_bfloat16 * lrow = logits_bw + (int64_t)rc * V;
    const int32_t * hist_row = histogram + (int64_t)safe * hist_stride;
    const int32_t * gmask_row = gmask + (int64_t)safe * mask_stride;
    const int64_t * drafts_row = (W > 1 && drafts != nullptr) ? (drafts + (int64_t)row * (W - 1)) : nullptr;

    __shared__ uint32_t sm_cnt[DFLASH_FB_BINS];
    for (int i = tid; i < DFLASH_FB_BINS; i += 256) sm_cnt[i] = 0u;
    __syncthreads();

    const int tile_stride = (V + DFLASH_FB_TILES - 1) / DFLASH_FB_TILES;
    const int v_start = blk * tile_stride;
    const int v_end   = min(V, v_start + tile_stride);
    for (int i = v_start + tid; i < v_end; i += 256) {
        const float sc = eval_dflash_target_score(
            lrow, hist_row, gmask_row, drafts_row, col, i, V, temp, rep, pres, freq, neutral, gram_en
        );
        if (is_finite_bits(sc)) {
            const uint32_t bin = float_to_ordered_u32(sc) >> 21;
            atomicAdd(&sm_cnt[bin], 1u);
        }
    }
    __syncthreads();

    uint32_t * g_cnt = fb_hist_u32_ptr(tile_cs, rc);
    for (int i = tid; i < DFLASH_FB_BINS; i += 256) {
        const uint32_t v = sm_cnt[i];
        if (v != 0u) atomicAdd(&g_cnt[i], v);
    }
}

__launch_bounds__(256, 2)
__global__ void sm87_dflash_fb_tk_red0_kernel(
    const int32_t * __restrict__ slots,
    const float * __restrict__ params,
    DFlashColMeta * __restrict__ col_meta,
    float * __restrict__ tile_cs,
    int32_t * __restrict__ tile_cid,
    const int32_t capacity,
    const int32_t W
) {
    const int rc = blockIdx.x;
    DFlashColMeta cm = col_meta[rc];
    if (cm.use_sparse != 0u || cm.col_valid == 0u) return;
    DFlashFBColState * st = fb_col_state_ptr(tile_cid, rc);
    if (st->need_tk == 0u) return;

    const int tid = threadIdx.x;
    __shared__ uint32_t sm_cnt[DFLASH_FB_BINS];
    __shared__ uint32_t sm_grp[256];
    __shared__ int sm_need_zero;

    uint32_t * g_cnt = fb_hist_u32_ptr(tile_cs, rc);
    uint32_t gsum = 0u;
    const int base = tid * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t v = g_cnt[base + j];
        sm_cnt[base + j] = v;
        gsum += v;
    }
    sm_grp[tid] = gsum;
    __syncthreads();

    if (tid == 0) {
        int rem = st->rem_k;
        int chosen_grp = -1;
        for (int g = 255; g >= 0; --g) {
            const int c = static_cast<int>(sm_grp[g]);
            if (c >= rem) { chosen_grp = g; break; }
            rem -= c;
        }
        if (chosen_grp < 0) {
            // Total finite tokens < tk: keep all finite tokens (pivot_k = -INF, z_k = z)
            const int row = rc / W;
            const int32_t sl = __ldg(slots + row);
            const int32_t safe = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);
            const float tp = __ldg(params + safe * 6 + 1);
            const float mp = __ldg(params + safe * 6 + 2);
            const float inv_z = 1.0f / st->z_k;
            const bool inv_ok = (inv_z > 0.0f) && is_finite_bits(inv_z);
            cm.pivot_k = -INFINITY;
            cm.inv_zk = inv_ok ? inv_z : 0.0f;
            st->need_tk = 0u;
            if (!inv_ok) {
                cm.col_valid = 0u; cm.col_ok = 0u; st->p_done = 1u;
                sm_need_zero = 0;
            } else if (tp >= 1.0f && mp <= 0.0f) {
                cm.eff_pivot_p = 0.0f; cm.inv_final = inv_z; cm.col_ok = 1u; st->p_done = 1u;
                sm_need_zero = 0;
            } else {
                st->p_done = 0u; st->s_minp = 0.0f; st->sum_gt = 0.0f; st->rem_p = tp;
                sm_need_zero = 1;
            }
            col_meta[rc] = cm;
        } else {
            uint32_t chosen = 0u;
            for (int j = 7; j >= 0; --j) {
                const int bin = chosen_grp * 8 + j;
                const int c = static_cast<int>(sm_cnt[bin]);
                if (c >= rem) { chosen = static_cast<uint32_t>(bin); break; }
                rem -= c;
            }
            st->chosen0 = chosen;
            st->rem_k = rem;
            st->bin_cnt = sm_cnt[chosen];
            st->cand_cnt = 0u;
            st->z_gt = 0.0f;
            sm_need_zero = 0;
        }
    }
    __syncthreads();
    if (sm_need_zero != 0) {
        uint32_t * h = reinterpret_cast<uint32_t *>(tile_cs + (int64_t)rc * (DFLASH_TILES * DFLASH_MAX_SUP));
        for (int i = tid; i < DFLASH_TILES * DFLASH_MAX_SUP; i += 256) h[i] = 0u;
    }
}

__launch_bounds__(256, 2)
__global__ void sm87_dflash_fb_tk_collect_kernel(
    const __nv_bfloat16 * __restrict__ logits_bw,
    const int32_t * __restrict__ histogram,
    const int32_t * __restrict__ gmask,
    const int32_t * __restrict__ gram_enabled,
    const float * __restrict__ params,
    const int64_t * __restrict__ drafts,
    const int32_t * __restrict__ slots,
    const DFlashColMeta * __restrict__ col_meta,
    float * __restrict__ tile_cs,
    int32_t * __restrict__ tile_cid,
    const int64_t hist_stride,
    const int64_t mask_stride,
    const int32_t capacity,
    const int32_t W,
    const int32_t V
) {
    const int rc = blockIdx.y;
    const DFlashColMeta cm = col_meta[rc];
    if (cm.use_sparse != 0u || cm.col_valid == 0u) return;
    DFlashFBColState * st = fb_col_state_ptr(tile_cid, rc);
    if (st->need_tk == 0u || st->bin_cnt > DFLASH_FB_MAX_CANDS) return;

    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = rc / W;
    const int col = rc - row * W;
    const int32_t sl = __ldg(slots + row);
    const int32_t safe = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);

    const float temp = __ldg(params + safe * 6 + 0);
    const float rep  = __ldg(params + safe * 6 + 3);
    const float pres = __ldg(params + safe * 6 + 4);
    const float freq = __ldg(params + safe * 6 + 5);
    const bool neutral = (rep == 1.0f) && (__float_as_int(pres) == 0) && (__float_as_int(freq) == 0);
    const bool gram_en = (__ldg(gram_enabled + safe) != 0);

    const __nv_bfloat16 * lrow = logits_bw + (int64_t)rc * V;
    const int32_t * hist_row = histogram + (int64_t)safe * hist_stride;
    const int32_t * gmask_row = gmask + (int64_t)safe * mask_stride;
    const int64_t * drafts_row = (W > 1 && drafts != nullptr) ? (drafts + (int64_t)row * (W - 1)) : nullptr;

    const uint32_t chosen0 = st->chosen0;
    const float m = cm.m;
    float * cands = fb_cands_ptr(tile_cs, rc);

    const int tile_stride = (V + DFLASH_FB_TILES - 1) / DFLASH_FB_TILES;
    const int v_start = blk * tile_stride;
    const int v_end   = min(V, v_start + tile_stride);

    float z_gt_loc = 0.0f;
    for (int i = v_start + tid; i < v_end; i += 256) {
        const float sc = eval_dflash_target_score(
            lrow, hist_row, gmask_row, drafts_row, col, i, V, temp, rep, pres, freq, neutral, gram_en
        );
        if (is_finite_bits(sc)) {
            const uint32_t bin = float_to_ordered_u32(sc) >> 21;
            if (bin > chosen0) {
                z_gt_loc += __expf(sc - m);
            } else if (bin == chosen0) {
                const uint32_t pos = atomicAdd(&st->cand_cnt, 1u);
                if (pos < DFLASH_FB_MAX_CANDS) cands[pos] = (sc == 0.0f) ? 0.0f : sc;
            }
        }
    }

    __shared__ float sm_f[8];
    z_gt_loc = warp_reduce_sum_f32(z_gt_loc);
    if (lane == 0) sm_f[warp] = z_gt_loc;
    __syncthreads();
    if (warp == 0) {
        float s = warp_reduce_sum_f32((lane < 8) ? sm_f[lane] : 0.0f);
        if (lane == 0 && s > 0.0f) atomicAdd(&st->z_gt, s);
    }
}

__launch_bounds__(256, 2)
__global__ void sm87_dflash_fb_tk_red1_kernel(
    const __nv_bfloat16 * __restrict__ logits_bw,
    const int32_t * __restrict__ histogram,
    const int32_t * __restrict__ gmask,
    const int32_t * __restrict__ gram_enabled,
    const float * __restrict__ params,
    const int64_t * __restrict__ drafts,
    const int32_t * __restrict__ slots,
    DFlashColMeta * __restrict__ col_meta,
    float * __restrict__ tile_cs,
    int32_t * __restrict__ tile_cid,
    const int64_t hist_stride,
    const int64_t mask_stride,
    const int32_t capacity,
    const int32_t W,
    const int32_t V
) {
    const int rc = blockIdx.x;
    DFlashColMeta cm = col_meta[rc];
    if (cm.use_sparse != 0u || cm.col_valid == 0u) return;
    DFlashFBColState * st = fb_col_state_ptr(tile_cid, rc);
    if (st->need_tk == 0u) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = rc / W;
    const int col = rc - row * W;
    const int32_t sl = __ldg(slots + row);
    const int32_t safe = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);

    const float temp = __ldg(params + safe * 6 + 0);
    const float tp   = __ldg(params + safe * 6 + 1);
    const float mp   = __ldg(params + safe * 6 + 2);
    const float rep  = __ldg(params + safe * 6 + 3);
    const float pres = __ldg(params + safe * 6 + 4);
    const float freq = __ldg(params + safe * 6 + 5);
    const bool neutral = (rep == 1.0f) && (__float_as_int(pres) == 0) && (__float_as_int(freq) == 0);
    const bool gram_en = (__ldg(gram_enabled + safe) != 0);

    const __nv_bfloat16 * lrow = logits_bw + (int64_t)rc * V;
    const int32_t * hist_row = histogram + (int64_t)safe * hist_stride;
    const int32_t * gmask_row = gmask + (int64_t)safe * mask_stride;
    const int64_t * drafts_row = (W > 1 && drafts != nullptr) ? (drafts + (int64_t)row * (W - 1)) : nullptr;

    __shared__ uint32_t sm_wcnt[8][256];
    __shared__ uint32_t sm_prefix;
    __shared__ int32_t  sm_rem_k;
    __shared__ float    sm_fbuf[8];

    const uint32_t chosen0 = st->chosen0;
    const uint32_t bin_cnt = st->bin_cnt;
    const float m = cm.m;
    const float * cands = fb_cands_ptr(tile_cs, rc);

    if (tid == 0) {
        sm_prefix = chosen0 << 21;
        sm_rem_k = st->rem_k;
    }
    __syncthreads();

    // 3-pass exact radix over remaining 21 bits: [20..13] (8b), [12..5] (8b), [4..0] (5b)
    const int shifts[3]   = {13, 5, 0};
    const uint32_t masks[3] = {~0u << 21, ~0u << 13, ~0u << 5};
    const uint32_t bmasks[3] = {255u, 255u, 31u};
    const int max_bins[3] = {255, 255, 31};

    if (bin_cnt <= DFLASH_FB_MAX_CANDS) {
        const int n = min(static_cast<int>(st->cand_cnt), DFLASH_FB_MAX_CANDS);
        for (int pass = 0; pass < 3; ++pass) {
#pragma unroll
            for (int w = 0; w < 8; ++w) sm_wcnt[w][tid] = 0u;
            __syncthreads();
            const uint32_t cur_pref = sm_prefix;
            const int sh = shifts[pass];
            const uint32_t mk = masks[pass];
            const uint32_t bm = bmasks[pass];
            uint32_t * my_cnt = sm_wcnt[warp];
            for (int i = tid; i < n; i += 256) {
                const uint32_t o = float_to_ordered_u32(cands[i]);
                if ((o & mk) == cur_pref) atomicAdd(&my_cnt[(o >> sh) & bm], 1u);
            }
            __syncthreads();
            const uint32_t btot = sm_wcnt[0][tid] + sm_wcnt[1][tid] + sm_wcnt[2][tid] + sm_wcnt[3][tid]
                                + sm_wcnt[4][tid] + sm_wcnt[5][tid] + sm_wcnt[6][tid] + sm_wcnt[7][tid];
            __syncthreads();
            sm_wcnt[0][tid] = btot;
            __syncthreads();
            if (tid == 0) {
                int rem = sm_rem_k;
                uint32_t chosen = 0u;
                for (int bin = max_bins[pass]; bin >= 0; --bin) {
                    const int c = static_cast<int>(sm_wcnt[0][bin]);
                    if (c >= rem) { chosen = static_cast<uint32_t>(bin); break; }
                    rem -= c;
                }
                sm_prefix = cur_pref | (chosen << sh);
                sm_rem_k = rem;
            }
            __syncthreads();
        }
        const float pivot_k = ordered_u32_to_float(sm_prefix);
        float z_eq = 0.0f;
        for (int i = tid; i < n; i += 256) {
            const float sc = cands[i];
            if (sc >= pivot_k) z_eq += __expf(sc - m);
        }
        z_eq = warp_reduce_sum_f32(z_eq);
        if (lane == 0) sm_fbuf[warp] = z_eq;
        __syncthreads();
        if (warp == 0) {
            float s = warp_reduce_sum_f32((lane < 8) ? sm_fbuf[lane] : 0.0f);
            if (lane == 0) sm_fbuf[0] = st->z_gt + s;
        }
        __syncthreads();
    } else {
        // Rare pathological case: >4096 tokens inside one 11-bit score bin
        for (int pass = 0; pass < 3; ++pass) {
#pragma unroll
            for (int w = 0; w < 8; ++w) sm_wcnt[w][tid] = 0u;
            __syncthreads();
            const uint32_t cur_pref = sm_prefix;
            const int sh = shifts[pass];
            const uint32_t mk = masks[pass];
            const uint32_t bm = bmasks[pass];
            uint32_t * my_cnt = sm_wcnt[warp];
            for (int i = tid; i < V; i += 256) {
                const float sc = eval_dflash_target_score(
                    lrow, hist_row, gmask_row, drafts_row, col, i, V, temp, rep, pres, freq, neutral, gram_en
                );
                if (is_finite_bits(sc)) {
                    const uint32_t o = float_to_ordered_u32(sc);
                    if ((o & mk) == cur_pref) atomicAdd(&my_cnt[(o >> sh) & bm], 1u);
                }
            }
            __syncthreads();
            const uint32_t btot = sm_wcnt[0][tid] + sm_wcnt[1][tid] + sm_wcnt[2][tid] + sm_wcnt[3][tid]
                                + sm_wcnt[4][tid] + sm_wcnt[5][tid] + sm_wcnt[6][tid] + sm_wcnt[7][tid];
            __syncthreads();
            sm_wcnt[0][tid] = btot;
            __syncthreads();
            if (tid == 0) {
                int rem = sm_rem_k;
                uint32_t chosen = 0u;
                for (int bin = max_bins[pass]; bin >= 0; --bin) {
                    const int c = static_cast<int>(sm_wcnt[0][bin]);
                    if (c >= rem) { chosen = static_cast<uint32_t>(bin); break; }
                    rem -= c;
                }
                sm_prefix = cur_pref | (chosen << sh);
                sm_rem_k = rem;
            }
            __syncthreads();
        }
        const float pivot_k = ordered_u32_to_float(sm_prefix);
        float z_loc = 0.0f;
        for (int i = tid; i < V; i += 256) {
            const float sc = eval_dflash_target_score(
                lrow, hist_row, gmask_row, drafts_row, col, i, V, temp, rep, pres, freq, neutral, gram_en
            );
            if (is_finite_bits(sc) && sc >= pivot_k) z_loc += __expf(sc - m);
        }
        z_loc = warp_reduce_sum_f32(z_loc);
        if (lane == 0) sm_fbuf[warp] = z_loc;
        __syncthreads();
        if (warp == 0) {
            float s = warp_reduce_sum_f32((lane < 8) ? sm_fbuf[lane] : 0.0f);
            if (lane == 0) sm_fbuf[0] = s;
        }
        __syncthreads();
    }

    const float pivot_k = ordered_u32_to_float(sm_prefix);
    const float z_k = sm_fbuf[0];
    const bool z_ok = (z_k > 0.0f) && is_finite_bits(z_k);
    const float inv_zk = z_ok ? (1.0f / z_k) : 0.0f;
    const bool inv_ok = z_ok && (inv_zk > 0.0f) && is_finite_bits(inv_zk);
    const bool trivial_p = inv_ok && (tp >= 1.0f) && (mp <= 0.0f);

    if (tid == 0) {
        cm.pivot_k = pivot_k;
        cm.inv_zk = inv_ok ? inv_zk : 0.0f;
        st->z_k = z_k;
        st->need_tk = 0u;
        if (!inv_ok) {
            cm.col_valid = 0u; cm.col_ok = 0u; st->p_done = 1u;
        } else if (trivial_p) {
            cm.eff_pivot_p = 0.0f; cm.inv_final = inv_zk; cm.col_ok = 1u; st->p_done = 1u;
        } else {
            st->p_done = 0u; st->s_minp = 0.0f; st->sum_gt = 0.0f; st->rem_p = tp;
        }
        col_meta[rc] = cm;
    }
    __syncthreads();
    if (inv_ok && !trivial_p) {
        uint32_t * h = reinterpret_cast<uint32_t *>(tile_cs + (int64_t)rc * (DFLASH_TILES * DFLASH_MAX_SUP));
        for (int i = tid; i < DFLASH_TILES * DFLASH_MAX_SUP; i += 256) h[i] = 0u;
    }
}

__launch_bounds__(256, 2)
__global__ void sm87_dflash_fb_p_hist0_kernel(
    const __nv_bfloat16 * __restrict__ logits_bw,
    const int32_t * __restrict__ histogram,
    const int32_t * __restrict__ gmask,
    const int32_t * __restrict__ gram_enabled,
    const float * __restrict__ params,
    const int64_t * __restrict__ drafts,
    const int32_t * __restrict__ slots,
    const DFlashColMeta * __restrict__ col_meta,
    float * __restrict__ tile_cs,
    int32_t * __restrict__ tile_cid,
    const int64_t hist_stride,
    const int64_t mask_stride,
    const int32_t capacity,
    const int32_t W,
    const int32_t V
) {
    const int rc = blockIdx.y;
    const DFlashColMeta cm = col_meta[rc];
    if (cm.use_sparse != 0u || cm.col_valid == 0u) return;
    DFlashFBColState * st = fb_col_state_ptr(tile_cid, rc);
    if (st->p_done != 0u) return;

    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = rc / W;
    const int col = rc - row * W;
    const int32_t sl = __ldg(slots + row);
    const int32_t safe = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);

    const float temp = __ldg(params + safe * 6 + 0);
    const float tp   = __ldg(params + safe * 6 + 1);
    const float mp   = __ldg(params + safe * 6 + 2);
    const float rep  = __ldg(params + safe * 6 + 3);
    const float pres = __ldg(params + safe * 6 + 4);
    const float freq = __ldg(params + safe * 6 + 5);
    const bool neutral = (rep == 1.0f) && (__float_as_int(pres) == 0) && (__float_as_int(freq) == 0);
    const bool gram_en = (__ldg(gram_enabled + safe) != 0);
    const bool do_topp = (tp < 1.0f);

    const __nv_bfloat16 * lrow = logits_bw + (int64_t)rc * V;
    const int32_t * hist_row = histogram + (int64_t)safe * hist_stride;
    const int32_t * gmask_row = gmask + (int64_t)safe * mask_stride;
    const int64_t * drafts_row = (W > 1 && drafts != nullptr) ? (drafts + (int64_t)row * (W - 1)) : nullptr;

    __shared__ float    sm_mass[DFLASH_FB_BINS];
    __shared__ uint32_t sm_cnt[DFLASH_FB_BINS];
    __shared__ float    sm_f[8];

    if (do_topp) {
        for (int i = tid; i < DFLASH_FB_BINS; i += 256) {
            sm_mass[i] = 0.0f;
            sm_cnt[i] = 0u;
        }
        __syncthreads();
    }

    const float m = cm.m;
    const float inv_zk = cm.inv_zk;
    const float pivot_k = cm.pivot_k;
    const float min_p_thresh = inv_zk * mp;

    const int tile_stride = (V + DFLASH_FB_TILES - 1) / DFLASH_FB_TILES;
    const int v_start = blk * tile_stride;
    const int v_end   = min(V, v_start + tile_stride);

    float s_minp_loc = 0.0f;
    for (int i = v_start + tid; i < v_end; i += 256) {
        const float sc = eval_dflash_target_score(
            lrow, hist_row, gmask_row, drafts_row, col, i, V, temp, rep, pres, freq, neutral, gram_en
        );
        if (is_finite_bits(sc) && sc >= pivot_k) {
            const float p = __expf(sc - m) * inv_zk;
            if (p > 0.0f) {
                if (p >= min_p_thresh) s_minp_loc += p;
                if (do_topp) {
                    const uint32_t u = (p >= 2.0f) ? 0x3FFFFFFFu : __float_as_uint(p);
                    const uint32_t bin = u >> 19;
                    atomicAdd(&sm_mass[bin], p);
                    atomicAdd(&sm_cnt[bin], 1u);
                }
            }
        }
    }

    s_minp_loc = warp_reduce_sum_f32(s_minp_loc);
    if (lane == 0) sm_f[warp] = s_minp_loc;
    __syncthreads();
    if (warp == 0) {
        float s = warp_reduce_sum_f32((lane < 8) ? sm_f[lane] : 0.0f);
        if (lane == 0 && s > 0.0f) atomicAdd(&st->s_minp, s);
    }

    if (do_topp) {
        float * g_mass = fb_hist_f32_ptr(tile_cs, rc);
        uint32_t * g_cnt = fb_hist_u32_ptr(tile_cs, rc);
        for (int i = tid; i < DFLASH_FB_BINS; i += 256) {
            const uint32_t c = sm_cnt[i];
            if (c != 0u) {
                atomicAdd(&g_cnt[i], c);
                atomicAdd(&g_mass[i], sm_mass[i]);
            }
        }
    }
}

__launch_bounds__(256, 2)
__global__ void sm87_dflash_fb_p_red0_kernel(
    const int32_t * __restrict__ slots,
    const float * __restrict__ params,
    DFlashColMeta * __restrict__ col_meta,
    float * __restrict__ tile_cs,
    int32_t * __restrict__ tile_cid,
    const int32_t capacity,
    const int32_t W
) {
    const int rc = blockIdx.x;
    DFlashColMeta cm = col_meta[rc];
    if (cm.use_sparse != 0u || cm.col_valid == 0u) return;
    DFlashFBColState * st = fb_col_state_ptr(tile_cid, rc);
    if (st->p_done != 0u) return;

    const int tid = threadIdx.x;
    const int row = rc / W;
    const int32_t sl = __ldg(slots + row);
    const int32_t safe = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);
    const float tp = __ldg(params + safe * 6 + 1);
    const float mp = __ldg(params + safe * 6 + 2);
    const float min_p_thresh = cm.inv_zk * mp;

    if (tp >= 1.0f) {
        if (tid == 0) {
            fb_finalize_col_p(cm, st, min_p_thresh, st->s_minp);
            col_meta[rc] = cm;
        }
        return;
    }

    __shared__ float    sm_mass[DFLASH_FB_BINS];
    __shared__ uint32_t sm_cnt[DFLASH_FB_BINS];
    __shared__ float    sm_grp[256];

    const float * g_mass = fb_hist_f32_ptr(tile_cs, rc);
    const uint32_t * g_cnt = fb_hist_u32_ptr(tile_cs, rc);
    float gsum = 0.0f;
    const int base = tid * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float mv = g_mass[base + j];
        sm_mass[base + j] = mv;
        sm_cnt[base + j] = g_cnt[base + j];
        gsum += mv;
    }
    sm_grp[tid] = gsum;
    __syncthreads();

    if (tid == 0) {
        float rem = tp;
        float sum_gt = 0.0f;
        int chosen_grp = -1;
        for (int g = 255; g >= 0; --g) {
            const float gm = sm_grp[g];
            if (gm >= rem) { chosen_grp = g; break; }
            rem -= gm;
            sum_gt += gm;
        }
        if (chosen_grp < 0) {
            fb_finalize_col_p(cm, st, min_p_thresh, st->s_minp);
            col_meta[rc] = cm;
            return;
        }
        uint32_t chosen = 0u;
        bool found = false;
        for (int j = 7; j >= 0; --j) {
            const int bin = chosen_grp * 8 + j;
            const float bm = sm_mass[bin];
            if (bm >= rem) { chosen = static_cast<uint32_t>(bin); found = true; break; }
            rem -= bm;
            sum_gt += bm;
        }
        if (!found) {
            // Tiny FP32 sum_grp vs per-bin rounding: pick lowest non-empty bin in chosen_grp
            for (int j = 0; j < 8; ++j) {
                const int bin = chosen_grp * 8 + j;
                if (sm_cnt[bin] > 0u) { chosen = static_cast<uint32_t>(bin); found = true; break; }
            }
            if (!found) {
                fb_finalize_col_p(cm, st, min_p_thresh, st->s_minp);
                col_meta[rc] = cm;
                return;
            }
        }
        const float p_lo = __uint_as_float(chosen << 19);
        const float p_hi = __uint_as_float(((chosen + 1u) << 19) - 1u);
        if (min_p_thresh >= p_hi) {
            // min_p strictly dominates top_p: s_minp is already exact!
            fb_finalize_col_p(cm, st, min_p_thresh, st->s_minp);
            col_meta[rc] = cm;
            return;
        }
        const float zk = st->z_k;
        const float lo_arg = p_lo * zk;
        const float hi_arg = p_hi * zk;
        st->chosen0 = chosen;
        st->rem_p = fmaxf(rem, 0.0f);
        st->sum_gt = sum_gt;
        st->bin_cnt = sm_cnt[chosen];
        st->cand_cnt = 0u;
        st->sc_lo = (lo_arg > 1e-38f) ? (cm.m + logf(lo_arg) - 0.1f) : -INFINITY;
        st->sc_hi = (hi_arg > 1e-38f && is_finite_bits(hi_arg)) ? (cm.m + logf(hi_arg) + 0.1f) : INFINITY;
    }
}

__launch_bounds__(256, 2)
__global__ void sm87_dflash_fb_p_collect_kernel(
    const __nv_bfloat16 * __restrict__ logits_bw,
    const int32_t * __restrict__ histogram,
    const int32_t * __restrict__ gmask,
    const int32_t * __restrict__ gram_enabled,
    const float * __restrict__ params,
    const int64_t * __restrict__ drafts,
    const int32_t * __restrict__ slots,
    const DFlashColMeta * __restrict__ col_meta,
    float * __restrict__ tile_cs,
    int32_t * __restrict__ tile_cid,
    const int64_t hist_stride,
    const int64_t mask_stride,
    const int32_t capacity,
    const int32_t W,
    const int32_t V
) {
    const int rc = blockIdx.y;
    const DFlashColMeta cm = col_meta[rc];
    if (cm.use_sparse != 0u || cm.col_valid == 0u) return;
    DFlashFBColState * st = fb_col_state_ptr(tile_cid, rc);
    if (st->p_done != 0u || st->bin_cnt > DFLASH_FB_MAX_CANDS) return;

    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int row = rc / W;
    const int col = rc - row * W;
    const int32_t sl = __ldg(slots + row);
    const int32_t safe = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);

    const float temp = __ldg(params + safe * 6 + 0);
    const float rep  = __ldg(params + safe * 6 + 3);
    const float pres = __ldg(params + safe * 6 + 4);
    const float freq = __ldg(params + safe * 6 + 5);
    const bool neutral = (rep == 1.0f) && (__float_as_int(pres) == 0) && (__float_as_int(freq) == 0);
    const bool gram_en = (__ldg(gram_enabled + safe) != 0);

    const __nv_bfloat16 * lrow = logits_bw + (int64_t)rc * V;
    const int32_t * hist_row = histogram + (int64_t)safe * hist_stride;
    const int32_t * gmask_row = gmask + (int64_t)safe * mask_stride;
    const int64_t * drafts_row = (W > 1 && drafts != nullptr) ? (drafts + (int64_t)row * (W - 1)) : nullptr;

    const float m = cm.m;
    const float inv_zk = cm.inv_zk;
    const float pivot_k = cm.pivot_k;
    const float sc_lo = fmaxf(pivot_k, st->sc_lo);
    const float sc_hi = st->sc_hi;
    const uint32_t chosen0 = st->chosen0;
    float * cands = fb_cands_ptr(tile_cs, rc);

    const int tile_stride = (V + DFLASH_FB_TILES - 1) / DFLASH_FB_TILES;
    const int v_start = blk * tile_stride;
    const int v_end   = min(V, v_start + tile_stride);

    for (int i = v_start + tid; i < v_end; i += 256) {
        const float sc = eval_dflash_target_score(
            lrow, hist_row, gmask_row, drafts_row, col, i, V, temp, rep, pres, freq, neutral, gram_en
        );
        if (is_finite_bits(sc) && sc >= sc_lo && sc <= sc_hi) {
            const float p = __expf(sc - m) * inv_zk;
            if (p > 0.0f) {
                const uint32_t u = (p >= 2.0f) ? 0x3FFFFFFFu : __float_as_uint(p);
                if ((u >> 19) == chosen0) {
                    const uint32_t pos = atomicAdd(&st->cand_cnt, 1u);
                    if (pos < DFLASH_FB_MAX_CANDS) cands[pos] = p;
                }
            }
        }
    }
}

__launch_bounds__(256, 2)
__global__ void sm87_dflash_fb_p_red1_kernel(
    const __nv_bfloat16 * __restrict__ logits_bw,
    const int32_t * __restrict__ histogram,
    const int32_t * __restrict__ gmask,
    const int32_t * __restrict__ gram_enabled,
    const float * __restrict__ params,
    const int64_t * __restrict__ drafts,
    const int32_t * __restrict__ slots,
    DFlashColMeta * __restrict__ col_meta,
    float * __restrict__ tile_cs,
    int32_t * __restrict__ tile_cid,
    const int64_t hist_stride,
    const int64_t mask_stride,
    const int32_t capacity,
    const int32_t W,
    const int32_t V
) {
    const int rc = blockIdx.x;
    DFlashColMeta cm = col_meta[rc];
    if (cm.use_sparse != 0u || cm.col_valid == 0u) return;
    DFlashFBColState * st = fb_col_state_ptr(tile_cid, rc);
    if (st->p_done != 0u) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = rc / W;
    const int col = rc - row * W;
    const int32_t sl = __ldg(slots + row);
    const int32_t safe = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);

    const float temp = __ldg(params + safe * 6 + 0);
    const float mp   = __ldg(params + safe * 6 + 2);
    const float rep  = __ldg(params + safe * 6 + 3);
    const float pres = __ldg(params + safe * 6 + 4);
    const float freq = __ldg(params + safe * 6 + 5);
    const bool neutral = (rep == 1.0f) && (__float_as_int(pres) == 0) && (__float_as_int(freq) == 0);
    const bool gram_en = (__ldg(gram_enabled + safe) != 0);

    const __nv_bfloat16 * lrow = logits_bw + (int64_t)rc * V;
    const int32_t * hist_row = histogram + (int64_t)safe * hist_stride;
    const int32_t * gmask_row = gmask + (int64_t)safe * mask_stride;
    const int64_t * drafts_row = (W > 1 && drafts != nullptr) ? (drafts + (int64_t)row * (W - 1)) : nullptr;

    __shared__ float    sm_wmass[8][256];
    __shared__ uint32_t sm_prefix;
    __shared__ float    sm_rem_p;
    __shared__ int      sm_stop;
    __shared__ float    sm_fbuf[8];

    const uint32_t chosen0 = st->chosen0;
    const uint32_t bin_cnt = st->bin_cnt;
    const float m = cm.m;
    const float inv_zk = cm.inv_zk;
    const float pivot_k = cm.pivot_k;
    const float min_p_thresh = inv_zk * mp;
    const float * cands = fb_cands_ptr(tile_cs, rc);

    if (tid == 0) {
        sm_prefix = chosen0 << 19;
        sm_rem_p = st->rem_p;
        sm_stop = 0;
    }
    __syncthreads();

    // 3-pass exact radix over remaining 19 bits: [18..11] (8b), [10..3] (8b), [2..0] (3b)
    const int shifts[3]      = {11, 3, 0};
    const uint32_t masks[3]  = {~0u << 19, ~0u << 11, ~0u << 3};
    const uint32_t bmasks[3] = {255u, 255u, 7u};
    const int max_bins[3]    = {255, 255, 7};

    if (bin_cnt <= DFLASH_FB_MAX_CANDS) {
        const int n = min(static_cast<int>(st->cand_cnt), DFLASH_FB_MAX_CANDS);
        for (int pass = 0; pass < 3; ++pass) {
            if (sm_stop != 0) break;
#pragma unroll
            for (int w = 0; w < 8; ++w) sm_wmass[w][tid] = 0.0f;
            __syncthreads();
            const uint32_t cur_pref = sm_prefix;
            const int sh = shifts[pass];
            const uint32_t mk = masks[pass];
            const uint32_t bm = bmasks[pass];
            float * my_mass = sm_wmass[warp];
            for (int i = tid; i < n; i += 256) {
                const float p = cands[i];
                const uint32_t u = (p >= 2.0f) ? 0x3FFFFFFFu : __float_as_uint(p);
                if ((u & mk) == cur_pref) atomicAdd(&my_mass[(u >> sh) & bm], p);
            }
            __syncthreads();
            const float btot = sm_wmass[0][tid] + sm_wmass[1][tid] + sm_wmass[2][tid] + sm_wmass[3][tid]
                             + sm_wmass[4][tid] + sm_wmass[5][tid] + sm_wmass[6][tid] + sm_wmass[7][tid];
            __syncthreads();
            sm_wmass[0][tid] = btot;
            __syncthreads();
            if (tid == 0) {
                float rem = sm_rem_p;
                uint32_t chosen = 0u;
                bool found = false;
                for (int bin = max_bins[pass]; bin >= 0; --bin) {
                    const float mv = sm_wmass[0][bin];
                    if (mv >= rem) { chosen = static_cast<uint32_t>(bin); found = true; break; }
                    rem -= mv;
                }
                if (found) {
                    sm_prefix = cur_pref | (chosen << sh);
                    sm_rem_p = rem;
                } else {
                    sm_stop = 1;
                }
            }
            __syncthreads();
        }
        const float pivot_p = __uint_as_float(sm_prefix);
        const float eff_pivot_p = fmaxf(pivot_p, min_p_thresh);
        if (eff_pivot_p > pivot_p) {
            if (tid == 0) {
                fb_finalize_col_p(cm, st, eff_pivot_p, st->s_minp);
                col_meta[rc] = cm;
            }
            return;
        }
        float s_bin = 0.0f;
        for (int i = tid; i < n; i += 256) {
            const float p = cands[i];
            if (p >= eff_pivot_p) s_bin += p;
        }
        s_bin = warp_reduce_sum_f32(s_bin);
        if (lane == 0) sm_fbuf[warp] = s_bin;
        __syncthreads();
        if (warp == 0) {
            float s = warp_reduce_sum_f32((lane < 8) ? sm_fbuf[lane] : 0.0f);
            if (lane == 0) {
                fb_finalize_col_p(cm, st, eff_pivot_p, st->sum_gt + s);
                col_meta[rc] = cm;
            }
        }
    } else {
        // Rare pathological case: >4096 tokens inside one 11-bit prob bin
        const float sc_lo = fmaxf(pivot_k, st->sc_lo);
        const float sc_hi = st->sc_hi;
        for (int pass = 0; pass < 3; ++pass) {
            if (sm_stop != 0) break;
#pragma unroll
            for (int w = 0; w < 8; ++w) sm_wmass[w][tid] = 0.0f;
            __syncthreads();
            const uint32_t cur_pref = sm_prefix;
            const int sh = shifts[pass];
            const uint32_t mk = masks[pass];
            const uint32_t bm = bmasks[pass];
            float * my_mass = sm_wmass[warp];
            for (int i = tid; i < V; i += 256) {
                const float sc = eval_dflash_target_score(
                    lrow, hist_row, gmask_row, drafts_row, col, i, V, temp, rep, pres, freq, neutral, gram_en
                );
                if (is_finite_bits(sc) && sc >= sc_lo && sc <= sc_hi) {
                    const float p = __expf(sc - m) * inv_zk;
                    if (p > 0.0f) {
                        const uint32_t u = (p >= 2.0f) ? 0x3FFFFFFFu : __float_as_uint(p);
                        if ((u & mk) == cur_pref) atomicAdd(&my_mass[(u >> sh) & bm], p);
                    }
                }
            }
            __syncthreads();
            const float btot = sm_wmass[0][tid] + sm_wmass[1][tid] + sm_wmass[2][tid] + sm_wmass[3][tid]
                             + sm_wmass[4][tid] + sm_wmass[5][tid] + sm_wmass[6][tid] + sm_wmass[7][tid];
            __syncthreads();
            sm_wmass[0][tid] = btot;
            __syncthreads();
            if (tid == 0) {
                float rem = sm_rem_p;
                uint32_t chosen = 0u;
                bool found = false;
                for (int bin = max_bins[pass]; bin >= 0; --bin) {
                    const float mv = sm_wmass[0][bin];
                    if (mv >= rem) { chosen = static_cast<uint32_t>(bin); found = true; break; }
                    rem -= mv;
                }
                if (found) {
                    sm_prefix = cur_pref | (chosen << sh);
                    sm_rem_p = rem;
                } else {
                    sm_stop = 1;
                }
            }
            __syncthreads();
        }
        const float pivot_p = __uint_as_float(sm_prefix);
        const float eff_pivot_p = fmaxf(pivot_p, min_p_thresh);
        if (eff_pivot_p > pivot_p) {
            if (tid == 0) {
                fb_finalize_col_p(cm, st, eff_pivot_p, st->s_minp);
                col_meta[rc] = cm;
            }
            return;
        }
        float s_bin = 0.0f;
        for (int i = tid; i < V; i += 256) {
            const float sc = eval_dflash_target_score(
                lrow, hist_row, gmask_row, drafts_row, col, i, V, temp, rep, pres, freq, neutral, gram_en
            );
            if (is_finite_bits(sc) && sc >= sc_lo && sc <= sc_hi) {
                const float p = __expf(sc - m) * inv_zk;
                if (p > 0.0f) {
                    const uint32_t u = (p >= 2.0f) ? 0x3FFFFFFFu : __float_as_uint(p);
                    if ((u >> 19) == chosen0 && p >= eff_pivot_p) s_bin += p;
                }
            }
        }
        s_bin = warp_reduce_sum_f32(s_bin);
        if (lane == 0) sm_fbuf[warp] = s_bin;
        __syncthreads();
        if (warp == 0) {
            float s = warp_reduce_sum_f32((lane < 8) ? sm_fbuf[lane] : 0.0f);
            if (lane == 0) {
                fb_finalize_col_p(cm, st, eff_pivot_p, st->sum_gt + s);
                col_meta[rc] = cm;
            }
        }
    }
}

__launch_bounds__(64, 8)
__global__ void sm87_dflash_fb_chain_kernel(
    const int32_t * __restrict__ need_fallback,
    const __nv_bfloat16 * __restrict__ logits_bw,
    const int32_t * __restrict__ histogram,
    const int32_t * __restrict__ gmask,
    const int32_t * __restrict__ gram_enabled,
    const float * __restrict__ params,
    const DFlashColMeta * __restrict__ col_meta,
    const int64_t * __restrict__ draft_sup_ids,
    const float * __restrict__ draft_sup_probs,
    const int64_t * __restrict__ drafts,
    const uint8_t * __restrict__ draft_valid,
    const int32_t * __restrict__ slots,
    const int64_t * __restrict__ generations,
    const int32_t * __restrict__ live_rows,
    const int64_t * __restrict__ req_gen,
    const int32_t * __restrict__ req_status,
    const uint64_t * __restrict__ req_seed,
    const int64_t * __restrict__ rng_gen,
    const int64_t * __restrict__ rng_off,
    const int32_t * __restrict__ token_limits,
    int32_t * __restrict__ tile_cid,
    int64_t * __restrict__ out_token_ids,
    int32_t * __restrict__ out_proposed_count,
    int32_t * __restrict__ out_accepted_drafts,
    int32_t * __restrict__ out_offered_drafts,
    uint8_t * __restrict__ out_valid,
    int64_t * __restrict__ out_rng_increment,
    float * __restrict__ out_survival,
    const int64_t hist_stride,
    const int64_t mask_stride,
    const int32_t capacity,
    const int32_t B,
    const int32_t W,
    const int32_t V
) {
    const int b = blockIdx.x;
    if (__ldg(need_fallback + b) == 0) return;

    const int tid = threadIdx.x; // 0..63
    const int lim = __ldg(token_limits + b);
    const int eff_lim = min(W, max(0, lim));
    const int num_drafts = W - 1;
    const int active_drafts = min(num_drafts, max(0, lim - 1));

    const int32_t slot = __ldg(slots + b);
    const int32_t safe = (slot < 0) ? 0 : ((slot >= capacity) ? (capacity - 1) : slot);
    const float temp = __ldg(params + safe * 6 + 0);
    const float rep  = __ldg(params + safe * 6 + 3);
    const float pres = __ldg(params + safe * 6 + 4);
    const float freq = __ldg(params + safe * 6 + 5);
    const bool neutral = (rep == 1.0f) && (__float_as_int(pres) == 0) && (__float_as_int(freq) == 0);
    const bool gram_en = (__ldg(gram_enabled + safe) != 0);

    const int32_t * hist_row = histogram + (int64_t)safe * hist_stride;
    const int32_t * gmask_row = gmask + (int64_t)safe * mask_stride;
    const int64_t * drafts_row = (W > 1 && drafts != nullptr) ? (drafts + (int64_t)b * num_drafts) : nullptr;

    __shared__ int32_t sm_did[16][64];
    __shared__ float   sm_dp[16][64];
    __shared__ uint8_t sm_downer[16][64];
    __shared__ uint8_t sm_dcol_ok[16];

    for (int d = 0; d < active_drafts; ++d) {
        const int64_t base = ((int64_t)b * num_drafts + d) * DFLASH_MAX_SUP;
        const int64_t id64 = draft_sup_ids[base + tid];
        sm_did[d][tid] = (id64 >= 0 && id64 < V) ? static_cast<int32_t>(id64) : -1;
        sm_dp[d][tid] = draft_sup_probs[base + tid];
        __syncthreads();
        bool owner = (sm_did[d][tid] >= 0);
        if (owner) {
            const int32_t my_id = sm_did[d][tid];
            for (int j = tid + 1; j < DFLASH_MAX_SUP; ++j) {
                if (sm_did[d][j] == my_id) { owner = false; break; }
            }
        }
        sm_downer[d][tid] = owner ? 1u : 0u;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            bool ok = true;
            for (int j = 0; j < DFLASH_MAX_SUP; ++j) {
                if (sm_downer[d][j]) {
                    const float v = sm_dp[d][j];
                    if (!(v >= 0.0f && is_finite_bits(v))) ok = false;
                    s += v;
                }
            }
            sm_dcol_ok[d] = (ok && is_finite_bits(s) && (fabsf(s - 1.0f) <= 1e-4f)) ? 1u : 0u;
        }
        __syncthreads();
    }

    if (tid != 0) return;

    DFlashFBReqState * req_st = fb_req_state_ptr(tile_cid, b, W);

    const int lr = __ldg(live_rows);
    auto is_sel = [&](const int r) -> bool {
        const int32_t sl = __ldg(slots + r);
        const int32_t sf = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);
        return (r < lr) && (lr >= 0) && (lr <= B) && (sl >= 0) && (sl < capacity)
            && (__ldg(req_gen + sf) == __ldg(generations + r));
    };
    int sharing = 0;
    for (int r = 0; r < B; ++r) {
        if (is_sel(r) && __ldg(slots + r) == slot) sharing += 1;
    }
    const bool live = is_sel(b) && (sharing <= 1) && (__ldg(req_status + safe) == 1);
    bool valid = live && (lim >= 1) && (lim <= W);
    for (int d = 0; d < active_drafts; ++d) {
        const int64_t did = drafts[(int64_t)b * num_drafts + d];
        valid = valid && (draft_valid[(int64_t)b * num_drafts + d] != 0u)
                      && (did >= 0 && did < V)
                      && (sm_dcol_ok[d] != 0u);
    }
    for (int c = 0; c < eff_lim; ++c) {
        const DFlashColMeta cm = col_meta[b * W + c];
        valid = valid && (cm.col_valid != 0u) && (cm.col_ok != 0u);
    }

    const int32_t offered = min(max(lim - 1, 0), num_drafts);
    out_valid[b] = valid ? 1u : 0u;
    out_offered_drafts[b] = offered;

    if (!valid) {
        out_accepted_drafts[b] = 0;
        out_proposed_count[b] = 0;
        out_rng_increment[b] = 0;
        for (int c = 0; c < W; ++c) out_token_ids[(int64_t)b * W + c] = -1;
        if (out_survival != nullptr) {
            for (int d = 0; d < num_drafts; ++d) out_survival[(int64_t)b * num_drafts + d] = -1.0f;
        }
        req_st->pos = -1;
        req_st->u_res = 0.0f;
        return;
    }

    auto eval_q_col = [&](const int c, const int tok) -> float {
        if (c >= lim) return (tok == 0) ? 1.0f : 0.0f;
        const DFlashColMeta cm = col_meta[b * W + c];
        const __nv_bfloat16 * lrow = logits_bw + (int64_t)(b * W + c) * V;
        const float sc = eval_dflash_target_score(
            lrow, hist_row, gmask_row, drafts_row, c, tok, V, temp, rep, pres, freq, neutral, gram_en
        );
        if (is_finite_bits(sc) && sc >= cm.pivot_k) {
            const float e = __expf(sc - cm.m);
            const float p = e * cm.inv_zk;
            if (p > 0.0f && p >= cm.eff_pivot_p) return e * cm.inv_final;
        }
        return 0.0f;
    };

    auto get_draft_p = [&](const int d, const int32_t tok) -> float {
        if (d >= lim - 1) return (tok == 0) ? 1.0f : 0.0f;
        for (int j = 0; j < DFLASH_MAX_SUP; ++j) {
            if (sm_downer[d][j] && sm_did[d][j] == tok) return sm_dp[d][j];
        }
        return 0.0f;
    };

    const uint64_t philox_seed = __ldg(req_seed + safe) ^ DFLASH_TARGET_RNG_DOMAIN;
    const uint64_t philox_off  = (__ldg(rng_gen + safe) == __ldg(generations + b))
        ? static_cast<uint64_t>(__ldg(rng_off + safe)) : 0ULL;
    curandStatePhilox4_32_10_t rng_st;
    curand_init(philox_seed, 0, philox_off, &rng_st);

    int pos = num_drafts;
    for (int i = 0; i < num_drafts; ++i) {
        const int32_t did = (i < lim - 1) ? static_cast<int32_t>(drafts[(int64_t)b * num_drafts + i]) : 0;
        const float q = eval_q_col(i, did);
        const float p = get_draft_p(i, did);
        const float u = curand_uniform(&rng_st);
        if ((p > 0.0f && q >= p) || u * p < q) {
            out_token_ids[(int64_t)b * W + i] = static_cast<int64_t>(did);
        } else {
            pos = i;
            break;
        }
    }
    for (int i = pos; i < num_drafts; ++i) {
        (void)curand_uniform(&rng_st);
    }
    const float u_res = curand_uniform(&rng_st);

    for (int c = pos + 1; c < W; ++c) out_token_ids[(int64_t)b * W + c] = -1;
    const int32_t accepted = min(pos, offered);
    out_accepted_drafts[b] = accepted;
    out_proposed_count[b]  = accepted + 1;
    out_rng_increment[b]   = static_cast<int64_t>(4 * ((W + 1 + 3) / 4));

    if (num_drafts > 0 && out_survival != nullptr) {
        float surv = 1.0f;
        for (int d = 0; d < num_drafts; ++d) {
            const int32_t did = (d < lim - 1) ? static_cast<int32_t>(drafts[(int64_t)b * num_drafts + d]) : 0;
            const float p = get_draft_p(d, did);
            const float q = eval_q_col(d, did);
            const float ratio = (p > 0.0f) ? fminf(q / p, 1.0f) : ((q > 0.0f) ? 1.0f : 0.0f);
            surv = (d == 0) ? ratio : (surv * ratio);
            out_survival[(int64_t)b * num_drafts + d] = surv;
        }
    }

    if (pos >= lim) {
        out_token_ids[(int64_t)b * W + pos] = 0;
        req_st->pos = -1;
        req_st->u_res = 0.0f;
    } else {
        req_st->pos = pos;
        req_st->u_res = u_res;
    }
}

__device__ __forceinline__ void load_draft_row_bloom(
    const int b,
    const int pos,
    const int lim,
    const int num_drafts,
    const int V,
    const int64_t * __restrict__ draft_sup_ids,
    const float * __restrict__ draft_sup_probs,
    const int tid,
    int32_t * sm_raw_id,
    float * sm_raw_p,
    int32_t * sm_did,
    float * sm_dp,
    uint32_t * sm_bloom,
    int32_t & sm_d_cnt
) {
    if (tid < 64) sm_bloom[tid] = 0u;
    if (tid == 0) sm_d_cnt = 0;
    if (pos < num_drafts && pos < lim - 1 && draft_sup_ids != nullptr) {
        if (tid < 64) {
            const int64_t base = ((int64_t)b * num_drafts + pos) * DFLASH_MAX_SUP;
            const int64_t id64 = draft_sup_ids[base + tid];
            sm_raw_id[tid] = (id64 >= 0 && id64 < V) ? static_cast<int32_t>(id64) : -1;
            sm_raw_p[tid] = draft_sup_probs[base + tid];
        }
        __syncthreads();
        if (tid < 64) {
            const int32_t my_id = sm_raw_id[tid];
            bool owner = (my_id >= 0);
            if (owner) {
                for (int j = tid + 1; j < DFLASH_MAX_SUP; ++j) {
                    if (sm_raw_id[j] == my_id) { owner = false; break; }
                }
            }
            if (owner) {
                const int p_idx = atomicAdd(&sm_d_cnt, 1);
                sm_did[p_idx] = my_id;
                sm_dp[p_idx] = sm_raw_p[tid];
                atomicOr(&sm_bloom[(my_id & 2047) >> 5], 1u << (my_id & 31));
            }
        }
    } else if (pos < num_drafts && pos >= lim - 1) {
        if (tid == 0) {
            sm_did[0] = 0;
            sm_dp[0] = 1.0f;
            sm_d_cnt = 1;
            sm_bloom[0] = 1u;
        }
    }
    __syncthreads();
}

__launch_bounds__(128, 4)
__global__ void sm87_dflash_fb_res_tile_sum_kernel(
    const int32_t * __restrict__ need_fallback,
    const __nv_bfloat16 * __restrict__ logits_bw,
    const int32_t * __restrict__ histogram,
    const int32_t * __restrict__ gmask,
    const int32_t * __restrict__ gram_enabled,
    const float * __restrict__ params,
    const DFlashColMeta * __restrict__ col_meta,
    const int64_t * __restrict__ draft_sup_ids,
    const float * __restrict__ draft_sup_probs,
    const int64_t * __restrict__ drafts,
    const int32_t * __restrict__ slots,
    const int32_t * __restrict__ token_limits,
    int32_t * __restrict__ tile_cid,
    const int64_t hist_stride,
    const int64_t mask_stride,
    const int32_t capacity,
    const int32_t W,
    const int32_t V
) {
    const int b = blockIdx.y;
    if (__ldg(need_fallback + b) == 0) return;
    const DFlashFBReqState req_st = *fb_req_state_ptr(tile_cid, b, W);
    const int pos = req_st.pos;
    if (pos < 0) return;

    const int blk = blockIdx.x; // 0..63
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lim = __ldg(token_limits + b);
    const int num_drafts = W - 1;

    __shared__ int32_t  sm_raw_id[64];
    __shared__ float    sm_raw_p[64];
    __shared__ int32_t  sm_did[64];
    __shared__ float    sm_dp[64];
    __shared__ uint32_t sm_bloom[64];
    __shared__ int32_t  sm_d_cnt;
    __shared__ float    sm_f[4];
    __shared__ int32_t  sm_i[4];

    load_draft_row_bloom(
        b, pos, lim, num_drafts, V, draft_sup_ids, draft_sup_probs, tid,
        sm_raw_id, sm_raw_p, sm_did, sm_dp, sm_bloom, sm_d_cnt
    );

    const int32_t sl = __ldg(slots + b);
    const int32_t safe = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);
    const float temp = __ldg(params + safe * 6 + 0);
    const float rep  = __ldg(params + safe * 6 + 3);
    const float pres = __ldg(params + safe * 6 + 4);
    const float freq = __ldg(params + safe * 6 + 5);
    const bool neutral = (rep == 1.0f) && (__float_as_int(pres) == 0) && (__float_as_int(freq) == 0);
    const bool gram_en = (__ldg(gram_enabled + safe) != 0);

    const DFlashColMeta cm = col_meta[b * W + pos];
    const __nv_bfloat16 * lrow = logits_bw + (int64_t)(b * W + pos) * V;
    const int32_t * hist_row = histogram + (int64_t)safe * hist_stride;
    const int32_t * gmask_row = gmask + (int64_t)safe * mask_stride;
    const int64_t * drafts_row = (W > 1 && drafts != nullptr) ? (drafts + (int64_t)b * num_drafts) : nullptr;

    float sc_q_lo = cm.pivot_k;
    if (cm.eff_pivot_p > 0.0f && cm.inv_zk > 0.0f) {
        const float e_lo = cm.eff_pivot_p / cm.inv_zk;
        if (e_lo > 1e-38f && is_finite_bits(e_lo)) sc_q_lo = fmaxf(sc_q_lo, cm.m + logf(e_lo) - 0.1f);
    }
    const int d_cnt = sm_d_cnt;

    const int tile_stride = (V + DFLASH_TILES - 1) / DFLASH_TILES;
    const int v_start = blk * tile_stride;
    const int v_end   = min(V, v_start + tile_stride);

    float lsum = 0.0f;
    int llast = -1;
    for (int tok = v_start + tid; tok < v_end; tok += 128) {
        const float sc = eval_dflash_target_score(
            lrow, hist_row, gmask_row, drafts_row, pos, tok, V, temp, rep, pres, freq, neutral, gram_en
        );
        if (is_finite_bits(sc) && sc >= sc_q_lo && sc >= cm.pivot_k) {
            const float e = __expf(sc - cm.m);
            const float p = e * cm.inv_zk;
            if (p > 0.0f && p >= cm.eff_pivot_p) {
                const float q = e * cm.inv_final;
                float dp = 0.0f;
                if (d_cnt > 0 && (((sm_bloom[(tok & 2047) >> 5] >> (tok & 31)) & 1u) != 0u)) {
                    for (int j = 0; j < d_cnt; ++j) {
                        if (sm_did[j] == tok) { dp = sm_dp[j]; break; }
                    }
                }
                const float r = fmaxf(q - dp, 0.0f);
                if (r > 0.0f) {
                    lsum += r;
                    if (tok > llast) llast = tok;
                }
            }
        }
    }

    lsum = warp_reduce_sum_f32(lsum);
    llast = warp_reduce_max_i32(llast);
    if (lane == 0) { sm_f[warp] = lsum; sm_i[warp] = llast; }
    __syncthreads();
    if (warp == 0) {
        float s = warp_reduce_sum_f32((lane < 4) ? sm_f[lane] : 0.0f);
        int lv = warp_reduce_max_i32((lane < 4) ? sm_i[lane] : -1);
        if (lane == 0) {
            fb_res_tile_sum_ptr(tile_cid, b, W)[blk] = s;
            fb_res_tile_last_ptr(tile_cid, b, W)[blk] = lv;
        }
    }
}

__launch_bounds__(256, 2)
__global__ void sm87_dflash_fb_res_sample_kernel(
    const int32_t * __restrict__ need_fallback,
    const __nv_bfloat16 * __restrict__ logits_bw,
    const int32_t * __restrict__ histogram,
    const int32_t * __restrict__ gmask,
    const int32_t * __restrict__ gram_enabled,
    const float * __restrict__ params,
    const DFlashColMeta * __restrict__ col_meta,
    const int64_t * __restrict__ draft_sup_ids,
    const float * __restrict__ draft_sup_probs,
    const int64_t * __restrict__ drafts,
    const int32_t * __restrict__ slots,
    const int32_t * __restrict__ token_limits,
    int32_t * __restrict__ tile_cid,
    int64_t * __restrict__ out_token_ids,
    const int64_t hist_stride,
    const int64_t mask_stride,
    const int32_t capacity,
    const int32_t W,
    const int32_t V
) {
    const int b = blockIdx.x;
    if (__ldg(need_fallback + b) == 0) return;
    const DFlashFBReqState req_st = *fb_req_state_ptr(tile_cid, b, W);
    const int pos = req_st.pos;
    if (pos < 0) return;

    const int tid = threadIdx.x;
    const int lim = __ldg(token_limits + b);
    const int num_drafts = W - 1;

    __shared__ int32_t  sm_raw_id[64];
    __shared__ float    sm_raw_p[64];
    __shared__ int32_t  sm_did[64];
    __shared__ float    sm_dp[64];
    __shared__ uint32_t sm_bloom[64];
    __shared__ int32_t  sm_d_cnt;
    __shared__ int      sm_win_tile;
    __shared__ int      sm_global_last;
    __shared__ float    sm_u_thresh;
    __shared__ float    sm_run_sum;
    __shared__ int      sm_sampled_id;
    __shared__ int      sm_last_valid_id;
    __shared__ float    sm_tile_r[256];

    load_draft_row_bloom(
        b, pos, lim, num_drafts, V, draft_sup_ids, draft_sup_probs, tid,
        sm_raw_id, sm_raw_p, sm_did, sm_dp, sm_bloom, sm_d_cnt
    );

    if (tid == 0) {
        const float * tsum = fb_res_tile_sum_ptr(tile_cid, b, W);
        const int32_t * tlast = fb_res_tile_last_ptr(tile_cid, b, W);
        float tot = 0.0f;
        int glast = -1;
        for (int t = 0; t < DFLASH_TILES; ++t) {
            tot += tsum[t];
            if (tlast[t] >= 0) glast = tlast[t];
        }
        const float u_thresh = req_st.u_res * tot;
        float pref = 0.0f;
        int win = -1;
        for (int t = 0; t < DFLASH_TILES; ++t) {
            const float ts = tsum[t];
            if (pref + ts > u_thresh) { win = t; break; }
            pref += ts;
        }
        sm_win_tile = win;
        sm_global_last = glast;
        sm_u_thresh = u_thresh;
        sm_run_sum = pref;
        sm_sampled_id = V;
        sm_last_valid_id = -1;
    }
    __syncthreads();

    const int win_tile = sm_win_tile;
    if (win_tile < 0) {
        if (tid == 0) out_token_ids[(int64_t)b * W + pos] = static_cast<int64_t>(sm_global_last);
        return;
    }

    const int32_t sl = __ldg(slots + b);
    const int32_t safe = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);
    const float temp = __ldg(params + safe * 6 + 0);
    const float rep  = __ldg(params + safe * 6 + 3);
    const float pres = __ldg(params + safe * 6 + 4);
    const float freq = __ldg(params + safe * 6 + 5);
    const bool neutral = (rep == 1.0f) && (__float_as_int(pres) == 0) && (__float_as_int(freq) == 0);
    const bool gram_en = (__ldg(gram_enabled + safe) != 0);

    const DFlashColMeta cm = col_meta[b * W + pos];
    const __nv_bfloat16 * lrow = logits_bw + (int64_t)(b * W + pos) * V;
    const int32_t * hist_row = histogram + (int64_t)safe * hist_stride;
    const int32_t * gmask_row = gmask + (int64_t)safe * mask_stride;
    const int64_t * drafts_row = (W > 1 && drafts != nullptr) ? (drafts + (int64_t)b * num_drafts) : nullptr;

    float sc_q_lo = cm.pivot_k;
    if (cm.eff_pivot_p > 0.0f && cm.inv_zk > 0.0f) {
        const float e_lo = cm.eff_pivot_p / cm.inv_zk;
        if (e_lo > 1e-38f && is_finite_bits(e_lo)) sc_q_lo = fmaxf(sc_q_lo, cm.m + logf(e_lo) - 0.1f);
    }
    const int d_cnt = sm_d_cnt;
    const float u_thresh = sm_u_thresh;

    const int tile_stride = (V + DFLASH_TILES - 1) / DFLASH_TILES;
    const int v_start = win_tile * tile_stride;
    const int v_end   = min(V, v_start + tile_stride);

    for (int base = v_start; base < v_end; base += 256) {
        const int tok = base + tid;
        float r = 0.0f;
        if (tok < v_end) {
            const float sc = eval_dflash_target_score(
                lrow, hist_row, gmask_row, drafts_row, pos, tok, V, temp, rep, pres, freq, neutral, gram_en
            );
            if (is_finite_bits(sc) && sc >= sc_q_lo && sc >= cm.pivot_k) {
                const float e = __expf(sc - cm.m);
                const float p = e * cm.inv_zk;
                if (p > 0.0f && p >= cm.eff_pivot_p) {
                    const float q = e * cm.inv_final;
                    float dp = 0.0f;
                    if (d_cnt > 0 && (((sm_bloom[(tok & 2047) >> 5] >> (tok & 31)) & 1u) != 0u)) {
                        for (int j = 0; j < d_cnt; ++j) {
                            if (sm_did[j] == tok) { dp = sm_dp[j]; break; }
                        }
                    }
                    r = fmaxf(q - dp, 0.0f);
                }
            }
        }
        sm_tile_r[tid] = r;
        __syncthreads();
        if (tid == 0) {
            float run = sm_run_sum;
            int sid = sm_sampled_id;
            int lvid = sm_last_valid_id;
            const int lim_t = min(256, v_end - base);
            for (int j = 0; j < lim_t; ++j) {
                const float rj = sm_tile_r[j];
                if (rj > 0.0f) {
                    lvid = base + j;
                    run += rj;
                    if (sid == V && run > u_thresh) sid = base + j;
                }
            }
            sm_run_sum = run;
            sm_sampled_id = sid;
            sm_last_valid_id = lvid;
        }
        __syncthreads();
        if (sm_sampled_id != V) break;
    }

    if (tid == 0) {
        const int sampled_id = (sm_sampled_id != V)
            ? sm_sampled_id
            : ((sm_last_valid_id >= 0) ? sm_last_valid_id : sm_global_last);
        out_token_ids[(int64_t)b * W + pos] = static_cast<int64_t>(sampled_id);
    }
}

} // anonymous namespace


void sm87_dflash_verify_es(
    torch::Tensor logits_bw,
    torch::Tensor draft_sup_ids,
    torch::Tensor draft_sup_probs,
    torch::Tensor drafts,
    torch::Tensor draft_valid,
    torch::Tensor histogram,
    torch::Tensor params,
    torch::Tensor top_k,
    torch::Tensor gmask,
    torch::Tensor gram_enabled,
    torch::Tensor req_gen,
    torch::Tensor req_status,
    torch::Tensor req_seed,
    torch::Tensor rng_gen,
    torch::Tensor rng_off,
    torch::Tensor slots,
    torch::Tensor generations,
    torch::Tensor live_rows,
    torch::Tensor token_limits,
    torch::Tensor work_u8,
    torch::Tensor out_token_ids,
    torch::Tensor out_proposed_count,
    torch::Tensor out_accepted_drafts,
    torch::Tensor out_offered_drafts,
    torch::Tensor out_valid,
    torch::Tensor out_rng_increment,
    torch::Tensor out_survival
) {
    TORCH_CHECK(logits_bw.is_cuda() && logits_bw.is_contiguous() && logits_bw.scalar_type() == torch::kBFloat16 && logits_bw.dim() == 3);
    const int B = static_cast<int>(logits_bw.size(0));
    const int W = static_cast<int>(logits_bw.size(1));
    const int V = static_cast<int>(logits_bw.size(2));
    TORCH_CHECK(W >= 1 && W <= 17, "sm87_dflash_verify_es supports verification width W in [1, 17], got ", W);
    const int R = B * W;
    const int capacity = static_cast<int>(req_gen.size(0));

    // Carve workspace deterministically (all 16B aligned)
    const size_t off0 = 0;
    const size_t sz_stats = static_cast<size_t>(R) * DFLASH_TILES * sizeof(DFlashTileStat);
    const size_t off1 = (off0 + sz_stats + 15) & ~size_t(15);
    const size_t sz_cs = static_cast<size_t>(R) * DFLASH_TILES * DFLASH_MAX_SUP * sizeof(float);
    const size_t off2 = (off1 + sz_cs + 15) & ~size_t(15);
    const size_t sz_cid = static_cast<size_t>(R) * DFLASH_TILES * DFLASH_MAX_SUP * sizeof(int32_t);
    const size_t off3 = (off2 + sz_cid + 15) & ~size_t(15);
    const size_t sz_cm = static_cast<size_t>(R) * sizeof(DFlashColMeta);
    const size_t off4 = (off3 + sz_cm + 15) & ~size_t(15);
    const size_t sz_tsid = static_cast<size_t>(R) * DFLASH_MAX_SUP * sizeof(int32_t);
    const size_t off5 = (off4 + sz_tsid + 15) & ~size_t(15);
    const size_t sz_tspr = static_cast<size_t>(R) * DFLASH_MAX_SUP * sizeof(float);
    const size_t off6 = (off5 + sz_tspr + 15) & ~size_t(15);
    const size_t total_req = off6 + static_cast<size_t>(B) * sizeof(int32_t) + 16;
    TORCH_CHECK(static_cast<size_t>(work_u8.numel()) >= total_req, "work_u8 too small for sm87_dflash_verify_es");

    uint8_t * wb = work_u8.data_ptr<uint8_t>();
    auto * tile_stats = reinterpret_cast<DFlashTileStat *>(wb + off0);
    auto * tile_cs    = reinterpret_cast<float *>(wb + off1);
    auto * tile_cid   = reinterpret_cast<int32_t *>(wb + off2);
    auto * col_meta   = reinterpret_cast<DFlashColMeta *>(wb + off3);
    auto * tsup_ids   = reinterpret_cast<int32_t *>(wb + off4);
    auto * tsup_probs = reinterpret_cast<float *>(wb + off5);
    auto * need_fb    = reinterpret_cast<int32_t *>(wb + off6);

    const int64_t * dsup_ids_p   = (W > 1) ? draft_sup_ids.data_ptr<int64_t>() : nullptr;
    const float *   dsup_probs_p = (W > 1) ? draft_sup_probs.data_ptr<float>() : nullptr;
    const int64_t * drafts_p     = (W > 1) ? drafts.data_ptr<int64_t>() : nullptr;
    const uint8_t * dvalid_p     = (W > 1) ? reinterpret_cast<const uint8_t *>(draft_valid.data_ptr()) : nullptr;
    float *         surv_p       = (W > 1) ? out_survival.data_ptr<float>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();

    const __nv_bfloat16 * logits_p = reinterpret_cast<const __nv_bfloat16 *>(logits_bw.data_ptr());
    const int32_t * hist_p = histogram.data_ptr<int32_t>();
    const int32_t * gmask_p = gmask.data_ptr<int32_t>();
    const int32_t * gram_en_p = gram_enabled.data_ptr<int32_t>();
    const float * params_p = params.data_ptr<float>();
    const int32_t * slots_p = slots.data_ptr<int32_t>();
    const int64_t hist_stride = histogram.stride(0);
    const int64_t mask_stride = gmask.stride(0);

    sm87_dflash_score_tile_topk_kernel<<<dim3(DFLASH_TILES, R), 128, 0, stream>>>(
        logits_p,
        hist_p,
        drafts_p,
        slots_p,
        params_p,
        top_k.data_ptr<int32_t>(),
        gmask_p,
        gram_en_p,
        token_limits.data_ptr<int32_t>(),
        tile_stats,
        tile_cs,
        tile_cid,
        hist_stride,
        mask_stride,
        capacity,
        W,
        V
    );

    sm87_dflash_merge_target_kernel<<<R, 256, 0, stream>>>(
        tile_stats,
        tile_cs,
        tile_cid,
        drafts_p,
        slots_p,
        generations.data_ptr<int64_t>(),
        live_rows.data_ptr<int32_t>(),
        req_gen.data_ptr<int64_t>(),
        req_status.data_ptr<int32_t>(),
        top_k.data_ptr<int32_t>(),
        params_p,
        gram_en_p,
        token_limits.data_ptr<int32_t>(),
        col_meta,
        tsup_ids,
        tsup_probs,
        capacity,
        B,
        W,
        V
    );

    // Multi-CTA fallback column resolution (2-insn early exit whenever use_sparse != 0)
    sm87_dflash_fb_tk_hist0_kernel<<<dim3(DFLASH_FB_TILES, R), 256, 0, stream>>>(
        logits_p, hist_p, gmask_p, gram_en_p, params_p, drafts_p, slots_p,
        col_meta, tile_cs, tile_cid, hist_stride, mask_stride, capacity, W, V
    );
    sm87_dflash_fb_tk_red0_kernel<<<R, 256, 0, stream>>>(
        slots_p, params_p, col_meta, tile_cs, tile_cid, capacity, W
    );
    sm87_dflash_fb_tk_collect_kernel<<<dim3(DFLASH_FB_TILES, R), 256, 0, stream>>>(
        logits_p, hist_p, gmask_p, gram_en_p, params_p, drafts_p, slots_p,
        col_meta, tile_cs, tile_cid, hist_stride, mask_stride, capacity, W, V
    );
    sm87_dflash_fb_tk_red1_kernel<<<R, 256, 0, stream>>>(
        logits_p, hist_p, gmask_p, gram_en_p, params_p, drafts_p, slots_p,
        col_meta, tile_cs, tile_cid, hist_stride, mask_stride, capacity, W, V
    );
    sm87_dflash_fb_p_hist0_kernel<<<dim3(DFLASH_FB_TILES, R), 256, 0, stream>>>(
        logits_p, hist_p, gmask_p, gram_en_p, params_p, drafts_p, slots_p,
        col_meta, tile_cs, tile_cid, hist_stride, mask_stride, capacity, W, V
    );
    sm87_dflash_fb_p_red0_kernel<<<R, 256, 0, stream>>>(
        slots_p, params_p, col_meta, tile_cs, tile_cid, capacity, W
    );
    sm87_dflash_fb_p_collect_kernel<<<dim3(DFLASH_FB_TILES, R), 256, 0, stream>>>(
        logits_p, hist_p, gmask_p, gram_en_p, params_p, drafts_p, slots_p,
        col_meta, tile_cs, tile_cid, hist_stride, mask_stride, capacity, W, V
    );
    sm87_dflash_fb_p_red1_kernel<<<R, 256, 0, stream>>>(
        logits_p, hist_p, gmask_p, gram_en_p, params_p, drafts_p, slots_p,
        col_meta, tile_cs, tile_cid, hist_stride, mask_stride, capacity, W, V
    );

    sm87_dflash_sparse_verify_kernel<<<B, 64, 0, stream>>>(
        col_meta,
        tsup_ids,
        tsup_probs,
        dsup_ids_p,
        dsup_probs_p,
        drafts_p,
        dvalid_p,
        slots_p,
        generations.data_ptr<int64_t>(),
        live_rows.data_ptr<int32_t>(),
        req_gen.data_ptr<int64_t>(),
        req_status.data_ptr<int32_t>(),
        reinterpret_cast<const uint64_t *>(req_seed.data_ptr()),
        rng_gen.data_ptr<int64_t>(),
        rng_off.data_ptr<int64_t>(),
        token_limits.data_ptr<int32_t>(),
        need_fb,
        out_token_ids.data_ptr<int64_t>(),
        out_proposed_count.data_ptr<int32_t>(),
        out_accepted_drafts.data_ptr<int32_t>(),
        out_offered_drafts.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t *>(out_valid.data_ptr()),
        out_rng_increment.data_ptr<int64_t>(),
        surv_p,
        capacity,
        B,
        W,
        V
    );

    // Multi-CTA fallback chain check + tiled residual sampling (2-insn early exit whenever need_fb == 0)
    sm87_dflash_fb_chain_kernel<<<B, 64, 0, stream>>>(
        need_fb,
        logits_p,
        hist_p,
        gmask_p,
        gram_en_p,
        params_p,
        col_meta,
        dsup_ids_p,
        dsup_probs_p,
        drafts_p,
        dvalid_p,
        slots_p,
        generations.data_ptr<int64_t>(),
        live_rows.data_ptr<int32_t>(),
        req_gen.data_ptr<int64_t>(),
        req_status.data_ptr<int32_t>(),
        reinterpret_cast<const uint64_t *>(req_seed.data_ptr()),
        rng_gen.data_ptr<int64_t>(),
        rng_off.data_ptr<int64_t>(),
        token_limits.data_ptr<int32_t>(),
        tile_cid,
        out_token_ids.data_ptr<int64_t>(),
        out_proposed_count.data_ptr<int32_t>(),
        out_accepted_drafts.data_ptr<int32_t>(),
        out_offered_drafts.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t *>(out_valid.data_ptr()),
        out_rng_increment.data_ptr<int64_t>(),
        surv_p,
        hist_stride,
        mask_stride,
        capacity,
        B,
        W,
        V
    );

    sm87_dflash_fb_res_tile_sum_kernel<<<dim3(DFLASH_TILES, B), 128, 0, stream>>>(
        need_fb,
        logits_p,
        hist_p,
        gmask_p,
        gram_en_p,
        params_p,
        col_meta,
        dsup_ids_p,
        dsup_probs_p,
        drafts_p,
        slots_p,
        token_limits.data_ptr<int32_t>(),
        tile_cid,
        hist_stride,
        mask_stride,
        capacity,
        W,
        V
    );

    sm87_dflash_fb_res_sample_kernel<<<B, 256, 0, stream>>>(
        need_fb,
        logits_p,
        hist_p,
        gmask_p,
        gram_en_p,
        params_p,
        col_meta,
        dsup_ids_p,
        dsup_probs_p,
        drafts_p,
        slots_p,
        token_limits.data_ptr<int32_t>(),
        tile_cid,
        out_token_ids.data_ptr<int64_t>(),
        hist_stride,
        mask_stride,
        capacity,
        W,
        V
    );
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sm87_dflash_verify_es", &sm87_dflash_verify_es,
          "Fused BF16 target scoring + sparse-support Philox chain verification with 0-alloc fallback");
}
