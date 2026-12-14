// Volta (sm_70) opt-in FP16 Tensor Core (mma.m8n8k4) attn_chunks body for flashnext_attn.cu (TF_CUDA_VOLTA_FP16=1).
#pragma once

#include "common/volta_tc_mma.cuh"

namespace fn_attn {

static __device__ __forceinline__ float max_nan(float a, float b) {
    return (isnan(a) || isnan(b)) ? (a + b) : fmaxf(a, b);
}

template <int NB, bool ONE, bool FUSE, bool PAGED>
__device__ __forceinline__ void attn_chunks_vtc(
    const __nv_bfloat16* Q, const __nv_bfloat16* KC, const __nv_bfloat16* VC, const int* POS0,
    float* PO, float* PM, float* PL, const int* IDS, const int* NKR, const int* SPR,
    int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA, Pg pg) {
    using namespace tf_volta_tc;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __half HRow[HD + 8];
    HRow* qs = reinterpret_cast<HRow*>(smem_raw);
    HRow* tiles_kv = qs + QR;
    __half (*ps)[TK + 8] = reinterpret_cast<__half (*)[TK + 8]>(tiles_kv + (ONE ? TK : NB * 2 * TK));
    __shared__ float red_m[4][QR], red_l[4][QR], v_red[4];
    __shared__ float q_sc[QR], k_sc[NB][TK], v_sc[NB];
    __shared__ int key_ids[NB][TK];
    __shared__ long long key_at[PAGED ? NB : 1][PAGED ? TK : 1];

    const int r = blockIdx.x, hk = blockIdx.y, c = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = (lane >> 2) & 3, qm = q >> 1, qk = q & 1;
    const int idx = (lane & 3) + (lane >= 16 ? 4 : 0);
    const int row0_in_8 = (lane & 1) + (lane >= 16 ? 4 : 0);
    const int row0 = qm * 8 + row0_in_8, row1 = row0 + 2;

    int n = POS0[0] + r + 1;
    bool sparse = false;
    if (QSA) {
        sparse = SPR[r] != 0;
        if (sparse) n = NKR[r];
    }
    const int c_end = FUSE ? (n + CH - 1) / CH : c + 1;
    if (c * CH >= n) return;
    int start = c * CH;

    // Load 16 query rows x 256 BF16 -> scaled FP16 (8 threads per row, 32 elements per thread).
    {
        const int qi = tid >> 3, rc = tid & 7;
        const bool qok = qi < G;
        const __nv_bfloat16* src = Q + (static_cast<long long>(r) * H + hk * G + (qok ? qi : 0)) * HD;
        uint4 raw[4];
        float amax = 0.0f;
        bool bad = false;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            raw[p] = qok ? __ldg(reinterpret_cast<const uint4*>(src + (p * 8 + rc) * 8)) : make_uint4(0u, 0u, 0u, 0u);
            scan_bf2(raw[p].x, amax, bad);
            scan_bf2(raw[p].y, amax, bad);
            scan_bf2(raw[p].z, amax, bad);
            scan_bf2(raw[p].w, amax, bad);
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        int bad_i = bad ? 1 : 0;
        bad_i |= __shfl_xor_sync(0xffffffffu, bad_i, 1);
        bad_i |= __shfl_xor_sync(0xffffffffu, bad_i, 2);
        bad_i |= __shfl_xor_sync(0xffffffffu, bad_i, 4);
        const int e = row_exp_safe(amax, bad_i != 0);
        const float inv_s = pow2f(-e);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            *reinterpret_cast<uint4*>(&qs[qi][(p * 8 + rc) * 8]) = make_uint4(
                bf2_to_h2_mul(raw[p].x, inv_s), bf2_to_h2_mul(raw[p].y, inv_s),
                bf2_to_h2_mul(raw[p].z, inv_s), bf2_to_h2_mul(raw[p].w, inv_s));
        }
        if (rc == 0) q_sc[qi] = pow2f(e);
    }

    auto load_k = [&](int buf, HRow* dst) {
        const int rg = tid >> 3, rc = tid & 7;
#pragma unroll
        for (int rb = 0; rb < TK; rb += 16) {
            const int k = rb + rg;
            const int key = key_ids[buf][k];
            const bool ok = key >= 0;
            const __nv_bfloat16* src = KC + (PAGED ? key_at[buf][k] : (static_cast<long long>(max(key, 0)) * HK + hk) * HD);
            uint4 raw[4];
            float amax = 0.0f;
            bool bad = false;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                raw[p] = ok ? __ldg(reinterpret_cast<const uint4*>(src + (p * 8 + rc) * 8)) : make_uint4(0u, 0u, 0u, 0u);
                scan_bf2(raw[p].x, amax, bad);
                scan_bf2(raw[p].y, amax, bad);
                scan_bf2(raw[p].z, amax, bad);
                scan_bf2(raw[p].w, amax, bad);
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            int bad_i = bad ? 1 : 0;
            bad_i |= __shfl_xor_sync(0xffffffffu, bad_i, 1);
            bad_i |= __shfl_xor_sync(0xffffffffu, bad_i, 2);
            bad_i |= __shfl_xor_sync(0xffffffffu, bad_i, 4);
            const int e = row_exp_safe(amax, bad_i != 0);
            const float inv_s = pow2f(-e);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                *reinterpret_cast<uint4*>(&dst[k][(p * 8 + rc) * 8]) = make_uint4(
                    bf2_to_h2_mul(raw[p].x, inv_s), bf2_to_h2_mul(raw[p].y, inv_s),
                    bf2_to_h2_mul(raw[p].z, inv_s), bf2_to_h2_mul(raw[p].w, inv_s));
            }
            if (rc == 0) k_sc[buf][k] = pow2f(e);
        }
    };

    auto load_v = [&](int buf, HRow* dst) {
        float amax = 0.0f;
        bool bad = false;
        for (int e = tid; e < TK * (HD / 8); e += 128) {
            const int k = e / (HD / 8), v = e % (HD / 8), key = key_ids[buf][k];
            const __nv_bfloat16* src = VC + (PAGED ? key_at[buf][k] : (static_cast<long long>(max(key, 0)) * HK + hk) * HD);
            const uint4 raw = key >= 0 ? __ldg(reinterpret_cast<const uint4*>(src + 8 * v)) : make_uint4(0u, 0u, 0u, 0u);
            scan_bf2(raw.x, amax, bad);
            scan_bf2(raw.y, amax, bad);
            scan_bf2(raw.z, amax, bad);
            scan_bf2(raw.w, amax, bad);
            *reinterpret_cast<uint4*>(&dst[k][8 * v]) = raw;
        }
        // Propagate any non-finite into INFINITY so block_max triggers row_exp_safe -> e = 0.
        const float tile_max = tf_volta::block_max(bad ? INFINITY : amax, v_red);
        const int ve = row_exp_safe(tile_max, !isfinite(tile_max));
        const float inv_s = pow2f(-ve);
        if (tid == 0) v_sc[buf] = pow2f(ve);
        for (int e = tid; e < TK * (HD / 8); e += 128) {
            const int k = e / (HD / 8), v = e % (HD / 8);
            uint4* cell = reinterpret_cast<uint4*>(&dst[k][8 * v]);
            const uint4 raw = *cell;
            *cell = make_uint4(bf2_to_h2_mul(raw.x, inv_s), bf2_to_h2_mul(raw.y, inv_s),
                               bf2_to_h2_mul(raw.z, inv_s), bf2_to_h2_mul(raw.w, inv_s));
        }
    };

    auto load_ids = [&](int t0, int buf) {
        if (tid < TK) {
            const int ki = start + t0 + tid;
            const int key = ki < n ? (sparse ? IDS[static_cast<long long>(r) * IDW + ki] : ki) : -1;
            key_ids[buf][tid] = key;
            if constexpr (PAGED) key_at[buf][tid] = page_row(pg, max(key, 0), pg.ptok, static_cast<long long>(HK) * HD) + hk * HD;
        }
        __syncthreads();
    };

    float mm[2] = {-INFINITY, -INFINITY}, ll[2] = {0.0f, 0.0f}, oo[FUSE ? 4 : 1][8] = {};
    for (int cc = c; cc < c_end; ++cc) {
        start = cc * CH;
        float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
        float o[4][8] = {};
        const int tiles = min(n - start, CH);
        for (int t0 = 0; t0 < tiles; t0 += TK) {
            const int buf = 0;
            load_ids(t0, buf);
            HRow* kt = tiles_kv;
            HRow* vt = ONE ? kt : kt + TK;
            load_k(buf, kt);
            if constexpr (!ONE) load_v(buf, vt);
            __syncthreads();

            // Q x K^T: 4 warps x 8 keys, quadpairs split 2 m8 query halves x 2 k4 halves (32 mma884 instructions).
            float sc[8] = {};
            const int q_in = qm * 8 + idx;
            const int k_in = warp * 8 + idx;
#pragma unroll 4
            for (int ks = 0; ks < HD; ks += 8) {
                const uint2 a = *reinterpret_cast<const uint2*>(&qs[q_in][ks + qk * 4]);
                const uint2 b = *reinterpret_cast<const uint2*>(&kt[k_in][ks + qk * 4]);
                mma884(sc, a.x, a.y, b.x, b.y);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], 4);

            if constexpr (ONE) {
                __syncthreads();
                load_v(buf, vt);
            }

            float tile_m[2] = {-INFINITY, -INFINITY};
            const float qs0 = q_sc[row0] * SCALE, qs1 = q_sc[row1] * SCALE;
            const int k_pair = warp * 8 + 2 * ((lane >> 1) & 1);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rb = (i >> 1) & 1;
                const int key_col = k_pair + (i & 1) + 4 * (i >> 2);
                const bool valid = key_ids[buf][key_col] >= 0;
                sc[i] = valid ? sc[i] * (rb ? qs1 : qs0) * k_sc[buf][key_col] : -INFINITY;
                tile_m[rb] = max_nan(tile_m[rb], sc[i]);
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                tile_m[rb] = max_nan(tile_m[rb], __shfl_xor_sync(0xffffffffu, tile_m[rb], 2));
                if ((lane & 2) == 0 && qk == 0) red_m[warp][rb ? row1 : row0] = tile_m[rb];
            }
            __syncthreads();

            float next_m[2], alpha[2], rows[2] = {0.0f, 0.0f};
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                const int row = rb ? row1 : row0;
                const float tm = max_nan(max_nan(red_m[0][row], red_m[1][row]), max_nan(red_m[2][row], red_m[3][row]));
                const bool active = tm != -INFINITY;
                next_m[rb] = active ? max_nan(m[rb], tm) : m[rb];
                alpha[rb] = active ? (m[rb] == -INFINITY ? 0.0f : tf_exp(m[rb] - next_m[rb])) : 1.0f;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rb = (i >> 1) & 1;
                const float p = sc[i] == -INFINITY ? 0.0f : tf_exp(sc[i] - next_m[rb]);
                rows[rb] += p;
                if (qk == 0) ps[rb ? row1 : row0][k_pair + (i & 1) + 4 * (i >> 2)] = __float2half_rn(p);
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                rows[rb] += __shfl_xor_sync(0xffffffffu, rows[rb], 2);
                if ((lane & 2) == 0 && qk == 0) red_l[warp][rb ? row1 : row0] = rows[rb];
            }
            __syncthreads();

#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                const int row = rb ? row1 : row0;
                const float sum = (red_l[0][row] + red_l[1][row]) + (red_l[2][row] + red_l[3][row]);
                l[rb] = fmaf(l[rb], alpha[rb], sum);
                m[rb] = next_m[rb];
            }
            const float vts = v_sc[buf];
            // P x V: 4 warps x 64 dims (4 pairs of n8 tiles), quadpairs split 2 m8 query halves x 2 n8 col tiles.
#pragma unroll
            for (int op = 0; op < 4; ++op) {
                float d[8] = {};
                const int col = warp * 64 + (op * 2 + qk) * 8 + idx;
#pragma unroll
                for (int ks = 0; ks < TK; ks += 4) {
                    const uint2 a = *reinterpret_cast<const uint2*>(&ps[q_in][ks]);
                    const __half2 h0 = __halves2half2(vt[ks + 0][col], vt[ks + 1][col]);
                    const __half2 h1 = __halves2half2(vt[ks + 2][col], vt[ks + 3][col]);
                    mma884(d, a.x, a.y, *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rb = (i >> 1) & 1;
                    o[op][i] = fmaf(d[i], vts, o[op][i] * alpha[rb]);
                }
            }
            __syncthreads();
        }

        if constexpr (FUSE) {
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                const bool active = !(l[rb] <= 0.0f);
                const float next = active ? max_nan(mm[rb], m[rb]) : mm[rb];
                const float a = active ? (mm[rb] == -INFINITY ? 0.0f : tf_exp(mm[rb] - next)) : 1.0f;
                const float bb = active ? tf_exp(m[rb] - next) : 0.0f;
#pragma unroll
                for (int op = 0; op < 4; ++op) {
                    const int i0 = rb * 2;
                    oo[FUSE ? op : 0][i0 + 0] = fmaf(o[op][i0 + 0], bb, oo[FUSE ? op : 0][i0 + 0] * a);
                    oo[FUSE ? op : 0][i0 + 1] = fmaf(o[op][i0 + 1], bb, oo[FUSE ? op : 0][i0 + 1] * a);
                    oo[FUSE ? op : 0][i0 + 4] = fmaf(o[op][i0 + 4], bb, oo[FUSE ? op : 0][i0 + 4] * a);
                    oo[FUSE ? op : 0][i0 + 5] = fmaf(o[op][i0 + 5], bb, oo[FUSE ? op : 0][i0 + 5] * a);
                }
                ll[rb] = fmaf(l[rb], bb, ll[rb] * a);
                mm[rb] = next;
            }
            continue;
        }

        const int col_pair_base = warp * 64 + qk * 8 + 2 * ((lane >> 1) & 1);
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            const int qi = rb ? row1 : row0;
            if (qi >= G) continue;
            const long long base = (static_cast<long long>(r) * NCH + cc) * H + hk * G + qi;
#pragma unroll
            for (int op = 0; op < 4; ++op) {
                const int i0 = rb * 2;
                const int c0 = col_pair_base + op * 16;
                *reinterpret_cast<float2*>(PO + base * HD + c0) = make_float2(o[op][i0], o[op][i0 + 1]);
                *reinterpret_cast<float2*>(PO + base * HD + c0 + 4) = make_float2(o[op][i0 + 4], o[op][i0 + 5]);
            }
            if (warp == 0 && (lane & 2) == 0 && qk == 0) {
                PM[base] = m[rb];
                PL[base] = l[rb];
            }
        }
    }

    if constexpr (FUSE) {
        __nv_bfloat16* OUT = reinterpret_cast<__nv_bfloat16*>(PO);
        const int col_pair_base = warp * 64 + qk * 8 + 2 * ((lane >> 1) & 1);
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            const int qi = rb ? row1 : row0;
            if (qi >= G) continue;
            const long long row_off = (static_cast<long long>(r) * H + hk * G + qi) * HD;
            const float inv_l = 1.0f / ll[rb];
#pragma unroll
            for (int op = 0; op < 4; ++op) {
                const int i0 = rb * 2;
                const int c0 = col_pair_base + op * 16;
                *reinterpret_cast<__nv_bfloat162*>(OUT + row_off + c0) =
                    __floats2bfloat162_rn(oo[op][i0] * inv_l, oo[op][i0 + 1] * inv_l);
                *reinterpret_cast<__nv_bfloat162*>(OUT + row_off + c0 + 4) =
                    __floats2bfloat162_rn(oo[op][i0 + 4] * inv_l, oo[op][i0 + 5] * inv_l);
            }
        }
    }
}

}  // namespace fn_attn
