// Bit-exact 32-row mul1 prompt GEMMs matching exl3_grouped K-reduction order (W=4 warps, g_sk=4/2/1, d_sk=1).
#pragma once
#include "exl3_prompt.cuh"
namespace tf_exl3_prompt {
constexpr int E_TPM = 32, E_TNB = E_TPM / 8, GU_TBK = 16, GU_TXS = GU_TBK + 8, GU_STAGES = 3;
template <int XR, int K2>
constexpr int gu_stage_halves() { return XR * GU_TXS + 2 * (16 * tile_words<K2>()); }
template <int K2>
constexpr int gu_exact_smem() {
    const int st = GU_STAGES * gu_stage_halves<2 * E_TPM, K2>() * 2;
    return st + TNW * 32 * TMT * E_TNB * 4 * 4;
}
template <int K2>
constexpr int dn_exact_smem() {
    const int st = TSTAGES * (E_TPM * TXS + 2 * twords<K2>()) * 2, ep = E_TPM * DN_ES * 4;
    return st > ep ? st : ep;
}
// Rotated inputs of 128 columns, 4 a lane, where FITQ's fragments take them: a step's inputs t at 2t and 2t + 8.
__device__ __forceinline__ void store_steps(half* row, int lane, const float (&v)[4]) {
    half* at = row + 16 * (lane >> 2) + 2 * (lane & 3);
    *reinterpret_cast<half2*>(at) = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
    *reinterpret_cast<half2*>(at + 8) = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
}
template <int K2, int CB>
__device__ __forceinline__ void decode_tile_cb(const uint32_t* tile, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t w[lane_words<K2>()];
    if constexpr (K2 > FITQ) {
        load_lane_words<K2>(tile, lane, w);
    } else {
        int word, offset;
        lane_start<K2>(lane, word, offset);
        for (int i = 0; i < lane_words<K2>(); ++i) w[i] = tile[(word + i) % tile_words<K2>()];
    }
    decode_lane<K2, CB>(w, lane, b0, b1);
}
// Gate+up+SwiGLU+suh_d on 32-row items with exact exl3_experts.plan K-split and 4-warp FP32 reduction order.
template <int XR, int K2, int CB>
__device__ __forceinline__ void tgateup_exact(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items,
        const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_g,
        const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N,
        int xdiv, float limit, int act_mode, unsigned char* smem_raw, int* rows_sh, int held, int held_up = 0) {
    const int cb = blockIdx.x, item = blockIdx.y;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < E_TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int mat, nt;
    ttile<2>(warp * TMT, cb, mat, nt);
    constexpr int SH = gu_stage_halves<XR, K2>(), TW = tile_words<K2>(), PIECES = TW / 4;
    constexpr int STAGE_BYTES = GU_STAGES * gu_stage_halves<2 * E_TPM, K2>() * 2;
    const int chunks = K / GU_TBK, sk = (K & 255) == 0 ? 4 : ((K & 127) == 0 ? 2 : 1);
    const int per_warp_kt = (K >> 4) / (sk * 4), NTILES = held >> 4, nblocks = (cnt + 15) >> 4;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Tg[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(Tu[e]);
    half* stage = reinterpret_cast<half*>(smem_raw);
    float* tot_sh = reinterpret_cast<float*>(smem_raw + STAGE_BYTES);
    float sub[TMT][E_TNB][4], sp[TMT][E_TNB][4];
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < E_TNB; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) { sub[i][j][q] = 0.f; sp[i][j][q] = 0.f; }
    auto load = [&](int chunk) {
        half* dst = stage + (size_t)(chunk % GU_STAGES) * SH;
        const int k0 = chunk * GU_TBK;
        for (int idx = threadIdx.x; idx < XR * (GU_TBK / 8); idx += TT) {
            const int m = idx / (E_TPM * (GU_TBK / 8)), rem = idx % (E_TPM * (GU_TBK / 8));
            const int i = rem / (GU_TBK / 8), j = rem % (GU_TBK / 8);
            if (i >= nblocks * 16) continue;
            const int r = rows_sh[i];
            const half* src = (m ? Xu : Xg) + (size_t)(r < 0 ? 0 : (r / xdiv)) * K + k0 + j * 8;
            cp_async16(dst + ((size_t)m * E_TPM + i) * GU_TXS + j * 8, src, r >= 0);
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + (size_t)XR * GU_TXS);
        for (int idx = threadIdx.x; idx < 16 * PIECES; idx += TT) {
            const int q = idx / PIECES, part = idx % PIECES;
            int wm, wnt;
            ttile<2>(q, cb, wm, wnt);
            const int row = K2 > FITQ && wm ? held_up >> 4 : NTILES;  // tiles in a row of the matrix, by its own share
            const uint32_t* src = (wm ? T1 : T0) + ((size_t)chunk * row + wnt) * TW + part * 4;
            cp_async16(wdst + (size_t)q * TW + part * 4, src, true);
        }
    };
#pragma unroll
    for (int c = 0; c < GU_STAGES - 1; ++c) { if (c < chunks) load(c); cp_commit(); }
    int kt_in_w = 0, w_idx = 0, s_idx = 0;
    for (int c = 0; c < chunks; ++c) {
        cp_wait<GU_STAGES - 2>();
        __syncthreads();
        if (c + GU_STAGES - 1 < chunks) load(c + GU_STAGES - 1);
        cp_commit();
        const half* base = stage + (size_t)(c % GU_STAGES) * SH;
        const half* xs = base + (size_t)(XR == E_TPM ? 0 : mat * E_TPM) * GU_TXS;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + (size_t)XR * GU_TXS);
        uint32_t a[TMT][4];
#pragma unroll
        for (int i = 0; i < TMT; ++i) {
            uint32_t b0[2], b1[2];
            decode_tile_cb<K2, CB>(ws + (size_t)(warp * TMT + i) * TW, lane, b0, b1);
            a[i][0] = b0[0]; a[i][1] = b1[0]; a[i][2] = b0[1]; a[i][3] = b1[1];
        }
#pragma unroll
        for (int jb = 0; jb < E_TPM / 16; ++jb) {
            if (jb < nblocks) {
                uint32_t r[4];
                const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                ldmatrix4(r, xs + (size_t)row * GU_TXS + ((lane >> 3) & 1) * 8);
                const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
#pragma unroll
                for (int i = 0; i < TMT; ++i) { mma16816(sub[i][2 * jb], a[i], bl); mma16816(sub[i][2 * jb + 1], a[i], bh); }
            }
        }
        if (++kt_in_w == per_warp_kt) {
            kt_in_w = 0;
            if (w_idx == 0) {
#pragma unroll
                for (int i = 0; i < TMT; ++i)
#pragma unroll
                    for (int j = 0; j < E_TNB; ++j)
#pragma unroll
                        for (int q = 0; q < 4; ++q) { sp[i][j][q] = sub[i][j][q]; sub[i][j][q] = 0.f; }
            } else {
#pragma unroll
                for (int i = 0; i < TMT; ++i)
#pragma unroll
                    for (int j = 0; j < E_TNB; ++j)
#pragma unroll
                        for (int q = 0; q < 4; ++q) { sp[i][j][q] += sub[i][j][q]; sub[i][j][q] = 0.f; }
            }
            if (++w_idx == 4) {
                w_idx = 0;
                int idx = 0;
                if (s_idx == 0) {
#pragma unroll
                    for (int i = 0; i < TMT; ++i)
#pragma unroll
                        for (int j = 0; j < E_TNB; ++j)
#pragma unroll
                            for (int q = 0; q < 4; ++q) tot_sh[((size_t)warp * 32 + idx++) * 32 + lane] = sp[i][j][q];
                } else {
#pragma unroll
                    for (int i = 0; i < TMT; ++i)
#pragma unroll
                        for (int j = 0; j < E_TNB; ++j)
#pragma unroll
                            for (int q = 0; q < 4; ++q) tot_sh[((size_t)warp * 32 + idx++) * 32 + lane] += sp[i][j][q];
                }
                ++s_idx;
            }
        }
    }
    cp_wait<0>();
    {
        int idx = 0;
#pragma unroll
        for (int i = 0; i < TMT; ++i)
#pragma unroll
            for (int j = 0; j < E_TNB; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) sp[i][j][q] = tot_sh[((size_t)warp * 32 + idx++) * 32 + lane];
    }
    __syncthreads();
    float* Eg = reinterpret_cast<float*>(smem_raw);
    const int col0 = (nt - cb * 8) * 16, n = cb * 128 + 4 * lane, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int q = 0; q < E_TNB; ++q) {
            const int tok = q * 8 + 2 * t, col = col0 + i * 16 + g;
            float* E = Eg + (size_t)mat * E_TPM * GU_ES;
            E[(size_t)tok * GU_ES + col] = sp[i][q][0];
            E[(size_t)(tok + 1) * GU_ES + col] = sp[i][q][1];
            E[(size_t)tok * GU_ES + col + 8] = sp[i][q][2];
            E[(size_t)(tok + 1) * GU_ES + col + 8] = sp[i][q][3];
        }
    __syncthreads();
    for (int i = warp; i < cnt; i += TNW) {
        const int p = rows_sh[i];
        float gv[4], uv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            gv[j] = Eg[(size_t)i * GU_ES + 4 * lane + j];
            uv[j] = Eg[(size_t)(E_TPM + i) * GU_ES + 4 * lane + j];
        }
        if constexpr (K2 > FITQ) {
            fitq_finish(gv, lane, reinterpret_cast<const float*>(svh_g) + (size_t)e * N + n, tf_exl3::fitq_unit<K2>());
            fitq_finish(uv, lane, reinterpret_cast<const float*>(svh_u) + (size_t)e * N + n, tf_exl3::fitq_unit<K2>());
        } else {
            fwht128(gv, lane);
            fwht128(uv, lane);
        }
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float act;
            if constexpr (K2 > FITQ) {
                const float gg = bf16r(gv[j]), uu = bf16r(uv[j]);
                act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
            } else if (act_mode == 0) {
                float gg = bf16r(gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j]));
                float uu = bf16r(uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j]));
                if (limit > 0) { gg = upTo(gg, limit); uu = within(uu, limit); }
                act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
            } else {
                float gg = gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j]);
                float uu = uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j]);
                if (limit > 0) { gg = upTo(gg, limit); uu = within(uu, limit); }
                act = gg / (1.f + expf(-gg)) * uu;
            }
            v[j] = act * __half2float(suh_d[(size_t)e * N + n + j]);
        }
        fwht128(v, lane);
        half* o = xd + (size_t)p * N + n;
        if constexpr (K2 > FITQ) {
            store_steps(xd + (size_t)p * N + cb * 128, lane, v);
            continue;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
    }
}
// Down projection on 32-row items with exact 4-warp FP32 reduction order (d_sk = 1 for all K % 64 == 0).
template <int K2, int CB>
__device__ __forceinline__ void tdown_exact(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_d, float* __restrict__ y, int K, int D, int skip, const int* held = nullptr) {
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    __shared__ __align__(16) unsigned char smem_raw[dn_exact_smem<K2>()];
    __shared__ int rows_sh[E_TPM];
    if (threadIdx.x < E_TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int SH = E_TPM * TXS + 2 * twords<K2>(), TW = tile_words<K2>(), PIECES = TW / 4;
    const int own = held ? 128 * blocks_held(held[e]) : K; // the inputs this rank holds of the expert
    const int chunks = own / TBK, per_warp_kt = (own >> 4) / 4, NTILES = D >> 4, nblocks = (cnt + 15) >> 4;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Td[e]);
    half* stage = reinterpret_cast<half*>(smem_raw);
    float sub[TMT][E_TNB][4], sp[TMT][E_TNB][4];
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < E_TNB; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) { sub[i][j][q] = 0.f; sp[i][j][q] = 0.f; }
    auto load = [&](int chunk) {
        half* dst = stage + (size_t)(chunk % TSTAGES) * SH;
        const int k0 = chunk * TBK;
        for (int idx = threadIdx.x; idx < E_TPM * (TBK / 8); idx += TT) {
            const int i = idx / (TBK / 8), j = idx % (TBK / 8);
            if (i >= nblocks * 16) continue;
            const int r = rows_sh[i];
            cp_async16(dst + (size_t)i * TXS + j * 8, Xd + (size_t)(r < 0 ? 0 : r) * K + k0 + j * 8, r >= 0);
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + (size_t)E_TPM * TXS);
        for (int idx = threadIdx.x; idx < 16 * TKT * PIECES; idx += TT) {
            const int q = idx / (TKT * PIECES), kk = (idx / PIECES) % TKT, part = idx % PIECES;
            const uint32_t* src = T0 + (((size_t)chunk * TKT + kk) * NTILES + cb * 16 + q) * TW + part * 4;
            cp_async16(wdst + ((size_t)q * TKT + kk) * TW + part * 4, src, true);
        }
    };
#pragma unroll
    for (int c = 0; c < TSTAGES - 1; ++c) { if (c < chunks) load(c); cp_commit(); }
    int kt_in_w = 0, w_idx = 0;
    for (int c = 0; c < chunks; ++c) {
        cp_wait<TSTAGES - 2>();
        __syncthreads();
        if (c + TSTAGES - 1 < chunks) load(c + TSTAGES - 1);
        cp_commit();
        const half* base = stage + (size_t)(c % TSTAGES) * SH;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + (size_t)E_TPM * TXS);
#pragma unroll
        for (int kk = 0; kk < TKT; ++kk) {
            uint32_t a[TMT][4];
#pragma unroll
            for (int i = 0; i < TMT; ++i) {
                uint32_t b0[2], b1[2];
                decode_tile_cb<K2, CB>(ws + ((size_t)(warp * TMT + i) * TKT + kk) * TW, lane, b0, b1);
                a[i][0] = b0[0]; a[i][1] = b1[0]; a[i][2] = b0[1]; a[i][3] = b1[1];
            }
#pragma unroll
            for (int jb = 0; jb < E_TPM / 16; ++jb) {
                if (jb < nblocks) {
                    uint32_t r[4];
                    const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                    ldmatrix4(r, base + (size_t)row * TXS + kk * 16 + ((lane >> 3) & 1) * 8);
                    const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
#pragma unroll
                    for (int i = 0; i < TMT; ++i) { mma16816(sub[i][2 * jb], a[i], bl); mma16816(sub[i][2 * jb + 1], a[i], bh); }
                }
            }
            if (++kt_in_w == per_warp_kt) {
                kt_in_w = 0;
                if (w_idx == 0) {
#pragma unroll
                    for (int i = 0; i < TMT; ++i)
#pragma unroll
                        for (int j = 0; j < E_TNB; ++j)
#pragma unroll
                            for (int q = 0; q < 4; ++q) { sp[i][j][q] = sub[i][j][q]; sub[i][j][q] = 0.f; }
                } else {
#pragma unroll
                    for (int i = 0; i < TMT; ++i)
#pragma unroll
                        for (int j = 0; j < E_TNB; ++j)
#pragma unroll
                            for (int q = 0; q < 4; ++q) { sp[i][j][q] += sub[i][j][q]; sub[i][j][q] = 0.f; }
                }
                ++w_idx;
            }
        }
    }
    cp_wait<0>();
    __syncthreads();
    float* Ed = reinterpret_cast<float*>(smem_raw);
    const int g = lane >> 2, t = lane & 3, col0 = warp * TMT * 16;
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int q = 0; q < E_TNB; ++q) {
            const int tok = q * 8 + 2 * t, col = col0 + i * 16 + g;
            Ed[(size_t)tok * DN_ES + col] = sp[i][q][0];
            Ed[(size_t)(tok + 1) * DN_ES + col] = sp[i][q][1];
            Ed[(size_t)tok * DN_ES + col + 8] = sp[i][q][2];
            Ed[(size_t)(tok + 1) * DN_ES + col + 8] = sp[i][q][3];
        }
    __syncthreads();
    for (int i = warp; i < cnt; i += TNW) {
        const int p = rows_sh[i];
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const int n = cb * 256 + blk * 128 + 4 * lane;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = Ed[(size_t)i * DN_ES + blk * 128 + 4 * lane + j];
            if constexpr (K2 > FITQ) {
                fitq_finish(v, lane, reinterpret_cast<const float*>(svh_d) + (size_t)e * D + n, tf_exl3::fitq_unit<K2>());
                *reinterpret_cast<float4*>(y + (size_t)p * D + n) = make_float4(v[0], v[1], v[2], v[3]);
                continue;
            }
            fwht128(v, lane);
            float* o = y + (size_t)p * D + n;
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * __half2float(svh_d[(size_t)e * D + n + j]);
        }
    }
}
template <int K2, int CB>
__device__ __forceinline__ void prompt_gu_exact(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items,
        const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_g,
        const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N,
        int xdiv, float limit, int act_mode, int skip, const int* held = nullptr, const int* held_u = nullptr) {
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int own = held ? 128 * blocks_held(held[e]) : N; // the outputs this rank holds of the expert
    int own_up = 0;
    if constexpr (K2 > FITQ) {
        own_up = 128 * blocks_held(held_u[e]);
        if ((int)blockIdx.x * 128 >= min(own, own_up)) {  // past either matrix's share the activations are zero
            const int lane = threadIdx.x & 31, col = blockIdx.x * 128 + 4 * lane;
            for (int i = threadIdx.x >> 5; i < items[3 * item + 2]; i += TNW)
                *reinterpret_cast<uint2*>(xd + (size_t)members[items[3 * item + 1] + i] * N + col) = make_uint2(0u, 0u);
            return;
        }
    }
    __shared__ __align__(16) unsigned char smem_raw[gu_exact_smem<K2>()];
    __shared__ int rows_sh[E_TPM];
    if (xdiv > 1) tgateup_exact<E_TPM, K2, CB>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh, own, own_up);
    else tgateup_exact<2 * E_TPM, K2, CB>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, 1, limit, act_mode, smem_raw, rows_sh, own, own_up);
}
}  // namespace tf_exl3_prompt
