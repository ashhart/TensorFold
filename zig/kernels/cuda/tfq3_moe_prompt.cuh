// TFQ3 routed-expert prompt kernels: a block takes up to 32 members of one expert and 128 outputs of a matrix.
#pragma once
#include "tfq3_common.cuh"

// Each output keeps tfq3_mv_range1's fma chains, block scales and shuffle tree; a strip is decoded once per item.

namespace tfq3p {

constexpr uint32_t kRows = 32u;  // members per item: the router's tile (tfq3_prompt.zig plan_tile)
constexpr uint32_t kBase = (64u * 128u + 64u * 32u) * 4u + 1024u * 4u + 64u * 8u;  // Ws, Xs, lut, c64 bytes
constexpr uint32_t kGuShared = kBase + 2u * kRows * 128u * 4u;
constexpr uint32_t kDownShared = kBase + kRows * 128u * 4u;

// Ws is [64 columns][128 outputs] fp32, xor-swizzled so the float4 reads of phase B avoid bank conflicts.
__device__ __forceinline__ uint32_t ws(uint32_t col, uint32_t out) {
    return col * 128u + (((out >> 2) ^ (((col >> 2) & 3u) << 1)) << 2) + (out & 3u);
}

// tfq3_q8_4b / _3b / _5b with lut and c64 read from shared memory: the same values and the same half arithmetic.
__device__ __forceinline__ void q8_4b(uint32_t& st, uint32_t wc, const uint32_t* lut, const uint2* c64,
                                      float2& g0a, float2& g0b, float2& g1a, float2& g1b) {
    uint32_t h0 = st * 0x9E3779B1u;
    uint2 cs0 = c64[(h0 >> 16) & 63u];
    __half2 s0 = tfq3_u32_to_h2(cs0.x), t0 = tfq3_u32_to_h2(cs0.y);
    uint32_t hl0 = h0 >> 22, c0 = hl0 & 3u, x0 = (hl0 >> 2) & 255u;
    uint32_t sym0 = wc >> 24;
    __half2 q0a = __hfma2(tfq3_u32_to_h2(lut[((sym0 ^ x0) << 2) | c0]), s0, t0);
    st = (st << 8) | sym0;
    uint32_t hl1 = (st * 0x9E3779B1u) >> 22, c1 = hl1 & 3u, x1 = (hl1 >> 2) & 255u;
    uint32_t sym1 = (wc >> 16) & 255u;
    __half2 q0b = __hfma2(tfq3_u32_to_h2(lut[((sym1 ^ x1) << 2) | c1]), s0, t0);
    st = (st << 8) | sym1;
    uint32_t h2 = st * 0x9E3779B1u;
    uint2 cs2 = c64[(h2 >> 16) & 63u];
    __half2 s2 = tfq3_u32_to_h2(cs2.x), t2 = tfq3_u32_to_h2(cs2.y);
    uint32_t hl2 = h2 >> 22, c2 = hl2 & 3u, x2 = (hl2 >> 2) & 255u;
    uint32_t sym2 = (wc >> 8) & 255u;
    __half2 q1a = __hfma2(tfq3_u32_to_h2(lut[((sym2 ^ x2) << 2) | c2]), s2, t2);
    st = (st << 8) | sym2;
    uint32_t hl3 = (st * 0x9E3779B1u) >> 22, c3 = hl3 & 3u, x3 = (hl3 >> 2) & 255u;
    uint32_t sym3 = wc & 255u;
    __half2 q1b = __hfma2(tfq3_u32_to_h2(lut[((sym3 ^ x3) << 2) | c3]), s2, t2);
    st = (st << 8) | sym3;
    g0a = __half22float2(q0a); g0b = __half22float2(q0b); g1a = __half22float2(q1a); g1b = __half22float2(q1b);
}

__device__ __forceinline__ void q8_3b(uint32_t& st, uint32_t m24, const uint32_t* lut, const uint2* c64,
                                      float2& g0a, float2& g0b, float2& g1a, float2& g1b) {
    uint32_t h0 = st * 0x9E3779B1u;
    uint2 cs0 = c64[(h0 >> 16) & 63u];
    __half2 s0 = tfq3_u32_to_h2(cs0.x), t0 = tfq3_u32_to_h2(cs0.y);
    uint32_t hl0 = h0 >> 24, c0 = hl0 & 3u, x0 = (hl0 >> 2) & 63u;
    uint32_t sym0 = (m24 >> 18) & 63u;
    __half2 q0a = __hfma2(tfq3_u32_to_h2(lut[((sym0 ^ x0) << 2) | c0]), s0, t0);
    st = (st << 6) | sym0;
    uint32_t hl1 = (st * 0x9E3779B1u) >> 24, c1 = hl1 & 3u, x1 = (hl1 >> 2) & 63u;
    uint32_t sym1 = (m24 >> 12) & 63u;
    __half2 q0b = __hfma2(tfq3_u32_to_h2(lut[((sym1 ^ x1) << 2) | c1]), s0, t0);
    st = (st << 6) | sym1;
    uint32_t h2 = st * 0x9E3779B1u;
    uint2 cs2 = c64[(h2 >> 16) & 63u];
    __half2 s2 = tfq3_u32_to_h2(cs2.x), t2 = tfq3_u32_to_h2(cs2.y);
    uint32_t hl2 = h2 >> 24, c2 = hl2 & 3u, x2 = (hl2 >> 2) & 63u;
    uint32_t sym2 = (m24 >> 6) & 63u;
    __half2 q1a = __hfma2(tfq3_u32_to_h2(lut[((sym2 ^ x2) << 2) | c2]), s2, t2);
    st = (st << 6) | sym2;
    uint32_t hl3 = (st * 0x9E3779B1u) >> 24, c3 = hl3 & 3u, x3 = (hl3 >> 2) & 63u;
    uint32_t sym3 = m24 & 63u;
    __half2 q1b = __hfma2(tfq3_u32_to_h2(lut[((sym3 ^ x3) << 2) | c3]), s2, t2);
    st = (st << 6) | sym3;
    g0a = __half22float2(q0a); g0b = __half22float2(q0b); g1a = __half22float2(q1a); g1b = __half22float2(q1b);
}

__device__ __forceinline__ void q8_5b(uint32_t& st, uint32_t hi8, uint32_t lo32, const uint32_t* lut, const uint2* c64,
                                      float2& g0a, float2& g0b, float2& g1a, float2& g1b) {
    uint32_t h0 = st * 0x9E3779B1u;
    uint2 cs0 = c64[(h0 >> 16) & 63u];
    __half2 s0 = tfq3_u32_to_h2(cs0.x), t0 = tfq3_u32_to_h2(cs0.y);
    uint32_t sym0 = (hi8 << 2) | (lo32 >> 30);
    __half2 q0a = __hfma2(tfq3_u32_to_h2(lut[(sym0 ^ (h0 >> 22)) & 1023u]), s0, t0);
    st = (st << 10) | sym0;
    uint32_t h1 = st * 0x9E3779B1u;
    uint32_t sym1 = (lo32 >> 20) & 1023u;
    __half2 q0b = __hfma2(tfq3_u32_to_h2(lut[(sym1 ^ (h1 >> 22)) & 1023u]), s0, t0);
    st = (st << 10) | sym1;
    uint32_t h2 = st * 0x9E3779B1u;
    uint2 cs2 = c64[(h2 >> 16) & 63u];
    __half2 s2 = tfq3_u32_to_h2(cs2.x), t2 = tfq3_u32_to_h2(cs2.y);
    uint32_t sym2 = (lo32 >> 10) & 1023u;
    __half2 q1a = __hfma2(tfq3_u32_to_h2(lut[(sym2 ^ (h2 >> 22)) & 1023u]), s2, t2);
    st = (st << 10) | sym2;
    uint32_t h3 = st * 0x9E3779B1u;
    uint32_t sym3 = lo32 & 1023u;
    __half2 q1b = __hfma2(tfq3_u32_to_h2(lut[(sym3 ^ (h3 >> 22)) & 1023u]), s2, t2);
    st = (st << 10) | sym3;
    g0a = __half22float2(q0a); g0b = __half22float2(q0b); g1a = __half22float2(q1a); g1b = __half22float2(q1b);
}

// The words of 64-column half s = 2 bc + h, as tfq3_mv_range1 loads them.
template <uint32_t BITS>
__device__ __forceinline__ void load(const uint32_t* __restrict__ w, uint32_t s, uint32_t lane, uint32_t (&wv)[5]) {
    if constexpr (BITS == 4u) {
        const uint4 v = __ldg(&reinterpret_cast<const uint4*>(w)[s * 32u + lane]);
        wv[0] = v.x; wv[1] = v.y; wv[2] = v.z; wv[3] = v.w;
    } else {
        const uint32_t* p = w + static_cast<uint64_t>(s) * BITS * 32ull + lane;
        #pragma unroll
        for (uint32_t i = 0; i < BITS; ++i) wv[i] = __ldg(p + 32u * i);
    }
}

template <uint32_t BITS>
__device__ __forceinline__ void decode(uint32_t& st, const uint32_t (&wv)[5], uint32_t j, const uint32_t* lut,
                                       const uint2* c64, float2& g0a, float2& g0b, float2& g1a, float2& g1b) {
    if constexpr (BITS == 4u) {
        q8_4b(st, wv[j], lut, c64, g0a, g0b, g1a, g1b);
    } else if constexpr (BITS == 3u) {
        const uint32_t a = wv[0], b = wv[1], c = wv[2];
        const uint32_t m = j == 0u ? a >> 8 : j == 1u ? (((a << 16) | (b >> 16)) & 0xFFFFFFu)
                         : j == 2u ? (((b << 8) | (c >> 24)) & 0xFFFFFFu) : (c & 0xFFFFFFu);
        q8_3b(st, m, lut, c64, g0a, g0b, g1a, g1b);
    } else {
        const uint32_t a = wv[0], b = wv[1], c = wv[2], d = wv[3], e = wv[4];
        const uint32_t hi = j == 0u ? a >> 24 : j == 1u ? (b >> 16) & 255u : j == 2u ? (c >> 8) & 255u : d & 255u;
        const uint32_t lo = j == 0u ? (a << 8) | (b >> 24) : j == 1u ? (b << 16) | (c >> 16)
                          : j == 2u ? (c << 24) | (d >> 8) : e;
        q8_5b(st, hi, lo, lut, c64, g0a, g0b, g1a, g1b);
    }
}

// The expert's codebook into shared memory; b_bits is the same for the whole block.
__device__ __forceinline__ void stage(const Tfq3Tables* __restrict__ T, uint32_t bits, uint32_t* lut, uint2* c64) {
    const uint32_t* src = bits == 4u ? T->lut4_u32 : bits == 3u ? T->lut3_u32 : T->lut5_u32;
    const uint2* cs = bits == 4u ? T->c64_4 : bits == 3u ? T->c64_3 : T->c64_5;
    const uint32_t n = bits == 3u ? 256u : 1024u;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) lut[i] = __ldg(&src[i]);
    if (threadIdx.x < 64u) c64[threadIdx.x] = __ldg(&cs[threadIdx.x]);
}

// tg[member][out]: one matrix's 128 reduced sums; PLANT reverses each 4-column group (the contract's control).
template <int PLANT, int RT, uint32_t BITS>
__device__ __forceinline__ void mv(const uint32_t* __restrict__ w_strip, const __half* __restrict__ sc_p, uint32_t n_bc,
                                   const __half* __restrict__ X, const uint32_t* x_row, uint32_t cnt, uint32_t ld,
                                   float* Ws, float* Xs, const uint32_t* lut, const uint2* c64, float* tg) {
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const int2 home = tfq3_frag_home(lane);
    const uint32_t g = (w >> 1) * 4u, ob = (w & 1u) * 8u + (lane & 7u), rb = lane >> 3;
    const uint32_t xr_r = threadIdx.x & 31u, xr_c = (threadIdx.x >> 5) * 8u;  // x staging: member, 8 columns
    const bool xr_ok = xr_r < cnt;
    const __half* xrow = X + static_cast<uint64_t>(x_row[xr_r]) * ld + xr_c;
    float acc[8][RT], ba[8][RT];
    #pragma unroll
    for (int o = 0; o < 8; ++o) {
        #pragma unroll
        for (int r = 0; r < RT; ++r) acc[o][r] = 0.0f;
    }
    uint32_t st = 0x13579BDFu ^ (lane * 0x9E3779B1u);
    const uint32_t ns = n_bc * 2u;
    uint32_t wv[5];
    load<BITS>(w_strip, 0u, lane, wv);
    uint4 xv = xr_ok ? __ldg(reinterpret_cast<const uint4*>(xrow)) : make_uint4(0u, 0u, 0u, 0u);
    for (uint32_t s = 0; s < ns; ++s) {
        const uint32_t o0 = w * 16u + static_cast<uint32_t>(home.y);
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            float2 g0a, g0b, g1a, g1b;
            decode<BITS>(st, wv, j, lut, c64, g0a, g0b, g1a, g1b);
            const uint32_t c = static_cast<uint32_t>(home.x) + (j << 4);
            Ws[ws(c + 0u, o0)] = g0a.x; Ws[ws(c + 1u, o0)] = g0a.y;
            Ws[ws(c + 2u, o0)] = g0b.x; Ws[ws(c + 3u, o0)] = g0b.y;
            Ws[ws(c + 0u, o0 + 8u)] = g1a.x; Ws[ws(c + 1u, o0 + 8u)] = g1a.y;
            Ws[ws(c + 2u, o0 + 8u)] = g1b.x; Ws[ws(c + 3u, o0 + 8u)] = g1b.y;
        }
        const float2 xa = __half22float2(tfq3_u32_to_h2(xv.x)), xb = __half22float2(tfq3_u32_to_h2(xv.y));
        const float2 xc = __half22float2(tfq3_u32_to_h2(xv.z)), xd = __half22float2(tfq3_u32_to_h2(xv.w));
        const float xs[8] = {xa.x, xa.y, xb.x, xb.y, xc.x, xc.y, xd.x, xd.y};
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) Xs[(xr_c + i) * kRows + xr_r] = xs[i];
        __syncthreads();
        if (s + 1u < ns) {
            load<BITS>(w_strip, s + 1u, lane, wv);
            xv = xr_ok ? __ldg(reinterpret_cast<const uint4*>(xrow + (s + 1u) * 64u)) : make_uint4(0u, 0u, 0u, 0u);
        }
        if ((s & 1u) == 0u) {
            #pragma unroll
            for (int o = 0; o < 8; ++o) {
                #pragma unroll
                for (int r = 0; r < RT; ++r) ba[o][r] = 0.0f;
            }
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            #pragma unroll
            for (int tt = 0; tt < 4; ++tt) {
                const uint32_t c = g + (j << 4) + (PLANT ? static_cast<uint32_t>(tt) : 3u - static_cast<uint32_t>(tt));
                const float4 wa = *reinterpret_cast<const float4*>(Ws + ws(c, ob * 4u));
                const float4 wb = *reinterpret_cast<const float4*>(Ws + ws(c, 64u + ob * 4u));
                const float wo[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
                float xo[RT];
                #pragma unroll
                for (int r = 0; r < RT; r += (RT >= 4 ? 4 : 2)) {
                    if constexpr (RT >= 4) {
                        const float4 v = *reinterpret_cast<const float4*>(Xs + c * kRows + rb * RT + r);
                        xo[r] = v.x; xo[r + 1] = v.y; xo[r + 2] = v.z; xo[r + 3] = v.w;
                    } else {
                        const float2 v = *reinterpret_cast<const float2*>(Xs + c * kRows + rb * RT + r);
                        xo[r] = v.x; xo[r + 1] = v.y;
                    }
                }
                #pragma unroll
                for (int o = 0; o < 8; ++o) {
                    #pragma unroll
                    for (int r = 0; r < RT; ++r) ba[o][r] = fmaf(wo[o], xo[r], ba[o][r]);
                }
            }
        }
        if (s & 1u) {
            const float sc = __half2float(__ldg(&sc_p[s >> 1]));
            #pragma unroll
            for (int o = 0; o < 8; ++o) {
                #pragma unroll
                for (int r = 0; r < RT; ++r) acc[o][r] = fmaf(ba[o][r], sc, acc[o][r]);
            }
        }
        __syncthreads();
    }
    float* p1 = Ws;  // (p0 + p4) + (p8 + p12) through two [32][128] buffers in Ws
    float* p2 = Ws + kRows * 128u;
    const uint32_t col = ob * 4u;
    if (g == 4u || g == 12u) {
        float* p = g == 4u ? p1 : p2;
        #pragma unroll
        for (int r = 0; r < RT; ++r) {
            #pragma unroll
            for (int o = 0; o < 8; ++o) p[(rb * RT + r) * 128u + (o < 4 ? col + o : 60u + col + o)] = acc[o][r];
        }
    }
    __syncthreads();
    if (g == 0u || g == 8u) {
        float* p = g == 0u ? p1 : p2;
        #pragma unroll
        for (int r = 0; r < RT; ++r) {
            #pragma unroll
            for (int o = 0; o < 8; ++o) {
                const uint32_t i = (rb * RT + r) * 128u + (o < 4 ? col + o : 60u + col + o);
                p[i] = acc[o][r] + p[i];
            }
        }
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < 4u * RT * 128u; i += blockDim.x) tg[i] = p1[i] + p2[i];
    __syncthreads();
}

// Tail items take fewer members a thread (RT 8, 4, 2: up to 32, 16, 8 members); the branch is block-uniform.
template <int PLANT, uint32_t BITS>
__device__ __forceinline__ void mv_rows(const uint32_t* w_strip, const __half* sc_p, uint32_t n_bc, const __half* X,
                                        const uint32_t* x_row, uint32_t cnt, uint32_t ld, float* Ws, float* Xs,
                                        const uint32_t* lut, const uint2* c64, float* tg) {
    if (cnt <= 8u) mv<PLANT, 2, BITS>(w_strip, sc_p, n_bc, X, x_row, cnt, ld, Ws, Xs, lut, c64, tg);
    else if (cnt <= 16u) mv<PLANT, 4, BITS>(w_strip, sc_p, n_bc, X, x_row, cnt, ld, Ws, Xs, lut, c64, tg);
    else mv<PLANT, 8, BITS>(w_strip, sc_p, n_bc, X, x_row, cnt, ld, Ws, Xs, lut, c64, tg);
}

// Strip `strip` of a matrix (16 output rows, all column blocks) at the expert's own words per block.
template <int PLANT>
__device__ __forceinline__ void mv_any(uint32_t bits, const uint32_t* w_mat, uint32_t strip, const __half* sc_p,
                                       uint32_t n_bc, const __half* X, const uint32_t* x_row, uint32_t cnt,
                                       uint32_t ld, float* Ws, float* Xs, const uint32_t* lut, const uint2* c64,
                                       float* tg) {
    const uint32_t* w = w_mat + static_cast<uint64_t>(strip) * n_bc * bits * 64ull;
    if (bits == 4u) mv_rows<PLANT, 4u>(w, sc_p, n_bc, X, x_row, cnt, ld, Ws, Xs, lut, c64, tg);
    else if (bits == 3u) mv_rows<PLANT, 3u>(w, sc_p, n_bc, X, x_row, cnt, ld, Ws, Xs, lut, c64, tg);
    else mv_rows<PLANT, 5u>(w, sc_p, n_bc, X, x_row, cnt, ld, Ws, Xs, lut, c64, tg);
}

struct Item {
    uint32_t expert, cnt;
};

// The router's item (expert, first member, count) for blockIdx.y; members are pair indices (row * pick_stride + slot).
__device__ __forceinline__ bool item(const int32_t* items, const int32_t* counts, const int32_t* members,
                                     uint32_t experts, uint32_t pick_stride, uint32_t top_k, uint32_t* row,
                                     uint32_t* slot_row, Item& it) {
    if (blockIdx.y >= static_cast<uint32_t>(__ldg(counts))) return false;
    const int32_t* x = items + 3u * blockIdx.y;
    it.expert = static_cast<uint32_t>(__ldg(x));
    it.cnt = min(kRows, static_cast<uint32_t>(__ldg(x + 2)));
    if (it.expert >= experts || it.cnt == 0u) return false;
    if (threadIdx.x < kRows) {
        const uint32_t pair = threadIdx.x < it.cnt ? static_cast<uint32_t>(__ldg(members + __ldg(x + 1) + threadIdx.x))
                                                   : 0u;
        const uint32_t r = pair / pick_stride;
        row[threadIdx.x] = r;
        slot_row[threadIdx.x] = r * top_k + (pair - r * pick_stride);
    }
    return true;
}

template <int PLANT>
__device__ __forceinline__ void gu(const uint32_t* __restrict__ W, const __half* __restrict__ scales,
                                   const Tfq3ExpertMeta* __restrict__ metas, const Tfq3Tables* __restrict__ T,
                                   const __half* __restrict__ xrot, const int32_t* __restrict__ items,
                                   const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
                                   __half* __restrict__ act_rot, uint32_t dims, uint32_t inter, uint32_t experts,
                                   uint32_t top_k, uint32_t pick_stride, float limit, uint32_t act_mode) {
    extern __shared__ float4 smem4[];
    float* Ws = reinterpret_cast<float*>(smem4);
    float* Xs = Ws + 64u * 128u;
    uint32_t* lut = reinterpret_cast<uint32_t*>(Xs + 64u * kRows);
    uint2* c64 = reinterpret_cast<uint2*>(lut + 1024);
    float* tgg = reinterpret_cast<float*>(c64 + 64);
    float* tgu = tgg + kRows * 128u;
    __shared__ uint32_t s_row[kRows], s_dst[kRows];
    Item it;
    if (!item(items, counts, members, experts, pick_stride, top_k, s_row, s_dst, it)) return;
    const Tfq3ExpertMeta em = metas[it.expert];
    stage(T, em.b_bits, lut, c64);
    __syncthreads();
    const uint32_t br = blockIdx.x, n_bc = dims >> 7, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u, r0 = br * 128u;
    const __half* gs = scales + em.gate_sc_off + static_cast<uint64_t>(br) * n_bc;
    const __half* us = scales + em.up_sc_off + static_cast<uint64_t>(br) * n_bc;
    mv_any<PLANT>(em.b_bits, W + em.gate_word_off, br * 8u + sg, gs, n_bc, xrot, s_row, it.cnt, dims, Ws, Xs, lut,
                  c64, tgg);
    mv_any<PLANT>(em.b_bits, W + em.up_word_off, br * 8u + sg, us, n_bc, xrot, s_row, it.cnt, dims, Ws, Xs, lut,
                  c64, tgu);
    for (uint32_t r = sg; r < it.cnt; r += 8u) {  // tf_tfq3_moe_gu_swiglu's epilogue
        const float* tg_g = tgg + r * 128u;
        const float* tg_u = tgu + r * 128u;
        float4 gv = make_float4(tg_g[lane], tg_g[lane + 32u], tg_g[lane + 64u], tg_g[lane + 96u]);
        float4 uv = make_float4(tg_u[lane], tg_u[lane + 32u], tg_u[lane + 64u], tg_u[lane + 96u]);
        tfq3_fwht128_simd4(gv, lane);
        tfq3_fwht128_simd4(uv, lane);
        const uint32_t coord = r0 + lane;
        float4 z;
        z.x = tfq3_glu(gv.x * tfq3_sgn(0x9E3779B9u, coord), uv.x * tfq3_sgn(0x9E3779B9u, coord), limit, act_mode) *
              tfq3_sgn(0x12345678u, coord);
        z.y = tfq3_glu(gv.y * tfq3_sgn(0x9E3779B9u, coord + 32u), uv.y * tfq3_sgn(0x9E3779B9u, coord + 32u), limit,
                       act_mode) * tfq3_sgn(0x12345678u, coord + 32u);
        z.z = tfq3_glu(gv.z * tfq3_sgn(0x9E3779B9u, coord + 64u), uv.z * tfq3_sgn(0x9E3779B9u, coord + 64u), limit,
                       act_mode) * tfq3_sgn(0x12345678u, coord + 64u);
        z.w = tfq3_glu(gv.w * tfq3_sgn(0x9E3779B9u, coord + 96u), uv.w * tfq3_sgn(0x9E3779B9u, coord + 96u), limit,
                       act_mode) * tfq3_sgn(0x12345678u, coord + 96u);
        tfq3_fwht128_simd4(z, lane);
        __half* dst = act_rot + static_cast<uint64_t>(s_dst[r]) * inter + r0;
        dst[lane] = __float2half(z.x);
        dst[lane + 32u] = __float2half(z.y);
        dst[lane + 64u] = __float2half(z.z);
        dst[lane + 96u] = __float2half(z.w);
    }
}

template <int PLANT>
__device__ __forceinline__ void down(const uint32_t* __restrict__ W, const __half* __restrict__ scales,
                                     const Tfq3ExpertMeta* __restrict__ metas, const Tfq3Tables* __restrict__ T,
                                     const __half* __restrict__ act_rot, const int32_t* __restrict__ items,
                                     const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
                                     void* __restrict__ out, uint32_t dims, uint32_t inter, uint32_t experts,
                                     uint32_t top_k, uint32_t pick_stride, uint32_t out_slot_stride, uint32_t out_f32) {
    extern __shared__ float4 smem4[];
    float* Ws = reinterpret_cast<float*>(smem4);
    float* Xs = Ws + 64u * 128u;
    uint32_t* lut = reinterpret_cast<uint32_t*>(Xs + 64u * kRows);
    uint2* c64 = reinterpret_cast<uint2*>(lut + 1024);
    float* tgy = reinterpret_cast<float*>(c64 + 64);
    __shared__ uint32_t s_row[kRows], s_src[kRows];
    Item it;
    if (!item(items, counts, members, experts, pick_stride, top_k, s_row, s_src, it)) return;
    const Tfq3ExpertMeta em = metas[it.expert];
    stage(T, em.b_bits, lut, c64);
    __syncthreads();
    const uint32_t br = blockIdx.x, n_bc = inter >> 7, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u, r0 = br * 128u;
    const __half* ds = scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc;
    mv_any<PLANT>(em.b_bits, W + em.down_word_off, br * 8u + sg, ds, n_bc, act_rot, s_src, it.cnt, inter, Ws, Xs,
                  lut, c64, tgy);
    for (uint32_t r = sg; r < it.cnt; r += 8u) {  // tf_tfq3_moe_down's epilogue
        const float* tg_y = tgy + r * 128u;
        float4 v = make_float4(tg_y[lane], tg_y[lane + 32u], tg_y[lane + 64u], tg_y[lane + 96u]);
        tfq3_fwht128_simd4(v, lane);
        const uint32_t slot = s_src[r] - s_row[r] * top_k;
        const uint64_t at = (static_cast<uint64_t>(s_row[r]) * out_slot_stride + slot) * dims + r0 + lane;
        tfq3_store(out, at, v.x * tfq3_sgn(0x9E3779B9u, r0 + lane), out_f32);
        tfq3_store(out, at + 32u, v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), out_f32);
        tfq3_store(out, at + 64u, v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), out_f32);
        tfq3_store(out, at + 96u, v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), out_f32);
    }
}

}  // namespace tfq3p

// Grid (out / 128, items); 256 threads; tfq3p::kGuShared / kDownShared dynamic shared bytes (opt-in above 48 KiB).
extern "C" __global__ void __launch_bounds__(256, 1) tf_tfq3_moe_prompt_gu(
    const uint32_t* __restrict__ weights, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ tables, const __half* __restrict__ xrot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members, __half* __restrict__ act_rot,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t pick_stride, float limit,
    uint32_t act_mode) {
    tfq3p::gu<0>(weights, scales, metas, tables, xrot, items, counts, members, act_rot, dims, inter, experts, top_k,
                 pick_stride, limit, act_mode);
}

extern "C" __global__ void __launch_bounds__(256, 1) tf_tfq3_moe_prompt_down(
    const uint32_t* __restrict__ weights, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ tables, const __half* __restrict__ act_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members, void* __restrict__ out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t pick_stride, uint32_t out_slot_stride,
    uint32_t out_f32) {
    tfq3p::down<0>(weights, scales, metas, tables, act_rot, items, counts, members, out, dims, inter, experts, top_k,
                   pick_stride, out_slot_stride, out_f32);
}

// The contract's planted controls: each 4-column group's chain reversed, so every gate-3 shape must go red.
extern "C" __global__ void __launch_bounds__(256, 1) tf_tfq3_moe_prompt_gu_reversed(
    const uint32_t* __restrict__ weights, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ tables, const __half* __restrict__ xrot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members, __half* __restrict__ act_rot,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t pick_stride, float limit,
    uint32_t act_mode) {
    tfq3p::gu<1>(weights, scales, metas, tables, xrot, items, counts, members, act_rot, dims, inter, experts, top_k,
                 pick_stride, limit, act_mode);
}

extern "C" __global__ void __launch_bounds__(256, 1) tf_tfq3_moe_prompt_down_reversed(
    const uint32_t* __restrict__ weights, const __half* __restrict__ scales, const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ tables, const __half* __restrict__ act_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members, void* __restrict__ out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t pick_stride, uint32_t out_slot_stride,
    uint32_t out_f32) {
    tfq3p::down<1>(weights, scales, metas, tables, act_rot, items, counts, members, out, dims, inter, experts, top_k,
                   pick_stride, out_slot_stride, out_f32);
}
