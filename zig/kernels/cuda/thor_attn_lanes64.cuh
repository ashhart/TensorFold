// Thor (sm_110a) 64-lane mixed contiguous + paged NVFP4 attention & QSA kernels (1 launch per op across 1..64 lanes).
// Included by thor_lane.cu after thor_kv_nvfp4.cuh. All kernels maintain 0 register spills (STACK:0 LOCAL:0)
// and 100% bit-exactness against single-lane tf_thor_kv4_* / fn_qsa_* / fn_attn_merge across contiguous and paged lanes.
#pragma once

namespace thor_attn64 {

constexpr int MAX_LANES = 64;
constexpr int MAX_ROWS = 256;

using LaneMeta = thor_kv4::LaneMeta64;

static_assert(sizeof(LaneMeta) == 40, "LaneMeta size mismatch");

__device__ __forceinline__ thor_kv4::Pg pg_of(const LaneMeta& m) {
    return thor_kv4::Pg{m.pg_pt, m.pg_ps, m.pg_ptok};
}

__device__ __forceinline__ unsigned char* at_u8(const unsigned long long* LP, int l, int k) {
    return reinterpret_cast<unsigned char*>(__ldg(LP + 4 * l + k));
}

__device__ __forceinline__ __nv_bfloat16* at_bf16(const unsigned long long* LP, int l, int k) {
    return reinterpret_cast<__nv_bfloat16*>(__ldg(LP + 4 * l + k));
}

__device__ __forceinline__ uint32_t qsa_key(float v) {
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ int block_scan(int v, int* warp_sums, int* total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int w = lane < warps ? warp_sums[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += n;
        }
        if (lane < warps) warp_sums[lane] = w;
    }
    __syncthreads();
    if (warp > 0) v += warp_sums[warp - 1];
    *total = warp_sums[warps - 1];
    __syncthreads();
    return v;
}

__device__ __forceinline__ void qsa_bin_cut(const int* hist, int need, uint32_t cut, int shift,
                                            uint32_t* cut_s, int* need_s) {
    const int lane = threadIdx.x & 31;
    int c[8], local = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        c[j] = hist[lane * 8 + j];
        local += c[j];
    }
    int above = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += v;
    }
    above -= local;
    int best = -1, rest = 0, s = above;
#pragma unroll
    for (int j = 7; j >= 0; --j) {
        const int d = lane * 8 + j;
        if (best < 0 && d >= 1 && s + c[j] >= need) {
            best = d;
            rest = need - s;
        }
        s += c[j];
    }
    const int top_d = __reduce_max_sync(0xffffffffu, best);
    if (top_d < 0) {
        const int s1 = __shfl_sync(0xffffffffu, s - c[0], 0);
        if (lane == 0) {
            *need_s = need - s1;
            *cut_s = cut;
        }
    } else if (best == top_d) {
        *need_s = rest;
        *cut_s = cut | (static_cast<uint32_t>(top_d) << shift);
    }
}

}  // namespace thor_attn64

// 1. 64-lane mixed contiguous + paged NVFP4 attn_prep (128 threads = 4 warps = 4 rows/CTA).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_prep_lanes64(const __nv_bfloat16* __restrict__ P, const unsigned long long* __restrict__ LP,
                             const thor_attn64::LaneMeta* __restrict__ META, const int* __restrict__ RLANE,
                             const float* __restrict__ QW, const float* __restrict__ KW, const float* __restrict__ IW,
                             const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                             __nv_bfloat16* __restrict__ IQ, float eps, int R, int PW, int NQ, int NKV, int NI,
                             int IHD, int HALF) {
    using namespace thor_kv4;
    __shared__ float xs[4][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= R) return;
    const int head = blockIdx.y;
    const int l = __ldg(RLANE + r);
    const thor_attn64::LaneMeta m = META[l];
    const Pg pg = thor_attn64::pg_of(m);
    const int pos = m.shift + r;
    const long long row = static_cast<long long>(r) * PW;
    if (head >= NQ + NKV + NI) {
        __nv_bfloat16* const ikc_dst = thor_attn64::at_bf16(LP, l, 2);
        const long long at = pg.pt ? page_row_bf16(pg, pos, pg.ptok, IHD) : static_cast<long long>(pos) * IHD;
        const int d0 = lane * 8;
        if (d0 < IHD) {
            const uint4 v = *reinterpret_cast<const uint4*>(P + row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d0);
            st_cs_v4(ikc_dst + at + d0, v);
        }
        return;
    }
    const bool index = head >= NQ + NKV;
    const int width = index ? IHD : HD;
    const int d0 = lane * 8;
    const bool live = d0 < width;
    const long long src = row + (head < NQ ? head * 2 * HD
                                           : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                              : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
    const float* w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
    float x[8], ss[8];
    if (live) {
        const uint4 v = *reinterpret_cast<const uint4*>(P + src + d0);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __uint_as_float(words[j] << 16);
            const float b = __uint_as_float(words[j] & 0xFFFF0000u);
            x[2 * j] = a;
            x[2 * j + 1] = b;
            ss[2 * j] = __fmul_rn(a, a);
            ss[2 * j + 1] = __fmul_rn(b, b);
            if (HALF != 32) {
                xs[warp][d0 + 2 * j] = a;
                xs[warp][d0 + 2 * j + 1] = b;
            }
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) { x[e] = 0.0f; ss[e] = 0.0f; }
    }
    const float rinv = inv_rms(slice_sum_vec8(ss), width, eps);
    float out_f[8];
    if (HALF == 32) {
        float xn_arr[8];
        if (live) {
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + d0));
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + d0 + 4));
            const float wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                xn_arr[e] = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) xn_arr[e] = 0.0f;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float xpn = __shfl_xor_sync(0xffffffffu, xn_arr[e], 4);
            if (live) {
                out_f[e] = (lane < 8) ? rope(xn_arr[e], xpn, d0 + e, 32, pos, INV) : xn_arr[e];
            }
        }
        if (!live) return;
    } else {
        __syncwarp();
        if (!live) return;

        const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + d0));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + d0 + 4));
        const float wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = d0 + e;
            const int p = partner(d, HALF);
            const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
            const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(xs[warp][p], rinv), __ldg(w + p)));
            out_f[e] = rope(xn, xpn, d, HALF, pos, INV);
        }
    }
    if (head < NQ) {
        const uint4 packed = make_uint4(pack_bf2(out_f[0], out_f[1]), pack_bf2(out_f[2], out_f[3]),
                                        pack_bf2(out_f[4], out_f[5]), pack_bf2(out_f[6], out_f[7]));
        st_cs_v4(Q + (static_cast<long long>(r) * NQ + head) * HD + d0, packed);
    } else if (!index) {
        const int hk = head - NQ;
        const long long off = pg.pt ? page_byte_kv4(pg, pos, NKV) + static_cast<long long>(hk) * KV4_B
                                    : (static_cast<long long>(pos) * NKV + hk) * KV4_B;
        unsigned char* const kc_dst = thor_attn64::at_u8(LP, l, 0);
        unsigned char* const vc_dst = thor_attn64::at_u8(LP, l, 1);
        quant_store_warp(kc_dst + off, out_f, lane);
        const uint4 vv = *reinterpret_cast<const uint4*>(P + row + NQ * 2 * HD + NKV * HD + hk * HD + d0);
        const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
        float vf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            vf[2 * j] = __uint_as_float(vw[j] << 16);
            vf[2 * j + 1] = __uint_as_float(vw[j] & 0xFFFF0000u);
        }
        quant_store_warp(vc_dst + off, vf, lane);
    } else {
        const uint4 packed = make_uint4(pack_bf2(out_f[0], out_f[1]), pack_bf2(out_f[2], out_f[3]),
                                        pack_bf2(out_f[4], out_f[5]), pack_bf2(out_f[6], out_f[7]));
        st_cs_v4(IQ + (static_cast<long long>(r) * NI + head - NQ - NKV) * IHD + d0, packed);
    }
}

// 2. 64-lane mixed contiguous + paged QSA pool (Grid: (max_rows / RATIO + 2, n_lanes), Block: 128).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_qsa_pool_lanes64(const unsigned long long* __restrict__ LP,
                             const thor_attn64::LaneMeta* __restrict__ META, const float* __restrict__ W,
                             const float* __restrict__ INV, float eps, int DI, int HALF, int RATIO) {
    using namespace thor_kv4;
    __shared__ float scratch[32];
    __shared__ float xs[256];
    const int l = blockIdx.y;
    const thor_attn64::LaneMeta m = META[l];
    const int p0 = m.pos;
    const int b = p0 / RATIO + static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;
    if (RATIO * b + RATIO > p0 + m.rows) return;
    const Pg pg = thor_attn64::pg_of(m);
    const __nv_bfloat16* const IKC = thor_attn64::at_bf16(LP, l, 2);
    __nv_bfloat16* const POOLED = thor_attn64::at_bf16(LP, l, 3);
    const __nv_bfloat16* const keys = IKC + (pg.pt ? page_row_bf16(pg, RATIO * b, pg.ptok, DI) : 0);
    const long long first = pg.pt ? 0 : static_cast<long long>(RATIO) * b;
    float acc = tf_glue::bf(keys[first * DI + d]);
    for (int k = 1; k < RATIO; ++k) acc = __fadd_rn(acc, tf_glue::bf(keys[(first + k) * DI + d]));
    const float x = tf_glue::rbf(__fdiv_rn(acc, static_cast<float>(RATIO)));
    xs[d] = x;
    const float rinv = inv_rms(tf_common::block_sum_serial(__fmul_rn(x, x), scratch), DI, eps);
    const int p = partner(d, HALF);
    const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x, rinv), W[d]));
    const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(xs[p], rinv), W[p]));
    const long long at = pg.pt ? page_row_bf16(pg, b, pg.ptok / RATIO, DI) : static_cast<long long>(b) * DI;
    POOLED[at + d] = __float2bfloat16_rn(rope(xn, xpn, d, HALF, RATIO * b, INV));
}

// 3. 64-lane mixed contiguous + paged coalesced QSA decode scores (Grid: (cdiv(max_blocks, 64) * 2, 1, n_lanes), Block: 128).
// Each warp processes 8 aligned pooled blocks in 2x4 passes (1 page-table lookup, SMEM-cached IQ, float4 SC stores).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_qsa_scores_lanes64(const __nv_bfloat16* __restrict__ IQ, const unsigned long long* __restrict__ LP,
                               const thor_attn64::LaneMeta* __restrict__ META, float* __restrict__ SC, int NB,
                               int RATIO, int TOP) {
    __shared__ uint2 iq_s[4][4][32];
    const int l = blockIdx.z;
    const thor_attn64::LaneMeta m = META[l];
    const int rows = m.rows;
    const int pos0 = m.pos;
    const int cmax = (pos0 + rows) / RATIO;
    if (cmax <= TOP) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 8;
    const bool warp_active = b_base < cmax;

    const thor_kv4::Pg pg = thor_attn64::pg_of(m);
    const __nv_bfloat16* const POOLED = thor_attn64::at_bf16(LP, l, 3);
    const bool use_pg = pg.pt != nullptr;
    const int pg_bpb = use_pg ? (pg.ptok / RATIO) : 0;
    const bool aligned_pg = use_pg && ((pg_bpb & 7) == 0);

    uint2 kraw_all[8];
    if (warp_active) {
        if (aligned_pg) {
            const long long base_off = thor_kv4::page_row_bf16(pg, b_base, pg_bpb, thor_kv4::DI);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                kraw_all[j] = (b_base + j < cmax)
                    ? __ldg(reinterpret_cast<const uint2*>(
                        POOLED + base_off + static_cast<long long>(j) * thor_kv4::DI + 4 * lane))
                    : make_uint2(0u, 0u);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int b = b_base + j;
                const long long k_off = (b < cmax)
                    ? (use_pg ? thor_kv4::page_row_bf16(pg, b, pg_bpb, thor_kv4::DI)
                              : static_cast<long long>(b) * thor_kv4::DI)
                    : 0;
                kraw_all[j] = (b < cmax)
                    ? __ldg(reinterpret_cast<const uint2*>(POOLED + k_off + 4 * lane))
                    : make_uint2(0u, 0u);
            }
        }
    }

    const float scale = __fsqrt_rn(static_cast<float>(thor_kv4::DI));
    const __nv_bfloat16* const iq_base = IQ + static_cast<long long>(m.row0) * 4 * thor_kv4::DI;
    float* const sc_base = SC + static_cast<long long>(m.row0) * NB;

    for (int r0 = 0; r0 < rows; r0 += 4) {
        const int nr = min(4, rows - r0);
        const int total_u2 = nr * 4 * 32;
        for (int e = threadIdx.x; e < total_u2; e += 128) {
            const int rr = e >> 7;
            const int hh = (e >> 5) & 3;
            const int ll = e & 31;
            iq_s[rr][hh][ll] = __ldg(reinterpret_cast<const uint2*>(
                iq_base + (static_cast<long long>(r0 + rr) * 4 + hh) * thor_kv4::DI + 4 * ll));
        }
        __syncthreads();

        if (warp_active) {
#pragma unroll 1
            for (int rr = 0; rr < nr; ++rr) {
                const int r = r0 + rr;
                const int complete = (pos0 + r + 1) / RATIO;
                if (complete <= TOP || b_base >= complete) continue;
#pragma unroll
                for (int p4 = 0; p4 < 2; ++p4) {
                    const int b0 = b_base + p4 * 4;
                    if (b0 >= complete) break;
                    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const uint2 qraw = iq_s[rr][h][lane];
                        const float q0 = __uint_as_float(qraw.x << 16);
                        const float q1 = __uint_as_float(qraw.x & 0xFFFF0000u);
                        const float q2 = __uint_as_float(qraw.y << 16);
                        const float q3 = __uint_as_float(qraw.y & 0xFFFF0000u);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint2 kr = kraw_all[p4 * 4 + j];
                            float part = 0.0f;
                            part = __fmaf_rn(__uint_as_float(kr.x << 16), q0, part);
                            part = __fmaf_rn(__uint_as_float(kr.x & 0xFFFF0000u), q1, part);
                            part = __fmaf_rn(__uint_as_float(kr.y << 16), q2, part);
                            part = __fmaf_rn(__uint_as_float(kr.y & 0xFFFF0000u), q3, part);
                            float s = part;
#pragma unroll
                            for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
                            tot[j] = __fadd_rn(tot[j], fmaxf(s, 0.0f));
                        }
                    }
                    if (lane == 0) {
                        float* const dst = sc_base + static_cast<long long>(r) * NB + b0;
                        if (b0 + 3 < complete) {
                            *reinterpret_cast<float4*>(dst) = make_float4(
                                __fdiv_rn(tot[0], scale), __fdiv_rn(tot[1], scale),
                                __fdiv_rn(tot[2], scale), __fdiv_rn(tot[3], scale));
                        } else {
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (b0 + j < complete) dst[j] = __fdiv_rn(tot[j], scale);
                            }
                        }
                    }
                }
            }
        }
        if (r0 + 4 < rows) __syncthreads();
    }
}

// 4. 64-lane QSA radix select (Grid: (R), Block: 128, 3-pass 11/11/10-bit register-resident).
namespace thor_sel64 {
constexpr unsigned FULL = 0xffffffffu;
constexpr int B0 = 11;
template <int P> struct Digit {
    static constexpr int B1 = (33 - B0) / 2, B2 = 32 - B0 - B1;
    static constexpr int BITS = P == 0 ? B0 : P == 1 ? B1 : B2;
    static constexpr int SHIFT = P == 0 ? 32 - B0 : P == 1 ? B2 : 0;
};

template <int KPT>
__device__ __forceinline__ void load_tile(uint32_t (&key)[KPT], const float* __restrict__ row, int base, int complete,
                                          int lane) {
#pragma unroll
    for (int i = 0; i < KPT; ++i) {
        const int b = base + 32 * i + lane;
        key[i] = b < complete ? thor_attn64::qsa_key(__ldg(row + b)) : 0u;
    }
}

template <int P, int KPT>
__device__ __forceinline__ void count(int* hist, const uint32_t (&key)[KPT], uint32_t prefix, int base, int complete,
                                      int lane) {
    using D = Digit<P>;
    constexpr int SH = D::SHIFT, MASK = (1 << D::BITS) - 1, HI = SH + D::BITS;
#pragma unroll
    for (int i = 0; i < KPT; ++i) {
        bool in = base + 32 * i + lane < complete;
        if constexpr (P > 0) in = in && (key[i] >> HI) == (prefix >> HI);
        if (in) atomicAdd(&hist[(key[i] >> SH) & MASK], 1);
    }
}

template <int THREADS, int BINS>
__device__ __forceinline__ void find(const int* hist, int* wsum, int* found, int need, int w, int lane) {
    constexpr int NW = THREADS / 32, BPT = BINS >= THREADS ? BINS / THREADS : 1;
    const int t = threadIdx.x;
    const bool has = t * BPT < BINS;
    int s = 0;
    if (has) {
#pragma unroll
        for (int j = 0; j < BPT; ++j) s += hist[t * BPT + j];
    }
    int x = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(FULL, x, o);
        if (lane + o < 32) x += y;
    }
    if (lane == 0) wsum[w] = x;
    __syncthreads();
    int after = 0;
#pragma unroll
    for (int v = 0; v < NW; ++v) {
        if (v > w) after += wsum[v];
    }
    const int incl = x + after, excl = incl - s;
    if (has && excl < need && need <= incl) {
        int run = excl;
        for (int j = BPT - 1; j >= 0; --j) {
            const int c = hist[t * BPT + j];
            if (run + c >= need) {
                found[0] = t * BPT + j;
                found[1] = need - run;
                break;
            }
            run += c;
        }
    }
    __syncthreads();
}

template <int P, int THREADS, int KPT>
__device__ __forceinline__ void step(int* hist, int* wsum, int* found, uint32_t (&key)[KPT], const float* row,
                                     int complete, int tiles, uint32_t& prefix, int& need, int w, int lane) {
    constexpr int TILE = THREADS * KPT, BINS = 1 << Digit<P>::BITS;
    for (int i = threadIdx.x; i < BINS; i += THREADS) hist[i] = 0;
    __syncthreads();
    for (int t = 0; t < tiles; ++t) {
        const int base = t * TILE + w * 32 * KPT;
        if (tiles > 1) load_tile<KPT>(key, row, base, complete, lane);
        count<P, KPT>(hist, key, prefix, base, complete, lane);
    }
    __syncthreads();
    find<THREADS, BINS>(hist, wsum, found, need, w, lane);
    prefix |= uint32_t(found[0]) << Digit<P>::SHIFT;
    need = found[1];
}
}  // namespace thor_sel64

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_qsa_select_lanes64(const float* __restrict__ sc, const thor_attn64::LaneMeta* __restrict__ META,
                               const int* __restrict__ RLANE, int* __restrict__ ids, int* __restrict__ nkr,
                               int* __restrict__ spr, int nb, int idw, int top, int ratio) {
    using namespace thor_sel64;
    constexpr int THREADS = 128, KPT = 8, NW = THREADS / 32, SEG = 32 * KPT, TILE = THREADS * KPT;
    __shared__ int hist[1 << B0];
    __shared__ int wsum[NW], wa[NW], we[NW];
    __shared__ int found[2];

    const int r = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int l = __ldg(RLANE + r);
    const int end = META[l].shift + r + 1;
    const int complete = end / ratio;
    if (complete <= top) {
        if (threadIdx.x == 0) {
            nkr[r] = end;
            spr[r] = 0;
        }
        return;
    }
    const float* row = sc + static_cast<long long>(r) * nb;
    int* out = ids + static_cast<long long>(r) * idw;
    const int tiles = (complete + TILE - 1) / TILE;
    uint32_t key[KPT];
    if (tiles == 1) load_tile<KPT>(key, row, w * SEG, complete, lane);
    uint32_t prefix = 0;
    int need = top;
    step<0, THREADS, KPT>(hist, wsum, found, key, row, complete, tiles, prefix, need, w, lane);
    step<1, THREADS, KPT>(hist, wsum, found, key, row, complete, tiles, prefix, need, w, lane);
    step<2, THREADS, KPT>(hist, wsum, found, key, row, complete, tiles, prefix, need, w, lane);
    const uint32_t cut = prefix;
    const unsigned below = (1u << lane) - 1u;
    int eq_carry = 0, placed = 0;
    for (int t = 0; t < tiles && placed < top; ++t) {
        const int base = t * TILE + w * SEG;
        if (tiles > 1) load_tile<KPT>(key, row, base, complete, lane);
        int na = 0, ne = 0;
#pragma unroll
        for (int i = 0; i < KPT; ++i) {
            const bool ok = base + 32 * i + lane < complete;
            na += __popc(__ballot_sync(FULL, ok && key[i] > cut));
            ne += __popc(__ballot_sync(FULL, ok && key[i] == cut));
        }
        if (lane == 0) {
            wa[w] = na;
            we[w] = ne;
        }
        __syncthreads();
        int eq_tile = 0, chosen_tile = 0, eq_before = 0, at = 0, mine = 0;
#pragma unroll
        for (int v = 0; v < NW; ++v) {
            const int e = we[v];
            const int c = wa[v] + min(max(need - (eq_carry + eq_tile), 0), e);
            if (v == w) {
                eq_before = eq_carry + eq_tile;
                at = placed + chosen_tile;
                mine = c;
            }
            eq_tile += e;
            chosen_tile += c;
        }
        __syncthreads();
        if (mine > 0) {
            int eq_seen = eq_before;
            const int eq_take = need;
#pragma unroll
            for (int i = 0; i < KPT; ++i) {
                const int b = base + 32 * i + lane;
                const bool ok = b < complete;
                const bool above = ok && key[i] > cut, equal = ok && key[i] == cut;
                const unsigned em = __ballot_sync(FULL, equal);
                const bool chosen = above || (equal && (eq_seen + __popc(em & below) < eq_take));
                const unsigned cm = __ballot_sync(FULL, chosen);
                if (chosen) {
                    const int p = at + __popc(cm & below);
                    for (int k = 0; k < ratio; ++k) out[p * ratio + k] = b * ratio + k;
                }
                eq_seen += __popc(em);
                at += __popc(cm);
            }
        }
        eq_carry += eq_tile;
        placed += chosen_tile;
    }
    const int tail = end - ratio * complete;
    if (threadIdx.x < tail) out[top * ratio + threadIdx.x] = ratio * complete + threadIdx.x;
    if (threadIdx.x == 0) {
        nkr[r] = top * ratio + tail;
        spr[r] = 1;
    }
}

// 5. 64-lane mixed contiguous + paged NVFP4 split-KV attention chunks (Grid: (R, HK, chunks), Block: 128).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_chunks_lanes64(const __nv_bfloat16* __restrict__ Q, const unsigned long long* __restrict__ LP,
                               const thor_attn64::LaneMeta* __restrict__ META, const int* __restrict__ RLANE,
                               float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                               const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                               int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA) {
    const int l = __ldg(RLANE + blockIdx.x);
    thor_kv4::kv4_chunks_body<false, true, true, false>(
        Q, thor_attn64::at_u8(LP, l, 0), thor_attn64::at_u8(LP, l, 1), nullptr, PO, PM, PL, IDS, NKR, SPR, H, HK, G,
        CH, NCH, SCALE, IDW, QSA, thor_kv4::Pg{}, META + l);
}

// 5b. G <= 8 specialized 64-lane NVFP4 split-KV chunks (Grid: (chunks, HK, R), halves SMEM and accumulators).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_chunks_lanes64_g8(const __nv_bfloat16* __restrict__ Q, const unsigned long long* __restrict__ LP,
                                  const thor_attn64::LaneMeta* __restrict__ META, const int* __restrict__ RLANE,
                                  float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                  const int* __restrict__ IDS, const int* __restrict__ NKR,
                                  const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, float SCALE,
                                  int IDW, int QSA) {
    const int l = __ldg(RLANE + blockIdx.z);
    thor_kv4::kv4_chunks_body<false, true, true, true, 1>(
        Q, thor_attn64::at_u8(LP, l, 0), thor_attn64::at_u8(LP, l, 1), nullptr, PO, PM, PL, IDS, NKR, SPR, H, HK, G,
        CH, NCH, SCALE, IDW, QSA, thor_kv4::Pg{}, META + l);
}

// 6. 64-lane attention merge (Grid: (R, H), Block: 64, float4 vectorized + parallel chunk prefetch).
extern "C" __global__ void __launch_bounds__(64)
    tf_thor_attn_merge_lanes64(const float* __restrict__ PO, const float* __restrict__ PM, const float* __restrict__ PL,
                               const thor_attn64::LaneMeta* __restrict__ META, const int* __restrict__ RLANE,
                               __nv_bfloat16* __restrict__ OUT, const int* __restrict__ NKR,
                               const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, int QSA) {
    const int r = blockIdx.x, head = blockIdx.y, d0 = threadIdx.x * 4;
    const int l = __ldg(RLANE + r);
    int n = META[l].shift + r + 1;
    if (QSA && SPR[r] != 0) n = NKR[r];
    const int chunks = (n + CH - 1) / CH;
    float m = -INFINITY, ll = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    auto merge_step = [&](float cm, float cl, float4 co) {
        const bool active = cl > 0.0f;
        const float next = active ? fmaxf(m, cm) : m;
        const float a = active ? (m == -INFINITY ? 0.0f : tf_glue::tf_exp(__fsub_rn(m, next))) : 1.0f;
        const float b = active ? tf_glue::tf_exp(__fsub_rn(cm, next)) : 0.0f;
        o0 = __fmaf_rn(co.x, b, __fmul_rn(o0, a));
        o1 = __fmaf_rn(co.y, b, __fmul_rn(o1, a));
        o2 = __fmaf_rn(co.z, b, __fmul_rn(o2, a));
        o3 = __fmaf_rn(co.w, b, __fmul_rn(o3, a));
        ll = __fmaf_rn(cl, b, __fmul_rn(ll, a));
        m = next;
    };
    if (chunks <= 5) {
        const long long b0 = (static_cast<long long>(r) * NCH) * H + head;
        const long long step = static_cast<long long>(H);
        const float cm0 = chunks > 0 ? __ldg(PM + b0) : 0.0f;
        const float cl0 = chunks > 0 ? __ldg(PL + b0) : 0.0f;
        const float4 co0 = chunks > 0 ? __ldg(reinterpret_cast<const float4*>(PO + b0 * thor_kv4::HD + d0)) : make_float4(0, 0, 0, 0);
        const float cm1 = chunks > 1 ? __ldg(PM + b0 + step) : 0.0f;
        const float cl1 = chunks > 1 ? __ldg(PL + b0 + step) : 0.0f;
        const float4 co1 = chunks > 1 ? __ldg(reinterpret_cast<const float4*>(PO + (b0 + step) * thor_kv4::HD + d0)) : make_float4(0, 0, 0, 0);
        const float cm2 = chunks > 2 ? __ldg(PM + b0 + 2 * step) : 0.0f;
        const float cl2 = chunks > 2 ? __ldg(PL + b0 + 2 * step) : 0.0f;
        const float4 co2 = chunks > 2 ? __ldg(reinterpret_cast<const float4*>(PO + (b0 + 2 * step) * thor_kv4::HD + d0)) : make_float4(0, 0, 0, 0);
        const float cm3 = chunks > 3 ? __ldg(PM + b0 + 3 * step) : 0.0f;
        const float cl3 = chunks > 3 ? __ldg(PL + b0 + 3 * step) : 0.0f;
        const float4 co3 = chunks > 3 ? __ldg(reinterpret_cast<const float4*>(PO + (b0 + 3 * step) * thor_kv4::HD + d0)) : make_float4(0, 0, 0, 0);
        const float cm4 = chunks > 4 ? __ldg(PM + b0 + 4 * step) : 0.0f;
        const float cl4 = chunks > 4 ? __ldg(PL + b0 + 4 * step) : 0.0f;
        const float4 co4 = chunks > 4 ? __ldg(reinterpret_cast<const float4*>(PO + (b0 + 4 * step) * thor_kv4::HD + d0)) : make_float4(0, 0, 0, 0);
        if (chunks > 0) merge_step(cm0, cl0, co0);
        if (chunks > 1) merge_step(cm1, cl1, co1);
        if (chunks > 2) merge_step(cm2, cl2, co2);
        if (chunks > 3) merge_step(cm3, cl3, co3);
        if (chunks > 4) merge_step(cm4, cl4, co4);
    } else {
        for (int c = 0; c < chunks; ++c) {
            const long long base = (static_cast<long long>(r) * NCH + c) * H + head;
            merge_step(__ldg(PM + base), __ldg(PL + base),
                       __ldg(reinterpret_cast<const float4*>(PO + base * thor_kv4::HD + d0)));
        }
    }
    const uint32_t p01 = thor_kv4::pack_bf2(__fdiv_rn(o0, ll), __fdiv_rn(o1, ll));
    const uint32_t p23 = thor_kv4::pack_bf2(__fdiv_rn(o2, ll), __fdiv_rn(o3, ll));
    *reinterpret_cast<uint2*>(OUT + (static_cast<long long>(r) * H + head) * thor_kv4::HD + d0) = make_uint2(p01, p23);
}
