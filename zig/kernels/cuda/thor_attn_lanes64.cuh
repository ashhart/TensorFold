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
            xs[warp][d0 + 2 * j] = a;
            xs[warp][d0 + 2 * j + 1] = b;
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) { x[e] = 0.0f; ss[e] = 0.0f; }
    }
    const float rinv = inv_rms(slice_sum_vec8(ss), width, eps);
    __syncwarp();
    if (!live) return;

    const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + d0));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + d0 + 4));
    const float wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float out_f[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int d = d0 + e;
        const int p = partner(d, HALF);
        const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
        const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(xs[warp][p], rinv), __ldg(w + p)));
        out_f[e] = rope(xn, xpn, d, HALF, pos, INV);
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

// 3. 64-lane mixed contiguous + paged coalesced QSA decode scores (Grid: (cdiv(max_blocks, 4), 1, n_lanes), Block: 128).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_qsa_scores_lanes64(const __nv_bfloat16* __restrict__ IQ, const unsigned long long* __restrict__ LP,
                               const thor_attn64::LaneMeta* __restrict__ META, float* __restrict__ SC, int NB,
                               int RATIO, int TOP) {
    const int l = blockIdx.z;
    const thor_attn64::LaneMeta m = META[l];
    const thor_kv4::Pg pg = thor_attn64::pg_of(m);
    const __nv_bfloat16* const POOLED = thor_attn64::at_bf16(LP, l, 3);
    thor_kv4::qsa_scores_dec_body<true, true>(IQ + static_cast<long long>(m.row0) * 4 * thor_kv4::DI, POOLED,
                                              &META[l].pos, SC + static_cast<long long>(m.row0) * NB, NB, RATIO, TOP,
                                              m.rows, pg);
}

// 4. 64-lane QSA radix select (Grid: (R), Block: 1024).
extern "C" __global__ void __launch_bounds__(1024)
    tf_thor_qsa_select_lanes64(const float* __restrict__ sc, const thor_attn64::LaneMeta* __restrict__ META,
                               const int* __restrict__ RLANE, int* __restrict__ ids, int* __restrict__ nkr,
                               int* __restrict__ spr, int nb, int idw, int top, int ratio) {
    using namespace thor_attn64;
    __shared__ int hist[256];
    __shared__ int warp_sums[32];
    __shared__ uint32_t cut_s;
    __shared__ int need_s;
    const int r = blockIdx.x;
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
    uint32_t cut = 0;
    int need = top;
    const int lane = threadIdx.x & 31;
    for (int p = 0; p < 4; ++p) {
        const int shift = 24 - 8 * p;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        constexpr int U = 8;
        for (int b0 = 0; b0 < complete; b0 += U * blockDim.x) {
            float v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int b = b0 + u * blockDim.x + threadIdx.x;
                v[u] = b < complete ? row[b] : 0.0f;
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int b = b0 + u * blockDim.x + threadIdx.x;
                const uint32_t k = qsa_key(v[u]);
                if (b < complete && (p == 0 || (k >> (shift + 8)) == (cut >> (shift + 8))))
                    atomicAdd(&hist[(k >> shift) & 0xFF], 1);
            }
        }
        __syncthreads();
        if (threadIdx.x < 32) qsa_bin_cut(hist, need, cut, shift, &cut_s, &need_s);
        __syncthreads();
        cut = cut_s;
        need = need_s;
        __syncthreads();
    }
    const int warps = static_cast<int>(blockDim.x) >> 5, warp = threadIdx.x >> 5;
    const int steps = (complete + 32 * warps - 1) / (32 * warps);
    const int w0 = warp * steps * 32;
    const unsigned below = (1u << lane) - 1u;
    int na = 0, ne = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < complete ? qsa_key(row[b]) : 0u;
        na += __popc(__ballot_sync(0xffffffffu, b < complete && k > cut));
        ne += __popc(__ballot_sync(0xffffffffu, b < complete && k == cut));
    }
    int total = 0;
    const int eq_before = __shfl_sync(0xffffffffu, block_scan(lane == 0 ? ne : 0, warp_sums, &total), 0) - ne;
    const int take = max(0, min(ne, need - eq_before));
    const int mine = na + take;
    int place = __shfl_sync(0xffffffffu, block_scan(lane == 0 ? mine : 0, warp_sums, &total), 0) - mine;
    int eq_seen = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < complete ? qsa_key(row[b]) : 0u;
        const unsigned eq = __ballot_sync(0xffffffffu, b < complete && k == cut);
        const bool chosen = b < complete && (k > cut || (k == cut && eq_seen + __popc(eq & below) < take));
        const unsigned ch = __ballot_sync(0xffffffffu, chosen);
        if (chosen) {
            const int at = place + __popc(ch & below);
            for (int j = 0; j < ratio; ++j) out[at * ratio + j] = b * ratio + j;
        }
        place += __popc(ch);
        eq_seen += __popc(eq);
    }
    if (threadIdx.x < ratio) {
        const int tail = ratio * complete + threadIdx.x;
        if (tail < end) out[top * ratio + threadIdx.x] = tail;
    }
    if (threadIdx.x == 0) {
        nkr[r] = top * ratio + end - ratio * complete;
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
    thor_kv4::kv4_chunks_body<false, true, true>(Q, thor_attn64::at_u8(LP, l, 0), thor_attn64::at_u8(LP, l, 1),
                                                 nullptr, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW,
                                                 QSA, thor_kv4::Pg{}, META + l);
}

// 6. 64-lane attention merge (Grid: (R, H), Block: 256).
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_attn_merge_lanes64(const float* __restrict__ PO, const float* __restrict__ PM, const float* __restrict__ PL,
                               const thor_attn64::LaneMeta* __restrict__ META, const int* __restrict__ RLANE,
                               __nv_bfloat16* __restrict__ OUT, const int* __restrict__ NKR,
                               const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, int QSA) {
    const int r = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int l = __ldg(RLANE + r);
    int n = META[l].shift + r + 1;
    if (QSA && SPR[r] != 0) n = NKR[r];
    const int chunks = (n + CH - 1) / CH;
    float m = -INFINITY, ll = 0.0f, o = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const long long base = (static_cast<long long>(r) * NCH + c) * H + head;
        const float cm = PM[base], cl = PL[base], co = PO[base * thor_kv4::HD + d];
        const bool active = cl > 0.0f;
        const float next = active ? fmaxf(m, cm) : m;
        const float a = active ? (m == -INFINITY ? 0.0f : tf_glue::tf_exp(__fsub_rn(m, next))) : 1.0f;
        const float b = active ? tf_glue::tf_exp(__fsub_rn(cm, next)) : 0.0f;
        o = __fmaf_rn(co, b, __fmul_rn(o, a));
        ll = __fmaf_rn(cl, b, __fmul_rn(ll, a));
        m = next;
    }
    OUT[(static_cast<long long>(r) * H + head) * thor_kv4::HD + d] = __float2bfloat16_rn(__fdiv_rn(o, ll));
}
