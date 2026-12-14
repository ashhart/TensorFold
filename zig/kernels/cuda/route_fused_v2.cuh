// All-K-in-flight decode router logits + vectorized warp top-k + optional strided EP remap (bit-identical).
#pragma once

namespace tf_route {

__device__ __forceinline__ float4 ld_cg_f4(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");
    return r;
}

// Vectorized warp-per-row top-k + optional strided EP remap: exact same order_key, bitonic pruning, and tie fallback.
__device__ __forceinline__ void topk_warp_fused_v2(const float* row, int NE, int TOPK, int* PICK, float* WTS,
                                                   int* PICK_EP, int ep_first, int ep_stride, int ep_local,
                                                   int SLOTS, int shared, int r, uint64_t* sc) {
    constexpr int WV = 16;
    const int lane = threadIdx.x & 31;
    const int off = static_cast<int>((reinterpret_cast<uintptr_t>(row) >> 2) & 3u);
    bool exceptional = false;
    unsigned kv[WV];
    int id[WV];
    unsigned lmax = 0u;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int base = q * 128 + lane * 4 - off;
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        if (base >= 0 && base + 4 <= NE) {
            const float4 f = ld_cg_f4(row + base);
            v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
        } else {
            if (base >= 0 && base < NE) v0 = __ldcg(row + base);
            if (base + 1 >= 0 && base + 1 < NE) v1 = __ldcg(row + base + 1);
            if (base + 2 >= 0 && base + 2 < NE) v2 = __ldcg(row + base + 2);
            if (base + 3 >= 0 && base + 3 < NE) v3 = __ldcg(row + base + 3);
        }
        const float vs[4] = {v0, v1, v2, v3};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = base + s;
            const int j = 4 * q + s;
            const bool in = (idx >= 0 && idx < NE);
            id[j] = in ? idx : -1;
            exceptional |= in && topk_nonfinite(vs[s]);
            const unsigned k = in ? order_key(vs[s]) : 0u;
            kv[j] = k;
            if (k > lmax) lmax = k;
        }
    }
    // Uncovered tail [vec_end, NE) after the 4 x 32-lane x float4 passes (0..off elements for NE <= 32*WV).
    constexpr int VEC_SPAN = 32 * WV;
    const int vec_end = VEC_SPAN - off;
    const int tail_n = (NE > vec_end) ? (NE - vec_end) : 0;
    unsigned tail_k = 0u;
    int tail_id = -1;
    if (lane < tail_n) {
        const int idx = vec_end + lane;
        if (idx < NE) {
            tail_id = idx;
            const float v = __ldcg(row + idx);
            exceptional |= topk_nonfinite(v);
            tail_k = order_key(v);
            if (tail_k > lmax) lmax = tail_k;
        }
    }
    float top = 0.0f, mv = 0.0f;
    int pick = 0;
    if (__any_sync(0xffffffffu, exceptional)) {
        topk_exceptional(row, NE, TOPK, lane, top, mv, pick);
    } else {
        unsigned sm = lmax;
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            const bool asc = (lane & k) != 0;
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const unsigned o = __shfl_xor_sync(0xffffffffu, sm, j);
                const bool take_max = (((lane & j) == 0) != asc);
                sm = take_max ? (sm > o ? sm : o) : (sm < o ? sm : o);
            }
        }
        // K-th of 32 disjoint lane maxima <= global K-th key; keeping >= thresh (with >32 fallback) never prunes top-K.
        const unsigned thresh = __shfl_sync(0xffffffffu, sm, TOPK - 1);
        int total_cands = 0;
        bool overflow = false;
#pragma unroll
        for (int j = 0; j < WV; ++j) {
            const bool hit = (kv[j] >= thresh) && (kv[j] != 0u);
            const unsigned mask = __ballot_sync(0xffffffffu, hit);
            if (mask) {
                const int cnt = __popc(mask);
                if (total_cands + cnt > 32) {
                    overflow = true;
                    break;
                }
                if (hit) {
                    const int pos = total_cands + __popc(mask & ((1u << lane) - 1u));
                    sc[pos] = (static_cast<uint64_t>(kv[j]) << 32) | static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(id[j]));
                }
                total_cands += cnt;
            }
        }
        if (!overflow && tail_n > 0) {
            const bool hit = (tail_k >= thresh) && (tail_k != 0u);
            const unsigned mask = __ballot_sync(0xffffffffu, hit);
            if (mask) {
                const int cnt = __popc(mask);
                if (total_cands + cnt > 32) {
                    overflow = true;
                } else {
                    if (hit) {
                        const int pos = total_cands + __popc(mask & ((1u << lane) - 1u));
                        sc[pos] = (static_cast<uint64_t>(tail_k) << 32) | static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(tail_id));
                    }
                    total_cands += cnt;
                }
            }
        }
        if (!overflow && total_cands >= TOPK) {
            __syncwarp();
            // total_cands is warp-uniform; lanes >= total_cands take 0ull (below every non-NaN key) without reading sc.
            uint64_t v = (lane < total_cands) ? sc[lane] : 0ull;
            bitonic_sort32_desc(v, lane);
            const unsigned key = static_cast<unsigned>(v >> 32);
            const float bv = __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
            top = __shfl_sync(0xffffffffu, bv, 0);
            mv = bv;
            pick = static_cast<int>(0xffffffffu - static_cast<uint32_t>(v));
        } else {
            for (int k = 0; k < TOPK; ++k) {
                unsigned bk = 0u;
                int bi = 0x7fffffff;
#pragma unroll
                for (int j = 0; j < WV; ++j)
                    if (kv[j] > bk || (kv[j] == bk && kv[j] != 0u && id[j] < bi)) {
                        bk = kv[j];
                        bi = id[j];
                    }
                if (tail_k > bk || (tail_k == bk && tail_k != 0u && tail_id < bi)) {
                    bk = tail_k;
                    bi = tail_id;
                }
                const unsigned most = __reduce_max_sync(0xffffffffu, bk);
                const int wi = static_cast<int>(__reduce_min_sync(0xffffffffu, bk == most ? static_cast<unsigned>(bi) : 0xffffffffu));
                const float bv = __uint_as_float((most & 0x80000000u) ? (most & 0x7fffffffu) : ~most);
                if (k == 0) top = bv;
#pragma unroll
                for (int j = 0; j < WV; ++j)
                    if (id[j] == wi) kv[j] = 0u;
                if (tail_id == wi) tail_k = 0u;
                if (lane == k) {
                    mv = bv;
                    pick = wi;
                }
            }
        }
    }
    const float mine = tf_exp(__fsub_rn(mv, top));
    float total = 0.0f;
    for (int k = 0; k < TOPK; ++k) total = __fadd_rn(total, __shfl_sync(0xffffffffu, mine, k));
    if (lane < TOPK) {
        PICK[static_cast<long long>(r) * SLOTS + lane] = pick;
        WTS[static_cast<long long>(r) * SLOTS + lane] = rbf(__fdiv_rn(mine, total));
        if (PICK_EP) {
            const int d = pick - ep_first;
            PICK_EP[static_cast<long long>(r) * SLOTS + lane] = (d >= 0 && d % ep_stride == 0 && d / ep_stride < ep_local) ? d / ep_stride : ep_local;
        }
    }
    if (shared && lane == 0) {
        PICK[static_cast<long long>(r) * SLOTS + TOPK] = NE;
        WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(__ldcg(row + NE))));
        if (PICK_EP) PICK_EP[static_cast<long long>(r) * SLOTS + TOPK] = ep_local;
    }
}

}  // namespace tf_route

// All-K-in-flight KC=512 (zero div/mod staging) decode router logits + vectorized warp top-k + optional EP remap.
extern "C" __global__ void __launch_bounds__(256) tf_route_fused_decode_v2(
    const __nv_bfloat16* __restrict__ X, int x_ld, const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
    int M, int D, int E, int NE, int TOPK, int* __restrict__ PICK, float* __restrict__ WTS, int SLOTS, int shared,
    int* __restrict__ PICK_EP, int ep_first, int ep_stride, int ep_local, unsigned* __restrict__ ARRIVE) {
    constexpr int KC = 512, MT = 8, EB = 8, PF = 4, NW = 8, NT = NW * 32;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int LD = D + 8, m0 = blockIdx.x * MT, xr = min(MT, M - m0), chunks = (D + KC - 1) / KC;
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* ws = xs + xr * LD;
    const int e0 = blockIdx.y * EB, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int rows_s = xr + EB;
    for (int c = 0; c < chunks; ++c) {
        const int k0 = c * KC;
        if (k0 + KC <= D) {
            constexpr int KN = KC / 8;  // 64 (power-of-2: zero integer division)
            for (int v = threadIdx.x; v < rows_s * KN; v += NT) {
                const int i = v >> 6, k = k0 + ((v & 63) << 3);
                const bool x_row = i < xr;
                const int r = x_row ? m0 + i : e0 + i - xr;
                const bool read = x_row || r < E;
                const __nv_bfloat16* src = x_row ? X + static_cast<long long>(r) * x_ld + k
                                                 : W + static_cast<long long>(read ? r : 0) * D + k;
                qmm_frag::cp16z((x_row ? xs + i * LD : ws + (i - xr) * LD) + k, src, read);
            }
        } else {
            const int kn = (D - k0) / 8;
            for (int v = threadIdx.x; v < rows_s * kn; v += NT) {
                const int i = v / kn, k = k0 + 8 * (v % kn);
                const bool x_row = i < xr;
                const int r = x_row ? m0 + i : e0 + i - xr;
                const bool read = x_row || r < E;
                const __nv_bfloat16* src = x_row ? X + static_cast<long long>(r) * x_ld + k
                                                 : W + static_cast<long long>(read ? r : 0) * D + k;
                qmm_frag::cp16z((x_row ? xs + i * LD : ws + (i - xr) * LD) + k, src, read);
            }
        }
        qmm_frag::commit();
    }
    float acc[4] = {};
    const __nv_bfloat16* arow = xs + min(lane % 16, xr - 1) * LD + (lane / 16) * 8;
    const __nv_bfloat16* brow = ws + (lane % 8) * LD + ((lane / 8) % 2) * 8;
    for (int c = 0; c < chunks; ++c) {
        slice_wait<7>(chunks - 1 - c);
        __syncthreads();
        if (warp != 0) continue;
        const int steps = min(KC, D - c * KC) / 16;
        if (steps == KC / 16) {
#pragma unroll
            for (int k4 = 0; k4 < KC / 16; k4 += PF) {
                uint32_t b[PF][2], a[PF][4];
#pragma unroll
                for (int j = 0; j < PF; ++j) {
                    qmm_frag::ldmatrix2(b[j], brow + c * KC + (k4 + j) * 16);
                    qmm_frag::ldmatrix4(a[j], arow + c * KC + (k4 + j) * 16);
                }
#pragma unroll
                for (int j = 0; j < PF; ++j) qmm_frag::mma(acc, a[j], b[j][0], b[j][1]);
            }
        } else {
            for (int kk = 0; kk < steps; ++kk) {
                uint32_t b[2], a[4];
                qmm_frag::ldmatrix2(b, brow + c * KC + kk * 16);
                qmm_frag::ldmatrix4(a, arow + c * KC + kk * 16);
                qmm_frag::mma(acc, a, b[0], b[1]);
            }
        }
    }
    if (warp == 0) {
        const int e = e0 + 2 * t;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = g + 8 * h;
            if (r >= xr) continue;
            if (e < E) OUT[static_cast<long long>(m0 + r) * E + e] = acc[2 * h];
            if (e + 1 < E) OUT[static_cast<long long>(m0 + r) * E + e + 1] = acc[2 * h + 1];
        }
        __threadfence();  // Release-order all 32 warp-0 threads' OUT stores before ARRIVE atomicAdd.
    }
    __shared__ unsigned last;
    qmm_frag::wait<0>();  // Drain all warps' cp.async transfers before reusing smem_raw as top-k scratch.
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = (atomicAdd(ARRIVE + blockIdx.x * 32, 1u) == gridDim.y - 1u) ? 1u : 0u;
        if (last) {
            __threadfence();
            ARRIVE[blockIdx.x * 32] = 0u;
            __threadfence();
        }
    }
    __syncthreads();
    if (!last) return;
    __threadfence();  // Acquire-order all prior CTAs' warp-0 OUT writes before any warp reads OUT.
    __syncthreads();
    uint64_t* sc = reinterpret_cast<uint64_t*>(smem_raw) + warp * 32;
    if (warp < xr)
        tf_route::topk_warp_fused_v2(OUT + static_cast<long long>(m0 + warp) * E, NE, TOPK, PICK, WTS, PICK_EP, ep_first, ep_stride, ep_local, SLOTS, shared, m0 + warp, sc);
}
