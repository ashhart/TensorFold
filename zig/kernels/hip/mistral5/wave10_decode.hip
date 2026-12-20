// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 10 decode HIP kernels.
#include "exl3_mul24_common.hpp"

namespace {
using ml5_mul24::kMul24Scale;
constexpr float kNegMaxW10 = -3.4028234663852886e38f;

__device__ __forceinline__ uint64_t w10_add4(uint64_t a, uint64_t b) {
    const uint32_t l0 = f32_to_bf16_rn(bf16_to_f32(a & 0xffffu) + bf16_to_f32(b & 0xffffu));
    const uint32_t l1 = f32_to_bf16_rn(bf16_to_f32((a >> 16) & 0xffffu) + bf16_to_f32((b >> 16) & 0xffffu));
    const uint32_t l2 = f32_to_bf16_rn(bf16_to_f32((a >> 32) & 0xffffu) + bf16_to_f32((b >> 32) & 0xffffu));
    const uint32_t l3 = f32_to_bf16_rn(bf16_to_f32(a >> 48) + bf16_to_f32(b >> 48));
    return static_cast<uint64_t>(l0 | (l1 << 16)) | (static_cast<uint64_t>(l2 | (l3 << 16)) << 32);
}
__device__ __forceinline__ uint64_t w10_ld64(const uint64_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w10_p2p_copy(uint16_t* dst, const uint16_t* src, int64_t n, int tid) {
    const int64_t stride = blockDim.x, n8 = n >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint64_t* d64 = reinterpret_cast<uint64_t*>(dst);
    for (int64_t i = tid; i < n8; i += stride) {
        const uint4 v = s4[i];
        __hip_atomic_store(d64 + 2 * i, static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(d64 + 2 * i + 1, static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    for (int64_t i = (n8 << 3) + tid; i < n; i += stride)
        __hip_atomic_store(dst + i, src[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w10_p2p_barrier(
    uint32_t* remote_flag, const uint32_t* local_flag, uint32_t* local_seq) {
    const uint32_t next = __hip_atomic_load(local_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    __hip_atomic_store(local_seq, next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(remote_flag, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (static_cast<int32_t>(__hip_atomic_load(local_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) - next) < 0) {
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void w10_sum_inplace(uint16_t* dst, const uint16_t* peer, int64_t n, int tid) {
    const int64_t stride = blockDim.x, n8 = n >> 3;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(peer);
    for (int64_t i = tid; i < n8; i += stride) {
        const uint4 v = d4[i];
        const uint64_t a0 = w10_add4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32),
                                     w10_ld64(p64 + 2 * i));
        const uint64_t a1 = w10_add4(static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32),
                                     w10_ld64(p64 + 2 * i + 1));
        d4[i] = make_uint4(static_cast<uint32_t>(a0), static_cast<uint32_t>(a0 >> 32),
                           static_cast<uint32_t>(a1), static_cast<uint32_t>(a1 >> 32));
    }
    for (int64_t i = (n8 << 3) + tid; i < n; i += stride) {
        const uint16_t a = dst[i];
        const uint16_t b = __hip_atomic_load(peer + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        dst[i] = f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b));
    }
}
__device__ __forceinline__ void w10_wres_body(
    const uint16_t* __restrict__ buf, const uint16_t* __restrict__ local_in, float* __restrict__ streams,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int rows, int nres, int dim, float max_forget, float eps) {
    __shared__ float s_ww[8], s_ret[8], s_rf[8], wred[16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && norm_out != nullptr);
    if (tid < nres) {
        s_ww[tid] = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[tid]));
        s_ret[tid] = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[tid]));
        if (do_read) s_rf[tid] = sigmoid_f32(bf16_to_f32(read_logit[tid]));
    }
    __syncthreads();
    const int r = (warp * rows) >> 4;
    const int w0 = (16 * r + rows - 1) / rows, w1 = (16 * (r + 1) + rows - 1) / rows;
    const int trow = (warp - w0) * 32 + lane, ntrow = (w1 - w0) * 32, nch = dim >> 3;
    const int64_t roff = static_cast<int64_t>(r) * dim, sbase = static_cast<int64_t>(r) * nres * dim;
    const uint4* own4 = reinterpret_cast<const uint4*>(buf + roff);
    const uint64_t* peer64 = reinterpret_cast<const uint64_t*>(local_in + roff);
    float mix[32];
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int ch = trow + k * ntrow;
        if (ch < nch) {
            const uint4 v = own4[ch];
            const uint64_t a0 = w10_add4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32),
                                         w10_ld64(peer64 + 2 * ch));
            const uint64_t a1 = w10_add4(static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32),
                                         w10_ld64(peer64 + 2 * ch + 1));
            float u[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u[j] = bf16_to_f32(static_cast<uint16_t>(a0 >> (16 * j)));
                u[4 + j] = bf16_to_f32(static_cast<uint16_t>(a1 >> (16 * j)));
            }
            const int c0 = ch << 3;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            auto step = [&](int s) {
                const float rw = s_ret[s], ww = s_ww[s], rf = do_read ? s_rf[s] : 0.0f;
                float4* p4 = reinterpret_cast<float4*>(streams + sbase + static_cast<int64_t>(s) * dim + c0);
                float4 a = p4[0], b = p4[1];
                a.x = a.x * rw + u[0] * ww; a.y = a.y * rw + u[1] * ww;
                a.z = a.z * rw + u[2] * ww; a.w = a.w * rw + u[3] * ww;
                b.x = b.x * rw + u[4] * ww; b.y = b.y * rw + u[5] * ww;
                b.z = b.z * rw + u[6] * ww; b.w = b.w * rw + u[7] * ww;
                p4[0] = a; p4[1] = b;
                if (do_read) {
                    acc[0] += rf * a.x; acc[1] += rf * a.y; acc[2] += rf * a.z; acc[3] += rf * a.w;
                    acc[4] += rf * b.x; acc[5] += rf * b.y; acc[6] += rf * b.z; acc[7] += rf * b.w;
                }
            };
            if (nres == 3) { step(0); step(1); step(2); }
            else for (int s = 0; s < nres; ++s) step(s);
            if (do_read) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float m = bf16r(acc[j]);
                    mix[k * 8 + j] = m;
                    sum_sq += m * m;
                }
            }
        }
    }
    if (!do_read) return;
    sum_sq = wave_reduce_sum(sum_sq);
    if (lane == 0) wred[warp] = sum_sq;
    __syncthreads();
    float tot = 0.0f;
    for (int w = w0; w < w1; ++w) tot += wred[w];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    uint16_t* dst = norm_out + roff;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int ch = trow + k * ntrow;
        if (ch < nch) {
            const int c0 = ch << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                dst[c0 + j] = f32_to_bf16_rn(mix[k * 8 + j] * inv * bf16_to_f32(norm_w[c0 + j]));
        }
    }
}
template <bool R4>
__device__ __forceinline__ void w10_multi4_body(
    const __half* xh0, const uint32_t* T0, const __half* svh0, void* y0,
    const __half* xh1, const uint32_t* T1, const __half* svh1, void* y1,
    const __half* xh2, const uint32_t* T2, const __half* svh2, void* y2,
    const __half* xh3, const uint32_t* T3, const __half* svh3, void* y3,
    float* partials, uint32_t* done_cnt, int nb0, int nb1, int nb2, int nb3, int rows, int K, int split_k,
    uint32_t* sh_stage, uint4* sh_x, uint32_t* s_prev) {
    constexpr int TW = 48;
    const int bi = blockIdx.x, sk = blockIdx.y, total = nb0 + nb1 + nb2 + nb3;
    if (bi >= total) return;
    if constexpr (R4) { if (rows <= 0 || rows > 4) return; }
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nkt = K >> 4;
    const __half *xh, *svh; const uint32_t* T; void* y; int nb, nbp;
    if (bi < nb0) { xh = xh0; T = T0; svh = svh0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; xh = xh1; T = T1; svh = svh1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { nb = bi - nb0 - nb1; xh = xh2; T = T2; svh = svh2; y = y2; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; xh = xh3; T = T3; svh = svh3; y = y3; nbp = nb3; }
    const int Np = nbp * 128;
    const long long stride_k = static_cast<long long>(nbp) * 384;
    const int gw = sk * 4 + wave, tw = split_k * 4;
    const int kt0 = (nkt * gw) / tw, ktn = (nkt * (gw + 1)) / tw - kt0;
    const int col = nb * 128 + 4 * lane;
    const uint32_t* tiles = T + static_cast<long long>(nb) * 384;
    uint32_t* st = sh_stage + wave * (8 * TW);
    f32x8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (!R4) {
        ml5_mul24::strip_1row_x4<12>(tiles, stride_k, kt0, ktn, reinterpret_cast<const _Float16*>(xh), st, lane, acc);
    } else {
        const int ar = min(lane >> 1, rows - 1);
        ml5_mul24::strip_rows_part_x4<12, 4, 8, 0>(tiles, stride_k, kt0, ktn,
            reinterpret_cast<const _Float16*>(xh) + static_cast<size_t>(ar) * K, rows, st, sh_x + wave * 32, lane, acc);
    }
    __syncthreads();
    float* red = reinterpret_cast<float*>(sh_stage);
    for (int w = 0; w < 4; ++w) {
        if (wave == w) {
            if constexpr (!R4) {
                if (lane < 16) {
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int idx = t * 16 + lane;
                        if (w == 0) red[idx] = acc[t][0]; else red[idx] += acc[t][0];
                    }
                }
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int rr = 2 * i + (lane >> 4);
                        if (rr < rows) {
                            const int idx = rr * 128 + t * 16 + (lane & 15);
                            if (w == 0) red[idx] = acc[t][i]; else red[idx] += acc[t][i];
                        }
                    }
            }
        }
        __syncthreads();
    }
    const float sc = kMul24Scale * kHadScale * 0.25f;
    if (split_k == 1) {
        if constexpr (!R4) {
            if (wave == 0) {
                const float4 u = *reinterpret_cast<const float4*>(red + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
                store_out4(y, 1, col, v);
            }
        } else {
            for (int r = wave; r < rows; r += 4) {
                const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
                store_out4(y, 1, static_cast<long long>(r) * Np + col, v);
            }
        }
        return;
    }
    if constexpr (!R4) {
        if (wave == 0) {
            const float4 u = *reinterpret_cast<const float4*>(red + 4 * lane);
            const long long poff = (static_cast<long long>(bi) * split_k + sk) * rows * 128 + 4 * lane;
            *reinterpret_cast<float4*>(partials + poff) = u;
        }
    } else {
        for (int r = wave; r < rows; r += 4) {
            const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
            *reinterpret_cast<float4*>(partials +
                ((static_cast<long long>(bi) * split_k + sk) * rows + r) * 128 + 4 * lane) = u;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        *s_prev = __hip_atomic_fetch_add(&done_cnt[bi], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (*s_prev != static_cast<uint32_t>(split_k - 1)) return;
    if (threadIdx.x == 0)
        __hip_atomic_store(&done_cnt[bi], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if constexpr (!R4) {
        if (wave == 0) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < split_k; ++s) {
                const float4 q = *reinterpret_cast<const float4*>(partials +
                    (static_cast<long long>(bi) * split_k + s) * rows * 128 + 4 * lane);
                v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
            store_out4(y, 1, col, v);
        }
    } else {
        for (int r = wave; r < rows; r += 4) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < split_k; ++s) {
                const float4 q = *reinterpret_cast<const float4*>(partials +
                    ((static_cast<long long>(bi) * split_k + s) * rows + r) * 128 + 4 * lane);
                v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
            store_out4(y, 1, static_cast<long long>(r) * Np + col, v);
        }
    }
}
typedef float w10_f4v __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void w10_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ float4 w10_nt_f4(const float* p) {
    const w10_f4v v = __builtin_nontemporal_load(reinterpret_cast<const w10_f4v*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint32_t w10_f2k(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__device__ __forceinline__ float w10_k2f(uint32_t key) {
    return __uint_as_float((key & 0x80000000u) ? (key ^ 0x80000000u) : ~key);
}
// 0-bpermute Wave32 exclusive prefix scan using row_shr DPP + permlanex16.
__device__ __forceinline__ uint32_t w10_wave_excl_scan(uint32_t v, int lane) {
    uint32_t x = v;
    x += __builtin_amdgcn_update_dpp(0u, x, 0x111, 0xf, 0xf, true); x += __builtin_amdgcn_update_dpp(0u, x, 0x112, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x114, 0xf, 0xf, true); x += __builtin_amdgcn_update_dpp(0u, x, 0x118, 0xf, 0xf, true);
    const uint32_t hi15 = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(static_cast<int>(x), static_cast<int>(x), 0xffffffffu, 0xffffffffu, false, false));
    if (lane >= 16) x += hi15;
    return x - v;
}
// Wave32 ballot-coalesced histogram update (collapses top-2 shared buckets/wave -> 1 atomic each, 0 ds_bpermute).
__device__ __forceinline__ void w10_hist_add_wave(uint32_t* h, uint32_t b, int lane) {
    const uint32_t b0 = __builtin_amdgcn_readfirstlane(b);
    const uint32_t m0 = static_cast<uint32_t>(__ballot(b == b0));
    if (lane == __builtin_ctz(m0)) atomicAdd(&h[b0], static_cast<uint32_t>(__popc(m0)));
    if (b != b0) {
        const uint32_t b1 = __builtin_amdgcn_readfirstlane(b);
        const uint32_t m1 = static_cast<uint32_t>(__ballot(b == b1));
        if (lane == __builtin_ctz(m1)) atomicAdd(&h[b1], static_cast<uint32_t>(__popc(m1)));
        if (b != b1) atomicAdd(&h[b], 1u);
    }
}
// Wave 40B radix select: ballot-coalesced hist + parallel 256T DPP prefix scan + exact-boundary early exit.
template <int CNT>
__device__ __forceinline__ void w10_radix4_fast(
    const uint32_t (&keys)[CNT], const int32_t (&ids)[CNT], int k, uint32_t* h0, uint32_t* h1,
    uint32_t& out_pref, int& out_shift, uint32_t& out_need) {
    __shared__ uint32_t s_bc[3], s_wt[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    h0[tid] = 0; h1[tid] = 0;
    w10_lds_barrier();
    uint32_t pref = 0, rem = static_cast<uint32_t>(k);
    int final_shift = 0;
    for (int pass = 0; pass < 4; ++pass) {
        uint32_t* h = (pass & 1) ? h1 : h0;
        const int shift = 24 - 8 * pass;
#pragma unroll
        for (int j = 0; j < CNT; ++j) {
            if (ids[j] != 0x7fffffff) {
                const uint32_t key = keys[j];
                if (pass == 0 || (key >> (shift + 8)) == pref) w10_hist_add_wave(h, (key >> shift) & 255u, lane);
            }
        }
        w10_lds_barrier();
        // Parallel 256-bucket descending prefix scan (replaces 256-iter tid==0 serial loop).
        const uint32_t c = h[255 - tid], w_excl = w10_wave_excl_scan(c, lane);
        if (lane == 31) s_wt[warp] = w_excl + c;
        if (tid == 0) { s_bc[0] = 0; s_bc[1] = 0; s_bc[2] = 0; }
        w10_lds_barrier();
        uint32_t base_w = 0;
        for (int w = 0; w < warp; ++w) base_w += s_wt[w];
        const uint32_t excl = base_w + w_excl;
        if (excl < rem && excl + c >= rem) {
            s_bc[0] = static_cast<uint32_t>(255 - tid); s_bc[1] = excl; s_bc[2] = c;
        }
        w10_lds_barrier();
        pref = (pref << 8) | s_bc[0];
        rem -= s_bc[1];
        h[tid] = 0;
        final_shift = shift;
        if (s_bc[2] == rem) break;
    }
    out_pref = pref; out_shift = final_shift; out_need = rem;
}
template <int CNT, bool MAP_NEG1>
__device__ __forceinline__ void w10_scatter_topk(
    const uint32_t (&keys)[CNT], const int32_t (&ids)[CNT], int k, uint32_t pref, int shift, uint32_t need,
    int32_t idx_offset, float* out_v, int32_t* out_i, uint32_t* sh_above, uint32_t* sh_eq) {
    const uint32_t base = static_cast<uint32_t>(k) - need;
#pragma unroll
    for (int j = 0; j < CNT; ++j) {
        if (ids[j] != 0x7fffffff) {
            const uint32_t key = keys[j], tk = key >> shift;
            const int32_t id = MAP_NEG1 ? ids[j] : (ids[j] + idx_offset);
            if (tk > pref) {
                const uint32_t slot = atomicAdd(sh_above, 1u);
                if (slot < base) { out_v[slot] = w10_k2f(key); out_i[slot] = id; }
            } else if (tk == pref) {
                const uint32_t slot = atomicAdd(sh_eq, 1u);
                if (slot < need) { out_v[base + slot] = w10_k2f(key); out_i[base + slot] = id; }
            }
        }
    }
}
}  // namespace

extern "C" {
__global__ void __launch_bounds__(512) tf_ml5_w10_p2p_ar_wres(
    uint16_t* __restrict__ buf, uint16_t* __restrict__ remote_buf, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    if (rows <= 0 || rows > 5 || dim <= 0 || (dim & 7) != 0 || dim > (rows <= 4 ? 4096 : 3072) ||
        nres <= 0 || nres > 8) return;
    const int tid = threadIdx.x;
    w10_p2p_copy(remote_buf, buf, static_cast<int64_t>(rows) * dim, tid);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) w10_p2p_barrier(remote_flag, local_flag, local_seq);
    __syncthreads();
    w10_wres_body(buf, local_in, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                  rows, nres, dim, max_forget, eps);
}
__global__ void __launch_bounds__(512) tf_ml5_w10_p2p_ar_pair_wres(
    uint16_t* __restrict__ buf_a, int32_t rows, int32_t dim, uint16_t* __restrict__ buf_b, int32_t n_b,
    uint16_t* __restrict__ remote_buf, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t nres, float max_forget, float eps) {
    if (rows <= 0 || rows > 5 || dim <= 0 || (dim & 7) != 0 || dim > (rows <= 4 ? 4096 : 3072) ||
        nres <= 0 || nres > 8 || n_b < 0) return;
    const int tid = threadIdx.x;
    const int64_t na = static_cast<int64_t>(rows) * dim, ob = (na + 7) & ~7LL;
    w10_p2p_copy(remote_buf, buf_a, na, tid);
    w10_p2p_copy(remote_buf + ob, buf_b, n_b, tid);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) w10_p2p_barrier(remote_flag, local_flag, local_seq);
    __syncthreads();
    w10_sum_inplace(buf_b, local_in + ob, n_b, tid);
    w10_wres_body(buf_a, local_in, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                  rows, nres, dim, max_forget, eps);
}
__global__ void __launch_bounds__(256) tf_ml5_w10_p2p_ar_bf16(
    uint16_t* __restrict__ buf, uint16_t* __restrict__ remote_buf, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    int64_t n) {
    const int tid = threadIdx.x;
    w10_p2p_copy(remote_buf, buf, n, tid);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) w10_p2p_barrier(remote_flag, local_flag, local_seq);
    __syncthreads();
    w10_sum_inplace(buf, local_in, n, tid);
}
__global__ void __launch_bounds__(256) tf_ml5_w10_p2p_ar_bf16_pair(
    uint16_t* __restrict__ buf_a, int64_t n_a, uint16_t* __restrict__ buf_b, int64_t n_b,
    uint16_t* __restrict__ remote_buf, const uint16_t* __restrict__ local_in,
    uint32_t* __restrict__ remote_flag, const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq) {
    const int tid = threadIdx.x;
    const int64_t ob = (n_a + 7) & ~7LL;
    w10_p2p_copy(remote_buf, buf_a, n_a, tid);
    w10_p2p_copy(remote_buf + ob, buf_b, n_b, tid);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    if (tid == 0) w10_p2p_barrier(remote_flag, local_flag, local_seq);
    __syncthreads();
    w10_sum_inplace(buf_a, local_in, n_a, tid);
    w10_sum_inplace(buf_b, local_in + ob, n_b, tid);
}
__global__ void __launch_bounds__(128) tf_ml5_w10_dense_multi4_r1_sk(
    const __half* __restrict__ xh0, const uint32_t* __restrict__ T0, const __half* __restrict__ svh0,
    void* __restrict__ y0, const __half* __restrict__ xh1, const uint32_t* __restrict__ T1,
    const __half* __restrict__ svh1, void* __restrict__ y1, const __half* __restrict__ xh2,
    const uint32_t* __restrict__ T2, const __half* __restrict__ svh2, void* __restrict__ y2,
    const __half* __restrict__ xh3, const uint32_t* __restrict__ T3, const __half* __restrict__ svh3,
    void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    __shared__ __align__(16) uint32_t sh_stage[4][8 * 48];
    __shared__ uint32_t s_prev;
    w10_multi4_body<false>(xh0, T0, svh0, y0, xh1, T1, svh1, y1, xh2, T2, svh2, y2, xh3, T3, svh3, y3,
                           partials, done_cnt, nb0, nb1, nb2, nb3, rows, K, split_k, &sh_stage[0][0], nullptr, &s_prev);
}
__global__ void __launch_bounds__(128) tf_ml5_w10_dense_multi4_r4_sk(
    const __half* __restrict__ xh0, const uint32_t* __restrict__ T0, const __half* __restrict__ svh0,
    void* __restrict__ y0, const __half* __restrict__ xh1, const uint32_t* __restrict__ T1,
    const __half* __restrict__ svh1, void* __restrict__ y1, const __half* __restrict__ xh2,
    const uint32_t* __restrict__ T2, const __half* __restrict__ svh2, void* __restrict__ y2,
    const __half* __restrict__ xh3, const uint32_t* __restrict__ T3, const __half* __restrict__ svh3,
    void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    __shared__ __align__(16) uint32_t sh_stage[4][8 * 48];
    __shared__ __align__(16) uint4 sh_x[4][32];
    __shared__ uint32_t s_prev;
    w10_multi4_body<true>(xh0, T0, svh0, y0, xh1, T1, svh1, y1, xh2, T2, svh2, y2, xh3, T3, svh3, y3,
                          partials, done_cnt, nb0, nb1, nb2, nb3, rows, K, split_k,
                          &sh_stage[0][0], &sh_x[0][0], &s_prev);
}
__global__ void __launch_bounds__(256) tf_ml5_w10_topk64_stage1(
    const float* __restrict__ logits, float* __restrict__ pvals, int32_t* __restrict__ pids,
    int32_t rows, int32_t vocab_size, int32_t idx_offset, int32_t n_blocks, int32_t k) {
    if (k <= 0 || k > 64) return;
    const int b = blockIdx.x, row = blockIdx.y;
    if (row >= rows || b >= n_blocks) return;
    const int tid = threadIdx.x;
    const int32_t chunk = (vocab_size + n_blocks - 1) / n_blocks;
    const int32_t start = b * chunk, end = min(start + chunk, vocab_size), n = end - start;
    const float* rlog = logits + static_cast<int64_t>(row) * vocab_size;
    const int64_t outbase = (static_cast<int64_t>(row) * n_blocks + b) * k;
    if (n <= k) {
        for (int i = tid; i < k; i += 256) {
            if (i < n) { pvals[outbase + i] = rlog[start + i]; pids[outbase + i] = start + i + idx_offset; }
            else { pvals[outbase + i] = kNegMaxW10; pids[outbase + i] = 0x7fffffff; }
        }
        return;
    }
    __shared__ uint32_t h0[256], h1[256], sh_above, sh_eq;
    if (tid == 0) { sh_above = 0; sh_eq = 0; }
    uint32_t pref, need; int shift;
    if (n <= 1024) {
        // Fast 4-element/thread path for TP2 V<=65536 (1 float4 NT load/thread, 4x fewer hist updates & scatter ops).
        uint32_t keys[4] = {0u, 0u, 0u, 0u};
        int32_t ids[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
        if ((start & 3) == 0 && (n & 3) == 0) {
            if (tid < (n >> 2)) {
                const int32_t bi = start + (tid << 2);
                const float4 f = w10_nt_f4(rlog + bi);
                keys[0] = w10_f2k(f.x); ids[0] = bi; keys[1] = w10_f2k(f.y); ids[1] = bi + 1;
                keys[2] = w10_f2k(f.z); ids[2] = bi + 2; keys[3] = w10_f2k(f.w); ids[3] = bi + 3;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int32_t i = tid + j * 256;
                if (i < n) { keys[j] = w10_f2k(rlog[start + i]); ids[j] = start + i; }
            }
        }
        w10_radix4_fast<4>(keys, ids, k, h0, h1, pref, shift, need);
        w10_scatter_topk<4, false>(keys, ids, k, pref, shift, need, idx_offset, pvals + outbase, pids + outbase, &sh_above, &sh_eq);
        return;
    }
    constexpr int CNT = 16;
    uint32_t keys[CNT]; int32_t ids[CNT];
    if ((start & 3) == 0 && (n & 3) == 0 && n <= 4096) {
        const int n4 = n >> 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v = tid + j * 256;
            if (v < n4) {
                const int32_t bi = start + (v << 2);
                const float4 f = w10_nt_f4(rlog + bi);
                keys[j * 4 + 0] = w10_f2k(f.x); ids[j * 4 + 0] = bi; keys[j * 4 + 1] = w10_f2k(f.y); ids[j * 4 + 1] = bi + 1;
                keys[j * 4 + 2] = w10_f2k(f.z); ids[j * 4 + 2] = bi + 2; keys[j * 4 + 3] = w10_f2k(f.w); ids[j * 4 + 3] = bi + 3;
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) { keys[j * 4 + q] = 0u; ids[j * 4 + q] = 0x7fffffff; }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < CNT; ++j) {
            const int32_t i = tid + j * 256;
            if (i < n) { keys[j] = w10_f2k(rlog[start + i]); ids[j] = start + i; }
            else { keys[j] = 0u; ids[j] = 0x7fffffff; }
        }
    }
    w10_radix4_fast<CNT>(keys, ids, k, h0, h1, pref, shift, need);
    w10_scatter_topk<CNT, false>(keys, ids, k, pref, shift, need, idx_offset, pvals + outbase, pids + outbase, &sh_above, &sh_eq);
}
__global__ void __launch_bounds__(256) tf_ml5_w10_topk64_stage2(
    const float* __restrict__ pvals, const int32_t* __restrict__ pids, float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids, int32_t rows, int32_t n_blocks, int32_t k) {
    if (k <= 0 || k > 64 || n_blocks <= 0) return;
    const int row = blockIdx.y;
    if (row >= rows) return;
    const int tid = threadIdx.x, N = n_blocks * k;
    const int64_t inbase = static_cast<int64_t>(row) * N, obase = static_cast<int64_t>(row) * k;
    constexpr int CNT = 16;
    uint32_t keys[CNT]; int32_t ids[CNT];
    if ((N & 3) == 0 && (inbase & 3) == 0 && N <= 4096) {
        const float4* pv4 = reinterpret_cast<const float4*>(pvals + inbase);
        const int4* pi4 = reinterpret_cast<const int4*>(pids + inbase);
        const int n4 = N >> 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v = tid + j * 256;
            if (v < n4) {
                const float4 fv = pv4[v]; const int4 iv = pi4[v];
                keys[j * 4 + 0] = w10_f2k(fv.x); ids[j * 4 + 0] = iv.x; keys[j * 4 + 1] = w10_f2k(fv.y); ids[j * 4 + 1] = iv.y;
                keys[j * 4 + 2] = w10_f2k(fv.z); ids[j * 4 + 2] = iv.z; keys[j * 4 + 3] = w10_f2k(fv.w); ids[j * 4 + 3] = iv.w;
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) { keys[j * 4 + q] = 0u; ids[j * 4 + q] = 0x7fffffff; }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < CNT; ++j) {
            const int idx = tid + j * 256;
            if (idx < N) { keys[j] = w10_f2k(pvals[inbase + idx]); ids[j] = pids[inbase + idx]; }
            else { keys[j] = 0u; ids[j] = 0x7fffffff; }
        }
    }
    __shared__ uint32_t h0[256], h1[256], sh_above, sh_eq;
    if (tid == 0) { sh_above = 0; sh_eq = 0; }
    uint32_t pref, need; int shift;
    w10_radix4_fast<CNT>(keys, ids, k, h0, h1, pref, shift, need);
    w10_scatter_topk<CNT, true>(keys, ids, k, pref, shift, need, 0, out_vals + obase, out_ids + obase, &sh_above, &sh_eq);
}
}  // extern "C"
