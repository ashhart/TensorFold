// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 9 decode HIP kernels.
#include "exl3_mul24_common.hpp"

namespace { using ml5_mul24::kMul24Scale; typedef __bf16 w9_bf2 __attribute__((ext_vector_type(2)));
typedef uint32_t w9_u32x4 __attribute__((ext_vector_type(4))); constexpr float kNegMaxW9 = -3.4028234663852886e38f;

__device__ __forceinline__ uint4 w9_nt_u4(const void* p) {
    const w9_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w9_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ float w9_dot2(uint32_t w, uint32_t x, float a) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(w9_bf2, w), __builtin_bit_cast(w9_bf2, x), a, false); }
__device__ __forceinline__ float w9_dot8(uint4 w, uint4 x, float a) {
    a = w9_dot2(w.x, x.x, a); a = w9_dot2(w.y, x.y, a); a = w9_dot2(w.z, x.z, a); return w9_dot2(w.w, x.w, a); }
__device__ __forceinline__ float w9_best(float v, int32_t i, int32_t& oi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(v, off); const int32_t oi2 = __shfl_xor(i, off);
        if (ov > v || (ov == v && oi2 < i)) { v = ov; i = oi2; } } oi = i; return v; }
__device__ __forceinline__ uint64_t w9_add4(uint64_t a, uint64_t b) {
    const uint32_t l0 = f32_to_bf16_rn(bf16_to_f32(a & 0xffffu) + bf16_to_f32(b & 0xffffu));
    const uint32_t l1 = f32_to_bf16_rn(bf16_to_f32((a >> 16) & 0xffffu) + bf16_to_f32((b >> 16) & 0xffffu));
    const uint32_t l2 = f32_to_bf16_rn(bf16_to_f32((a >> 32) & 0xffffu) + bf16_to_f32((b >> 32) & 0xffffu));
    const uint32_t l3 = f32_to_bf16_rn(bf16_to_f32(a >> 48) + bf16_to_f32(b >> 48));
    return static_cast<uint64_t>(l0 | (l1 << 16)) | (static_cast<uint64_t>(l2 | (l3 << 16)) << 32); }
__device__ __forceinline__ void w9_shm_barrier(uint32_t* my, const uint32_t* peer) {
    const uint32_t next = __hip_atomic_load(my, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) + 1u;
    __hip_atomic_store(my, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (static_cast<int32_t>(__hip_atomic_load(peer, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) - next) < 0) {}
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ void w9_shm_copy(uint16_t* dst, const uint16_t* src, int64_t n, int tid) {
    const int64_t n8 = n >> 3; const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint64_t* d64 = reinterpret_cast<uint64_t*>(dst); for (int64_t i = tid; i < n8; i += 512) { const uint4 v = s4[i];
        __hip_atomic_store(d64 + 2 * i, static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(d64 + 2 * i + 1, static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
    for (int64_t i = (n8 << 3) + tid; i < n; i += 512)
        __hip_atomic_store(dst + i, src[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ uint64_t w9_ld64(const uint64_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ void w9_wres_body(
    const uint16_t* __restrict__ buf, const uint16_t* __restrict__ shm_peer, float* __restrict__ streams,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int rows, int nres, int dim, float max_forget, float eps) { __shared__ float s_ww[8], s_ret[8], s_rf[8], wred[16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && norm_out != nullptr); if (tid < nres) {
        s_ww[tid] = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[tid]));
        s_ret[tid] = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[tid]));
        if (do_read) s_rf[tid] = sigmoid_f32(bf16_to_f32(read_logit[tid])); } __syncthreads();
    const int r = (warp * rows) >> 4; const int w0 = (16 * r + rows - 1) / rows, w1 = (16 * (r + 1) + rows - 1) / rows;
    const int trow = (warp - w0) * 32 + lane, ntrow = (w1 - w0) * 32, nch = dim >> 2;
    const int64_t roff = static_cast<int64_t>(r) * dim, sbase = static_cast<int64_t>(r) * nres * dim;
    const uint2* own2 = reinterpret_cast<const uint2*>(buf + roff);
    const uint64_t* peer64 = reinterpret_cast<const uint64_t*>(shm_peer + roff);
    uint16_t* dst = do_read ? (norm_out + roff) : nullptr;
    float sum_sq = 0.0f; for (int ch = trow; ch < nch; ch += ntrow) { const uint2 v = own2[ch];
        const uint64_t a = w9_add4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32),
                                   w9_ld64(peer64 + ch)); float u[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = bf16_to_f32(static_cast<uint16_t>(a >> (16 * j))); const int c0 = ch << 2;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; for (int s = 0; s < nres; ++s) {
            const float rw = s_ret[s], ww = s_ww[s];
            float4* p4 = reinterpret_cast<float4*>(streams + sbase + static_cast<int64_t>(s) * dim + c0);
            float4 x = *p4; x.x = x.x * rw + u[0] * ww; x.y = x.y * rw + u[1] * ww;
            x.z = x.z * rw + u[2] * ww; x.w = x.w * rw + u[3] * ww; *p4 = x; if (do_read) { const float rf = s_rf[s];
                acc[0] += rf * x.x; acc[1] += rf * x.y; acc[2] += rf * x.z; acc[3] += rf * x.w; } } if (do_read) {
            uint32_t b[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { const float m = bf16r(acc[j]); b[j] = f32_to_bf16_rn(m); sum_sq += m * m; }
            *reinterpret_cast<uint2*>(dst + c0) = make_uint2(b[0] | (b[1] << 16), b[2] | (b[3] << 16)); } }
    if (!do_read) return; sum_sq = wave_reduce_sum(sum_sq); if (lane == 0) wred[warp] = sum_sq; __syncthreads();
    float tot = 0.0f; for (int w = w0; w < w1; ++w) tot += wred[w];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps); for (int ch = trow; ch < nch; ch += ntrow) {
        const int c0 = ch << 2; const uint2 raw = *reinterpret_cast<const uint2*>(dst + c0);
        const uint2 nw = *reinterpret_cast<const uint2*>(norm_w + c0);
        const uint32_t b0 = f32_to_bf16_rn(bf16_to_f32(raw.x & 0xffffu) * inv * bf16_to_f32(nw.x & 0xffffu));
        const uint32_t b1 = f32_to_bf16_rn(bf16_to_f32(raw.x >> 16) * inv * bf16_to_f32(nw.x >> 16));
        const uint32_t b2 = f32_to_bf16_rn(bf16_to_f32(raw.y & 0xffffu) * inv * bf16_to_f32(nw.y & 0xffffu));
        const uint32_t b3 = f32_to_bf16_rn(bf16_to_f32(raw.y >> 16) * inv * bf16_to_f32(nw.y >> 16));
        *reinterpret_cast<uint2*>(dst + c0) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16)); } } template <int RM>
__device__ __forceinline__ void w9_dense_waves(
    const __half* xh, const uint32_t* tiles, long long stride_k, int kt0, int ktn, int K, int wave, int lane,
    uint32_t* st, float* red) { constexpr int K2 = 12, TW = 48; const int h = lane >> 4;
    const ml5_mul24::Mul24Win<K2> win(lane); for (int t = 0; t < 8; ++t) { float s[RM];
#pragma unroll
        for (int r = 0; r < RM; ++r) s[r] = 0.0f; for (int j = 0; j < ktn; ++j) {
            const uint32_t* p = tiles + static_cast<long long>(kt0 + j) * stride_k + t * TW;
            st[lane] = __builtin_nontemporal_load(gl(p) + lane);
            if (lane < 16) st[32 + lane] = __builtin_nontemporal_load(gl(p) + 32 + lane); lds_fence(); uint4 xv[RM];
#pragma unroll
            for (int r = 0; r < RM; ++r)
                xv[r] = *gl(reinterpret_cast<const uint4*>(xh + static_cast<size_t>(r) * K + (kt0 + j) * 16 + 8 * h));
            uint32_t own[4]; ml5_mul24::decode_own_x4<K2>(st, win, own);
#pragma unroll
            for (int r = 0; r < RM; ++r) { float a = dot2(own[0], xv[r].x, s[r]); a = dot2(own[1], xv[r].y, a);
                a = dot2(own[2], xv[r].z, a); s[r] = dot2(own[3], xv[r].w, a); } __builtin_amdgcn_wave_barrier(); }
#pragma unroll
        for (int r = 0; r < RM; ++r) { const float tot = s[r] + partner(s[r]);
            if (lane < 16) red[(wave * RM + r) * 128 + t * 16 + lane] = tot; } } }
__device__ __forceinline__ void w9_sum_waves(const float* red, int RM, int r, int lane, float (&v)[4]) {
    const int c4 = 4 * lane; const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + c4);
    v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
#pragma unroll
    for (int w = 1; w < 4; ++w) { const float4 q = *reinterpret_cast<const float4*>(red + (w * RM + r) * 128 + c4);
        v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w; } }
__device__ __forceinline__ void w9_out_row(float (&v)[4], const __half* svh, void* y, int kind,
                                           long long off, int col, int lane) { fwht128(v, lane);
    const float sc = kMul24Scale * kHadScale * 0.25f;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= sc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
    store_out4(y, kind, off, v); } template <int RM> __device__ __forceinline__ void w9_dense_r4_impl(
    const __half* xh, const uint32_t* T, int64_t stride_k, int64_t stride_nb, const __half* svh,
    void* y, float* partial_f32, int y_dtype, int N, int K, int split_k, float* red, uint32_t* stage) {
    const int nb = blockIdx.x, ks = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nkt = K >> 4;
    const int b0 = (nkt * ks) / split_k, b1 = (nkt * (ks + 1)) / split_k, bn = b1 - b0;
    const int kt0 = b0 + (bn * wave) / 4, ktn = b0 + (bn * (wave + 1)) / 4 - kt0;
    const uint32_t* tiles = T + static_cast<long long>(nb) * stride_nb;
    w9_dense_waves<RM>(xh, tiles, stride_k, kt0, ktn, K, wave, lane, stage + wave * 48, red); __syncthreads();
    if (wave < RM) { const int r = wave, col = nb * 128 + 4 * lane; float v[4]; w9_sum_waves(red, RM, r, lane, v);
        if (split_k == 1) w9_out_row(v, svh, y, y_dtype, static_cast<long long>(r) * N + col, col, lane);
        else w9_out_row(v, svh, partial_f32, 2,
                        (static_cast<long long>(r) * split_k + ks) * N + col, col, lane); } }
template <int RM>
__device__ __forceinline__ void w9_multi4_impl( const __half* xh0, const uint32_t* T0, const __half* svh0, void* y0,
    const __half* xh1, const uint32_t* T1, const __half* svh1, void* y1,
    const __half* xh2, const uint32_t* T2, const __half* svh2, void* y2,
    const __half* xh3, const uint32_t* T3, const __half* svh3, void* y3,
    float* partials, uint32_t* done_cnt, int nb0, int nb1, int nb2, int nb3, int K, int split_k,
    uint32_t* stage, float* red, uint32_t* s_prev) {
    const int bi = blockIdx.x, ks = blockIdx.y, total = nb0 + nb1 + nb2 + nb3; if (bi >= total) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nkt = K >> 4;
    const __half *xh, *svh; const uint32_t* T; void* y; int nb, nbp;
    if (bi < nb0) { xh = xh0; T = T0; svh = svh0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; xh = xh1; T = T1; svh = svh1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { nb = bi - nb0 - nb1; xh = xh2; T = T2; svh = svh2; y = y2; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; xh = xh3; T = T3; svh = svh3; y = y3; nbp = nb3; } const int Np = nbp * 128;
    const long long stride_k = static_cast<long long>(nbp) * 384;
    const int b0 = (nkt * ks) / split_k, b1 = (nkt * (ks + 1)) / split_k, bn = b1 - b0;
    const int kt0 = b0 + (bn * wave) / 4, ktn = b0 + (bn * (wave + 1)) / 4 - kt0;
    const uint32_t* tiles = T + static_cast<long long>(nb) * 384;
    w9_dense_waves<RM>(xh, tiles, stride_k, kt0, ktn, K, wave, lane, stage + wave * 48, red); __syncthreads();
    const int col = nb * 128 + 4 * lane; if (split_k == 1) { if (wave < RM) {
            const int r = wave; float v[4]; w9_sum_waves(red, RM, r, lane, v);
            w9_out_row(v, svh, y, 1, static_cast<long long>(r) * Np + col, col, lane); } return; } if (wave < RM) {
        const int r = wave; float v[4]; w9_sum_waves(red, RM, r, lane, v); *reinterpret_cast<f32x4*>(partials +
            ((static_cast<long long>(bi) * split_k + ks) * RM + r) * 128 + 4 * lane) = f32x4{v[0], v[1], v[2], v[3]}; }
    __threadfence(); __syncthreads(); if (threadIdx.x == 0)
        *s_prev = __hip_atomic_fetch_add(&done_cnt[bi], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads(); if (*s_prev != static_cast<uint32_t>(split_k - 1)) return; if (threadIdx.x == 0)
        __hip_atomic_store(&done_cnt[bi], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT); if (wave < RM) {
        const int r = wave; float v[4] = {0.0f, 0.0f, 0.0f, 0.0f}; for (int s = 0; s < split_k; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(partials +
                ((static_cast<long long>(bi) * split_k + s) * RM + r) * 128 + 4 * lane);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w; }
        w9_out_row(v, svh, y, 1, static_cast<long long>(r) * Np + col, col, lane); } } template <int K2>
__device__ __forceinline__ void w9_w12_compute(
    const __half* xbase, const uint32_t* tbase, long long stride_k, int nsteps, int lane,
    uint32_t* st, float* red, float (&v)[4]) { constexpr int TW = 4 * K2; const int h = lane >> 4;
    const ml5_mul24::Mul24Win<K2> win(lane); float s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = 0.0f; if (nsteps > 0) { uint32_t pf[K2]; uint4 xa;
#pragma unroll
        for (int i = 0; i < K2; ++i) pf[i] = __builtin_nontemporal_load(gl(tbase) + i * 32 + lane);
        xa = *gl(reinterpret_cast<const uint4*>(xbase + 8 * h)); for (int j = 0; j < nsteps; ++j) {
#pragma unroll
            for (int i = 0; i < K2; ++i) st[i * 32 + lane] = pf[i]; const uint4 x = xa; if (j + 1 < nsteps) {
                const uint32_t* p0 = tbase + static_cast<long long>(j + 1) * stride_k;
#pragma unroll
                for (int i = 0; i < K2; ++i) pf[i] = __builtin_nontemporal_load(gl(p0) + i * 32 + lane);
                xa = *gl(reinterpret_cast<const uint4*>(xbase + (j + 1) * 16 + 8 * h)); } lds_fence();
#pragma unroll
            for (int t = 0; t < 8; ++t) { uint32_t own[4]; ml5_mul24::decode_own_x4<K2>(st + t * TW, win, own);
                float a = dot2(own[0], x.x, s[t]); a = dot2(own[1], x.y, a);
                a = dot2(own[2], x.z, a); s[t] = dot2(own[3], x.w, a); } __builtin_amdgcn_wave_barrier(); } }
#pragma unroll
    for (int t = 0; t < 8; ++t) { const float tot = s[t] + partner(s[t]); if (lane < 16) red[t * 16 + lane] = tot; }
    lds_fence(); const int c4 = 4 * lane; v[0] = red[c4]; v[1] = red[c4 + 1]; v[2] = red[c4 + 2]; v[3] = red[c4 + 3];
    fwht128(v, lane); __builtin_amdgcn_wave_barrier(); } template <bool F32OUT>
__device__ __forceinline__ void w9_bf16_gemv_body(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ x, void* __restrict__ y,
    int32_t rows, int32_t N, int32_t K) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = static_cast<int>(blockIdx.x) * 4 + warp;
    if (n >= N) return; const int k8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K); if (rows == 1) {
        const uint4* x0 = reinterpret_cast<const uint4*>(x); float a0 = 0.0f;
        for (int i = lane; i < k8; i += 32) a0 = w9_dot8(w9_nt_u4(w_row + i), x0[i], a0);
        const float v = wave_reduce_sum(a0); if (lane == 0) { if constexpr (F32OUT) static_cast<float*>(y)[n] = v;
            else static_cast<uint16_t*>(y)[n] = f32_to_bf16_rn(v); } return; } if (rows == 4) {
        const uint4* x0 = reinterpret_cast<const uint4*>(x); const uint4* x1 = x0 + k8, *x2 = x1 + k8, *x3 = x2 + k8;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w9_nt_u4(w_row + i); a0 = w9_dot8(wv, x0[i], a0); a1 = w9_dot8(wv, x1[i], a1);
            a2 = w9_dot8(wv, x2[i], a2); a3 = w9_dot8(wv, x3[i], a3); }
        const float v0 = wave_reduce_sum(a0), v1 = wave_reduce_sum(a1);
        const float v2 = wave_reduce_sum(a2), v3 = wave_reduce_sum(a3); if (lane == 0) { const int64_t N64 = N;
            if constexpr (F32OUT) { float* yf = static_cast<float*>(y);
                yf[n] = v0; yf[N64 + n] = v1; yf[2 * N64 + n] = v2; yf[3 * N64 + n] = v3; } else {
                uint16_t* yb = static_cast<uint16_t*>(y); yb[n] = f32_to_bf16_rn(v0); yb[N64 + n] = f32_to_bf16_rn(v1);
                yb[2 * N64 + n] = f32_to_bf16_rn(v2); yb[3 * N64 + n] = f32_to_bf16_rn(v3); } } return; }
    for (int32_t r0 = 0; r0 < rows; r0 += 8) { const int nr = (rows - r0 < 8) ? (rows - r0) : 8; float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f; for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w9_nt_u4(w_row + i);
#pragma unroll
            for (int r = 0; r < 8; ++r) if (r < nr) {
                const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r0 + r) * K);
                acc[r] = w9_dot8(wv, xv[i], acc[r]); } }
#pragma unroll
        for (int r = 0; r < 8; ++r) if (r < nr) { const float v = wave_reduce_sum(acc[r]); if (lane == 0) {
                const int64_t oidx = static_cast<int64_t>(r0 + r) * N + n;
                if constexpr (F32OUT) static_cast<float*>(y)[oidx] = v;
                else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(v); } } } } template <bool BF16>
__device__ __forceinline__ void w9_reduce_body(
    const float* __restrict__ partials, void* __restrict__ out, int32_t rows, int32_t n_partials, int32_t dim) {
    const int dim4 = dim >> 2; const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * dim4; if (idx >= total) return;
    const int r = static_cast<int>(idx / dim4), c4 = static_cast<int>(idx - static_cast<int64_t>(r) * dim4);
    const float4* p4 = reinterpret_cast<const float4*>(partials) + static_cast<int64_t>(r) * n_partials * dim4 + c4;
    float4 acc = p4[0]; for (int p = 1; p < n_partials; ++p) { const float4 v = p4[static_cast<int64_t>(p) * dim4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; } if constexpr (BF16) {
        const uint32_t b0 = f32_to_bf16_rn(acc.x), b1 = f32_to_bf16_rn(acc.y);
        const uint32_t b2 = f32_to_bf16_rn(acc.z), b3 = f32_to_bf16_rn(acc.w);
        reinterpret_cast<uint2*>(out)[idx] = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
    } else reinterpret_cast<float4*>(out)[idx] = acc; }
}  // namespace

extern "C" { __global__ void __launch_bounds__(128) tf_ml5_w9_dense_r4_k12_sk(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* __restrict__ y, float* __restrict__ partial_f32, int32_t y_dtype,
    int32_t rows, int32_t N, int32_t K, int32_t split_k) { extern __shared__ __attribute__((aligned(16))) float red[];
    __shared__ __attribute__((aligned(16))) uint32_t stage[4][48];
#define W9_D4(RM_) w9_dense_r4_impl<RM_>(xh, T, stride_k, stride_nb, svh, y, partial_f32, y_dtype, N, K, \
    split_k, red, &stage[0][0])
    if (rows == 1) W9_D4(1); else if (rows == 2) W9_D4(2); else if (rows == 3) W9_D4(3); else W9_D4(4);
#undef W9_D4
} __global__ void __launch_bounds__(128) tf_ml5_w9_dense_multi4_r4_k12_sk(
    const __half* __restrict__ xh0, const uint32_t* __restrict__ T0, const __half* __restrict__ svh0,
    void* __restrict__ y0, const __half* __restrict__ xh1, const uint32_t* __restrict__ T1,
    const __half* __restrict__ svh1, void* __restrict__ y1, const __half* __restrict__ xh2,
    const uint32_t* __restrict__ T2, const __half* __restrict__ svh2, void* __restrict__ y2,
    const __half* __restrict__ xh3, const uint32_t* __restrict__ T3, const __half* __restrict__ svh3,
    void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    __shared__ __attribute__((aligned(16))) uint32_t stage[4][48];
    __shared__ __attribute__((aligned(16))) float red[4 * 4 * 128]; __shared__ uint32_t s_prev;
#define W9_M4(RM_) w9_multi4_impl<RM_>(xh0, T0, svh0, y0, xh1, T1, svh1, y1, xh2, T2, svh2, y2, xh3, T3, svh3, y3, \
        partials, done_cnt, nb0, nb1, nb2, nb3, K, split_k, &stage[0][0], red, &s_prev)
    if (rows == 1) W9_M4(1); else if (rows == 2) W9_M4(2); else if (rows == 3) W9_M4(3); else W9_M4(4);
#undef W9_M4
} __global__ void __launch_bounds__(256, 2) tf_ml5_w9_dense_m16_i8_wmma_k12_sk(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb, const __half* __restrict__ svh,
    void* __restrict__ y, float* __restrict__ partial_f32, int32_t y_dtype,
    int32_t rows, int32_t N, int32_t K, int32_t split_k) { constexpr int K2 = 12, TW = 48;
    const int nb = blockIdx.x, ks = blockIdx.y, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15, nkt = K >> 4, kt0 = (nkt * ks) / split_k, kt1 = (nkt * (ks + 1)) / split_k;
    __shared__ __align__(16) union { struct { uint32_t tw[2][8][TW]; int8_t a[2][16 * 24]; } main; float epi[16 * 128];
    } smem; const uint32_t* Tb = T + static_cast<long long>(nb) * stride_nb; const ml5_mul24::Mul24Win<K2> win(lane);
    const int load_r = tid >> 1, load_kh = tid & 1; const int8_t* xrow_ld = (tid < 32 && load_r < rows)
        ? (xq + static_cast<size_t>(load_r) * K + kt0 * 16 + 8 * load_kh) : nullptr;
    i32x8 acc = i32x8{0, 0, 0, 0, 0, 0, 0, 0}; if (kt0 < kt1) { if (lane < 12) {
            const uint32_t* tp = Tb + static_cast<long long>(kt0) * stride_k + static_cast<long long>(wave) * TW;
            reinterpret_cast<uint4*>(smem.main.tw[0][wave])[lane] = w9_nt_u4(tp + lane * 4); } if (tid < 32)
            *reinterpret_cast<uint2*>(smem.main.a[0] + load_r * 24 + 8 * load_kh) =
                xrow_ld ? *reinterpret_cast<const uint2*>(xrow_ld) : make_uint2(0u, 0u); __syncthreads(); }
    for (int kt = kt0; kt < kt1; ++kt) { const int cur = (kt - kt0) & 1, nxt = cur ^ 1; if (kt + 1 < kt1) {
            if (lane < 12) {
                const uint32_t* tp = Tb + static_cast<long long>(kt + 1) * stride_k + static_cast<long long>(wave) * TW;
                reinterpret_cast<uint4*>(smem.main.tw[nxt][wave])[lane] = w9_nt_u4(tp + lane * 4); } if (tid < 32)
                *reinterpret_cast<uint2*>(smem.main.a[nxt] + load_r * 24 + 8 * load_kh) =
                    xrow_ld ? *reinterpret_cast<const uint2*>(xrow_ld + (kt - kt0 + 1) * 16) : make_uint2(0u, 0u); }
        const i32x2 b = ml5_mul24::mul24_tile_b_u8<K2>(smem.main.tw[cur][wave], win);
        const uint2 raw = *reinterpret_cast<const uint2*>(smem.main.a[cur] + mr * 24 + 8 * h);
        acc = wmma_i8(i32x2{static_cast<int>(raw.x), static_cast<int>(raw.y)}, b, acc); __syncthreads(); }
    const int col = wave * 16 + mr;
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) { const int row = 8 * h + rr; float val = 0.0f; if (row < rows) {
            val = kMul24Scale * x_scale[row] * static_cast<float>(acc[rr]);
            if (ks == 0) val = fmaf(ml5_mul24::kMul24Bias, x_sum[row], val); } smem.epi[row * 128 + col] = val; }
    __syncthreads(); for (int row = wave; row < rows; row += 8) { const int colb = nb * 128 + 4 * lane;
        float v[4] = {smem.epi[row * 128 + 4 * lane], smem.epi[row * 128 + 4 * lane + 1],
                      smem.epi[row * 128 + 4 * lane + 2], smem.epi[row * 128 + 4 * lane + 3]}; fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * kHadScale * ((svh != nullptr) ? __half2float(svh[colb + j]) : 1.0f);
        if (split_k == 1) store_out4(y, y_dtype, static_cast<long long>(row) * N + colb, v);
        else *reinterpret_cast<f32x4*>(partial_f32 +
            (static_cast<long long>(row) * split_k + ks) * N + colb) = f32x4{v[0], v[1], v[2], v[3]}; } }
__global__ void __launch_bounds__(128) tf_ml5_w9_moe_w1_rot_k6_nt(
    const __half* __restrict__ x_rot, const uint64_t* __restrict__ w1_trellis_ptrs,
    const __half* __restrict__ w1_svh, const __half* __restrict__ w2_suh,
    const int32_t* __restrict__ top_ids, __half* __restrict__ inter_rot_out,
    int32_t rows, int32_t topk, int32_t N_inter, int32_t K_latent, float clamp_scale, float inv_clamp_scale) {
    constexpr int K2 = 6, TW = 4 * K2; const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gw = static_cast<int>(blockIdx.x) * 4 + wave, item = gw >> 1, sub = gw & 1;
    const int nblk = N_inter >> 7, total_items = rows * topk * nblk;
    __shared__ __align__(16) uint32_t sh_stage[4][8 * TW]; __shared__ float sh_red[4][128];
    const bool valid = item < total_items; int p = 0, nb = 0, e = -1;
    if (valid) { p = item / nblk; nb = item - p * nblk; e = top_ids[p]; }
    const bool owned = valid && e >= 0 && w1_trellis_ptrs[e] != 0; if (owned) {
        const uint32_t* Tb = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]) +
            static_cast<long long>(nb * 8) * TW;
        const long long stride_k = static_cast<long long>(N_inter >> 4) * TW;
        const int nkt = K_latent >> 4, kt0 = (nkt * sub) / 2, ktn = (nkt * (sub + 1)) / 2 - kt0; float vd[4];
        w9_w12_compute<K2>(x_rot + static_cast<size_t>(p) * K_latent + kt0 * 16,
                           Tb + static_cast<long long>(kt0) * stride_k, stride_k, ktn, lane,
                           sh_stage[wave], sh_red[wave], vd); } __syncthreads(); if (!valid || sub != 0) return;
    const int col = nb * 128 + 4 * lane; const long long oidx = static_cast<long long>(p) * N_inter + col; if (!owned) {
        const __half zh = __float2half_rn(0.0f); inter_rot_out[oidx] = zh; inter_rot_out[oidx + 1] = zh;
        inter_rot_out[oidx + 2] = zh; inter_rot_out[oidx + 3] = zh; return; }
    const long long ecol = static_cast<long long>(e) * N_inter + col; const int b4 = 4 * lane; float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = sh_red[wave][b4 + j] + sh_red[wave + 1][b4 + j]; fwht128(v, lane); float rv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { const float sv = (w1_svh != nullptr) ? __half2float(w1_svh[ecol + j]) : 1.0f;
        const uint16_t bits = f32_to_bf16_rn(clamped_relu2(
            v[j] * kMul24Scale * 0.25f * kHadScale * sv, clamp_scale, inv_clamp_scale)); float xv = bf16_to_f32(bits);
        if (w2_suh != nullptr) xv *= __half2float(w2_suh[ecol + j]); rv[j] = xv; } fwht128(rv, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) inter_rot_out[oidx + j] = __float2half_rn(opaque(rv[j] * kHadScale)); }
__global__ void __launch_bounds__(128) tf_ml5_w9_moe_w2_fast_k7_nt(
    const __half* __restrict__ inter_rot, float* __restrict__ partial_f32,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const int32_t* __restrict__ top_ids, const float* __restrict__ top_weights,
    int32_t rows, int32_t topk, int32_t K_latent, int32_t N_inter, int32_t split_k) { constexpr int K2 = 7, TW = 4 * K2;
    const int wave = threadIdx.x >> 5; if (wave >= 4) return;
    const int lane = threadIdx.x & 31, gwave = static_cast<int>(blockIdx.x) * 4 + wave;
    const int total_waves = static_cast<int>(gridDim.x) * 4, kblk = K_latent >> 7;
    const int total = rows * topk * kblk * split_k; __shared__ __align__(16) uint32_t sh_stage[4][8 * TW];
    __shared__ float sh_red[4][128]; for (int item = gwave; item < total; item += total_waves) {
        const int ks = item % split_k, tmp = item / split_k, nb = tmp % kblk, p = tmp / kblk, e = top_ids[p];
        const long long out_off = static_cast<long long>(p * split_k + ks) * K_latent + nb * 128 + 4 * lane;
        if (e < 0 || w2_trellis_ptrs[e] == 0) {
            *reinterpret_cast<f32x4*>(partial_f32 + out_off) = f32x4{0.0f, 0.0f, 0.0f, 0.0f}; continue; }
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        const long long stride_k = static_cast<long long>(K_latent >> 4) * TW;
        const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
        const __half* inter_p = inter_rot + static_cast<long long>(p) * N_inter;
        const __half* svh_row = (w2_svh != nullptr) ? (w2_svh + static_cast<long long>(e) * K_latent) : nullptr;
        const float wt = top_weights[p];
        const int kb_begin = ((N_inter >> 7) * ks) / split_k, kb_end = ((N_inter >> 7) * (ks + 1)) / split_k;
        float v[4];
        w9_w12_compute<K2>(inter_p + kb_begin * 128, Tb + static_cast<long long>(kb_begin * 8) * stride_k, stride_k,
                           (kb_end - kb_begin) * 8, lane, sh_stage[wave], sh_red[wave], v);
        const int col = nb * 128 + 4 * lane; const float sc = kMul24Scale * kHadScale * 0.25f; float a4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float sv = (svh_row != nullptr) ? __half2float(svh_row[col + j]) : 1.0f;
            a4[j] = fmaf(wt, v[j] * sc * sv, 0.0f); }
        *reinterpret_cast<f32x4*>(partial_f32 + out_off) = f32x4{a4[0], a4[1], a4[2], a4[3]}; } }
__global__ void __launch_bounds__(128) tf_ml5_w9_bf16_gemv_nt(
    const uint16_t* W, const uint16_t* x, void* y, int32_t rows, int32_t N, int32_t K) {
    w9_bf16_gemv_body<false>(W, x, y, rows, N, K); }
__global__ void __launch_bounds__(128) tf_ml5_w9_bf16_gemv_nt_f32out(
    const uint16_t* W, const uint16_t* x, void* y, int32_t rows, int32_t N, int32_t K) {
    w9_bf16_gemv_body<true>(W, x, y, rows, N, K); } __global__ void __launch_bounds__(256) tf_ml5_w9_reduce_f32_to_bf16(
    const float* partials, uint16_t* out, int32_t rows, int32_t n_partials, int32_t dim) {
    w9_reduce_body<true>(partials, out, rows, n_partials, dim); }
__global__ void __launch_bounds__(256) tf_ml5_w9_reduce_f32_to_f32(
    const float* partials, float* out, int32_t rows, int32_t n_partials, int32_t dim) {
    w9_reduce_body<false>(partials, out, rows, n_partials, dim); }
__global__ void __launch_bounds__(512) tf_ml5_w9_shm_ar_wres(
    uint16_t* __restrict__ buf, uint16_t* __restrict__ shm_my, const uint16_t* __restrict__ shm_peer,
    uint32_t* __restrict__ flag_my, const uint32_t* __restrict__ flag_peer, float* __restrict__ streams,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    if (rows <= 0 || rows > 5 || dim <= 0 || (dim & 7) != 0 || dim > 4096 || nres <= 0 || nres > 8) return;
    const int tid = threadIdx.x; w9_shm_copy(shm_my, buf, static_cast<int64_t>(rows) * dim, tid);
    asm volatile("s_wait_storecnt 0" ::: "memory"); __syncthreads(); if (tid == 0) w9_shm_barrier(flag_my, flag_peer); __syncthreads();
    w9_wres_body(buf, shm_peer, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                 rows, nres, dim, max_forget, eps); } __global__ void __launch_bounds__(512) tf_ml5_w9_shm_ar_pair_wres(
    uint16_t* __restrict__ buf_a, int32_t rows, int32_t dim, uint16_t* __restrict__ buf_b, int32_t n_b,
    uint16_t* __restrict__ shm_my, const uint16_t* __restrict__ shm_peer, uint32_t* __restrict__ flag_my,
    const uint32_t* __restrict__ flag_peer, float* __restrict__ streams,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t nres, float max_forget, float eps) {
    if (rows <= 0 || rows > 5 || dim <= 0 || (dim & 7) != 0 || dim > 4096 || nres <= 0 || nres > 8 || n_b < 0) return;
    const int tid = threadIdx.x; const int64_t na = static_cast<int64_t>(rows) * dim, ob = (na + 7) & ~7LL;
    w9_shm_copy(shm_my, buf_a, na, tid); w9_shm_copy(shm_my + ob, buf_b, n_b, tid);
    asm volatile("s_wait_storecnt 0" ::: "memory"); __syncthreads(); if (tid == 0) w9_shm_barrier(flag_my, flag_peer); __syncthreads();
    const int64_t nb8 = static_cast<int64_t>(n_b) >> 3; const uint4* srcb = reinterpret_cast<const uint4*>(buf_b);
    uint4* dstb = reinterpret_cast<uint4*>(buf_b);
    const uint64_t* peerb = reinterpret_cast<const uint64_t*>(shm_peer + ob); for (int64_t i = tid; i < nb8; i += 512) {
        const uint4 v = srcb[i];
        const uint64_t a0 = w9_add4(static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32),
                                    w9_ld64(peerb + 2 * i));
        const uint64_t a1 = w9_add4(static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32),
                                    w9_ld64(peerb + 2 * i + 1));
        dstb[i] = make_uint4(static_cast<uint32_t>(a0), static_cast<uint32_t>(a0 >> 32),
                             static_cast<uint32_t>(a1), static_cast<uint32_t>(a1 >> 32)); }
    for (int64_t i = (nb8 << 3) + tid; i < n_b; i += 512) { const uint16_t a = buf_b[i];
        const uint16_t b = __hip_atomic_load(shm_peer + ob + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        buf_b[i] = f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b)); }
    w9_wres_body(buf_a, shm_peer, streams, write_logit, ret_logit, read_logit, norm_w, norm_out,
                 rows, nres, dim, max_forget, eps); }
__global__ void __launch_bounds__(256) tf_ml5_w9_topk_f32_fast_stage1(
    const float* __restrict__ logits, float* __restrict__ pvals, int32_t* __restrict__ pids,
    int32_t rows, int32_t vocab_size, int32_t idx_offset, int32_t n_blocks, int32_t k) { if (k <= 0 || k > 64) return;
    const int b = blockIdx.x, row = blockIdx.y; if (row >= rows || b >= n_blocks) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int32_t chunk = (vocab_size + n_blocks - 1) / n_blocks;
    const int32_t start = b * chunk, end = min(start + chunk, vocab_size), n = end - start;
    const float* rlog = logits + static_cast<int64_t>(row) * vocab_size;
    const int64_t outbase = (static_cast<int64_t>(row) * n_blocks + b) * k; if (n <= k) {
        for (int i = tid; i < k; i += 256) {
            if (i < n) { pvals[outbase + i] = rlog[start + i]; pids[outbase + i] = start + i + idx_offset; }
            else { pvals[outbase + i] = kNegMaxW9; pids[outbase + i] = 0x7fffffff; } } return; }
    __shared__ float sv[8]; __shared__ int32_t si[8]; if (n <= 2048) { float vals[8]; int32_t ids[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { const int32_t i = tid + j * 256;
            if (i < n) { vals[j] = rlog[start + i]; ids[j] = start + i; }
            else { vals[j] = kNegMaxW9; ids[j] = 0x7fffffff; } } for (int r = 0; r < k; ++r) {
            float bv = kNegMaxW9; int32_t bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 8; ++j) { const float v = vals[j];
                if (v > bv || (v == bv && ids[j] < bi)) { bv = v; bi = ids[j]; } }
            int32_t bi2; bv = w9_best(bv, bi, bi2); if (lane == 0) { sv[warp] = bv; si[warp] = bi2; } __syncthreads();
            float wv = sv[0]; int32_t wi = si[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) if (sv[w] > wv || (sv[w] == wv && si[w] < wi)) { wv = sv[w]; wi = si[w]; }
            if (tid == 0) { pvals[outbase + r] = wv; pids[outbase + r] = wi + idx_offset; }
#pragma unroll
            for (int j = 0; j < 8; ++j) if (ids[j] == wi) { vals[j] = kNegMaxW9; ids[j] = 0x7fffffff; } __syncthreads();
        } return; } __shared__ int32_t picked[64]; for (int r = 0; r < k; ++r) {
        float bv = kNegMaxW9; int32_t bi = 0x7fffffff; for (int32_t i = start + tid; i < end; i += 256) {
            const float v = rlog[i]; if (v > bv || (v == bv && i < bi)) { bool skip = false;
                for (int q = 0; q < r; ++q) skip = skip || (picked[q] == i); if (!skip) { bv = v; bi = i; } } }
        int32_t bi2; bv = w9_best(bv, bi, bi2); if (lane == 0) { sv[warp] = bv; si[warp] = bi2; } __syncthreads();
        float wv = sv[0]; int32_t wi = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) if (sv[w] > wv || (sv[w] == wv && si[w] < wi)) { wv = sv[w]; wi = si[w]; }
        if (tid == 0) { pvals[outbase + r] = wv; pids[outbase + r] = wi + idx_offset; picked[r] = wi; } __syncthreads();
    } } __global__ void __launch_bounds__(256) tf_ml5_w9_topk_f32_fast_stage2(
    const float* __restrict__ pvals, const int32_t* __restrict__ pids, float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids, int32_t rows, int32_t n_blocks, int32_t k) {
    if (k <= 0 || k > 64 || n_blocks <= 0 || n_blocks > 128) return; const int row = blockIdx.y;
    if (row >= rows) return; const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, N = n_blocks * k;
    const int64_t inbase = static_cast<int64_t>(row) * n_blocks * k; __shared__ float sv[8]; __shared__ int32_t si[8];
    float vals[32]; int32_t ids[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) { const int idx = tid + j * 256;
        if (idx < N) { vals[j] = pvals[inbase + idx]; ids[j] = pids[inbase + idx]; }
        else { vals[j] = kNegMaxW9; ids[j] = 0x7fffffff; } } for (int r = 0; r < k; ++r) {
        float bv = kNegMaxW9; int32_t bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 32; ++j) { const float v = vals[j];
            if (v > bv || (v == bv && ids[j] < bi)) { bv = v; bi = ids[j]; } } int32_t bi2; bv = w9_best(bv, bi, bi2);
        if (lane == 0) { sv[warp] = bv; si[warp] = bi2; } __syncthreads(); float wv = sv[0]; int32_t wi = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) if (sv[w] > wv || (sv[w] == wv && si[w] < wi)) { wv = sv[w]; wi = si[w]; }
        if (tid == 0) { out_vals[static_cast<int64_t>(row) * k + r] = wv;
            out_ids[static_cast<int64_t>(row) * k + r] = (wi == 0x7fffffff) ? -1 : wi; }
#pragma unroll
        for (int j = 0; j < 32; ++j) if (ids[j] == wi) { vals[j] = kNegMaxW9; ids[j] = 0x7fffffff; } __syncthreads(); }
}
}  // extern "C"
