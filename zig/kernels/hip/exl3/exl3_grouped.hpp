// Grouped EXL3 MoE (rot_in + linear_grouped) and 2D-grid EXL3 linear with full-rate mul1_u24 decode (0-ULP exact).
#pragma once

namespace {

// Exact 32-bit low product w * 0x83DCD12Du for 16-bit w using two full-rate u24 multiplies on RDNA3/4.
__device__ __forceinline__ uint32_t mul1_u24(uint32_t w) {
#if defined(__GFX11__) || defined(__GFX12__)
    const uint32_t lo = __umul24(w, 0x00DCD12Du);
    const uint32_t hi = __umul24(w, 0x83u);
    return lo + (hi << 24);
#else
    return w * 0x83DCD12Du;
#endif
}

template <int D>
__device__ __forceinline__ uint32_t decode_pair_fast(uint32_t u) {
    const uint32_t w0 = u >> 16;
    const uint32_t w1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const uint32_t s0 = __builtin_amdgcn_sad_u8(mul1_u24(w0), 0u, 0x64006400u);
    const uint32_t s = __builtin_amdgcn_sad_hi_u8(mul1_u24(w1), 0u, s0);
    h2 hv = __builtin_bit_cast(h2, s);
    hv = __builtin_elementwise_fma(hv, __builtin_bit_cast(h2, 0x1eee1eeeu), __builtin_bit_cast(h2, 0xc931c931u));
    return __builtin_bit_cast(uint32_t, hv);
}

template <int K2>
__device__ __forceinline__ void decode_own_fast(const uint32_t* tw, const LaneWin<K2>& w, uint32_t (&own)[4]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t u = __builtin_amdgcn_alignbit(tw[w.hi[q]], tw[w.lo[q]], w.sh[q]);
        own[q] = decode_pair_fast<LaneWin<K2>::D>(u);
    }
}

template <int K2>
__device__ __forceinline__ void strip_1row_fast(const uint32_t* tiles, long long step, int kt0, int n,
                                                const _Float16* xrow, uint32_t* st, int lane, f32x8 (&acc)[8]) {
    constexpr int TW = 4 * K2, LW = 8 * TW / 32;
    if (n <= 0) return;
    const LaneWin<K2> win(lane);
    const int h = lane >> 4;
    float s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = 0.f;
    uint32_t pf[LW];
    uint4 xa;
    {
        const uint32_t* p = tiles + (long long)kt0 * step;
#pragma unroll
        for (int i = 0; i < LW; ++i) pf[i] = __builtin_nontemporal_load(gl(p) + i * 32 + lane);
        xa = *gl(reinterpret_cast<const uint4*>(xrow + 16 * kt0 + 8 * h));
    }
    for (int j = 0; j < n; ++j) {
#pragma unroll
        for (int i = 0; i < LW; ++i) st[i * 32 + lane] = pf[i];
        const uint4 x = xa;
        if (j + 1 < n) {
            const uint32_t* p = tiles + (long long)(kt0 + j + 1) * step;
#pragma unroll
            for (int i = 0; i < LW; ++i) pf[i] = __builtin_nontemporal_load(gl(p) + i * 32 + lane);
            xa = *gl(reinterpret_cast<const uint4*>(xrow + 16 * (kt0 + j + 1) + 8 * h));
        }
        lds_fence();
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            uint32_t own[4];
            decode_own_fast<K2>(st + t * TW, win, own);
            float a = dot2(own[0], x.x, s[t]);
            a = dot2(own[1], x.y, a);
            a = dot2(own[2], x.z, a);
            s[t] = dot2(own[3], x.w, a);
        }
        __builtin_amdgcn_wave_barrier();
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t][0] += s[t] + partner(s[t]);
}

template <int K2, int RM, int TT, int t0>
__device__ __forceinline__ void strip_rows_part_fast(const uint32_t* tiles, long long step, int kt0, int n,
                                                     const _Float16* xlane, int R, uint32_t* st, uint4* xst, int lane,
                                                     f32x8 (&acc)[8]) {
    constexpr int TW = 4 * K2, PW = TT * TW, RL = (PW + 31) / 32;
    const LaneWin<K2> win(lane);
    const int h = lane >> 4;
    const bool xlive = (lane >> 1) < R;
    const uint4* xl = reinterpret_cast<const uint4*>(xlane + 8 * (lane & 1));
    const uint32_t* tp = tiles + t0 * TW;
    float s[RM][TT];
#pragma unroll
    for (int r = 0; r < RM; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) s[r][t] = 0.f;
    uint32_t pf[RL];
    uint4 xp = make_uint4(0u, 0u, 0u, 0u);
    auto fetch = [&](int kt) {
        const uint32_t* p = tp + (long long)kt * step;
#pragma unroll
        for (int i = 0; i < RL; ++i) {
            const int wi = i * 32 + lane;
            pf[i] = wi < PW ? __builtin_nontemporal_load(gl(p) + wi) : 0u;
        }
        if (xlive) xp = *gl(xl + 2 * kt);
    };
    fetch(kt0);
    for (int j = 0; j < n; ++j) {
#pragma unroll
        for (int i = 0; i < RL; ++i) {
            const int wi = i * 32 + lane;
            if (wi < PW) st[wi] = pf[i];
        }
        xst[lane] = xp;
        if (j + 1 < n) fetch(kt0 + j + 1);
        lds_fence();
        uint32_t own[TT][4];
#pragma unroll
        for (int t = 0; t < TT; ++t) decode_own_fast<K2>(st + t * TW, win, own[t]);
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (r < R) {
                const uint4 x = xst[2 * r + h];
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float a = dot2(own[t][0], x.x, s[r][t]);
                    a = dot2(own[t][1], x.y, a);
                    a = dot2(own[t][2], x.z, a);
                    s[r][t] = dot2(own[t][3], x.w, a);
                }
            }
        }
        __builtin_amdgcn_wave_barrier();
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (2 * i + 1 < RM) {
                const float s0 = s[2 * i][t], s1 = s[2 * i + 1][t];
                const float o0 = partner(s0), o1 = partner(s1);
                v[i] = h ? s1 + o1 : s0 + o0;
            } else {
                v[i] = 0.f;
            }
        }
        acc[t0 + t] += (f32x8){v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
    }
}

template <int K2>
__device__ __forceinline__ void strip_rows_fast(const uint32_t* tiles, long long step, int kt0, int n,
                                                const _Float16* xlane, int R, uint32_t* st, uint4* xst, int lane,
                                                f32x8 (&acc)[8]) {
    if (n <= 0) return;
    if (R <= 8) {
        strip_rows_part_fast<K2, 8, 8, 0>(tiles, step, kt0, n, xlane, R, st, xst, lane, acc);
    } else {
        strip_rows_part_fast<K2, 16, 4, 0>(tiles, step, kt0, n, xlane, R, st, xst, lane, acc);
        __builtin_amdgcn_wave_barrier();
        strip_rows_part_fast<K2, 16, 4, 4>(tiles, step, kt0, n, xlane, R, st, xst, lane, acc);
    }
}

// 2D-grid EXL3 linear with strided output rows: 0-ULP bit-exact with linear_body_nb, scales across CUs for M > 16.
template <int K2, int WK>
__device__ __forceinline__ void linear_grid_body(const __half* xh_, const uint32_t* T, long long stride_k,
                                                 long long stride_nb, const __half* svh, void* y, int y_kind,
                                                 long long y_stride, int M, int K, int N) {
    constexpr int TW = 4 * K2;
    extern __shared__ __attribute__((aligned(16))) float red[];  // WK * min(M, 8) * 128 floats
    __shared__ __attribute__((aligned(16))) uint32_t stage[WK][8 * TW];
    const _Float16* xh = reinterpret_cast<const _Float16*>(xh_);
    const int RH = M < 8 ? M : 8;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per_wave = (K >> 4) / WK, kt0 = wave * per_wave;
    const int nb = blockIdx.x;
    const uint32_t* tiles = T + nb * stride_nb;
    const int col = nb * 128 + 4 * lane;
    const int step_m = static_cast<int>(gridDim.y) * 16;
    for (int m0 = static_cast<int>(blockIdx.y) * 16; m0 < M; m0 += step_m) {
        const int R = min(16, M - m0);
        f32x8 acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = (f32x8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (R == 1) {
            strip_1row_fast<K2>(tiles, stride_k, kt0, per_wave, xh + (size_t)m0 * K, stage[wave], lane, acc);
        } else {
            const int ar = m0 + min(lane >> 1, R - 1);
            strip_rows_fast<K2>(tiles, stride_k, kt0, per_wave, xh + (size_t)ar * K, R, stage[wave],
                                reinterpret_cast<uint4*>(red + wave * 128), lane, acc);
        }
#pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            const int rlo = 8 * hp;
            if (rlo >= R) break;
            const int rn = min(R - rlo, 8);
            __syncthreads();
#pragma unroll
            for (int t = 0; t < 8; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int rr = 2 * i + (lane >> 4);
                    if (rr < RH) red[(wave * RH + rr) * 128 + t * 16 + (lane & 15)] = acc[t][4 * hp + i];
                }
            __syncthreads();
            for (int r = wave; r < rn; r += WK) {
                const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int w = 1; w < WK; ++w) {
                    const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + 4 * lane);
                    v[0] += q.x;
                    v[1] += q.y;
                    v[2] += q.z;
                    v[3] += q.w;
                }
                fwht128(v, lane);
                const long long row = (long long)(m0 + rlo + r) * y_stride + col;
#pragma unroll
                for (int j = 0; j < 4; ++j) store(y, y_kind, row + j, v[j] * kHadScale * __half2float(svh[col + j]));
            }
        }
        __syncthreads();
    }
}

// Grouped routed EXL3 linear (WK=4): each item (e, start, R <= 16) runs R rows of expert e, scattering to members.
template <int K2>
__device__ __forceinline__ void linear_grouped_body(const __half* xh_, const uint32_t* T, long long expert_words,
                                                    long long stride_k, long long stride_nb, const __half* svh,
                                                    const int* items, const int* members, int experts, int max_rows,
                                                    void* y, int y_kind, long long y_stride, int K, int N) {
    const int it = blockIdx.y;
    const int e = items[it * 3];
    const int start = items[it * 3 + 1];
    const int R = items[it * 3 + 2];
    if (R <= 0 || R > max_rows || R > 16 || e < 0 || e >= experts) return;
    constexpr int TW = 4 * K2;
    constexpr int WK = 4;
    extern __shared__ __attribute__((aligned(16))) float red[];  // WK * min(max_rows, 8) * 128 floats
    __shared__ __attribute__((aligned(16))) uint32_t stage[WK][8 * TW];
    const _Float16* xh = reinterpret_cast<const _Float16*>(xh_) + (size_t)start * K;
    const int RH = R < 8 ? R : 8;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per_wave = (K >> 4) / WK, kt0 = wave * per_wave;
    const int nb = blockIdx.x;
    const uint32_t* tiles = T + (long long)e * expert_words + nb * stride_nb;
    const __half* svh_e = svh + (long long)e * N;
    const int col = nb * 128 + 4 * lane;
    f32x8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = (f32x8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (R == 1) {
        strip_1row_fast<K2>(tiles, stride_k, kt0, per_wave, xh, stage[wave], lane, acc);
    } else {
        const int ar = min(lane >> 1, R - 1);
        strip_rows_fast<K2>(tiles, stride_k, kt0, per_wave, xh + (size_t)ar * K, R, stage[wave],
                            reinterpret_cast<uint4*>(red + wave * 128), lane, acc);
    }
#pragma unroll
    for (int hp = 0; hp < 2; ++hp) {
        const int rlo = 8 * hp;
        if (rlo >= R) break;
        const int rn = min(R - rlo, 8);
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 8; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rr = 2 * i + (lane >> 4);
                if (rr < RH) red[(wave * RH + rr) * 128 + t * 16 + (lane & 15)] = acc[t][4 * hp + i];
            }
        __syncthreads();
        for (int r = wave; r < rn; r += WK) {
            const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
            float v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int w = 1; w < WK; ++w) {
                const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + 4 * lane);
                v[0] += q.x;
                v[1] += q.y;
                v[2] += q.z;
                v[3] += q.w;
            }
            fwht128(v, lane);
            const int p = members[start + rlo + r];
            const long long row = (long long)p * y_stride + col;
#pragma unroll
            for (int j = 0; j < 4; ++j) store(y, y_kind, row + j, v[j] * kHadScale * __half2float(svh_e[col + j]));
        }
    }
}

}  // namespace

// Grouped rot_in: rotates each item's members[start..start+cnt) with suh[e] into contiguous xh[start..start+cnt).
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_rot_in_grouped(const void* x, int x_kind, int x_div, const __half* suh, const int* items, const int* members,
                       int experts, __half* xh, int K) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int it = blockIdx.y;
    const int e = items[it * 3];
    const int start = items[it * 3 + 1];
    const int cnt = items[it * 3 + 2];
    if (cnt <= 0 || e < 0 || e >= experts) return;
    const long long k = blk * 128 + 4 * lane;
    const __half* suh_e = suh + (long long)e * K + k;
    float s[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) s[j] = __half2float(suh_e[j]);
    for (int r = 0; r < cnt; ++r) {
        const int p = members[start + r];
        const long long from = (long long)(p / x_div) * K + k;
        const long long to = (long long)(start + r) * K + k;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = load(x, x_kind, from + j) * s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) xh[to + j] = __float2half_rn(opaque(v[j] * kHadScale));
    }
}

#define TF_EXL3_LINEAR_GRID(K2_, WK_)                                                                                  \
    extern "C" __global__ void __launch_bounds__(WK_ * 32) tf_exl3_linear_grid_k##K2_##_w##WK_(                        \
        const __half* xh, const uint32_t* T, long long stride_k, long long stride_nb, const __half* svh, void* y,      \
        int y_kind, long long y_stride, int M, int K, int N) {                                                         \
        linear_grid_body<K2_, WK_>(xh, T, stride_k, stride_nb, svh, y, y_kind, y_stride, M, K, N);                     \
    }
TF_EXL3_LINEAR_GRID(4, 4)
TF_EXL3_LINEAR_GRID(4, 8)
TF_EXL3_LINEAR_GRID(6, 4)
TF_EXL3_LINEAR_GRID(6, 8)
TF_EXL3_LINEAR_GRID(8, 4)
TF_EXL3_LINEAR_GRID(8, 8)
TF_EXL3_LINEAR_GRID(10, 4)
TF_EXL3_LINEAR_GRID(10, 8)
TF_EXL3_LINEAR_GRID(12, 4)
TF_EXL3_LINEAR_GRID(12, 8)
TF_EXL3_LINEAR_GRID(16, 4)
TF_EXL3_LINEAR_GRID(16, 8)
#undef TF_EXL3_LINEAR_GRID

#define TF_EXL3_LINEAR_GROUPED(K2_)                                                                                    \
    extern "C" __global__ void __launch_bounds__(128) tf_exl3_linear_grouped_k##K2_(                                   \
        const __half* xh, const uint32_t* T, long long expert_words, long long stride_k, long long stride_nb,          \
        const __half* svh, const int* items, const int* members, int experts, int max_rows, void* y, int y_kind,       \
        long long y_stride, int K, int N) {                                                                            \
        linear_grouped_body<K2_>(xh, T, expert_words, stride_k, stride_nb, svh, items, members, experts, max_rows, y,  \
                                 y_kind, y_stride, K, N);                                                              \
    }
TF_EXL3_LINEAR_GROUPED(4)
TF_EXL3_LINEAR_GROUPED(6)
TF_EXL3_LINEAR_GROUPED(8)
TF_EXL3_LINEAR_GROUPED(10)
TF_EXL3_LINEAR_GROUPED(12)
TF_EXL3_LINEAR_GROUPED(16)
#undef TF_EXL3_LINEAR_GROUPED

// Multi-row tiled fp16 plain linear: up to 8 rows per CTA, bit-exact with tf_exl3_plain (same stride-32 fmaf order).
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_plain_rows(const void* x, int x_kind, const __half* w, void* y, int y_kind, int rows, int n, int k) {
    const int col = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int r0 = static_cast<int>(blockIdx.y) * 8;
    if (col >= n || r0 >= rows) return;
    const int cnt = min(8, rows - r0);
    const __half* wr = w + (long long)col * k;
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.f;
    if (cnt == 8) {
        for (int i = lane; i < k; i += 32) {
            const float wv = __half2float(wr[i]);
#pragma unroll
            for (int r = 0; r < 8; ++r)
                acc[r] = fmaf(load(x, x_kind, (long long)(r0 + r) * k + i), wv, acc[r]);
        }
    } else {
        for (int i = lane; i < k; i += 32) {
            const float wv = __half2float(wr[i]);
            for (int r = 0; r < cnt; ++r)
                acc[r] = fmaf(load(x, x_kind, (long long)(r0 + r) * k + i), wv, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < cnt) {
            float a = acc[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
            if (lane == 0) store(y, y_kind, (long long)(r0 + r) * n + col, a);
        }
    }
}
