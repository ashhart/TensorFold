// ERNIE 5.5's HCA: the compressor (128 tokens pooled, RMSNorm, GPT-J's rope), VHA, the inverse rope and the out gate.

#include <cuda_bf16.h>
#include "common/vec.cuh"

namespace ernie55h {

constexpr int H = 512, R = 128, NOPE = 448, T = 256;
constexpr unsigned all = 0xffffffffu;

enum Fault { none, no_ape, last_position };

// sincosf out of line: one copy of its large-angle path.
static __device__ __noinline__ void turn(float a, float* s, float* c) { sincosf(a, s, c); }

// Row blockIdx.x (tokens 128 row + i, ts floats apart: kv [512] then score [512]), thread t's channels 2t and 2t + 1.
template <Fault F>
__device__ __forceinline__ void compress(const float* __restrict__ st, long long ts, const float* __restrict__ ape,
                                         const __nv_bfloat16* __restrict__ w, const float* __restrict__ freq,
                                         const int* __restrict__ pos, __nv_bfloat16* __restrict__ out, long long os,
                                         float eps) {
    __shared__ float sq[T / 32];
    const long long row = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* base = st + row * R * ts + 2 * t;
    // s_i = score_i + ape_i (the control: score alone), its max, then e^(s_i - M) summed, kv_i e_i in fma, i in order
    float m0 = -INFINITY, m1 = -INFINITY;
    for (int i = 0; i < R; ++i) {
        const float2 sc = *reinterpret_cast<const float2*>(base + i * ts + H);
        const float2 ap = *reinterpret_cast<const float2*>(ape + i * H + 2 * t);
        m0 = fmaxf(m0, F == no_ape ? sc.x : __fadd_rn(sc.x, ap.x));
        m1 = fmaxf(m1, F == no_ape ? sc.y : __fadd_rn(sc.y, ap.y));
    }
    float s0 = 0.0f, s1 = 0.0f, p0 = 0.0f, p1 = 0.0f;
    for (int i = 0; i < R; ++i) {
        const float2 kv = *reinterpret_cast<const float2*>(base + i * ts);
        const float2 sc = *reinterpret_cast<const float2*>(base + i * ts + H);
        const float2 ap = *reinterpret_cast<const float2*>(ape + i * H + 2 * t);
        const float e0 = expf(__fsub_rn(F == no_ape ? sc.x : __fadd_rn(sc.x, ap.x), m0));
        const float e1 = expf(__fsub_rn(F == no_ape ? sc.y : __fadd_rn(sc.y, ap.y), m1));
        s0 = __fadd_rn(s0, e0);
        s1 = __fadd_rn(s1, e1);
        p0 = __fmaf_rn(kv.x, e0, p0);
        p1 = __fmaf_rn(kv.y, e1, p1);
    }
    float x0 = __fdiv_rn(p0, s0), x1 = __fdiv_rn(p1, s1);
    // RMSNorm 1 / sqrt(mean + eps): the thread's two squares, the warp's butterfly, the 8 warps in order
    float ss = __fmaf_rn(x1, x1, __fmul_rn(x0, x0));
    for (int o = 16; o > 0; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(all, ss, o));
    if (lane == 0) sq[warp] = ss;
    __syncthreads();
    float tot = sq[0];
    for (int i = 1; i < T / 32; ++i) tot = __fadd_rn(tot, sq[i]);
    const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fmul_rn(tot, 1.0f / H), eps)));
    const __nv_bfloat162 wv = *reinterpret_cast<const __nv_bfloat162*>(w + 2 * t);
    x0 = __fmul_rn(__fmul_rn(x0, r), __bfloat162float(wv.x));
    x1 = __fmul_rn(__fmul_rn(x1, r), __bfloat162float(wv.y));
    // pair l = t - 224 on dims 448 + 2l, 449 + 2l, at the block's first position (the control: its last)
    if (2 * t >= NOPE) {
        const long long at = static_cast<long long>(pos[0]) + row * R + (F == last_position ? R - 1 : 0);
        float sn, cs;
        turn(__fmul_rn(freq[t - NOPE / 2], static_cast<float>(at)), &sn, &cs);
        const float y0 = __fsub_rn(__fmul_rn(x0, cs), __fmul_rn(x1, sn));
        const float y1 = __fadd_rn(__fmul_rn(x1, cs), __fmul_rn(x0, sn));
        x0 = y0;
        x1 = y1;
    }
    *reinterpret_cast<__nv_bfloat162*>(out + row * os + 2 * t) = __floats2bfloat162_rn(x0, x1);
}

constexpr int VH = 64, VR = 16;

enum VhaFault { mix, no_skip, transposed };

// Token i / d's dim i % d: z = U^T o, then V z + o_h, fmaf in order, bf16 once (controls: no o_h; U and V as [16][64]).
template <VhaFault F>
__device__ __forceinline__ void vha(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ u,
                                    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
                                    long long cols, int d) {
    __shared__ float su[VH * VR], sv[VH * VR];
    for (int k = threadIdx.x; k < VH * VR; k += blockDim.x) {
        const int at = F == transposed ? (k % VR) * VH + k / VR : k;
        su[k] = __bfloat162float(u[at]);
        sv[k] = __bfloat162float(v[at]);
    }
    __syncthreads();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    const long long base = i / d * VH * d + i % d;
    // z over heads 0 .. 31 and 32 .. 63, each from 0, added once: vLLM's TP form at two ranks, an all-reduce of two.
    float z[VR], w[VR];
#pragma unroll
    for (int r = 0; r < VR; ++r) z[r] = w[r] = 0.0f;
    for (int h = 0; h < VH / 2; ++h) {
        const float a = __bfloat162float(o[base + static_cast<long long>(h) * d]);
        const float b = __bfloat162float(o[base + static_cast<long long>(h + VH / 2) * d]);
#pragma unroll
        for (int r = 0; r < VR; ++r) {
            z[r] = fmaf(su[h * VR + r], a, z[r]);
            w[r] = fmaf(su[(h + VH / 2) * VR + r], b, w[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < VR; ++r) z[r] = __fadd_rn(z[r], w[r]);
    for (int h = 0; h < VH; ++h) {
        float y = 0.0f;
#pragma unroll
        for (int r = 0; r < VR; ++r) y = fmaf(sv[h * VR + r], z[r], y);
        const long long at = base + static_cast<long long>(h) * d;
        out[at] = __float2bfloat16_rn(F == no_skip ? y : __fadd_rn(y, __bfloat162float(o[at])));
    }
}

// A part of n heads (o [tokens][n][d], U [n][16]): vha's z chain over them from 0, into zout (fp32 [cols][16]).
__device__ __forceinline__ void vha_z_part(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ u,
                                           float* __restrict__ zout, long long cols, int d, int n) {
    __shared__ float su[VH * VR];
    for (int k = threadIdx.x; k < n * VR; k += blockDim.x) su[k] = __bfloat162float(u[k]);
    __syncthreads();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    const long long base = i / d * n * d + i % d;
    float z[VR];
#pragma unroll
    for (int r = 0; r < VR; ++r) z[r] = 0.0f;
    for (int h = 0; h < n; ++h) {
        const float a = __bfloat162float(o[base + static_cast<long long>(h) * d]);
#pragma unroll
        for (int r = 0; r < VR; ++r) z[r] = fmaf(su[h * VR + r], a, z[r]);
    }
#pragma unroll
    for (int r = 0; r < VR; ++r) zout[i * VR + r] = z[r];
}

// The part's outputs from the whole z: V_h z then o_h, as vha's second loop, bf16 once.
__device__ __forceinline__ void vha_out_part(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ v,
                                             const float* __restrict__ zs, __nv_bfloat16* __restrict__ out,
                                             long long cols, int d, int n) {
    __shared__ float sv[VH * VR];
    for (int k = threadIdx.x; k < n * VR; k += blockDim.x) sv[k] = __bfloat162float(v[k]);
    __syncthreads();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    const long long base = i / d * n * d + i % d;
    float z[VR];
#pragma unroll
    for (int r = 0; r < VR; ++r) z[r] = zs[i * VR + r];
    for (int h = 0; h < n; ++h) {
        float y = 0.0f;
#pragma unroll
        for (int r = 0; r < VR; ++r) y = fmaf(sv[h * VR + r], z[r], y);
        const long long at = base + static_cast<long long>(h) * d;
        out[at] = __float2bfloat16_rn(__fadd_rn(y, __bfloat162float(o[at])));
    }
}

// Two gathered [cols][16] slots. Rotate only complete 512-wide HCA rows, with adjacent lanes holding a pair.
template <bool Rotate, bool Raw = false>
__device__ __forceinline__ void vha_gathered(const __nv_bfloat16* __restrict__ o,
                                               const __nv_bfloat16* __restrict__ v,
                                               const float* __restrict__ parts,
                                               const float* __restrict__ freq, const int* __restrict__ pos,
                                               __nv_bfloat16* __restrict__ out, long long cols, int d, int n) {
    __shared__ float sv[VH * VR];
    for (int k = threadIdx.x; k < n * VR; k += blockDim.x) sv[k] = __bfloat162float(v[k]);
    __syncthreads();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    const long long row = i / d;
    const int col = i % d;
    const long long base = row * n * d + col;
    const bool rope = Rotate && col >= NOPE;
    float sn = 0.0f, cs = 1.0f;
    if (rope) {
        const long long at = static_cast<long long>(pos[0]) + row;
        turn(__fmul_rn(freq[(col - NOPE) / 2], static_cast<float>(at)), &sn, &cs);
    }
    // reduce_kernel<true>, SK=2 and scale=1: start at rank zero's value, including its sign on zero.
    float z[VR];
    const float4* a = reinterpret_cast<const float4*>(parts + i * VR);
    const float4* b = a + cols * (VR / 4);
#pragma unroll
    for (int j = 0; j < VR / 4; ++j) {
        const float4 p = a[j], q = b[j];
        z[4 * j] = __fmul_rn(__fadd_rn(p.x, q.x), 1.0f);
        z[4 * j + 1] = __fmul_rn(__fadd_rn(p.y, q.y), 1.0f);
        z[4 * j + 2] = __fmul_rn(__fadd_rn(p.z, q.z), 1.0f);
        z[4 * j + 3] = __fmul_rn(__fadd_rn(p.w, q.w), 1.0f);
    }
    for (int h = 0; h < n; ++h) {
        float y = 0.0f;
#pragma unroll
        for (int r = 0; r < VR; ++r) y = fmaf(sv[h * VR + r], z[r], y);
        const long long at = base + static_cast<long long>(h) * d;
        const float u = __fadd_rn(y, __bfloat162float(o[at]));
        const __nv_bfloat16 rounded = __float2bfloat16_rn(u);
        if (!rope) {
            out[at] = rounded;
            continue;
        }
        // H and NOPE are multiples of a warp. All lanes in each of the last two warps participate.
        const float x = Raw ? u : __bfloat162float(rounded);
        const float other = __shfl_xor_sync(all, x, 1);
        const float c = __fmul_rn(x, cs), s = __fmul_rn(other, sn);
        out[at] = __float2bfloat16_rn((col & 1) ? __fsub_rn(c, s) : __fadd_rn(c, s));
    }
}

// Both halves of a token's heads (o0, o1: bf16 [tokens][32][d]), in place: vha_z_part and vha_gathered at once.
template <bool Rotate>
__device__ __forceinline__ void vha_halves(__nv_bfloat16* __restrict__ o0, __nv_bfloat16* __restrict__ o1,
                                           const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ v,
                                           const float* __restrict__ freq, const int* __restrict__ pos,
                                           long long cols, int d) {
    __shared__ __align__(16) float su[VH * VR], sv[VH * VR];
    for (int k = threadIdx.x; k < VH * VR; k += blockDim.x) {
        su[k] = __bfloat162float(u[k]);
        sv[k] = __bfloat162float(v[k]);
    }
    __syncthreads();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    constexpr int n = VH / 2;
    const long long row = i / d;
    const int col = i % d;
    const long long base = row * n * d + col;
    const bool rope = Rotate && col >= NOPE;
    float sn = 0.0f, cs = 1.0f;
    if (rope) {
        const long long at = static_cast<long long>(pos[0]) + row;
        turn(__fmul_rn(freq[(col - NOPE) / 2], static_cast<float>(at)), &sn, &cs);
    }
    float z[VR], w[VR];
#pragma unroll
    for (int r = 0; r < VR; ++r) z[r] = w[r] = 0.0f;
    const float4* us = reinterpret_cast<const float4*>(su);
    const float4* vs = reinterpret_cast<const float4*>(sv);
    for (int h = 0; h < n; ++h) {
        const float a = __bfloat162float(o0[base + static_cast<long long>(h) * d]);
        const float b = __bfloat162float(o1[base + static_cast<long long>(h) * d]);
#pragma unroll
        for (int j = 0; j < VR / 4; ++j) {
            const float4 p = us[h * (VR / 4) + j], q = us[(h + n) * (VR / 4) + j];
            z[4 * j] = fmaf(p.x, a, z[4 * j]);
            z[4 * j + 1] = fmaf(p.y, a, z[4 * j + 1]);
            z[4 * j + 2] = fmaf(p.z, a, z[4 * j + 2]);
            z[4 * j + 3] = fmaf(p.w, a, z[4 * j + 3]);
            w[4 * j] = fmaf(q.x, b, w[4 * j]);
            w[4 * j + 1] = fmaf(q.y, b, w[4 * j + 1]);
            w[4 * j + 2] = fmaf(q.z, b, w[4 * j + 2]);
            w[4 * j + 3] = fmaf(q.w, b, w[4 * j + 3]);
        }
    }
#pragma unroll
    for (int r = 0; r < VR; ++r) z[r] = __fmul_rn(__fadd_rn(z[r], w[r]), 1.0f);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        __nv_bfloat16* o = half ? o1 : o0;
        for (int h = 0; h < n; ++h) {
            float y = 0.0f;
#pragma unroll
            for (int j = 0; j < VR / 4; ++j) {
                const float4 p = vs[(h + half * n) * (VR / 4) + j];
                y = fmaf(p.x, z[4 * j], y);
                y = fmaf(p.y, z[4 * j + 1], y);
                y = fmaf(p.z, z[4 * j + 2], y);
                y = fmaf(p.w, z[4 * j + 3], y);
            }
            const long long at = base + static_cast<long long>(h) * d;
            const __nv_bfloat16 rounded = __float2bfloat16_rn(__fadd_rn(y, __bfloat162float(o[at])));
            if (!rope) {
                o[at] = rounded;
                continue;
            }
            // H and NOPE are multiples of a warp, as in vha_gathered.
            const float x = __bfloat162float(rounded);
            const float other = __shfl_xor_sync(all, x, 1);
            const float c = __fmul_rn(x, cs), s = __fmul_rn(other, sn);
            o[at] = __float2bfloat16_rn((col & 1) ? __fsub_rn(c, s) : __fadd_rn(c, s));
        }
    }
}

enum TurnFault { back, forward, next_position };

// Row blockIdx.x at pos[0] + row, thread t's dims 2t, 2t + 1 of its n heads: pair t - 224 turned back, bf16 once.
template <TurnFault F>
__device__ __forceinline__ void turn_back(const __nv_bfloat16* __restrict__ x, const float* __restrict__ freq,
                                          const int* __restrict__ pos, __nv_bfloat16* __restrict__ out, int n) {
    const long long row = blockIdx.x;
    const int t = threadIdx.x;
    const bool rope = 2 * t >= NOPE;
    float sn = 0.0f, cs = 1.0f;
    if (rope) {
        const long long at = static_cast<long long>(pos[0]) + row + (F == next_position ? 1 : 0);
        turn(__fmul_rn(freq[t - NOPE / 2], static_cast<float>(at)), &sn, &cs);
    }
    for (int h = 0; h < n; ++h) {
        const long long at = (row * n + h) * H + 2 * t;
        const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(x + at);
        if (!rope) {
            *reinterpret_cast<__nv_bfloat162*>(out + at) = v;
            continue;
        }
        const float x0 = __bfloat162float(v.x), x1 = __bfloat162float(v.y);
        const float c0 = __fmul_rn(x0, cs), s1 = __fmul_rn(x1, sn), c1 = __fmul_rn(x1, cs), s0 = __fmul_rn(x0, sn);
        const float y0 = F == forward ? __fsub_rn(c0, s1) : __fadd_rn(c0, s1);
        const float y1 = F == forward ? __fadd_rn(c1, s0) : __fsub_rn(c1, s0);
        *reinterpret_cast<__nv_bfloat162*>(out + at) = __floats2bfloat162_rn(y0, y1);
    }
}

enum GateFault { gated, unrounded, flipped };

// Values 8 i .. 8 i + 7: bf16(z bf16(1 / (1 + expf(-g)))), torch's sigmoid in fp32 (controls: s not rounded; expf(g)).
template <GateFault F>
__device__ __forceinline__ void out_gate(const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ g,
                                         __nv_bfloat16* __restrict__ out, long long n) {
    const long long i = 8 * (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float zv[8], gv[8];
    tf_common::unpack8(*reinterpret_cast<const uint4*>(z + i), zv);
    tf_common::unpack8(*reinterpret_cast<const uint4*>(g + i), gv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float s = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(F == flipped ? gv[k] : -gv[k])));
        zv[k] = __fmul_rn(zv[k], F == unrounded ? s : __bfloat162float(__float2bfloat16_rn(s)));
    }
    *reinterpret_cast<uint4*>(out + i) = tf_common::pack8(zv);
}

}  // namespace ernie55h

// 128-token blocks (kv then score, fp32, ts apart), ape, w, freq [32], row r at pos[0] + 128 r: bf16 rows os apart.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_hca_compress(const float* __restrict__ st, long long ts, const float* __restrict__ ape,
                            const __nv_bfloat16* __restrict__ w, const float* __restrict__ freq,
                            const int* __restrict__ pos, __nv_bfloat16* __restrict__ out, long long os, float eps) {
    ernie55h::compress<ernie55h::none>(st, ts, ape, w, freq, pos, out, os, eps);
}

// The contract's planted control: the pool's softmax over score alone, without ape.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_hca_compress_no_ape(const float* __restrict__ st, long long ts, const float* __restrict__ ape,
                                       const __nv_bfloat16* __restrict__ w, const float* __restrict__ freq,
                                       const int* __restrict__ pos, __nv_bfloat16* __restrict__ out, long long os,
                                       float eps) {
    ernie55h::compress<ernie55h::no_ape>(st, ts, ape, w, freq, pos, out, os, eps);
}

// The contract's planted control: the rope at the block's last position, 128 r + 127, in place of its first.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_hca_compress_last_position(const float* __restrict__ st, long long ts, const float* __restrict__ ape,
                                              const __nv_bfloat16* __restrict__ w, const float* __restrict__ freq,
                                              const int* __restrict__ pos, __nv_bfloat16* __restrict__ out,
                                              long long os, float eps) {
    ernie55h::compress<ernie55h::last_position>(st, ts, ape, w, freq, pos, out, os, eps);
}

// cols = tokens x d columns of bf16 [tokens][64][d], mixed by U and V (bf16 [64][16]) into out, 256 a block.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_vha(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ u,
                   const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out, long long cols, int d) {
    ernie55h::vha<ernie55h::mix>(o, u, v, out, cols, d);
}

// The contract's planted control: VHA without o_h, the identity of m = I + V U^T.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_vha_no_skip(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ u,
                               const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out, long long cols,
                               int d) {
    ernie55h::vha<ernie55h::no_skip>(o, u, v, out, cols, d);
}

// The contract's planted control: U and V read as [16][64], rank-major.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_vha_transposed(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ u,
                                  const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
                                  long long cols, int d) {
    ernie55h::vha<ernie55h::transposed>(o, u, v, out, cols, d);
}

// Rows of 64 heads (bf16 [rows][64][512], row r at pos[0] + r), freq [32]: the rope dims turned back, into out (not x).
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_inv_rope(const __nv_bfloat16* __restrict__ x, const float* __restrict__ freq,
                        const int* __restrict__ pos, __nv_bfloat16* __restrict__ out) {
    ernie55h::turn_back<ernie55h::back>(x, freq, pos, out, ernie55h::VH);
}

// The contract's planted control: the pairs turned forward, the q's rope again in place of its inverse.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_inv_rope_forward(const __nv_bfloat16* __restrict__ x, const float* __restrict__ freq,
                                    const int* __restrict__ pos, __nv_bfloat16* __restrict__ out) {
    ernie55h::turn_back<ernie55h::forward>(x, freq, pos, out, ernie55h::VH);
}

// The contract's planted control: each row turned back by the next position's angle.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_inv_rope_next_position(const __nv_bfloat16* __restrict__ x, const float* __restrict__ freq,
                                          const int* __restrict__ pos, __nv_bfloat16* __restrict__ out) {
    ernie55h::turn_back<ernie55h::next_position>(x, freq, pos, out, ernie55h::VH);
}

// A rank's part of VHA's z (n of the 64 heads, U at its heads' rows), from 0: an all-reduce sums the ranks' parts.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_vha_z_part(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ u,
                          float* __restrict__ zout, long long cols, int d, int n) {
    ernie55h::vha_z_part(o, u, zout, cols, d, n);
}

// A rank's part of VHA's outputs from the whole z (fp32 [cols][16]), V at its heads' rows.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_vha_out_part(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ v,
                            const float* __restrict__ zs, __nv_bfloat16* __restrict__ out, long long cols, int d,
                            int n) {
    ernie55h::vha_out_part(o, v, zs, out, cols, d, n);
}

// A rank reads both gathered parts in rank order instead of a materialized sum.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_vha_gathered(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ v,
                            const float* __restrict__ parts, __nv_bfloat16* __restrict__ out,
                            long long cols, int d, int n) {
    ernie55h::vha_gathered<false>(o, v, parts, nullptr, nullptr, out, cols, d, n);
}

// The HCA rank's VHA outputs rounded to bf16, then their last 64 dimensions turned back.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_vha_gathered_back(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ v,
                                 const float* __restrict__ parts, const float* __restrict__ freq,
                                 const int* __restrict__ pos, __nv_bfloat16* __restrict__ out,
                                 long long cols, int d, int n) {
    ernie55h::vha_gathered<true>(o, v, parts, freq, pos, out, cols, d, n);
}

// Both halves of the heads over the same rows, mixed in place in one launch.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_vha_halves(__nv_bfloat16* __restrict__ o0, __nv_bfloat16* __restrict__ o1,
                          const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ v,
                          long long cols, int d) {
    ernie55h::vha_halves<false>(o0, o1, u, v, nullptr, nullptr, cols, d);
}

// tf_ernie55_vha_halves for HCA's rows (d = 512): rounded to bf16, then their last 64 dimensions turned back.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_vha_halves_back(__nv_bfloat16* __restrict__ o0, __nv_bfloat16* __restrict__ o1,
                               const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ v,
                               const float* __restrict__ freq, const int* __restrict__ pos, long long cols, int d) {
    ernie55h::vha_halves<true>(o0, o1, u, v, freq, pos, cols, d);
}

// Planted: turn the unrounded VHA result.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_vha_raw_back(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ v,
                                const float* __restrict__ parts, const float* __restrict__ freq,
                                const int* __restrict__ pos, __nv_bfloat16* __restrict__ out,
                                long long cols, int d, int n) {
    ernie55h::vha_gathered<true, true>(o, v, parts, freq, pos, out, cols, d, n);
}

// tf_ernie55_inv_rope for rows of n heads (bf16 [rows][n][512]), a rank's part.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_inv_rope_heads(const __nv_bfloat16* __restrict__ x, const float* __restrict__ freq,
                              const int* __restrict__ pos, __nv_bfloat16* __restrict__ out, int n) {
    ernie55h::turn_back<ernie55h::back>(x, freq, pos, out, n);
}

// n values of z and g (bf16, n % 8 == 0, 16-byte aligned): z times its sigmoid gate, into out, 8 a thread.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_out_gate(const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ g,
                        __nv_bfloat16* __restrict__ out, long long n) {
    ernie55h::out_gate<ernie55h::gated>(z, g, out, n);
}

// The contract's planted control: the sigmoid left in fp32 for the product, as core's tf_gate_rows has it.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_out_gate_unrounded(const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ g,
                                      __nv_bfloat16* __restrict__ out, long long n) {
    ernie55h::out_gate<ernie55h::unrounded>(z, g, out, n);
}

// The contract's planted control: the sigmoid of -g, the gate's sign flipped.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_out_gate_flipped(const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ g,
                                    __nv_bfloat16* __restrict__ out, long long n) {
    ernie55h::out_gate<ernie55h::flipped>(z, g, out, n);
}
