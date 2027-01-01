// Inkling 2 Mini: raw block residuals, two-bank messages, rank-64 gates and three-input QKV projection.
#include <cstdint>
#include <cuda_bf16.h>
#include "common/cp_async.cuh"
#include "common/qmm_frag.cuh"
#include "inkling2/parts.cuh"

namespace ink2l {

constexpr int kRank = 64;
constexpr int kMaxBlocks = 8;
constexpr int kMaxQueries = 3;

using ink2s::bf, ink2s::tobf, ink2s::bfr, ink2s::warpSum;

// Every call has the same reduction tree: lanes' strided chains, each warp's butterfly, then warp 0 over partials.
template <int N>
__device__ __forceinline__ void blockSums(float (&v)[N], float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int i = 0; i < N; ++i) v[i] = warpSum(v[i]);
    __syncthreads();
    if (lane == 0)
        for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        const float t = lane < nw ? sh[i * 32 + lane] : 0.0f;
        v[i] = __shfl_sync(0xffffffffu, warpSum(t), 0);
    }
}

// A14(a): Mini's queried residual and message dot products scale after the dot, by binary32(1 / 48).
__device__ __forceinline__ float queryScale(int c) {
    return c == 2304 ? 1.0f / 48.0f : rsqrtf(static_cast<float>(c));
}

__device__ __forceinline__ void softmax2(float l0, float l1, float* w) {
    const float m = fmaxf(l0, l1);
    const float e0 = expf(l0 - m), e1 = expf(l1 - m);
    const float d = __fadd_rn(e0, e1);
    w[0] = __fdiv_rn(e0, d);
    w[1] = __fdiv_rn(e1, d);
}

struct ArArgs {
    const uint16_t* blocks[kMaxBlocks];  // bf16 [rows, C], one completed state a pointer
    const void* partial;                 // the final source, BF16 or FP32 according to partial_bf16
    const float* query;                  // fp32 [nq, C]
    float* out;                          // fp32 [nq, rows, C], deliberately neither normalized nor rounded
    int n_blocks, partial_bf16, nq, rows, C;
    float eps;
};

// The AR half of Small's residual mix, without its fused RMSNorm. Needed before Mini's controller, not just after it.
__device__ void ar(const ArArgs a) {
    __shared__ float sh[32 * (1 + kMaxQueries)];
    __shared__ float wts[kMaxQueries][kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];
    const size_t row = blockIdx.x;
    const int n = a.n_blocks + 1;
    auto entry = [&](int j, int c) -> float {
        if (j < a.n_blocks) return bf(a.blocks[j][row * a.C + c]);
        return a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * a.C + c])
                              : static_cast<const float*>(a.partial)[row * a.C + c];
    };
    for (int j = 0; j < n; ++j) {
        float ss[1] = {0.0f};
        for (int c = threadIdx.x; c < a.C; c += blockDim.x) {
            const float x = entry(j, c);
            ss[0] = __fmaf_rn(x, x, ss[0]);
        }
        blockSums<1>(ss, sh);
        if (threadIdx.x == 0) rr[j] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(a.C)), a.eps));
    }
    __syncthreads();
    for (int j = 0; j < n; ++j) {
        float dots[kMaxQueries] = {0.0f, 0.0f, 0.0f};
        for (int c = threadIdx.x; c < a.C; c += blockDim.x) {
            const float normalized = __fmul_rn(entry(j, c), rr[j]);
            for (int q = 0; q < a.nq; ++q)
                dots[q] = __fmaf_rn(a.query[static_cast<size_t>(q) * a.C + c], normalized, dots[q]);
        }
        blockSums<kMaxQueries>(dots, sh);
        if (threadIdx.x == 0)
            for (int q = 0; q < a.nq; ++q) wts[q][j] = __fmul_rn(dots[q], queryScale(a.C));
    }
    __syncthreads();
    if (threadIdx.x < a.nq) {
        float* l = wts[threadIdx.x];
        float m = -INFINITY, d = 0.0f;
        for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
        for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
        for (int j = 0; j < n; ++j) l[j] = __fdiv_rn(expf(l[j] - m), d);
    }
    __syncthreads();
    for (int q = 0; q < a.nq; ++q) {
        float* out = a.out + (static_cast<size_t>(q) * a.rows + row) * a.C;
        for (int c = threadIdx.x; c < a.C; c += blockDim.x) {
            float h = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float z = __fmul_rn(entry(j, c), rr[j]);
                h = __fmaf_rn(wts[q][j], z, h);
            }
            out[c] = h;
        }
    }
}

}  // namespace ink2l

extern "C" __global__ void __launch_bounds__(512) tf_ink2_loop_ar(const ink2l::ArArgs a) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    ink2l::ar(a);
}

#include "loop_ar.cuh"

namespace ink2l {

// One block handles one token and role, sharing each bank's normalization across all 12 core queries.
__device__ void messages(const uint16_t* bank0, const uint16_t* bank1,
                          const float* __restrict__ qm, const float* __restrict__ qkv,
                          float* __restrict__ out, int rows, int core_layers, int c, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv[2], w[2];
    const size_t row = blockIdx.x;
    const int role = blockIdx.y;  // q, k, v, mlp
    const uint16_t* banks[2] = {bank0 + row * c, bank1 + row * c};
    const float* role_queries = role == 0 || role == 3 ? qm : qkv;
    const int odd = role == 3 || role == 2;
    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        const float x0 = bf(banks[0][i]), x1 = bf(banks[1][i]);
        ss[0] = __fmaf_rn(x0, x0, ss[0]);
        ss[1] = __fmaf_rn(x1, x1, ss[1]);
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    for (int j = 0; j < core_layers; ++j) {
        const float* query = role_queries + static_cast<size_t>(2 * j + odd) * c;
        float dots[2] = {0.0f, 0.0f};
        for (int i = threadIdx.x; i < c; i += blockDim.x) {
            const float q = query[i];
            const float b0 = __fmul_rn(bf(banks[0][i]), inv[0]);
            const float b1 = __fmul_rn(bf(banks[1][i]), inv[1]);
            dots[0] = __fmaf_rn(q, b0, dots[0]);
            dots[1] = __fmaf_rn(q, b1, dots[1]);
        }
        blockSums<2>(dots, sh);
        if (threadIdx.x == 0)
            softmax2(__fmul_rn(dots[0], queryScale(c)), __fmul_rn(dots[1], queryScale(c)), w);
        __syncthreads();
        // Plane-major [core][role][rows][c]: the gates read each role's rows as one contiguous plane.
        float* dst = out + ((static_cast<size_t>(j) * 4 + role) * rows + row) * static_cast<size_t>(c);
        for (int i = threadIdx.x; i < c; i += blockDim.x) {
            const float b0 = __fmul_rn(bf(banks[0][i]), inv[0]);
            const float b1 = __fmul_rn(bf(banks[1][i]), inv[1]);
            const float m0 = __fmul_rn(w[0], b0), m1 = __fmul_rn(w[1], b1);
            dst[i] = __fadd_rn(m0, m1);
        }
    }
}

// One gate a block: the frozen baseline the down/up halves are gated bit-equal against in the contract (not served).
__device__ void gate(const float* h, const float* m,
                                            const uint16_t* __restrict__ down, const uint16_t* __restrict__ forget,
                                            const uint16_t* __restrict__ gain, float* __restrict__ out,
                                            int c, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv_h, inv_m;
    __shared__ uint16_t zeta[kRank];
    const size_t row = blockIdx.x;
    const float* hr = h + row * c;
    const float* mr = m + row * c;
    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        ss[0] = __fmaf_rn(hr[i], hr[i], ss[0]);
        ss[1] = __fmaf_rn(mr[i], mr[i], ss[1]);
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    // Pair ranks to reuse each normalized input, but keep every dot's 256-thread chains and two-level reduction tree.
    for (int r = 0; r < kRank; r += 2) {
        float acc[2] = {0.0f, 0.0f};
        const uint16_t* d0 = down + static_cast<size_t>(r) * (2 * c);
        const uint16_t* d1 = d0 + 2 * c;
        for (int i = threadIdx.x; i < 2 * c; i += blockDim.x) {
            const bool message = i >= c;
            const float x = message ? mr[i - c] : hr[i];
            const float n = bfr(__fmul_rn(x, message ? inv_m : inv_h));
            acc[0] = __fmaf_rn(bf(d0[i]), n, acc[0]);
            acc[1] = __fmaf_rn(bf(d1[i]), n, acc[1]);
        }
        blockSums<2>(acc, sh);
        if (threadIdx.x == 0) {
            zeta[r] = tobf(acc[0]);
            zeta[r + 1] = tobf(acc[1]);
        }
    }
    __syncthreads();
    float* dst = out + row * c;
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        const uint16_t* f = forget + static_cast<size_t>(i) * kRank;
        const uint16_t* g = gain + static_cast<size_t>(i) * kRank;
        float sf = 0.0f, sg = 0.0f;
        for (int r = 0; r < kRank; ++r) {
            const float z = bf(zeta[r]);
            sf = __fmaf_rn(bf(f[r]), z, sf);
            sg = __fmaf_rn(bf(g[r]), z, sg);
        }
        const float fg = tanhf(sf), gg = tanhf(sg);
        // The reference's four FP32 rounding steps, kept explicit so contraction cannot erase any of them.
        const float keep = __fsub_rn(1.0f, fg);
        const float old = __fmul_rn(keep, hr[i]);
        const float added = __fmul_rn(gg, mr[i]);
        dst[i] = __fadd_rn(old, added);
    }
}

// A gate's down half, a block a row and rank pair: the one-block kernel's 256-thread chains and tree, so zeta is equal.
__device__ void gateDown(const float* h, const float* m, const uint16_t* __restrict__ down,
                         uint16_t* __restrict__ zeta, int c, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv_h, inv_m;
    const size_t row = blockIdx.x;
    const int r = 2 * static_cast<int>(blockIdx.y);
    const float* hr = h + row * c;
    const float* mr = m + row * c;
    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        ss[0] = __fmaf_rn(hr[i], hr[i], ss[0]);
        ss[1] = __fmaf_rn(mr[i], mr[i], ss[1]);
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    float acc[2] = {0.0f, 0.0f};
    const uint16_t* d0 = down + static_cast<size_t>(r) * (2 * c);
    const uint16_t* d1 = d0 + 2 * c;
    for (int i = threadIdx.x; i < 2 * c; i += blockDim.x) {
        const bool message = i >= c;
        const float x = message ? mr[i - c] : hr[i];
        const float n = bfr(__fmul_rn(x, message ? inv_m : inv_h));
        acc[0] = __fmaf_rn(bf(d0[i]), n, acc[0]);
        acc[1] = __fmaf_rn(bf(d1[i]), n, acc[1]);
    }
    blockSums<2>(acc, sh);
    if (threadIdx.x == 0) {
        zeta[row * kRank + r] = tobf(acc[0]);
        zeta[row * kRank + r + 1] = tobf(acc[1]);
    }
}

// A prompt gate reuses one normalized BF16 row across rank groups while keeping the 256-thread sums.
}  // namespace ink2l

#include "loop_gate.cuh"

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_messages(const uint16_t* bank0, const uint16_t* bank1,
                          const float* __restrict__ qm, const float* __restrict__ qkv, float* __restrict__ out,
                          int rows, int core_layers, int c, float eps) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    ink2l::messages(bank0, bank1, qm, qkv, out, rows, core_layers, c, eps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate(const float* h, const float* m, const uint16_t* __restrict__ down,
                      const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* __restrict__ out,
                      int rows, int c, float eps) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    (void)rows;
    ink2l::gate(h, m, down, forget, gain, out, c, eps);
}

// Gate down: (rows, 32 rank pairs), prompt (rows / 4, 1). Gate up: (rows or, past 128, rows / 8; c / 64), out may be h.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate_down(const float* h, const float* m, const uint16_t* __restrict__ down,
                           uint16_t* __restrict__ zeta, int c, float eps) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    ink2l::gateDown(h, m, down, zeta, c, eps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate_down_prompt(const float* h, const float* m,
                                  const uint16_t* __restrict__ down, uint16_t* __restrict__ zeta, int c, float eps,
                                  int rows) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    ink2l::gateDownPrompt(h, m, down, zeta, c, eps, rows);
}

extern "C" __global__ void __launch_bounds__(64)
    tf_ink2_loop_gate_up(const float* h, const float* m, const uint16_t* zeta,
                         const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* out, int c,
                         int rows) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    ink2l::gateUp(h, m, zeta, forget, gain, out, c, rows);
}

// A message site's gates, one launch a half: role z has its own state, message, weights, zeta and output.
struct GateRoles {
    const float* h[3];
    const float* m[3];
    const uint16_t* down[3];
    uint16_t* zeta[3];
    const uint16_t* forget[3];
    const uint16_t* gain[3];
    float* out[3];
    int c;
    float eps;
    int rows;
};

extern "C" __global__ void __launch_bounds__(256) tf_ink2_loop_gate_down_roles(const GateRoles r) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int z = blockIdx.z;
    ink2l::gateDown(r.h[z], r.m[z], r.down[z], r.zeta[z], r.c, r.eps);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_loop_gate_down_prompt_roles(const GateRoles r) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    ink2l::gateDownPrompt(r.h[blockIdx.z], r.m[blockIdx.z], r.down[blockIdx.z], r.zeta[blockIdx.z], r.c, r.eps, r.rows);
}

extern "C" __global__ void __launch_bounds__(64) tf_ink2_loop_gate_up_roles(const GateRoles r) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int z = blockIdx.z;
    ink2l::gateUp(r.h[z], r.m[z], r.zeta[z], r.forget[z], r.gain[z], r.out[z], r.c, r.rows);
}

// Mini QKV launch uses three independently normalized inputs; other kernels and cache/partial layouts are unchanged.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_project_qkv(const uint16_t* uq, const uint16_t* uk,
                             const uint16_t* uv, const uint16_t* __restrict__ wq,
                             const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,
                             uint16_t* __restrict__ raw_q, uint16_t* __restrict__ raw_k,
                             uint16_t* __restrict__ raw_v, int rows, int c, int q_width, int kv_width) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    constexpr int kRows = 16, kOutputs = 16, kSlice = 32;
    __shared__ uint16_t sx[kRows * kSlice], sw[kOutputs * kSlice];
    const int role = blockIdx.z;  // q=0, k=1, v=2
    const int width = role == 0 ? q_width : kv_width;
    const int row0 = static_cast<int>(blockIdx.x) * kRows;
    const int j0 = static_cast<int>(blockIdx.y) * kOutputs;
    if (j0 >= width) return;
    const uint16_t* x = role == 0 ? uq : role == 1 ? uk : uv;
    const uint16_t* w = role == 0 ? wq : role == 1 ? wk : wv;
    const int tr = threadIdx.x / kOutputs, tj = threadIdx.x % kOutputs;
    const int row = row0 + tr, j = j0 + tj;
    float sum = 0.0f;
    // A block reuses each normalized tile for 16 outputs and each weight tile for 16 prompt rows.
    for (int k0 = 0; k0 < c; k0 += kSlice) {
        for (int e = threadIdx.x; e < kRows * kSlice; e += blockDim.x) {
            const int r = e / kSlice, k = k0 + e % kSlice;
            sx[e] = row0 + r < rows && k < c ? x[static_cast<size_t>(row0 + r) * c + k] : 0;
            sw[e] = j0 + r < width && k < c ? w[static_cast<size_t>(j0 + r) * c + k] : 0;
        }
        __syncthreads();
        for (int k = 0; k < kSlice && k0 + k < c; ++k)
            sum = __fmaf_rn(ink2l::bf(sx[tr * kSlice + k]), ink2l::bf(sw[tj * kSlice + k]), sum);
        __syncthreads();
    }
    uint16_t* out = role == 0 ? raw_q : role == 1 ? raw_k : raw_v;
    if (row < rows && j < width) out[static_cast<size_t>(row) * width + j] = ink2l::tobf(sum);
}

namespace ink2l {

// Decode QKV, rows <= R, c % 64 == 0: a warp stages 32 weight rows in 64-column tiles, a thread sums one row in order.
template <int R>
__device__ __forceinline__ void qkvRows(const uint16_t* uq, const uint16_t* uk,
                                        const uint16_t* uv, const uint16_t* __restrict__ wq,
                                        const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,
                                        uint16_t* __restrict__ raw_q, uint16_t* __restrict__ raw_k,
                                        uint16_t* __restrict__ raw_v, int rows, int c, int q_width, int kv_width) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    constexpr int kStride = 72;  // 64 columns + 8: a thread's 16-byte row reads fall in distinct banks
    __shared__ __align__(16) uint16_t ws[32 * kStride];
    __shared__ __align__(16) uint16_t xs[R * 64];
    const int role = blockIdx.y;  // q=0, k=1, v=2
    const int width = role == 0 ? q_width : kv_width;
    const int j0 = static_cast<int>(blockIdx.x) * 32;
    if (j0 >= width) return;
    const int lane = threadIdx.x;
    const uint16_t* x = role == 0 ? uq : role == 1 ? uk : uv;
    const uint16_t* w = role == 0 ? wq : role == 1 ? wk : wv;
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    // Lane l loads 16 bytes e = l + 32 i of the tile: row e / 8, columns 8 (e % 8) on.
    uint4 next[8];
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + 32 * i, row = j0 + (e >> 3);
            next[i] = row < width ? __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * c + k0) + (e & 7))
                                  : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    if (c > 0) load(0);
    for (int k0 = 0; k0 < c; k0 += 64) {
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + 32 * i;
            *reinterpret_cast<uint4*>(&ws[(e >> 3) * kStride + 8 * (e & 7)]) = next[i];
        }
        for (int e = lane; e < rows * 8; e += 32)
            *reinterpret_cast<uint4*>(&xs[8 * e]) =
                *reinterpret_cast<const uint4*>(x + static_cast<size_t>(e >> 3) * c + k0 + 8 * (e & 7));
        __syncwarp();
        if (k0 + 64 < c) load(k0 + 64);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint4 wv8 = *reinterpret_cast<const uint4*>(&ws[lane * kStride + 8 * m]);
            const uint32_t ww[4] = {wv8.x, wv8.y, wv8.z, wv8.w};
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r >= rows) break;
                const uint4 xv8 = *reinterpret_cast<const uint4*>(&xs[r * 64 + 8 * m]);
                const uint32_t xx[4] = {xv8.x, xv8.y, xv8.z, xv8.w};
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float xf = bf(static_cast<uint16_t>(xx[t >> 1] >> (16 * (t & 1))));
                    const float wf = bf(static_cast<uint16_t>(ww[t >> 1] >> (16 * (t & 1))));
                    sum[r] = __fmaf_rn(xf, wf, sum[r]);
                }
            }
        }
    }
    const int j = j0 + lane;
    if (j >= width) return;
    uint16_t* out = role == 0 ? raw_q : role == 1 ? raw_k : raw_v;
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (r < rows) out[static_cast<size_t>(r) * width + j] = tobf(sum[r]);
}

}  // namespace ink2l

#define TF_INK2_QKV_ROWS(NAME, R)                                                                                    \
    extern "C" __global__ void __launch_bounds__(32)                                                                 \
        NAME(const uint16_t* uq, const uint16_t* uk, const uint16_t* uv,                                             \
             const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,     \
             uint16_t* __restrict__ raw_q, uint16_t* __restrict__ raw_k, uint16_t* __restrict__ raw_v, int rows,     \
             int c, int q_width, int kv_width) {                                                                     \
        ink2l::qkvRows<R>(uq, uk, uv, wq, wk, wv, raw_q, raw_k, raw_v, rows, c, q_width, kv_width);                 \
    }
// Names spelled out for the kernel_symbols test: tf_ink2_loop_qkv_rows1 tf_ink2_loop_qkv_rows4 tf_ink2_loop_qkv_rows16
TF_INK2_QKV_ROWS(tf_ink2_loop_qkv_rows1, 1)
TF_INK2_QKV_ROWS(tf_ink2_loop_qkv_rows4, 4)
TF_INK2_QKV_ROWS(tf_ink2_loop_qkv_rows16, 16)

// Prompt QKV, rows > 128, c % 32 == 0: 128x128 tiles, a thread 8 rows x 8 outputs, each one fmaf chain over k in order
extern "C" __global__ void __launch_bounds__(256, 2)
    tf_ink2_loop_project_qkv_prompt(const uint16_t* uq, const uint16_t* uk,
                                    const uint16_t* uv, const uint16_t* __restrict__ wq,
                                    const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,
                                    uint16_t* __restrict__ raw_q, uint16_t* __restrict__ raw_k,
                                    uint16_t* __restrict__ raw_v, int rows, int c, int q_width, int kv_width) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    constexpr int kRows = 128, kOuts = 128, kSlice = 16;
    __shared__ __align__(16) float xs[2][kSlice][kRows];
    __shared__ __align__(16) float ws[2][kSlice][kOuts];
    __shared__ __align__(16) uint4 raw[2][256];  // a thread's x piece, then its w piece
    // grid y: q's 128-output blocks, then k's, then v's (no idle blocks)
    const int nq = (q_width + kOuts - 1) / kOuts, nkv = (kv_width + kOuts - 1) / kOuts;
    const int by = static_cast<int>(blockIdx.y);
    const int role = by < nq ? 0 : by < nq + nkv ? 1 : 2;  // q=0, k=1, v=2
    const int width = role == 0 ? q_width : kv_width;
    const int row0 = static_cast<int>(blockIdx.x) * kRows;
    const int j0 = (role == 0 ? by : role == 1 ? by - nq : by - nq - nkv) * kOuts;
    const uint16_t* x = role == 0 ? uq : role == 1 ? uk : uv;
    const uint16_t* w = role == 0 ? wq : role == 1 ? wk : wv;
    const int t = threadIdx.x, tj = t % 16, tr = t / 16;
    // thread t stages tile row t / 2's 8 columns 8 (t % 2).. of x and of w; rows past the end read nothing (zeros)
    const int r = row0 + t / 2, j = j0 + t / 2, part = 8 * (t % 2);
    // the next 16-column slice is in flight while the block sums this one; a thread widens only its own pieces
    auto issue = [&](int k0) {
        tf_common::cp16z(&raw[0][t], r < rows ? x + static_cast<size_t>(r) * c + k0 + part : x, r < rows);
        tf_common::cp16z(&raw[1][t], j < width ? w + static_cast<size_t>(j) * c + k0 + part : w, j < width);
        tf_common::cp_commit();
    };
    // column part + q of tile row e sits at e ^ 2 part: a warp's 16 rows x 2 parts hit 32 banks
    auto put = [&](int b) {
        tf_common::cp_wait<0>();
        const uint4 vx = raw[0][t], vw = raw[1][t];
        const uint32_t ux[4] = {vx.x, vx.y, vx.z, vx.w}, uw[4] = {vw.x, vw.y, vw.z, vw.w};
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            xs[b][part + q][(t / 2) ^ (2 * part)] = ink2l::bf(static_cast<uint16_t>(ux[q >> 1] >> (16 * (q & 1))));
            ws[b][part + q][(t / 2) ^ (2 * part)] = ink2l::bf(static_cast<uint16_t>(uw[q >> 1] >> (16 * (q & 1))));
        }
    };
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int n = 0; n < 8; ++n) acc[i][n] = 0.0f;
    issue(0);
    put(0);
    __syncthreads();
    for (int k0 = 0, b = 0; k0 < c; k0 += kSlice, b ^= 1) {
        const bool more = k0 + kSlice < c;
        if (more) issue(k0 + kSlice);
#pragma unroll
        for (int k = 0; k < kSlice; ++k) {
            const int s = 2 * (k & 8);
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[b][k][(8 * tr) ^ s]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[b][k][((8 * tr) ^ s) + 4]);
            const float4 b0 = *reinterpret_cast<const float4*>(&ws[b][k][(4 * tj) ^ s]);
            const float4 b1 = *reinterpret_cast<const float4*>(&ws[b][k][(64 + 4 * tj) ^ s]);
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int n = 0; n < 8; ++n) acc[i][n] = __fmaf_rn(a[i], bv[n], acc[i][n]);
        }
        if (more) put(b ^ 1);
        __syncthreads();
    }
    uint16_t* out = role == 0 ? raw_q : role == 1 ? raw_k : raw_v;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = row0 + 8 * tr + i;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = j0 + 64 * (n / 4) + 4 * tj + n % 4;
            if (row < rows && col < width) out[static_cast<size_t>(row) * width + col] = ink2l::tobf(acc[i][n]);
        }
    }
}

// Global dynamic taps: dot in FP32, store as BF16, and widen to FP32 before the convolution.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_round_bf16(const float* in, float* out, long long n) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ink2l::bf(ink2l::tobf(in[i]));
}
