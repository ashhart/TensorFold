// Nemotron 3.5 Decision's glue (families/nemotron_decision/kernels.zig): torch's bf16 rounding over fp32 sums.

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/reduce.cuh"
#include "prefill_attention.cuh"

using namespace tf_glue;

namespace {

constexpr int NT = 256;   // threads a row block
constexpr int MAXE = 16;  // elements a thread holds: rows up to NT * MAXE = 4096 wide

}  // namespace

// Block a row of ROWS (null: row b): h = bf16(h + y) in place (y null: h as is), x = bf16(w * bf16(h * inv_rms)).
extern "C" __global__ void __launch_bounds__(NT) tf_nd_add_rms(__nv_bfloat16* __restrict__ H, const __nv_bfloat16* __restrict__ Y,
                                                                 const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ X,
                                                                 const int* __restrict__ ROWS, int D, float eps) {
    __shared__ float red[NT / 32];
    const int64_t at = static_cast<int64_t>(ROWS ? ROWS[blockIdx.x] : blockIdx.x) * D;
    float x[MAXE];
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXE; ++k) {
        const int i = threadIdx.x + k * NT;
        if (i >= D) continue;
        if (Y) {
            const __nv_bfloat16 h = __float2bfloat16_rn(__fadd_rn(bf(H[at + i]), bf(Y[at + i])));
            H[at + i] = h;
            x[k] = bf(h);
        } else {
            x[k] = bf(H[at + i]);
        }
        acc = __fadd_rn(acc, __fmul_rn(x[k], x[k]));
    }
    const float inv = tf_common::rms_scale(tf_common::block_sum_serial(acc, red), D, eps);
    const int64_t out = ROWS ? static_cast<int64_t>(blockIdx.x) * D : at;
#pragma unroll
    for (int k = 0; k < MAXE; ++k) {
        const int i = threadIdx.x + k * NT;
        if (i < D) X[out + i] = __float2bfloat16_rn(__fmul_rn(bf(W[i]), rbf(__fmul_rn(x[k], inv))));
    }
}

// Block a row, warp a head: q|k|v rotated by the bf16 CS/SN tables at POS (torch's three roundings), q times QS[p].
extern "C" __global__ void __launch_bounds__(NT) tf_nd_rope(const __nv_bfloat16* __restrict__ QKV, const int* __restrict__ POS,
                                                              const __nv_bfloat16* __restrict__ CS, const __nv_bfloat16* __restrict__ SN,
                                                              const __nv_bfloat16* __restrict__ QS, __nv_bfloat16* __restrict__ Q,
                                                              __nv_bfloat16* __restrict__ K, __nv_bfloat16* __restrict__ V, int H, int KV) {
    constexpr int D = 128, HALF = 64;
    const int64_t t = blockIdx.x;
    const int lane = threadIdx.x & 31, heads = H + 2 * KV;
    const int64_t p = POS[t];
    const float qs = bf(QS[p]);
    for (int h = threadIdx.x >> 5; h < heads; h += NT / 32) {
        const __nv_bfloat16* src = QKV + (t * heads + h) * D;
        if (h >= H + KV) {
            const uint2* s2 = reinterpret_cast<const uint2*>(src);
            reinterpret_cast<uint2*>(V + (t * KV + h - H - KV) * D)[lane] = s2[lane];
            continue;
        }
        __nv_bfloat16* dst = h < H ? Q + (t * H + h) * D : K + (t * KV + h - H) * D;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = lane + 32 * j;  // i < HALF: the pair (i, i + HALF)
            const float a = bf(src[i]), b = bf(src[i + HALF]);
            const float c0 = bf(CS[p * D + i]), s0 = bf(SN[p * D + i]);
            const float c1 = bf(CS[p * D + i + HALF]), s1 = bf(SN[p * D + i + HALF]);
            // q * cos + rotate_half(q) * sin, each product and the sum rounded to bf16
            float lo = rbf(__fadd_rn(rbf(__fmul_rn(a, c0)), rbf(__fmul_rn(-b, s0))));
            float hi = rbf(__fadd_rn(rbf(__fmul_rn(b, c1)), rbf(__fmul_rn(a, s1))));
            if (h < H) {
                lo = rbf(__fmul_rn(lo, qs));
                hi = rbf(__fmul_rn(hi, qs));
            }
            dst[i] = __float2bfloat16_rn(lo);
            dst[i + HALF] = __float2bfloat16_rn(hi);
        }
    }
}

// Thread a (position, frequency): torch's rotary tables on the device (cosf, sinf, logf), each rounded to bf16 once.
extern "C" __global__ void __launch_bounds__(NT) tf_nd_rope_table(const float* __restrict__ INV, __nv_bfloat16* __restrict__ CS,
                                                                    __nv_bfloat16* __restrict__ SN, __nv_bfloat16* __restrict__ QS,
                                                                    int P, int half, float att, float beta, float orig) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * NT + threadIdx.x;
    if (i >= static_cast<int64_t>(P) * half) return;
    const int p = static_cast<int>(i / half), f = static_cast<int>(i % half);
    const float ang = __fmul_rn(static_cast<float>(p), INV[f]);
    const __nv_bfloat16 c = __float2bfloat16_rn(__fmul_rn(cosf(ang), att));
    const __nv_bfloat16 s = __float2bfloat16_rn(__fmul_rn(sinf(ang), att));
    const int64_t row = static_cast<int64_t>(p) * 2 * half;
    CS[row + f] = c;
    CS[row + half + f] = c;
    SN[row + f] = s;
    SN[row + half + f] = s;
    if (f == 0) QS[p] = __float2bfloat16_rn(__fadd_rn(1.0f, __fmul_rn(beta, logf(__fadd_rn(1.0f, floorf(__fdiv_rn(static_cast<float>(p), orig)))))));
}

// Block (row, column block): out = bf16(bf16(silu(gate)) * up) from G rows gate | up.
extern "C" __global__ void __launch_bounds__(NT) tf_nd_silu_mul(const __nv_bfloat16* __restrict__ G, __nv_bfloat16* __restrict__ O, int F) {
    const int64_t t = blockIdx.x;
    const int i = blockIdx.y * NT + threadIdx.x;
    if (i >= F) return;
    const float s = rbf(tf_silu(bf(G[t * 2 * F + i])));
    O[t * F + i] = __float2bfloat16_rn(__fmul_rn(s, bf(G[t * 2 * F + F + i])));
}

// Block a candidate: out = bf16(dot(normed row ROW[j], head row CAND[j])) widened to fp32, the reference's logit.
extern "C" __global__ void __launch_bounds__(NT) tf_nd_readout(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ E,
                                                                 const int* __restrict__ CAND, const int* __restrict__ ROW,
                                                                 float* __restrict__ O, int D) {
    __shared__ float red[NT / 32];
    const int64_t row = CAND[blockIdx.x], x = ROW[blockIdx.x];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < D; i += NT) acc = __fmaf_rn(bf(X[x * D + i]), bf(E[row * D + i]), acc);
    const float s = tf_common::block_sum_serial(acc, red);
    if (threadIdx.x == 0) O[blockIdx.x] = rbf(s);
}

namespace tf_prefill_attention {

// One segment's rows over its trunk's p0 keys and its own W rows (no mask): the bidirectional pattn body.
template <int D, int WARPS, int HPC, int NS>
__device__ __forceinline__ void
nd_rows(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
        __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK, int G, float scale, int first, int skip) {
    constexpr bool causal = false;
    constexpr const int* PT = nullptr;  // contiguous keys
    constexpr long long PS = 0;
    constexpr int PTOK = 1;
    constexpr bool P256 = false, HPAGED = false, F8 = false, HM = false;  // bf16 keys, row-major
    constexpr bool IDS = false;
    constexpr int PN = 0;
    constexpr int CAP = 0;
    const float *ks = nullptr, *vs = nullptr;
    const int HO = H;
    auto first_row = [=] { return first; };
#include "prefill_attention_rows.cuh"
}

// Packed segments: SEG[s] = (row0, rows, trunk row0, trunk rows); TILE[b] = (segment, first row); keys trunk ++ own.
template <int D, int WARPS, int HPC, int NS>
__global__ void __launch_bounds__(32 * WARPS, 1)
nd_seg_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
              __nv_bfloat16* __restrict__ out, const int4* __restrict__ SEG, const int2* __restrict__ TILE, int H, int HK, int G,
              float scale) {
    const int2 t = TILE[blockIdx.x];
    const int4 s = SEG[t.x];
    const int64_t at = (int64_t)s.x * H * D, kat = (int64_t)s.z * HK * D;
    nd_rows<D, WARPS, HPC, NS>(q + at, kc + kat, vc + kat, out + at, s.w, s.y, H, HK, G, scale, t.y, s.x - s.z - s.w);
}

template __global__ void nd_seg_kernel<128, 8, 4, 8>(const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
                                                      const __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__,
                                                      const int4* __restrict__, const int2* __restrict__, int, int, int, float);

}  // namespace tf_prefill_attention
