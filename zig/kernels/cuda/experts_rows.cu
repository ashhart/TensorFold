// experts.cu's decode expert kernel over up to 16 * RT pair rows a warp; a row's bits do not depend on its window.

#include <cuda_bf16.h>
#include <stdint.h>

#include "experts.cuh"

namespace tf_experts_rows {

__device__ __forceinline__ uint4 ld_w(const uint4* p) { return tf_common::ld_nc(p); }

__device__ __forceinline__ uint4 ld_x(const __nv_bfloat16* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }

// experts.cu's group_sum: a lane's 8 inputs a row in order, then the quad's partners.
template <int XV>
__device__ __forceinline__ float group_sum(const uint4 (&v)[XV]) {
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < XV; ++c)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t u = comp(v[c], i);
      s += lo_f(u);
      s += hi_f(u);
    }
  s += __shfl_xor_sync(0xffffffffu, s, 1);
  s += __shfl_xor_sync(0xffffffffu, s, 2);
  return s;
}

template <int GS, int M, int EPI, int RT, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
    expert_rows(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W, int KG,
                int NB, const int* __restrict__ items, const int* __restrict__ counts,
                const int* __restrict__ members, void* __restrict__ out, int N, float limit) {
  using G = Geo<GS>;
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    bool v0[RT], v1[RT];
    int pr0[RT], pr1[RT];
    const __nv_bfloat16* x0[RT];
    const __nv_bfloat16* x1[RT];
    int nt = 0;                                  // row tiles of 16 this item fills
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      v0[r] = 16 * r + gq < cnt;
      v1[r] = 16 * r + gq + 8 < cnt;
      pr0[r] = v0[r] ? __ldg(members + first + 16 * r + gq) : 0;
      pr1[r] = v1[r] ? __ldg(members + first + 16 * r + gq + 8) : 0;
      const int r0 = slots ? pr0[r] / slots : pr0[r], r1 = slots ? pr1[r] / slots : pr1[r];
      x0[r] = X + (size_t)r0 * x_stride + t * (GS / 4);
      x1[r] = X + (size_t)r1 * x_stride + t * (GS / 4);
      if (16 * r < cnt) nt = r + 1;
    }
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * G::BLOCK);
    float acc[M][RT][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    for (int g = 0; g < KG; ++g) {
      const uint4* b = blk + (size_t)g * (M * G::BLOCK);
      uint4 w[M][G::WV], sb[M][G::SBV];
#pragma unroll
      for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int c = 0; c < G::WV; ++c) w[m][c] = ld_w(b + m * G::BLOCK + c * 32 + lane);
#pragma unroll
        for (int c = 0; c < G::SBV; ++c) sb[m][c] = ld_w(b + m * G::BLOCK + 32 * G::WV + t * G::SBV + c);
      }
      const int k0 = g * GS;
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        if (r >= nt) break;
        uint4 xa[G::XV], xb[G::XV];
#pragma unroll
        for (int c = 0; c < G::XV; ++c) {
          xa[c] = v0[r] ? ld_x(x0[r] + k0 + 8 * c) : zero;
          xb[c] = v1[r] ? ld_x(x1[r] + k0 + 8 * c) : zero;
        }
        const float xsa = group_sum<G::XV>(xa);
        const float xsb = group_sum<G::XV>(xb);
#pragma unroll
        for (int m = 0; m < M; ++m) {
          float p[NTW][4];
#pragma unroll
          for (int j = 0; j < NTW; ++j) p[j][0] = p[j][1] = p[j][2] = p[j][3] = 0.f;
#pragma unroll
          for (int ks = 0; ks < G::KS; ++ks) {
            const uint32_t a0 = comp(xa[ks >> 1], 2 * (ks & 1));
            const uint32_t a2 = comp(xa[ks >> 1], 2 * (ks & 1) + 1);
            const uint32_t a1 = comp(xb[ks >> 1], 2 * (ks & 1));
            const uint32_t a3 = comp(xb[ks >> 1], 2 * (ks & 1) + 1);
            const int sh = (ks & 1) ? 8 : 0;
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              const int wi = j * (GS / 32) + (ks >> 1);
              const uint32_t word = comp(w[m][wi >> 2], wi & 3);
              mma(p[j], a0, a1, a2, a3, nib2(word, sh), nib2(word, sh + 4));
            }
          }
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const uint32_t sp = comp(sb[m][j >> 2], j & 3);
            const uint32_t bp = comp(sb[m][(NTW + j) >> 2], (NTW + j) & 3);
            const float s0 = lo_f(sp), s1 = hi_f(sp), b0 = lo_f(bp), b1 = hi_f(bp);
            float(&a)[4] = acc[m][r][j];
            a[0] = fmaf(xsa, b0, fmaf(p[j][0], s0, a[0]));
            a[1] = fmaf(xsa, b1, fmaf(p[j][1], s1, a[1]));
            if (v1[r]) {
              a[2] = fmaf(xsb, b0, fmaf(p[j][2], s0, a[2]));
              a[3] = fmaf(xsb, b1, fmaf(p[j][3], s1, a[3]));
            }
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      if (r >= nt) break;
      epilogue<EPI, M, RT>(acc, r, out, N, cb * COLS + 2 * t, pr0[r], pr1[r], v0[r], v1[r], limit);
    }
  }
}

template <int GS, int M, int EPI, int RT, int WARPS>
__device__ __forceinline__ void expert_rows_idx_body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                                     const uint4* __restrict__ W, const uint32_t* __restrict__ table,
                                                     int KG, int NB, const int* __restrict__ items,
                                                     const int* __restrict__ counts, const int* __restrict__ members,
                                                     void* __restrict__ out, int N, float limit) {
  using G = Geo<GS>;
  constexpr int BLOCK_IDX = 32 * G::WV + 4;
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    bool v0[RT], v1[RT];
    int pr0[RT], pr1[RT];
    const __nv_bfloat16* x0[RT];
    const __nv_bfloat16* x1[RT];
    int nt = 0;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      v0[r] = 16 * r + gq < cnt;
      v1[r] = 16 * r + gq + 8 < cnt;
      pr0[r] = v0[r] ? __ldg(members + first + 16 * r + gq) : 0;
      pr1[r] = v1[r] ? __ldg(members + first + 16 * r + gq + 8) : 0;
      const int r0 = slots ? pr0[r] / slots : pr0[r], r1 = slots ? pr1[r] / slots : pr1[r];
      x0[r] = X + (size_t)r0 * x_stride + t * (GS / 4);
      x1[r] = X + (size_t)r1 * x_stride + t * (GS / 4);
      if (16 * r < cnt) nt = r + 1;
    }
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK_IDX);
    float acc[M][RT][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    for (int g = 0; g < KG; ++g) {
      const uint4* b = blk + (size_t)g * (M * BLOCK_IDX);
      uint4 w[M][G::WV], ix[M];
#pragma unroll
      for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int c = 0; c < G::WV; ++c) w[m][c] = ld_w(b + m * BLOCK_IDX + c * 32 + lane);
        ix[m] = ld_w(b + m * BLOCK_IDX + 32 * G::WV + t);
      }
      const int k0 = g * GS;
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        if (r >= nt) break;
        uint4 xa[G::XV], xb[G::XV];
#pragma unroll
        for (int c = 0; c < G::XV; ++c) {
          xa[c] = v0[r] ? ld_x(x0[r] + k0 + 8 * c) : zero;
          xb[c] = v1[r] ? ld_x(x1[r] + k0 + 8 * c) : zero;
        }
        const float xsa = group_sum<G::XV>(xa);
        const float xsb = group_sum<G::XV>(xb);
#pragma unroll
        for (int m = 0; m < M; ++m) {
          float p[NTW][4];
#pragma unroll
          for (int j = 0; j < NTW; ++j) p[j][0] = p[j][1] = p[j][2] = p[j][3] = 0.f;
#pragma unroll
          for (int ks = 0; ks < G::KS; ++ks) {
            const uint32_t a0 = comp(xa[ks >> 1], 2 * (ks & 1));
            const uint32_t a2 = comp(xa[ks >> 1], 2 * (ks & 1) + 1);
            const uint32_t a1 = comp(xb[ks >> 1], 2 * (ks & 1));
            const uint32_t a3 = comp(xb[ks >> 1], 2 * (ks & 1) + 1);
            const int sh = (ks & 1) ? 8 : 0;
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              const int wi = j * (GS / 32) + (ks >> 1);
              const uint32_t word = comp(w[m][wi >> 2], wi & 3);
              mma(p[j], a0, a1, a2, a3, nib2(word, sh), nib2(word, sh + 4));
            }
          }
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const uint32_t ip = comp(ix[m], j);
            const uint32_t p0 = __ldg(table + (ip & 0xFFFFu));
            const uint32_t p1 = __ldg(table + (ip >> 16));
            const float s0 = lo_f(p0), b0 = hi_f(p0), s1 = lo_f(p1), b1 = hi_f(p1);
            float(&a)[4] = acc[m][r][j];
            a[0] = fmaf(xsa, b0, fmaf(p[j][0], s0, a[0]));
            a[1] = fmaf(xsa, b1, fmaf(p[j][1], s1, a[1]));
            if (v1[r]) {
              a[2] = fmaf(xsb, b0, fmaf(p[j][2], s0, a[2]));
              a[3] = fmaf(xsb, b1, fmaf(p[j][3], s1, a[3]));
            }
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      if (r >= nt) break;
      epilogue<EPI, M, RT>(acc, r, out, N, cb * COLS + 2 * t, pr0[r], pr1[r], v0[r], v1[r], limit);
    }
  }
}

}  // namespace tf_experts_rows

extern "C" __global__ void __launch_bounds__(128)
tf_expert_rows_idx_up(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                      const uint32_t* __restrict__ table, int KG, int NB, const int* __restrict__ items,
                      const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                      float limit) {
  tf_experts_rows::expert_rows_idx_body<32, 2, 2, 2, 4>(X, x_stride, slots, W, table, KG, NB, items, counts, members,
                                                        out, N, limit);
}

extern "C" __global__ void __launch_bounds__(128)
tf_expert_rows_idx_down(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                        const uint32_t* __restrict__ table, int KG, int NB, const int* __restrict__ items,
                        const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                        float limit) {
  tf_experts_rows::expert_rows_idx_body<32, 1, 0, 2, 4>(X, x_stride, slots, W, table, KG, NB, items, counts, members,
                                                        out, N, limit);
}

__device__ __forceinline__ uint32_t tf_idx_shuffle(uint32_t w) {
  uint32_t even = w & 0x0F0F0F0Fu, odd = (w >> 4) & 0x0F0F0F0Fu;
  even = (even | (even >> 4)) & 0x00FF00FFu;
  odd = (odd | (odd >> 4)) & 0x00FF00FFu;
  even = (even | (even >> 8)) & 0x0000FFFFu;
  odd = (odd | (odd >> 8)) & 0x0000FFFFu;
  return even | (odd << 16);
}

extern "C" __global__ void __launch_bounds__(144)
tf_experts_pack_idx32(const uint32_t* __restrict__ words, const uint16_t* __restrict__ indices,
                      uint32_t* __restrict__ out, int n, int k8, int kg, int nb, int m, int mi) {
  constexpr int WORDS = 128;
  const int g = blockIdx.x, b = blockIdx.y, e = blockIdx.z, i = threadIdx.x;
  uint32_t* dst = out + ((((static_cast<int64_t>(e) * nb + b) * kg + g) * m) + mi) * (WORDS + 16);
  if (i < WORDS) {
    const int row = i / 4, kk = i % 4;
    const int t = row / 8, r = row % 8;
    const uint32_t w = words[(static_cast<int64_t>(e) * n + b * 32 + row) * k8 + g * 4 + kk];
    const int f = (t * 8 + r) * 4 + kk;
    dst[(f / 128) * 128 + (f % 32) * 4 + (f / 32) % 4] = tf_idx_shuffle(w);
  } else {
    const int s = i - WORDS;
    const int p = s / 4, t = s % 4;
    const int64_t at = (static_cast<int64_t>(e) * n + b * 32 + t * 8 + p * 2) * kg + g;
    dst[WORDS + s] = static_cast<uint32_t>(indices[at]) | (static_cast<uint32_t>(indices[at + kg]) << 16);
  }
}

// Groups of 32, two row tiles (32 rows) a warp: SwiGLU gate and up together (epilogue 2), down to fp32 (epilogue 0).
template __global__ void tf_experts_rows::expert_rows<32, 2, 2, 2, 4>(const __nv_bfloat16* __restrict__, int, int,
    const uint4* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__,
    void* __restrict__, int, float);
template __global__ void tf_experts_rows::expert_rows<32, 1, 0, 2, 4>(const __nv_bfloat16* __restrict__, int, int,
    const uint4* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__,
    void* __restrict__, int, float);
