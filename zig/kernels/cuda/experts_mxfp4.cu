// Ours: grouped MXFP4 experts read as stored, each weight decoded to bf16 in registers, then experts_bf16's chain.

#include <cuda_bf16.h>
#include <stdint.h>

#include "common/fp_pairs.cuh"
#include "experts.cuh"

namespace tf_mxfp4_experts {

// A group's lane halves lo (codes 2t, 2t + 1) and hi (8 + 2t, 9 + 2t) under its E8M0 scale s, exact in bf16.
__device__ __forceinline__ uint4 decoded(uint32_t lo, uint32_t hi, uint32_t s) {
  const uint32_t sb = s ? s << 7 : 0x40u;  // bf16 2^(s - 127); 0 is 2^-127
  const uint32_t scale = sb | sb << 16;
  const uint32_t a = lo | lo << 12, b = hi | hi << 12;  // nibbles 0, 2 in the low half, 1, 3 in the high half
  uint4 w;
  w.x = tf_common::mul2(tf_common::fp4pair(a, 0), scale);
  w.y = tf_common::mul2(tf_common::fp4pair(a, 8), scale);
  w.z = tf_common::mul2(tf_common::fp4pair(b, 0), scale);
  w.w = tf_common::mul2(tf_common::fp4pair(b, 8), scale);
  return w;
}

// A row's weights at columns c..c+3 and c+16..c+19 (c = 32g + 4t), as experts_bf16's pack lays them, exact in bf16.
__device__ __forceinline__ uint4 weights(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int g, int t) {
  const uint32_t lo = __ldg(reinterpret_cast<const uint16_t*>(codes + 16 * g + 2 * t));
  const uint32_t hi = __ldg(reinterpret_cast<const uint16_t*>(codes + 16 * g + 8 + 2 * t));
  return decoded(lo, hi, __ldg(scales + g));
}

// experts_bf16's body with W read as stored: codes [E][M][N][K/2] bytes, scales [E][M][N][K/32] E8M0 (M 2: gate, up).
template <int EPI, int M, int RT, int WARPS>
__device__ __forceinline__ void body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                     const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int KG,
                                     int NB, const int* __restrict__ items, const int* __restrict__ counts,
                                     const int* __restrict__ members, void* __restrict__ out, int N, int skip,
                                     float beta, float lin) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint8_t* wc[M][NTW];
    const uint8_t* ws[M][NTW];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const size_t row = ((size_t)e * M + m) * N + cb * COLS + 8 * j + gq;
        wc[m][j] = codes + row * (size_t)KG * 16;
        ws[m][j] = scales + row * (size_t)KG;
      }
    for (int r0 = 0; r0 < cnt; r0 += 16 * RT) {
      bool v[RT][2];
      int pr[RT][2];
      const __nv_bfloat16* x[RT][2];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + 16 * r + gq + 8 * h;
          v[r][h] = i < cnt;
          pr[r][h] = v[r][h] ? __ldg(members + first + i) : 0;
          x[r][h] = X + (size_t)(slots ? pr[r][h] / slots : pr[r][h]) * x_stride + 4 * t;
        }
      float acc[M][RT][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
          for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
      const uint2 zero = make_uint2(0u, 0u);
      for (int g = 0; g < KG; ++g) {
        uint4 w[M][NTW];
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int j = 0; j < NTW; ++j) w[m][j] = weights(wc[m][j], ws[m][j], g, t);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          uint2 xa[2], xb[2];
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            xa[q] = v[r][0] ? __ldg(reinterpret_cast<const uint2*>(x[r][0] + 32 * g + 16 * q)) : zero;
            xb[q] = v[r][1] ? __ldg(reinterpret_cast<const uint2*>(x[r][1] + 32 * g + 16 * q)) : zero;
          }
#pragma unroll
          for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
              for (int j = 0; j < NTW; ++j)
                mma(acc[m][r][j], xa[q].x, xb[q].x, xa[q].y, xb[q].y, q ? w[m][j].z : w[m][j].x,
                    q ? w[m][j].w : w[m][j].y);
        }
      }
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        if constexpr (M == 2)
          epilogue_situ<RT>(acc, r, out, N, cb * COLS + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1], beta, lin);
        else
          epilogue<EPI, 1, RT>(acc, r, out, N, cb * COLS + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1], 0.f);
      }
    }
  }
}

// body's prompt rows, a warp's next four groups of weights copied into one of two shared stages while the other's run.
template <int EPI, int M, int RT>
__device__ __forceinline__ void staged(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                       const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int KG,
                                       int NB, const int* __restrict__ items, const int* __restrict__ counts,
                                       const int* __restrict__ members, void* __restrict__ out, int N, int skip,
                                       float beta, float lin) {
  constexpr int WARPS = 4, ROWS = M * COLS, COPIES = ROWS * 4 / 32;
  __shared__ __align__(16) uint8_t wbuf[WARPS][2][ROWS * 64];
  __shared__ uint32_t sbuf[WARPS][2][ROWS];
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3, wi = threadIdx.x >> 5;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x * WARPS + wi; unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint8_t* cg[COPIES];  // each of the lane's copies: its row's chunk at group 0, and where it lands
    int co[COPIES];
#pragma unroll
    for (int i = 0; i < COPIES; ++i) {
      const int c = lane + 32 * i, row = c >> 2, part = c & 3;
      cg[i] = codes + (((size_t)e * M + row / COLS) * N + cb * COLS + row % COLS) * (size_t)KG * 16 + 16 * part;
      co[i] = row * 64 + 16 * (part ^ ((row >> 1) & 3));  // chunk k at k ^ ((r >> 1) & 3): a read's 8 rows, 8 banks
    }
    const uint8_t* sg[ROWS / 32];  // the scale rows lane and lane + 32
#pragma unroll
    for (int i = 0; i < ROWS / 32; ++i) {
      const int row = lane + 32 * i;
      sg[i] = scales + (((size_t)e * M + row / COLS) * N + cb * COLS + row % COLS) * (size_t)KG;
    }
    auto issue = [&](int g0, int st) {
#pragma unroll
      for (int i = 0; i < COPIES; ++i) tf_common::cp16(&wbuf[wi][st][co[i]], cg[i] + 16 * g0);
#pragma unroll
      for (int i = 0; i < ROWS / 32; ++i) tf_common::cp4(&sbuf[wi][st][lane + 32 * i], sg[i] + g0);
      tf_common::cp_commit();
    };
    for (int r0 = 0; r0 < cnt; r0 += 16 * RT) {
      bool v[RT][2];
      int pr[RT][2];
      const __nv_bfloat16* x[RT][2];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + 16 * r + gq + 8 * h;
          v[r][h] = i < cnt;
          pr[r][h] = v[r][h] ? __ldg(members + first + i) : 0;
          x[r][h] = X + (size_t)(slots ? pr[r][h] / slots : pr[r][h]) * x_stride + 4 * t;
        }
      float acc[M][RT][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
          for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
      const uint2 zero = make_uint2(0u, 0u);
      auto rows = [&](int g, uint2 (&a)[RT][2], uint2 (&b)[RT][2]) {
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            a[r][q] = v[r][0] ? __ldg(reinterpret_cast<const uint2*>(x[r][0] + 32 * g + 16 * q)) : zero;
            b[r][q] = v[r][1] ? __ldg(reinterpret_cast<const uint2*>(x[r][1] + 32 * g + 16 * q)) : zero;
          }
      };
      uint2 xa[RT][2], xb[RT][2];
      rows(0, xa, xb);
      issue(0, 0);
      for (int g0 = 0, st = 0; g0 < KG; g0 += 4, st ^= 1) {
        if (g0 + 4 < KG) {
          issue(g0 + 4, st ^ 1);
          tf_common::cp_wait<1>();
        } else {
          tf_common::cp_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int g = g0 + k;
          uint4 w[M][NTW];
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              const int row = m * COLS + 8 * j + gq;
              const uint8_t* ch = &wbuf[wi][st][row * 64 + 16 * (k ^ ((row >> 1) & 3))];
              const uint32_t lo = *reinterpret_cast<const uint16_t*>(ch + 2 * t);
              const uint32_t hi = *reinterpret_cast<const uint16_t*>(ch + 8 + 2 * t);
              w[m][j] = decoded(lo, hi, (sbuf[wi][st][row] >> (8 * k)) & 0xffu);
            }
          uint2 na[RT][2], nb[RT][2];
          rows(g + 1 < KG ? g + 1 : g, na, nb);  // the next group's rows, before this group's mma
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
              for (int m = 0; m < M; ++m)
#pragma unroll
                for (int j = 0; j < NTW; ++j)
                  mma(acc[m][r][j], xa[r][q].x, xb[r][q].x, xa[r][q].y, xb[r][q].y, q ? w[m][j].z : w[m][j].x,
                      q ? w[m][j].w : w[m][j].y);
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              xa[r][q] = na[r][q];
              xb[r][q] = nb[r][q];
            }
        }
        __syncwarp();
      }
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        if constexpr (M == 2)
          epilogue_situ<RT>(acc, r, out, N, cb * COLS + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1], beta, lin);
        else
          epilogue<EPI, 1, RT>(acc, r, out, N, cb * COLS + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1], 0.f);
      }
    }
  }
}

// A prompt entry's body: staged when its groups come in fours on 16-byte codes and 4-byte scales, else body's reads.
template <int EPI, int M, int RT, int WARPS>
__device__ __forceinline__ void prompt(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                       const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int KG,
                                       int NB, const int* __restrict__ items, const int* __restrict__ counts,
                                       const int* __restrict__ members, void* __restrict__ out, int N, int skip,
                                       float beta, float lin) {
  static_assert(WARPS == 4, "staged's shared stages are sized for four warps");
  if (KG % 4 == 0 && (reinterpret_cast<uintptr_t>(codes) & 15) == 0 && (reinterpret_cast<uintptr_t>(scales) & 3) == 0)
    staged<EPI, M, RT>(X, x_stride, slots, codes, scales, KG, NB, items, counts, members, out, N, skip, beta, lin);
  else
    body<EPI, M, RT, WARPS>(X, x_stride, slots, codes, scales, KG, NB, items, counts, members, out, N, skip, beta, lin);
}

}  // namespace tf_mxfp4_experts

// The two downs' decode (items of up to 16 pairs, body) and prompt (up to 64, prompt) entries, codes and scales.
#define TF_MXFP4_EXPERTS(NAME, FN, EPI, RT, WARPS)                                                                 \
  extern "C" __global__ void __launch_bounds__(WARPS * 32)                                                         \
      NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint8_t* __restrict__ codes,        \
           const uint8_t* __restrict__ scales, int KG, int NB, const int* __restrict__ items,                      \
           const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,         \
           int skip) {                                                                                              \
    tf_mxfp4_experts::FN<EPI, 1, RT, WARPS>(X, x_stride, slots, codes, scales, KG, NB, items, counts, members,      \
                                            out, N, skip, 0.f, 0.f);                                                \
  }
TF_MXFP4_EXPERTS(tf_mxfp4_experts_down_f32, body, 0, 1, 4)
TF_MXFP4_EXPERTS(tf_mxfp4_experts_down_bf16, body, 3, 1, 4)
TF_MXFP4_EXPERTS(tf_mxfp4_experts_prompt_down_f32, prompt, 0, 4, 4)
TF_MXFP4_EXPERTS(tf_mxfp4_experts_prompt_down_bf16, prompt, 3, 4, 4)

// The gated up's entries: gate and up as one stored pair, SiTU into bf16 rows; prompt tiles of 32 (two sums a column).
#define TF_MXFP4_EXPERTS_UP(NAME, FN, RT, WARPS)                                                                    \
  extern "C" __global__ void __launch_bounds__(WARPS * 32)                                                          \
      NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint8_t* __restrict__ codes,         \
           const uint8_t* __restrict__ scales, int KG, int NB, const int* __restrict__ items,                       \
           const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,          \
           int skip, float beta, float lin) {                                                                       \
    tf_mxfp4_experts::FN<4, 2, RT, WARPS>(X, x_stride, slots, codes, scales, KG, NB, items, counts, members,        \
                                          out, N, skip, beta, lin);                                                 \
  }
TF_MXFP4_EXPERTS_UP(tf_mxfp4_experts_up_situ, body, 1, 4)
TF_MXFP4_EXPERTS_UP(tf_mxfp4_experts_prompt_up_situ, prompt, 2, 4)
