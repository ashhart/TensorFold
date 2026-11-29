// GLM's MLP and MoE glue by hand: glue._topk and qmm._group_sums (SwiGLU: glm_swiglu.cuh; router dot: glm_glue_router).
#pragma once

#include "glm_pdl.cuh"

#include "common/reduce.cuh"
#include "glm_triton.cuh"

using namespace glm_triton;
#include "glm_swiglu.cuh"

TF_GLM_SWIGLU_512(tf_glm_swiglu_512, false)
TF_GLM_SWIGLU_64(tf_glm_swiglu_64, false)

// qmm._group_sums: row blockIdx.x's 64-input sums, 8 lanes a group of 8 consecutive inputs each, 16 groups a block.
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_group_sums(const __nv_bfloat16* x, float* xs, int64_t x_stride, int64_t kg) {
  glm_pdl::enter();
  const int64_t m = blockIdx.x, g = blockIdx.y * 16 + threadIdx.x / 8;
  float q[8];
  for (int j = 0; j < 8; ++j) q[j] = g < kg ? bf(x[m * x_stride + g * 64 + (threadIdx.x & 7) * 8 + j]) : 0.0f;
  const float s = glm_moe::group64<8>(q);
  if ((threadIdx.x & 7) == 0 && g < kg) xs[m * kg + g] = s;
}

namespace glm_moe {
// glue._topk for one warp and row: ties to the lower id, then the shared slot, unchanged in the fused launch.
__device__ __forceinline__ void select_row(const float* logits, const float* bias, int* pick, float* wts, float scale,
                                           int ne, int top_k, int norm, int* flat, int64_t r, int lane) {
  constexpr int MAXE = 16;  // 512 experts a row
  float score[MAXE], choice[MAXE];
  for (int i = 0; i < MAXE; ++i) {
    const int e = i * 32 + lane;
    score[i] = e < ne ? div_full(1.0f, exp_approx(0.0f - logits[r * ne + e]) + 1.0f) : 0.0f;
    choice[i] = e < ne ? score[i] + bias[e] : -INFINITY;
  }
  float total = 0.0f, mine = 0.0f;
  int mine_id = 0;
  for (int k = 0; k < top_k; ++k) {
    float mx = choice[0];
    for (int i = 1; i < MAXE; ++i) mx = fmaxf(mx, choice[i]);
    mx = tf_common::warp_max(mx);
    int id = 1 << 30;
    for (int i = MAXE - 1; i >= 0; --i)
      if (choice[i] == mx) id = i * 32 + lane;
    for (int o = 16; o > 0; o >>= 1) id = min(id, __shfl_xor_sync(0xffffffffu, id, o));
    float sk = 0.0f;
    for (int i = 0; i < MAXE; ++i)
      if (i * 32 + lane == id) {
        sk = score[i];
        choice[i] = -INFINITY;
      }
    sk = __shfl_sync(0xffffffffu, sk, id & 31);
    total = total + sk;
    if (lane == k) {
      mine = sk;
      mine_id = id;
    }
  }
  if (lane < top_k) {
    const float v = norm ? div_full(mine, total + 1e-20f) : mine;
    pick[r * (top_k + 1) + lane] = mine_id;
    if (flat) flat[r * top_k + lane] = mine_id;
    wts[r * (top_k + 1) + lane] = __fmul_rn(v, scale);
  } else if (lane == top_k) {
    pick[r * (top_k + 1) + lane] = ne;
    wts[r * (top_k + 1) + lane] = 1.0f;
  }
}

// experts.cu's one-block plan at 128 threads: expert order, item order and row-major member order are integer-exact.
__device__ __forceinline__ void small_plan(const int* picks, int pairs, int experts, int tile, int* members, int* items,
                                           int* counts) {
  __shared__ int pk[1024], cnt[1024], off[1024];
  const int tid = threadIdx.x;
  for (int e = tid; e < 1024; e += 128) cnt[e] = 0;
  __syncthreads();
  for (int p = tid; p < pairs; p += 128) {
    const int e = picks[p];
    pk[p] = e;
    if (e >= 0 && e < experts) atomicAdd(cnt + e, 1);
  }
  __syncthreads();
  if (tid == 0) {
    int first = 0, item = 0, used = 0;
    for (int e = 0; e < experts; ++e) {
      const int c = cnt[e], tiles = (c + tile - 1) / tile;
      off[e] = first;
      for (int j = 0; j < tiles; ++j) {
        items[3 * item] = e;
        items[3 * item + 1] = first + tile * j;
        items[3 * item + 2] = min(tile, c - tile * j);
        ++item;
      }
      first += c;
      used += c > 0;
    }
    counts[0] = item;
    counts[1] = used;
  }
  __syncthreads();
  for (int p = tid; p < pairs; p += 128) {
    const int e = pk[p];
    if (e < 0 || e >= experts) continue;
    int rank = 0;
    for (int q = 0; q < p; ++q) rank += pk[q] == e;
    members[off[e] + rank] = p;
  }
}
}  // namespace glm_moe

extern "C" __global__ void __launch_bounds__(32)
    tf_glm_topk(const float* logits, const float* bias, int* pick, float* wts, float scale, int ne, int top_k,
                int norm, int* flat) {
  glm_pdl::enter();
  glm_moe::select_row(logits, bias, pick, wts, scale, ne, top_k, norm, flat, blockIdx.x, threadIdx.x);
}
