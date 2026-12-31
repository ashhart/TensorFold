// LLaDA3 CUDA helpers in ling_glue: 2560-wide BF16 RMSNorm and vocab logit masking (-inf in BF16).
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

namespace ling_llada3 {
__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ bool packed8(const void* p, int64_t stride) {
  return ((reinterpret_cast<uintptr_t>(p) | static_cast<uintptr_t>(stride * 2)) & 15u) == 0;
}

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float* v, bool vec) {
  if (vec) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = bf(h[j]);
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = bf(p[j]);
  }
}

__device__ __forceinline__ void store8(__nv_bfloat16* p, const __nv_bfloat16* o, bool vec) {
  if (vec) {
    uint4 u;
    __nv_bfloat16* h = reinterpret_cast<__nv_bfloat16*>(&u);
#pragma unroll
    for (int j = 0; j < 8; ++j) h[j] = o[j];
    *reinterpret_cast<uint4*>(p) = u;
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] = o[j];
  }
}
}  // namespace ling_llada3

// Row-invariant BF16 RMSNorm for D = 2560 (8 warps, 2 passes x 8 elems/thread = 4096 tile; 2560 live).
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_rmsnorm_2560(const __nv_bfloat16* __restrict__ x, int64_t x_stride,
                         const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
                         int64_t o_stride, float eps) {
  constexpr int D = 2560;
  constexpr int TILE = 2048;
  __shared__ float smem[8];
  const int64_t r = blockIdx.x;
  const int t = threadIdx.x;
  const bool xv = ling_llada3::packed8(x, x_stride);
  const bool wv = ling_llada3::packed8(w, 0);
  const bool ov = ling_llada3::packed8(out, o_stride);
  float v[16];
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int d = rep * TILE + t * 8;
    if (d < D) {
      ling_llada3::load8(x + r * x_stride + d, v + rep * 8, xv);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) v[rep * 8 + j] = 0.0f;
    }
  }
  float acc = __fmul_rn(v[0], v[0]);
#pragma unroll
  for (int k = 1; k < 16; ++k) acc = __fmaf_rn(v[k], v[k], acc);
  for (int off = 16; off > 0; off >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
  if ((t & 31) == 0) smem[t >> 5] = acc;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int warp = 0; warp < 8; ++warp) total = __fadd_rn(total, smem[warp]);
  const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(eps, __fdiv_rn(total, static_cast<float>(D)))));
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int d = rep * TILE + t * 8;
    if (d >= D) continue;
    float wf[8];
    __nv_bfloat16 o[8];
    ling_llada3::load8(w + d, wf, wv);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o[j] = __float2bfloat16_rn(__fmul_rn(wf[j], ling_llada3::rbf(__fmul_rn(rinv, v[rep * 8 + j]))));
    }
    ling_llada3::store8(out + r * o_stride + d, o, ov);
  }
}

// Mask invalid tail vocab slots [valid_vocab, vocab) and mask_token to BF16 -inf (0xFF80) in place.
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_mask_vocab(uint16_t* __restrict__ logits, int64_t rows, int64_t vocab,
                       int64_t valid_vocab, int64_t mask_token) {
  const int64_t r = blockIdx.y;
  if (r >= rows || valid_vocab < 0 || valid_vocab > vocab) return;
  const int64_t tail = vocab - valid_vocab;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < tail) {
    logits[r * vocab + valid_vocab + idx] = 0xFF80u;
  } else if (mask_token >= 0 && mask_token < vocab && idx == tail) {
    logits[r * vocab + mask_token] = 0xFF80u;
  }
}

namespace ling_llada3 {
__device__ __forceinline__ float sigmoidf_s(float x) {
  const float e = expf(-fabsf(x));
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
}  // namespace ling_llada3

// Read-only 2-pass BiKDA over T <= 16 preview rows: fwd from state_in + rev from 0 (read before update).
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_bikda(int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off,
                  const __nv_bfloat16* __restrict__ A, int a_stride,
                  const __nv_bfloat16* __restrict__ G, int g_stride,
                  const __nv_bfloat16* __restrict__ cs, const float* __restrict__ cw_l,
                  const float* __restrict__ cw_r, const float* __restrict__ state_in,
                  const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                  const __nv_bfloat16* __restrict__ norm_w, float eps, float lower, int rows,
                  __nv_bfloat16* __restrict__ out) {
  constexpr int D = 128;
  constexpr int MAX_T = 16;
  if (rows <= 0 || rows > MAX_T) return;

  __shared__ float o_fwd[MAX_T][D];
  __shared__ __nv_bfloat16 q_buf[MAX_T][D];
  __shared__ __nv_bfloat16 k_buf[MAX_T][D];
  __shared__ __nv_bfloat16 v_buf[MAX_T][D];
  __shared__ float a_buf[MAX_T][D];
  __shared__ float beta_buf[MAX_T];
  __shared__ float part[8];

  const int h = blockIdx.x;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int W = H * D;
  const int C = 3 * W;

  float st[16][4];
  const size_t sbase = static_cast<size_t>(h) * D * D;
#pragma unroll
  for (int j = 0; j < 16; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      st[j][i] = state_in[sbase + static_cast<size_t>(warp * 16 + j) * D + lane * 4 + i];

  const float decay_rate = expf(a_log[h]);
  const int nch = (t < 128) ? 2 : 1;

  // Pass 1: forward scan (read AFTER update), caching conv/gate values for Pass 2.
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < nch; ++c) {
      const int lc = t + 256 * c;
      const int ch = (lc / D) * W + h * D + (lc % D);
      float acc_l = 0.0f;
#pragma unroll
      for (int tap = 0; tap < 4; ++tap) {
        const int src = r + tap - 3;
        const float xv = (src < 0)
            ? ling_llada3::bf(cs[static_cast<size_t>(src + 3) * C + ch])
            : ling_llada3::bf(P[static_cast<size_t>(src) * p_stride + ch]);
        acc_l = fmaf(xv, cw_l[static_cast<size_t>(ch) * 4 + tap], acc_l);
      }
      float acc_r = 0.0f;
#pragma unroll
      for (int tap = 0; tap < 3; ++tap) {
        const int src = r + tap + 1;
        const float xv = (src < rows)
            ? ling_llada3::bf(P[static_cast<size_t>(src) * p_stride + ch])
            : 0.0f;
        acc_r = fmaf(xv, cw_r[static_cast<size_t>(ch) * 3 + tap], acc_r);
      }
      const float z = acc_l + acc_r;
      const __nv_bfloat16 act = __float2bfloat16_rn(z * ling_llada3::sigmoidf_s(z));
      if (lc < D) q_buf[r][lc] = act;
      else if (lc < 2 * D) k_buf[r][lc - D] = act;
      else v_buf[r][lc - 2 * D] = act;
    }
    if (t < D) {
      const float g = ling_llada3::bf(A[static_cast<size_t>(r) * a_stride + h * D + t]) + dt_bias[h * D + t];
      a_buf[r][t] = expf(lower * ling_llada3::sigmoidf_s(decay_rate * g));
    }
    if (t == 0) {
      beta_buf[r] = ling_llada3::rbf(ling_llada3::sigmoidf_s(
          ling_llada3::bf(P[static_cast<size_t>(r) * p_stride + b_off + h])));
    }
    __syncthreads();

    float qn[4], kn[4], av[4], ss_q = 0.0f, ss_k = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qn[i] = ling_llada3::bf(q_buf[r][lane * 4 + i]);
      kn[i] = ling_llada3::bf(k_buf[r][lane * 4 + i]);
      av[i] = a_buf[r][lane * 4 + i];
      ss_q = fmaf(qn[i], qn[i], ss_q);
      ss_k = fmaf(kn[i], kn[i], ss_k);
    }
    const float rq = sqrtf(ling_llada3::warp_sum_f(ss_q) + 1e-6f);
    const float rk = sqrtf(ling_llada3::warp_sum_f(ss_k) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qn[i] = qn[i] / rq * 0.08838834764831845f;
      kn[i] = kn[i] / rk;
    }
    const float b_r = beta_buf[r];
    for (int j = 0; j < 16; ++j) {
      float p = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) p = fmaf(st[j][i] * av[i], kn[i], p);
      const float uj = (ling_llada3::bf(v_buf[r][warp * 16 + j]) - ling_llada3::warp_sum_f(p)) * b_r;
      float oq = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        st[j][i] = fmaf(kn[i], uj, st[j][i] * av[i]);
        oq = fmaf(st[j][i], qn[i], oq);
      }
      const float val = ling_llada3::warp_sum_f(oq);
      if (lane == 0) o_fwd[r][warp * 16 + j] = val;
    }
  }
  __syncthreads();

  // Pass 2: reverse scan from zero state (read BEFORE update), combine + gated RMSNorm.
#pragma unroll
  for (int j = 0; j < 16; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) st[j][i] = 0.0f;

  for (int step = 0; step < rows; ++step) {
    const int r = rows - 1 - step;
    float qn[4], kn[4], av[4], ss_q = 0.0f, ss_k = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qn[i] = ling_llada3::bf(q_buf[r][lane * 4 + i]);
      kn[i] = ling_llada3::bf(k_buf[r][lane * 4 + i]);
      av[i] = a_buf[r][lane * 4 + i];
      ss_q = fmaf(qn[i], qn[i], ss_q);
      ss_k = fmaf(kn[i], kn[i], ss_k);
    }
    const float rq = sqrtf(ling_llada3::warp_sum_f(ss_q) + 1e-6f);
    const float rk = sqrtf(ling_llada3::warp_sum_f(ss_k) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qn[i] = qn[i] / rq * 0.08838834764831845f;
      kn[i] = kn[i] / rk;
    }
    const float b_r = beta_buf[r];
    float ss = 0.0f;
    for (int j = 0; j < 16; ++j) {
      float pr = 0.0f, pk = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        pr = fmaf(st[j][i], qn[i], pr);
        pk = fmaf(st[j][i] * av[i], kn[i], pk);
      }
      const float oj = ling_llada3::rbf(o_fwd[r][warp * 16 + j] + ling_llada3::warp_sum_f(pr));
      if (lane == 0) o_fwd[r][warp * 16 + j] = oj;
      ss = fmaf(oj, oj, ss);
      const float uj = (ling_llada3::bf(v_buf[r][warp * 16 + j]) - ling_llada3::warp_sum_f(pk)) * b_r;
#pragma unroll
      for (int i = 0; i < 4; ++i) st[j][i] = fmaf(kn[i], uj, st[j][i] * av[i]);
    }
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    float var = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) var += part[g];
    const float rstd = 1.0f / sqrtf(var / static_cast<float>(D) + eps);
    if (lane < 16) {
      const int v = warp * 16 + lane;
      const float gate = ling_llada3::sigmoidf_s(ling_llada3::bf(G[static_cast<size_t>(r) * g_stride + h * D + v]));
      out[static_cast<size_t>(r) * W + h * D + v] =
          __float2bfloat16_rn(o_fwd[r][v] * rstd * ling_llada3::bf(norm_w[v]) * gate);
    }
    __syncthreads();
  }
}

// LLaDA3 TVCE top-20 shortlist + full-vocab logsumexp (2 halves x 128 interleaved buckets = 256 threads).
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_llada3_shortlist(const __nv_bfloat16* __restrict__ logits, uint32_t* __restrict__ out_ids,
                             float* __restrict__ out_lp, int64_t rows, int64_t vocab) {
  constexpr int POOL = 20;
  const int64_t r = blockIdx.x;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  if (r >= rows || vocab < 512 || (vocab & 255) != 0) return;

  __shared__ float cand_val[512];
  __shared__ uint32_t cand_id[512];
  __shared__ float wmax[8];
  __shared__ float wsum[8];
  __shared__ float row_lse;

  const __nv_bfloat16* row = logits + r * vocab;
  const int64_t half_v = vocab >> 1;
  const int64_t half_idx = t >> 7;
  const int64_t bucket = t & 127;
  const int64_t base = half_idx * half_v + bucket;
  const int64_t count = half_v >> 7;

  float v1 = -INFINITY, v2 = -INFINITY;
  uint32_t id1 = static_cast<uint32_t>(base);
  uint32_t id2 = static_cast<uint32_t>(base + 128);
  bool has1 = false;

  for (int64_t k = 0; k < count; ++k) {
    const uint32_t gid = static_cast<uint32_t>(base + k * 128);
    const float v = ling_llada3::bf(row[gid]);
    if (!has1 || v > v1) {
      if (has1) {
        v2 = v1;
        id2 = id1;
      }
      v1 = v;
      id1 = gid;
      has1 = true;
    } else if (v > v2) {
      v2 = v;
      id2 = gid;
    }
  }
  if (id2 == id1) {
    id2 = static_cast<uint32_t>(base + ((id1 == static_cast<uint32_t>(base)) ? 128 : 0));
    v2 = ling_llada3::bf(row[id2]);
  }
  cand_val[2 * t] = v1;
  cand_id[2 * t] = id1;
  cand_val[2 * t + 1] = v2;
  cand_id[2 * t + 1] = id2;

  // Full-vocabulary logsumexp across all 256 threads.
  float tmax = -INFINITY;
  for (int64_t k = 0; k < count; ++k) {
    const float v = ling_llada3::bf(row[base + k * 128]);
    if (v > tmax) tmax = v;
  }
  const float wm = ling_llada3::warp_max_f(tmax);
  if (lane == 0) wmax[warp] = wm;
  __syncthreads();
  float gmax = -INFINITY;
#pragma unroll
  for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, wmax[w]);

  float tsum = 0.0f;
  for (int64_t k = 0; k < count; ++k) {
    const float v = ling_llada3::bf(row[base + k * 128]);
    if (isfinite(v)) tsum += expf(v - gmax);
  }
  const float ws = ling_llada3::warp_sum_f(tsum);
  if (lane == 0) wsum[warp] = ws;
  __syncthreads();
  if (t == 0) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += wsum[w];
    row_lse = gmax + logf(total);
  }
  __syncthreads();

  if (t == 0) {
    const float lse = row_lse;
    uint32_t* dst_id = out_ids + r * POOL;
    float* dst_lp = out_lp + r * POOL;
    for (int k = 0; k < POOL; ++k) {
      int best_i = -1;
      float best_v = -INFINITY;
      uint32_t best_id = 0xffffffffu;
      for (int i = 0; i < 512; ++i) {
        const uint32_t cid = cand_id[i];
        if (cid == 0xffffffffu) continue;
        const float cv = cand_val[i];
        if (best_i < 0 || cv > best_v || (cv == best_v && cid < best_id)) {
          best_i = i;
          best_v = cv;
          best_id = cid;
        }
      }
      cand_id[best_i] = 0xffffffffu;
      dst_id[k] = best_id;
      dst_lp[k] = best_v - lse;
    }
  }
}
