// Ling-3.3 FITQ 2.0 CUDA grouped MoE kernels (TP=1 and TP=2 expert-partitioned, graph-safe).
#pragma once
#include "ling_fitq2_codes.cuh"

namespace ling_fitq2 {

template <int CodeMode>
__device__ __forceinline__ void moe_stage1_body(const uint8_t* wb, uint32_t code, float centre, const float* x_in,
                                                const uint2* pairs, float* part_out, uint32_t pair_off, uint32_t count,
                                                uint32_t n_dim, uint32_t k_dim, uint32_t tile_n0, bool use_row_idx,
                                                uint32_t out_stride_mul, uint32_t out_which, uint32_t tid,
                                                float (&red)[8][32]) {
  const uint32_t k_lane = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n_sub = lane >> 4;
  const uint32_t local_r = lane & 15u;
  const uint32_t tile_n = tile_n0 + n_sub;
  const uint32_t row = (tile_n0 << 4) + lane;
  const uint32_t k_tiles = k_dim >> 4;
  const size_t n_tiles = n_dim >> 4;
  const uint32_t half_base = tid & 16u;

  const uint32_t b0 = (local_r == 0u) ? 618u : (40u * local_r - 22u);
  const uint32_t j0 = b0 >> 5, r0 = b0 & 31u;
  const uint32_t j1 = (j0 == 19u) ? 0u : (j0 + 1u);
  const uint32_t j2 = (j1 == 19u) ? 0u : (j1 + 1u);
  const int sh0_lo = (int)(half_base | (j0 & 15u)), sh0_hi = (int)(half_base | (j0 & 3u));
  const int sh1_lo = (int)(half_base | (j1 & 15u)), sh1_hi = (int)(half_base | (j1 & 3u));
  const int sh2_lo = (int)(half_base | (j2 & 15u)), sh2_hi = (int)(half_base | (j2 & 3u));
  const bool lo0 = j0 < 16u, lo1 = j1 < 16u, lo2 = j2 < 16u;

  if (count == 1u) {
    const uint2 pk = pairs[pair_off];
    const uint32_t xin_idx = use_row_idx ? pk.x : pk.y;
    const float* xp0 = x_in + (size_t)xin_idx * k_dim;
    float a0 = 0.0f;
    if constexpr (CodeMode == 7) {
      const size_t k_step = n_tiles * 20u * 8u;
      const uint32_t* gt = reinterpret_cast<const uint32_t*>(wb) + ((size_t)k_lane * n_tiles + tile_n) * 20u;
      uint32_t wlo_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
      uint32_t whi_c = (k_lane < k_tiles && local_r < 4u) ? gt[16u + local_r] : 0u;
      for (uint32_t tk = k_lane; tk < k_tiles; tk += 8u) {
        const uint32_t* gt_n = gt + k_step;
        const bool has_n = (tk + 8u < k_tiles);
        const uint32_t wlo_n = has_n ? gt_n[local_r] : 0u;
        const uint32_t whi_n = (has_n && local_r < 4u) ? gt_n[16u + local_r] : 0u;
        const uint4 q = decode_c7_words(wlo_c, whi_c, sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, r0);
        a0 = dot16_f32(q, 22.5f, xp0 + (size_t)tk * 16u, a0);
        wlo_c = wlo_n;
        whi_c = whi_n;
        gt = gt_n;
      }
    } else {
      for (uint32_t tk = k_lane; tk < k_tiles; tk += 8u) {
        const uint4 q = load_row16_any(wb, code, n_dim, k_dim, tk, tile_n, tid);
        a0 = dot16_f32(q, centre, xp0 + (size_t)tk * 16u, a0);
      }
    }
    red[k_lane][lane] = a0;
    __syncthreads();
    if (k_lane == 0u) {
      const float sum = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                        ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
      part_out[((size_t)pk.y * out_stride_mul + out_which) * n_dim + row] = sum;
    }
    return;
  }

  for (uint32_t m0 = 0u; m0 < count; m0 += 4u) {
    const uint32_t nm = (count - m0 < 4u) ? (count - m0) : 4u;
    const uint2 pk0 = pairs[pair_off + m0];
    const uint2 pk1 = (nm > 1u) ? pairs[pair_off + m0 + 1u] : pk0;
    const uint2 pk2 = (nm > 2u) ? pairs[pair_off + m0 + 2u] : pk0;
    const uint2 pk3 = (nm > 3u) ? pairs[pair_off + m0 + 3u] : pk0;
    const float* xp0 = x_in + (size_t)(use_row_idx ? pk0.x : pk0.y) * k_dim;
    const float* xp1 = x_in + (size_t)(use_row_idx ? pk1.x : pk1.y) * k_dim;
    const float* xp2 = x_in + (size_t)(use_row_idx ? pk2.x : pk2.y) * k_dim;
    const float* xp3 = x_in + (size_t)(use_row_idx ? pk3.x : pk3.y) * k_dim;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if constexpr (CodeMode == 7) {
      const size_t k_step = n_tiles * 20u * 8u;
      const uint32_t* gt = reinterpret_cast<const uint32_t*>(wb) + ((size_t)k_lane * n_tiles + tile_n) * 20u;
      uint32_t wlo_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
      uint32_t whi_c = (k_lane < k_tiles && local_r < 4u) ? gt[16u + local_r] : 0u;
      for (uint32_t tk = k_lane; tk < k_tiles; tk += 8u) {
        const uint32_t* gt_n = gt + k_step;
        const bool has_n = (tk + 8u < k_tiles);
        const uint32_t wlo_n = has_n ? gt_n[local_r] : 0u;
        const uint32_t whi_n = (has_n && local_r < 4u) ? gt_n[16u + local_r] : 0u;
        const uint4 q = decode_c7_words(wlo_c, whi_c, sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, r0);
        const size_t ko = (size_t)tk * 16u;
        a0 = dot16_f32(q, 22.5f, xp0 + ko, a0);
        if (nm > 1u) a1 = dot16_f32(q, 22.5f, xp1 + ko, a1);
        if (nm > 2u) a2 = dot16_f32(q, 22.5f, xp2 + ko, a2);
        if (nm > 3u) a3 = dot16_f32(q, 22.5f, xp3 + ko, a3);
        wlo_c = wlo_n;
        whi_c = whi_n;
        gt = gt_n;
      }
    } else {
      for (uint32_t tk = k_lane; tk < k_tiles; tk += 8u) {
        const uint4 q = load_row16_any(wb, code, n_dim, k_dim, tk, tile_n, tid);
        const size_t ko = (size_t)tk * 16u;
        a0 = dot16_f32(q, centre, xp0 + ko, a0);
        if (nm > 1u) a1 = dot16_f32(q, centre, xp1 + ko, a1);
        if (nm > 2u) a2 = dot16_f32(q, centre, xp2 + ko, a2);
        if (nm > 3u) a3 = dot16_f32(q, centre, xp3 + ko, a3);
      }
    }
    for (uint32_t m = 0u; m < nm; ++m) {
      const float v = (m == 0u) ? a0 : ((m == 1u) ? a1 : ((m == 2u) ? a2 : a3));
      const uint32_t pm = (m == 0u) ? pk0.y : ((m == 1u) ? pk1.y : ((m == 2u) ? pk2.y : pk3.y));
      red[k_lane][lane] = v;
      __syncthreads();
      if (k_lane == 0u) {
        const float sum = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                          ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
        part_out[((size_t)pm * out_stride_mul + out_which) * n_dim + row] = sum;
      }
      if (m + 1u < nm || m0 + 4u < count) __syncthreads();
    }
  }
}

}  // namespace ling_fitq2

// 1. Input rotation: BF16 [rows][K] + sign_in -> FP32 [rows][K]; grid (K / blk, rows), block (128).
extern "C" __global__ void __launch_bounds__(128)
    tf_ling_fitq2_rot_in(const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ sign_in,
                         float* __restrict__ y, int rows, int K, int rot_in) {
  using namespace ling_fitq2;
  const uint32_t r = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if ((int)r >= rows || K <= 0 || rot_in <= 0) return;
  if (rot_in == 1) {
    const uint32_t col = blockIdx.x * 128u + tid;
    if ((int)col < K) y[(size_t)r * K + col] = bf(x[(size_t)r * K + col]);
    return;
  }
  const uint32_t col = blockIdx.x * (uint32_t)rot_in;
  if ((int)col >= K) return;
  const size_t base = (size_t)r * K + col;
  if (rot_in == 128) {
    __shared__ float sm[128];
    const float v = apply_sign(bf(x[base + tid]), sign_bit(sign_in, col + tid));
    y[base + tid] = fwht128(v, sm, tid) * inv_sqrt_pow2(128u);
    return;
  }
  __shared__ float sm[512];
  const float inv_r = inv_sqrt_pow2((uint32_t)rot_in);
  for (uint32_t j = tid; j < (uint32_t)rot_in; j += 128u) {
    sm[j] = apply_sign(bf(x[base + j]), sign_bit(sign_in, col + j));
  }
  __syncthreads();
  fwht_subblocks(sm, (uint32_t)rot_in, (uint32_t)rot_in, tid, 128u);
  for (uint32_t j = tid; j < (uint32_t)rot_in; j += 128u) y[base + j] = sm[j] * inv_r;
}

// 2. Deterministic GPU job packer over local_experts <= 512; grid (1), block (256).
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_fitq2_moe_pack(const int* __restrict__ pick, const ling_fitq2::ExpertDesc* __restrict__ pinned,
                           ling_fitq2::ExpertDesc* __restrict__ out_jobs, uint2* __restrict__ out_pairs, int rows,
                           int topk, int slots, int e_lo, int local_experts, int max_active) {
  using namespace ling_fitq2;
  const uint32_t t = threadIdx.x;
  const uint32_t warp = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t total = (uint32_t)rows * (uint32_t)topk;
  const uint32_t e0 = t;
  const uint32_t e1 = t + 256u;
  const bool h0 = ((int)e0 < local_experts);
  const bool h1 = ((int)e1 < local_experts);
  __shared__ int sh_ep[2048];
  uint32_t c0 = 0u, c1 = 0u;
  for (uint32_t base = 0u; base < total; base += 2048u) {
    const uint32_t chunk = (total - base < 2048u) ? (total - base) : 2048u;
    for (uint32_t i = t; i < chunk; i += 256u) {
      const uint32_t p = base + i;
      const uint32_t r = p / (uint32_t)topk;
      const uint32_t k = p - r * (uint32_t)topk;
      sh_ep[i] = pick[r * (uint32_t)slots + k] - e_lo;
    }
    __syncthreads();
    if (h0 || h1) {
      for (uint32_t i = 0u; i < chunk; ++i) {
        const int ep = sh_ep[i];
        if (h0 && ep == (int)e0) c0 += 1u;
        if (h1 && ep == (int)e1) c1 += 1u;
      }
    }
    __syncthreads();
  }
  const uint32_t a0 = (c0 > 0u) ? 1u : 0u;
  const uint32_t a1 = (c1 > 0u) ? 1u : 0u;
  const uint32_t w_c0 = warp_excl_sum(c0, lane);
  const uint32_t w_a0 = warp_excl_sum(a0, lane);
  const uint32_t w_c1 = warp_excl_sum(c1, lane);
  const uint32_t w_a1 = warp_excl_sum(a1, lane);

  __shared__ uint32_t sh_c0[8], sh_a0[8], sh_c1[8], sh_a1[8];
  if (lane == 31u) {
    sh_c0[warp] = w_c0 + c0;
    sh_a0[warp] = w_a0 + a0;
    sh_c1[warp] = w_c1 + c1;
    sh_a1[warp] = w_a1 + a1;
  }
  __syncthreads();

  uint32_t base_c0 = 0u, base_a0 = 0u, tot_c0 = 0u, tot_a0 = 0u;
  for (uint32_t i = 0u; i < 8u; ++i) {
    if (i < warp) {
      base_c0 += sh_c0[i];
      base_a0 += sh_a0[i];
    }
    tot_c0 += sh_c0[i];
    tot_a0 += sh_a0[i];
  }
  uint32_t base_c1 = tot_c0, base_a1 = tot_a0, tot_a = tot_a0;
  for (uint32_t i = 0u; i < 8u; ++i) {
    if (i < warp) {
      base_c1 += sh_c1[i];
      base_a1 += sh_a1[i];
    }
    tot_a += sh_a1[i];
  }
  const uint32_t po0 = base_c0 + w_c0;
  const uint32_t ji0 = base_a0 + w_a0;
  const uint32_t po1 = base_c1 + w_c1;
  const uint32_t ji1 = base_a1 + w_a1;

  if (c0 > 0u && (int)ji0 < max_active) {
    ExpertDesc jb = pinned[e0];
    jb.pair_offset = po0;
    jb.count = c0;
    out_jobs[ji0] = jb;
  }
  if (c1 > 0u && (int)ji1 < max_active) {
    ExpertDesc jb = pinned[e1];
    jb.pair_offset = po1;
    jb.count = c1;
    out_jobs[ji1] = jb;
  }
  uint32_t k0 = 0u, k1 = 0u;
  for (uint32_t base = 0u; base < total; base += 2048u) {
    const uint32_t chunk = (total - base < 2048u) ? (total - base) : 2048u;
    if (total > 2048u) {
      for (uint32_t i = t; i < chunk; i += 256u) {
        const uint32_t p = base + i;
        const uint32_t r = p / (uint32_t)topk;
        const uint32_t k = p - r * (uint32_t)topk;
        sh_ep[i] = pick[r * (uint32_t)slots + k] - e_lo;
      }
      __syncthreads();
    }
    if (c0 > 0u || c1 > 0u) {
      for (uint32_t i = 0u; i < chunk; ++i) {
        const int ep = sh_ep[i];
        if (c0 > 0u && ep == (int)e0) {
          const uint32_t p = base + i;
          out_pairs[po0 + k0] = make_uint2(p / (uint32_t)topk, p);
          k0 += 1u;
        } else if (c1 > 0u && ep == (int)e1) {
          const uint32_t p = base + i;
          out_pairs[po1 + k1] = make_uint2(p / (uint32_t)topk, p);
          k1 += 1u;
        }
      }
    }
    if (total > 2048u) __syncthreads();
  }
  for (uint32_t j = tot_a + t; (int)j < max_active; j += 256u) out_jobs[j].count = 0u;
}

// 3A. Gate/Up Stage 1 (fq2p5 fast path + generic/plain8); grid (inter / 32, max_active, 2), block (256).
#define TF_LING_FQ2_GU_KERNEL(NAME, MODE)                                                                             \
  extern "C" __global__ void __launch_bounds__(256)                                                                   \
      NAME(const float* __restrict__ x_rot, const ling_fitq2::ExpertDesc* __restrict__ jobs,                          \
           const uint2* __restrict__ pairs, float* __restrict__ part_gu, int max_active, int hidden, int inter) {     \
    using namespace ling_fitq2;                                                                                       \
    const uint32_t tile_n0 = blockIdx.x << 1;                                                                         \
    const uint32_t j = blockIdx.y;                                                                                    \
    const uint32_t which = blockIdx.z;                                                                                \
    if ((inter & 31) != 0 || (int)(tile_n0 << 4) >= inter || (int)j >= max_active || which > 1u) return;              \
    const ExpertDesc job = jobs[j];                                                                                   \
    if (job.count == 0u) return;                                                                                      \
    const uint32_t code = (which == 0u) ? (job.codes_g_u_d & 0xFFu) : ((job.codes_g_u_d >> 8) & 0xFFu);               \
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(which == 0u ? job.gate_w : job.up_w);                        \
    __shared__ float red[8][32];                                                                                      \
    const float centre = (MODE == 7) ? 22.5f : kCentre[code];                                                         \
    moe_stage1_body<MODE>(wb, code, centre, x_rot, pairs, part_gu, job.pair_offset, job.count, (uint32_t)inter,       \
                          (uint32_t)hidden, tile_n0, true, 2u, which, threadIdx.x, red);                              \
  }
TF_LING_FQ2_GU_KERNEL(tf_ling_fitq2_moe_gu_c7, 7)
TF_LING_FQ2_GU_KERNEL(tf_ling_fitq2_moe_gu_any, 99)
#undef TF_LING_FQ2_GU_KERNEL

// 3B. Gate/Up epilogue: scale, rot_out FWHT, clamped SwiGLU, down rot_in FWHT; grid (inter/block_n, max_active).
extern "C" __global__ void __launch_bounds__(128)
    tf_ling_fitq2_moe_gu_epilogue(const float* __restrict__ part_gu, const ling_fitq2::ExpertDesc* __restrict__ jobs,
                                  const uint2* __restrict__ pairs, float* __restrict__ act_rot,
                                  const uint32_t* __restrict__ dn_sign_in, int max_active, int inter, int block_n,
                                  float limit) {
  using namespace ling_fitq2;
  const uint32_t first = blockIdx.x * (uint32_t)block_n;
  const uint32_t j = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if ((int)first >= inter || (int)j >= max_active) return;
  const ExpertDesc job = jobs[j];
  if (job.count == 0u) return;

  const uint32_t cg = job.codes_g_u_d & 0xFFu;
  const uint32_t cu = (job.codes_g_u_d >> 8) & 0xFFu;
  const uint32_t rot_g = 1u << (job.rot_log2 & 0xFFu);
  const uint32_t rot_u = 1u << ((job.rot_log2 >> 8) & 0xFFu);
  const uint32_t rot_di = 1u << ((job.rot_log2 >> 16) & 0xFFu);
  const float* sr_g = reinterpret_cast<const float*>(job.gate_s);
  const float* sr_u = reinterpret_cast<const float*>(job.up_s);
  const uint32_t* os_g = reinterpret_cast<const uint32_t*>(job.gate_os);
  const uint32_t* os_u = reinterpret_cast<const uint32_t*>(job.up_os);

  if (block_n == 128 && (rot_g == 128u || rot_g == 1u) && (rot_u == 128u || rot_u == 1u) &&
      (rot_di == 128u || rot_di == 1u)) {
    const uint32_t row = first + tid;
    const float sg = sr_g[row];
    const float su = sr_u[row];
    const uint32_t sgn_g = (rot_g > 1u) ? sign_bit(os_g, row) : 0u;
    const uint32_t sgn_u = (rot_u > 1u) ? sign_bit(os_u, row) : 0u;
    const uint32_t sgn_d = (rot_di > 1u) ? sign_bit(dn_sign_in, row) : 0u;
    const float inv128 = inv_sqrt_pow2(128u);
    __shared__ float sm[128];
    for (uint32_t m = 0u; m < job.count; ++m) {
      const uint32_t p = pairs[job.pair_offset + m].y;
      float vg = scale_row(part_gu[((size_t)p * 2u) * inter + row], cg, job.unit_g, sg);
      float vu = scale_row(part_gu[((size_t)p * 2u + 1u) * inter + row], cu, job.unit_u, su);
      if (rot_g == 128u) {
        vg = apply_sign(fwht128(vg, sm, tid) * inv128, sgn_g);
        __syncthreads();
      }
      if (rot_u == 128u) {
        vu = apply_sign(fwht128(vu, sm, tid) * inv128, sgn_u);
        __syncthreads();
      }
      const float gv = rbf(vg);
      float uv = rbf(vu);
      const float ex = expf(-fabsf(gv));
      float silu = rbf((gv < 0.0f ? gv * ex : gv) / (1.0f + ex));
      if (limit > 0.0f) {
        if (silu > limit) silu = limit;
        if (uv > limit) uv = limit;
        else if (uv < -limit) uv = -limit;
      }
      const float act_bf = rbf(__fmul_rn(silu, uv));
      float out_v = act_bf;
      if (rot_di == 128u) {
        out_v = fwht128(apply_sign(act_bf, sgn_d), sm, tid) * inv128;
        if (m + 1u < job.count) __syncthreads();
      }
      act_rot[(size_t)p * inter + row] = out_v;
    }
    return;
  }

  __shared__ float sm_g[512];
  __shared__ float sm_u[512];
  const float inv_g = inv_sqrt_pow2(rot_g);
  const float inv_u = inv_sqrt_pow2(rot_u);
  const float inv_d = inv_sqrt_pow2(rot_di);
  for (uint32_t m = 0u; m < job.count; ++m) {
    const uint32_t p = pairs[job.pair_offset + m].y;
    for (uint32_t k = tid; k < (uint32_t)block_n; k += 128u) {
      const uint32_t row = first + k;
      sm_g[k] = scale_row(part_gu[((size_t)p * 2u) * inter + row], cg, job.unit_g, sr_g[row]);
      sm_u[k] = scale_row(part_gu[((size_t)p * 2u + 1u) * inter + row], cu, job.unit_u, sr_u[row]);
    }
    __syncthreads();
    fwht_subblocks(sm_g, (uint32_t)block_n, rot_g, tid, 128u);
    fwht_subblocks(sm_u, (uint32_t)block_n, rot_u, tid, 128u);
    for (uint32_t k = tid; k < (uint32_t)block_n; k += 128u) {
      const uint32_t row = first + k;
      const float vg = (rot_g > 1u) ? apply_sign(sm_g[k] * inv_g, sign_bit(os_g, row)) : sm_g[k];
      const float vu = (rot_u > 1u) ? apply_sign(sm_u[k] * inv_u, sign_bit(os_u, row)) : sm_u[k];
      const float gv = rbf(vg);
      float uv = rbf(vu);
      const float ex = expf(-fabsf(gv));
      float silu = rbf((gv < 0.0f ? gv * ex : gv) / (1.0f + ex));
      if (limit > 0.0f) {
        if (silu > limit) silu = limit;
        if (uv > limit) uv = limit;
        else if (uv < -limit) uv = -limit;
      }
      const float act_bf = rbf(__fmul_rn(silu, uv));
      sm_g[k] = (rot_di > 1u) ? apply_sign(act_bf, sign_bit(dn_sign_in, row)) : act_bf;
    }
    __syncthreads();
    fwht_subblocks(sm_g, (uint32_t)block_n, rot_di, tid, 128u);
    for (uint32_t k = tid; k < (uint32_t)block_n; k += 128u) {
      act_rot[(size_t)p * inter + first + k] = (rot_di > 1u) ? (sm_g[k] * inv_d) : sm_g[k];
    }
    if (m + 1u < job.count) __syncthreads();
  }
}

// 4A. Down Stage 1 (fq2p5 fast path + generic/plain8); grid (hidden / 32, max_active), block (256).
#define TF_LING_FQ2_DN_KERNEL(NAME, MODE)                                                                             \
  extern "C" __global__ void __launch_bounds__(256)                                                                   \
      NAME(const float* __restrict__ act_rot, const ling_fitq2::ExpertDesc* __restrict__ jobs,                        \
           const uint2* __restrict__ pairs, float* __restrict__ part_dn, int max_active, int hidden, int inter) {     \
    using namespace ling_fitq2;                                                                                       \
    const uint32_t tile_n0 = blockIdx.x << 1;                                                                         \
    const uint32_t j = blockIdx.y;                                                                                    \
    if ((hidden & 31) != 0 || (int)(tile_n0 << 4) >= hidden || (int)j >= max_active) return;                          \
    const ExpertDesc job = jobs[j];                                                                                   \
    if (job.count == 0u) return;                                                                                      \
    const uint32_t code = (job.codes_g_u_d >> 16) & 0xFFu;                                                            \
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(job.down_w);                                                 \
    __shared__ float red[8][32];                                                                                      \
    const float centre = (MODE == 7) ? 22.5f : kCentre[code];                                                         \
    moe_stage1_body<MODE>(wb, code, centre, act_rot, pairs, part_dn, job.pair_offset, job.count, (uint32_t)hidden,    \
                          (uint32_t)inter, tile_n0, false, 1u, 0u, threadIdx.x, red);                                 \
  }
TF_LING_FQ2_DN_KERNEL(tf_ling_fitq2_moe_dn_c7, 7)
TF_LING_FQ2_DN_KERNEL(tf_ling_fitq2_moe_dn_any, 99)
#undef TF_LING_FQ2_DN_KERNEL

// 4B. Down epilogue: scale, rot_out FWHT, out_signs -> BF16 ey; grid (hidden / block_n, max_active), block (128).
extern "C" __global__ void __launch_bounds__(128)
    tf_ling_fitq2_moe_dn_epilogue(const float* __restrict__ part_dn, const ling_fitq2::ExpertDesc* __restrict__ jobs,
                                  const uint2* __restrict__ pairs, __nv_bfloat16* __restrict__ ey, int max_active,
                                  int hidden, int topk, int slots, int block_n) {
  using namespace ling_fitq2;
  const uint32_t first = blockIdx.x * (uint32_t)block_n;
  const uint32_t j = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if ((int)first >= hidden || (int)j >= max_active) return;
  const ExpertDesc job = jobs[j];
  if (job.count == 0u) return;

  const uint32_t cd = (job.codes_g_u_d >> 16) & 0xFFu;
  const uint32_t rot_d = 1u << ((job.rot_log2 >> 24) & 0xFFu);
  const float* sr_d = reinterpret_cast<const float*>(job.down_s);
  const uint32_t* os_d = reinterpret_cast<const uint32_t*>(job.down_os);

  if (block_n == 128 && (rot_d == 128u || rot_d == 1u)) {
    const uint32_t col = first + tid;
    const float sd = sr_d[col];
    const uint32_t sgn_d = (rot_d > 1u) ? sign_bit(os_d, col) : 0u;
    const float inv128 = inv_sqrt_pow2(128u);
    __shared__ float sm[128];
    for (uint32_t m = 0u; m < job.count; ++m) {
      const uint2 pk = pairs[job.pair_offset + m];
      const uint32_t k_slot = pk.y - pk.x * (uint32_t)topk;
      float v = scale_row(part_dn[(size_t)pk.y * hidden + col], cd, job.unit_d, sd);
      if (rot_d == 128u) {
        v = apply_sign(fwht128(v, sm, tid) * inv128, sgn_d);
        if (m + 1u < job.count) __syncthreads();
      }
      ey[((size_t)pk.x * slots + k_slot) * hidden + col] = __float2bfloat16_rn(v);
    }
    return;
  }

  __shared__ float sm[512];
  const float inv_d = inv_sqrt_pow2(rot_d);
  for (uint32_t m = 0u; m < job.count; ++m) {
    const uint2 pk = pairs[job.pair_offset + m];
    const uint32_t k_slot = pk.y - pk.x * (uint32_t)topk;
    for (uint32_t k = tid; k < (uint32_t)block_n; k += 128u) {
      const uint32_t col = first + k;
      sm[k] = scale_row(part_dn[(size_t)pk.y * hidden + col], cd, job.unit_d, sr_d[col]);
    }
    __syncthreads();
    fwht_subblocks(sm, (uint32_t)block_n, rot_d, tid, 128u);
    for (uint32_t k = tid; k < (uint32_t)block_n; k += 128u) {
      const uint32_t col = first + k;
      const float v = (rot_d > 1u) ? apply_sign(sm[k] * inv_d, sign_bit(os_d, col)) : sm[k];
      ey[((size_t)pk.x * slots + k_slot) * hidden + col] = __float2bfloat16_rn(v);
    }
    if (m + 1u < job.count) __syncthreads();
  }
}

// 5. Combine local rank experts [e_lo, e_hi) weighted by wts plus shared; grid (rows, ceil(d / 256)).
extern "C" __global__ void __launch_bounds__(256)
    tf_ling_fitq2_combine(const __nv_bfloat16* __restrict__ ey, const int* __restrict__ pick,
                          const float* __restrict__ wts, const __nv_bfloat16* __restrict__ shared,
                          __nv_bfloat16* __restrict__ out, int64_t rows, int64_t d, int slots, int topk, int e_lo,
                          int e_hi) {
  using namespace ling_fitq2;
  const int64_t r = blockIdx.x;
  const int64_t c = (int64_t)blockIdx.y * blockDim.x + threadIdx.x;
  if (r >= rows || c >= d) return;
  float a = 0.0f;
  for (int k = 0; k < topk; ++k) {
    const int ep = pick[r * slots + k];
    if (ep >= e_lo && ep < e_hi) {
      const int64_t at = (r * slots + k) * d + c;
      a = __fadd_rn(a, __fmul_rn(bf(ey[at]), wts[r * slots + k]));
    }
  }
  float v = rbf(a);
  if (shared != nullptr) v = __fadd_rn(v, bf(shared[r * d + c]));
  out[r * d + c] = __float2bfloat16_rn(v);
}
