// NemoChonk SM12.1 4.0/3.0 bpw EXL3 (mcg) and FITQ 2.0 (fq3) dense rotations, decode MMA, and 64-row prefill MMA.
#include "nc_common.cuh"
#include "../exl3_decode.cuh"

using namespace tf_exl3;

// Streaming L1::no_allocate + L2::evict_first EXL3 / FITQ 2.0 tile lane-word load.
template <int K2>
__device__ __forceinline__ void nc_exl3_ldg_lane_evict(
    const uint32_t* tile, int lane, uint32_t (&w)[lane_words<K2>()]) {
  if constexpr (K2 > FITQ) {
    ldg_lane_words<K2>(tile, lane, w);
    return;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  int word, offset;
  lane_start<K2>(lane, word, offset);
#pragma unroll
  for (int i = 0; i < lane_words<K2>(); ++i) {
    w[i] = tf_common::ld_nc_evict_first32(tile + (word + i) % tile_words<K2>());
  }
#else
  ldg_lane_words<K2>(tile, lane, w);
#endif
}

struct NcExl3RotInArgs {
  uint32_t rows, k, x_stride, pad;
};

struct NcExl3RotOutArgs {
  uint32_t rows, n, y_stride, splits;
};

struct NcExl3Relu2RotArgs {
  uint32_t rows, n, splits, pad;
  float clamp_scale;
};

struct NcExl3DenseArgs {
  uint32_t rows, n, k, splits;
  uint64_t ks, ns;
};

// Rotate BF16 X [rows, x_stride] * FP16 suh [k] -> FWHT128 -> FP16 rotated [rows, k].
extern "C" __global__ void __launch_bounds__(128) nc_exl3_rot_in(
    const __nv_bfloat16* x,
    const half* __restrict__ suh,
    half* __restrict__ rotated,
    NcExl3RotInArgs a) {
  qmm_frag::grid_launch();
  const uint32_t blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const uint32_t row = blockIdx.y;
  const uint32_t lane = threadIdx.x & 31u;
  if (row >= a.rows || blk * 128u >= a.k) return;
  const uint32_t col = blk * 128u + lane * 4u;
  const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(suh + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
  qmm_frag::grid_wait();
  const float4 xv = nc_bf16x4(*reinterpret_cast<const uint2*>(x + static_cast<uint64_t>(row) * a.x_stride + col));
  float v[4] = { xv.x * s0.x, xv.y * s0.y, xv.z * s1.x, xv.w * s1.y };
  fwht128(v, static_cast<int>(lane));
  const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
  const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
  *reinterpret_cast<uint2*>(rotated + static_cast<uint64_t>(row) * a.k + col) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

// Sum splits FP32 partial outputs -> FWHT128 -> * FP16 svh -> BF16 Y [rows, y_stride].
extern "C" __global__ void __launch_bounds__(128) nc_exl3_rot_out(
    const float* sums,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    NcExl3RotOutArgs a) {
  qmm_frag::grid_launch();
  const uint32_t blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const uint32_t row = blockIdx.y;
  const uint32_t lane = threadIdx.x & 31u;
  if (row >= a.rows || blk * 128u >= a.n) return;
  const uint32_t col = blk * 128u + lane * 4u;
  const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(svh + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
  const uint64_t stride = static_cast<uint64_t>(a.rows) * a.n;
  const uint64_t off = static_cast<uint64_t>(row) * a.n + col;
  qmm_frag::grid_wait();
  float4 acc = *reinterpret_cast<const float4*>(sums + off);
  for (uint32_t s = 1u; s < a.splits; ++s) {
    const float4 p = *reinterpret_cast<const float4*>(sums + off + static_cast<uint64_t>(s) * stride);
    acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
  }
  float v[4] = { acc.x, acc.y, acc.z, acc.w };
  fwht128(v, static_cast<int>(lane));
  const float4 out4 = make_float4(
      (v[0] * HAD_SCALE) * s0.x,
      (v[1] * HAD_SCALE) * s0.y,
      (v[2] * HAD_SCALE) * s1.x,
      (v[3] * HAD_SCALE) * s1.y);
  *reinterpret_cast<uint2*>(y + static_cast<uint64_t>(row) * a.y_stride + col) = nc_pack_bf4(out4);
}

// Fused W1 rot_out -> nc_clamped_relu2 -> W2 rot_in for DenseFFN & Shared experts.
extern "C" __global__ void __launch_bounds__(128) nc_exl3_rot_out_relu2_rot_in(
    const float* sums,
    const half* __restrict__ svh_w1,
    const half* __restrict__ suh_w2,
    half* __restrict__ act_rot,
    NcExl3Relu2RotArgs a) {
  qmm_frag::grid_launch();
  const uint32_t blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const uint32_t row = blockIdx.y;
  const uint32_t lane = threadIdx.x & 31u;
  if (row >= a.rows || blk * 128u >= a.n) return;
  const uint32_t col = blk * 128u + lane * 4u;
  const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(svh_w1 + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
  const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(suh_w2 + col));
  const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
  const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
  const float sv[4] = { s0.x, s0.y, s1.x, s1.y };
  const float su[4] = { u0.x, u0.y, u1.x, u1.y };
  const uint64_t stride = static_cast<uint64_t>(a.rows) * a.n;
  const uint64_t off = static_cast<uint64_t>(row) * a.n + col;
  qmm_frag::grid_wait();
  float4 acc = *reinterpret_cast<const float4*>(sums + off);
  for (uint32_t s = 1u; s < a.splits; ++s) {
    const float4 p = *reinterpret_cast<const float4*>(sums + off + static_cast<uint64_t>(s) * stride);
    acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
  }
  float v[4] = { acc.x, acc.y, acc.z, acc.w };
  fwht128(v, static_cast<int>(lane));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float x = nc_bf16_round((v[j] * HAD_SCALE) * sv[j]);
    const float act = nc_bf16_round(nc_clamped_relu2(x, a.clamp_scale));
    v[j] = act * su[j];
  }
  fwht128(v, static_cast<int>(lane));
  const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
  const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
  *reinterpret_cast<uint2*>(act_rot + off) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

// 3.0/4.0 bpw mcg dense Tensor Core MMA matmul for 1..16 rows with fixed K-split across MAX_R=4,8,16.
template <int K2, uint32_t MAX_R>
__device__ __forceinline__ void nc_exl3_small_impl(
    const half* X,
    const uint8_t* __restrict__ trellis,
    float* __restrict__ sums,
    NcExl3DenseArgs a) {
  __shared__ float part[4][MAX_R][32];
  qmm_frag::grid_launch();
  const uint32_t w0 = blockIdx.x * 32u;
  const uint32_t split_id = blockIdx.z;
  if (w0 >= a.n || split_id >= a.splits) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  const uint32_t k_tiles = a.k >> 4;
  const uint32_t n_parts = a.splits * 4u;
  const uint32_t my_p = split_id * 4u + warp;
  const uint32_t kt0 = (k_tiles * my_p) / n_parts;
  const uint32_t kt1 = (k_tiles * (my_p + 1u)) / n_parts;

  const uint32_t in_off = static_cast<uint32_t>(input_at<K2>(static_cast<int>(t)));
  constexpr uint32_t IN_PAIR = static_cast<uint32_t>(input_pair<K2>());
  const bool live0 = g < a.rows;
  const bool live1 = (MAX_R > 8u) && ((g + 8u) < a.rows);
  const half* x0 = X + static_cast<uint64_t>(live0 ? g : 0u) * a.k + kt0 * 16u + in_off;
  const half* x1 = X + static_cast<uint64_t>(live1 ? (g + 8u) : 0u) * a.k + kt0 * 16u + in_off;
  const uint8_t* r0 = trellis + static_cast<uint64_t>(kt0) * a.ks + static_cast<uint64_t>(w0 / 16u) * a.ns;

  float d0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float d1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float d2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float d3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

  // Preload initial trellis words before grid_wait to overlap DRAM latency with producer rot_in epilogue.
  if (kt0 < kt1) {
    uint32_t w_lo[lane_words<K2>()], w_hi[lane_words<K2>()];
    nc_exl3_ldg_lane_evict<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), w_lo);
    nc_exl3_ldg_lane_evict<K2>(reinterpret_cast<const uint32_t*>(r0 + a.ns), static_cast<int>(lane), w_hi);
    r0 += a.ks;
    qmm_frag::grid_wait();

    for (uint32_t kt = kt0; kt < kt1; ++kt) {
      uint32_t af[4];
      af[0] = live0 ? *reinterpret_cast<const uint32_t*>(x0) : 0u;
      af[1] = live1 ? *reinterpret_cast<const uint32_t*>(x1) : 0u;
      af[2] = live0 ? *reinterpret_cast<const uint32_t*>(x0 + IN_PAIR) : 0u;
      af[3] = live1 ? *reinterpret_cast<const uint32_t*>(x1 + IN_PAIR) : 0u;
      x0 += 16u;
      x1 += 16u;

      uint32_t nw_lo[lane_words<K2>()], nw_hi[lane_words<K2>()];
      if (kt + 1u < kt1) {
        nc_exl3_ldg_lane_evict<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), nw_lo);
        nc_exl3_ldg_lane_evict<K2>(reinterpret_cast<const uint32_t*>(r0 + a.ns), static_cast<int>(lane), nw_hi);
        r0 += a.ks;
      }

      uint32_t b0[2], b1[2], b2[2], b3[2];
      decode_lane<K2, CB_MCG>(w_lo, static_cast<int>(lane), b0, b1);
      decode_lane<K2, CB_MCG>(w_hi, static_cast<int>(lane), b2, b3);
      mma16816(d0, af, b0);
      mma16816(d1, af, b1);
      mma16816(d2, af, b2);
      mma16816(d3, af, b3);

      if (kt + 1u < kt1) {
#pragma unroll
        for (int i = 0; i < lane_words<K2>(); ++i) { w_lo[i] = nw_lo[i]; w_hi[i] = nw_hi[i]; }
      }
    }
  } else {
    qmm_frag::grid_wait();
  }

  if (live0) {
    part[warp][g][0u + 2u * t] = d0[0]; part[warp][g][1u + 2u * t] = d0[1];
    part[warp][g][8u + 2u * t] = d1[0]; part[warp][g][9u + 2u * t] = d1[1];
    part[warp][g][16u + 2u * t] = d2[0]; part[warp][g][17u + 2u * t] = d2[1];
    part[warp][g][24u + 2u * t] = d3[0]; part[warp][g][25u + 2u * t] = d3[1];
  }
  if (live1) {
    part[warp][g + 8u][0u + 2u * t] = d0[2]; part[warp][g + 8u][1u + 2u * t] = d0[3];
    part[warp][g + 8u][8u + 2u * t] = d1[2]; part[warp][g + 8u][9u + 2u * t] = d1[3];
    part[warp][g + 8u][16u + 2u * t] = d2[2]; part[warp][g + 8u][17u + 2u * t] = d2[3];
    part[warp][g + 8u][24u + 2u * t] = d3[2]; part[warp][g + 8u][25u + 2u * t] = d3[3];
  }
  __syncthreads();

  for (uint32_t r = warp; r < a.rows; r += 4u) {
    const float v = part[0][r][lane] + part[1][r][lane] + part[2][r][lane] + part[3][r][lane];
    const uint64_t dst_row = static_cast<uint64_t>(split_id) * a.rows + r;
    sums[dst_row * a.n + w0 + lane] = v;
  }
}

#define NC_EXL3_SMALL_DEF(SYM, K2, MR) \
  extern "C" __global__ void __launch_bounds__(128) SYM( \
      const half* X, const uint8_t* __restrict__ trellis, float* __restrict__ sums, NcExl3DenseArgs a) { \
    nc_exl3_small_impl<K2, MR>(X, trellis, sums, a); \
  }

NC_EXL3_SMALL_DEF(nc_exl3_k4_small_m4, 8, 4u)
NC_EXL3_SMALL_DEF(nc_exl3_k4_small_m8, 8, 8u)
NC_EXL3_SMALL_DEF(nc_exl3_k4_small, 8, 16u)
NC_EXL3_SMALL_DEF(nc_exl3_k3_small_m4, 6, 4u)
NC_EXL3_SMALL_DEF(nc_exl3_k3_small_m8, 6, 8u)
NC_EXL3_SMALL_DEF(nc_exl3_k3_small, 6, 16u)

// Bit-exact 64-row EXL3 dense prefill MMA matching nc_exl3_small_impl K-split and 4-warp reduction order.
template <int K2>
__device__ __forceinline__ void nc_exl3_p64_impl(
    const half* X,
    const uint8_t* __restrict__ trellis,
    float* __restrict__ sums,
    NcExl3DenseArgs a) {
  constexpr uint32_t XLD = 40u;
  __shared__ half sm_x[2][64 * XLD];
  __shared__ float tot[8][32][32];
  qmm_frag::grid_launch();

  const uint32_t col0 = blockIdx.x * 128u;
  const uint32_t row0 = blockIdx.y * 64u;
  const uint32_t split_id = blockIdx.z;
  if (col0 >= a.n || row0 >= a.rows || split_id >= a.splits) return;

  const uint32_t r_cnt = (a.rows - row0 < 64u) ? (a.rows - row0) : 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  const uint32_t k_tiles = a.k >> 4;
  const uint32_t n_parts = a.splits * 4u;
  const uint32_t kt_start = (k_tiles * (split_id * 4u)) / n_parts;
  const uint32_t kt_stop = (k_tiles * (split_id * 4u + 4u)) / n_parts;
  uint32_t kt_b[4];
#pragma unroll
  for (uint32_t w = 0u; w < 4u; ++w) kt_b[w] = (k_tiles * (split_id * 4u + w + 1u)) / n_parts;

  const bool has_m1 = r_cnt > 16u;
  const bool has_m2 = r_cnt > 32u;
  const bool has_m3 = r_cnt > 48u;
  float c0[2][4], c1[2][4], c2[2][4], c3[2][4];
  auto zero_c = [&]() {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        c0[q][e] = 0.0f; c1[q][e] = 0.0f; c2[q][e] = 0.0f; c3[q][e] = 0.0f;
      }
    }
  };
  zero_c();

  auto save_tot = [&](bool add) {
    if (!add) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          tot[warp][0 + q * 4 + e][lane] = c0[q][e];
          tot[warp][8 + q * 4 + e][lane] = c1[q][e];
          tot[warp][16 + q * 4 + e][lane] = c2[q][e];
          tot[warp][24 + q * 4 + e][lane] = c3[q][e];
        }
      }
    } else {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          tot[warp][0 + q * 4 + e][lane] += c0[q][e];
          tot[warp][8 + q * 4 + e][lane] += c1[q][e];
          tot[warp][16 + q * 4 + e][lane] += c2[q][e];
          tot[warp][24 + q * 4 + e][lane] += c3[q][e];
        }
      }
    }
  };
  auto finish_tot = [&]() {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        c0[q][e] = tot[warp][0 + q * 4 + e][lane] + c0[q][e];
        c1[q][e] = tot[warp][8 + q * 4 + e][lane] + c1[q][e];
        c2[q][e] = tot[warp][16 + q * 4 + e][lane] + c2[q][e];
        c3[q][e] = tot[warp][24 + q * 4 + e][lane] + c3[q][e];
      }
    }
  };

  uint32_t w_idx = 0u;
  while (w_idx < 4u && kt_b[w_idx] == kt_start) {
    if (w_idx == 0u) save_tot(false);
    else if (w_idx == 3u) finish_tot();
    ++w_idx;
  }

  const uint32_t lr = tid >> 2;
  const uint32_t lc = (tid & 3u) << 3;
  const uint32_t lc_tile = lc >> 4;
  const bool lr_ok = lr < r_cnt;
  const half* x_src = X + static_cast<uint64_t>(row0 + (lr_ok ? lr : 0u)) * a.k + lc;
  const uint8_t* r0 =
      trellis + static_cast<uint64_t>(kt_start) * a.ks + static_cast<uint64_t>(blockIdx.x * 8u + warp) * a.ns;

  auto load_tile2 = [&](uint32_t buf, uint32_t kt2) {
    const bool ok = lr_ok && (kt2 + lc_tile < kt_stop);
    *reinterpret_cast<uint4*>(sm_x[buf] + lr * XLD + lc) =
        ok ? *reinterpret_cast<const uint4*>(x_src + kt2 * 16u) : make_uint4(0u, 0u, 0u, 0u);
  };

  if (kt_start < kt_stop) {
    uint32_t w[lane_words<K2>()];
    nc_exl3_ldg_lane_evict<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), w);
    r0 += a.ks;
    qmm_frag::grid_wait();
    load_tile2(0u, kt_start);
    __syncthreads();

    const uint32_t n_kt = kt_stop - kt_start;
    for (uint32_t u = 0u; u < n_kt; u += 2u) {
      const uint32_t kt2 = kt_start + u;
      const uint32_t cur = (u >> 1) & 1u;
      const uint32_t nxt = cur ^ 1u;
      if (u + 2u < n_kt) load_tile2(nxt, kt2 + 2u);

#pragma unroll
      for (uint32_t sub = 0u; sub < 2u; ++sub) {
        const uint32_t kt = kt2 + sub;
        if (kt >= kt_stop) break;
        uint32_t nw[lane_words<K2>()];
        const bool has_next = (kt + 1u < kt_stop);
        if (has_next) {
          nc_exl3_ldg_lane_evict<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), nw);
          r0 += a.ks;
        }

        uint32_t b0[2], b1[2];
        decode_lane<K2, CB_MCG>(w, static_cast<int>(lane), b0, b1);

        const uint32_t k_off = sub * 16u;
        const uint32_t in_off = static_cast<uint32_t>(input_at<K2>(static_cast<int>(t)));
        constexpr uint32_t IN_PAIR = static_cast<uint32_t>(input_pair<K2>());
        auto run_m = [&](uint32_t mb, float (&cc)[2][4]) {
          uint32_t af[4];
          af[0] = *reinterpret_cast<const uint32_t*>(sm_x[cur] + (mb + g) * XLD + k_off + in_off);
          af[1] = *reinterpret_cast<const uint32_t*>(sm_x[cur] + (mb + g + 8u) * XLD + k_off + in_off);
          af[2] = *reinterpret_cast<const uint32_t*>(sm_x[cur] + (mb + g) * XLD + k_off + IN_PAIR + in_off);
          af[3] = *reinterpret_cast<const uint32_t*>(sm_x[cur] + (mb + g + 8u) * XLD + k_off + IN_PAIR + in_off);
          mma16816(cc[0], af, b0);
          mma16816(cc[1], af, b1);
        };
        run_m(0u, c0);
        if (has_m1) run_m(16u, c1);
        if (has_m2) run_m(32u, c2);
        if (has_m3) run_m(48u, c3);

        while (w_idx < 4u && kt + 1u == kt_b[w_idx]) {
          if (w_idx == 0u) {
            save_tot(false);
            zero_c();
          } else if (w_idx < 3u) {
            save_tot(true);
            zero_c();
          } else {
            finish_tot();
          }
          ++w_idx;
        }

        if (has_next) {
#pragma unroll
          for (int i = 0; i < lane_words<K2>(); ++i) w[i] = nw[i];
        }
      }
      if (u + 2u < n_kt) __syncthreads();
    }
  } else {
    qmm_frag::grid_wait();
  }

  const uint32_t c_base = col0 + warp * 16u + 2u * t;
  const uint64_t split_base = static_cast<uint64_t>(split_id) * a.rows;
  auto emit_strip = [&](uint32_t mb, const float (&cc)[2][4]) {
    if (mb + g < r_cnt) {
      float* dst = sums + (split_base + row0 + mb + g) * a.n + c_base;
      *reinterpret_cast<float2*>(dst) = make_float2(cc[0][0], cc[0][1]);
      *reinterpret_cast<float2*>(dst + 8u) = make_float2(cc[1][0], cc[1][1]);
    }
    if (mb + g + 8u < r_cnt) {
      float* dst = sums + (split_base + row0 + mb + g + 8u) * a.n + c_base;
      *reinterpret_cast<float2*>(dst) = make_float2(cc[0][2], cc[0][3]);
      *reinterpret_cast<float2*>(dst + 8u) = make_float2(cc[1][2], cc[1][3]);
    }
  };
  emit_strip(0u, c0);
  if (has_m1) emit_strip(16u, c1);
  if (has_m2) emit_strip(32u, c2);
  if (has_m3) emit_strip(48u, c3);
}

extern "C" __global__ void __launch_bounds__(256) nc_exl3_k4_p64(
    const half* X,
    const uint8_t* __restrict__ trellis,
    float* __restrict__ sums,
    NcExl3DenseArgs a) {
  nc_exl3_p64_impl<8>(X, trellis, sums, a);
}

extern "C" __global__ void __launch_bounds__(256) nc_exl3_k3_p64(
    const half* X,
    const uint8_t* __restrict__ trellis,
    float* __restrict__ sums,
    NcExl3DenseArgs a) {
  nc_exl3_p64_impl<6>(X, trellis, sums, a);
}

// FITQ 2.0 (fq3: 3.0 bpw) output epilogues and bit-exact Tensor Core MMA kernels.

// Sum splits FP32 partials -> * srow (FP32) -> FWHT128 -> * svh (+-1 FP16) -> BF16 Y.
extern "C" __global__ void __launch_bounds__(128) nc_fq2_rot_out(
    const float* sums,
    const float* __restrict__ srow,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    NcExl3RotOutArgs a) {
  qmm_frag::grid_launch();
  const uint32_t blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const uint32_t row = blockIdx.y;
  const uint32_t lane = threadIdx.x & 31u;
  if (row >= a.rows || blk * 128u >= a.n) return;
  const uint32_t col = blk * 128u + lane * 4u;
  const float4 sr = __ldg(reinterpret_cast<const float4*>(srow + col));
  const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(svh + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
  const uint64_t stride = static_cast<uint64_t>(a.rows) * a.n;
  const uint64_t off = static_cast<uint64_t>(row) * a.n + col;
  qmm_frag::grid_wait();
  float4 acc = *reinterpret_cast<const float4*>(sums + off);
  for (uint32_t s = 1u; s < a.splits; ++s) {
    const float4 p = *reinterpret_cast<const float4*>(sums + off + static_cast<uint64_t>(s) * stride);
    acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
  }
  float v[4] = {
      __fmul_rn(acc.x, sr.x),
      __fmul_rn(acc.y, sr.y),
      __fmul_rn(acc.z, sr.z),
      __fmul_rn(acc.w, sr.w),
  };
  fwht128(v, static_cast<int>(lane));
  const float4 out4 = make_float4(
      (v[0] * HAD_SCALE) * s0.x,
      (v[1] * HAD_SCALE) * s0.y,
      (v[2] * HAD_SCALE) * s1.x,
      (v[3] * HAD_SCALE) * s1.y);
  *reinterpret_cast<uint2*>(y + static_cast<uint64_t>(row) * a.y_stride + col) = nc_pack_bf4(out4);
}

// Fused FITQ 2.0 W1 rot_out -> nc_clamped_relu2 -> W2 rot_in for DenseFFN & Shared experts.
extern "C" __global__ void __launch_bounds__(128) nc_fq2_rot_out_relu2_rot_in(
    const float* sums,
    const float* __restrict__ srow_w1,
    const half* __restrict__ svh_w1,
    const half* __restrict__ suh_w2,
    half* __restrict__ act_rot,
    NcExl3Relu2RotArgs a) {
  qmm_frag::grid_launch();
  const uint32_t blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const uint32_t row = blockIdx.y;
  const uint32_t lane = threadIdx.x & 31u;
  if (row >= a.rows || blk * 128u >= a.n) return;
  const uint32_t col = blk * 128u + lane * 4u;
  const float4 sr = __ldg(reinterpret_cast<const float4*>(srow_w1 + col));
  const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(svh_w1 + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
  const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(suh_w2 + col));
  const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
  const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
  const float sv[4] = { s0.x, s0.y, s1.x, s1.y };
  const float su[4] = { u0.x, u0.y, u1.x, u1.y };
  const uint64_t stride = static_cast<uint64_t>(a.rows) * a.n;
  const uint64_t off = static_cast<uint64_t>(row) * a.n + col;
  qmm_frag::grid_wait();
  float4 acc = *reinterpret_cast<const float4*>(sums + off);
  for (uint32_t s = 1u; s < a.splits; ++s) {
    const float4 p = *reinterpret_cast<const float4*>(sums + off + static_cast<uint64_t>(s) * stride);
    acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
  }
  float v[4] = {
      __fmul_rn(acc.x, sr.x),
      __fmul_rn(acc.y, sr.y),
      __fmul_rn(acc.z, sr.z),
      __fmul_rn(acc.w, sr.w),
  };
  fwht128(v, static_cast<int>(lane));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float x = nc_bf16_round((v[j] * HAD_SCALE) * sv[j]);
    const float act = nc_bf16_round(nc_clamped_relu2(x, a.clamp_scale));
    v[j] = act * su[j];
  }
  fwht128(v, static_cast<int>(lane));
  const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
  const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
  *reinterpret_cast<uint2*>(act_rot + off) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

NC_EXL3_SMALL_DEF(nc_fq2_k3_small_m4, FITQ + 6, 4u)
NC_EXL3_SMALL_DEF(nc_fq2_k3_small_m8, FITQ + 6, 8u)
NC_EXL3_SMALL_DEF(nc_fq2_k3_small, FITQ + 6, 16u)

extern "C" __global__ void __launch_bounds__(256) nc_fq2_k3_p64(
    const half* X,
    const uint8_t* __restrict__ trellis,
    float* __restrict__ sums,
    NcExl3DenseArgs a) {
  nc_exl3_p64_impl<FITQ + 6>(X, trellis, sums, a);
}
