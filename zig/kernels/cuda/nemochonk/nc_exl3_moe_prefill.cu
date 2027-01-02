// NemoChonk SM12.1 4.0/3.0 bpw EXL3 grouped MoE prefill MMA kernels with fused FWHT128 epilogue.
#include "nc_exl3_moe_common.cuh"

// Fused Prefill grouped EXL3 Tensor Core MMA + FWHT128 epilogue (bmax=64, 8 warps x 16 N-cols = 128 cols/CTA).
template <int K2, bool IS_W1>
__device__ __forceinline__ void nc_xp_exl3_p64_fused_impl(
    const half* X,
    const NcExl3Expert* __restrict__ desc,
    const NcExl3Bucket* buckets,
    const uint32_t* bucket_count,
    void* __restrict__ out_ptr,
    uint32_t x_stride,
    uint32_t out_stride,
    uint32_t latent,
    float clamp_scale) {
  constexpr uint32_t TILE_B = static_cast<uint32_t>(tile_words<K2>() * 4);
  constexpr uint32_t PAIR_B = TILE_B * 2u;
  constexpr uint32_t XLD = 40u;
  union SharedBuf {
    half sm_x[2][64 * XLD];
    float ep[16][132];
  };
  __shared__ SharedBuf sm;
  __shared__ float tot[8][32][32];
  qmm_frag::grid_launch();

  const uint32_t bi = blockIdx.y;
  qmm_frag::grid_wait();
  if (bi >= bucket_count[0]) return;
  const NcExl3Bucket b = buckets[bi];
  const NcExl3Expert* d = desc + b.local_e;
  const uint32_t col0 = blockIdx.x * 128u;
  const uint32_t n_limit = IS_W1 ? d->padded_i : latent;
  if (col0 >= n_limit) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t tile_pair = blockIdx.x * 4u + (warp >> 1);
  const uint32_t sub_off = (warp & 1u) * TILE_B;

  const uint32_t k_tiles = (IS_W1 ? latent : d->padded_i) >> 4;
  uint32_t kt_b[8];
#pragma unroll
  for (uint32_t w = 0u; w < 8u; ++w) kt_b[w] = (k_tiles * (w + 1u)) / 8u;

  const uint8_t* base_tr = IS_W1 ? d->w1_trellis : d->w2_trellis;
  const uint64_t n_stride = IS_W1 ? d->w1_n_stride : d->w2_n_stride;
  const uint8_t* r0 = base_tr + static_cast<uint64_t>(tile_pair) * n_stride + sub_off;

  const bool has_m1 = b.count > 16u;
  const bool has_m2 = b.count > 32u;
  const bool has_m3 = b.count > 48u;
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

  // Match nc_xp_exl3_sk8_impl 8-warp K-split reduction order for 0-ULP decode/prefill parity.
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
  while (w_idx < 8u && kt_b[w_idx] == 0u) {
    if (w_idx == 0u) save_tot(false);
    else if (w_idx == 7u) finish_tot();
    ++w_idx;
  }

  // 256 threads load 64 rows x 32 halves (1 uint4/thread, 2 k-tiles per barrier).
  const uint32_t lr = tid >> 2;
  const uint32_t lc = (tid & 3u) << 3;
  const uint32_t lc_tile = lc >> 4;
  const bool l_ok = lr < b.count;
  const half* x_src = X + static_cast<uint64_t>(b.offset + (l_ok ? lr : 0u)) * x_stride + lc;

  auto load_tile2 = [&](uint32_t buf, uint32_t kt2) {
    const bool ok = l_ok && (kt2 + lc_tile < k_tiles);
    *reinterpret_cast<uint4*>(sm.sm_x[buf] + lr * XLD + lc) =
        ok ? *reinterpret_cast<const uint4*>(x_src + kt2 * 16u) : make_uint4(0u, 0u, 0u, 0u);
  };

  if (k_tiles >= 1u) {
    load_tile2(0u, 0u);
    uint32_t w[lane_words<K2>()];
    nc_exl3_ldg_lane_evict<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), w);
    r0 += PAIR_B;
    __syncthreads();

    for (uint32_t kt2 = 0u; kt2 < k_tiles; kt2 += 2u) {
      const uint32_t cur = (kt2 >> 1) & 1u;
      const uint32_t nxt = cur ^ 1u;
      if (kt2 + 2u < k_tiles) load_tile2(nxt, kt2 + 2u);

#pragma unroll
      for (uint32_t sub = 0u; sub < 2u; ++sub) {
        const uint32_t kt = kt2 + sub;
        if (kt >= k_tiles) break;
        uint32_t nw[lane_words<K2>()];
        const bool has_next = (kt + 1u < k_tiles);
        if (has_next) {
          nc_exl3_ldg_lane_evict<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), nw);
          r0 += PAIR_B;
        }

        uint32_t b0[2], b1[2];
        decode_lane<K2, CB_MCG>(w, static_cast<int>(lane), b0, b1);

        const uint32_t k_off = sub * 16u;
        const uint32_t in_off = static_cast<uint32_t>(input_at<K2>(static_cast<int>(t)));
        constexpr uint32_t IN_PAIR = static_cast<uint32_t>(input_pair<K2>());
        auto run_m = [&](uint32_t mb, float (&cc)[2][4]) {
          uint32_t af[4];
          af[0] = *reinterpret_cast<const uint32_t*>(sm.sm_x[cur] + (mb + g) * XLD + k_off + in_off);
          af[1] = *reinterpret_cast<const uint32_t*>(sm.sm_x[cur] + (mb + g + 8u) * XLD + k_off + in_off);
          af[2] = *reinterpret_cast<const uint32_t*>(sm.sm_x[cur] + (mb + g) * XLD + k_off + IN_PAIR + in_off);
          af[3] = *reinterpret_cast<const uint32_t*>(sm.sm_x[cur] + (mb + g + 8u) * XLD + k_off + IN_PAIR + in_off);
          mma16816(cc[0], af, b0);
          mma16816(cc[1], af, b1);
        };
        run_m(0u, c0);
        if (has_m1) run_m(16u, c1);
        if (has_m2) run_m(32u, c2);
        if (has_m3) run_m(48u, c3);

        while (w_idx < 8u && kt + 1u == kt_b[w_idx]) {
          if (w_idx == 0u) {
            save_tot(false);
            zero_c();
          } else if (w_idx < 7u) {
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
      if (kt2 + 2u < k_tiles) __syncthreads();
    }
  }

  const uint32_t c_sub = warp * 16u + 2u * t;
  auto emit_strip = [&](uint32_t mb, uint32_t r_cnt, const float (&cc)[2][4]) {
    __syncthreads();
    if (g < r_cnt) {
      sm.ep[g][c_sub + 0u] = cc[0][0];  sm.ep[g][c_sub + 1u] = cc[0][1];
      sm.ep[g][c_sub + 8u] = cc[1][0];  sm.ep[g][c_sub + 9u] = cc[1][1];
    }
    if (g + 8u < r_cnt) {
      sm.ep[g + 8u][c_sub + 0u] = cc[0][2];  sm.ep[g + 8u][c_sub + 1u] = cc[0][3];
      sm.ep[g + 8u][c_sub + 8u] = cc[1][2];  sm.ep[g + 8u][c_sub + 9u] = cc[1][3];
    }
    __syncthreads();
    if constexpr (K2 > FITQ) {
      nc_xp_fq2_fused_epilogue<IS_W1, 8u, 16u>(sm.ep, d, out_ptr, col0, b.offset + mb, r_cnt, out_stride, clamp_scale, warp, lane);
    } else {
      nc_xp_exl3_fused_epilogue<IS_W1, 8u, 16u>(sm.ep, d, out_ptr, col0, b.offset + mb, r_cnt, out_stride, clamp_scale, warp, lane);
    }
  };

  emit_strip(0u, (b.count < 16u) ? b.count : 16u, c0);
  if (b.count > 16u) emit_strip(16u, (b.count - 16u < 16u) ? (b.count - 16u) : 16u, c1);
  if (b.count > 32u) emit_strip(32u, (b.count - 32u < 16u) ? (b.count - 32u) : 16u, c2);
  if (b.count > 48u) emit_strip(48u, b.count - 48u, c3);
}

#define NC_XP_EXL3_P64_W1(SYM, K2) \
  extern "C" __global__ void __launch_bounds__(256) SYM( \
      const half* X, const NcExl3Expert* __restrict__ desc, const NcExl3Bucket* buckets, \
      const uint32_t* bucket_count, half* __restrict__ act_rot, NcExl3MoeArgs a) { \
    nc_xp_exl3_p64_fused_impl<K2, true>(X, desc, buckets, bucket_count, act_rot, a.latent, a.max_inter, a.latent, a.clamp_scale); \
  }

#define NC_XP_EXL3_P64_W2(SYM, K2) \
  extern "C" __global__ void __launch_bounds__(256) SYM( \
      const half* X, const NcExl3Expert* __restrict__ desc, const NcExl3Bucket* buckets, \
      const uint32_t* bucket_count, __nv_bfloat16* __restrict__ xp_out, NcExl3MoeArgs a) { \
    nc_xp_exl3_p64_fused_impl<K2, false>(X, desc, buckets, bucket_count, xp_out, a.max_inter, a.latent, a.latent, a.clamp_scale); \
  }

NC_XP_EXL3_P64_W1(nc_xp_exl3_w1_p64, 8)
NC_XP_EXL3_P64_W2(nc_xp_exl3_w2_p64, 8)
NC_XP_EXL3_P64_W1(nc_xp_exl3_k3_w1_p64, 6)
NC_XP_EXL3_P64_W2(nc_xp_exl3_k3_w2_p64, 6)
NC_XP_EXL3_P64_W1(nc_xp_fq2_k2p5_w1_p64, FITQ + 5)
NC_XP_EXL3_P64_W2(nc_xp_fq2_k2p5_w2_p64, FITQ + 5)
