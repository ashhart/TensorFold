// NemoChonk SM12.1 dead-neuron-pruned 4.0/3.0 bpw EXL3 MoE bucketing, decode MMA, and combine kernels.
#include "nc_exl3_moe_common.cuh"

// Group active (row, slot) pairs belonging to local experts [e_lo, e_lo + e_count) into <=bmax buckets.
extern "C" __global__ void __launch_bounds__(256) nc_xp_exl3_bucket(
    const uint32_t* tids,
    NcExl3Bucket* __restrict__ buckets,
    uint32_t* __restrict__ bucket_pairs,
    uint32_t* __restrict__ where,
    uint32_t* __restrict__ bucket_count,
    NcExl3MoeArgs a) {
  __shared__ uint32_t counts[512];
  __shared__ uint32_t cursors[512];
  __shared__ uint32_t sg_cnt[8];
  __shared__ uint32_t sg_bkt[8];
  qmm_frag::grid_launch();

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t ne = (a.e_count < 512u) ? a.e_count : 512u;
  const uint32_t pairs = a.rows * a.topk;

  for (uint32_t e = tid; e < 512u; e += 256u) counts[e] = 0u;
  qmm_frag::grid_wait();
  __syncthreads();

  for (uint32_t p = tid; p < pairs; p += 256u) {
    const uint32_t e = tids[p];
    if (e >= a.e_lo && e < a.e_lo + ne) {
      atomicAdd(&counts[e - a.e_lo], 1u);
    }
  }
  __syncthreads();

  const uint32_t e0 = tid;
  const uint32_t e1 = tid + 256u;
  const uint32_t c0 = (e0 < ne) ? counts[e0] : 0u;
  const uint32_t c1 = (e1 < ne) ? counts[e1] : 0u;
  const uint32_t c_sum = c0 + c1;
  const uint32_t bmax = (a.rows > 16u) ? 64u : 16u;
  const uint32_t bsh = (a.rows > 16u) ? 6u : 4u;
  const uint32_t nb0 = (c0 + bmax - 1u) >> bsh;
  const uint32_t nb1 = (c1 + bmax - 1u) >> bsh;
  const uint32_t nb_sum = nb0 + nb1;

  const uint32_t pc = nc_warp_excl_scan_u32(c_sum, lane);
  const uint32_t pb = nc_warp_excl_scan_u32(nb_sum, lane);
  if (lane == 31u) {
    sg_cnt[sg] = pc + c_sum;
    sg_bkt[sg] = pb + nb_sum;
  }
  __syncthreads();

  if (sg == 0u) {
    const uint32_t tc = (lane < 8u) ? sg_cnt[lane] : 0u;
    const uint32_t tb = (lane < 8u) ? sg_bkt[lane] : 0u;
    const uint32_t pc_sg = nc_warp_excl_scan_u32(tc, lane);
    const uint32_t pb_sg = nc_warp_excl_scan_u32(tb, lane);
    if (lane < 8u) {
      sg_cnt[lane] = pc_sg;
      sg_bkt[lane] = pb_sg;
      if (lane == 7u) {
        bucket_count[0] = pb_sg + tb;
        bucket_count[1] = pc_sg + tc;
      }
    }
  }
  __syncthreads();

  const uint32_t off0 = sg_cnt[sg] + pc;
  const uint32_t bo0 = sg_bkt[sg] + pb;
  if (e0 < ne) {
    cursors[e0] = off0;
    uint32_t rem = c0, cur = off0, bi = bo0;
    while (rem > 0u) {
      const uint32_t take = (rem < bmax) ? rem : bmax;
      buckets[bi++] = { e0, cur, take, 0u };
      cur += take;
      rem -= take;
    }
  }
  if (e1 < ne) {
    const uint32_t off1 = off0 + c0;
    cursors[e1] = off1;
    uint32_t rem = c1, cur = off1, bi = bo0 + nb0;
    while (rem > 0u) {
      const uint32_t take = (rem < bmax) ? rem : bmax;
      buckets[bi++] = { e1, cur, take, 0u };
      cur += take;
      rem -= take;
    }
  }
  __syncthreads();

  for (uint32_t p = tid; p < pairs; p += 256u) {
    const uint32_t e = tids[p];
    if (e >= a.e_lo && e < a.e_lo + ne) {
      const uint32_t slot = atomicAdd(&cursors[e - a.e_lo], 1u);
      bucket_pairs[slot] = p;
      where[p] = slot;
    } else {
      where[p] = 0xFFFFFFFFu;
    }
  }
}

// Gather rotated FP16 lat_in [rows, L] into bucket-sorted X_sorted [local_pairs, L].
extern "C" __global__ void __launch_bounds__(128) nc_xp_exl3_gather_x(
    const half* X_rot,
    const uint32_t* bucket_pairs,
    const uint32_t* bucket_count,
    half* __restrict__ X_sorted,
    NcExl3MoeArgs a) {
  qmm_frag::grid_launch();
  const uint32_t pos = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  qmm_frag::grid_wait();
  if (pos >= bucket_count[1]) return;
  const uint32_t src_row = bucket_pairs[pos] / a.topk;
  const uint32_t L8 = a.latent >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(X_rot + static_cast<uint64_t>(src_row) * a.latent);
  uint4* dst = reinterpret_cast<uint4*>(X_sorted + static_cast<uint64_t>(pos) * a.latent);
  for (uint32_t d = lane; d < L8; d += 32u) dst[d] = src[d];
}

// Fused W1 rot_out -> zero-mask (>= active_i) -> nc_clamped_relu2 -> W2 rot_in -> FP16 act_rot.
extern "C" __global__ void __launch_bounds__(128) nc_xp_exl3_act_rot_in(
    const float* sums_w1,
    const NcExl3Expert* __restrict__ desc,
    const uint32_t* tids,
    const uint32_t* bucket_pairs,
    const uint32_t* bucket_count,
    half* __restrict__ act_rot,
    NcExl3MoeArgs a) {
  qmm_frag::grid_launch();
  const uint32_t pos = blockIdx.y;
  const uint32_t blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  qmm_frag::grid_wait();
  if (pos >= bucket_count[1]) return;
  const uint32_t pair = bucket_pairs[pos];
  const uint32_t e = tids[pair];
  if (e < a.e_lo || e >= a.e_lo + a.e_count) return;
  const NcExl3Expert* d = desc + (e - a.e_lo);
  const uint32_t base = blk * 128u;
  if (base >= d->padded_i) return;

  const uint32_t col = base + lane * 4u;
  const uint64_t row_off = static_cast<uint64_t>(pos) * a.max_inter;
  const float4 sv = *reinterpret_cast<const float4*>(sums_w1 + row_off + col);
  float v[4] = { sv.x, sv.y, sv.z, sv.w };
  fwht128(v, static_cast<int>(lane));

  const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(d->w1_svh + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
  const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(d->w2_suh + col));
  const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
  const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
  const float svh[4] = { s0.x, s0.y, s1.x, s1.y };
  const float suh[4] = { u0.x, u0.y, u1.x, u1.y };
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float act = 0.0f;
    if (col + static_cast<uint32_t>(j) < d->active_i) {
      const float x = nc_bf16_round((v[j] * HAD_SCALE) * svh[j]);
      act = nc_bf16_round(nc_clamped_relu2(x, a.clamp_scale));
    }
    v[j] = act * suh[j];
  }
  fwht128(v, static_cast<int>(lane));
  const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
  const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
  *reinterpret_cast<uint2*>(act_rot + row_off + col) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

// W2 rot_out -> * w2_svh -> BF16 xp_out[pos, L].
extern "C" __global__ void __launch_bounds__(128) nc_xp_exl3_w2_out(
    const float* sums_w2,
    const NcExl3Expert* __restrict__ desc,
    const uint32_t* tids,
    const uint32_t* bucket_pairs,
    const uint32_t* bucket_count,
    __nv_bfloat16* __restrict__ xp_out,
    NcExl3MoeArgs a) {
  qmm_frag::grid_launch();
  const uint32_t pos = blockIdx.y;
  const uint32_t blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  if (blk * 128u >= a.latent) return;
  qmm_frag::grid_wait();
  if (pos >= bucket_count[1]) return;
  const uint32_t pair = bucket_pairs[pos];
  const uint32_t e = tids[pair];
  if (e < a.e_lo || e >= a.e_lo + a.e_count) return;
  const NcExl3Expert* d = desc + (e - a.e_lo);

  const uint32_t col = blk * 128u + lane * 4u;
  const uint64_t off = static_cast<uint64_t>(pos) * a.latent + col;
  const float4 sv = *reinterpret_cast<const float4*>(sums_w2 + off);
  float v[4] = { sv.x, sv.y, sv.z, sv.w };
  fwht128(v, static_cast<int>(lane));
  const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(d->w2_svh + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
  const float4 out4 = make_float4(
      (v[0] * HAD_SCALE) * s0.x,
      (v[1] * HAD_SCALE) * s0.y,
      (v[2] * HAD_SCALE) * s1.x,
      (v[3] * HAD_SCALE) * s1.y);
  *reinterpret_cast<uint2*>(xp_out + off) = nc_pack_bf4(out4);
}

// Combine local routed expert outputs into FP32 lat_sum[row, L] (supports EP where remote where[p]==0xFFFFFFFF).
extern "C" __global__ void __launch_bounds__(256) nc_xp_exl3_combine_local(
    const __nv_bfloat16* xp_out,
    const uint32_t* where,
    const float* tw,
    float* __restrict__ lat_sum,
    uint32_t rows,
    uint32_t latent,
    uint32_t topk) {
  __shared__ uint32_t s_wh[16];
  __shared__ float s_w[16];
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const uint32_t tid = threadIdx.x;
  qmm_frag::grid_wait();
  if (tid < topk) {
    s_wh[tid] = where[r * topk + tid];
    s_w[tid] = tw[r * topk + tid];
  }
  __syncthreads();

  const uint32_t L4 = latent >> 2;
  float4* dst = reinterpret_cast<float4*>(lat_sum + static_cast<uint64_t>(r) * latent);
  for (uint32_t d4 = tid; d4 < L4; d4 += 256u) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t k = 0u; k < topk; ++k) {
      const uint32_t wh = s_wh[k];
      if (wh != 0xFFFFFFFFu) {
        const float wk = s_w[k];
        const uint2 raw = reinterpret_cast<const uint2*>(xp_out + static_cast<uint64_t>(wh) * latent)[d4];
        const float4 xv = nc_bf16x4(raw);
        acc.x = fmaf(wk, xv.x, acc.x);
        acc.y = fmaf(wk, xv.y, acc.y);
        acc.z = fmaf(wk, xv.z, acc.z);
        acc.w = fmaf(wk, xv.w, acc.w);
      }
    }
    dst[d4] = acc;
  }
}

// High-CTA (32 N-cols/CTA, SK=8, 256 thr) software-pipelined W1 & W2 decode GEMM (0-ULP across MAX_R=4,8,16).
template <int K2, bool IS_W1, uint32_t MAX_R>
__device__ __forceinline__ void nc_xp_exl3_sk8_impl(
    const half* X,
    const NcExl3Expert* __restrict__ desc,
    const NcExl3Bucket* buckets,
    const uint32_t* bucket_pairs,
    const uint32_t* bucket_count,
    float* __restrict__ sums,
    uint32_t x_stride,
    uint32_t out_stride,
    uint32_t latent,
    uint32_t topk) {
  constexpr uint32_t TILE_B = static_cast<uint32_t>(tile_words<K2>() * 4);
  constexpr uint32_t PAIR_B = TILE_B * 2u;
  __shared__ float part[8][MAX_R][32];
  qmm_frag::grid_launch();
  const uint32_t bi = blockIdx.y;
  qmm_frag::grid_wait();
  if (bi >= bucket_count[0]) return;
  const NcExl3Bucket b = buckets[bi];
  const NcExl3Expert* d = desc + b.local_e;
  const uint32_t w0 = blockIdx.x * 32u;
  const uint32_t n_limit = IS_W1 ? d->padded_i : latent;
  if (w0 >= n_limit) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  const uint32_t k_tiles = (IS_W1 ? latent : d->padded_i) >> 4;
  const uint32_t kt0 = (k_tiles * warp) / 8u;
  const uint32_t kt1 = (k_tiles * (warp + 1u)) / 8u;

  const uint32_t in_off = static_cast<uint32_t>(input_at<K2>(static_cast<int>(t)));
  constexpr uint32_t IN_PAIR = static_cast<uint32_t>(input_pair<K2>());
  const bool live0 = g < b.count;
  const bool live1 = (MAX_R > 8u) && ((g + 8u) < b.count);
  const uint32_t r0_idx = live0 ? (IS_W1 ? (bucket_pairs[b.offset + g] / topk) : (b.offset + g)) : 0u;
  const uint32_t r1_idx = live1 ? (IS_W1 ? (bucket_pairs[b.offset + g + 8u] / topk) : (b.offset + g + 8u)) : 0u;
  const half* x0 = X + static_cast<uint64_t>(r0_idx) * x_stride + kt0 * 16u + in_off;
  const half* x1 = X + static_cast<uint64_t>(r1_idx) * x_stride + kt0 * 16u + in_off;
  const uint8_t* base_tr = IS_W1 ? d->w1_trellis : d->w2_trellis;
  const uint64_t n_stride = IS_W1 ? d->w1_n_stride : d->w2_n_stride;
  const uint8_t* r0 = base_tr + static_cast<uint64_t>(blockIdx.x) * n_stride + static_cast<uint64_t>(kt0) * PAIR_B;

  float d0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float d1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float d2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float d3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

  if (kt0 < kt1) {
    uint32_t w_lo[lane_words<K2>()], w_hi[lane_words<K2>()];
    nc_exl3_ldg_lane_evict<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), w_lo);
    nc_exl3_ldg_lane_evict<K2>(reinterpret_cast<const uint32_t*>(r0 + TILE_B), static_cast<int>(lane), w_hi);
    r0 += PAIR_B;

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
        nc_exl3_ldg_lane_evict<K2>(reinterpret_cast<const uint32_t*>(r0 + TILE_B), static_cast<int>(lane), nw_hi);
        r0 += PAIR_B;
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
  }

  if (live0) {
    part[warp][g][0u + 2u * t] = d0[0];  part[warp][g][1u + 2u * t] = d0[1];
    part[warp][g][8u + 2u * t] = d1[0];  part[warp][g][9u + 2u * t] = d1[1];
    part[warp][g][16u + 2u * t] = d2[0]; part[warp][g][17u + 2u * t] = d2[1];
    part[warp][g][24u + 2u * t] = d3[0]; part[warp][g][25u + 2u * t] = d3[1];
  }
  if (live1) {
    part[warp][g + 8u][0u + 2u * t] = d0[2];  part[warp][g + 8u][1u + 2u * t] = d0[3];
    part[warp][g + 8u][8u + 2u * t] = d1[2];  part[warp][g + 8u][9u + 2u * t] = d1[3];
    part[warp][g + 8u][16u + 2u * t] = d2[2]; part[warp][g + 8u][17u + 2u * t] = d2[3];
    part[warp][g + 8u][24u + 2u * t] = d3[2]; part[warp][g + 8u][25u + 2u * t] = d3[3];
  }
  __syncthreads();

  for (uint32_t r = warp; r < b.count; r += 8u) {
    float v = part[0][r][lane];
#pragma unroll
    for (uint32_t s = 1u; s < 8u; ++s) v += part[s][r][lane];
    sums[static_cast<uint64_t>(b.offset + r) * out_stride + w0 + lane] = v;
  }
}

#define NC_XP_EXL3_W1_DEF(SYM, K2, MR) \
  extern "C" __global__ void __launch_bounds__(256) SYM( \
      const half* X, const NcExl3Expert* __restrict__ desc, const NcExl3Bucket* buckets, \
      const uint32_t* bucket_pairs, const uint32_t* bucket_count, float* __restrict__ sums, \
      NcExl3MoeArgs a) { \
    nc_xp_exl3_sk8_impl<K2, true, MR>(X, desc, buckets, bucket_pairs, bucket_count, sums, a.latent, a.max_inter, a.latent, a.topk); \
  }

NC_XP_EXL3_W1_DEF(nc_xp_exl3_w1_m4, 8, 4u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_w1_m8, 8, 8u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_w1_m16, 8, 16u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_k3_w1_m4, 6, 4u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_k3_w1_m8, 6, 8u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_k3_w1_m16, 6, 16u)

#define NC_XP_EXL3_W2_DEF(SYM, K2, MR) \
  extern "C" __global__ void __launch_bounds__(256) SYM( \
      const half* X, const NcExl3Expert* __restrict__ desc, const NcExl3Bucket* buckets, \
      const uint32_t* bucket_count, float* __restrict__ sums, NcExl3MoeArgs a) { \
    nc_xp_exl3_sk8_impl<K2, false, MR>(X, desc, buckets, nullptr, bucket_count, sums, a.max_inter, a.latent, a.latent, a.topk); \
  }

NC_XP_EXL3_W2_DEF(nc_xp_exl3_w2_m4, 8, 4u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_w2_m8, 8, 8u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_w2_m16, 8, 16u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_k3_w2_m4, 6, 4u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_k3_w2_m8, 6, 8u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_k3_w2_m16, 6, 16u)

// Fused L2-resident W2 FWHT128 + BF16 round + weighted EP-local combine -> FP32 lat_sum[rows, L].
extern "C" __global__ void __launch_bounds__(32) nc_xp_exl3_w2_out_combine(
    const float* sums_w2,
    const NcExl3Expert* __restrict__ desc,
    const uint32_t* tids,
    const uint32_t* where,
    const float* tw,
    float* __restrict__ lat_sum,
    NcExl3MoeArgs a) {
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  const uint32_t blk = blockIdx.y;
  const uint32_t lane = threadIdx.x;
  if (r >= a.rows || blk * 128u >= a.latent) return;
  const uint32_t col = blk * 128u + lane * 4u;
  qmm_frag::grid_wait();

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const uint32_t base_p = r * a.topk;
  for (uint32_t k = 0u; k < a.topk; ++k) {
    const uint32_t wh = where[base_p + k];
    if (wh == 0xFFFFFFFFu) continue;
    const uint32_t e = tids[base_p + k];
    const NcExl3Expert* d = desc + (e - a.e_lo);
    const float wk = tw[base_p + k];
    const float4 sv = *reinterpret_cast<const float4*>(sums_w2 + static_cast<uint64_t>(wh) * a.latent + col);
    float v[4] = { sv.x, sv.y, sv.z, sv.w };
    fwht128(v, static_cast<int>(lane));
    const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(d->w2_svh + col));
    const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
    acc.x = fmaf(wk, nc_bf16_round((v[0] * HAD_SCALE) * s0.x), acc.x);
    acc.y = fmaf(wk, nc_bf16_round((v[1] * HAD_SCALE) * s0.y), acc.y);
    acc.z = fmaf(wk, nc_bf16_round((v[2] * HAD_SCALE) * s1.x), acc.z);
    acc.w = fmaf(wk, nc_bf16_round((v[3] * HAD_SCALE) * s1.y), acc.w);
  }
  *reinterpret_cast<float4*>(lat_sum + static_cast<uint64_t>(r) * a.latent + col) = acc;
}

// RMSNorm on FP32 lat_sum [rows, D] -> BF16 slice [rows, out_len] starting at out_off.
extern "C" __global__ void __launch_bounds__(256) nc_rms_norm_f32_to_bf16(
    const float* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    uint32_t rows,
    uint32_t D,
    uint32_t out_off,
    uint32_t out_len,
    float eps) {
  __shared__ float sg_ss[8];
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const float* xr = x + static_cast<uint64_t>(r) * D;
  __nv_bfloat16* yr = y + static_cast<uint64_t>(r) * out_len;
  qmm_frag::grid_wait();
  float ss = 0.0f;
  for (uint32_t d = tid; d < D; d += 256u) {
    const float v = xr[d];
    ss = fmaf(v, v, ss);
  }
  ss = nc_warp_sum(ss);
  if (lane == 0u) sg_ss[sg] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (uint32_t g = 0u; g < 8u; ++g) tot += sg_ss[g];
  const float rstd = rsqrtf(tot / static_cast<float>(D) + eps);
  if (((out_off & 3u) == 0u) && ((out_len & 3u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(xr + out_off) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(w + out_off) & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(yr) & 7u) == 0u)) {
    const uint32_t n4 = out_len >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(xr + out_off);
    const uint2* w4 = reinterpret_cast<const uint2*>(w + out_off);
    uint2* yr4 = reinterpret_cast<uint2*>(yr);
    for (uint32_t d4 = tid; d4 < n4; d4 += 256u) {
      const float4 xv = xr4[d4];
      const float4 wv = nc_bf16x4(__ldg(w4 + d4));
      yr4[d4] = nc_pack_bf4(make_float4(xv.x * rstd * wv.x, xv.y * rstd * wv.y, xv.z * rstd * wv.z, xv.w * rstd * wv.w));
    }
  } else {
    for (uint32_t d = tid; d < out_len; d += 256u) {
      const uint32_t s = out_off + d;
      yr[d] = __float2bfloat16(xr[s] * rstd * __bfloat162float(__ldg(w + s)));
    }
  }
}

// FITQ 2.0 (fq2p5: 2.5 bpw) dead-neuron-pruned MoE decode MMA and epilogue kernels.

extern "C" __global__ void __launch_bounds__(128) nc_xp_fq2_act_rot_in(
    const float* sums_w1,
    const NcExl3Expert* __restrict__ desc,
    const uint32_t* tids,
    const uint32_t* bucket_pairs,
    const uint32_t* bucket_count,
    half* __restrict__ act_rot,
    NcExl3MoeArgs a) {
  qmm_frag::grid_launch();
  const uint32_t pos = blockIdx.y;
  const uint32_t blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  qmm_frag::grid_wait();
  if (pos >= bucket_count[1]) return;
  const uint32_t pair = bucket_pairs[pos];
  const uint32_t e = tids[pair];
  if (e < a.e_lo || e >= a.e_lo + a.e_count) return;
  const NcExl3Expert* d = desc + (e - a.e_lo);
  const uint32_t base = blk * 128u;
  if (base >= d->padded_i) return;

  const uint32_t col = base + lane * 4u;
  const uint64_t row_off = static_cast<uint64_t>(pos) * a.max_inter;
  const float4 sv = *reinterpret_cast<const float4*>(sums_w1 + row_off + col);
  float v[4] = { sv.x, sv.y, sv.z, sv.w };
  nc_xp_fq2_finish(v, static_cast<int>(lane), reinterpret_cast<const float*>(d->w1_svh) + col);

  const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(d->w2_suh + col));
  const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
  const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
  const float suh[4] = { u0.x, u0.y, u1.x, u1.y };
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float act = 0.0f;
    if (col + static_cast<uint32_t>(j) < d->active_i) {
      const float x = nc_bf16_round(v[j]);
      act = nc_bf16_round(nc_clamped_relu2(x, a.clamp_scale));
    }
    v[j] = act * suh[j];
  }
  fwht128(v, static_cast<int>(lane));
  const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
  const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
  *reinterpret_cast<uint2*>(act_rot + row_off + col) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

extern "C" __global__ void __launch_bounds__(128) nc_xp_fq2_w2_out(
    const float* sums_w2, const NcExl3Expert* __restrict__ desc, const uint32_t* tids,
    const uint32_t* bucket_pairs, const uint32_t* bucket_count, __nv_bfloat16* __restrict__ xp_out,
    NcExl3MoeArgs a) {
  qmm_frag::grid_launch();
  const uint32_t pos = blockIdx.y;
  const uint32_t blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  if (blk * 128u >= a.latent) return;
  qmm_frag::grid_wait();
  if (pos >= bucket_count[1]) return;
  const uint32_t e = tids[bucket_pairs[pos]];
  if (e < a.e_lo || e >= a.e_lo + a.e_count) return;
  const NcExl3Expert* d = desc + (e - a.e_lo);
  const uint32_t col = blk * 128u + lane * 4u;
  const uint64_t off = static_cast<uint64_t>(pos) * a.latent + col;
  const float4 sv = *reinterpret_cast<const float4*>(sums_w2 + off);
  float v[4] = { sv.x, sv.y, sv.z, sv.w };
  nc_xp_fq2_finish(v, static_cast<int>(lane), reinterpret_cast<const float*>(d->w2_svh) + col);
  *reinterpret_cast<uint2*>(xp_out + off) = nc_pack_bf4(make_float4(v[0], v[1], v[2], v[3]));
}

extern "C" __global__ void __launch_bounds__(32) nc_xp_fq2_w2_out_combine(
    const float* sums_w2, const NcExl3Expert* __restrict__ desc, const uint32_t* tids,
    const uint32_t* where, const float* tw, float* __restrict__ lat_sum, NcExl3MoeArgs a) {
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  const uint32_t blk = blockIdx.y;
  const uint32_t lane = threadIdx.x;
  if (r >= a.rows || blk * 128u >= a.latent) return;
  const uint32_t col = blk * 128u + lane * 4u;
  qmm_frag::grid_wait();
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const uint32_t base_p = r * a.topk;
  for (uint32_t k = 0u; k < a.topk; ++k) {
    const uint32_t wh = where[base_p + k];
    if (wh == 0xFFFFFFFFu) continue;
    const NcExl3Expert* d = desc + (tids[base_p + k] - a.e_lo);
    const float wk = tw[base_p + k];
    const float4 sv = *reinterpret_cast<const float4*>(sums_w2 + static_cast<uint64_t>(wh) * a.latent + col);
    float v[4] = { sv.x, sv.y, sv.z, sv.w };
    nc_xp_fq2_finish(v, static_cast<int>(lane), reinterpret_cast<const float*>(d->w2_svh) + col);
    acc.x = fmaf(wk, nc_bf16_round(v[0]), acc.x);
    acc.y = fmaf(wk, nc_bf16_round(v[1]), acc.y);
    acc.z = fmaf(wk, nc_bf16_round(v[2]), acc.z);
    acc.w = fmaf(wk, nc_bf16_round(v[3]), acc.w);
  }
  *reinterpret_cast<float4*>(lat_sum + static_cast<uint64_t>(r) * a.latent + col) = acc;
}

NC_XP_EXL3_W1_DEF(nc_xp_fq2_k2p5_w1_m4, FITQ + 5, 4u)
NC_XP_EXL3_W1_DEF(nc_xp_fq2_k2p5_w1_m8, FITQ + 5, 8u)
NC_XP_EXL3_W1_DEF(nc_xp_fq2_k2p5_w1_m16, FITQ + 5, 16u)
NC_XP_EXL3_W2_DEF(nc_xp_fq2_k2p5_w2_m4, FITQ + 5, 4u)
NC_XP_EXL3_W2_DEF(nc_xp_fq2_k2p5_w2_m8, FITQ + 5, 8u)
NC_XP_EXL3_W2_DEF(nc_xp_fq2_k2p5_w2_m16, FITQ + 5, 16u)
