// NemoChonk Wide Residual (3 streams), vectorized single-pass RMSNorm/LayerNorm, barrierless 32-thread Router
#include "nc_common.cuh"

struct WideArgs {
  uint32_t D;
  uint32_t rows;
  float eps;
  float max_forget;
  uint32_t has_extra;
  uint32_t has_read2;
};

struct NormArgs {
  uint32_t D;
  uint32_t x_stride;
  uint32_t y_stride;
  float eps;
};

struct RouteArgs {
  uint32_t experts;
  uint32_t topk;
  float routed_scale;
};

// Embed token IDs and replicate across 3 wide residual streams: streams[r, s, d] = tok_emb[ids[r], d]. Grid: ((D/4
extern "C" __global__ void __launch_bounds__(32) nc_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    RouteArgs a) {
  const uint32_t r = blockIdx.x;
  const uint32_t lane = threadIdx.x;
  const float* lr = logits + static_cast<uint64_t>(r) * a.experts;
  float keys[16], scores[16];
#pragma unroll
  for (uint32_t j = 0; j < 16u; ++j) {
    const uint32_t id = lane + (j << 5);
    if (id < a.experts) {
      const float sc = nc_sigmoid(lr[id]);
      float ky = sc + bias[id];
      if (isnan(ky)) ky = INFINITY;
      keys[j] = ky;
      scores[j] = sc;
    } else {
      keys[j] = -INFINITY;
      scores[j] = 0.0f;
    }
  }

  float picked_scores[16];
  uint32_t picked_ids[16];
  for (uint32_t k = 0; k < a.topk; ++k) {
    float bv = -INFINITY;
    uint32_t bid = 0xFFFFFFFFu;
    float bsc = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
      const float kv = keys[j];
      const uint32_t id = lane + (j << 5);
      if (kv > bv || (kv == bv && id < bid)) {
        bv = kv; bid = id; bsc = scores[j];
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const uint32_t oid = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
      const float osc = __shfl_xor_sync(0xFFFFFFFFu, bsc, off);
      if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; bsc = osc; }
    }
    if ((bid & 31u) == lane) keys[bid >> 5] = -INFINITY;
    if (lane == 0u) {
      picked_ids[k] = bid;
      picked_scores[k] = bsc;
    }
  }
  if (lane == 0u) {
    float sum = 0.0f;
    for (uint32_t k = 0; k < a.topk; ++k) sum += picked_scores[k];
    const float inv = (sum > 0.0f) ? (a.routed_scale / sum) : 0.0f;
    for (uint32_t k = 0; k < a.topk; ++k) {
      topk_ids[static_cast<uint64_t>(r) * a.topk + k] = picked_ids[k];
      topk_w[static_cast<uint64_t>(r) * a.topk + k] = picked_scores[k] * inv;
    }
  }
}

// 2-stage 128-block parallel FP32 argmax over V = 262144 (lower id wins tie, NaN ignored). Grid: (128, rows, 1)
extern "C" __global__ void __launch_bounds__(256) nc_argmax_f32_part(
    const float* __restrict__ logits,
    uint2* __restrict__ parts,
    uint32_t V) {
  __shared__ float sg_val[8];
  __shared__ uint32_t sg_id[8];
  const uint32_t p = blockIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t chunk = (V + 127u) / 128u;
  const uint32_t lo = p * chunk;
  const uint32_t hi = (lo + chunk < V) ? (lo + chunk) : V;
  const float* row = logits + static_cast<uint64_t>(r) * V;
  float bv = -INFINITY;
  uint32_t bid = 0xFFFFFFFFu;
  for (uint32_t i = lo + t; i < hi; i += 256u) {
    const float v = row[i];
    if (v > bv || (v == bv && i < bid)) { bv = v; bid = i; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oid = __shfl_down_sync(0xFFFFFFFFu, bid, off);
    if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) { sg_val[sg] = bv; sg_id[sg] = bid; }
  __syncthreads();
  if (t == 0u) {
    float v = -INFINITY;
    uint32_t id = 0xFFFFFFFFu;
#pragma unroll
    for (uint32_t g = 0; g < 8u; ++g) {
      if (sg_val[g] > v || (sg_val[g] == v && sg_id[g] < id)) { v = sg_val[g]; id = sg_id[g]; }
    }
    parts[static_cast<uint64_t>(r) * 128u + p] = make_uint2(__float_as_uint(v), id);
  }
}

// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) nc_argmax_f32_join(
    const uint2* __restrict__ parts,
    uint32_t* __restrict__ out) {
  __shared__ float sg_val[4];
  __shared__ uint32_t sg_id[4];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint2 pr = parts[static_cast<uint64_t>(r) * 128u + t];
  float bv = __uint_as_float(pr.x);
  uint32_t bid = pr.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oid = __shfl_down_sync(0xFFFFFFFFu, bid, off);
    if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) { sg_val[sg] = bv; sg_id[sg] = bid; }
  __syncthreads();
  if (t == 0u) {
    float v = -INFINITY;
    uint32_t id = 0u;
#pragma unroll
    for (uint32_t g = 0; g < 4u; ++g) {
      if (sg_val[g] > v || (sg_val[g] == v && sg_id[g] < id)) { v = sg_val[g]; id = sg_id[g]; }
    }
    out[r] = id;
  }
}

// Fused MTP input prep: embed(ids) + rms_norm(e, norm_e) + rms_norm(h, norm_h) -> concat [e_n, h_n]. Grid: (rows.
extern "C" __global__ void __launch_bounds__(256) nc_mtp_prep(
    const uint32_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ tok_emb_lo,
    const __nv_bfloat16* __restrict__ tok_emb_hi,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ cat_out,
    NormArgs a,
    uint32_t half_v) {
  __shared__ float pe[8], ph[8];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t D = a.D, D4 = D >> 2;
  const uint32_t tok = ids[r];
  const __nv_bfloat16* e_row = (tok < half_v)
      ? (tok_emb_lo + static_cast<uint64_t>(tok) * D)
      : (tok_emb_hi + static_cast<uint64_t>(tok - half_v) * D);
  const uint2* h_row = reinterpret_cast<const uint2*>(h_in + static_cast<uint64_t>(r) * D);
  float4 ev[4], hv[4];
  float sse = 0.0f, ssh = 0.0f;
  uint32_t cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 e4 = nc_load_bf16x4(e_row + d4 * 4u);
    const float4 h4 = nc_bf16x4(h_row[d4]);
    ev[cnt] = e4; hv[cnt] = h4;
    sse += nc_dot4(e4, e4);
    ssh += nc_dot4(h4, h4);
    cnt++;
  }
  sse = nc_warp_sum(sse);
  ssh = nc_warp_sum(ssh);
  if (lane == 0u) { pe[sg] = sse; ph[sg] = ssh; }
  __syncthreads();
  float tote = 0.0f, toth = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) { tote += pe[i]; toth += ph[i]; }
  const float rstde = rsqrtf(tote / static_cast<float>(D) + a.eps);
  const float rstdh = rsqrtf(toth / static_cast<float>(D) + a.eps);
  uint2* dst = reinterpret_cast<uint2*>(cat_out + static_cast<uint64_t>(r) * (2u * D));
  cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 nwe = nc_load_bf16x4(norm_e + d4 * 4u);
    const float4 nwh = nc_load_bf16x4(norm_h + d4 * 4u);
    dst[d4] = nc_pack_bf4(make_float4(
        ev[cnt].x * rstde * nwe.x, ev[cnt].y * rstde * nwe.y,
        ev[cnt].z * rstde * nwe.z, ev[cnt].w * rstde * nwe.w));
    dst[D4 + d4] = nc_pack_bf4(make_float4(
        hv[cnt].x * rstdh * nwh.x, hv[cnt].y * rstdh * nwh.y,
        hv[cnt].z * rstdh * nwh.z, hv[cnt].w * rstdh * nwh.w));
    cnt++;
  }
}

// Compact accepted non-contiguous speculative tree path rows in exact BF16 DSA KV + FP8 IX caches. Grid: 1, Block.
extern "C" __global__ void __launch_bounds__(256) nc_dsa_compact_path(
    __nv_bfloat16* __restrict__ kv_cache,
    uint8_t* __restrict__ ix_cache,
    uint32_t slot,
    uint32_t slot_keys,
    uint32_t base_pos,
    uint32_t kept,
    uint64_t keep_path,
    uint32_t has_ix) {
  const uint32_t t = threadIdx.x;
  const uint64_t sbase = static_cast<uint64_t>(slot) * slot_keys + base_pos;
  for (uint32_t k = 1u; k < kept; ++k) {
    const uint32_t src = static_cast<uint32_t>((keep_path >> (k * 4u)) & 0xFu);
    if (src != k) {
      const __nv_bfloat16* ks = kv_cache + (sbase + src) * 512u;
      __nv_bfloat16* kd = kv_cache + (sbase + k) * 512u;
      kd[t] = ks[t];
      kd[256u + t] = ks[256u + t];
      if (has_ix != 0u && t < 132u) {
        ix_cache[(sbase + k) * 132u + t] = ix_cache[(sbase + src) * 132u + t];
      }
    }
    __syncthreads();
  }
}
