// Planted controls for NemoChonk CUDA TP=2 helper kernels (nc_tp.cu): each breaks its target gate on purpose.
#pragma once

struct NcCtlPutWords {
  uint32_t w[96];
};

struct NcCtlNormArgs {
  uint32_t D, x_stride, y_stride;
  float eps;
};

static __device__ __forceinline__ __nv_bfloat16 nc_ctl_bf16_rz(float x) {
  const uint32_t bits = __float_as_uint(x);
  const uint16_t raw = static_cast<uint16_t>(bits >> 16);
  return *reinterpret_cast<const __nv_bfloat16*>(&raw);
}

static __device__ __forceinline__ uint2 nc_ctl_pack_bf4_rz(float4 v) {
  const __nv_bfloat16 a0 = nc_ctl_bf16_rz(v.x);
  const __nv_bfloat16 a1 = nc_ctl_bf16_rz(v.y);
  const __nv_bfloat16 b0 = nc_ctl_bf16_rz(v.z);
  const __nv_bfloat16 b1 = nc_ctl_bf16_rz(v.w);
  const __nv_bfloat162 pa(a0, a1);
  const __nv_bfloat162 pb(b0, b1);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&pa), *reinterpret_cast<const uint32_t*>(&pb));
}

static __device__ __forceinline__ float4 nc_ctl_bf16x4(uint2 w) {
  const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
  const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
  const float2 fa = __bfloat1622float2(a);
  const float2 fb = __bfloat1622float2(b);
  return make_float4(fa.x, fa.y, fb.x, fb.y);
}

static __device__ __forceinline__ uint2 nc_ctl_pack_bf4_rn(float4 v) {
  const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

// Control (shapes): drops the last word when n > 0.
extern "C" __global__ void __launch_bounds__(128) nc_ctl_put_words(
    uint32_t* __restrict__ dst,
    uint32_t n,
    NcCtlPutWords words) {
  const uint32_t i = threadIdx.x;
  if (i + 1u < n && i < 96u) dst[i] = words.w[i];
}

// Control (shapes): exclusive lower bound tok > v_lo misses token v_lo.
extern "C" __global__ void __launch_bounds__(256) nc_ctl_embed_shard(
    const uint32_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    uint32_t D,
    uint32_t rows,
    uint32_t v_lo,
    uint32_t v_hi) {
  const uint32_t d4 = blockIdx.x * 256u + threadIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t D4 = D >> 2;
  if (d4 >= D4 || r >= rows) return;
  const uint32_t tok = ids[r];
  const uint2 p = (tok > v_lo && tok < v_hi)
      ? reinterpret_cast<const uint2*>(table + static_cast<uint64_t>(tok - v_lo) * D)[d4]
      : make_uint2(0u, 0u);
  reinterpret_cast<uint2*>(out + static_cast<uint64_t>(r) * D)[d4] = p;
}

// Control (shapes): skips writing stream 2 of the 3 wide residual streams.
extern "C" __global__ void __launch_bounds__(256) nc_ctl_replicate_wide(
    const __nv_bfloat16* __restrict__ x_emb,
    __nv_bfloat16* __restrict__ streams,
    uint32_t D,
    uint32_t rows) {
  const uint32_t d4 = blockIdx.x * 256u + threadIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t D4 = D >> 2;
  if (d4 >= D4 || r >= rows) return;
  const uint2 p = reinterpret_cast<const uint2*>(x_emb + static_cast<uint64_t>(r) * D)[d4];
  uint2* base = reinterpret_cast<uint2*>(streams + static_cast<uint64_t>(r) * 3u * D);
  base[0u * D4 + d4] = p;
  base[1u * D4 + d4] = p;
}

// Control (sums): accumulates RMS sum of squares in FP16 so large exact stress squares overflow.
extern "C" __global__ void __launch_bounds__(256) nc_ctl_mtp_prep_emb_fp16(
    const __nv_bfloat16* __restrict__ x_emb,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ cat_out,
    NcCtlNormArgs a) {
  __shared__ __half pe[8], ph[8];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t D = a.D, D4 = D >> 2;
  const uint2* e_row = reinterpret_cast<const uint2*>(x_emb + static_cast<uint64_t>(r) * D);
  const uint2* h_row = reinterpret_cast<const uint2*>(h_in + static_cast<uint64_t>(r) * D);
  float4 ev[8], hv[8];
  __half sse = __float2half(0.0f);
  __half ssh = __float2half(0.0f);
  uint32_t cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 e4 = nc_ctl_bf16x4(e_row[d4]);
    const float4 h4 = nc_ctl_bf16x4(h_row[d4]);
    ev[cnt] = e4;
    hv[cnt] = h4;
    sse = __hadd(sse, __float2half(e4.x * e4.x));
    sse = __hadd(sse, __float2half(e4.y * e4.y));
    sse = __hadd(sse, __float2half(e4.z * e4.z));
    sse = __hadd(sse, __float2half(e4.w * e4.w));
    ssh = __hadd(ssh, __float2half(h4.x * h4.x));
    ssh = __hadd(ssh, __float2half(h4.y * h4.y));
    ssh = __hadd(ssh, __float2half(h4.z * h4.z));
    ssh = __hadd(ssh, __float2half(h4.w * h4.w));
    cnt++;
  }
  for (int off = 16; off > 0; off >>= 1) {
    sse = __hadd(sse, __float2half(__shfl_xor_sync(0xFFFFFFFFu, __half2float(sse), off)));
    ssh = __hadd(ssh, __float2half(__shfl_xor_sync(0xFFFFFFFFu, __half2float(ssh), off)));
  }
  if (lane == 0u) {
    pe[sg] = sse;
    ph[sg] = ssh;
  }
  __syncthreads();
  __half tote = __float2half(0.0f);
  __half toth = __float2half(0.0f);
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    tote = __hadd(tote, pe[i]);
    toth = __hadd(toth, ph[i]);
  }
  const float rstde = rsqrtf(__half2float(tote) / static_cast<float>(D) + a.eps);
  const float rstdh = rsqrtf(__half2float(toth) / static_cast<float>(D) + a.eps);
  uint2* dst = reinterpret_cast<uint2*>(cat_out + static_cast<uint64_t>(r) * (2u * D));
  cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 nwe = nc_ctl_bf16x4(reinterpret_cast<const uint2*>(norm_e)[d4]);
    const float4 nwh = nc_ctl_bf16x4(reinterpret_cast<const uint2*>(norm_h)[d4]);
    dst[d4] = nc_ctl_pack_bf4_rn(make_float4(
        ev[cnt].x * rstde * nwe.x, ev[cnt].y * rstde * nwe.y,
        ev[cnt].z * rstde * nwe.z, ev[cnt].w * rstde * nwe.w));
    dst[D4 + d4] = nc_ctl_pack_bf4_rn(make_float4(
        hv[cnt].x * rstdh * nwh.x, hv[cnt].y * rstdh * nwh.y,
        hv[cnt].z * rstdh * nwh.z, hv[cnt].w * rstdh * nwh.w));
    cnt++;
  }
}

// Control (shapes): rounds BF16 outputs toward zero instead of nearest-even.
extern "C" __global__ void __launch_bounds__(256) nc_ctl_mtp_prep_emb_rtz(
    const __nv_bfloat16* __restrict__ x_emb,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ cat_out,
    NcCtlNormArgs a) {
  __shared__ float pe[8], ph[8];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t D = a.D, D4 = D >> 2;
  const uint2* e_row = reinterpret_cast<const uint2*>(x_emb + static_cast<uint64_t>(r) * D);
  const uint2* h_row = reinterpret_cast<const uint2*>(h_in + static_cast<uint64_t>(r) * D);
  float4 ev[8], hv[8];
  float sse = 0.0f, ssh = 0.0f;
  uint32_t cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 e4 = nc_ctl_bf16x4(e_row[d4]);
    const float4 h4 = nc_ctl_bf16x4(h_row[d4]);
    ev[cnt] = e4;
    hv[cnt] = h4;
    sse += e4.x * e4.x + e4.y * e4.y + e4.z * e4.z + e4.w * e4.w;
    ssh += h4.x * h4.x + h4.y * h4.y + h4.z * h4.z + h4.w * h4.w;
    cnt++;
  }
  for (int off = 16; off > 0; off >>= 1) {
    sse += __shfl_xor_sync(0xFFFFFFFFu, sse, off);
    ssh += __shfl_xor_sync(0xFFFFFFFFu, ssh, off);
  }
  if (lane == 0u) {
    pe[sg] = sse;
    ph[sg] = ssh;
  }
  __syncthreads();
  float tote = 0.0f, toth = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    tote += pe[i];
    toth += ph[i];
  }
  const float rstde = rsqrtf(tote / static_cast<float>(D) + a.eps);
  const float rstdh = rsqrtf(toth / static_cast<float>(D) + a.eps);
  uint2* dst = reinterpret_cast<uint2*>(cat_out + static_cast<uint64_t>(r) * (2u * D));
  cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 nwe = nc_ctl_bf16x4(reinterpret_cast<const uint2*>(norm_e)[d4]);
    const float4 nwh = nc_ctl_bf16x4(reinterpret_cast<const uint2*>(norm_h)[d4]);
    dst[d4] = nc_ctl_pack_bf4_rz(make_float4(
        ev[cnt].x * rstde * nwe.x, ev[cnt].y * rstde * nwe.y,
        ev[cnt].z * rstde * nwe.z, ev[cnt].w * rstde * nwe.w));
    dst[D4 + d4] = nc_ctl_pack_bf4_rz(make_float4(
        hv[cnt].x * rstdh * nwh.x, hv[cnt].y * rstdh * nwh.y,
        hv[cnt].z * rstdh * nwh.z, hv[cnt].w * rstdh * nwh.w));
    cnt++;
  }
}

// Control (shapes): truncates BF16 sums toward zero instead of nearest-even.
extern "C" __global__ void __launch_bounds__(256) nc_ctl_reduce_add_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ gathered,
    uint32_t n,
    uint32_t world) {
  const uint32_t idx = (blockIdx.x * 256u + threadIdx.x) * 4u;
  for (uint32_t i = idx; i < idx + 4u && i < n; ++i) {
    float s = __bfloat162float(gathered[i]);
    for (uint32_t r = 1u; r < world; ++r) s += __bfloat162float(gathered[static_cast<uint64_t>(r) * n + i]);
    dst[i] = nc_ctl_bf16_rz(s);
  }
}

// Control (shapes): rounds rank-1 FP32 partials through BF16 before adding.
extern "C" __global__ void __launch_bounds__(256) nc_ctl_reduce_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ gathered,
    uint32_t n,
    uint32_t world) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  if (i >= n) return;
  float s = gathered[i];
  for (uint32_t r = 1u; r < world; ++r) {
    s += __bfloat162float(__float2bfloat16(gathered[static_cast<uint64_t>(r) * n + i]));
  }
  dst[i] = s;
}

// Control (shapes): zeroes the first FP32 word at the BF16/FP32 pack seam.
extern "C" __global__ void __launch_bounds__(256) nc_ctl_pack_bf16_f32(
    uint8_t* __restrict__ dst,
    const __nv_bfloat16* __restrict__ a,
    uint32_t na,
    const float* __restrict__ b,
    uint32_t nb) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  const uint32_t a_u32 = na >> 1;
  const uint32_t total = a_u32 + nb;
  if (i >= total) return;
  uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
  if (i < a_u32) {
    d32[i] = reinterpret_cast<const uint32_t*>(a)[i];
  } else if (i == a_u32) {
    d32[i] = 0u;
  } else {
    d32[i] = reinterpret_cast<const uint32_t*>(b)[i - a_u32];
  }
}

// Control (shapes): rounds unpacked FP32 rank-1 partials through BF16 before adding.
extern "C" __global__ void __launch_bounds__(256) nc_ctl_unpack_reduce_bf16_f32(
    const uint8_t* __restrict__ gathered,
    __nv_bfloat16* __restrict__ out_a,
    uint32_t na,
    float* __restrict__ out_b,
    uint32_t nb,
    uint32_t world) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  const uint32_t a_u32 = na >> 1;
  const uint32_t stride_u32 = a_u32 + nb;
  if (i >= stride_u32) return;
  const uint32_t* g32 = reinterpret_cast<const uint32_t*>(gathered);
  if (i < a_u32) {
    const uint32_t u0 = g32[i];
    float2 acc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
    for (uint32_t r = 1u; r < world; ++r) {
      const uint32_t ur = g32[static_cast<uint64_t>(r) * stride_u32 + i];
      const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur));
      acc.x += v.x;
      acc.y += v.y;
    }
    const __nv_bfloat162 packed = __floats2bfloat162_rn(acc.x, acc.y);
    reinterpret_cast<uint32_t*>(out_a)[i] = *reinterpret_cast<const uint32_t*>(&packed);
  } else {
    const uint32_t j = i - a_u32;
    float s = __uint_as_float(g32[i]);
    for (uint32_t r = 1u; r < world; ++r) {
      s += __bfloat162float(__float2bfloat16(__uint_as_float(g32[static_cast<uint64_t>(r) * stride_u32 + i])));
    }
    out_b[j] = s;
  }
}

// Control (shapes): breaks equal-value ties in favor of the higher token ID instead of the lower ID.
extern "C" __global__ void __launch_bounds__(256) nc_ctl_argmax_parts_to_pairs(
    const uint2* __restrict__ parts,
    uint2* __restrict__ best_out,
    uint32_t total_parts) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint2* rp = parts + static_cast<uint64_t>(row) * total_parts;
  float bv = -INFINITY;
  uint32_t bi = 0u;
  for (uint32_t i = tid; i < total_parts; i += 256u) {
    const uint2 p = rp[i];
    const float v = __uint_as_float(p.x);
    if (v > bv || (v == bv && p.y > bi)) {
      bv = v;
      bi = p.y;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (ov > bv || (ov == bv && oi > bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0u) {
    s_v[sg] = bv;
    s_i[sg] = bi;
  }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_v[0];
    uint32_t ri = s_i[0];
    for (uint32_t w = 1u; w < 8u; ++w) {
      if (s_v[w] > rv || (s_v[w] == rv && s_i[w] > ri)) {
        rv = s_v[w];
        ri = s_i[w];
      }
    }
    best_out[row] = make_uint2(__float_as_uint(rv), ri);
  }
}

// Control (nonfinite): seeds from rank 0 directly so a rank-0 NaN beats a finite rank-1 candidate.
extern "C" __global__ void __launch_bounds__(32) nc_ctl_argmax_pairs_reduce(
    const uint2* __restrict__ gathered,
    uint32_t* __restrict__ out_tok,
    uint32_t rows,
    uint32_t pair_stride,
    uint32_t world) {
  const uint32_t r = threadIdx.x;
  if (r >= rows) return;
  const uint2 b = gathered[r];
  float bv = __uint_as_float(b.x);
  uint32_t bi = b.y;
  for (uint32_t w = 1u; w < world; ++w) {
    const uint2 p = gathered[static_cast<uint64_t>(w) * pair_stride + r];
    const float v = __uint_as_float(p.x);
    if (v > bv || (v == bv && p.y < bi)) {
      bv = v;
      bi = p.y;
    }
  }
  out_tok[r] = bi;
}

// Control (shapes): writes ranks in reversed vocabulary order.
extern "C" __global__ void __launch_bounds__(256) nc_ctl_deinterleave_logits(
    const float* __restrict__ gathered,
    float* __restrict__ dst,
    uint32_t rows,
    uint32_t v_local,
    uint32_t world) {
  const uint32_t col = blockIdx.x * 256u + threadIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t w = blockIdx.z;
  if (col >= v_local || r >= rows || w >= world) return;
  const uint64_t src_idx = (static_cast<uint64_t>(w) * rows + r) * v_local + col;
  const uint64_t dst_idx = static_cast<uint64_t>(r) * (static_cast<uint64_t>(world) * v_local)
      + static_cast<uint64_t>(world - 1u - w) * v_local + col;
  dst[dst_idx] = gathered[src_idx];
}
