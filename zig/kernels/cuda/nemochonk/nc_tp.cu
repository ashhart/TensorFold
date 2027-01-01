// CUDA SM12.1 TP=2 collective reductions, RoCE packing, vocab-sharded embedding/argmax, and step broadcast kernels.
#include "nc_common.cuh"

struct NcPutWords {
  uint32_t w[96];
};

struct TpNormArgs {
  uint32_t D, x_stride, y_stride;
  float eps;
};

// Zero-sync inline device write for Link.send headers and small payloads (<= 96 u32 words). Grid: (1), Block: (128).
extern "C" __global__ void __launch_bounds__(128) nc_put_words(
    uint32_t* __restrict__ dst,
    uint32_t n,
    NcPutWords words) {
  qmm_frag::grid_launch();
  const uint32_t i = threadIdx.x;
  qmm_frag::grid_wait();
  if (i < n && i < 96u) dst[i] = words.w[i];
}

// Vocab-sharded embedding lookup for TP=2: writes table[(tok - v_lo)*D] if tok in [v_lo, v_hi), else 0.
extern "C" __global__ void __launch_bounds__(256) nc_embed_shard(
    const uint32_t* ids,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    uint32_t D,
    uint32_t rows,
    uint32_t v_lo,
    uint32_t v_hi) {
  qmm_frag::grid_launch();
  const uint32_t d4 = blockIdx.x * 256u + threadIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t D4 = D >> 2;
  if (d4 >= D4 || r >= rows) return;
  qmm_frag::grid_wait();
  const uint32_t tok = ids[r];
  const uint2 p = (tok >= v_lo && tok < v_hi)
      ? nc_load_bf4_u2(table + static_cast<uint64_t>(tok - v_lo) * D + d4 * 4u)
      : make_uint2(0u, 0u);
  reinterpret_cast<uint2*>(out + static_cast<uint64_t>(r) * D)[d4] = p;
}

// Replicate reduced embedding rows [rows, D] into 3 wide residual streams [rows, 3, D].
extern "C" __global__ void __launch_bounds__(256) nc_replicate_wide(
    const __nv_bfloat16* x_emb,
    __nv_bfloat16* __restrict__ streams,
    uint32_t D,
    uint32_t rows) {
  qmm_frag::grid_launch();
  const uint32_t d4 = blockIdx.x * 256u + threadIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t D4 = D >> 2;
  if (d4 >= D4 || r >= rows) return;
  qmm_frag::grid_wait();
  const uint2 p = reinterpret_cast<const uint2*>(x_emb + static_cast<uint64_t>(r) * D)[d4];
  uint2* base = reinterpret_cast<uint2*>(streams + static_cast<uint64_t>(r) * 3u * D);
  base[0u * D4 + d4] = p;
  base[1u * D4 + d4] = p;
  base[2u * D4 + d4] = p;
}

// Fused MTP input prep taking pre-reduced BF16 x_emb[rows, D] for vocab-sharded embeddings.
extern "C" __global__ void __launch_bounds__(256) nc_mtp_prep_emb(
    const __nv_bfloat16* x_emb,
    const __nv_bfloat16* h_in,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ cat_out,
    TpNormArgs a) {
  __shared__ float pe[8], ph[8];
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t D = a.D, D4 = D >> 2;
  const uint2* e_row = reinterpret_cast<const uint2*>(x_emb + static_cast<uint64_t>(r) * D);
  const uint2* h_row = reinterpret_cast<const uint2*>(h_in + static_cast<uint64_t>(r) * D);
  qmm_frag::grid_wait();
  float4 ev[8], hv[8];
  float sse = 0.0f, ssh = 0.0f;
  uint32_t cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 e4 = nc_bf16x4(e_row[d4]);
    const float4 h4 = nc_bf16x4(h_row[d4]);
    ev[cnt] = e4;
    hv[cnt] = h4;
    sse += nc_dot4(e4, e4);
    ssh += nc_dot4(h4, h4);
    cnt++;
  }
  sse = nc_warp_sum(sse);
  ssh = nc_warp_sum(ssh);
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

// Deterministic rank-order sum of `world` gathered BF16 arrays [world, n] -> dst[n] (128b vectorized fast path).
extern "C" __global__ void __launch_bounds__(256) nc_reduce_add_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* gathered,
    uint32_t n,
    uint32_t world) {
  qmm_frag::grid_launch();
  const uint32_t idx = (blockIdx.x * 256u + threadIdx.x) * 8u;
  if (idx >= n) return;
  qmm_frag::grid_wait();
  if (((n & 7u) == 0u) && (idx + 7u < n) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(gathered) & 15u) == 0u)) {
    const uint4 g0 = *reinterpret_cast<const uint4*>(gathered + idx);
    float4 a0 = nc_bf16x4(make_uint2(g0.x, g0.y));
    float4 a1 = nc_bf16x4(make_uint2(g0.z, g0.w));
    for (uint32_t r = 1u; r < world; ++r) {
      const uint4 gr = *reinterpret_cast<const uint4*>(gathered + static_cast<uint64_t>(r) * n + idx);
      const float4 v0 = nc_bf16x4(make_uint2(gr.x, gr.y));
      const float4 v1 = nc_bf16x4(make_uint2(gr.z, gr.w));
      a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
      a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
    }
    const uint2 p0 = nc_pack_bf4(a0);
    const uint2 p1 = nc_pack_bf4(a1);
    *reinterpret_cast<uint4*>(dst + idx) = make_uint4(p0.x, p0.y, p1.x, p1.y);
  } else {
    const uint32_t end = (idx + 8u < n) ? (idx + 8u) : n;
    for (uint32_t i = idx; i < end; ++i) {
      float s = __bfloat162float(gathered[i]);
      for (uint32_t r = 1u; r < world; ++r) s += __bfloat162float(gathered[static_cast<uint64_t>(r) * n + i]);
      dst[i] = __float2bfloat16(s);
    }
  }
}

// Deterministic rank-order sum of `world` gathered FP32 arrays [world, n] -> dst[n] (128b float4 fast path).
extern "C" __global__ void __launch_bounds__(256) nc_reduce_add_f32(
    float* __restrict__ dst,
    const float* gathered,
    uint32_t n,
    uint32_t world) {
  qmm_frag::grid_launch();
  const uint32_t idx = (blockIdx.x * 256u + threadIdx.x) * 4u;
  if (idx >= n) return;
  qmm_frag::grid_wait();
  if (((n & 3u) == 0u) && (idx + 3u < n) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(gathered) & 15u) == 0u)) {
    float4 acc = *reinterpret_cast<const float4*>(gathered + idx);
    for (uint32_t r = 1u; r < world; ++r) {
      const float4 v = *reinterpret_cast<const float4*>(gathered + static_cast<uint64_t>(r) * n + idx);
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    *reinterpret_cast<float4*>(dst + idx) = acc;
  } else {
    const uint32_t end = (idx + 4u < n) ? (idx + 4u) : n;
    for (uint32_t i = idx; i < end; ++i) {
      float s = gathered[i];
      for (uint32_t r = 1u; r < world; ++r) s += gathered[static_cast<uint64_t>(r) * n + i];
      dst[i] = s;
    }
  }
}

// Fused pack: [a_bf16 (na elems), b_f32 (nb elems)] -> contiguous byte buffer for 1 single RoCE allGather.
extern "C" __global__ void __launch_bounds__(256) nc_pack_bf16_f32(
    uint8_t* __restrict__ dst,
    const __nv_bfloat16* a,
    uint32_t na,
    const float* b,
    uint32_t nb) {
  qmm_frag::grid_launch();
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  const uint32_t a_u32 = na >> 1;
  const uint32_t total = a_u32 + nb;
  if (i >= total) return;
  qmm_frag::grid_wait();
  uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
  if (i < a_u32) {
    d32[i] = reinterpret_cast<const uint32_t*>(a)[i];
  } else {
    d32[i] = reinterpret_cast<const uint32_t*>(b)[i - a_u32];
  }
}

// Fused unpack+reduce for world ranks from 1 RoCE allGather -> out_a (BF16) + out_b (FP32).
extern "C" __global__ void __launch_bounds__(256) nc_unpack_reduce_bf16_f32(
    const uint8_t* gathered,
    __nv_bfloat16* __restrict__ out_a,
    uint32_t na,
    float* __restrict__ out_b,
    uint32_t nb,
    uint32_t world) {
  qmm_frag::grid_launch();
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  const uint32_t a_u32 = na >> 1;
  const uint32_t stride_u32 = a_u32 + nb;
  if (i >= stride_u32) return;
  qmm_frag::grid_wait();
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
    reinterpret_cast<uint32_t*>(out_a)[i] = nc_pack_bf2_u32(acc.x, acc.y);
  } else {
    const uint32_t j = i - a_u32;
    float s = __uint_as_float(g32[i]);
    for (uint32_t r = 1u; r < world; ++r) s += __uint_as_float(g32[static_cast<uint64_t>(r) * stride_u32 + i]);
    out_b[j] = s;
  }
}

// Join `total_parts` ArgmaxPartOut {float val, uint32_t idx} per row -> local best ArgmaxPartOut per row.
extern "C" __global__ void __launch_bounds__(256) nc_argmax_parts_to_pairs(
    const uint2* parts,
    uint2* __restrict__ best_out,
    uint32_t total_parts) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  qmm_frag::grid_launch();
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint2* rp = parts + static_cast<uint64_t>(row) * total_parts;
  qmm_frag::grid_wait();
  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t i = tid; i < total_parts; i += 256u) {
    const uint2 p = rp[i];
    const float v = __uint_as_float(p.x);
    const uint32_t idx = p.y;
    if (v > bv || (v == bv && idx < bi)) {
      bv = v;
      bi = idx;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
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
      if (s_v[w] > rv || (s_v[w] == rv && s_i[w] < ri)) {
        rv = s_v[w];
        ri = s_i[w];
      }
    }
    best_out[row] = make_uint2(__float_as_uint(rv), ri);
  }
}

// Reduce gathered [world, pair_stride] ArgmaxPartOut -> global winning token out_tok[rows]. Grid: (1), Block: (32).
extern "C" __global__ void __launch_bounds__(32) nc_argmax_pairs_reduce(
    const uint2* gathered,
    uint32_t* __restrict__ out_tok,
    uint32_t rows,
    uint32_t pair_stride,
    uint32_t world) {
  qmm_frag::grid_launch();
  const uint32_t r = threadIdx.x;
  if (r >= rows) return;
  qmm_frag::grid_wait();
  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t w = 0u; w < world; ++w) {
    const uint2 p = gathered[static_cast<uint64_t>(w) * pair_stride + r];
    const float v = __uint_as_float(p.x);
    if (v > bv || (v == bv && p.y < bi)) {
      bv = v;
      bi = p.y;
    }
  }
  out_tok[r] = bi;
}

// Reorder gathered [world, rows, v_local] FP32 logits -> [rows, world * v_local] FP32 logits (float4 fast path).
extern "C" __global__ void __launch_bounds__(256) nc_deinterleave_logits(
    const float* gathered,
    float* __restrict__ dst,
    uint32_t rows,
    uint32_t v_local,
    uint32_t world) {
  qmm_frag::grid_launch();
  const uint32_t col0 = (blockIdx.x * 256u + threadIdx.x) * 4u;
  const uint32_t r = blockIdx.y;
  const uint32_t w = blockIdx.z;
  if (col0 >= v_local || r >= rows || w >= world) return;
  qmm_frag::grid_wait();
  const uint64_t src_base = (static_cast<uint64_t>(w) * rows + r) * v_local + col0;
  const uint64_t dst_base = static_cast<uint64_t>(r) * (static_cast<uint64_t>(world) * v_local) + static_cast<uint64_t>(w) * v_local + col0;
  if (((v_local & 3u) == 0u) && (col0 + 3u < v_local) &&
      ((reinterpret_cast<uintptr_t>(gathered) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
    *reinterpret_cast<float4*>(dst + dst_base) = *reinterpret_cast<const float4*>(gathered + src_base);
  } else {
    const uint32_t rem = (v_local - col0 < 4u) ? (v_local - col0) : 4u;
    for (uint32_t k = 0u; k < rem; ++k) dst[dst_base + k] = gathered[src_base + k];
  }
}
