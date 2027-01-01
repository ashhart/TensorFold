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

// Embed token IDs and replicate across 3 wide residual streams: streams[r, s, d] = tok_emb[ids[r], d]. Grid: ((D/4 +
extern "C" __global__ void __launch_bounds__(256) nc_embed_wide(
    const uint32_t* ids,
    const __nv_bfloat16* __restrict__ table_lo,
    const __nv_bfloat16* __restrict__ table_hi,
    __nv_bfloat16* __restrict__ streams,
    uint32_t D,
    uint32_t rows,
    uint32_t half_v) {
  qmm_frag::grid_launch();
  const uint32_t d4 = blockIdx.x * 256u + threadIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t D4 = D >> 2;
  if (d4 >= D4 || r >= rows) return;
  qmm_frag::grid_wait();
  const uint32_t tok = ids[r];
  const __nv_bfloat16* src = (tok < half_v)
      ? (table_lo + static_cast<uint64_t>(tok) * D)
      : (table_hi + static_cast<uint64_t>(tok - half_v) * D);
  const uint2 p = nc_load_bf4_u2(src + d4 * 4u);
  uint2* base = reinterpret_cast<uint2*>(streams + static_cast<uint64_t>(r) * 3u * D);
  base[0u * D4 + d4] = p;
  base[1u * D4 + d4] = p;
  base[2u * D4 + d4] = p;
}

extern "C" __global__ void __launch_bounds__(256) nc_embed_one(
    const uint32_t* ids,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    uint32_t D,
    uint32_t rows) {
  qmm_frag::grid_launch();
  const uint32_t d4 = blockIdx.x * 256u + threadIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t D4 = D >> 2;
  if (d4 >= D4 || r >= rows) return;
  qmm_frag::grid_wait();
  const uint32_t tok = ids[r];
  const uint2 p = nc_load_bf4_u2(table + static_cast<uint64_t>(tok) * D + d4 * 4u);
  reinterpret_cast<uint2*>(out + static_cast<uint64_t>(r) * D)[d4] = p;
}

// Vectorized single-pass Read from 3 wide residual streams + RMSNorm (1 or 2 reads). Grid: (rows, 1, 1), Block
extern "C" __global__ void __launch_bounds__(256) nc_wide_read_norm(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    const __nv_bfloat16* __restrict__ read_logit2,
    const __nv_bfloat16* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    WideArgs a) {
  __shared__ float part1[8], part2[8];
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  if (r >= a.rows) return;

  const uint32_t D = a.D;
  const uint32_t D4 = D >> 2;
  float f1[3], f2[3];
#pragma unroll
  for (uint32_t s = 0; s < 3; ++s) {
    f1[s] = nc_bf16_round(nc_sigmoid(__bfloat162float(__ldg(read_logit1 + s))));
    if (a.has_read2) f2[s] = nc_bf16_round(nc_sigmoid(__bfloat162float(__ldg(read_logit2 + s))));
  }

  const uint2* base = reinterpret_cast<const uint2*>(streams + static_cast<uint64_t>(r) * 3u * D);
  qmm_frag::grid_wait();
  float4 m1_reg[4], m2_reg[4];
  float ss1 = 0.0f, ss2 = 0.0f;
  uint32_t cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 s0 = nc_bf16x4(base[0u * D4 + d4]);
    const float4 s1 = nc_bf16x4(base[1u * D4 + d4]);
    const float4 s2 = nc_bf16x4(base[2u * D4 + d4]);
    const float4 m1 = nc_round_bf4(make_float4(
        fmaf(f1[2], s2.x, fmaf(f1[1], s1.x, f1[0] * s0.x)),
        fmaf(f1[2], s2.y, fmaf(f1[1], s1.y, f1[0] * s0.y)),
        fmaf(f1[2], s2.z, fmaf(f1[1], s1.z, f1[0] * s0.z)),
        fmaf(f1[2], s2.w, fmaf(f1[1], s1.w, f1[0] * s0.w))));
    m1_reg[cnt] = m1;
    ss1 += nc_dot4(m1, m1);
    if (a.has_read2) {
      const float4 m2 = nc_round_bf4(make_float4(
          fmaf(f2[2], s2.x, fmaf(f2[1], s1.x, f2[0] * s0.x)),
          fmaf(f2[2], s2.y, fmaf(f2[1], s1.y, f2[0] * s0.y)),
          fmaf(f2[2], s2.z, fmaf(f2[1], s1.z, f2[0] * s0.z)),
          fmaf(f2[2], s2.w, fmaf(f2[1], s1.w, f2[0] * s0.w))));
      m2_reg[cnt] = m2;
      ss2 += nc_dot4(m2, m2);
    }
    cnt++;
  }
  ss1 = nc_warp_sum(ss1);
  if (a.has_read2) ss2 = nc_warp_sum(ss2);
  if (lane == 0u) {
    part1[sg] = ss1;
    if (a.has_read2) part2[sg] = ss2;
  }
  __syncthreads();
  float tot1 = 0.0f, tot2 = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    tot1 += part1[i];
    if (a.has_read2) tot2 += part2[i];
  }
  const float rstd1 = rsqrtf(tot1 / static_cast<float>(D) + a.eps);
  const float rstd2 = a.has_read2 ? rsqrtf(tot2 / static_cast<float>(D) + a.eps) : 0.0f;
  uint2* o1 = reinterpret_cast<uint2*>(out1 + static_cast<uint64_t>(r) * D);
  uint2* o2 = reinterpret_cast<uint2*>(out2 + static_cast<uint64_t>(r) * D);
  cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 nw1 = nc_load_bf16x4(norm_w1 + d4 * 4u);
    o1[d4] = nc_pack_bf4(make_float4(
        m1_reg[cnt].x * rstd1 * nw1.x,
        m1_reg[cnt].y * rstd1 * nw1.y,
        m1_reg[cnt].z * rstd1 * nw1.z,
        m1_reg[cnt].w * rstd1 * nw1.w));
    if (a.has_read2) {
      const float4 nw2 = nc_load_bf16x4(norm_w2 + d4 * 4u);
      o2[d4] = nc_pack_bf4(make_float4(
          m2_reg[cnt].x * rstd2 * nw2.x,
          m2_reg[cnt].y * rstd2 * nw2.y,
          m2_reg[cnt].z * rstd2 * nw2.z,
          m2_reg[cnt].w * rstd2 * nw2.w));
    }
    cnt++;
  }
}

// Vectorized single-pass Fused Wide Write + next Wide Read (1 or 2 reads) + RMSNorm! Grid: (rows, 1, 1), Block
extern "C" __global__ void __launch_bounds__(256) nc_wide_write_read(
    __nv_bfloat16* streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ ret_logit,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    const __nv_bfloat16* __restrict__ read_logit2,
    const __nv_bfloat16* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    WideArgs a) {
  __shared__ float part1[8], part2[8];
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  if (r >= a.rows) return;

  const uint32_t D = a.D;
  const uint32_t D4 = D >> 2;
  float ww[3], ret[3], f1[3], f2[3];
#pragma unroll
  for (uint32_t s = 0; s < 3; ++s) {
    ww[s] = nc_bf16_round(2.0f * nc_sigmoid(__bfloat162float(__ldg(write_logit + s))));
    ret[s] = nc_bf16_round(1.0f - a.max_forget * nc_sigmoid(-__bfloat162float(__ldg(ret_logit + s))));
    f1[s] = nc_bf16_round(nc_sigmoid(__bfloat162float(__ldg(read_logit1 + s))));
    if (a.has_read2) f2[s] = nc_bf16_round(nc_sigmoid(__bfloat162float(__ldg(read_logit2 + s))));
  }

  uint2* base = reinterpret_cast<uint2*>(streams + static_cast<uint64_t>(r) * 3u * D);
  const uint2* upd = reinterpret_cast<const uint2*>(update + static_cast<uint64_t>(r) * D);
  const uint2* ext = reinterpret_cast<const uint2*>(extra_update + static_cast<uint64_t>(r) * D);
  qmm_frag::grid_wait();
  float4 m1_reg[4], m2_reg[4];
  float ss1 = 0.0f, ss2 = 0.0f;
  uint32_t cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    float4 u = nc_bf16x4(upd[d4]);
    if (a.has_extra) {
      const float4 e = nc_bf16x4(ext[d4]);
      u = nc_round_bf4(make_float4(u.x + e.x, u.y + e.y, u.z + e.z, u.w + e.w));
    }
    const float4 b0 = nc_bf16x4(base[0u * D4 + d4]);
    const float4 b1 = nc_bf16x4(base[1u * D4 + d4]);
    const float4 b2 = nc_bf16x4(base[2u * D4 + d4]);
    const float4 s0 = nc_round_bf4(make_float4(
        fmaf(u.x, ww[0], b0.x * ret[0]), fmaf(u.y, ww[0], b0.y * ret[0]),
        fmaf(u.z, ww[0], b0.z * ret[0]), fmaf(u.w, ww[0], b0.w * ret[0])));
    const float4 s1 = nc_round_bf4(make_float4(
        fmaf(u.x, ww[1], b1.x * ret[1]), fmaf(u.y, ww[1], b1.y * ret[1]),
        fmaf(u.z, ww[1], b1.z * ret[1]), fmaf(u.w, ww[1], b1.w * ret[1])));
    const float4 s2 = nc_round_bf4(make_float4(
        fmaf(u.x, ww[2], b2.x * ret[2]), fmaf(u.y, ww[2], b2.y * ret[2]),
        fmaf(u.z, ww[2], b2.z * ret[2]), fmaf(u.w, ww[2], b2.w * ret[2])));
    base[0u * D4 + d4] = nc_pack_bf4(s0);
    base[1u * D4 + d4] = nc_pack_bf4(s1);
    base[2u * D4 + d4] = nc_pack_bf4(s2);
    const float4 m1 = nc_round_bf4(make_float4(
        fmaf(f1[2], s2.x, fmaf(f1[1], s1.x, f1[0] * s0.x)),
        fmaf(f1[2], s2.y, fmaf(f1[1], s1.y, f1[0] * s0.y)),
        fmaf(f1[2], s2.z, fmaf(f1[1], s1.z, f1[0] * s0.z)),
        fmaf(f1[2], s2.w, fmaf(f1[1], s1.w, f1[0] * s0.w))));
    m1_reg[cnt] = m1;
    ss1 += nc_dot4(m1, m1);
    if (a.has_read2) {
      const float4 m2 = nc_round_bf4(make_float4(
          fmaf(f2[2], s2.x, fmaf(f2[1], s1.x, f2[0] * s0.x)),
          fmaf(f2[2], s2.y, fmaf(f2[1], s1.y, f2[0] * s0.y)),
          fmaf(f2[2], s2.z, fmaf(f2[1], s1.z, f2[0] * s0.z)),
          fmaf(f2[2], s2.w, fmaf(f2[1], s1.w, f2[0] * s0.w))));
      m2_reg[cnt] = m2;
      ss2 += nc_dot4(m2, m2);
    }
    cnt++;
  }
  ss1 = nc_warp_sum(ss1);
  if (a.has_read2) ss2 = nc_warp_sum(ss2);
  if (lane == 0u) {
    part1[sg] = ss1;
    if (a.has_read2) part2[sg] = ss2;
  }
  __syncthreads();
  float tot1 = 0.0f, tot2 = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    tot1 += part1[i];
    if (a.has_read2) tot2 += part2[i];
  }
  const float rstd1 = rsqrtf(tot1 / static_cast<float>(D) + a.eps);
  const float rstd2 = a.has_read2 ? rsqrtf(tot2 / static_cast<float>(D) + a.eps) : 0.0f;
  uint2* o1 = reinterpret_cast<uint2*>(out1 + static_cast<uint64_t>(r) * D);
  uint2* o2 = reinterpret_cast<uint2*>(out2 + static_cast<uint64_t>(r) * D);
  cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 nw1 = nc_load_bf16x4(norm_w1 + d4 * 4u);
    o1[d4] = nc_pack_bf4(make_float4(
        m1_reg[cnt].x * rstd1 * nw1.x,
        m1_reg[cnt].y * rstd1 * nw1.y,
        m1_reg[cnt].z * rstd1 * nw1.z,
        m1_reg[cnt].w * rstd1 * nw1.w));
    if (a.has_read2) {
      const float4 nw2 = nc_load_bf16x4(norm_w2 + d4 * 4u);
      o2[d4] = nc_pack_bf4(make_float4(
          m2_reg[cnt].x * rstd2 * nw2.x,
          m2_reg[cnt].y * rstd2 * nw2.y,
          m2_reg[cnt].z * rstd2 * nw2.z,
          m2_reg[cnt].w * rstd2 * nw2.w));
    }
    cnt++;
  }
}

// Standalone Wide Write. Grid: ((D+255)/256, rows, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_wide_write(
    __nv_bfloat16* streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ ret_logit,
    WideArgs a) {
  qmm_frag::grid_launch();
  const uint32_t d = blockIdx.x * 256u + threadIdx.x;
  const uint32_t r = blockIdx.y;
  if (d >= a.D || r >= a.rows) return;
  float ww[3], ret[3];
#pragma unroll
  for (uint32_t s = 0; s < 3; ++s) {
    ww[s] = nc_bf16_round(2.0f * nc_sigmoid(__bfloat162float(__ldg(write_logit + s))));
    ret[s] = nc_bf16_round(1.0f - a.max_forget * nc_sigmoid(-__bfloat162float(__ldg(ret_logit + s))));
  }
  qmm_frag::grid_wait();
  float u = __bfloat162float(update[static_cast<uint64_t>(r) * a.D + d]);
  if (a.has_extra) u = nc_bf16_round(u + __bfloat162float(extra_update[static_cast<uint64_t>(r) * a.D + d]));
  __nv_bfloat16* base = streams + static_cast<uint64_t>(r) * 3u * a.D;
#pragma unroll
  for (uint32_t s = 0; s < 3; ++s) {
    base[s * a.D + d] = __float2bfloat16(fmaf(u, ww[s], __bfloat162float(base[s * a.D + d]) * ret[s]));
  }
}

// Vectorized single-pass RMSNorm: Grid (rows, 1, 1), Block (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_rms_norm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    NormArgs a) {
  __shared__ float part[8];
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t D4 = a.D >> 2;
  const uint2* xr = reinterpret_cast<const uint2*>(x + static_cast<uint64_t>(r) * a.x_stride);
  uint2* yr = reinterpret_cast<uint2*>(y + static_cast<uint64_t>(r) * a.y_stride);
  qmm_frag::grid_wait();
  float4 vr[4];
  float ss = 0.0f;
  uint32_t cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 v = nc_bf16x4(xr[d4]);
    vr[cnt++] = v;
    ss += nc_dot4(v, v);
  }
  ss = nc_warp_sum(ss);
  if (lane == 0u) part[sg] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) tot += part[i];
  const float rstd = rsqrtf(tot / static_cast<float>(a.D) + a.eps);
  cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 nw = nc_load_bf16x4(w + d4 * 4u);
    yr[d4] = nc_pack_bf4(make_float4(
        vr[cnt].x * rstd * nw.x, vr[cnt].y * rstd * nw.y,
        vr[cnt].z * rstd * nw.z, vr[cnt].w * rstd * nw.w));
    cnt++;
  }
}

// Residual add (res += upd [+ extra]) + RMSNorm -> y (for MTP). Grid (rows, 1, 1), Block (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_add_rms_norm(
    __nv_bfloat16* res,
    const __nv_bfloat16* upd,
    const __nv_bfloat16* extra,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    WideArgs a) {
  __shared__ float part[8];
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  if (r >= a.rows) return;
  const uint32_t D4 = a.D >> 2;
  uint2* rr = reinterpret_cast<uint2*>(res + static_cast<uint64_t>(r) * a.D);
  const uint2* ur = reinterpret_cast<const uint2*>(upd + static_cast<uint64_t>(r) * a.D);
  const uint2* er = reinterpret_cast<const uint2*>(extra + static_cast<uint64_t>(r) * a.D);
  uint2* yr = reinterpret_cast<uint2*>(y + static_cast<uint64_t>(r) * a.D);
  qmm_frag::grid_wait();
  float4 vr[4];
  float ss = 0.0f;
  uint32_t cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    float4 u = nc_bf16x4(ur[d4]);
    if (a.has_extra) {
      const float4 e = nc_bf16x4(er[d4]);
      u = nc_round_bf4(make_float4(u.x + e.x, u.y + e.y, u.z + e.z, u.w + e.w));
    }
    const float4 rv = nc_bf16x4(rr[d4]);
    const float4 v = nc_round_bf4(make_float4(rv.x + u.x, rv.y + u.y, rv.z + u.z, rv.w + u.w));
    rr[d4] = nc_pack_bf4(v);
    vr[cnt++] = v;
    ss += nc_dot4(v, v);
  }
  ss = nc_warp_sum(ss);
  if (lane == 0u) part[sg] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) tot += part[i];
  const float rstd = rsqrtf(tot / static_cast<float>(a.D) + a.eps);
  cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 nw = nc_load_bf16x4(w + d4 * 4u);
    yr[d4] = nc_pack_bf4(make_float4(
        vr[cnt].x * rstd * nw.x, vr[cnt].y * rstd * nw.y,
        vr[cnt].z * rstd * nw.z, vr[cnt].w * rstd * nw.w));
    cnt++;
  }
}

// LayerNorm with weight + bias (DSA indexer q_input_norm [3072]). Grid (rows, 1, 1), Block (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_layer_norm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ y,
    NormArgs a) {
  __shared__ float psum[8], pvar[8];
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const __nv_bfloat16* xr = x + static_cast<uint64_t>(r) * a.x_stride;
  __nv_bfloat16* yr = y + static_cast<uint64_t>(r) * a.y_stride;
  qmm_frag::grid_wait();
  if (a.D <= 4096u) {
    float xv[16];
    float s = 0.0f;
    uint32_t cnt = 0u;
    for (uint32_t d = t; d < a.D; d += 256u) {
      const float xval = __bfloat162float(xr[d]);
      xv[cnt++] = xval;
      s += xval;
    }
    s = nc_warp_sum(s);
    if (lane == 0u) psum[sg] = s;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) tot += psum[i];
    const float mean = tot / static_cast<float>(a.D);
    float v = 0.0f;
    for (uint32_t i = 0u; i < cnt; ++i) {
      const float diff = xv[i] - mean;
      v = fmaf(diff, diff, v);
    }
    v = nc_warp_sum(v);
    if (lane == 0u) pvar[sg] = v;
    __syncthreads();
    float vtot = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) vtot += pvar[i];
    const float rstd = rsqrtf(vtot / static_cast<float>(a.D) + a.eps);
    uint32_t idx = 0u;
    for (uint32_t d = t; d < a.D; d += 256u) {
      yr[d] = __float2bfloat16(fmaf((xv[idx++] - mean) * rstd, __bfloat162float(__ldg(w + d)), __bfloat162float(__ldg(b + d))));
    }
    return;
  }
  float s = 0.0f;
  for (uint32_t d = t; d < a.D; d += 256u) s += __bfloat162float(xr[d]);
  s = nc_warp_sum(s);
  if (lane == 0u) psum[sg] = s;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) tot += psum[i];
  const float mean = tot / static_cast<float>(a.D);
  float v = 0.0f;
  for (uint32_t d = t; d < a.D; d += 256u) {
    const float diff = __bfloat162float(xr[d]) - mean;
    v = fmaf(diff, diff, v);
  }
  v = nc_warp_sum(v);
  if (lane == 0u) pvar[sg] = v;
  __syncthreads();
  float vtot = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) vtot += pvar[i];
  const float rstd = rsqrtf(vtot / static_cast<float>(a.D) + a.eps);
  for (uint32_t d = t; d < a.D; d += 256u) {
    yr[d] = __float2bfloat16(fmaf((__bfloat162float(xr[d]) - mean) * rstd, __bfloat162float(__ldg(w + d)), __bfloat162float(__ldg(b + d))));
  }
}


// Fused dual RMSNorm on the same input (mtp_res -> x_mixer AND x_shortcut). Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_dual_rms_norm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w1,
    __nv_bfloat16* __restrict__ y1,
    const __nv_bfloat16* __restrict__ w2,
    __nv_bfloat16* __restrict__ y2,
    NormArgs a) {
  __shared__ float part[8];
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t D4 = a.D >> 2;
  const uint2* xr = reinterpret_cast<const uint2*>(x + static_cast<uint64_t>(r) * a.x_stride);
  uint2* yr1 = reinterpret_cast<uint2*>(y1 + static_cast<uint64_t>(r) * a.y_stride);
  uint2* yr2 = reinterpret_cast<uint2*>(y2 + static_cast<uint64_t>(r) * a.y_stride);
  qmm_frag::grid_wait();
  float4 vr[4];
  float ss = 0.0f;
  uint32_t cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 v = nc_bf16x4(xr[d4]);
    vr[cnt++] = v;
    ss += nc_dot4(v, v);
  }
  ss = nc_warp_sum(ss);
  if (lane == 0u) part[sg] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) tot += part[i];
  const float rstd = rsqrtf(tot / static_cast<float>(a.D) + a.eps);
  cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 nw1 = nc_load_bf16x4(w1 + d4 * 4u);
    const float4 nw2 = nc_load_bf16x4(w2 + d4 * 4u);
    const float4 vs = make_float4(vr[cnt].x * rstd, vr[cnt].y * rstd, vr[cnt].z * rstd, vr[cnt].w * rstd);
    yr1[d4] = nc_pack_bf4(make_float4(vs.x * nw1.x, vs.y * nw1.y, vs.z * nw1.z, vs.w * nw1.w));
    yr2[d4] = nc_pack_bf4(make_float4(vs.x * nw2.x, vs.y * nw2.y, vs.z * nw2.z, vs.w * nw2.w));
    cnt++;
  }
}
