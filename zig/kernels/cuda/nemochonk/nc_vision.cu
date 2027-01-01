// NemoChonk Pixtral 30-layer ViT Vision Encoder CUDA SM12.1 kernels + wide residual vision scatter.
#include "nc_common.cuh"

struct NcScatterVisArgs {
  uint32_t count;
  uint32_t D;
  uint32_t dst_off;
  uint32_t src_off;
};

// Grid: ((D/8 + 255)/256, count, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_scatter_vis_wide(
    const uint4* vis,
    uint4* __restrict__ streams,
    NcScatterVisArgs a) {
  qmm_frag::grid_launch();
  const uint32_t d8 = a.D >> 3u;
  const uint32_t c = blockIdx.x * 256u + threadIdx.x;
  const uint32_t r = blockIdx.y;
  if (c >= d8 || r >= a.count) return;
  qmm_frag::grid_wait();
  const uint4 v = vis[static_cast<uint64_t>(a.src_off + r) * d8 + c];
  const uint64_t base = static_cast<uint64_t>(a.dst_off + r) * 3u * d8;
  streams[base + c] = v;
  streams[base + d8 + c] = v;
  streams[base + 2u * d8 + c] = v;
}

struct NcVisNormArgs {
  uint32_t rows;
  uint32_t D;
  float eps;
};

// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_vis_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    NcVisNormArgs a) {
  __shared__ float part[8];
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  if (r >= a.rows) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t d4 = a.D >> 2u;
  const uint2* xr = reinterpret_cast<const uint2*>(x + static_cast<uint64_t>(r) * a.D);
  uint2* yr = reinterpret_cast<uint2*>(y + static_cast<uint64_t>(r) * a.D);
  qmm_frag::grid_wait();
  float4 buf[8];
  float sum2 = 0.0f;
  uint32_t n_it = 0u;
  for (uint32_t d = tid; d < d4; d += 256u) {
    const float4 v = nc_bf16x4(xr[d]);
    buf[n_it++] = v;
    sum2 += nc_dot4(v, v);
  }
  const float ss = nc_warp_sum(sum2);
  if (lane == 0u) part[sg] = ss;
  __syncthreads();
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float inv = rsqrtf(tot / static_cast<float>(a.D) + a.eps);
  uint32_t it = 0u;
  for (uint32_t d = tid; d < d4; d += 256u) {
    const float4 nw = nc_load_bf16x4(w + d * 4u);
    const float4 v = buf[it++];
    yr[d] = nc_pack_bf4(make_float4(v.x * inv * nw.x, v.y * inv * nw.y, v.z * inv * nw.z, v.w * inv * nw.w));
  }
}

// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_vis_add_rmsnorm(
    __nv_bfloat16* x,
    const __nv_bfloat16* upd,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    NcVisNormArgs a) {
  __shared__ float part[8];
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  if (r >= a.rows) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t d4 = a.D >> 2u;
  uint2* xr = reinterpret_cast<uint2*>(x + static_cast<uint64_t>(r) * a.D);
  const uint2* ur = reinterpret_cast<const uint2*>(upd + static_cast<uint64_t>(r) * a.D);
  uint2* yr = reinterpret_cast<uint2*>(y + static_cast<uint64_t>(r) * a.D);
  qmm_frag::grid_wait();
  float4 buf[8];
  float sum2 = 0.0f;
  uint32_t n_it = 0u;
  for (uint32_t d = tid; d < d4; d += 256u) {
    const float4 xv = nc_bf16x4(xr[d]);
    const float4 uv = nc_bf16x4(ur[d]);
    const float4 vf = nc_round_bf4(make_float4(xv.x + uv.x, xv.y + uv.y, xv.z + uv.z, xv.w + uv.w));
    xr[d] = nc_pack_bf4(vf);
    buf[n_it++] = vf;
    sum2 += nc_dot4(vf, vf);
  }
  const float ss = nc_warp_sum(sum2);
  if (lane == 0u) part[sg] = ss;
  __syncthreads();
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float inv = rsqrtf(tot / static_cast<float>(a.D) + a.eps);
  uint32_t it = 0u;
  for (uint32_t d = tid; d < d4; d += 256u) {
    const float4 nw = nc_load_bf16x4(w + d * 4u);
    const float4 v = buf[it++];
    yr[d] = nc_pack_bf4(make_float4(v.x * inv * nw.x, v.y * inv * nw.y, v.z * inv * nw.z, v.w * inv * nw.w));
  }
}

struct NcVisAddArgs {
  uint32_t rows;
  uint32_t D;
};

// Grid: ((D/4 + 255)/256, rows, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_vis_add_inplace(
    __nv_bfloat16* x,
    const __nv_bfloat16* upd,
    NcVisAddArgs a) {
  qmm_frag::grid_launch();
  const uint32_t d4 = a.D >> 2u;
  const uint32_t c = blockIdx.x * 256u + threadIdx.x;
  const uint32_t r = blockIdx.y;
  if (c >= d4 || r >= a.rows) return;
  qmm_frag::grid_wait();
  const uint64_t idx = static_cast<uint64_t>(r) * d4 + c;
  uint2* xp = reinterpret_cast<uint2*>(x);
  const uint2* up = reinterpret_cast<const uint2*>(upd);
  const float4 xv = nc_bf16x4(xp[idx]);
  const float4 uv = nc_bf16x4(up[idx]);
  xp[idx] = nc_pack_bf4(make_float4(xv.x + uv.x, xv.y + uv.y, xv.z + uv.z, xv.w + uv.w));
}

struct NcVisRopeArgs {
  uint32_t N;
  uint32_t H;
  uint32_t gw;
  uint32_t half_mode;
  float theta;
};

// Pixtral 2D RoPE + pack Q/K/V from [N, 3*H*128] into head-major [H, N, 128]. Grid: (N, H, 1), Block: (64, 1, 1).
extern "C" __global__ void __launch_bounds__(64) nc_vis_rope2d_pack(
    const __nv_bfloat16* qkv,
    __nv_bfloat16* __restrict__ qh,
    __nv_bfloat16* __restrict__ kh,
    __nv_bfloat16* __restrict__ vh,
    NcVisRopeArgs a) {
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t j = threadIdx.x;
  if (r >= a.N || h >= a.H || j >= 64u) return;
  const uint32_t y = r / a.gw;
  const uint32_t x = r % a.gw;
  const bool is_h = (j < 32u);
  const float exp_v = is_h ? (-static_cast<float>(4u * j) / 128.0f) : (-static_cast<float>(4u * (j - 32u) + 2u) / 128.0f);
  const float angle = static_cast<float>(is_h ? y : x) * powf(a.theta, exp_v);
  float sn, cs;
  sincosf(angle, &sn, &cs);
  const uint32_t hd = a.H * 128u;
  const uint64_t row_base = static_cast<uint64_t>(r) * (3u * hd) + static_cast<uint64_t>(h) * 128u;
  const uint64_t dst = (static_cast<uint64_t>(h) * a.N + r) * 128u;
  const uint32_t i0 = (a.half_mode == 0u) ? (2u * j) : j;
  const uint32_t i1 = (a.half_mode == 0u) ? (2u * j + 1u) : (j + 64u);
  qmm_frag::grid_wait();
  const float q0 = __bfloat162float(qkv[row_base + i0]);
  const float q1 = __bfloat162float(qkv[row_base + i1]);
  qh[dst + i0] = __float2bfloat16(q0 * cs - q1 * sn);
  qh[dst + i1] = __float2bfloat16(q0 * sn + q1 * cs);
  const float k0 = __bfloat162float(qkv[row_base + hd + i0]);
  const float k1 = __bfloat162float(qkv[row_base + hd + i1]);
  kh[dst + i0] = __float2bfloat16(k0 * cs - k1 * sn);
  kh[dst + i1] = __float2bfloat16(k0 * sn + k1 * cs);
  vh[dst + i0] = qkv[row_base + 2u * hd + i0];
  vh[dst + i1] = qkv[row_base + 2u * hd + i1];
}

struct NcVisAttnArgs {
  uint32_t N;
  uint32_t H;
  float scale;
};

// Bidirectional FlashAttention (head_dim=128, 1 warp/(h,r)). Grid: ((H+3)/4, N, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) nc_vis_attn(
    const uint2* qh,
    const uint2* kh,
    const uint2* vh,
    uint2* __restrict__ out,
    NcVisAttnArgs a) {
  qmm_frag::grid_launch();
  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t h = blockIdx.x * 4u + sg;
  const uint32_t r = blockIdx.y;
  if (h >= a.H || r >= a.N) return;
  const uint64_t hbase = static_cast<uint64_t>(h) * a.N * 32u;
  qmm_frag::grid_wait();
  const float4 q0 = nc_bf16x4(qh[hbase + static_cast<uint64_t>(r) * 32u + lane]);
  const float4 q = make_float4(q0.x * a.scale, q0.y * a.scale, q0.z * a.scale, q0.w * a.scale);
  float m = -INFINITY;
  float l = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  uint2 k_cur = kh[hbase + lane];
  uint2 v_cur = vh[hbase + lane];
  for (uint32_t j = 0u; j < a.N; ++j) {
    uint2 k_nxt, v_nxt;
    if (j + 1u < a.N) {
      const uint64_t noff = hbase + static_cast<uint64_t>(j + 1u) * 32u + lane;
      k_nxt = kh[noff];
      v_nxt = vh[noff];
    }
    const float4 k = nc_bf16x4(k_cur);
    const float sc = nc_warp_sum(nc_dot4(q, k));
    const float nm = (isnan(m) || isnan(sc)) ? NAN : fmaxf(m, sc);
    const float al = (m == -INFINITY && !isnan(nm)) ? 0.0f : expf(m - nm);
    const float pv = (sc == -INFINITY && nm == -INFINITY) ? 0.0f : expf(sc - nm);
    l = fmaf(l, al, pv);
    const float4 v = nc_bf16x4(v_cur);
    acc.x = fmaf(pv, v.x, acc.x * al);
    acc.y = fmaf(pv, v.y, acc.y * al);
    acc.z = fmaf(pv, v.z, acc.z * al);
    acc.w = fmaf(pv, v.w, acc.w * al);
    m = nm;
    if (j + 1u < a.N) { k_cur = k_nxt; v_cur = v_nxt; }
  }
  const float inv = 1.0f / l;
  out[(static_cast<uint64_t>(r) * a.H + h) * 32u + lane] =
      nc_pack_bf4(make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv));
}

struct NcVisSwigluArgs {
  uint32_t N;
  uint32_t I;
};

// Grid: ((I/4 + 255)/256, N, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_vis_swiglu(
    const uint2* gate_up,
    uint2* __restrict__ out,
    NcVisSwigluArgs a) {
  qmm_frag::grid_launch();
  const uint32_t i4 = a.I >> 2u;
  const uint32_t c = blockIdx.x * 256u + threadIdx.x;
  const uint32_t r = blockIdx.y;
  if (c >= i4 || r >= a.N) return;
  qmm_frag::grid_wait();
  const uint64_t sb = static_cast<uint64_t>(r) * (2u * i4);
  const float4 g = nc_bf16x4(gate_up[sb + c]);
  const float4 u = nc_bf16x4(gate_up[sb + i4 + c]);
  out[static_cast<uint64_t>(r) * i4 + c] = nc_pack_bf4(make_float4(
      nc_silu(g.x) * u.x, nc_silu(g.y) * u.y, nc_silu(g.z) * u.z, nc_silu(g.w) * u.w));
}

struct NcVisMergeArgs {
  uint32_t gh;
  uint32_t gw;
  uint32_t D;
};

// Grid: ((D*4 + 255)/256, (gh/2)*(gw/2), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_vis_patch_merge(
    const __nv_bfloat16* x,
    __nv_bfloat16* __restrict__ out,
    NcVisMergeArgs a) {
  qmm_frag::grid_launch();
  const uint32_t mh = a.gh >> 1u;
  const uint32_t mw = a.gw >> 1u;
  const uint32_t tokens = mh * mw;
  const uint32_t per = a.D * 4u;
  const uint32_t within = blockIdx.x * 256u + threadIdx.x;
  const uint32_t tok = blockIdx.y;
  if (within >= per || tok >= tokens) return;
  qmm_frag::grid_wait();
  const uint32_t ch = within >> 2u;
  const uint32_t lane = within & 3u;
  const uint32_t row = (tok / mw) * 2u + (lane >> 1u);
  const uint32_t col = (tok % mw) * 2u + (lane & 1u);
  out[static_cast<uint64_t>(tok) * per + within] = x[(static_cast<uint64_t>(row) * a.gw + col) * a.D + ch];
}

struct NcVisGeluArgs {
  uint32_t total4;
};

// Grid: ((total4 + 255)/256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_vis_gelu_tanh(
    uint2* x,
    NcVisGeluArgs a) {
  qmm_frag::grid_launch();
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  if (i >= a.total4) return;
  qmm_frag::grid_wait();
  const float4 v = nc_bf16x4(x[i]);
  auto g = [](float z) -> float {
    const float inner = 0.7978845608028654f * (z + 0.044715f * z * z * z);
    return 0.5f * z * (1.0f + tanhf(inner));
  };
  x[i] = nc_pack_bf4(make_float4(g(v.x), g(v.y), g(v.z), g(v.w)));
}
