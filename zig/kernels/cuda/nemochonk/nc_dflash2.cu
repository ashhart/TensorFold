// NemoChonk-Nano-95B DFlash2 (DFlash2DraftModel) CUDA SM12.1 kernels + target block-readout tap.
#include "nc_common.cuh"

struct NcTapArgs { uint32_t rows, width, taps, at; };
struct Df2NormArgs { uint32_t rows, width; float eps; uint32_t add; };
struct Df2ConvArgs { uint32_t rows, width, block, groups, side, taps; };
struct Df2ConvNormArgs { uint32_t rows, width, block, groups, side, taps; float eps; };
struct Df2PrepArgs { uint32_t rows, heads, kv_heads, pos0, stride, q_off, k_off, v_off, ring, rope; float eps, theta; };
struct Df2VecArgs { uint32_t rows, pos0, heads, groups, blocks, chunk, first; float scale; uint32_t hi, window, ring, floor; };
struct Df2ActArgs { uint32_t rows, width; };
struct Df2TopkArgs { uint32_t rows, vocab, k, stride, chunks, has_lut; };
struct Df2WalkArgs { uint32_t slots, rank, top, vocab; float softcap, inv_t; };

__device__ __forceinline__ float nc_df2_bf_f32(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  return __uint_as_float(u);
}

__device__ __forceinline__ float4 nc_df2_ld4(const __nv_bfloat16* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) return nc_bf16x4(*reinterpret_cast<const uint2*>(p));
  return make_float4(__bfloat162float(p[0]), __bfloat162float(p[1]), __bfloat162float(p[2]), __bfloat162float(p[3]));
}

// Target block-readout tap: scatter [rows, width] BF16 into [rows, taps, width] slot `at`.
extern "C" __global__ void __launch_bounds__(64) nc_tap(
    const __nv_bfloat16* __restrict__ R, NcTapArgs a, __nv_bfloat16* __restrict__ F) {
  qmm_frag::grid_launch();
  const uint32_t d4 = blockIdx.x * 64u + threadIdx.x, r = blockIdx.y;
  if (d4 * 4u >= a.width || r >= a.rows) return;
  const uint32_t w4 = a.width >> 2;
  qmm_frag::grid_wait();
  reinterpret_cast<uint2*>(F)[(static_cast<uint64_t>(r) * a.taps + a.at) * w4 + d4] =
      reinterpret_cast<const uint2*>(R)[static_cast<uint64_t>(r) * w4 + d4];
}

// Unscaled target tok_embeddings lookup (split lo/hi at half_v) -> FP32 residual rows.
extern "C" __global__ void __launch_bounds__(64) nc_df2_embed(
    const uint32_t* __restrict__ ids, const __nv_bfloat16* __restrict__ E_lo,
    const __nv_bfloat16* __restrict__ E_hi, uint32_t half_v, Df2NormArgs a, float* __restrict__ R) {
  const uint32_t d4 = blockIdx.x * 64u + threadIdx.x, r = blockIdx.y;
  if (d4 * 4u >= a.width || r >= a.rows) return;
  const uint32_t tok = ids[r];
  const __nv_bfloat16* tbl = (tok < half_v) ? E_lo : E_hi;
  const uint32_t row = (tok < half_v) ? tok : (tok - half_v);
  *reinterpret_cast<float4*>(R + static_cast<uint64_t>(r) * a.width + d4 * 4u) =
      nc_load_bf16x4(tbl + static_cast<uint64_t>(row) * a.width + d4 * 4u);
}

// Qwen3/Ricursive RMSNorm over FP32 residual rows, with optional BF16-rounded residual addition into R.
extern "C" __global__ void __launch_bounds__(256) nc_df2_norm(
    float* __restrict__ R, const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ w, Df2NormArgs a, __nv_bfloat16* __restrict__ out) {
  qmm_frag::grid_launch();
  const uint32_t row = blockIdx.x, t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (row >= a.rows) return;
  __shared__ float part[8];
  qmm_frag::grid_wait();
  float* r = R + static_cast<uint64_t>(row) * a.width;
  const __nv_bfloat16* x = X + static_cast<uint64_t>(row) * a.width;
  float sum = 0.0f;
  for (uint32_t i = t; i < a.width; i += 256u) {
    float v = r[i];
    if (a.add != 0u) { v = nc_bf16_round(v + __bfloat162float(x[i])); r[i] = v; }
    sum = fmaf(v, v, sum);
  }
  const float sg_sum = nc_warp_sum(sum);
  if (lane == 0u) part[sg] = sg_sum;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (uint32_t s = 0u; s < 8u; ++s) total += part[s];
  const float inv = rsqrtf(total / static_cast<float>(a.width) + a.eps);
  __nv_bfloat16* y = out + static_cast<uint64_t>(row) * a.width;
  for (uint32_t i = t; i < a.width; i += 256u) y[i] = __float2bfloat16(__bfloat162float(w[i]) * nc_bf16_round(r[i] * inv));
}

// Qwen3/Ricursive RMSNorm over BF16 rows (fc output -> hidden_norm). Grid: (rows), Block: 256.
extern "C" __global__ void __launch_bounds__(256) nc_df2_norm16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ w,
    Df2NormArgs a,
    __nv_bfloat16* __restrict__ out) {
  qmm_frag::grid_launch();
  const uint32_t row = blockIdx.x, t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (row >= a.rows) return;
  __shared__ float part[8];
  qmm_frag::grid_wait();
  const __nv_bfloat16* x = X + static_cast<uint64_t>(row) * a.width;
  float sum = 0.0f;
  for (uint32_t i = t; i < a.width; i += 256u) {
    const float v = __bfloat162float(x[i]);
    sum = fmaf(v, v, sum);
  }
  const float sg_sum = nc_warp_sum(sum);
  if (lane == 0u) part[sg] = sg_sum;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (uint32_t s = 0u; s < 8u; ++s) total += part[s];
  const float inv = rsqrtf(total / static_cast<float>(a.width) + a.eps);
  __nv_bfloat16* y = out + static_cast<uint64_t>(row) * a.width;
  for (uint32_t i = t; i < a.width; i += 256u) {
    y[i] = __float2bfloat16(__bfloat162float(w[i]) * nc_bf16_round(__bfloat162float(x[i]) * inv));
  }
}

// Dynamic causal block conv: side 0 prepare, side 1 finish, taps=4; grid ((width+255)/256, rows), block 256.
extern "C" __global__ void __launch_bounds__(256) nc_df2_conv(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ D,
    const __nv_bfloat16* __restrict__ base,
    Df2ConvArgs a,
    __nv_bfloat16* __restrict__ Y) {
  qmm_frag::grid_launch();
  const uint32_t ch = blockIdx.x * 256u + threadIdx.x, r = blockIdx.y;
  if (ch >= a.width || r >= a.rows) return;
  qmm_frag::grid_wait();
  const uint32_t g = ch / (a.width / a.groups);
  const __nv_bfloat16* d = D + static_cast<uint64_t>(r) * 2u * a.taps * a.groups +
                           static_cast<uint64_t>(a.side) * a.taps * a.groups;
  const __nv_bfloat16* bs = base + static_cast<uint64_t>(a.side) * a.taps * a.width;
  float y = 0.0f;
  const uint32_t r_mod = r % a.block;
  for (uint32_t tap = 0u; tap < a.taps; ++tap) {
    if (r_mod < tap) break;
    const float x = __bfloat162float(X[static_cast<uint64_t>(r - tap) * a.width + ch]);
    y = nc_bf16_round(y + nc_bf16_round(__bfloat162float(bs[static_cast<uint64_t>(tap) * a.width + ch]) * x));
    y = nc_bf16_round(fmaf(__bfloat162float(d[tap * a.groups + g]), x, y));
  }
  Y[static_cast<uint64_t>(r) * a.width + ch] = __float2bfloat16(y);
}

// Fused conv(side=1) + BF16 residual add + RMSNorm (0-ULP identical). Grid: (rows), Block: 256.
extern "C" __global__ void __launch_bounds__(256) nc_df2_conv_add_norm(
    float* __restrict__ R,
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ D,
    const __nv_bfloat16* __restrict__ base,
    const __nv_bfloat16* __restrict__ nw,
    Df2ConvNormArgs a,
    __nv_bfloat16* __restrict__ out) {
  qmm_frag::grid_launch();
  const uint32_t row = blockIdx.x, t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (row >= a.rows) return;
  __shared__ float part[8];
  qmm_frag::grid_wait();
  float* r = R + static_cast<uint64_t>(row) * a.width;
  const uint32_t g_div = a.width / a.groups;
  const uint32_t r_mod = row % a.block;
  const __nv_bfloat16* d = D + static_cast<uint64_t>(row) * 2u * a.taps * a.groups +
                           static_cast<uint64_t>(a.side) * a.taps * a.groups;
  const __nv_bfloat16* bs = base + static_cast<uint64_t>(a.side) * a.taps * a.width;
  float sum = 0.0f;
  for (uint32_t ch = t; ch < a.width; ch += 256u) {
    const uint32_t g = ch / g_div;
    float y = 0.0f;
    for (uint32_t tap = 0u; tap < a.taps; ++tap) {
      if (r_mod < tap) break;
      const float x = __bfloat162float(X[static_cast<uint64_t>(row - tap) * a.width + ch]);
      y = nc_bf16_round(y + nc_bf16_round(__bfloat162float(bs[static_cast<uint64_t>(tap) * a.width + ch]) * x));
      y = nc_bf16_round(fmaf(__bfloat162float(d[tap * a.groups + g]), x, y));
    }
    const float v = nc_bf16_round(r[ch] + nc_bf16_round(y));
    r[ch] = v;
    sum = fmaf(v, v, sum);
  }
  const float sg_sum = nc_warp_sum(sum);
  if (lane == 0u) part[sg] = sg_sum;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (uint32_t s = 0u; s < 8u; ++s) total += part[s];
  const float inv = rsqrtf(total / static_cast<float>(a.width) + a.eps);
  __nv_bfloat16* y_out = out + static_cast<uint64_t>(row) * a.width;
  for (uint32_t ch = t; ch < a.width; ch += 256u) {
    y_out[ch] = __float2bfloat16(__bfloat162float(nw[ch]) * nc_bf16_round(r[ch] * inv));
  }
}

// Per-head RMSNorm (head_dim=128) + NeoX Half-Split RoPE into Q and K/V ring; grid (heads+kv_heads, rows), block 32.
extern "C" __global__ void __launch_bounds__(32) nc_df2_prep(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ qw,
    const __nv_bfloat16* __restrict__ kw,
    Df2PrepArgs a,
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    __nv_bfloat16* __restrict__ V) {
  qmm_frag::grid_launch();
  const uint32_t unit = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
  if (unit >= a.heads + a.kv_heads || row >= a.rows) return;
  qmm_frag::grid_wait();
  const bool is_q = unit < a.heads;
  const uint32_t head = is_q ? unit : (unit - a.heads);
  const uint64_t qk_off = static_cast<uint64_t>(row) * a.stride + (is_q ? a.q_off : a.k_off) + static_cast<uint64_t>(head) * 128u;
  const __nv_bfloat16* src = X + qk_off;
  const __nv_bfloat16* w = is_q ? qw : kw;
  const uint32_t p = a.pos0 + row;
  const uint64_t slot = static_cast<uint64_t>(p % a.ring);
  __nv_bfloat16* y = is_q
      ? (Q + (static_cast<uint64_t>(row) * a.heads + head) * 128u)
      : (K + (slot * a.kv_heads + head) * 128u);

  float v[4];
  float sum = 0.0f;
#pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) {
    const uint32_t c = lane + 32u * j;
    v[j] = __bfloat162float(src[c]);
    sum = fmaf(v[j], v[j], sum);
  }
  const float inv = rsqrtf(nc_warp_sum(sum) / 128.0f + a.eps);
  __shared__ float nrm[128];
#pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) {
    const uint32_t d = lane + 32u * j;
    nrm[d] = nc_bf16_round(__bfloat162float(w[d]) * nc_bf16_round(v[j] * inv));
  }
  __syncwarp();
#pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) {
    const uint32_t d = lane + 32u * j;
    if (a.rope == 0u) {
      y[d] = __float2bfloat16(nrm[d]);
      continue;
    }
    const uint32_t i = d & 63u;
    const float angle = static_cast<float>(p) * (1.0f / powf(a.theta, static_cast<float>(2u * i) / 128.0f));
    const float cs = nc_bf16_round(cosf(angle));
    const float sn = nc_bf16_round(sinf(angle));
    const float rot = (d < 64u) ? -nrm[d + 64u] : nrm[d - 64u];
    y[d] = __float2bfloat16(nc_bf16_round(nrm[d] * cs) + nc_bf16_round(rot * sn));
  }
  if (is_q) return;
  const uint64_t v_off = static_cast<uint64_t>(row) * a.stride + a.v_off + static_cast<uint64_t>(head) * 128u;
  const __nv_bfloat16* vs = X + v_off;
  __nv_bfloat16* vd = V + (slot * a.kv_heads + head) * 128u;
  if (((reinterpret_cast<uintptr_t>(vs) | reinterpret_cast<uintptr_t>(vd)) & 7u) == 0u) {
    reinterpret_cast<uint2*>(vd)[lane] = reinterpret_cast<const uint2*>(vs)[lane];
  } else {
    for (uint32_t j = 0u; j < 4u; ++j) vd[lane + 32u * j] = vs[lane + 32u * j];
  }
}

// Sliding/global bidirectional block GQA attention (strict IEEE expf + coherent PDL): Block=(32, G, 1).
extern "C" __global__ void __launch_bounds__(128) nc_df2_attend(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    Df2VecArgs a,
    float* __restrict__ PM,
    float* __restrict__ PL,
    float* __restrict__ PO) {
  qmm_frag::grid_launch();
  const uint32_t kv = blockIdx.x, row = blockIdx.y, z = blockIdx.z;
  const uint32_t lane = threadIdx.x, g = threadIdx.y;
  const uint32_t G = a.heads / a.groups;
  if (kv >= a.groups || row >= a.rows || z >= a.blocks || g >= G) return;
  const uint32_t head = kv * G + g;
  const uint64_t slot = (static_cast<uint64_t>(head) * a.rows + row) * a.blocks + z;
  const uint32_t p = a.pos0 + row;
  const uint32_t lo_w = (p + 1u > a.window) ? (p + 1u - a.window) : 0u;
  const uint32_t lo = (lo_w > a.floor) ? lo_w : a.floor;
  const uint32_t blk = a.first + z;
  const uint32_t from = (lo > blk * 128u) ? lo : (blk * 128u);
  const uint32_t to = (a.hi < blk * 128u + 128u) ? a.hi : (blk * 128u + 128u);
  qmm_frag::grid_wait();
  if (from >= to) {
    if (lane == 0u) { PM[slot] = -INFINITY; PL[slot] = 0.0f; }
    return;
  }
  const uint64_t ld = static_cast<uint64_t>(a.groups) * 128u;
  const float4 qr = nc_df2_ld4(Q + (static_cast<uint64_t>(row) * a.heads + head) * 128u + 4u * lane);
  const float4 qv = make_float4(qr.x * a.scale, qr.y * a.scale, qr.z * a.scale, qr.w * a.scale);
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float top = -INFINITY, mass = 0.0f;
  for (uint32_t i0 = from; i0 < to; i0 += 4u) {
    float score[4];
    float4 vr[4];
#pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
      const bool live = (i0 + u) < to;
      const uint64_t at = static_cast<uint64_t>((live ? (i0 + u) : from) % a.ring) * ld + kv * 128u + 4u * lane;
      vr[u] = nc_df2_ld4(V + at);
      const float4 kv4 = nc_df2_ld4(K + at);
      const float sc = nc_warp_sum(nc_dot4(qv, kv4));
      score[u] = live ? sc : -INFINITY;
    }
    const float peak = fmaxf(fmaxf(top, fmaxf(score[0], score[1])), fmaxf(score[2], score[3]));
    const float rescale = (top == -INFINITY) ? 0.0f : expf(top - peak);
    mass *= rescale;
    acc.x *= rescale; acc.y *= rescale; acc.z *= rescale; acc.w *= rescale;
#pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
      const float w = (score[u] == -INFINITY) ? 0.0f : expf(score[u] - peak);
      mass += w;
      acc.x = fmaf(w, vr[u].x, acc.x);
      acc.y = fmaf(w, vr[u].y, acc.y);
      acc.z = fmaf(w, vr[u].z, acc.z);
      acc.w = fmaf(w, vr[u].w, acc.w);
    }
    top = peak;
  }
  if (lane == 0u) { PM[slot] = top; PL[slot] = mass; }
  *reinterpret_cast<float4*>(PO + slot * 128u + 4u * lane) = acc;
}

// Merge attention chunk partials for each (head, row) into BF16 O [rows, heads*128]; grid (heads, rows), block 32.
extern "C" __global__ void __launch_bounds__(32) nc_df2_attend_merge(
    const float* __restrict__ PM,
    const float* __restrict__ PL,
    const float* __restrict__ PO,
    Df2VecArgs a,
    __nv_bfloat16* __restrict__ O) {
  qmm_frag::grid_launch();
  const uint32_t head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
  if (head >= a.heads || row >= a.rows) return;
  qmm_frag::grid_wait();
  const uint64_t base = (static_cast<uint64_t>(head) * a.rows + row) * a.blocks;
  float top = -INFINITY;
  for (uint32_t z = 0u; z < a.blocks; ++z) {
    const float m = PM[base + z];
    top = (isnan(top) || isnan(m)) ? NAN : fmaxf(top, m);
  }
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float mass = 0.0f;
  for (uint32_t z = 0u; z < a.blocks; ++z) {
    const float m = PM[base + z];
    if (m == -INFINITY) continue;
    const float w = expf(m - top);
    mass = fmaf(PL[base + z], w, mass);
    const float4 po = *reinterpret_cast<const float4*>(PO + (base + z) * 128u + 4u * lane);
    acc.x = fmaf(po.x, w, acc.x);
    acc.y = fmaf(po.y, w, acc.y);
    acc.z = fmaf(po.z, w, acc.z);
    acc.w = fmaf(po.w, w, acc.w);
  }
  const float inv = (mass == 0.0f) ? 0.0f : (1.0f / mass);
  const uint64_t dst = (static_cast<uint64_t>(row) * a.heads + head) * 128u + 4u * lane;
  *reinterpret_cast<uint2*>(O + dst) = nc_pack_bf4(make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv));
}

// Unclamped SwiGLU on stacked gate|up rows: bf16(bf16(silu(g)) * u). Grid: ((width+255)/256, rows), Block: 256.
extern "C" __global__ void __launch_bounds__(256) nc_df2_silu(
    const __nv_bfloat16* __restrict__ GU,
    Df2ActArgs a,
    __nv_bfloat16* __restrict__ A) {
  qmm_frag::grid_launch();
  const uint32_t c = blockIdx.x * 256u + threadIdx.x, r = blockIdx.y;
  if (c >= a.width || r >= a.rows) return;
  qmm_frag::grid_wait();
  const uint64_t at = static_cast<uint64_t>(r) * 2u * a.width + c;
  const float g = __bfloat162float(GU[at]);
  const float e = expf(-fabsf(g));
  const float y = 1.0f / (1.0f + e);
  const float s = (g < 0.0f) ? (e * y) : y;
  A[static_cast<uint64_t>(r) * a.width + c] = __float2bfloat16(nc_bf16_round(g * s) * __bfloat162float(GU[at + a.width]));
}

// Stage 1 zero-atomic split-vocab Top-k (k<=32) over BF16 logits (2048/chunk); grid (chunks, rows), block 256.
extern "C" __global__ void __launch_bounds__(256) nc_df2_topk32_part(
    const uint16_t* __restrict__ logits,
    Df2TopkArgs p,
    float* __restrict__ pvals,
    uint32_t* __restrict__ pids,
    const uint32_t* __restrict__ lut) {
  qmm_frag::grid_launch();
  const uint32_t chunk = blockIdx.x, row = blockIdx.y, t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (chunk >= p.chunks || row >= p.rows) return;
  const uint32_t idx0 = chunk * 2048u + t * 8u;
  const uint16_t* x = logits + static_cast<uint64_t>(row) * p.stride;
  qmm_frag::grid_wait();

  float rv[8];
  uint32_t ri[8];
  float lv = -INFINITY;
  uint32_t li = 0xFFFFFFFFu;
  uint32_t bad = 0u;
  if (idx0 + 8u <= p.vocab) {
    const uint4 u = *reinterpret_cast<const uint4*>(x + idx0);
    const uint16_t s[8] = {
      static_cast<uint16_t>(u.x & 0xFFFFu), static_cast<uint16_t>(u.x >> 16),
      static_cast<uint16_t>(u.y & 0xFFFFu), static_cast<uint16_t>(u.y >> 16),
      static_cast<uint16_t>(u.z & 0xFFFFu), static_cast<uint16_t>(u.z >> 16),
      static_cast<uint16_t>(u.w & 0xFFFFu), static_cast<uint16_t>(u.w >> 16)
    };
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
      if ((s[j] & 0x7F80u) == 0x7F80u) { bad = 1u; rv[j] = -INFINITY; ri[j] = 0xFFFFFFFFu; }
      else {
        const float v = nc_df2_bf_f32(s[j]);
        rv[j] = v; ri[j] = idx0 + j;
        if (v > lv) { lv = v; li = idx0 + j; }
      }
    }
  } else {
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
      const uint32_t tok = idx0 + j;
      if (tok < p.vocab) {
        const uint16_t raw = x[tok];
        if ((raw & 0x7F80u) == 0x7F80u) { bad = 1u; rv[j] = -INFINITY; ri[j] = 0xFFFFFFFFu; }
        else {
          const float v = nc_df2_bf_f32(raw);
          rv[j] = v; ri[j] = tok;
          if (v > lv) { lv = v; li = tok; }
        }
      } else { rv[j] = -INFINITY; ri[j] = 0xFFFFFFFFu; }
    }
  }

  __shared__ float sm_v[8];
  __shared__ uint32_t sm_i[8], sm_bad[8];
  __shared__ uint32_t win_i;
  const uint32_t sg_bad = (__ballot_sync(0xFFFFFFFFu, bad != 0u) != 0u) ? 1u : 0u;
  if (lane == 0u) sm_bad[sg] = sg_bad;
  __syncthreads();
  uint32_t any_bad = 0u;
#pragma unroll
  for (uint32_t s = 0u; s < 8u; ++s) any_bad |= sm_bad[s];
  if (any_bad != 0u) {
    if (t < p.k) {
      const uint64_t out_i = (static_cast<uint64_t>(row) * p.chunks + chunk) * p.k + t;
      pvals[out_i] = NAN;
      pids[out_i] = 0xFFFFFFFFu;
    }
    return;
  }

  for (uint32_t k = 0u; k < p.k; ++k) {
    const float sv = nc_warp_max(lv);
    const uint32_t si = nc_warp_min_u32((lv == sv) ? li : 0xFFFFFFFFu);
    if (lane == 0u) { sm_v[sg] = sv; sm_i[sg] = si; }
    __syncthreads();
    if (sg == 0u) {
      const float g = (lane < 8u) ? sm_v[lane] : -INFINITY;
      const uint32_t gi = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
      const float bv = nc_warp_max(g);
      const uint32_t bi = nc_warp_min_u32((g == bv) ? gi : 0xFFFFFFFFu);
      if (lane == 0u) {
        win_i = bi;
        const uint64_t out_i = (static_cast<uint64_t>(row) * p.chunks + chunk) * p.k + k;
        pvals[out_i] = bv;
        pids[out_i] = (p.has_lut != 0u && bi < p.vocab) ? __ldg(lut + bi) : bi;
      }
    }
    __syncthreads();
    if (li == win_i) {
      lv = -INFINITY; li = 0xFFFFFFFFu;
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        if (ri[j] == win_i) { rv[j] = -INFINITY; ri[j] = 0xFFFFFFFFu; }
        else if (rv[j] > lv) { lv = rv[j]; li = ri[j]; }
      }
    }
  }
}

// Stage 2 merge chunks*k candidates per row -> exact final top-k (<=16 regs/th); grid (rows), block 256.
extern "C" __global__ void __launch_bounds__(256) nc_df2_topk32_join(
    const float* __restrict__ pvals,
    const uint32_t* __restrict__ pids,
    Df2TopkArgs p,
    float* __restrict__ vals_out,
    uint32_t* __restrict__ ids_out) {
  qmm_frag::grid_launch();
  const uint32_t row = blockIdx.x, t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (row >= p.rows) return;
  qmm_frag::grid_wait();
  const uint32_t total = p.chunks * p.k;
  const uint64_t row_base = static_cast<uint64_t>(row) * total;
  float rv[16];
  uint32_t ri[16];
  float lv = -INFINITY;
  uint32_t li = 0xFFFFFFFFu;
  uint32_t n_loc = 0u, bad = 0u;
  for (uint32_t i = t; i < total; i += 256u) {
    const float v = pvals[row_base + i];
    const uint32_t id = pids[row_base + i];
    if (isnan(v)) bad = 1u;
    rv[n_loc] = v; ri[n_loc] = id;
    if (!isnan(v) && (v > lv || (v == lv && id < li))) { lv = v; li = id; }
    n_loc++;
  }
  __shared__ float sm_v[8];
  __shared__ uint32_t sm_i[8], sm_bad[8];
  __shared__ uint32_t win_i;
  const uint32_t sg_bad = (__ballot_sync(0xFFFFFFFFu, bad != 0u) != 0u) ? 1u : 0u;
  if (lane == 0u) sm_bad[sg] = sg_bad;
  __syncthreads();
  uint32_t any_bad = 0u;
#pragma unroll
  for (uint32_t s = 0u; s < 8u; ++s) any_bad |= sm_bad[s];
  if (any_bad != 0u) {
    if (t < p.k) { vals_out[static_cast<uint64_t>(row) * p.k + t] = -INFINITY; ids_out[static_cast<uint64_t>(row) * p.k + t] = 0xFFFFFFFFu; }
    return;
  }
  for (uint32_t k = 0u; k < p.k; ++k) {
    const float sv = nc_warp_max(lv);
    const uint32_t si = nc_warp_min_u32((lv == sv) ? li : 0xFFFFFFFFu);
    if (lane == 0u) { sm_v[sg] = sv; sm_i[sg] = si; }
    __syncthreads();
    if (sg == 0u) {
      const float g = (lane < 8u) ? sm_v[lane] : -INFINITY;
      const uint32_t gi = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
      const float bv = nc_warp_max(g);
      const uint32_t bi = nc_warp_min_u32((g == bv) ? gi : 0xFFFFFFFFu);
      if (lane == 0u) {
        win_i = bi;
        vals_out[static_cast<uint64_t>(row) * p.k + k] = bv;
        ids_out[static_cast<uint64_t>(row) * p.k + k] = bi;
      }
    }
    __syncthreads();
    if (li == win_i) {
      lv = -INFINITY; li = 0xFFFFFFFFu;
      for (uint32_t j = 0u; j < n_loc; ++j) {
        if (ri[j] == win_i) { rv[j] = -INFINITY; ri[j] = 0xFFFFFFFFu; }
        else if (rv[j] > lv || (rv[j] == lv && ri[j] < li)) { lv = rv[j]; li = ri[j]; }
      }
    }
  }
}

// 32-warp parallel CandidateSelector greedy walk (all 32 candidates in parallel); grid 1, block 1024.
extern "C" __global__ void __launch_bounds__(1024) nc_df2_walk(
    const float* __restrict__ UV,
    const uint32_t* __restrict__ UI,
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    Df2WalkArgs a,
    uint32_t* __restrict__ seq,
    float* __restrict__ probs_out) {
  qmm_frag::grid_launch();
  __shared__ float ah[256], cscore[32];
  __shared__ uint32_t prev;
  const uint32_t t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  qmm_frag::grid_wait();
  if (t == 0u) prev = seq[0];
  __syncthreads();
  for (uint32_t e = 0u; e < a.slots; ++e) {
    if (prev >= a.vocab) {
      if (t == 0u) { seq[1u + e] = 0xFFFFFFFFu; probs_out[e] = 0.0f; }
      continue;
    }
    if (t < a.rank) {
      ah[t] = nc_bf16_round(__bfloat162float(A[static_cast<uint64_t>(prev) * a.rank + t]) *
                            __bfloat162float(H[static_cast<uint64_t>(e) * a.rank + t]));
    }
    __syncthreads();
    if (sg < a.top) {
      const uint32_t cand = UI[e * a.top + sg];
      float acc = 0.0f;
      if (cand < a.vocab) {
        const __nv_bfloat16* br = B + static_cast<uint64_t>(cand) * a.rank;
        if (a.rank == 256u) {
          const uint32_t off = lane * 8u;
          const float4 b0 = nc_load_bf16x4(br + off);
          const float4 b1 = nc_load_bf16x4(br + off + 4u);
          const float4 a0 = *reinterpret_cast<const float4*>(ah + off);
          const float4 a1 = *reinterpret_cast<const float4*>(ah + off + 4u);
          acc = nc_dot4(a0, b0) + nc_dot4(a1, b1);
        } else {
          for (uint32_t j = lane; j < a.rank; j += 32u) acc = fmaf(ah[j], __bfloat162float(br[j]), acc);
        }
      }
      const float pair = nc_warp_sum(acc);
      if (lane == 0u) {
        float s = -INFINITY;
        if (cand < a.vocab) {
          s = nc_bf16_round(UV[e * a.top + sg] + nc_bf16_round(pair));
          if (a.softcap > 0.0f) s = a.softcap * tanhf(s / a.softcap);
        }
        cscore[sg] = isfinite(s) ? s : -INFINITY;
      }
    }
    __syncthreads();
    if (sg == 0u) {
      const float my_s = (lane < a.top) ? cscore[lane] : -INFINITY;
      const float best = nc_warp_max(my_s);
      const uint32_t best_c = nc_warp_min_u32((my_s == best && lane < a.top) ? lane : 32u);
      const float p_num = (lane < a.top && isfinite(my_s) && isfinite(best))
          ? expf((my_s - best) * a.inv_t) : 0.0f;
      const float p_den = nc_warp_sum(p_num);
      if (lane == 0u) {
        const bool ok = (best_c < a.top && best > -INFINITY);
        prev = ok ? UI[e * a.top + best_c] : 0xFFFFFFFFu;
        seq[1u + e] = prev;
        probs_out[e] = (ok && p_den > 0.0f) ? (1.0f / p_den) : 0.0f;
      }
    }
    __syncthreads();
  }
}
