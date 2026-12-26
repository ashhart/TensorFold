// Flash Next (Qwen4-35B-A3B) DFlash2: BF16 residuals, grouped dynamic conv, sliding/block GQA, and selector walk.
#include <cstdint>
#include <cuda_bf16.h>
#include <math_constants.h>

#include "common/reduce.cuh"

namespace {
constexpr int QH = 16;
constexpr int KVH = 2;
constexpr int G = 8;
constexpr int HD = 128;
constexpr int CHUNK = 128;
constexpr int PART = 132;
constexpr int TOPK = 16;
constexpr int TOPK_SPLITS = 32;

__device__ __forceinline__ float bf(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }
__device__ __forceinline__ uint16_t rb(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
using tf_common::warp_sum;
struct V4 { float x, y, z, w; };
__device__ __forceinline__ V4 load4(const uint16_t* p) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  return {bf((uint16_t)raw.x), bf((uint16_t)(raw.x >> 16)), bf((uint16_t)raw.y), bf((uint16_t)(raw.y >> 16))};
}
__device__ __forceinline__ void store4(uint16_t* p, V4 v) {
  uint2 raw = {(uint32_t)rb(v.x) | ((uint32_t)rb(v.y) << 16), (uint32_t)rb(v.z) | ((uint32_t)rb(v.w) << 16)};
  *reinterpret_cast<uint2*>(p) = raw;
}
__device__ __forceinline__ V4 fma4(V4 a, float b, V4 c) {
  return {__fmaf_rn(a.x, b, c.x), __fmaf_rn(a.y, b, c.y), __fmaf_rn(a.z, b, c.z), __fmaf_rn(a.w, b, c.w)};
}
__device__ __forceinline__ bool beats(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

struct EmbedArgs { uint32_t rows, width; };
struct NormArgs { uint32_t rows, width; float eps; uint32_t add; };
struct ConvArgs { uint32_t rows, width, block, groups, side; };
struct DraftMeta { uint32_t anchor, from, lo, retained, keys; };
struct CtxArgs { uint32_t rows, pos0, ring; float eps, theta; };
struct BlockQkvArgs { uint32_t rows, block; float eps, theta; };
struct AttendArgs { uint32_t rows, window, ring, chunks; float scale; };
struct ActArgs { uint32_t count; };
struct TopkArgs { uint32_t rows, vocab, k, stride; };
struct WalkArgs { uint32_t slots, rank, top, vocab; float softcap; };
struct DraftSampleParam { uint64_t seed, pos; double temp; uint32_t active, pad; };
struct AbsorbRow { uint64_t tap_src; uint32_t lane, pos; };
struct AbsorbRings { uint64_t k[5], v[5]; };
struct CtxBatchArgs { uint32_t rows, layer, ring; float eps, theta; };

__device__ __forceinline__ uint64_t dflash_sm64_mix(uint64_t x) {
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ float dflash_uniform24(uint64_t seed, uint32_t position, uint32_t id) {
  const uint64_t base = dflash_sm64_mix(
      dflash_sm64_mix(seed + 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)position * 0xD1B54A32D192ED03ULL));
  const uint64_t bits = dflash_sm64_mix(base ^ (uint64_t)id);
  const uint32_t top = (uint32_t)(bits >> 40);
  const float u = ((float)top + 0.5f) * (1.0f / 16777216.0f);
  return fminf(u, __uint_as_float(0x3F7FFFFFu));
}

template <bool USE_LUT>
__device__ void head_norm_rope(const uint16_t* src, const uint16_t* weight, const double* inv_pow, uint32_t pos,
                               float eps, float theta, uint16_t* dst, float* nrm) {
  const int lane = threadIdx.x;
  float v[4], sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = bf(src[lane + 32 * j]);
    sum = __fmaf_rn(v[j], v[j], sum);
  }
  const float inv = rsqrtf(warp_sum(sum) / 128.f + eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    nrm[d] = bf(rb(bf(weight[d]) * bf(rb(v[j] * inv))));
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j, i = d % 64;
    const double denom = USE_LUT ? inv_pow[i] : pow((double)theta, (double)(2 * i) / 128.0);
    const double angle = (double)pos / denom;
    double ds, dc;
    sincos(angle, &ds, &dc);
    const float c = bf(rb((float)dc)), s = bf(rb((float)ds));
    const float rot = d < 64 ? -nrm[d + 64] : nrm[d - 64];
    dst[d] = rb(bf(rb(nrm[d] * c)) + bf(rb(rot * s)));
  }
}
}  // namespace

extern "C" __global__ void __launch_bounds__(64) tf_fn_df2_rope_init(float theta, double* __restrict__ inv_pow) {
  const int i = threadIdx.x;
  if (i < 64) inv_pow[i] = pow((double)theta, (double)(2 * i) / 128.0);
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_embed(
    const uint32_t* __restrict__ ids, const uint16_t* __restrict__ table, EmbedArgs a, float* __restrict__ out) {
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  const uint16_t* src = table + (size_t)ids[row] * a.width;
  float* dst = out + (size_t)row * a.width;
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = bf(src[i]);
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_norm16(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ weight, NormArgs a, uint16_t* __restrict__ out) {
  __shared__ float part[8];
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  const uint16_t* xr = x + (size_t)row * a.width;
  float sum = 0.f;
  for (uint32_t i = t; i < a.width; i += 256) {
    const float v = bf(xr[i]);
    sum = __fmaf_rn(v, v, sum);
  }
  const float ws = warp_sum(sum);
  if ((t & 31) == 0) part[t >> 5] = ws;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) total += part[j];
  const float inv = rsqrtf(total / (float)a.width + a.eps);
  uint16_t* dst = out + (size_t)row * a.width;
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = rb(bf(weight[i]) * bf(rb(bf(xr[i]) * inv)));
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_norm(
    float* __restrict__ residual, const uint16_t* __restrict__ x, const uint16_t* __restrict__ weight,
    NormArgs a, uint16_t* __restrict__ out) {
  __shared__ float part[8];
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  float* r = residual + (size_t)row * a.width;
  const uint16_t* xr = x + (size_t)row * a.width;
  float sum = 0.f;
  for (uint32_t i = t; i < a.width; i += 256) {
    float v = r[i];
    if (a.add) {
      v = bf(rb(v + bf(xr[i])));
      r[i] = v;
    }
    sum = __fmaf_rn(v, v, sum);
  }
  const float ws = warp_sum(sum);
  if ((t & 31) == 0) part[t >> 5] = ws;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) total += part[j];
  const float inv = rsqrtf(total / (float)a.width + a.eps);
  uint16_t* dst = out + (size_t)row * a.width;
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = rb(bf(weight[i]) * bf(rb(r[i] * inv)));
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_conv(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn, const uint16_t* __restrict__ base,
    ConvArgs a, uint16_t* __restrict__ out) {
  const int r = blockIdx.y, ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= (int)a.rows || ch >= (int)a.width) return;
  const uint32_t group = ch / (a.width / a.groups);
  const uint16_t* d = dyn + (size_t)r * 4 * a.groups + a.side * 2 * a.groups;
  const float c0 = bf(rb(bf(base[a.side * 2 * a.width + ch]) + bf(d[group])));
  const float c1 = bf(rb(bf(base[(a.side * 2 + 1) * a.width + ch]) + bf(d[a.groups + group])));
  float y = bf(rb(c0 * bf(x[(size_t)r * a.width + ch])));
  if (r % (int)a.block >= 1) y = bf(rb(y + bf(rb(c1 * bf(x[(size_t)(r - 1) * a.width + ch])))));
  out[(size_t)r * a.width + ch] = rb(y);
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_ctx_kv(
    const uint16_t* __restrict__ kr, const uint16_t* __restrict__ vr, const uint16_t* __restrict__ kw,
    const double* __restrict__ inv_pow, CtxArgs a, uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring) {
  __shared__ float nrm[128];
  const int head = blockIdx.x, row = blockIdx.y;
  if (head >= KVH || row >= (int)a.rows) return;
  const uint32_t pos = a.pos0 + row, slot = pos % a.ring;
  head_norm_rope<true>(kr + ((size_t)row * KVH + head) * HD, kw, inv_pow, pos, a.eps, 0.f,
                       k_ring + ((size_t)slot * KVH + head) * HD, nrm);
  const uint16_t* vs = vr + ((size_t)row * KVH + head) * HD;
  uint16_t* vd = v_ring + ((size_t)slot * KVH + head) * HD;
#pragma unroll
  for (int j = 0; j < 4; ++j) vd[threadIdx.x + 32 * j] = vs[threadIdx.x + 32 * j];
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_block_qkv(
    const uint16_t* __restrict__ qr, const uint16_t* __restrict__ kr, const uint16_t* __restrict__ vr,
    const uint16_t* __restrict__ qw, const uint16_t* __restrict__ kw, const double* __restrict__ inv_pow,
    const DraftMeta* __restrict__ meta, BlockQkvArgs a, uint16_t* __restrict__ q, uint16_t* __restrict__ kb,
    uint16_t* __restrict__ vb) {
  __shared__ float nrm[128];
  const int unit = blockIdx.x, row = blockIdx.y;
  if (unit >= QH + KVH || row >= (int)a.rows) return;
  const uint32_t pos = meta->anchor + row % a.block;
  if (unit < QH) {
    const size_t off = ((size_t)row * QH + unit) * HD;
    head_norm_rope<true>(qr + off, qw, inv_pow, pos, a.eps, 0.f, q + off, nrm);
    return;
  }
  const int head = unit - QH;
  const size_t off = ((size_t)row * KVH + head) * HD;
  head_norm_rope<true>(kr + off, kw, inv_pow, pos, a.eps, 0.f, kb + off, nrm);
#pragma unroll
  for (int j = 0; j < 4; ++j) vb[off + threadIdx.x + 32 * j] = vr[off + threadIdx.x + 32 * j];
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_attend(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kb, const uint16_t* __restrict__ vb,
    const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring, const DraftMeta* __restrict__ meta,
    AttendArgs a, float* __restrict__ part) {
  __shared__ __align__(16) uint16_t q_sh[G][HD];
  __shared__ __align__(16) uint16_t k_sh[32][HD + 8];
  __shared__ __align__(16) uint16_t v_sh[32][HD + 8];
  __shared__ uint8_t live_sh[32];
  const int kh = blockIdx.x, row = blockIdx.y, chunk = blockIdx.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t anchor = meta->anchor, from = meta->from, lo = meta->lo, retained = meta->retained, keys = meta->keys;
  if (kh >= KVH || row >= (int)a.rows || (uint32_t)chunk * CHUNK >= keys) return;
  const uint32_t reach = anchor + row + 1;
  const uint32_t row_lo = max(from, reach > a.window ? reach - a.window : 0u);
  const uint16_t* qr = q + ((size_t)row * QH + kh * G + warp) * HD;
  *reinterpret_cast<uint2*>(&q_sh[warp][lane * 4]) = *reinterpret_cast<const uint2*>(qr + lane * 4);
  V4 out = {0.f, 0.f, 0.f, 0.f};
  float maximum = -CUDART_INF_F, total = 0.f;
  const uint32_t first = chunk * CHUNK, last = min(keys, first + CHUNK);
  for (uint32_t base = first; base < last; base += 32) {
    const uint32_t count = min(32u, last - base);
    if (warp == 0 && lane < 32) {
      const uint32_t key = base + lane;
      const bool in_range = lane < count, is_ctx = key < retained;
      live_sh[lane] = (uint8_t)(in_range && (!is_ctx || lo + key >= row_lo));
    }
    for (uint32_t j = warp; j < count; j += G) {
      const uint32_t key = base + j;
      const bool is_ctx = key < retained;
      const uint32_t krow = is_ctx ? (lo + key) % a.ring : key - retained;
      const uint32_t row_off = (krow * KVH + kh) * HD;
      const uint16_t* kp = (is_ctx ? k_ring : kb) + row_off;
      const uint16_t* vp = (is_ctx ? v_ring : vb) + row_off;
      if (lane < 16) {
        *reinterpret_cast<uint4*>(&k_sh[j][lane * 8]) = *reinterpret_cast<const uint4*>(kp + lane * 8);
      } else {
        const int c = lane - 16;
        *reinterpret_cast<uint4*>(&v_sh[j][c * 8]) = *reinterpret_cast<const uint4*>(vp + c * 8);
      }
    }
    __syncthreads();
    const bool in_range = lane < count;
    const bool live = live_sh[lane] != 0;
    float dot = 0.f;
    if (in_range) {
      const uint16_t* kp = &k_sh[lane][0];
      const uint16_t* qp = &q_sh[warp][0];
#pragma unroll
      for (int d = 0; d < 32; ++d) {
        const V4 kv = load4(kp + d * 4);
        const V4 qv = load4(qp + d * 4);
        dot = __fmaf_rn(qv.w, kv.w, __fmaf_rn(qv.z, kv.z, __fmaf_rn(qv.y, kv.y, __fmaf_rn(qv.x, kv.x, dot))));
      }
    }
    const float score = live ? dot * a.scale : -CUDART_INF_F;
    const bool nan = isnan(maximum) || __any_sync(0xffffffffu, isnan(score));
    float mx = score;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float other = __shfl_xor_sync(0xffffffffu, mx, o);
      mx = fmaxf(mx, other);
    }
    const float next = nan ? CUDART_NAN_F : fmaxf(maximum, mx);
    const float old_w = maximum == -CUDART_INF_F ? 0.f : expf(maximum - next);
    const float p = live ? expf(score - next) : 0.f;
    total = __fmaf_rn(total, old_w, warp_sum(p));
    out.x *= old_w;
    out.y *= old_w;
    out.z *= old_w;
    out.w *= old_w;
    maximum = next;
    for (uint32_t j = 0; j < count; ++j) {
      const bool seen = live_sh[j] != 0;
      const V4 x = seen ? load4(&v_sh[j][lane * 4]) : V4{0.f, 0.f, 0.f, 0.f};
      const float weight = __shfl_sync(0xffffffffu, p, j);
      out = {__fmaf_rn(weight, x.x, out.x), __fmaf_rn(weight, x.y, out.y),
             __fmaf_rn(weight, x.z, out.z), __fmaf_rn(weight, x.w, out.w)};
    }
    __syncthreads();
  }
  float* o = part + ((((size_t)row * KVH + kh) * a.chunks + chunk) * G + warp) * PART;
  *reinterpret_cast<float4*>(o + lane * 4) = make_float4(out.x, out.y, out.z, out.w);
  if (lane == 0) {
    o[HD] = maximum;
    o[HD + 1] = total;
  }
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_attend_merge(
    const float* __restrict__ part, AttendArgs a, uint16_t* __restrict__ out) {
  const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
  if (head >= QH || row >= (int)a.rows) return;
  const int kh = head / G, g = head % G;
  const float* first = part + (((size_t)row * KVH + kh) * a.chunks * G + g) * PART;
  const size_t step = G * PART;
  float maximum = -CUDART_INF_F;
  for (uint32_t c = 0; c < a.chunks; ++c) {
    const float v = first[c * step + HD];
    maximum = (isnan(v) || isnan(maximum)) ? CUDART_NAN_F : fmaxf(maximum, v);
  }
  V4 acc = {0.f, 0.f, 0.f, 0.f};
  float total = 0.f;
  for (uint32_t c = 0; c < a.chunks; ++c) {
    const float* p = first + c * step;
    if (p[HD] == -CUDART_INF_F) continue;
    const float w = expf(p[HD] - maximum);
    total = __fmaf_rn(p[HD + 1], w, total);
    const float4 v = *reinterpret_cast<const float4*>(p + lane * 4);
    acc = fma4({v.x, v.y, v.z, v.w}, w, acc);
  }
  const size_t qi = ((size_t)row * QH + head) * HD + lane * 4;
  if (total == 0.f) store4(out + qi, {0.f, 0.f, 0.f, 0.f});
  else store4(out + qi, {acc.x / total, acc.y / total, acc.z / total, acc.w / total});
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_silu_mul(
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up, ActArgs a, uint16_t* __restrict__ out) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.count) return;
  const float g = bf(gate[i]), e = expf(-fabsf(g)), y = 1.f / (1.f + e);
  const float s = g < 0.f ? e * y : y;
  out[i] = rb(bf(rb(g * s)) * bf(up[i]));
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_topk16_split(
    const uint16_t* __restrict__ logits, TopkArgs a, float* __restrict__ pvals, uint32_t* __restrict__ pids,
    uint32_t* __restrict__ pnf) {
  __shared__ float wv[8];
  __shared__ int wi[8], wt[8], won[2], nonfinite;
  const int row = blockIdx.x, split = blockIdx.y, t = threadIdx.x;
  const int warp = t >> 5, lane = t & 31;
  if (row >= (int)a.rows || split >= TOPK_SPLITS) return;
  const uint32_t per = ((a.vocab + TOPK_SPLITS - 1) / TOPK_SPLITS + 7u) & ~7u;
  const uint32_t lo = (uint32_t)split * per;
  const uint32_t hi = min(a.vocab, lo + per);
  const uint16_t* x = logits + (size_t)row * a.stride;
  if (t == 0) nonfinite = 0;
  __syncthreads();
  float v[TOPK];
  int id[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    v[k] = -CUDART_INF_F;
    id[k] = 0x7fffffff;
  }
  auto push = [&](uint16_t raw, uint32_t tok) {
    if ((raw & 0x7f80u) == 0x7f80u) {
      nonfinite = 1;
      return;
    }
    const float score = bf(raw);
    if (!beats(score, (int)tok, v[TOPK - 1], id[TOPK - 1])) return;
    float sv = score;
    int si = (int)tok;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if (beats(sv, si, v[k], id[k])) {
        const float tv = v[k];
        const int ti = id[k];
        v[k] = sv;
        id[k] = si;
        sv = tv;
        si = ti;
      }
    }
  };
  for (uint32_t tok = lo + (uint32_t)t * 8u; tok < hi; tok += 256u * 8u) {
    if (tok + 8u <= hi && (((uintptr_t)(x + tok) & 15u) == 0u)) {
      const uint4 raw4 = *reinterpret_cast<const uint4*>(x + tok);
      const uint16_t* r = reinterpret_cast<const uint16_t*>(&raw4);
#pragma unroll
      for (int j = 0; j < 8; ++j) push(r[j], tok + (uint32_t)j);
    } else {
      const uint32_t rem = min(8u, hi - tok);
      for (uint32_t j = 0; j < rem; ++j) push(x[tok + j], tok + j);
    }
  }
  __syncthreads();
  const size_t slot = (size_t)row * TOPK_SPLITS + (size_t)split;
  if (t == 0) pnf[slot] = (uint32_t)nonfinite;
  if (nonfinite) return;
  for (int pick = 0; pick < (int)a.k; ++pick) {
    float bv = v[0];
    int bi = id[0];
    int bt = t;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      const int ot = __shfl_xor_sync(0xffffffffu, bt, o);
      if (beats(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
        bt = ot;
      }
    }
    if (lane == 0) {
      wv[warp] = bv;
      wi[warp] = bi;
      wt[warp] = bt;
    }
    __syncthreads();
    if (warp == 0) {
      float mv = lane < 8 ? wv[lane] : -CUDART_INF_F;
      int mi = lane < 8 ? wi[lane] : 0x7fffffff;
      int mt = lane < 8 ? wt[lane] : -1;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
        const int ot = __shfl_xor_sync(0xffffffffu, mt, o);
        if (beats(ov, oi, mv, mi)) {
          mv = ov;
          mi = oi;
          mt = ot;
        }
      }
      if (lane == 0) {
        pvals[slot * a.k + pick] = mv;
        pids[slot * a.k + pick] = (uint32_t)mi;
        won[pick & 1] = mt;
      }
    }
    __syncthreads();
    if (t == won[pick & 1]) {
#pragma unroll
      for (int k = 0; k < TOPK - 1; ++k) {
        v[k] = v[k + 1];
        id[k] = id[k + 1];
      }
      v[TOPK - 1] = -CUDART_INF_F;
      id[TOPK - 1] = 0x7fffffff;
    }
  }
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_topk16_merge(
    const float* __restrict__ pvals, const uint32_t* __restrict__ pids, const uint32_t* __restrict__ pnf, TopkArgs a,
    float* __restrict__ vals, uint32_t* __restrict__ ids) {
  const int row = blockIdx.x, lane = threadIdx.x;
  if (row >= (int)a.rows) return;
  const size_t base = (size_t)row * TOPK_SPLITS;
  if (__any_sync(0xffffffffu, pnf[base + (size_t)lane] != 0u)) {
    if (lane < (int)a.k) {
      vals[(size_t)row * a.k + lane] = -CUDART_INF_F;
      ids[(size_t)row * a.k + lane] = 0xffffffffu;
    }
    return;
  }
  const size_t off = (base + (size_t)lane) * a.k;
  int ptr = 0;
  float cv = pvals[off];
  int ci = (int)pids[off];
  for (int pick = 0; pick < (int)a.k; ++pick) {
    float bv = cv;
    int bi = ci;
    int bl = lane;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      const int ol = __shfl_xor_sync(0xffffffffu, bl, o);
      if (beats(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
        bl = ol;
      }
    }
    if (lane == 0) {
      vals[(size_t)row * a.k + pick] = bv;
      ids[(size_t)row * a.k + pick] = (uint32_t)bi;
    }
    if (lane == bl) {
      ++ptr;
      if (ptr < (int)a.k) {
        cv = pvals[off + (size_t)ptr];
        ci = (int)pids[off + (size_t)ptr];
      } else {
        cv = -CUDART_INF_F;
        ci = 0x7fffffff;
      }
    }
  }
}

template <bool SAMPLED>
__device__ __forceinline__ void df2_walk_body(
    const float* __restrict__ uv, const uint32_t* __restrict__ ui, const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    const DraftSampleParam* __restrict__ sample_param, WalkArgs a, uint32_t* __restrict__ seq) {
  __shared__ float part[8][TOPK];
  __shared__ uint32_t prev;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (t == 0) prev = seq[0];
  __syncthreads();
  const DraftSampleParam sp =
      (SAMPLED && sample_param != nullptr) ? *sample_param : DraftSampleParam{0ULL, 0ULL, 1.0, 0u, 0u};
  const bool sampled = SAMPLED && (sp.active != 0u);
  for (uint32_t e = 0; e < a.slots; ++e) {
    if (prev >= a.vocab) {
      if (t == 0) seq[1 + e] = 0xffffffffu;
      continue;
    }
    const float ah = bf(rb(bf(A[(size_t)prev * a.rank + t]) * bf(h[(size_t)e * a.rank + t])));
    for (uint32_t c = 0; c < a.top; ++c) {
      const uint32_t cand = ui[e * a.top + c];
      const float bv = cand < a.vocab ? bf(B[(size_t)cand * a.rank + t]) : 0.f;
      const float s = warp_sum(ah * bv);
      if (lane == 0) part[warp][c] = s;
    }
    __syncthreads();
    if (t == 0) {
      float best = -CUDART_INF_F;
      uint32_t best_id = 0xffffffffu;
      for (uint32_t c = 0; c < a.top; ++c) {
        const uint32_t cand = ui[e * a.top + c];
        if (cand >= a.vocab) continue;
        float s = uv[e * a.top + c];
        for (uint32_t k = 0; k < a.rank / 32; ++k) s += part[k][c];
        if (a.softcap > 0.f) s = a.softcap * tanhf(s / a.softcap);
        if (!isfinite(s)) continue;
        if (sampled) {
          const float u = dflash_uniform24(sp.seed, (uint32_t)(sp.pos + (uint64_t)e), cand);
          const double gumbel = 0.7 * (-log(-log((double)u)));
          s = (float)((double)s / sp.temp + gumbel);
        }
        if (isfinite(s) && s > best) {
          best = s;
          best_id = cand;
        }
      }
      prev = best_id;
      seq[1 + e] = prev;
    }
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_walk(
    const float* __restrict__ uv, const uint32_t* __restrict__ ui, const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, WalkArgs a, uint32_t* __restrict__ seq) {
  df2_walk_body<false>(uv, ui, h, A, B, nullptr, a, seq);
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_walk_sampled(
    const float* __restrict__ uv, const uint32_t* __restrict__ ui, const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    const DraftSampleParam* __restrict__ sample_param, WalkArgs a, uint32_t* __restrict__ seq) {
  df2_walk_body<true>(uv, ui, h, A, B, sample_param, a, seq);
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_gather_taps(
    const AbsorbRow* __restrict__ rows, uint32_t n_rows, uint32_t tap_elems, uint16_t* __restrict__ out) {
  const uint32_t r = blockIdx.x;
  if (r >= n_rows) return;
  const uint4* src = reinterpret_cast<const uint4*>(rows[r].tap_src);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * tap_elems);
  const uint32_t vecs = tap_elems >> 3;
  for (uint32_t i = threadIdx.x; i < vecs; i += 256) dst[i] = src[i];
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_ctx_kv_batch(
    const uint16_t* __restrict__ kr, const uint16_t* __restrict__ vr, const uint16_t* __restrict__ kw,
    const AbsorbRow* __restrict__ rows, const AbsorbRings* __restrict__ rings, CtxBatchArgs a) {
  __shared__ float nrm[128];
  const int head = blockIdx.x, row = blockIdx.y;
  if (head >= KVH || row >= (int)a.rows) return;
  const AbsorbRow ar = rows[row];
  const uint32_t pos = ar.pos, slot = pos % a.ring;
  uint16_t* k_ring = reinterpret_cast<uint16_t*>(rings[ar.lane].k[a.layer]);
  uint16_t* v_ring = reinterpret_cast<uint16_t*>(rings[ar.lane].v[a.layer]);
  head_norm_rope<false>(kr + ((size_t)row * KVH + head) * HD, kw, nullptr, pos, a.eps, a.theta,
                        k_ring + ((size_t)slot * KVH + head) * HD, nrm);
  const uint16_t* vs = vr + ((size_t)row * KVH + head) * HD;
  uint16_t* vd = v_ring + ((size_t)slot * KVH + head) * HD;
#pragma unroll
  for (int j = 0; j < 4; ++j) vd[threadIdx.x + 32 * j] = vs[threadIdx.x + 32 * j];
}
