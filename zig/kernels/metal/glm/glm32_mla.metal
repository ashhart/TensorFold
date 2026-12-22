// GLM-5.3-Flash opt-in float32 MLA norms, pooling, absorb/unabsorb, indexer scores and dense/sparse attention.
#include <metal_stdlib>
using namespace metal;

inline float glm32_mla_code(const device uint32_t* wr, uint k, uint bits) {
  const uint bit = k * bits;
  const uint at = bit >> 5;
  const uint sh = bit & 31u;
  const uint mask = (1u << bits) - 1u;
  uint lo = wr[at] >> sh;
  if (sh + bits > 32u) lo |= wr[at + 1u] << (32u - sh);
  return float(lo & mask);
}

struct Glm32MlaNormArgs {
  uint rows, x_stride, kv_at, ik_at, iw_at, kv_width, ik_width, iw_width, q_width;
  float kv_eps, ik_eps, iw_scale, q_eps;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_mla_norms_f32(const device float* xp [[buffer(0)]], const device bfloat* kv_w [[buffer(1)]],
                                device float* keys [[buffer(2)]], const device bfloat* ik_w [[buffer(3)]],
                                const device bfloat* ik_b [[buffer(4)]], device float* ik [[buffer(5)]],
                                device float* iw [[buffer(6)]], constant Glm32MlaNormArgs& a [[buffer(7)]],
                                const device bfloat* q_w [[buffer(8)]], device float* qr [[buffer(9)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8];
  const uint r = tg.x;
  if (r >= a.rows) return;
  const device float* x = xp + size_t(r) * a.x_stride;
  if (tg.y == 0u || tg.y == 3u) {
    const device float* src = (tg.y == 0u) ? (x + a.kv_at) : x;
    const device bfloat* w = (tg.y == 0u) ? kv_w : q_w;
    const uint width = (tg.y == 0u) ? a.kv_width : a.q_width;
    const float eps = (tg.y == 0u) ? a.kv_eps : a.q_eps;
    device float* dst = (tg.y == 0u) ? (keys + size_t(r) * a.kv_width) : (qr + size_t(r) * a.q_width);
    float sq = 0.0f;
    for (uint j = tid; j < width; j += 256u) sq += src[j] * src[j];
    sq = simd_sum(sq);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt(simd_sum(lane < 8u ? red[lane] : 0.0f) / float(width) + eps);
    for (uint j = tid; j < width; j += 256u) dst[j] = (src[j] * inv) * float(w[j]);
  } else if (tg.y == 1u) {
    const device float* src = x + a.ik_at;
    device float* dst = ik + size_t(r) * a.ik_width;
    float sum = 0.0f;
    for (uint j = tid; j < a.ik_width; j += 256u) sum += src[j];
    sum = simd_sum(sum);
    if (lane == 0u) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = simd_sum(lane < 8u ? red[lane] : 0.0f) / float(a.ik_width);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sq = 0.0f;
    for (uint j = tid; j < a.ik_width; j += 256u) {
      const float d = src[j] - mean;
      sq += d * d;
    }
    sq = simd_sum(sq);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt(simd_sum(lane < 8u ? red[lane] : 0.0f) / float(a.ik_width) + a.ik_eps);
    for (uint j = tid; j < a.ik_width; j += 256u) dst[j] = ((src[j] - mean) * inv) * float(ik_w[j]) + float(ik_b[j]);
  } else {
    for (uint j = tid; j < a.iw_width; j += 256u) iw[size_t(r) * a.iw_width + j] = x[a.iw_at + j] * a.iw_scale;
  }
}

struct Glm32ScaleArgs {
  uint rows, width, x_stride, y_stride;
  float factor;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_scale_f32(const device float* x [[buffer(0)]], device float* y [[buffer(1)]],
                            constant Glm32ScaleArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  const uint d = tg.x * 256u + tid;
  if (d >= a.width || tg.y >= a.rows) return;
  y[size_t(tg.y) * a.y_stride + d] = x[size_t(tg.y) * a.x_stride + d] * a.factor;
}

struct Glm32PoolArgs {
  uint first, count, i_dim, kpool;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glm32_pool_f32(const device float* ik [[buffer(0)]], const device float* ig [[buffer(1)]],
                           const device bfloat* ape [[buffer(2)]], device float* pool [[buffer(3)]],
                           constant Glm32PoolArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  const uint d = tg.x * 128u + tid;
  if (d >= a.i_dim || tg.y >= a.count) return;
  const uint blk = a.first + tg.y;
  float logit[16], k[16];
  float top = -INFINITY;
  for (uint j = 0u; j < a.kpool; ++j) {
    const size_t at = size_t(blk * a.kpool + j) * a.i_dim + d;
    logit[j] = ig[at] + float(ape[j * a.i_dim + d]);
    k[j] = ik[at];
    top = (j == 0u) ? logit[j] : ((isnan(top) || isnan(logit[j])) ? NAN : metal::max(top, logit[j]));
  }
  float e[16], total = 0.0f;
  for (uint j = 0u; j < a.kpool; ++j) {
    e[j] = metal::precise::exp(logit[j] - top);
    total += e[j];
  }
  float out = 0.0f;
  for (uint j = 0u; j < a.kpool; ++j) out += (e[j] / total) * k[j];
  pool[size_t(blk) * a.i_dim + d] = out;
}

struct Glm32KvbArgs {
  uint rows, heads, nope, v_dim, kv_lora, q_stride, bits, group;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glm32_absorb_kvb_f32(const device uint32_t* w [[buffer(0)]], const device bfloat* s [[buffer(1)]],
                                 const device bfloat* b [[buffer(2)]], const device float* qp [[buffer(3)]],
                                 device float* ql [[buffer(4)]], constant Glm32KvbArgs& a [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg;
  const uint bh = tg.y;
  if (n >= a.kv_lora || bh >= a.rows * a.heads) return;
  const uint r = bh / a.heads, h = bh % a.heads;
  const size_t rw = size_t(a.kv_lora) * a.bits / 32u;
  const size_t rg = size_t(a.kv_lora) / a.group;
  const uint g = n / a.group;
  const device float* qr = qp + size_t(r) * a.q_stride + size_t(h) * a.nope;
  const size_t row0 = size_t(h) * (a.nope + a.v_dim);
  float acc = 0.0f;
  for (uint kk = lane; kk < a.nope; kk += 32u) {
    const size_t wr_i = row0 + kk;
    const float wv = glm32_mla_code(w + wr_i * rw, n, a.bits) * float(s[wr_i * rg + g]) + float(b[wr_i * rg + g]);
    acc += qr[kk] * wv;
  }
  acc = simd_sum(acc);
  if (lane == 0u) ql[size_t(bh) * a.kv_lora + n] = acc;
}

[[max_total_threads_per_threadgroup(128)]]
kernel void glm32_unabsorb_kvb_f32(const device uint32_t* w [[buffer(0)]], const device bfloat* s [[buffer(1)]],
                                   const device bfloat* b [[buffer(2)]], const device float* att [[buffer(3)]],
                                   device float* vals [[buffer(4)]], constant Glm32KvbArgs& a [[buffer(5)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg;
  const uint bh = tg.y;
  if (n >= a.v_dim || bh >= a.rows * a.heads) return;
  const uint h = bh % a.heads;
  const size_t rw = size_t(a.kv_lora) * a.bits / 32u;
  const size_t rg = size_t(a.kv_lora) / a.group;
  const size_t wr_i = size_t(h) * (a.nope + a.v_dim) + a.nope + n;
  const device uint32_t* wr = w + wr_i * rw;
  const device bfloat* sr = s + wr_i * rg;
  const device bfloat* br = b + wr_i * rg;
  const device float* ar = att + size_t(bh) * a.kv_lora;
  float acc = 0.0f;
  for (uint kk = lane; kk < a.kv_lora; kk += 32u) {
    const uint g = kk / a.group;
    acc += ar[kk] * (glm32_mla_code(wr, kk, a.bits) * float(sr[g]) + float(br[g]));
  }
  acc = simd_sum(acc);
  if (lane == 0u) vals[size_t(bh) * a.v_dim + n] = acc;
}

struct Glm32HeadAffineArgs {
  uint rows, heads, in_dim, out_dim, ldx, ldo, bits, group;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glm32_per_head_affine_f32(const device float* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
                                      const device bfloat* s [[buffer(2)]], const device bfloat* b [[buffer(3)]],
                                      device float* out [[buffer(4)]], constant Glm32HeadAffineArgs& a [[buffer(5)]],
                                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg;
  const uint bh = tg.y;
  if (n >= a.out_dim || bh >= a.rows * a.heads) return;
  const uint r = bh / a.heads, h = bh % a.heads;
  const size_t rw = size_t(a.in_dim) * a.bits / 32u;
  const size_t rg = size_t(a.in_dim) / a.group;
  const size_t wr_i = size_t(h) * a.out_dim + n;
  const device float* xr = x + size_t(r) * a.ldx + size_t(h) * a.in_dim;
  const device uint32_t* wr = w + wr_i * rw;
  const device bfloat* sr = s + wr_i * rg;
  const device bfloat* br = b + wr_i * rg;
  float acc = 0.0f;
  for (uint kk = lane; kk < a.in_dim; kk += 32u) {
    const uint g = kk / a.group;
    acc += xr[kk] * (glm32_mla_code(wr, kk, a.bits) * float(sr[g]) + float(br[g]));
  }
  acc = simd_sum(acc);
  if (lane == 0u) out[size_t(r) * a.ldo + size_t(h) * a.out_dim + n] = acc;
}

struct Glm32IndexArgs {
  uint rows, p0, q_stride, w_stride, s_stride, i_heads, i_dim, kpool;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glm32_index_scores_f32(const device float* iq [[buffer(0)]], const device float* iw [[buffer(1)]],
                                   const device float* pool [[buffer(2)]], device float* scores [[buffer(3)]],
                                   constant Glm32IndexArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tg.x * 4u + sg;
  const uint r = tg.y;
  if (r >= a.rows) return;
  const uint blocks = (a.p0 + r + 1u) / a.kpool;
  if (blk >= a.s_stride) return;
  if (blk >= blocks) {
    if (lane == 0u) scores[size_t(r) * a.s_stride + blk] = -INFINITY;
    return;
  }
  const device float* qr = iq + size_t(r) * a.q_stride;
  const device float* wr = iw + size_t(r) * a.w_stride;
  const device float* pr = pool + size_t(blk) * a.i_dim;
  float total = 0.0f;
  for (uint h = 0u; h < a.i_heads; ++h) {
    float dot = 0.0f;
    for (uint d = lane; d < a.i_dim; d += 32u) dot += qr[size_t(h) * a.i_dim + d] * pr[d];
    dot = simd_sum(dot);
    const float relu = isnan(dot) ? dot : metal::max(dot, 0.0f);
    total += wr[h] * relu;
  }
  if (lane == 0u) scores[size_t(r) * a.s_stride + blk] = total;
}

struct Glm32AttnArgs {
  uint rows, heads, kv_lora, p0, score_stride, max_keys, key_width, key_length, sparse;
  float scale;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glm32_mla_scores_f32(const device float* ql [[buffer(0)]], const device float* keys [[buffer(1)]],
                                 const device int* indices [[buffer(2)]], device float* scores [[buffer(3)]],
                                 constant Glm32AttnArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint j = tg.x * 4u + sg;
  const uint bh = tg.y;
  if (j >= a.max_keys || bh >= a.rows * a.heads) return;
  const uint r = bh / a.heads;
  const int ki = (a.sparse != 0u) ? indices[size_t(r) * a.key_width + j] : (j <= a.p0 + r ? int(j) : -1);
  if (ki < 0 || uint(ki) >= a.key_length) {
    if (lane == 0u) scores[size_t(bh) * a.score_stride + j] = -INFINITY;
    return;
  }
  const device float* qr = ql + size_t(bh) * a.kv_lora;
  const device float* kr = keys + size_t(uint(ki)) * a.kv_lora;
  float dot = 0.0f;
  for (uint d = lane; d < a.kv_lora; d += 32u) dot += qr[d] * kr[d];
  dot = simd_sum(dot);
  if (lane == 0u) scores[size_t(bh) * a.score_stride + j] = dot * a.scale;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_mla_softmax_values_f32(const device float* scores [[buffer(0)]], const device float* keys [[buffer(1)]],
                                         const device int* indices [[buffer(2)]], device float* probs [[buffer(3)]],
                                         device float* att [[buffer(4)]], constant Glm32AttnArgs& a [[buffer(5)]],
                                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8];
  const uint h = tg.x, r = tg.y;
  if (h >= a.heads || r >= a.rows) return;
  const uint bh = r * a.heads + h;
  const uint nkeys = (a.sparse != 0u) ? a.key_width : (a.p0 + r + 1u);
  const device float* sr = scores + size_t(bh) * a.score_stride;
  device float* pr = probs + size_t(bh) * a.score_stride;
  float m = -INFINITY;
  for (uint j = tid; j < nkeys; j += 256u) {
    const float v = sr[j];
    m = (isnan(m) || isnan(v)) ? NAN : metal::max(m, v);
  }
  for (ushort o = 16u; o > 0u; o >>= 1u) {
    const float om = simd_shuffle_xor(m, o);
    m = (isnan(m) || isnan(om)) ? NAN : metal::max(m, om);
  }
  if (lane == 0u) red[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gm = (lane < 8u) ? red[lane] : -INFINITY;
  for (ushort o = 4u; o > 0u; o >>= 1u) {
    const float om = simd_shuffle_xor(gm, o);
    gm = (isnan(gm) || isnan(om)) ? NAN : metal::max(gm, om);
  }
  gm = simd_shuffle(gm, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float denom = 0.0f;
  for (uint j = tid; j < nkeys; j += 256u) {
    const float s = sr[j];
    const float p = isnan(gm) ? NAN : ((s == -INFINITY) ? 0.0f : metal::precise::exp(s - gm));
    pr[j] = p;
    denom += p;
  }
  denom = simd_sum(denom);
  if (lane == 0u) red[sg] = denom;
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  const float gdenom = simd_sum(lane < 8u ? red[lane] : 0.0f);
  device float* ar = att + size_t(bh) * a.kv_lora;
  for (uint d = tid; d < a.kv_lora; d += 256u) {
    float acc = 0.0f;
    for (uint j = 0u; j < nkeys; ++j) {
      const int ki = (a.sparse != 0u) ? indices[size_t(r) * a.key_width + j] : int(j);
      if (ki >= 0 && uint(ki) < a.key_length) acc += pr[j] * keys[size_t(uint(ki)) * a.kv_lora + d];
    }
    ar[d] = (!isnan(gm) && gdenom == 0.0f) ? 0.0f : acc / gdenom;
  }
}
