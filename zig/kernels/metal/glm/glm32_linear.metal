// GLM-5.3-Flash opt-in float32 activation linear, norm, SwiGLU and MoE kernels (fixed per-output SIMD order).
#include <metal_stdlib>
using namespace metal;

inline float glm32_code(const device uint32_t* wr, uint k, uint bits) {
  const uint bit = k * bits;
  const uint at = bit >> 5;
  const uint sh = bit & 31u;
  const uint mask = (1u << bits) - 1u;
  uint lo = wr[at] >> sh;
  if (sh + bits > 32u) lo |= wr[at + 1u] << (32u - sh);
  return float(lo & mask);
}

inline float glm32_sigmoid(float x) {
  const float e = metal::precise::exp(metal::abs(x));
  const float y = 1.0f / (1.0f + e);
  return (x < 0.0f) ? y : (1.0f - y);
}

struct Glm32EmbedArgs {
  uint rows, hidden, bits, group;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glm32_embed_f32(const device uint* ids [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
                            const device bfloat* s [[buffer(2)]], const device bfloat* b [[buffer(3)]],
                            device float* out [[buffer(4)]], constant Glm32EmbedArgs& a [[buffer(5)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint d = tg.x * 128u + tid;
  if (d >= a.hidden || tg.y >= a.rows) return;
  const uint id = ids[tg.y];
  const size_t rw = size_t(a.hidden) * a.bits / 32u;
  const size_t rg = size_t(a.hidden) / a.group;
  const float code = glm32_code(w + size_t(id) * rw, d, a.bits);
  const size_t g = size_t(id) * rg + d / a.group;
  out[size_t(tg.y) * a.hidden + d] = code * float(s[g]) + float(b[g]);
}

struct Glm32RowsArgs {
  uint rows, width, x_stride, y_stride;
  float eps;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_rms_f32(const device float* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                          device float* y [[buffer(2)]], constant Glm32RowsArgs& a [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8];
  if (row >= a.rows) return;
  const device float* xr = x + size_t(row) * a.x_stride;
  device float* yr = y + size_t(row) * a.y_stride;
  float sq = 0.0f;
  for (uint j = tid; j < a.width; j += 256u) {
    const float v = xr[j];
    sq += v * v;
  }
  sq = simd_sum(sq);
  if (lane == 0u) red[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = simd_sum(lane < 8u ? red[lane] : 0.0f);
  const float inv = metal::precise::rsqrt(total / float(a.width) + a.eps);
  for (uint j = tid; j < a.width; j += 256u) yr[j] = (xr[j] * inv) * float(w[j]);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_add_f32(const device float* a [[buffer(0)]], const device float* b [[buffer(1)]],
                          device float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                          uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint i = tg * 256u + tid;
  if (i < n) out[i] = a[i] + b[i];
}

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_swiglu_f32(const device float* gu [[buffer(0)]], device float* act [[buffer(1)]],
                             constant Glm32RowsArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
  const uint d = tg.x * 256u + tid;
  if (d >= a.width || tg.y >= a.rows) return;
  const device float* row = gu + size_t(tg.y) * a.x_stride;
  const float g = row[d];
  const float u = row[a.width + d];
  const float gt = isnan(g) ? g : metal::min(g, a.eps);
  const float up = isnan(u) ? u : metal::min(metal::max(u, -a.eps), a.eps);
  act[size_t(tg.y) * a.y_stride + d] = (gt * glm32_sigmoid(gt)) * up;
}

struct Glm32AffineArgs {
  uint rows, n, k, ldx, ldo, out_col0, bits, group;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glm32_affine_dense_f32(const device float* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
                                   const device bfloat* s [[buffer(2)]], const device bfloat* b [[buffer(3)]],
                                   device float* out [[buffer(4)]], constant Glm32AffineArgs& a [[buffer(5)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  const uint col = tg.x * 4u + sg;
  const uint r = tg.y;
  if (col >= a.n || r >= a.rows) return;
  const size_t rw = size_t(a.k) * a.bits / 32u;
  const size_t rg = size_t(a.k) / a.group;
  const device float* xr = x + size_t(r) * a.ldx;
  const device uint32_t* wr = w + size_t(col) * rw;
  const device bfloat* sr = s + size_t(col) * rg;
  const device bfloat* br = b + size_t(col) * rg;
  float acc = 0.0f;
  for (uint kk = lane; kk < a.k; kk += 32u) {
    const uint g = kk / a.group;
    const float wv = glm32_code(wr, kk, a.bits) * float(sr[g]) + float(br[g]);
    acc += xr[kk] * wv;
  }
  acc = simd_sum(acc);
  if (lane == 0u) out[size_t(r) * a.ldo + a.out_col0 + col] = acc;
}

struct Glm32Bf16Args {
  uint rows, n, k, ldx, ldo;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glm32_bf16_dense_f32(const device float* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                                 device float* out [[buffer(2)]], constant Glm32Bf16Args& a [[buffer(3)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const uint col = tg.x * 4u + sg;
  const uint r = tg.y;
  if (col >= a.n || r >= a.rows) return;
  const device float* xr = x + size_t(r) * a.ldx;
  const device bfloat* wr = w + size_t(col) * a.k;
  float acc = 0.0f;
  for (uint kk = lane; kk < a.k; kk += 32u) acc += xr[kk] * float(wr[kk]);
  acc = simd_sum(acc);
  if (lane == 0u) out[size_t(r) * a.ldo + col] = acc;
}

struct Glm32MoeArgs {
  uint rows, topk, n, k, experts, bits, group, up_bits, up_group;
  float limit;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glm32_moe_gateup_f32(const device float* x [[buffer(0)]], const device int* pick [[buffer(1)]],
                                 const device uint32_t* gw [[buffer(2)]], const device bfloat* gs [[buffer(3)]],
                                 const device bfloat* gb [[buffer(4)]], const device uint32_t* uw [[buffer(5)]],
                                 const device bfloat* us [[buffer(6)]], const device bfloat* ub [[buffer(7)]],
                                 device float* act [[buffer(8)]], constant Glm32MoeArgs& a [[buffer(9)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const uint col = tg.x * 4u + sg;
  const uint slot = tg.y;
  if (col >= a.n || slot >= a.rows * a.topk) return;
  const uint r = slot / a.topk;
  const int eid = pick[slot];
  if (eid < 0 || uint(eid) >= a.experts) {
    if (lane == 0u) act[size_t(slot) * a.n + col] = 0.0f;
    return;
  }
  const size_t erow = size_t(uint(eid)) * a.n + col;
  const size_t grw = size_t(a.k) * a.bits / 32u;
  const size_t grg = size_t(a.k) / a.group;
  const size_t urw = size_t(a.k) * a.up_bits / 32u;
  const size_t urg = size_t(a.k) / a.up_group;
  const device float* xr = x + size_t(r) * a.k;
  const device uint32_t* gwr = gw + erow * grw;
  const device bfloat* gsr = gs + erow * grg;
  const device bfloat* gbr = gb + erow * grg;
  const device uint32_t* uwr = uw + erow * urw;
  const device bfloat* usr = us + erow * urg;
  const device bfloat* ubr = ub + erow * urg;
  float ga = 0.0f, ua = 0.0f;
  for (uint kk = lane; kk < a.k; kk += 32u) {
    const float xv = xr[kk];
    const uint gg = kk / a.group;
    const uint ug = kk / a.up_group;
    ga += xv * (glm32_code(gwr, kk, a.bits) * float(gsr[gg]) + float(gbr[gg]));
    ua += xv * (glm32_code(uwr, kk, a.up_bits) * float(usr[ug]) + float(ubr[ug]));
  }
  ga = simd_sum(ga);
  ua = simd_sum(ua);
  if (lane == 0u) {
    const float gt = isnan(ga) ? ga : metal::min(ga, a.limit);
    const float up = isnan(ua) ? ua : metal::min(metal::max(ua, -a.limit), a.limit);
    act[size_t(slot) * a.n + col] = (gt * glm32_sigmoid(gt)) * up;
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void glm32_moe_down_f32(const device float* act [[buffer(0)]], const device int* pick [[buffer(1)]],
                               const device uint32_t* w [[buffer(2)]], const device bfloat* s [[buffer(3)]],
                               const device bfloat* b [[buffer(4)]], device float* ye [[buffer(5)]],
                               constant Glm32MoeArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint col = tg.x * 4u + sg;
  const uint slot = tg.y;
  if (col >= a.n || slot >= a.rows * a.topk) return;
  const int eid = pick[slot];
  if (eid < 0 || uint(eid) >= a.experts) {
    if (lane == 0u) ye[size_t(slot) * a.n + col] = 0.0f;
    return;
  }
  const size_t erow = size_t(uint(eid)) * a.n + col;
  const size_t rw = size_t(a.k) * a.bits / 32u;
  const size_t rg = size_t(a.k) / a.group;
  const device float* xr = act + size_t(slot) * a.k;
  const device uint32_t* wr = w + erow * rw;
  const device bfloat* sr = s + erow * rg;
  const device bfloat* br = b + erow * rg;
  float acc = 0.0f;
  for (uint kk = lane; kk < a.k; kk += 32u) {
    const uint g = kk / a.group;
    acc += xr[kk] * (glm32_code(wr, kk, a.bits) * float(sr[g]) + float(br[g]));
  }
  acc = simd_sum(acc);
  if (lane == 0u) ye[size_t(slot) * a.n + col] = acc;
}

struct Glm32CombArgs {
  uint rows, hidden, topk;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_moe_combine_f32(const device float* ys [[buffer(0)]], const device float* ye [[buffer(1)]],
                                  const device float* wts [[buffer(2)]], device float* branch [[buffer(3)]],
                                  constant Glm32CombArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint d = tg.x * 256u + tid;
  const uint r = tg.y;
  if (d >= a.hidden || r >= a.rows) return;
  float acc = 0.0f;
  for (uint k = 0u; k < a.topk; ++k) {
    acc += wts[size_t(r) * a.topk + k] * ye[(size_t(r) * a.topk + k) * a.hidden + d];
  }
  branch[size_t(r) * a.hidden + d] = acc + ys[size_t(r) * a.hidden + d];
}
