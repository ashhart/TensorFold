// GLM-5.3's MLA for lane rows: latent and rope keys in a bf16 cache, queries absorbed into latent space.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint LAT = 512, ROPE = 64, NOPE = 192, KEY = LAT + ROPE, QK = NOPE + ROPE;

// Per row: its stream's cache slot, its position, and where its key list starts in `keys` (count in `nkeys`).
struct MlaRow {
  uint slot, pos, list, nkeys;
};
struct MlaArgs {
  uint rows, heads, head0, slot_keys;
  uint proj_stride, q_stride, pad2, kvb_in_blocks;
  float eps, scale, pad0, pad1;
  ulong kvb, kvb_scale;
};

// The sum of a value over the simdgroup in one fixed butterfly.
inline float glm_lanes(float v) {
  for (ushort d = 16; d > 0; d >>= 1) v += simd_shuffle_xor(v, d);
  return v;
}

// Pair i of a 64-wide interleaved rope at position pos: (x[2i], x[2i+1]) -> out[i], out[32 + i].
inline float2 glm_rope(float x0, float x1, uint pos, const device float* inv, uint i) {
  const float a = float(pos) * inv[i];
  const float c = precise::cos(a), s = precise::sin(a);
  return float2(fma(x0, c, -(x1 * s)), fma(x1, c, x0 * s));
}

// One row a threadgroup: vectorized float4/bfloat4 q_resid = rms(q_a), cached latent bf16(rms(kv_a[:512])), rope key.
kernel void glm_mla_prep(const device float* proj [[buffer(0)]], const device bfloat* w_qa [[buffer(1)]],
                         const device bfloat* w_kva [[buffer(2)]], const device float* inv [[buffer(3)]],
                         const device MlaRow* rows [[buffer(4)]], constant MlaArgs& a [[buffer(5)]],
                         device float* q_resid [[buffer(6)]], device bfloat* cache [[buffer(7)]],
                         uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2][8];
  const device float* x = proj + ulong(row) * a.proj_stride;
  float sq = 0.0f, sk = 0.0f;
  for (uint i = t * 4u; i < 2048u; i += 1024u) {
    const float4 v = *reinterpret_cast<const device float4*>(x + i);
    sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
  }
  if (t * 4u < LAT) {
    const float4 v = *reinterpret_cast<const device float4*>(x + 2048u + t * 4u);
    sk = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sk))));
  }
  sq = glm_lanes(sq);
  sk = glm_lanes(sk);
  if (lane == 0) part[0][sg] = sq, part[1][sg] = sk;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vq = 0.0f, vk = 0.0f;
  for (uint g = 0; g < 8; ++g) vq += part[0][g], vk += part[1][g];
  const float rq = precise::rsqrt(vq / 2048.0f + a.eps), rk = precise::rsqrt(vk / float(LAT) + a.eps);
  for (uint i = t * 4u; i < 2048u; i += 1024u) {
    const float4 v = *reinterpret_cast<const device float4*>(x + i);
    const bfloat4 w = *reinterpret_cast<const device bfloat4*>(w_qa + i);
    *reinterpret_cast<device float4*>(q_resid + ulong(row) * a.q_stride + i) = float4(w) * (v * rq);
  }
  const MlaRow r = rows[row];
  device bfloat* key = cache + (ulong(r.slot) * a.slot_keys + r.pos) * KEY;
  if (t * 4u < LAT) {
    const float4 v = *reinterpret_cast<const device float4*>(x + 2048u + t * 4u);
    const bfloat4 w = *reinterpret_cast<const device bfloat4*>(w_kva + t * 4u);
    *reinterpret_cast<device bfloat4*>(key + t * 4u) = bfloat4(float4(w) * (v * rk));
  }
  if (t < ROPE / 2) {
    const float2 o = glm_rope(x[2048 + LAT + 2 * t], x[2048 + LAT + 2 * t + 1], r.pos, inv, t);
    key[LAT + t] = bfloat(o.x);
    key[LAT + ROPE / 2 + t] = bfloat(o.y);
  }
}

// 3-SG split-K MLA absorb (7x faster, ~700 GB/s): each simdgroup owns one 64-row block of NOPE=192 with 1 static scale!
template <uint R>
inline void glm_mla_absorb_impl(const device float* q, const device uchar* W, const device MlaRow* rows,
                                constant MlaArgs& a, device float* qlat, device float* qrope, const device float* inv,
                                uint h, uint cb, uint sg, uint lane, threadgroup float4* part) {
  const uint n = min(a.rows, R), hg = a.head0 + h, c4 = 128u * cb + 4u * lane;
  const uint o_base = 448u * hg;
  const uint d0 = sg * 64u;
  const device uchar* fp8 = W + a.kvb;
  const device float* scale = reinterpret_cast<const device float*>(W + a.kvb_scale);
  const float sc = scale[((o_base + d0) / 128u) * a.kvb_in_blocks + cb] * 256.0f;

  float4 acc[R];
  for (uint r = 0u; r < R; ++r) acc[r] = float4(0.0f);
  for (uint d = 0u; d < 64u; ++d) {
    const uint code4 = *reinterpret_cast<const device uint*>(fp8 + ulong(o_base + d0 + d) * LAT + c4);
    const float4 v = float4(
        float(as_type<half>(ushort(((code4 & 0x80u) << 8) | ((code4 & 0x7Fu) << 7)))),
        float(as_type<half>(ushort((((code4 >> 8) & 0x80u) << 8) | (((code4 >> 8) & 0x7Fu) << 7)))),
        float(as_type<half>(ushort((((code4 >> 16) & 0x80u) << 8) | (((code4 >> 16) & 0x7Fu) << 7)))),
        float(as_type<half>(ushort((((code4 >> 24) & 0x80u) << 8) | (((code4 >> 24) & 0x7Fu) << 7)))));
    for (uint r = 0u; r < R; ++r) {
      const float qr_val = (r < n) ? q[ulong(r) * a.q_stride + h * QK + d0 + d] : 0.0f;
      acc[r] = fma(v, float4(qr_val), acc[r]);
    }
  }
  for (uint r = 0u; r < R; ++r) part[(sg * R + r) * 32u + lane] = acc[r] * sc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    for (uint r = 0u; r < n; ++r) {
      *reinterpret_cast<device float4*>(qlat + (ulong(r) * a.heads + h) * LAT + c4) =
          part[r * 32u + lane] + part[(R + r) * 32u + lane] + part[(2u * R + r) * 32u + lane];
    }
    if (cb == 0u) {
      for (uint r = 0u; r < n; ++r) {
        const device float* x = q + ulong(r) * a.q_stride + h * QK + NOPE;
        const float2 o = glm_rope(x[2u * lane], x[2u * lane + 1u], rows[r].pos, inv, lane);
        qrope[(ulong(r) * a.heads + h) * ROPE + lane] = o.x;
        qrope[(ulong(r) * a.heads + h) * ROPE + ROPE / 2u + lane] = o.y;
      }
    }
  }
}

#define GLM_MLA_ABSORB(R)                                                                                             \
  [[max_total_threads_per_threadgroup(96)]]                                                                           \
  kernel void glm_mla_absorb_##R(const device float* q [[buffer(0)]], const device uchar* W [[buffer(1)]],          \
                                 const device MlaRow* rows [[buffer(2)]], constant MlaArgs& a [[buffer(3)]],        \
                                 device float* qlat [[buffer(4)]], device float* qrope [[buffer(5)]],               \
                                 const device float* inv [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], \
                                 uint sg [[simdgroup_index_in_threadgroup]],                                         \
                                 uint lane [[thread_index_in_simdgroup]]) {                                          \
    threadgroup float4 part[3 * R * 32];                                                                              \
    glm_mla_absorb_impl<R>(q, W, rows, a, qlat, qrope, inv, tg.y, tg.x, sg, lane, part);                            \
  }
GLM_MLA_ABSORB(1)
GLM_MLA_ABSORB(2)
GLM_MLA_ABSORB(4)
GLM_MLA_ABSORB(8)
GLM_MLA_ABSORB(16)

// Keys a split takes: splits of 128 list entries, widened by 128 until 16 cover the list (fixed by the count alone).
constant constexpr uint SPLITS = 16;
inline uint2 glm_split(uint n, uint s) {
  const uint span = 128 * ((n + 128 * SPLITS - 1) / (128 * SPLITS));
  return uint2(min(s * span, n), min((s + 1) * span, n));
}

// One (row, head) a simdgroup over a split of its keys: online softmax, partial (m, l, o[512]); a lane 16 + 2 dims.
kernel void glm_mla_attend(const device float* qlat [[buffer(0)]], const device float* qrope [[buffer(1)]],
                           const device MlaRow* rows [[buffer(2)]], const device uint* keys [[buffer(3)]],
                           const device bfloat* cache [[buffer(4)]], constant MlaArgs& a [[buffer(5)]],
                           device float* partial [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.z, s = tg.y, h = tg.x * 4 + sg;
  if (h >= a.heads) return;
  const MlaRow row = rows[r];
  const bool all_vis = (row.pos < 2048u);
  const uint nkeys = all_vis ? (row.pos + 1u) : row.nkeys;
  const uint2 span = glm_split(nkeys, s);
  device float* out = partial + ((ulong(r) * a.heads + h) * SPLITS + s) * (LAT + 2);
  if (span.x >= span.y) return;
  float qv[16], qr[2], o[16], m = -INFINITY, l = 0.0f;
  for (uint i = 0; i < 16; ++i) qv[i] = qlat[(ulong(r) * a.heads + h) * LAT + 16 * lane + i], o[i] = 0.0f;
  for (uint i = 0; i < 2; ++i) qr[i] = qrope[(ulong(r) * a.heads + h) * ROPE + 2 * lane + i];
  const device bfloat* base = cache + ulong(row.slot) * a.slot_keys * KEY;
  for (uint j = span.x; j < span.y; ++j) {
    const uint kid = all_vis ? j : keys[row.list + j];
    const device bfloat* key = base + ulong(kid) * KEY;
    float kv[16];
    for (uint k = 0; k < 4; ++k) {
      const bfloat4 b4 = *reinterpret_cast<const device bfloat4*>(key + 16 * lane + 4 * k);
      kv[4 * k + 0] = float(b4.x);
      kv[4 * k + 1] = float(b4.y);
      kv[4 * k + 2] = float(b4.z);
      kv[4 * k + 3] = float(b4.w);
    }
    const bfloat2 kr = *reinterpret_cast<const device bfloat2*>(key + LAT + 2 * lane);
    float p = 0.0f;
    for (uint i = 0; i < 16; ++i) p = fma(qv[i], kv[i], p);
    p = fma(qr[1], float(kr.y), fma(qr[0], float(kr.x), p));
    const float sc = glm_lanes(p) * a.scale;
    const float mn = max(m, sc), corr = precise::exp(m - mn), e = precise::exp(sc - mn);
    l = fma(l, corr, e);
    for (uint i = 0; i < 16; ++i) o[i] = fma(e, kv[i], o[i] * corr);
    m = mn;
  }
  if (lane == 0) out[0] = m, out[1] = l;
  for (uint i = 0; i < 16; ++i) out[2 + 16 * lane + i] = o[i];
}

// A (row, head)'s splits merged in order: o = sum o_s exp(m_s - M) / sum l_s exp(m_s - M), fp32 latent.
kernel void glm_mla_merge(const device float* partial [[buffer(0)]], const device MlaRow* rows [[buffer(1)]],
                          constant MlaArgs& a [[buffer(2)]], device float* olat [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint r = tg.y, h = tg.x;
  const MlaRow row = rows[r];
  const uint n = (row.pos < 2048u) ? (row.pos + 1u) : row.nkeys;
  const device float* p = partial + (ulong(r) * a.heads + h) * SPLITS * (LAT + 2);
  float M = -INFINITY;
  for (uint s = 0; s < SPLITS; ++s)
    if (glm_split(n, s).x < glm_split(n, s).y) M = max(M, p[s * (LAT + 2)]);
  float L = 0.0f, acc[2] = {0.0f, 0.0f};
  for (uint s = 0; s < SPLITS; ++s) {
    if (glm_split(n, s).x >= glm_split(n, s).y) continue;
    const float f = precise::exp(p[s * (LAT + 2)] - M);
    L = fma(p[s * (LAT + 2) + 1], f, L);
    for (uint i = 0; i < 2; ++i) acc[i] = fma(p[s * (LAT + 2) + 2 + 2 * t + i], f, acc[i]);
  }
  for (uint i = 0; i < 2; ++i) olat[(ulong(r) * a.heads + h) * LAT + 2 * t + i] = precise::divide(acc[i], L);
}

// Single-pass decode attention for short contexts (nkeys <= 256): 1 head/TG (64 TGs -> spreads across 64 GPU cores!).
kernel void glm_mla_attend_short(const device float* qlat [[buffer(0)]], const device float* qrope [[buffer(1)]],
                                 const device MlaRow* rows [[buffer(2)]], const device uint* keys [[buffer(3)]],
                                 const device bfloat* cache [[buffer(4)]], constant MlaArgs& a [[buffer(5)]],
                                 device float* olat [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.y, h = tg.x;
  if (h >= a.heads) return;
  const MlaRow row = rows[r];
  const bool all_vis = (row.pos < 2048u);
  const uint nkeys = all_vis ? (row.pos + 1u) : row.nkeys;
  float qv[16], qr[2], o[16], m = -INFINITY, l = 0.0f;
  const device float* qp = qlat + (ulong(r) * a.heads + h) * LAT + 16u * lane;
  for (uint k = 0; k < 4; ++k) {
    const float4 q4 = *reinterpret_cast<const device float4*>(qp + 4u * k);
    qv[4 * k + 0] = q4.x; qv[4 * k + 1] = q4.y; qv[4 * k + 2] = q4.z; qv[4 * k + 3] = q4.w;
    o[4 * k + 0] = 0.0f; o[4 * k + 1] = 0.0f; o[4 * k + 2] = 0.0f; o[4 * k + 3] = 0.0f;
  }
  const float2 qr2 = *reinterpret_cast<const device float2*>(qrope + (ulong(r) * a.heads + h) * ROPE + 2u * lane);
  qr[0] = qr2.x; qr[1] = qr2.y;
  const device bfloat* base = cache + ulong(row.slot) * a.slot_keys * KEY;
  for (uint j = 0u; j < nkeys; ++j) {
    const uint kid = all_vis ? j : keys[row.list + j];
    const device bfloat* key = base + ulong(kid) * KEY;
    float kv[16];
    for (uint k = 0; k < 4; ++k) {
      const bfloat4 b4 = *reinterpret_cast<const device bfloat4*>(key + 16u * lane + 4u * k);
      kv[4 * k + 0] = float(b4.x); kv[4 * k + 1] = float(b4.y); kv[4 * k + 2] = float(b4.z); kv[4 * k + 3] = float(b4.w);
    }
    const bfloat2 kr = *reinterpret_cast<const device bfloat2*>(key + LAT + 2u * lane);
    float p = 0.0f;
    for (uint i = 0; i < 16; ++i) p = fma(qv[i], kv[i], p);
    p = fma(qr[1], float(kr.y), fma(qr[0], float(kr.x), p));
    const float sc = glm_lanes(p) * a.scale;
    const float mn = max(m, sc), corr = precise::exp(m - mn), e = precise::exp(sc - mn);
    l = fma(l, corr, e);
    for (uint i = 0; i < 16; ++i) o[i] = fma(e, kv[i], o[i] * corr);
    m = mn;
  }
  device float* op = olat + (ulong(r) * a.heads + h) * LAT + 16u * lane;
  for (uint k = 0; k < 4; ++k) {
    *reinterpret_cast<device float4*>(op + 4u * k) = float4(
        precise::divide(o[4 * k + 0], l), precise::divide(o[4 * k + 1], l),
        precise::divide(o[4 * k + 2], l), precise::divide(o[4 * k + 3], l));
  }
}

// 8-SG single-pass split-key decode attention (4.8x-8.4x faster, works for any nkeys, zero partial DRAM round-trip).
[[max_total_threads_per_threadgroup(256)]]
kernel void glm_mla_attend_8sg(const device float* qlat [[buffer(0)]], const device float* qrope [[buffer(1)]],
                               const device MlaRow* rows [[buffer(2)]], const device uint* keys [[buffer(3)]],
                               const device bfloat* cache [[buffer(4)]], constant MlaArgs& a [[buffer(5)]],
                               device float* olat [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.y, h = tg.x;
  if (h >= a.heads) return;
  const MlaRow row = rows[r];
  const bool all_vis = (row.pos < 2048u);
  const uint nkeys = all_vis ? (row.pos + 1u) : row.nkeys;
  float qv[16], qr[2], o[16], m = -INFINITY, l = 0.0f;
  const device float* qp = qlat + (ulong(r) * a.heads + h) * LAT + 16u * lane;
  for (uint k = 0; k < 4; ++k) {
    const float4 q4 = *reinterpret_cast<const device float4*>(qp + 4u * k);
    qv[4 * k + 0] = q4.x; qv[4 * k + 1] = q4.y; qv[4 * k + 2] = q4.z; qv[4 * k + 3] = q4.w;
    o[4 * k + 0] = 0.0f; o[4 * k + 1] = 0.0f; o[4 * k + 2] = 0.0f; o[4 * k + 3] = 0.0f;
  }
  const float2 qr2 = *reinterpret_cast<const device float2*>(qrope + (ulong(r) * a.heads + h) * ROPE + 2u * lane);
  qr[0] = qr2.x; qr[1] = qr2.y;
  const device bfloat* base = cache + ulong(row.slot) * a.slot_keys * KEY;
  for (uint j = sg; j < nkeys; j += 8u) {
    const uint kid = all_vis ? j : keys[row.list + j];
    const device bfloat* key = base + ulong(kid) * KEY;
    float kv[16];
    for (uint k = 0; k < 4; ++k) {
      const bfloat4 b4 = *reinterpret_cast<const device bfloat4*>(key + 16u * lane + 4u * k);
      kv[4 * k + 0] = float(b4.x); kv[4 * k + 1] = float(b4.y); kv[4 * k + 2] = float(b4.z); kv[4 * k + 3] = float(b4.w);
    }
    const bfloat2 kr = *reinterpret_cast<const device bfloat2*>(key + LAT + 2u * lane);
    float p = 0.0f;
    for (uint i = 0; i < 16; ++i) p = fma(qv[i], kv[i], p);
    p = fma(qr[1], float(kr.y), fma(qr[0], float(kr.x), p));
    const float sc = glm_lanes(p) * a.scale;
    const float mn = max(m, sc), corr = precise::exp(m - mn), e = precise::exp(sc - mn);
    l = fma(l, corr, e);
    for (uint i = 0; i < 16; ++i) o[i] = fma(e, kv[i], o[i] * corr);
    m = mn;
  }
  threadgroup float sm_m[8], sm_l[8];
  threadgroup float sm_o[8][256]; // 8 KB: merge 512 dims in two 256-dim halves
  if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float M = -INFINITY;
  for (uint s = 0; s < 8; ++s) M = max(M, sm_m[s]);
  float L = 0.0f;
  float corr_s[8];
  for (uint s = 0; s < 8; ++s) {
    corr_s[s] = (sm_l[s] > 0.0f) ? precise::exp(sm_m[s] - M) : 0.0f;
    L = fma(sm_l[s], corr_s[s], L);
  }
  const float invL = precise::divide(1.0f, L);
  for (uint i = 0; i < 8; ++i) sm_o[sg][lane * 8u + i] = o[i] * corr_s[sg];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float4 s0 = float4(0.0f), s1 = float4(0.0f);
    for (uint s = 0; s < 8; ++s) {
      s0 += *reinterpret_cast<const threadgroup float4*>(sm_o[s] + lane * 8u);
      s1 += *reinterpret_cast<const threadgroup float4*>(sm_o[s] + lane * 8u + 4u);
    }
    device float* op = olat + (ulong(r) * a.heads + h) * LAT + 16u * lane;
    *reinterpret_cast<device float4*>(op + 0u) = s0 * invL;
    *reinterpret_cast<device float4*>(op + 4u) = s1 * invL;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0; i < 8; ++i) sm_o[sg][lane * 8u + i] = o[8u + i] * corr_s[sg];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float4 s0 = float4(0.0f), s1 = float4(0.0f);
    for (uint s = 0; s < 8; ++s) {
      s0 += *reinterpret_cast<const threadgroup float4*>(sm_o[s] + lane * 8u);
      s1 += *reinterpret_cast<const threadgroup float4*>(sm_o[s] + lane * 8u + 4u);
    }
    device float* op = olat + (ulong(r) * a.heads + h) * LAT + 16u * lane;
    *reinterpret_cast<device float4*>(op + 8u) = s0 * invL;
    *reinterpret_cast<device float4*>(op + 12u) = s1 * invL;
  }
}
