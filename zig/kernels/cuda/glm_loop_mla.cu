// GLM-5.4 looped layers: dual-bank sparse MLA, split merge and key rings; one warp a (row, head, split), IEEE ops.
#include "common/glue_math.cuh"
#include "glm_pdl.cuh"

namespace glm_loop {

constexpr unsigned LAT = 512, ROPE = 64, WIDTH = LAT + ROPE, A_SPLITS = 16, SPLITS = A_SPLITS + 1, PART = LAT + 2;
constexpr unsigned HEADS_PER_BLOCK = 4;

struct Row {
  unsigned slot, pos;
};

__device__ __forceinline__ unsigned umin(unsigned a, unsigned b) { return a < b ? a : b; }
__device__ __forceinline__ float bf_bits(unsigned short v) { return __uint_as_float(static_cast<unsigned>(v) << 16); }

// Bank A's split s of n picked keys: whole 128-key units over 16 splits, from the row's own count alone.
__device__ __forceinline__ void split_span(unsigned n, unsigned s, unsigned& begin, unsigned& end) {
  const unsigned span = 128u * ((n + 128u * A_SPLITS - 1u) / (128u * A_SPLITS));
  begin = umin(s * span, n);
  end = umin((s + 1u) * span, n);
}

// One split's online softmax; CONTROL 1 (keys backwards) and 2 (weights through bf16) are planted to fail.
template <int CONTROL>
__device__ __forceinline__ void attend(const float* q_lat, const float* q_rope, const Row* rows, const unsigned* keys,
                                       const unsigned* nkeys, const unsigned short* full, const unsigned short* ring,
                                       float* partial, unsigned heads, unsigned max_ctx, unsigned ring_cap,
                                       unsigned window, unsigned topk, float scale) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned h = blockIdx.x * HEADS_PER_BLOCK + (threadIdx.x >> 5);
  const unsigned s = blockIdx.y, r = blockIdx.z;
  if (h >= heads) return;
  const Row rm = rows[r];
  float* out = partial + ((static_cast<size_t>(r) * heads + h) * SPLITS + s) * PART;
  const bool bank_b = s == A_SPLITS;
  unsigned begin = 0u, end = 0u;
  if (bank_b) end = umin(rm.pos + 1u, window);
  else split_span(nkeys[r], s, begin, end);
  if (begin >= end) {
    if (lane == 0u) {
      out[0] = -INFINITY;
      out[1] = 0.0f;
    }
    return;
  }
  const unsigned start_b = rm.pos + 1u > window ? rm.pos + 1u - window : 0u;
  const unsigned short* base_a = full + static_cast<size_t>(rm.slot) * max_ctx * WIDTH;
  const unsigned short* base_b = ring + static_cast<size_t>(rm.slot) * ring_cap * WIDTH;
  const float* qp = q_lat + (static_cast<size_t>(r) * heads + h) * LAT;
  const float* qr = q_rope + (static_cast<size_t>(r) * heads + h) * ROPE;
  float q[16], o[16];
  for (unsigned i = 0u; i < 16u; ++i) {
    q[i] = qp[lane + 32u * i];
    o[i] = 0.0f;
  }
  const float r0 = qr[lane], r1 = qr[lane + 32u];
  float m = -INFINITY, l = 0.0f;
  for (unsigned step = begin; step < end; ++step) {
    const unsigned idx = CONTROL == 1 ? end - 1u - (step - begin) : step;
    const unsigned short* kv = bank_b ? base_b + static_cast<size_t>((start_b + idx) % ring_cap) * WIDTH
                                      : base_a + static_cast<size_t>(keys[static_cast<size_t>(r) * topk + idx]) * WIDTH;
    float k[16];
    float p = 0.0f;
    for (unsigned i = 0u; i < 16u; ++i) {
      k[i] = bf_bits(kv[lane + 32u * i]);
      p = __fmaf_rn(q[i], k[i], p);
    }
    p = __fmaf_rn(r0, bf_bits(kv[LAT + lane]), p);
    p = __fmaf_rn(r1, bf_bits(kv[LAT + 32u + lane]), p);
    const float sc = __fmul_rn(tf_common::warp_sum(p), scale);
    const float mn = fmaxf(m, sc);
    const float corr = tf_glue::tf_exp(__fsub_rn(m, mn));
    float e = tf_glue::tf_exp(__fsub_rn(sc, mn));
    l = __fmaf_rn(l, corr, e);
    if (CONTROL == 2) e = tf_glue::rbf(e);
    for (unsigned i = 0u; i < 16u; ++i) o[i] = __fmaf_rn(e, k[i], __fmul_rn(o[i], corr));
    m = mn;
  }
  if (lane == 0u) {
    out[0] = m;
    out[1] = l;
  }
  for (unsigned i = 0u; i < 16u; ++i) out[2u + lane + 32u * i] = o[i];
}

// The splits of one (head, row) into its latent row: the largest live max, each split's factor once, then columns.
__device__ __forceinline__ void merge(const float* partial, float* o_lat, unsigned heads, int dual) {
  const unsigned h = blockIdx.x, r = blockIdx.y;
  const unsigned n = dual ? SPLITS : A_SPLITS;
  const float* base = partial + (static_cast<size_t>(r) * heads + h) * SPLITS * PART;
  float big_m = -INFINITY;
  for (unsigned s = 0u; s < n; ++s)
    if (base[s * PART + 1u] > 0.0f) big_m = fmaxf(big_m, base[s * PART]);
  float f[SPLITS];
  float big_l = 0.0f;
  for (unsigned s = 0u; s < n; ++s) {
    f[s] = 0.0f;
    const float ls = base[s * PART + 1u];
    if (ls > 0.0f) {
      f[s] = tf_glue::tf_exp(__fsub_rn(base[s * PART], big_m));
      big_l = __fmaf_rn(ls, f[s], big_l);
    }
  }
  for (unsigned c = threadIdx.x; c < LAT; c += blockDim.x) {
    float acc = 0.0f;
    for (unsigned s = 0u; s < n; ++s)
      if (base[s * PART + 1u] > 0.0f) acc = __fmaf_rn(base[s * PART + 2u + c], f[s], acc);
    o_lat[(static_cast<size_t>(r) * heads + h) * LAT + c] = big_l > 0.0f ? tf_glue::rbf(__fdiv_rn(acc, big_l)) : 0.0f;
  }
}

// A later pass's new key rows into its ring: row r at its position modulo the ring's rows.
__device__ __forceinline__ void ring_put(const unsigned short* src, const Row* rows, unsigned short* ring,
                                         unsigned ring_cap) {
  const unsigned r = blockIdx.x;
  const Row rm = rows[r];
  unsigned short* dst = ring + (static_cast<size_t>(rm.slot) * ring_cap + rm.pos % ring_cap) * WIDTH;
  for (unsigned c = threadIdx.x; c < WIDTH; c += blockDim.x) dst[c] = src[static_cast<size_t>(r) * WIDTH + c];
}

}  // namespace glm_loop

extern "C" __global__ void __launch_bounds__(128)
    tf_glm_loop_mla_attend(const float* q_lat, const float* q_rope, const glm_loop::Row* rows, const unsigned* keys,
                           const unsigned* nkeys, const unsigned short* full, const unsigned short* ring,
                           float* partial, unsigned heads, unsigned max_ctx, unsigned ring_cap, unsigned window,
                           unsigned topk, float scale) {
  glm_pdl::enter();
  glm_loop::attend<0>(q_lat, q_rope, rows, keys, nkeys, full, ring, partial, heads, max_ctx, ring_cap, window, topk,
                      scale);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_glm_loop_mla_attend_ctl_order(const float* q_lat, const float* q_rope, const glm_loop::Row* rows,
                                     const unsigned* keys, const unsigned* nkeys, const unsigned short* full,
                                     const unsigned short* ring, float* partial, unsigned heads, unsigned max_ctx,
                                     unsigned ring_cap, unsigned window, unsigned topk, float scale) {
  glm_pdl::enter();
  glm_loop::attend<1>(q_lat, q_rope, rows, keys, nkeys, full, ring, partial, heads, max_ctx, ring_cap, window, topk,
                      scale);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_glm_loop_mla_attend_ctl_pbf16(const float* q_lat, const float* q_rope, const glm_loop::Row* rows,
                                     const unsigned* keys, const unsigned* nkeys, const unsigned short* full,
                                     const unsigned short* ring, float* partial, unsigned heads, unsigned max_ctx,
                                     unsigned ring_cap, unsigned window, unsigned topk, float scale) {
  glm_pdl::enter();
  glm_loop::attend<2>(q_lat, q_rope, rows, keys, nkeys, full, ring, partial, heads, max_ctx, ring_cap, window, topk,
                      scale);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_glm_loop_mla_merge(const float* partial, float* o_lat, unsigned heads, int dual) {
  glm_pdl::enter();
  glm_loop::merge(partial, o_lat, heads, dual);
}

extern "C" __global__ void __launch_bounds__(64)
    tf_glm_loop_ring_put(const unsigned short* src, const glm_loop::Row* rows, unsigned short* ring, unsigned ring_cap) {
  glm_pdl::enter();
  glm_loop::ring_put(src, rows, ring, ring_cap);
}
