// The greedy draw for decode glue: a bf16 logits row's argmax, NaN first, ties to the lower id (MLX argmax).
#include <metal_stdlib>
using namespace metal;

// Order-preserving key: NaN (0x10000) > +inf (0xff80) > +0/-0 (0x8000) > -inf (0x007f) > empty (0).
inline uint tf_bf16_argmax_key(ushort raw) {
  const uint mag = raw & 0x7fffu;
  if (mag > 0x7f80u) return 0x10000u;
  if (mag == 0u) return 0x8000u;
  return (raw & 0x8000u) != 0u ? (~uint(raw) & 0xffffu) : (uint(raw) | 0x8000u);
}

// Kernel NAME: logits [vocab] bf16 to its argmax in ids[0], one threadgroup of 1024.
#define TF_BF16_ARGMAX(NAME)                                                                                       \
  [[kernel]] void NAME(const device bfloat* logits [[buffer(0)]], device uint* ids [[buffer(1)]],                  \
      constant uint& vocab [[buffer(2)]], uint t [[thread_position_in_threadgroup]],                               \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                       \
    threadgroup uint keys[32];                                                                                     \
    threadgroup uint idxs[32];                                                                                     \
    const device ushort* raw = (const device ushort*)logits;                                                       \
    uint best_key = 0u;                                                                                            \
    uint at = 0xffffffffu;                                                                                         \
    const ulong addr = ulong(raw);                                                                                 \
    const uint align_rem = uint(((8u - (addr & 7u)) & 7u) >> 1);                                                   \
    const uint vbegin = min(align_rem, vocab);                                                                     \
    const uint vend = vbegin + ((vocab - vbegin) & ~3u);                                                           \
    if (t < vbegin) {                                                                                              \
      const uint k = tf_bf16_argmax_key(raw[t]);                                                                   \
      if (k > best_key) { best_key = k; at = t; }                                                                  \
    }                                                                                                              \
    const device ushort4* vptr = (const device ushort4*)(raw + vbegin);                                            \
    const uint vcount = (vend - vbegin) >> 2;                                                                      \
    for (uint vi = t; vi < vcount; vi += 1024u) {                                                                  \
      const ushort4 v = vptr[vi];                                                                                  \
      const uint k0 = tf_bf16_argmax_key(v.x);                                                                     \
      const uint k1 = tf_bf16_argmax_key(v.y);                                                                     \
      const uint k2 = tf_bf16_argmax_key(v.z);                                                                     \
      const uint k3 = tf_bf16_argmax_key(v.w);                                                                     \
      if (max(max(k0, k1), max(k2, k3)) <= best_key) continue;                                                     \
      const uint base = vbegin + (vi << 2);                                                                        \
      if (k0 > best_key) { best_key = k0; at = base; }                                                             \
      if (k1 > best_key) { best_key = k1; at = base + 1u; }                                                        \
      if (k2 > best_key) { best_key = k2; at = base + 2u; }                                                        \
      if (k3 > best_key) { best_key = k3; at = base + 3u; }                                                        \
      if (best_key == 0x10000u) break;                                                                             \
    }                                                                                                              \
    if (vend + t < vocab) {                                                                                        \
      const uint k = tf_bf16_argmax_key(raw[vend + t]);                                                            \
      if (k > best_key) { best_key = k; at = vend + t; }                                                           \
    }                                                                                                              \
    const uint sk = simd_max(best_key);                                                                            \
    const uint si = simd_min(best_key == sk ? at : 0xffffffffu);                                                   \
    if (lane == 0u) { keys[sg] = sk; idxs[sg] = si; }                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                               \
    if (sg != 0u) return;                                                                                          \
    const uint lk = keys[lane];                                                                                    \
    const uint li = idxs[lane];                                                                                    \
    const uint gk = simd_max(lk);                                                                                  \
    const uint gi = simd_min(lk == gk ? li : 0xffffffffu);                                                         \
    if (lane == 0u) ids[0] = gi;                                                                                   \
  }
