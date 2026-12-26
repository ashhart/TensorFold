// The greedy draw for decode glue: a bf16 logits row's argmax, NaN first, ties to the lower id (MLX argmax).
#include <metal_stdlib>
using namespace metal;

// Canonical integer order of a bf16 logit: NaN above +inf, both zeros at 0x8000, every finite key above 0.
inline uint tf_bf16_argmax_key(uint u) {
  return (u & 0x7fffu) > 0x7f80u ? 0x10000u : ((u & 0x8000u) ? (0x10000u - u) : (u ^ 0x8000u));
}

// The better of two (key, id) candidates: the larger key, then the lower id (a signed-zero tie keeps it).
inline bool tf_bf16_argmax_better(uint a, uint ia, uint b, uint ib) {
  return a > b || (a == b && ia < ib);
}

// Kernel NAME: logits [vocab] bf16 to its argmax in ids[0], one threadgroup of 1024.
#define TF_BF16_ARGMAX(NAME)                                                                                       \
  [[kernel]] void NAME(const device bfloat* logits [[buffer(0)]], device uint* ids [[buffer(1)]],                  \
      constant uint& vocab [[buffer(2)]], uint t [[thread_position_in_threadgroup]],                               \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                       \
    threadgroup uint vals[32];                                                                                     \
    threadgroup uint idxs[32];                                                                                     \
    uint best = 0u;                                                                                                \
    uint at = 0xffffffffu;                                                                                         \
    for (uint i = t; i < vocab; i += 1024) {                                                                       \
      const uint k = tf_bf16_argmax_key(uint(reinterpret_cast<const device ushort*>(logits)[i]));                 \
      if (tf_bf16_argmax_better(k, i, best, at)) { best = k; at = i; }                                             \
    }                                                                                                              \
    for (ushort d = 16; d > 0; d >>= 1) {                                                                          \
      const uint ov = simd_shuffle_xor(best, d);                                                                   \
      const uint oi = simd_shuffle_xor(at, d);                                                                     \
      if (tf_bf16_argmax_better(ov, oi, best, at)) { best = ov; at = oi; }                                         \
    }                                                                                                              \
    if (lane == 0) { vals[sg] = best; idxs[sg] = at; }                                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                               \
    if (sg != 0) return;                                                                                           \
    best = vals[lane];                                                                                             \
    at = idxs[lane];                                                                                               \
    for (ushort d = 16; d > 0; d >>= 1) {                                                                          \
      const uint ov = simd_shuffle_xor(best, d);                                                                   \
      const uint oi = simd_shuffle_xor(at, d);                                                                     \
      if (tf_bf16_argmax_better(ov, oi, best, at)) { best = ov; at = oi; }                                         \
    }                                                                                                              \
    if (lane == 0) ids[0] = at;                                                                                    \
  }
