// Row argmax of bf16 logits in two passes, the index MLX 0.32.3's argmax_bfloat16 gives: first NaN, else lowest max.
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;
// tf:header

// Canonical integer order of a bf16 logit: NaN above +inf, both zeros 0x8000, every finite word above 0.
inline uint tf_argmax_bf16_key(uint u) {
  return (u & 0x7fffu) > 0x7f80u ? 0x10000u : ((u & 0x8000u) ? (0x10000u - u) : (u ^ 0x8000u));
}

// The bf16 word a key names: 0x10000 is a NaN, the rest is the key's own word back again.
inline uint tf_argmax_bf16_word(uint k) {
  return k == 0x10000u ? 0x7fc0u : (k > 0x8000u ? (k ^ 0x8000u) : (0x10000u - k));
}

// Whether (cv, ci) wins over (bv, bi): a NaN key beats numbers, then the larger key, then the lower index.
inline bool tf_beats(uint cv, uint ci, uint bv, uint bi) {
  return cv > bv || (cv == bv && ci < bi);
}

inline void tf_keep(thread uint& bv, thread uint& bi, uint cv, uint ci) {
  if (tf_beats(cv, ci, bv, bi)) {
    bv = cv;
    bi = ci;
  }
}

// tf:kernel tf_argmax_part_bf16 inputs=X,P outputs=PV,PI
[[kernel]] void tf_argmax_part_bf16(
  const device bfloat16_t* X [[buffer(0)]],
  const constant int32_t* P [[buffer(1)]],
  device float* PV [[buffer(2)]],
  device uint32_t* PI [[buffer(3)]],
  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
  uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
  uint3 threadgroups_per_grid [[threadgroups_per_grid]],
  uint3 threads_per_threadgroup [[threads_per_threadgroup]]) {
  threadgroup uint tv[32];
  threadgroup uint ti[32];
  const int width = P[0], span = P[1];      // threadgroup s owns [s span, (s + 1) span), 8 a thread in index order
  const uint t = thread_position_in_threadgroup.x, threads = threads_per_threadgroup.x;
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint split = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
  const int lo = int(split) * span, hi = min(width, lo + span);
  const device uint* r = reinterpret_cast<const device uint*>(X + long(row) * width);
  uint bv = 0u;
  uint bi = 0;
  for (int base = lo + int(t) * 8; base < hi; base += int(threads) * 8) {
    if (base + 8 <= hi) {
      const uint4 w = *(const device uint4*)(r + base / 2);
      const uint words[4] = {w.x, w.y, w.z, w.w};
      for (int j = 0; j < 8; ++j) {
        const uint key = tf_argmax_bf16_key((j % 2) ? (words[j / 2] >> 16) : (words[j / 2] & 0xffffu));
        if (key > bv) {
          bv = key;
          bi = uint(base + j);
        }
      }
    } else {
      for (int j = 0; base + j < hi; ++j)
        tf_keep(bv, bi, tf_argmax_bf16_key((r[(base + j) / 2] >> (((base + j) % 2) * 16)) & 0xffffu), uint(base + j));
    }
  }
  for (ushort off = 16; off > 0; off /= 2) tf_keep(bv, bi, simd_shuffle_down(bv, off), simd_shuffle_down(bi, off));
  if (lane == 0) {
    tv[sg] = bv;
    ti[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  bv = 0u;
  bi = 0;
  if (lane < (threads + 31) / 32) {
    bv = tv[lane];
    bi = ti[lane];
  }
  for (ushort off = 16; off > 0; off /= 2) tf_keep(bv, bi, simd_shuffle_down(bv, off), simd_shuffle_down(bi, off));
  if (lane == 0) {
    // The partial carries the winner's own fp32 value back, so a NaN partial stays NaN to the merge.
    PV[row * threadgroups_per_grid.x + split] = as_type<float>(tf_argmax_bf16_word(bv) << 16);
    PI[row * threadgroups_per_grid.x + split] = bi;
  }
}

// tf:kernel tf_argmax_merge inputs=PV,PI,P outputs=IDX
[[kernel]] void tf_argmax_merge(
  const device float* PV [[buffer(0)]],
  const device uint32_t* PI [[buffer(1)]],
  const constant int32_t* P [[buffer(2)]],
  device uint32_t* IDX [[buffer(3)]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  const int spans = P[0];
  const uint lane = thread_index_in_simdgroup, row = threadgroup_position_in_grid.y;
  uint bv = 0u;
  uint bi = 0;
  // Each partial's fp32 value is a bf16 widened, so its top halfword is the word to key again.
  for (int s = int(lane); s < spans; s += 32)
    tf_keep(bv, bi, tf_argmax_bf16_key(as_type<uint>(PV[row * spans + s]) >> 16), PI[row * spans + s]);
  for (ushort off = 16; off > 0; off /= 2) tf_keep(bv, bi, simd_shuffle_down(bv, off), simd_shuffle_down(bi, off));
  if (lane == 0) IDX[row] = bi;
}
