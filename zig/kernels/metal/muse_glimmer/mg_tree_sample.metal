// Stride-aware 0-ULP FP32 grammar bitmask and lowest-index argmax kernels for Muse Glimmer 1.5.
#include "mg_common.h"

struct TreeGrammarMaskArgs {
  uint vocab;
  uint stride;
  uint words;
  uint rows;
};

[[kernel, max_total_threads_per_threadgroup(256)]] void mg_tree_grammar_mask_f32(
    device float* logits [[buffer(0)]],
    device const uint* bits [[buffer(1)]],
    constant TreeGrammarMaskArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint w = tg.x * 256u + tid;
  const uint r = tg.y;
  if (w >= a.words || r >= a.rows) return;
  const uint allowed = bits[ulong(r) * a.words + w];
  if (allowed == 0xFFFFFFFFu) return;
  device float* row = logits + ulong(r) * a.stride;
  for (uint b = 0u; b < 32u; ++b) {
    const uint t = w * 32u + b;
    if (t < a.vocab && ((allowed >> b) & 1u) == 0u) row[t] = -INFINITY;
  }
}

[[kernel, max_total_threads_per_threadgroup(1024)]] void mg_tree_argmax_f32(
    device const float* logits [[buffer(0)]],
    device uint* tokens [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tpos [[thread_position_in_threadgroup]],
    uint3 gpos [[threadgroup_position_in_grid]]) {
  threadgroup float fsh[32];
  threadgroup uint ush[32];
  const uint row = gpos.x;
  const uint t = tpos.x;
  const uint V = dims.x;
  const uint stride = dims.y;
  device const float* L = logits + ulong(row) * stride;

  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  for (uint i = t; i < V; i += 1024u) {
    const float v = L[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_xor(bv, off);
    const uint oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0u) {
    fsh[sg] = bv;
    ush[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint g = 0u; g < 32u; ++g) {
      const float gv = fsh[g];
      const uint gi = ush[g];
      if (gv > bv || (gv == bv && gi < bi)) {
        bv = gv;
        bi = gi;
      }
    }
    tokens[row] = (bi == 0xFFFFFFFFu || bv == -INFINITY) ? 0u : bi;
  }
}
