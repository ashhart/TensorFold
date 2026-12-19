// In-place FP32 grammar bitmask application for NemoChonk logits (LSB-first u32 bitset).
#include <metal_stdlib>
using namespace metal;

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_grammar_mask_f32(
    device float* logits [[buffer(0)]],
    device const uint* bits [[buffer(1)]],
    constant uint4& dims [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint w = tg.x * 256u + tid;
  const uint r = tg.y;
  if (w >= dims.y || r >= dims.z) return;
  const uint allowed = bits[ulong(r) * dims.y + w];
  if (allowed == 0xFFFFFFFFu) return;
  device float* row = logits + ulong(r) * dims.x;
  for (uint b = 0u; b < 32u; ++b) {
    const uint t = w * 32u + b;
    if (t < dims.x && ((allowed >> b) & 1u) == 0u) row[t] = -INFINITY;
  }
}
