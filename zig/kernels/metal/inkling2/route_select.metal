#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

struct InkRouteArgs { uint rows; };

// One SIMD group per row, four experts per lane in ascending ID order.
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_inkling2_route_select_simd(
    const device float* scores [[buffer(0)]], const device float* bias [[buffer(1)]], device uint* ids [[buffer(2)]],
    device float* weights [[buffer(3)]], constant InkRouteArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x;
  if (row >= a.rows) return;
  const device float* s = scores + size_t(row) * 128;
  float4 key;
  for (uint k = 0; k < 4; ++k) {
    const uint e = lane + 32 * k;
    key[k] = s[e] + bias[e];
  }
  uint picked[8];
  if (simd_any(any(isnan(key)))) {
    // A NaN wins only when it is first among the remaining experts in the serial scan.
    if (lane != 0) return;
    bool used[128] = {};
    for (uint j = 0; j < 8; ++j) {
      uint best = 128;
      for (uint e = 0; e < 128; ++e) if (!used[e]) {
        if (best == 128 || s[e] + bias[e] > s[best] + bias[best]) best = e;
      }
      used[best] = true;
      picked[j] = best;
    }
  } else {
    uint live = 15;
    for (uint j = 0; j < 8; ++j) {
      // An exhausted lane loses even to a live -infinity.
      float value = -INFINITY;
      uint best = 128;
      for (uint k = 0; k < 4; ++k) {
        if ((live & (1u << k)) && (best == 128 || key[k] > value)) {
          value = key[k];
          best = lane + 32 * k;
        }
      }
      const float maximum = simd_max(value);
      const uint winner = simd_min(value == maximum ? best : 128u);
      if (lane == winner % 32) live &= ~(1u << (winner / 32));
      picked[j] = winner;
    }
    if (lane != 0) return;
  }
  // Combining, including the denominator, is in ascending expert index.
  for (uint j = 1; j < 8; ++j) {
    const uint id = picked[j];
    uint k = j;
    while (k > 0 && picked[k - 1] > id) { picked[k] = picked[k - 1]; --k; }
    picked[k] = id;
  }
  float chosen[8];
  for (uint j = 0; j < 8; ++j) chosen[j] = s[picked[j]];
  float den = 1e-20f;
  for (uint j = 0; j < 8; ++j) den += chosen[j];
  for (uint j = 0; j < 8; ++j) {
    ids[row * 8 + j] = picked[j];
    weights[row * 8 + j] = precise::divide(chosen[j], den) * 8.0f;
  }
}
