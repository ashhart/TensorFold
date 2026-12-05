// The Neural Engine's prompt-column share of the shared expert: x rows into an fp16 input plane, then the activated slice merge.
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;
typedef half float16_t;

// x bf16 rows [base, bound) of [rows][H] into this slice's fp16 plane [H][128]; rows past `bound` are zero.
[[kernel]] void fnext_ane_pack(const device bfloat16_t* X [[buffer(0)]], device float16_t* Y [[buffer(1)]], constant int& base [[buffer(2)]], constant int& bound [[buffer(3)]], constant uint& H [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
  const uint m = pos.x, k = pos.y;
  const int r = base + int(m);
  Y[k * 128 + m] = (k < H && r < bound) ? float16_t(float(X[size_t(r) * H + k])) : float16_t(0.0h);
}

// act[base+m][i] = silu(gate)*up in fp32 (ANE columns bf16-rounded to match the GPU grid) for i in [0,C), from this slice's [2C][128] gate/up plane.
[[kernel]] void fnext_ane_merge(const device float16_t* PLANES [[buffer(0)]], device bfloat16_t* ACT [[buffer(1)]], constant int& C [[buffer(2)]], constant int& base [[buffer(3)]], constant int& bound [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
  const uint i = pos.x, m = pos.y;
  const int r = base + int(m);
  if (i >= uint(C) || r >= bound) return;
  const float g = float(bfloat16_t(PLANES[i * 128 + m]));
  const float u = float(bfloat16_t(PLANES[(uint(C) + i) * 128 + m]));
  // pf_act's rounding: silu stores bf16 before the fp32 up product stores bf16.
  ACT[size_t(r) * 640 + i] = bfloat16_t(float(bfloat16_t(g / (1.0f + metal::exp(-g)))) * u);
}
