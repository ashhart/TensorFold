// The Neural Engine's prompt-row share: s.x row slices into fp16 planes and back.
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;
typedef half float16_t;

// s.x bf16 rows [base, bound) of [rows][H] into this slice's fp16 plane [H][128]; rows past `bound` are zero.
[[kernel]] void qwen35_ane_pack(const device bfloat16_t* X [[buffer(0)]], device float16_t* Y [[buffer(1)]], constant int& base [[buffer(2)]], constant int& bound [[buffer(3)]], constant uint& H [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
  const uint m = pos.x, k = pos.y;
  const int r = base + int(m);
  Y[k * 128 + m] = (k < H && r < bound) ? float16_t(float(X[r * H + k])) : float16_t(0.0h);
}

// The slice's fp16 output plane [H][128] into s.r bf16 rows [base, bound).
[[kernel]] void qwen35_ane_merge(const device float16_t* PLANES [[buffer(0)]], device bfloat16_t* Y [[buffer(1)]], constant int& base [[buffer(2)]], constant int& bound [[buffer(3)]], constant uint& H [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
  const uint o = pos.x, m = pos.y;
  const int r = base + int(m);
  if (o < H && r < bound) Y[r * H + o] = bfloat16_t(float(PLANES[o * 128 + m]));
}
