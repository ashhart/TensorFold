// The Neural Engine's prompt-column share: s.x rows into the fp16 input plane, and the activated slice merge.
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

// s.act[r][i]: columns [0, C) from the ANE's fp16 output plane [C][128], columns [C, I) as silu(gate)*up
// from the GPU's packed [rows][I-C] gate/up slices.
[[kernel]] void qwen35_ane_merge(const device float16_t* PLANES [[buffer(0)]], const device bfloat16_t* GATE [[buffer(1)]], const device bfloat16_t* UP [[buffer(2)]], device bfloat16_t* ACT [[buffer(3)]], constant int& C [[buffer(4)]], constant int& I [[buffer(5)]], uint2 pos [[thread_position_in_grid]]) {
  const uint i = pos.x, m = pos.y;
  const uint n = uint(I), c = uint(C);
  if (i >= n) return;
  if (i < c) {
    ACT[m * n + i] = bfloat16_t(float(PLANES[i * 128 + m]));
  } else {
    const uint j = i - c, w = n - c;
    const float g = float(GATE[m * w + j]);
    ACT[m * n + i] = bfloat16_t(g / (1.0f + metal::exp(-g)) * float(UP[m * w + j]));
  }
}
