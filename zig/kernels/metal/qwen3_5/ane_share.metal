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

// s.act[r][i] = silu(gate)*up: columns [0, C) read the ANE's raw gate/up fp16 plane [2C][128] (gate in
// rows [0, C), up in [C, 2C)), columns [C, I) the GPU's packed [rows][I-C] slices. The product always
// runs in fp32 here so no fp16 overflow can reach s.act.
[[kernel]] void qwen35_ane_merge(const device float16_t* PLANES [[buffer(0)]], const device bfloat16_t* GATE [[buffer(1)]], const device bfloat16_t* UP [[buffer(2)]], device bfloat16_t* ACT [[buffer(3)]], constant int& C [[buffer(4)]], constant int& I [[buffer(5)]], uint2 pos [[thread_position_in_grid]]) {
  const uint i = pos.x, m = pos.y;
  const uint n = uint(I), c = uint(C);
  if (i >= n) return;
  float g, u;
  if (i < c) {
    g = float(PLANES[i * 128 + m]);
    u = float(PLANES[(c + i) * 128 + m]);
  } else {
    const uint j = i - c, w = n - c;
    g = float(GATE[m * w + j]);
    u = float(UP[m * w + j]);
  }
  ACT[m * n + i] = bfloat16_t(g / (1.0f + metal::exp(-g)) * u);
}
