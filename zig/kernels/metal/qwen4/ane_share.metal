// The Neural Engine's prompt-column share: x rows into the fp16 input plane, and the activated slice merge.
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;
typedef half float16_t;

// x bf16 rows [base, bound) of [rows][H] into this slice's fp16 plane [H][128]; rows past `bound` are zero.
[[kernel]] void qwen4_ane_pack(const device bfloat16_t* X [[buffer(0)]], device float16_t* Y [[buffer(1)]], constant int& base [[buffer(2)]], constant int& bound [[buffer(3)]], constant uint& H [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
  const uint m = pos.x, k = pos.y;
  const int r = base + int(m);
  Y[k * 128 + m] = (k < H && r < bound) ? float16_t(float(X[r * H + k])) : float16_t(0.0h);
}

// act[r][i] = silu(gate)*up in fp32: [0,C) from the ANE's [2C][128] gate/up plane, [C,I) the GPU's packed slices.
[[kernel]] void qwen4_ane_merge(const device float16_t* PLANES [[buffer(0)]], const device bfloat16_t* GATE [[buffer(1)]], const device bfloat16_t* UP [[buffer(2)]], device bfloat16_t* ACT [[buffer(3)]], constant int& C [[buffer(4)]], constant int& I [[buffer(5)]], uint2 pos [[thread_position_in_grid]]) {
  const uint i = pos.x, m = pos.y;
  const uint n = uint(I), c = uint(C);
  if (i >= n) return;
  float g, u;
  if (i < c) {
    // The fp16 plane values round to bf16 first, like the default path's bf16 gate/up tensors.
    g = float(bfloat16_t(float(PLANES[i * 128 + m])));
    u = float(bfloat16_t(float(PLANES[(c + i) * 128 + m])));
  } else {
    const uint j = i - c, w = n - c;
    g = float(GATE[m * w + j]);
    u = float(UP[m * w + j]);
  }
  // qwen4_dense_act's rounding: pf_bsilu's stable form stores bf16, then the fp32 up product stores bf16.
  const float e = metal::exp(-metal::abs(g));
  ACT[m * n + i] = bfloat16_t(float(bfloat16_t((g < 0.0f ? g * e : g) / (1.0f + e))) * u);
}
