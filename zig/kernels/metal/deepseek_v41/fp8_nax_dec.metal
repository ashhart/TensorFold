// DeepSeek V4.1 lean 4-SG 1-row FP8 GEMV on M5+ Metal 4 (exact E4M3 x E8M0 -> fp32/bf16).
#include <metal_stdlib>
using namespace metal;

#if __METAL_VERSION__ >= 400
struct TfDsv41Fp8NaxDecArgs {
  uint K, N, R;
  long xs, ws, ss, ys;
};

inline float fp8d_e4m3(uint code) {
  const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
  const float s = (code & 0x80u) ? -v : v;
  return (code & 0x7Fu) == 0x7Fu ? NAN : s;
}

inline float fp8d_e8m0(uint code) {
  if (code == 255u) return NAN;
  return as_type<float>(code == 0u ? 0x00400000u : code << 23);
}

inline half2 fp8d_h2(uint word) {
  return as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8));
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_fp8_fast1(
    const device uchar* X0 [[buffer(0)]], const device uchar* W0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]], device uchar* Y0 [[buffer(3)]],
    constant TfDsv41Fp8NaxDecArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const device uint4* X = (const device uint4*)(X0 + long(tg.y) * a.xs);
  const device uint4* W = (const device uint4*)(W0 + long(tg.y) * a.ws);
  const device uchar* S = S0 + long(tg.y) * a.ss;
  device T* Y = (device T*)(Y0 + long(tg.y) * a.ys);

  const uint n = tg.x * 4u + sg;
  if (n >= a.N) return;
  const uint groups = a.K >> 5u;
  const device uint4* Wn = W + ulong(n) * (a.K >> 4u);
  const device uchar* Sn = S + ulong(n >> 5u) * groups;

  float acc = 0.0f;
  for (uint g = lane; g < groups; g += 32u) {
    const uint4 w0 = Wn[2u * g];
    const uint4 w1 = Wn[2u * g + 1u];
    const uint sc = Sn[g];
    const uint4 m0 = (w0 & 0x7F7F7F7Fu) + 0x01010101u;
    const uint4 m1 = (w1 & 0x7F7F7F7Fu) + 0x01010101u;
    const uint4 x0 = X[4u * g];
    const uint4 x1 = X[4u * g + 1u];
    const uint4 x2 = X[4u * g + 2u];
    const uint4 x3 = X[4u * g + 3u];
    float p = 0.0f;
    if (sc <= 246u && !any(((m0 | m1) & 0x80808080u) != 0u)) {
      const float x256 = fp8d_e8m0(sc) * 256.0f;
      const uint4 ws[2] = {w0, w1};
      const uint4 xs[4] = {x0, x1, x2, x3};
      _Pragma("clang loop unroll(full)") for (uint h = 0u; h < 2u; ++h) {
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
          const half2 a2 = fp8d_h2(ws[h][j]), b2 = fp8d_h2(ws[h][j] >> 8u);
          const uint xw0 = xs[2u * h + (j >> 1u)][(j & 1u) * 2u];
          const uint xw1 = xs[2u * h + (j >> 1u)][(j & 1u) * 2u + 1u];
          const float2 xf0 = float2(as_type<bfloat2>(xw0));
          const float2 xf1 = float2(as_type<bfloat2>(xw1));
          p = fma(xf0.x, float(a2.x), p);
          p = fma(xf0.y, float(b2.x), p);
          p = fma(xf1.x, float(a2.y), p);
          p = fma(xf1.y, float(b2.y), p);
        }
      }
      acc = fma(p, x256, acc);
    } else {
      const float scale = fp8d_e8m0(sc);
      const uint4 ws[2] = {w0, w1};
      const uint4 xs[4] = {x0, x1, x2, x3};
      for (uint h = 0u; h < 2u; ++h) {
        for (uint j = 0u; j < 4u; ++j) {
          const uint xw0 = xs[2u * h + (j >> 1u)][(j & 1u) * 2u];
          const uint xw1 = xs[2u * h + (j >> 1u)][(j & 1u) * 2u + 1u];
          const float xv[4] = {
              float(as_type<bfloat>(ushort(xw0 & 0xFFFFu))), float(as_type<bfloat>(ushort(xw0 >> 16u))),
              float(as_type<bfloat>(ushort(xw1 & 0xFFFFu))), float(as_type<bfloat>(ushort(xw1 >> 16u)))};
          for (uint b = 0u; b < 4u; ++b)
            acc = fma(xv[b], fp8d_e4m3((ws[h][j] >> (8u * b)) & 0xFFu) * scale, acc);
        }
      }
    }
  }
  acc = simd_sum(acc);
  if (lane == 0u) Y[n] = T(acc);
}

template [[host_name("tf_dsv41_fp8_fast1_f32")]] [[kernel]] decltype(tf_dsv41_fp8_fast1<float>) tf_dsv41_fp8_fast1<float>;
template [[host_name("tf_dsv41_fp8_fast1_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_fast1<bfloat>) tf_dsv41_fp8_fast1<bfloat>;
#endif
