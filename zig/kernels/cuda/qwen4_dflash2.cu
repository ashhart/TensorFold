// Qwen4's DFlash2 draft (ours): two-lag conv, RoPE, head-major gather; dflash2_host_kernels.zig is the reference.
#include <stdint.h>
#define Q4D2 __device__ __forceinline__

Q4D2 float q4d2_f(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }
// round to nearest even; a NaN stays a quiet NaN
Q4D2 uint16_t q4d2_b(float x) {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct Q4d2Conv { uint32_t rows, width, group, block, branch, residual; };
struct Q4d2Rope { uint32_t rows, heads, dim; };
struct Q4d2Heads { uint32_t n, heads, dim, cap; uint64_t begin; };

// y = conv(x) (+ residual): lag 0, then lag 1 (none on a block's first row); base then dynamic tap, each sum rounded.
extern "C" __global__ void tf_q4d2_conv(const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn,
                                        const uint16_t* __restrict__ base, const uint16_t* __restrict__ res, Q4d2Conv a,
                                        uint16_t* __restrict__ y) {
  const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (ch >= a.width || r >= a.rows) return;
  const uint32_t groups = a.width / a.group, g = ch / a.group;
  float total = 0.f;
  for (uint32_t lag = 0; lag < 2; ++lag) {
    const float xv = (lag == 1 && r % a.block == 0) ? 0.f : q4d2_f(x[(size_t)(r - lag) * a.width + ch]);
    const float b = q4d2_f(base[(size_t)(a.branch * 2 + lag) * a.width + ch]);
    const float d = q4d2_f(dyn[(size_t)r * 4 * groups + (a.branch * 2 + lag) * groups + g]);
    total = q4d2_f(q4d2_b(total + q4d2_f(q4d2_b(b * xv))));
    total = q4d2_f(q4d2_b(total + q4d2_f(q4d2_b(d * xv))));
  }
  y[(size_t)r * a.width + ch] = q4d2_b(a.residual ? q4d2_f(res[(size_t)r * a.width + ch]) + total : total);
}

// Each head reads the host's per-call table: inverse[dim/2], then interleaved cosine/sine per row and pair.
extern "C" __global__ void tf_q4d2_rope(const uint16_t* __restrict__ x, const int32_t* __restrict__ pos,
                                        const float* __restrict__ table, Q4d2Rope a, uint16_t* __restrict__ y) {
  const uint32_t r = blockIdx.x, h = blockIdx.y, half = a.dim / 2;
  if (r >= a.rows || h >= a.heads) return;
  const size_t at = ((size_t)r * a.heads + h) * a.dim;
  for (uint32_t i = threadIdx.x; i < half; i += blockDim.x) {
    const size_t trig = half + 2 * ((size_t)r * half + i);
    const float c = table[trig], s = table[trig + 1];
    const float lo = q4d2_f(x[at + i]), hi = q4d2_f(x[at + half + i]);
    y[at + i] = q4d2_b(lo * c - hi * s);
    y[at + half + i] = q4d2_b(hi * c + lo * s);
  }
}

// Rows begin .. begin + n of a row-major ring of `cap` rows ([cap, heads * dim]) into [heads, n, dim].
extern "C" __global__ void tf_q4d2_heads(const uint16_t* __restrict__ src, Q4d2Heads a, uint16_t* __restrict__ dst) {
  const uint32_t i = blockIdx.x, h = blockIdx.y;
  if (i >= a.n || h >= a.heads) return;
  const uint64_t row = (a.begin + i) % a.cap;
  for (uint32_t d = threadIdx.x; d < a.dim; d += blockDim.x)
    dst[((size_t)h * a.n + i) * a.dim + d] = src[((size_t)row * a.heads + h) * a.dim + d];
}
