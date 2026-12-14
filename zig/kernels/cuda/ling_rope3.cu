// Ling-3.2's MRoPE on the MLA's 64 roped columns (GPT-J pairs): each pair turns at its row's time, height or width.
#include <cuda_bf16.h>
#include <stdint.h>

extern "C" __global__ void __launch_bounds__(32)
    tf_ling_rope3(const __nv_bfloat16* x, int64_t xs, int64_t xh, __nv_bfloat16* out, int64_t os, int64_t oh,
                  const int* pos, int64_t n, int hw, const float* inv_freq, float scale) {
  const int64_t r = blockIdx.x, h = blockIdx.y;
  const int i = threadIdx.x;
  const int axis = i < hw ? 1 + (i & 1) : 0;  // pos rows: time, height, width, each n long
  const __nv_bfloat16* src = x + r * xs + h * xh + 2 * i;
  const float x0 = __bfloat162float(src[0]), x1 = __bfloat162float(src[1]);
  float s, c;
  sincosf(__fmul_rn(inv_freq[i], (float)(int64_t)pos[axis * n + r]), &s, &c);
  s = __fmul_rn(s, scale);
  c = __fmul_rn(c, scale);
  __nv_bfloat16* dst = out + r * os + h * oh + 2 * i;
  dst[0] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s)));
  dst[1] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s)));
}
