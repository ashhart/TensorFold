#pragma once
#include <stdint.h>

// Gate 3: affine4_pack.cu's tf_transpose_part16 with every destination row shifted by one.
extern "C" __global__ void tf_ctl_transpose_part16_shifted_row(const uint16_t* __restrict__ x, int n, int kg, int npad, int row0,
                                                               uint16_t* __restrict__ out) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<long long>(kg) * n) return;
  const int g = static_cast<int>(idx / n), row = static_cast<int>(idx % n);
  out[static_cast<long long>(g) * npad + row0 + row + 1] = x[static_cast<long long>(row) * kg + g];
}
