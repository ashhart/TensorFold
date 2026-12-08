// Inkling 2 decode row dots under 1 MiB of weights (ops.rowdot): included by ops.cu after tf_ink2_rowdot.
#pragma once

// tf_ink2_rowdot's sums, x row and 2 weight rows staged by one cp.async group (C % 8 == 0, 16-byte bases)
extern "C" __global__ void __launch_bounds__(64) tf_ink2_rowdot_small(const uint16_t* __restrict__ x,
                                                                     const uint16_t* __restrict__ W,
                                                                     void* __restrict__ out, int J, int C, int out_bf16,
                                                                     int act) {
    extern __shared__ __align__(16) uint16_t rows_sm[];  // x row, then the block's weight rows: 3 C bf16
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, j = blockIdx.y * 2 + warp;
    const size_t row = blockIdx.x;
    uint16_t* ws = rows_sm + C * (1 + warp);
    for (int i = threadIdx.x; i < C / 8; i += 64) tf_common::cp16(rows_sm + 8 * i, x + row * C + 8 * i);
    if (j < J)
        for (int i = lane; i < C / 8; i += 32) tf_common::cp16(ws + 8 * i, W + static_cast<size_t>(j) * C + 8 * i);
    tf_common::cp_commit();
    tf_common::cp_wait<0>();
    __syncthreads();
    if (j >= J) return;
    float s = 0.0f;  // tf_ink2_rowdot's sum and epilogue, on the staged rows
    for (int c = lane; c < C; c += 32) s += bf(rows_sm[c]) * bf(ws[c]);
    s = warpSum(s);
    if (lane != 0) return;
    if (act == 1) s = 1.0f / (1.0f + expf(-s));
    if (out_bf16)
        static_cast<uint16_t*>(out)[row * J + j] = tobf(s);
    else
        static_cast<float*>(out)[row * J + j] = s;
}
