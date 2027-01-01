// FITQ 2.0 experts over prompts: the mul1 prompt kernels at 2 and 2.5 bits, and the rotation that feeds them.
#pragma once

// tf_exl3_prompt_rotate with each block's inputs left where FITQ's fragments take them (store_steps).
extern "C" __global__ void tf_exl3_prompt_rotate_fitq(const __nv_bfloat16* x, int x_stride,
        const half* __restrict__ suh, half* __restrict__ out, int K) {
    qmm_frag::grid_launch();
    const int row = blockIdx.x, blk = blockIdx.y, lane = threadIdx.x;
    const half* sh = suh + blk * 128 + 4 * lane;
    float sv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) sv[j] = __half2float(__ldg(sh + j));
    qmm_frag::grid_wait();
    const __nv_bfloat16* xr = x + (size_t)row * x_stride + blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * sv[j];
    fwht128(v, lane);
    store_steps(out + (size_t)row * K + blk * 128, lane, v);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_fitq(const half* Xg,
        const half* Xu, const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu,
        const int* items, const int* counts, const int* members,
        const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip, const int* held_g,
        const int* held_u) {
    prompt_gu_exact<tf_exl3::FITQ + 4, CB_MUL1>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N,
                                                xdiv, limit, act_mode, skip, held_g, held_u);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_fitq(const half* Xd,
        const uint64_t* __restrict__ Td, const int* items, const int* counts,
        const int* members, const half* __restrict__ svh_d, float* __restrict__ y, int K, int D,
        int skip, const int* held) {
    tdown_exact<tf_exl3::FITQ + 5, CB_MUL1>(Xd, Td, items, counts, members, svh_d, y, K, D, skip, held);
}
