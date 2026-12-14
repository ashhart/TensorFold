// Gate 3: dense_rows.cu's column-batched tiles with the warp tree reversed; byte baselines must go red.

#include "dense_rows.cu"

#define TF_CTL_DENSE_ROWS_C(RT, COLS)                                                                                \
    extern "C" __global__ void __launch_bounds__(tf_dense::WARPS * 32) tf_ctl_dense_rows_c##COLS##_##RT(           \
        const __nv_bfloat16* x, long long x_stride, const __nv_bfloat16* w, float* out, long long out_stride,       \
        int rows, int n, int k) {                                                                                    \
        tf_dense::tile_c<RT, COLS, false, true>(x, x_stride, w, out, out_stride, rows, n, k);                        \
    }

#define TF_CTL_DENSE_ROWS_SCALED_C(RT, COLS)                                                                         \
    extern "C" __global__ void __launch_bounds__(tf_dense::WARPS * 32) tf_ctl_dense_rows_scaled_c##COLS##_##RT(    \
        const __nv_bfloat16* x, long long x_stride, const __nv_bfloat16* w, const float* scale, float* out,        \
        long long out_stride, int rows, int n, int k) {                                                              \
        tf_dense::tile_c<RT, COLS, true, true>(x, x_stride, w, out, out_stride, rows, n, k, scale);                  \
    }

TF_CTL_DENSE_ROWS_C(1, 4)
TF_CTL_DENSE_ROWS_C(4, 4)
TF_CTL_DENSE_ROWS_C(16, 4)
TF_CTL_DENSE_ROWS_C(32, 2)
TF_CTL_DENSE_ROWS_SCALED_C(1, 4)
TF_CTL_DENSE_ROWS_SCALED_C(4, 4)
TF_CTL_DENSE_ROWS_SCALED_C(16, 4)
TF_CTL_DENSE_ROWS_SCALED_C(32, 2)
