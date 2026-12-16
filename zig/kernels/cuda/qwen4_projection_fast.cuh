// Exact-order projection helpers, assembled after the baseline projection.
template<int CONTROL>
__device__ __forceinline__ void tf_wo_c_bf16_k512_m1_n2_run(
    const unsigned short* x, const unsigned char* w, unsigned short* out, TfWeightOnly p, int repetition) {
    const int lane = int(threadIdx.x & 31u);
    const int sg = int(threadIdx.x >> 5);
    const int warps = int(blockDim.x >> 5);
    const int col0 = (int(blockIdx.x) * warps + sg) * 2;
    if (col0 >= p.n) return;
    const int col1 = col0 + 1;
    const bool has1 = col1 < p.n;
    const int safe_col1 = has1 ? col1 : col0;
    const int g = lane >> 2, t = lane & 3;
    const unsigned char* w_c0 = w + (TF_INDEX)col0 * (TF_INDEX)p.k * 2ull;
    const unsigned char* w_c1 = w + (TF_INDEX)safe_col1 * (TF_INDEX)p.k * 2ull;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_c0);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_c1);
    const int safe_end = (CONTROL == 3) ? (p.k - 1) : p.k;
    float total0 = 0.0f, total1 = 0.0f;
    int first = 0;
    for (; first + 512 <= safe_end; first += 512) {
        const int idx0 = (first >> 3) + g * 8 + t;
        const int idx1 = idx0 + 4;
        const uint4 x0 = xv[idx0];
        const uint4 x1 = xv[idx1];
        const uint4 w0_0 = wv0[idx0];
        const uint4 w1_0 = wv0[idx1];
        const uint4 w0_1 = wv1[idx0];
        const uint4 w1_1 = wv1[idx1];
        total0 = tf_wo_c_gather8_add<CONTROL>(total0, tf_wo_c_bf16_group4t<CONTROL>(x0, x1, w0_0, w1_0), lane);
        total1 = tf_wo_c_gather8_add<CONTROL>(total1, tf_wo_c_bf16_group4t<CONTROL>(x0, x1, w0_1, w1_1), lane);
    }
    const unsigned short* wu0 = reinterpret_cast<const unsigned short*>(w_c0);
    const unsigned short* wu1 = reinterpret_cast<const unsigned short*>(w_c1);
    for (; first + 64 <= safe_end; first += 64) {
        const float a0 = tf_wo_bf(x[first + lane]);
        const float a1 = tf_wo_bf(x[first + 32 + lane]);
        const float r0 = tf_wo_c_reduce32<CONTROL>(tf_wo_c_pair_fma<CONTROL>(a0, tf_wo_bf(wu0[first + lane]), a1, tf_wo_bf(wu0[first + 32 + lane])));
        const float r1 = tf_wo_c_reduce32<CONTROL>(tf_wo_c_pair_fma<CONTROL>(a0, tf_wo_bf(wu1[first + lane]), a1, tf_wo_bf(wu1[first + 32 + lane])));
        if (lane == 0) {
            total0 = tf_wo_c_add_group<CONTROL>(total0, r0);
            total1 = tf_wo_c_add_group<CONTROL>(total1, r1);
        }
    }
    for (; first < p.k; first += 64) {
        const float r0 = tf_wo_c_reduce32<CONTROL>(tf_wo_bf16_tail_lane(x, w_c0, p.k, first, lane, CONTROL));
        const float r1 = tf_wo_c_reduce32<CONTROL>(tf_wo_bf16_tail_lane(x, w_c1, p.k, first, lane, CONTROL));
        if (lane == 0) {
            total0 = tf_wo_c_add_group<CONTROL>(total0, r0);
            total1 = tf_wo_c_add_group<CONTROL>(total1, r1);
        }
    }
    if (lane == 0) {
        out[col0] = tf_wo_c_epilogue<CONTROL>(total0, repetition);
        if (has1) out[col1] = tf_wo_c_epilogue<CONTROL>(total1, repetition);
    }
}

template<int RM, int CONTROL>
__device__ __forceinline__ void tf_wo_c_bf16_k512_rows_run(
    const unsigned short* x, const unsigned char* w, unsigned short* out, TfWeightOnly p, int repetition) {
    const int lane = int(threadIdx.x & 31u);
    const int sg = int(threadIdx.x >> 5);
    const int warps = int(blockDim.x >> 5);
    const int col = int(blockIdx.x) * warps + sg;
    const int row0 = int(blockIdx.y) * RM;
    if (col >= p.n || row0 >= p.rows) return;
    const int g = lane >> 2, t = lane & 3;
    const unsigned char* w_col = w + (TF_INDEX)col * (TF_INDEX)p.k * 2ull;
    const uint4* wv = reinterpret_cast<const uint4*>(w_col);
    const uint4* xv_base = reinterpret_cast<const uint4*>(x);
    const TF_INDEX k_u4 = (TF_INDEX)(p.k >> 3);
    const int safe_end = (CONTROL == 3) ? (p.k - 1) : p.k;
    float total[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) total[r] = 0.0f;
    int first = 0;
    for (; first + 512 <= safe_end; first += 512) {
        const int idx0 = (first >> 3) + g * 8 + t;
        const int idx1 = idx0 + 4;
        const uint4 w0 = wv[idx0];
        const uint4 w1 = wv[idx1];
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
            const uint4* xv = xv_base + (TF_INDEX)rr * k_u4;
            total[r] = tf_wo_c_gather8_add<CONTROL>(total[r], tf_wo_c_bf16_group4t<CONTROL>(xv[idx0], xv[idx1], w0, w1), lane);
        }
    }
    const unsigned short* wu = reinterpret_cast<const unsigned short*>(w_col);
    for (; first + 64 <= safe_end; first += 64) {
        const float bw0 = tf_wo_bf(wu[first + lane]);
        const float bw1 = tf_wo_bf(wu[first + 32 + lane]);
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
            const unsigned short* xr = x + (TF_INDEX)rr * (TF_INDEX)p.k;
            const float res = tf_wo_c_reduce32<CONTROL>(tf_wo_c_pair_fma<CONTROL>(tf_wo_bf(xr[first + lane]), bw0, tf_wo_bf(xr[first + 32 + lane]), bw1));
            if (lane == 0) total[r] = tf_wo_c_add_group<CONTROL>(total[r], res);
        }
    }
    for (; first < p.k; first += 64) {
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
            const float res = tf_wo_c_reduce32<CONTROL>(tf_wo_bf16_tail_lane(x + (TF_INDEX)rr * (TF_INDEX)p.k, w_col, p.k, first, lane, CONTROL));
            if (lane == 0) total[r] = tf_wo_c_add_group<CONTROL>(total[r], res);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (row0 + r < p.rows) out[(TF_INDEX)(row0 + r) * (TF_INDEX)p.n + (TF_INDEX)col] = tf_wo_c_epilogue<CONTROL>(total[r], repetition);
        }
    }
}

template<int RM, int CONTROL>
__device__ __forceinline__ void tf_wo_c_bf16_k256_rows_run(
    const unsigned short* x, const unsigned char* w, unsigned short* out, TfWeightOnly p, int repetition) {
    const int lane = int(threadIdx.x & 31u);
    const int sg = int(threadIdx.x >> 5);
    const int warps = int(blockDim.x >> 5);
    const int base_col = (int(blockIdx.x) * warps + sg) * 2;
    const int row0 = int(blockIdx.y) * RM;
    if (base_col >= p.n || row0 >= p.rows) return;
    const int sub_col = lane >> 4;
    const int col = base_col + sub_col;
    const int safe_col = col < p.n ? col : (p.n - 1);
    const int g = (lane >> 2) & 3, t = lane & 3;
    const unsigned char* w_col = w + (TF_INDEX)safe_col * (TF_INDEX)p.k * 2ull;
    const uint4* wv = reinterpret_cast<const uint4*>(w_col);
    const uint4* xv_base = reinterpret_cast<const uint4*>(x);
    const TF_INDEX k_u4 = (TF_INDEX)(p.k >> 3);
    const int safe_end = (CONTROL == 3) ? (p.k - 1) : p.k;
    float total[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) total[r] = 0.0f;
    int first = 0;
    for (; first + 256 <= safe_end; first += 256) {
        const int idx0 = (first >> 3) + g * 8 + t;
        const int idx1 = idx0 + 4;
        const uint4 w0 = wv[idx0];
        const uint4 w1 = wv[idx1];
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
            const uint4* xv = xv_base + (TF_INDEX)rr * k_u4;
            total[r] = tf_wo_c_gather4_add<CONTROL>(total[r], tf_wo_c_bf16_group4t<CONTROL>(xv[idx0], xv[idx1], w0, w1), lane);
        }
    }
    const int s = lane & 15;
    for (; first < p.k; first += 64) {
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
            const unsigned short* xr = x + (TF_INDEX)rr * (TF_INDEX)p.k;
            const float p0 = tf_wo_bf16_tail_lane(xr, w_col, p.k, first, 2 * s, CONTROL);
            const float p1 = tf_wo_bf16_tail_lane(xr, w_col, p.k, first, 2 * s + 1, CONTROL);
            const float res = tf_wo_c_reduce16_pair<CONTROL>(p0, p1);
            if (s == 0) total[r] = tf_wo_c_add_group<CONTROL>(total[r], res);
        }
    }
    if (s == 0 && col < p.n) {
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (row0 + r < p.rows) out[(TF_INDEX)(row0 + r) * (TF_INDEX)p.n + (TF_INDEX)col] = tf_wo_c_epilogue<CONTROL>(total[r], repetition);
        }
    }
}

template<int FORMAT, int RM, int CONTROL>
__device__ __forceinline__ void tf_wo_c_spec_rows_run(
    const unsigned short* x, const unsigned char* w, const unsigned char* s, const unsigned char* b,
    unsigned short* out, TfWeightOnly p, int repetition) {
    const int lane = int(threadIdx.x & 31u);
    const int sg = int(threadIdx.x >> 5);
    const int warps = int(blockDim.x >> 5);
    const int col = int(blockIdx.x) * warps + sg;
    const int row0 = int(blockIdx.y) * RM;
    if (col >= p.n || row0 >= p.rows) return;
    float total[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) total[r] = 0.0f;
    const int step_g = (FORMAT == 1 || FORMAT == 2) ? p.group : 64;
    const int mlx_bits = (FORMAT == 1) ? 4 : 8;
    const unsigned char* w_col_bf16 = w + (TF_INDEX)col * (TF_INDEX)p.k * 2ull;
    const unsigned char* w_col_fp8 = w + (TF_INDEX)col * (TF_INDEX)p.k;
    for (int first = 0; first < p.k; first += step_g) {
        const int end = first + step_g < p.k ? first + step_g : p.k;
        float sc = 0.0f, bi = 0.0f;
        if (FORMAT == 1 || FORMAT == 2) {
            const TF_INDEX grp = (TF_INDEX)col * (TF_INDEX)(p.k / step_g) + (TF_INDEX)(first / step_g);
            sc = tf_wo_meta(s, grp, p.scale_kind);
            bi = tf_wo_meta(b, grp, p.scale_kind);
        }
        float sum[RM];
#pragma unroll
        for (int r = 0; r < RM; ++r) sum[r] = 0.0f;
        for (int k = first + lane; k < end; k += 32) {
            if (CONTROL == 3 && k == p.k - 1) continue;
            float weight;
            if (FORMAT == 0) {
                weight = tf_wo_bf(tf_wo_u16(w_col_bf16, (TF_INDEX)k));
            } else if (FORMAT == 3) {
                weight = tf_wo_fp8(w_col_fp8[k]) * p.global_scale;
            } else if (FORMAT == 4) {
                weight = tf_wo_nvfp4_elem(w, s, p.k, col, k, p.global_scale);
            } else {
                weight = tf_wo_mlx_elem(w, mlx_bits, (TF_INDEX)col * (TF_INDEX)p.k + (TF_INDEX)k, sc, bi);
            }
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                const float a = tf_wo_bf(x[(TF_INDEX)rr * (TF_INDEX)p.k + (TF_INDEX)k]);
                sum[r] = __fmaf_rn(a, weight, sum[r]);
                if (CONTROL == 4) sum[r] = tf_wo_bf(tf_wo_round(sum[r]));
            }
        }
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const float partial = tf_wo_c_reduce32<CONTROL>(sum[r]);
            if (lane == 0) total[r] = tf_wo_c_add_group<CONTROL>(total[r], partial);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (row0 + r < p.rows) out[(TF_INDEX)(row0 + r) * (TF_INDEX)p.n + (TF_INDEX)col] = tf_wo_c_epilogue<CONTROL>(total[r], repetition);
        }
    }
}

// MLX8 rows: one 32-bit load per lane per 128 bytes, shuffled so each lane still owns k = first + lane + 32 * j.
template<int RM, int CONTROL>
__device__ __forceinline__ void tf_wo_c_mlx8_rows_run(
    const unsigned short* x, const unsigned char* w, const unsigned char* s, const unsigned char* b,
    unsigned short* out, TfWeightOnly p, int repetition) {
    const int lane = int(threadIdx.x & 31u);
    const int sg = int(threadIdx.x >> 5);
    const int warps = int(blockDim.x >> 5);
    const int col = int(blockIdx.x) * warps + sg;
    const int row0 = int(blockIdx.y) * RM;
    if (col >= p.n || row0 >= p.rows) return;
    const unsigned char* w_col = w + (TF_INDEX)col * (TF_INDEX)p.k;
    if ((p.k & 3) != 0 || (p.group & 31) != 0 || (reinterpret_cast<unsigned long long>(w_col) & 3ull) != 0) {
        tf_wo_c_spec_rows_run<2, RM, CONTROL>(x, w, s, b, out, p, repetition);
        return;
    }
    float total[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) total[r] = 0.0f;
    const int step_g = p.group;
    for (int first = 0; first < p.k; first += step_g) {
        const int end = first + step_g < p.k ? first + step_g : p.k;
        const TF_INDEX grp = (TF_INDEX)col * (TF_INDEX)(p.k / step_g) + (TF_INDEX)(first / step_g);
        const float sc = tf_wo_meta(s, grp, p.scale_kind);
        const float bi = tf_wo_meta(b, grp, p.scale_kind);
        float sum[RM];
#pragma unroll
        for (int r = 0; r < RM; ++r) sum[r] = 0.0f;
        for (int base = first; base < end; base += 128) {
            const int at = base + 4 * lane;
            const unsigned int word = at < end ? *reinterpret_cast<const unsigned int*>(w_col + at) : 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned int held = __shfl_sync(0xffffffffu, word, 8 * j + (lane >> 2));
                const int k = base + 32 * j + lane;
                if (k >= end || (CONTROL == 3 && k == p.k - 1)) continue;
                const float weight = TF_FMA(float((held >> (8 * (lane & 3))) & 0xffu), sc, bi);
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                    const float a = tf_wo_bf(x[(TF_INDEX)rr * (TF_INDEX)p.k + (TF_INDEX)k]);
                    sum[r] = __fmaf_rn(a, weight, sum[r]);
                    if (CONTROL == 4) sum[r] = tf_wo_bf(tf_wo_round(sum[r]));
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const float partial = tf_wo_c_reduce32<CONTROL>(sum[r]);
            if (lane == 0) total[r] = tf_wo_c_add_group<CONTROL>(total[r], partial);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (row0 + r < p.rows) out[(TF_INDEX)(row0 + r) * (TF_INDEX)p.n + (TF_INDEX)col] = tf_wo_c_epilogue<CONTROL>(total[r], repetition);
        }
    }
}

#define TF_WO_CU_BF16_M1_N2(NAME, CONTROL) \
extern "C" __global__ void __launch_bounds__(128) NAME(const unsigned short* x, const unsigned char* w, \
const unsigned char* s, const unsigned char* b, unsigned short* out, TfWeightOnly p, int repetition) { \
    (void)s; (void)b; \
    tf_wo_c_bf16_k512_m1_n2_run<CONTROL>(x, w, out, p, repetition); \
}

#define TF_WO_CU_BF16_K512(NAME, RM, CONTROL) \
extern "C" __global__ void __launch_bounds__(128) NAME(const unsigned short* x, const unsigned char* w, \
const unsigned char* s, const unsigned char* b, unsigned short* out, TfWeightOnly p, int repetition) { \
    (void)s; (void)b; \
    tf_wo_c_bf16_k512_rows_run<RM, CONTROL>(x, w, out, p, repetition); \
}

#define TF_WO_CU_BF16_K256(NAME, RM, CONTROL) \
extern "C" __global__ void __launch_bounds__(128) NAME(const unsigned short* x, const unsigned char* w, \
const unsigned char* s, const unsigned char* b, unsigned short* out, TfWeightOnly p, int repetition) { \
    (void)s; (void)b; \
    tf_wo_c_bf16_k256_rows_run<RM, CONTROL>(x, w, out, p, repetition); \
}

#define TF_WO_CU_SPEC(NAME, FORMAT, RM, CONTROL) \
extern "C" __global__ void __launch_bounds__(128) NAME(const unsigned short* x, const unsigned char* w, \
const unsigned char* s, const unsigned char* b, unsigned short* out, TfWeightOnly p, int repetition) { \
    tf_wo_c_spec_rows_run<FORMAT, RM, CONTROL>(x, w, s, b, out, p, repetition); \
}

#define TF_WO_CU_MLX8(NAME, RM, CONTROL) \
extern "C" __global__ void __launch_bounds__(128) NAME(const unsigned short* x, const unsigned char* w, \
const unsigned char* s, const unsigned char* b, unsigned short* out, TfWeightOnly p, int repetition) { \
    tf_wo_c_mlx8_rows_run<RM, CONTROL>(x, w, s, b, out, p, repetition); \
}

#define TF_WO_CU_FAST_SET(SUFFIX, CONTROL) \
TF_WO_CU_BF16_M1_N2(tf_qwen4_fast_bf16_k512_m1_n2##SUFFIX, CONTROL) \
TF_WO_CU_BF16_K512(tf_qwen4_fast_bf16_k512_m1##SUFFIX, 1, CONTROL) \
TF_WO_CU_BF16_K512(tf_qwen4_fast_bf16_k512_m2##SUFFIX, 2, CONTROL) \
TF_WO_CU_BF16_K512(tf_qwen4_fast_bf16_k512_m4##SUFFIX, 4, CONTROL) \
TF_WO_CU_BF16_K512(tf_qwen4_fast_bf16_k512_m8##SUFFIX, 8, CONTROL) \
TF_WO_CU_BF16_K512(tf_qwen4_fast_bf16_k512_m16##SUFFIX, 16, CONTROL) \
TF_WO_CU_BF16_K256(tf_qwen4_fast_bf16_k256_m1##SUFFIX, 1, CONTROL) \
TF_WO_CU_BF16_K256(tf_qwen4_fast_bf16_k256_m2##SUFFIX, 2, CONTROL) \
TF_WO_CU_BF16_K256(tf_qwen4_fast_bf16_k256_m4##SUFFIX, 4, CONTROL) \
TF_WO_CU_BF16_K256(tf_qwen4_fast_bf16_k256_m8##SUFFIX, 8, CONTROL) \
TF_WO_CU_BF16_K256(tf_qwen4_fast_bf16_k256_m16##SUFFIX, 16, CONTROL) \
TF_WO_CU_SPEC(tf_qwen4_fast_bf16_gen_m1##SUFFIX, 0, 1, CONTROL) \
TF_WO_CU_SPEC(tf_qwen4_fast_bf16_gen_m4##SUFFIX, 0, 4, CONTROL) \
TF_WO_CU_SPEC(tf_qwen4_fast_fp8_m1##SUFFIX, 3, 1, CONTROL) \
TF_WO_CU_SPEC(tf_qwen4_fast_fp8_m4##SUFFIX, 3, 4, CONTROL) \
TF_WO_CU_SPEC(tf_qwen4_fast_nvfp4_m1##SUFFIX, 4, 1, CONTROL) \
TF_WO_CU_SPEC(tf_qwen4_fast_nvfp4_m4##SUFFIX, 4, 4, CONTROL) \
TF_WO_CU_SPEC(tf_qwen4_fast_mlx4_m1##SUFFIX, 1, 1, CONTROL) \
TF_WO_CU_SPEC(tf_qwen4_fast_mlx4_m4##SUFFIX, 1, 4, CONTROL) \
TF_WO_CU_SPEC(tf_qwen4_fast_mlx8_m1##SUFFIX, 2, 1, CONTROL) \
TF_WO_CU_MLX8(tf_qwen4_fast_mlx8_m4##SUFFIX, 4, CONTROL)

TF_WO_CU_FAST_SET(, 0)
TF_WO_CU_FAST_SET(_bad_nan, 1)
TF_WO_CU_FAST_SET(_bad_repeat, 2)
TF_WO_CU_FAST_SET(_bad_tail, 3)
TF_WO_CU_FAST_SET(_bad_sums, 4)
