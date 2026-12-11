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
TF_WO_CU_SPEC(tf_qwen4_fast_mlx8_m4##SUFFIX, 2, 4, CONTROL)

TF_WO_CU_FAST_SET(, 0)
TF_WO_CU_FAST_SET(_bad_nan, 1)
TF_WO_CU_FAST_SET(_bad_repeat, 2)
TF_WO_CU_FAST_SET(_bad_tail, 3)
TF_WO_CU_FAST_SET(_bad_sums, 4)

// F16-weight row tiles: the BF16 tiles' thread layout and operation order, the weights widened once a load.
struct TfWoF16Quad { float a[8], b[8]; };
__device__ __forceinline__ float tf_wo_c_f16_lo(unsigned u) { return TF_HALF((unsigned short)(u & 0xffffu)); }
__device__ __forceinline__ float tf_wo_c_f16_hi(unsigned u) { return TF_HALF((unsigned short)(u >> 16)); }
__device__ __forceinline__ TfWoF16Quad tf_wo_c_f16_widen(uint4 w0, uint4 w1) {
    TfWoF16Quad q;
    q.a[0] = tf_wo_c_f16_lo(w0.x); q.a[1] = tf_wo_c_f16_hi(w0.x); q.a[2] = tf_wo_c_f16_lo(w0.y); q.a[3] = tf_wo_c_f16_hi(w0.y);
    q.a[4] = tf_wo_c_f16_lo(w0.z); q.a[5] = tf_wo_c_f16_hi(w0.z); q.a[6] = tf_wo_c_f16_lo(w0.w); q.a[7] = tf_wo_c_f16_hi(w0.w);
    q.b[0] = tf_wo_c_f16_lo(w1.x); q.b[1] = tf_wo_c_f16_hi(w1.x); q.b[2] = tf_wo_c_f16_lo(w1.y); q.b[3] = tf_wo_c_f16_hi(w1.y);
    q.b[4] = tf_wo_c_f16_lo(w1.z); q.b[5] = tf_wo_c_f16_hi(w1.z); q.b[6] = tf_wo_c_f16_lo(w1.w); q.b[7] = tf_wo_c_f16_hi(w1.w);
    return q;
}
// tf_wo_c_bf16_group4t's tree over one quad lane's eight pairs.
__device__ __forceinline__ float tf_wo_c_f16_group4t(uint4 x0, uint4 x1, const TfWoF16Quad& w) {
    float v[8];
    v[0] = tf_wo_c_pair_fma<0>(tf_wo_bf_lo(x0.x), w.a[0], tf_wo_bf_lo(x1.x), w.b[0]);
    v[1] = tf_wo_c_pair_fma<0>(tf_wo_bf_hi(x0.x), w.a[1], tf_wo_bf_hi(x1.x), w.b[1]);
    v[2] = tf_wo_c_pair_fma<0>(tf_wo_bf_lo(x0.y), w.a[2], tf_wo_bf_lo(x1.y), w.b[2]);
    v[3] = tf_wo_c_pair_fma<0>(tf_wo_bf_hi(x0.y), w.a[3], tf_wo_bf_hi(x1.y), w.b[3]);
    v[4] = tf_wo_c_pair_fma<0>(tf_wo_bf_lo(x0.z), w.a[4], tf_wo_bf_lo(x1.z), w.b[4]);
    v[5] = tf_wo_c_pair_fma<0>(tf_wo_bf_hi(x0.z), w.a[5], tf_wo_bf_hi(x1.z), w.b[5]);
    v[6] = tf_wo_c_pair_fma<0>(tf_wo_bf_lo(x0.w), w.a[6], tf_wo_bf_lo(x1.w), w.b[6]);
    v[7] = tf_wo_c_pair_fma<0>(tf_wo_bf_hi(x0.w), w.a[7], tf_wo_bf_hi(x1.w), w.b[7]);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], 2);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], 1);
    const float c0 = v[0] + v[4], c1 = v[1] + v[5], c2 = v[2] + v[6], c3 = v[3] + v[7];
    const float d0 = c0 + c2, d1 = c1 + c3;
    return d0 + d1;
}

// One warp a column over RM rows; the plan admits input widths of whole 512-element tiles alone.
template<int RM>
__device__ __forceinline__ void tf_wo_c_f16_k512_rows_run(
    const unsigned short* x, const unsigned char* w, unsigned short* out, TfWeightOnly p) {
    const int lane = int(threadIdx.x & 31u);
    const int sg = int(threadIdx.x >> 5);
    const int warps = int(blockDim.x >> 5);
    const int col = int(blockIdx.x) * warps + sg;
    const int row0 = int(blockIdx.y) * RM;
    if (col >= p.n || row0 >= p.rows) return;
    const int g = lane >> 2, t = lane & 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w + (TF_INDEX)col * (TF_INDEX)p.k * 2ull);
    const uint4* xv_base = reinterpret_cast<const uint4*>(x);
    const TF_INDEX k_u4 = (TF_INDEX)(p.k >> 3);
    float total[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) total[r] = 0.0f;
    for (int first = 0; first + 512 <= p.k; first += 512) {
        const int idx0 = (first >> 3) + g * 8 + t;
        const int idx1 = idx0 + 4;
        const TfWoF16Quad wq = tf_wo_c_f16_widen(wv[idx0], wv[idx1]);
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
            const uint4* xv = xv_base + (TF_INDEX)rr * k_u4;
            total[r] = tf_wo_c_gather8_add<0>(total[r], tf_wo_c_f16_group4t(xv[idx0], xv[idx1], wq), lane);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (row0 + r < p.rows) out[(TF_INDEX)(row0 + r) * (TF_INDEX)p.n + (TF_INDEX)col] = tf_wo_round(total[r]);
        }
    }
}

// Two columns a warp over RM rows; the plan admits input widths of whole 256-element tiles alone.
template<int RM>
__device__ __forceinline__ void tf_wo_c_f16_k256_rows_run(
    const unsigned short* x, const unsigned char* w, unsigned short* out, TfWeightOnly p) {
    const int lane = int(threadIdx.x & 31u);
    const int sg = int(threadIdx.x >> 5);
    const int warps = int(blockDim.x >> 5);
    const int base_col = (int(blockIdx.x) * warps + sg) * 2;
    const int row0 = int(blockIdx.y) * RM;
    if (base_col >= p.n || row0 >= p.rows) return;
    const int col = base_col + (lane >> 4);
    const int safe_col = col < p.n ? col : (p.n - 1);
    const int g = (lane >> 2) & 3, t = lane & 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w + (TF_INDEX)safe_col * (TF_INDEX)p.k * 2ull);
    const uint4* xv_base = reinterpret_cast<const uint4*>(x);
    const TF_INDEX k_u4 = (TF_INDEX)(p.k >> 3);
    float total[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) total[r] = 0.0f;
    for (int first = 0; first + 256 <= p.k; first += 256) {
        const int idx0 = (first >> 3) + g * 8 + t;
        const int idx1 = idx0 + 4;
        const TfWoF16Quad wq = tf_wo_c_f16_widen(wv[idx0], wv[idx1]);
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
            const uint4* xv = xv_base + (TF_INDEX)rr * k_u4;
            total[r] = tf_wo_c_gather4_add<0>(total[r], tf_wo_c_f16_group4t(xv[idx0], xv[idx1], wq), lane);
        }
    }
    if ((lane & 15) == 0 && col < p.n) {
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (row0 + r < p.rows) out[(TF_INDEX)(row0 + r) * (TF_INDEX)p.n + (TF_INDEX)col] = tf_wo_round(total[r]);
        }
    }
}

#define TF_WO_CU_F16(NAME, RUN, RM) \
extern "C" __global__ void __launch_bounds__(128) NAME(const unsigned short* x, const unsigned char* w, \
const unsigned char* s, const unsigned char* b, unsigned short* out, TfWeightOnly p, int repetition) { \
    (void)s; (void)b; (void)repetition; \
    RUN<RM>(x, w, out, p); \
}
TF_WO_CU_F16(tf_qwen4_fast_f16_k512_m1, tf_wo_c_f16_k512_rows_run, 1)
TF_WO_CU_F16(tf_qwen4_fast_f16_k512_m2, tf_wo_c_f16_k512_rows_run, 2)
TF_WO_CU_F16(tf_qwen4_fast_f16_k512_m4, tf_wo_c_f16_k512_rows_run, 4)
TF_WO_CU_F16(tf_qwen4_fast_f16_k512_m8, tf_wo_c_f16_k512_rows_run, 8)
TF_WO_CU_F16(tf_qwen4_fast_f16_k512_m16, tf_wo_c_f16_k512_rows_run, 16)
TF_WO_CU_F16(tf_qwen4_fast_f16_k256_m1, tf_wo_c_f16_k256_rows_run, 1)
TF_WO_CU_F16(tf_qwen4_fast_f16_k256_m2, tf_wo_c_f16_k256_rows_run, 2)
TF_WO_CU_F16(tf_qwen4_fast_f16_k256_m4, tf_wo_c_f16_k256_rows_run, 4)
TF_WO_CU_F16(tf_qwen4_fast_f16_k256_m8, tf_wo_c_f16_k256_rows_run, 8)
TF_WO_CU_F16(tf_qwen4_fast_f16_k256_m16, tf_wo_c_f16_k256_rows_run, 16)

// Wide prompt tiles: a quad of lanes sums two adjacent columns over RM rows, one 64-element group a step.
// Lane c holds the group's reference lanes c, c + 4, ..., c + 28 and adds them in the reference order (offsets 16,
// 8, 4); the quad finishes with offsets 2 and 1. tf_qwen4_wide_permute regroups x so those sixteen elements are
// adjacent: xp[row][64g + 16c + j] = x[row][64g + c + 4j].
extern "C" __global__ void tf_qwen4_wide_permute(const unsigned short* x, unsigned short* xp, int rows, int k) {
    const TF_INDEX i = (TF_INDEX)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (TF_INDEX)rows * (TF_INDEX)k) return;
    const int e = int(i % (TF_INDEX)k);
    xp[i] = x[i - (TF_INDEX)(e & 63) + (TF_INDEX)(((e >> 4) & 3) + 4 * (e & 15))];
}

struct TfWoWideX { float a[8], b[8]; };
__device__ __forceinline__ TfWoWideX tf_wo_c_wide_x(const uint4* xv) {
    const uint4 u0 = xv[0], u1 = xv[1];
    TfWoWideX v;
    v.a[0] = tf_wo_bf_lo(u0.x); v.a[1] = tf_wo_bf_hi(u0.x); v.a[2] = tf_wo_bf_lo(u0.y); v.a[3] = tf_wo_bf_hi(u0.y);
    v.a[4] = tf_wo_bf_lo(u0.z); v.a[5] = tf_wo_bf_hi(u0.z); v.a[6] = tf_wo_bf_lo(u0.w); v.a[7] = tf_wo_bf_hi(u0.w);
    v.b[0] = tf_wo_bf_lo(u1.x); v.b[1] = tf_wo_bf_hi(u1.x); v.b[2] = tf_wo_bf_lo(u1.y); v.b[3] = tf_wo_bf_hi(u1.y);
    v.b[4] = tf_wo_bf_lo(u1.z); v.b[5] = tf_wo_bf_hi(u1.z); v.b[6] = tf_wo_bf_lo(u1.w); v.b[7] = tf_wo_bf_hi(u1.w);
    return v;
}
template<int F16>
__device__ __forceinline__ float tf_wo_c_wide_weight(unsigned short bits) { return F16 ? TF_HALF(bits) : tf_wo_bf(bits); }
// One column's group sum: pair j is reference lane c + 4j.
__device__ __forceinline__ float tf_wo_c_wide_group(const TfWoWideX& x, const float* wa, const float* wb) {
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = tf_wo_c_pair_fma<0>(x.a[j], wa[j], x.b[j], wb[j]);
    float sum = ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    return sum;
}
// Row tiles run along grid x, so a column block's tiles are dispatched together and its weights come from memory once.
// Rows past the pass and columns past the matrix repeat the last live one unwritten: the shuffles need every lane.
// A row's two shuffles and its add into the total run a row late, between the next row's products: a warp issues in
// order, and back to back they would wait on each other. The zero sums the first row adds leave its total +0.0f.
template<int RM, int F16>
__device__ __forceinline__ void tf_wo_c_wide_run(const uint4* xp, const unsigned short* w, unsigned short* out, TfWeightOnly p) {
    const int lane = int(threadIdx.x & 31u), quad = lane >> 2, c = lane & 3;
    const int col = ((int(blockIdx.y) * int(blockDim.x >> 5) + int(threadIdx.x >> 5)) * 8 + quad) * 2;
    const int row0 = int(blockIdx.x) * RM;
    const unsigned short* w0 = w + (TF_INDEX)(col < p.n ? col : p.n - 1) * (TF_INDEX)p.k + c;
    const unsigned short* w1 = w + (TF_INDEX)(col + 1 < p.n ? col + 1 : p.n - 1) * (TF_INDEX)p.k + c;
    const TF_INDEX stride = (TF_INDEX)(p.k >> 3);
    float total0[RM], total1[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) { total0[r] = 0.0f; total1[r] = 0.0f; }
    float s0 = 0.0f, s1 = 0.0f; // the previous row's two group sums, before their shuffles
    for (int first = 0; first < p.k; first += 64) {
        float a0[8], b0[8], a1[8], b1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0[j] = tf_wo_c_wide_weight<F16>(w0[first + 4 * j]); b0[j] = tf_wo_c_wide_weight<F16>(w0[first + 32 + 4 * j]);
            a1[j] = tf_wo_c_wide_weight<F16>(w1[first + 4 * j]); b1[j] = tf_wo_c_wide_weight<F16>(w1[first + 32 + 4 * j]);
        }
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const int row = row0 + r < p.rows ? row0 + r : p.rows - 1, prev = (r + RM - 1) % RM;
            const TfWoWideX x = tf_wo_c_wide_x(xp + (TF_INDEX)row * stride + (TF_INDEX)((first >> 3) + 2 * c));
            float v0[8], v1[8];
            float t0 = __shfl_xor_sync(0xffffffffu, s0, 2), t1 = __shfl_xor_sync(0xffffffffu, s1, 2);
#pragma unroll
            for (int j = 0; j < 8; ++j) { v0[j] = __fmaf_rn(x.a[j], a0[j], 0.0f); v1[j] = __fmaf_rn(x.a[j], a1[j], 0.0f); }
            s0 += t0; s1 += t1;
            t0 = __shfl_xor_sync(0xffffffffu, s0, 1); t1 = __shfl_xor_sync(0xffffffffu, s1, 1);
#pragma unroll
            for (int j = 0; j < 8; ++j) { v0[j] = __fmaf_rn(x.b[j], b0[j], v0[j]); v1[j] = __fmaf_rn(x.b[j], b1[j], v1[j]); }
            s0 += t0; s1 += t1;
            const float p00 = v0[0] + v0[4], p01 = v0[2] + v0[6], p02 = v0[1] + v0[5], p03 = v0[3] + v0[7];
            const float p10 = v1[0] + v1[4], p11 = v1[2] + v1[6], p12 = v1[1] + v1[5], p13 = v1[3] + v1[7];
            total0[prev] += s0; total1[prev] += s1;
            const float q00 = p00 + p01, q01 = p02 + p03, q10 = p10 + p11, q11 = p12 + p13;
            s0 = q00 + q01; s1 = q10 + q11;
        }
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    total0[RM - 1] += s0; total1[RM - 1] += s1;
    if (c != 0 || col >= p.n) return;
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        if (row0 + r >= p.rows) continue;
        unsigned short* o = out + (TF_INDEX)(row0 + r) * (TF_INDEX)p.n + (TF_INDEX)col;
        o[0] = tf_wo_round(total0[r]);
        if (col + 1 < p.n) o[1] = tf_wo_round(total1[r]);
    }
}
// The prompt tiles take rows, n and k as scalars: behind a TfWeightOnly passed by value, nvcc 13 for compute_100 and
// later rereads the fields inside the group loop (186 registers instead of 240) and the tile runs ~20 % slower.
#define TF_WO_CU_WIDE(NAME, RM, F16) \
extern "C" __global__ void __launch_bounds__(128) NAME(const uint4* xp, const unsigned short* w, unsigned short* out, int rows, int n, int k) { \
    TfWeightOnly p{}; p.rows = rows; p.n = n; p.k = k; \
    tf_wo_c_wide_run<RM, F16>(xp, w, out, p); \
}
TF_WO_CU_WIDE(tf_qwen4_wide_bf16_r32, 32, 0)
TF_WO_CU_WIDE(tf_qwen4_wide_f16_r32, 32, 1)
// Twenty-four rows a tile, for grids whose thirty-two-row tiles would end on a nearly empty wave (weight_only.zig widePlan).
TF_WO_CU_WIDE(tf_qwen4_wide_bf16_r24, 24, 0)
TF_WO_CU_WIDE(tf_qwen4_wide_f16_r24, 24, 1)
// Wide tiles over regrouped weights: wp[column][64g + 16c + j] = w[column][64g + c + 4j], tf_qwen4_wide_permute's
// order with a column for a row, made once a matrix. A lane then takes its sixteen weights of a column's group in two
// 16-byte loads where the tiles above issue sixteen strided 2-byte loads (a warp instruction a line a column), so
// weights cost little and a quad carries four columns: a row's x loads and conversions serve twice the products.
// The operations and their order are the tiles' above.
template<int F16>
__device__ __forceinline__ TfWoWideX tf_wo_c_wide4_weights(const uint4* wv) {
    if (!F16) return tf_wo_c_wide_x(wv);
    const uint4 u0 = wv[0], u1 = wv[1];
    const unsigned int u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    TfWoWideX v;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v.a[2 * j] = TF_HALF((unsigned short)(u[j] & 0xffffu)); v.a[2 * j + 1] = TF_HALF((unsigned short)(u[j] >> 16));
        v.b[2 * j] = TF_HALF((unsigned short)(u[4 + j] & 0xffffu)); v.b[2 * j + 1] = TF_HALF((unsigned short)(u[4 + j] >> 16));
    }
    return v;
}
template<int RM, int F16>
__device__ __forceinline__ void tf_wo_c_wide4_run(const uint4* xp, const uint4* wp, unsigned short* out, int rows, int n, int k) {
    const int lane = int(threadIdx.x & 31u), quad = lane >> 2, c = lane & 3;
    const int col = ((int(blockIdx.y) * int(blockDim.x >> 5) + int(threadIdx.x >> 5)) * 8 + quad) * 4;
    const int row0 = int(blockIdx.x) * RM;
    const TF_INDEX stride = (TF_INDEX)(k >> 3);
    const uint4* w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = wp + (TF_INDEX)(col + i < n ? col + i : n - 1) * stride + (TF_INDEX)(2 * c);
    float total[4][RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) { total[0][r] = 0.0f; total[1][r] = 0.0f; total[2][r] = 0.0f; total[3][r] = 0.0f; }
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // the previous row's group sums, before their shuffles
    for (int first = 0; first < k; first += 64) {
        TfWoWideX ww[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) ww[i] = tf_wo_c_wide4_weights<F16>(w[i] + (first >> 3));
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const int row = row0 + r < rows ? row0 + r : rows - 1, prev = (r + RM - 1) % RM;
            const TfWoWideX x = tf_wo_c_wide_x(xp + (TF_INDEX)row * stride + (TF_INDEX)((first >> 3) + 2 * c));
            float v[4][8], t[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) t[i] = __shfl_xor_sync(0xffffffffu, s[i], 2);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i][j] = __fmaf_rn(x.a[j], ww[i].a[j], 0.0f);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += t[i];
#pragma unroll
            for (int i = 0; i < 4; ++i) t[i] = __shfl_xor_sync(0xffffffffu, s[i], 1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i][j] = __fmaf_rn(x.b[j], ww[i].b[j], v[i][j]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { s[i] += t[i]; total[i][prev] += s[i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] = ((v[i][0] + v[i][4]) + (v[i][2] + v[i][6])) + ((v[i][1] + v[i][5]) + (v[i][3] + v[i][7]));
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s[i] += __shfl_xor_sync(0xffffffffu, s[i], 2);
        s[i] += __shfl_xor_sync(0xffffffffu, s[i], 1);
        total[i][RM - 1] += s[i];
    }
    if (c != 0 || col >= n) return;
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        if (row0 + r >= rows) continue;
        unsigned short* o = out + (TF_INDEX)(row0 + r) * (TF_INDEX)n + (TF_INDEX)col;
#pragma unroll
        for (int i = 0; i < 4; ++i) if (col + i < n) o[i] = tf_wo_round(total[i][r]);
    }
}
#define TF_WO_CU_WIDE4(NAME, RM, F16) \
extern "C" __global__ void __launch_bounds__(128) NAME(const uint4* xp, const uint4* wp, unsigned short* out, int rows, int n, int k) { \
    tf_wo_c_wide4_run<RM, F16>(xp, wp, out, rows, n, k); \
}
TF_WO_CU_WIDE4(tf_qwen4_wide4_bf16_r16, 16, 0)
TF_WO_CU_WIDE4(tf_qwen4_wide4_f16_r16, 16, 1)
TF_WO_CU_WIDE4(tf_qwen4_wide4_bf16_r8, 8, 0)
TF_WO_CU_WIDE4(tf_qwen4_wide4_f16_r8, 8, 1)
// Split prompt tiles, for matrices of few outputs, which leave a wide tile's grid nearly empty: a block takes one
// 64-element group of up to 64 columns over RM rows and stores every group sum, sums[group][row][column].
// tf_qwen4_split_finish then adds each output's sums in the reference order.
template<int RM, int F16>
__device__ __forceinline__ void tf_wo_c_split_run(const uint4* xp, const unsigned short* w, float* sums, TfWeightOnly p) {
    const int lane = int(threadIdx.x & 31u), quad = lane >> 2, c = lane & 3;
    const int col = ((int(blockIdx.y) * int(blockDim.x >> 5) + int(threadIdx.x >> 5)) * 8 + quad) * 2;
    const int row0 = int(blockIdx.x) * RM, first = int(blockIdx.z) * 64;
    const unsigned short* w0 = w + (TF_INDEX)(col < p.n ? col : p.n - 1) * (TF_INDEX)p.k + (TF_INDEX)(first + c);
    const unsigned short* w1 = w + (TF_INDEX)(col + 1 < p.n ? col + 1 : p.n - 1) * (TF_INDEX)p.k + (TF_INDEX)(first + c);
    float a0[8], b0[8], a1[8], b1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        a0[j] = tf_wo_c_wide_weight<F16>(w0[4 * j]); b0[j] = tf_wo_c_wide_weight<F16>(w0[32 + 4 * j]);
        a1[j] = tf_wo_c_wide_weight<F16>(w1[4 * j]); b1[j] = tf_wo_c_wide_weight<F16>(w1[32 + 4 * j]);
    }
    const uint4* xg = xp + (TF_INDEX)((first >> 3) + 2 * c);
    const TF_INDEX stride = (TF_INDEX)(p.k >> 3);
    float* plane = sums + (TF_INDEX)blockIdx.z * (TF_INDEX)p.rows * (TF_INDEX)p.n + (TF_INDEX)col;
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        const int row = row0 + r < p.rows ? row0 + r : p.rows - 1;
        const TfWoWideX x = tf_wo_c_wide_x(xg + (TF_INDEX)row * stride);
        const float e0 = tf_wo_c_wide_group(x, a0, b0), e1 = tf_wo_c_wide_group(x, a1, b1);
        if (c != 0 || row0 + r >= p.rows || col >= p.n) continue;
        float* o = plane + (TF_INDEX)(row0 + r) * (TF_INDEX)p.n;
        o[0] = e0;
        if (col + 1 < p.n) o[1] = e1;
    }
}
#define TF_WO_CU_SPLIT(NAME, RM, F16) \
extern "C" __global__ void __launch_bounds__(128) NAME(const uint4* xp, const unsigned short* w, float* sums, int rows, int n, int k) { \
    TfWeightOnly p{}; p.rows = rows; p.n = n; p.k = k; \
    tf_wo_c_split_run<RM, F16>(xp, w, sums, p); \
}
TF_WO_CU_SPLIT(tf_qwen4_split_bf16_r16, 16, 0)
TF_WO_CU_SPLIT(tf_qwen4_split_f16_r16, 16, 1)
extern "C" __global__ void tf_qwen4_split_finish(const float* sums, unsigned short* out, int cells, int groups) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= cells) return;
    float total = 0.0f;
    for (int g = 0; g < groups; ++g) total += sums[(TF_INDEX)g * (TF_INDEX)cells + (TF_INDEX)i];
    out[i] = tf_wo_round(total);
}
