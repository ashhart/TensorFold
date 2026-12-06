// CUDA-only exact-order projection; the scalar and Metal arithmetic stay in weight_only.h.
#pragma once
TF_INLINE float tf_wo_bf_lo(unsigned u) { return TF_FROM_BITS(u << 16); }
TF_INLINE float tf_wo_bf_hi(unsigned u) { return TF_FROM_BITS(u & 0xffff0000u); }
TF_INLINE float tf_wo_bf16_tail_lane(TF_DATA const unsigned short* x_row, TF_DATA const unsigned char* w_col,
                                     int k_len, int first, int lane, int control) {
    float sum = 0.0f;
    const int end = first + 64 < k_len ? first + 64 : k_len;
    for (int k = first + lane; k < end; k += 32) {
        if (control == 3 && k == k_len - 1) continue;
        const float a = tf_wo_bf(x_row[k]);
        const float weight = tf_wo_bf(tf_wo_u16(w_col, (TF_INDEX)k));
        sum = TF_FMA(a, weight, sum);
        if (control == 4) sum = tf_wo_bf(tf_wo_round(sum));
    }
    return sum;
}
TF_INLINE float tf_wo_nvfp4_elem(TF_DATA const unsigned char* w, TF_DATA const unsigned char* s,
                                 int k_len, int col, int k, float global_scale) {
    const TF_INDEX at = (TF_INDEX)col * k_len + k;
    const unsigned code = (w[at / 2] >> ((at & 1) * 4)) & 15;
    const float local_scale = tf_wo_fp8(s[(TF_INDEX)col * (k_len / 16) + k / 16]);
    return (tf_wo_fp4(code) * local_scale) * global_scale;
}
TF_INLINE float tf_wo_mlx_elem(TF_DATA const unsigned char* w, int bits, TF_INDEX at, float scale, float bias) {
    const unsigned code = bits == 4 ? (w[at / 2] >> ((at & 1) * 4)) & 15u : w[at];
    return TF_FMA(float(code), scale, bias);
}

template<int CONTROL>
__device__ __forceinline__ float tf_wo_c_pair_fma(float a0, float w0, float a1, float w1) {
    float s = __fmaf_rn(a0, w0, 0.0f);
    if (CONTROL == 4) s = tf_wo_bf(tf_wo_round(s));
    s = __fmaf_rn(a1, w1, s);
    if (CONTROL == 4) s = tf_wo_bf(tf_wo_round(s));
    return s;
}

template<int CONTROL>
__device__ __forceinline__ float tf_wo_c_add_group(float total, float g) {
    total += g;
    if (CONTROL == 4) total = tf_wo_bf(tf_wo_round(total));
    return total;
}

template<int CONTROL>
__device__ __forceinline__ float tf_wo_c_bf16_group4t(uint4 x0, uint4 x1, uint4 w0, uint4 w1) {
    float p0 = tf_wo_c_pair_fma<CONTROL>(tf_wo_bf_lo(x0.x), tf_wo_bf_lo(w0.x), tf_wo_bf_lo(x1.x), tf_wo_bf_lo(w1.x));
    float p1 = tf_wo_c_pair_fma<CONTROL>(tf_wo_bf_hi(x0.x), tf_wo_bf_hi(w0.x), tf_wo_bf_hi(x1.x), tf_wo_bf_hi(w1.x));
    float p2 = tf_wo_c_pair_fma<CONTROL>(tf_wo_bf_lo(x0.y), tf_wo_bf_lo(w0.y), tf_wo_bf_lo(x1.y), tf_wo_bf_lo(w1.y));
    float p3 = tf_wo_c_pair_fma<CONTROL>(tf_wo_bf_hi(x0.y), tf_wo_bf_hi(w0.y), tf_wo_bf_hi(x1.y), tf_wo_bf_hi(w1.y));
    float p4 = tf_wo_c_pair_fma<CONTROL>(tf_wo_bf_lo(x0.z), tf_wo_bf_lo(w0.z), tf_wo_bf_lo(x1.z), tf_wo_bf_lo(w1.z));
    float p5 = tf_wo_c_pair_fma<CONTROL>(tf_wo_bf_hi(x0.z), tf_wo_bf_hi(w0.z), tf_wo_bf_hi(x1.z), tf_wo_bf_hi(w1.z));
    float p6 = tf_wo_c_pair_fma<CONTROL>(tf_wo_bf_lo(x0.w), tf_wo_bf_lo(w0.w), tf_wo_bf_lo(x1.w), tf_wo_bf_lo(w1.w));
    float p7 = tf_wo_c_pair_fma<CONTROL>(tf_wo_bf_hi(x0.w), tf_wo_bf_hi(w0.w), tf_wo_bf_hi(x1.w), tf_wo_bf_hi(w1.w));
    p0 += __shfl_xor_sync(0xffffffffu, p0, 2); if (CONTROL == 4) p0 = tf_wo_bf(tf_wo_round(p0));
    p1 += __shfl_xor_sync(0xffffffffu, p1, 2); if (CONTROL == 4) p1 = tf_wo_bf(tf_wo_round(p1));
    p2 += __shfl_xor_sync(0xffffffffu, p2, 2); if (CONTROL == 4) p2 = tf_wo_bf(tf_wo_round(p2));
    p3 += __shfl_xor_sync(0xffffffffu, p3, 2); if (CONTROL == 4) p3 = tf_wo_bf(tf_wo_round(p3));
    p4 += __shfl_xor_sync(0xffffffffu, p4, 2); if (CONTROL == 4) p4 = tf_wo_bf(tf_wo_round(p4));
    p5 += __shfl_xor_sync(0xffffffffu, p5, 2); if (CONTROL == 4) p5 = tf_wo_bf(tf_wo_round(p5));
    p6 += __shfl_xor_sync(0xffffffffu, p6, 2); if (CONTROL == 4) p6 = tf_wo_bf(tf_wo_round(p6));
    p7 += __shfl_xor_sync(0xffffffffu, p7, 2); if (CONTROL == 4) p7 = tf_wo_bf(tf_wo_round(p7));
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1); if (CONTROL == 4) p0 = tf_wo_bf(tf_wo_round(p0));
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1); if (CONTROL == 4) p1 = tf_wo_bf(tf_wo_round(p1));
    p2 += __shfl_xor_sync(0xffffffffu, p2, 1); if (CONTROL == 4) p2 = tf_wo_bf(tf_wo_round(p2));
    p3 += __shfl_xor_sync(0xffffffffu, p3, 1); if (CONTROL == 4) p3 = tf_wo_bf(tf_wo_round(p3));
    p4 += __shfl_xor_sync(0xffffffffu, p4, 1); if (CONTROL == 4) p4 = tf_wo_bf(tf_wo_round(p4));
    p5 += __shfl_xor_sync(0xffffffffu, p5, 1); if (CONTROL == 4) p5 = tf_wo_bf(tf_wo_round(p5));
    p6 += __shfl_xor_sync(0xffffffffu, p6, 1); if (CONTROL == 4) p6 = tf_wo_bf(tf_wo_round(p6));
    p7 += __shfl_xor_sync(0xffffffffu, p7, 1); if (CONTROL == 4) p7 = tf_wo_bf(tf_wo_round(p7));
    float c0 = p0 + p4; if (CONTROL == 4) c0 = tf_wo_bf(tf_wo_round(c0));
    float c1 = p1 + p5; if (CONTROL == 4) c1 = tf_wo_bf(tf_wo_round(c1));
    float c2 = p2 + p6; if (CONTROL == 4) c2 = tf_wo_bf(tf_wo_round(c2));
    float c3 = p3 + p7; if (CONTROL == 4) c3 = tf_wo_bf(tf_wo_round(c3));
    float d0 = c0 + c2; if (CONTROL == 4) d0 = tf_wo_bf(tf_wo_round(d0));
    float d1 = c1 + c3; if (CONTROL == 4) d1 = tf_wo_bf(tf_wo_round(d1));
    float e0 = d0 + d1; if (CONTROL == 4) e0 = tf_wo_bf(tf_wo_round(e0));
    return e0;
}

template<int CONTROL>
__device__ __forceinline__ float tf_wo_c_gather8_add(float total, float g_sum, int lane) {
    const float g0 = g_sum;
    const float g1 = __shfl_sync(0xffffffffu, g_sum, 4);
    const float g2 = __shfl_sync(0xffffffffu, g_sum, 8);
    const float g3 = __shfl_sync(0xffffffffu, g_sum, 12);
    const float g4 = __shfl_sync(0xffffffffu, g_sum, 16);
    const float g5 = __shfl_sync(0xffffffffu, g_sum, 20);
    const float g6 = __shfl_sync(0xffffffffu, g_sum, 24);
    const float g7 = __shfl_sync(0xffffffffu, g_sum, 28);
    if (lane == 0) {
        total = tf_wo_c_add_group<CONTROL>(total, g0);
        total = tf_wo_c_add_group<CONTROL>(total, g1);
        total = tf_wo_c_add_group<CONTROL>(total, g2);
        total = tf_wo_c_add_group<CONTROL>(total, g3);
        total = tf_wo_c_add_group<CONTROL>(total, g4);
        total = tf_wo_c_add_group<CONTROL>(total, g5);
        total = tf_wo_c_add_group<CONTROL>(total, g6);
        total = tf_wo_c_add_group<CONTROL>(total, g7);
    }
    return total;
}

template<int CONTROL>
__device__ __forceinline__ float tf_wo_c_gather4_add(float total, float g_sum, int lane) {
    const int base = lane & 16;
    const float g0 = g_sum;
    const float g1 = __shfl_sync(0xffffffffu, g_sum, base + 4);
    const float g2 = __shfl_sync(0xffffffffu, g_sum, base + 8);
    const float g3 = __shfl_sync(0xffffffffu, g_sum, base + 12);
    if ((lane & 15) == 0) {
        total = tf_wo_c_add_group<CONTROL>(total, g0);
        total = tf_wo_c_add_group<CONTROL>(total, g1);
        total = tf_wo_c_add_group<CONTROL>(total, g2);
        total = tf_wo_c_add_group<CONTROL>(total, g3);
    }
    return total;
}

template<int CONTROL>
__device__ __forceinline__ float tf_wo_c_reduce32(float partial) {
    for (int offset = 16; offset; offset >>= 1) {
        partial += __shfl_xor_sync(0xffffffffu, partial, offset);
        if (CONTROL == 4) partial = tf_wo_bf(tf_wo_round(partial));
    }
    return partial;
}

template<int CONTROL>
__device__ __forceinline__ float tf_wo_c_reduce16_pair(float p0, float p1) {
    for (int offset = 8; offset; offset >>= 1) {
        p0 += __shfl_xor_sync(0xffffffffu, p0, offset);
        if (CONTROL == 4) p0 = tf_wo_bf(tf_wo_round(p0));
        p1 += __shfl_xor_sync(0xffffffffu, p1, offset);
        if (CONTROL == 4) p1 = tf_wo_bf(tf_wo_round(p1));
    }
    float g = p0 + p1;
    if (CONTROL == 4) g = tf_wo_bf(tf_wo_round(g));
    return g;
}

template<int CONTROL>
__device__ __forceinline__ unsigned short tf_wo_c_epilogue(float total, int repetition) {
    if (CONTROL == 1 && isnan(total)) total = 0.0f;
    if (CONTROL == 2) total += float(repetition);
    return tf_wo_round(total);
}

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
                weight = tf_wo_bf(tf_wo_u16(w, (TF_INDEX)col * (TF_INDEX)p.k + (TF_INDEX)k));
            } else if (FORMAT == 3) {
                weight = tf_wo_fp8(w[(TF_INDEX)col * (TF_INDEX)p.k + (TF_INDEX)k]) * p.global_scale;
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
