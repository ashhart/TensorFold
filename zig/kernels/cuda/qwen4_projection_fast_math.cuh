// Exact-order projection helpers, assembled after the baseline projection.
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

