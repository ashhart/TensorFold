
// Bit-exact multi-column GEMV/GEMM (TF_WO_BF16_FAST, TF_WO_MLX8_FAST; off by default).

// Bit-exact fast BF16 GEMV for wide-N (e.g. hc input_mix_weight_up [8192, 256]), rows=1..8, group=64, K%64==0.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_bf16_gemv_wide(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)s; (void)b; (void)repetition;
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int col0 = (int(group.x) * 4 + sg) * 4;
    const int row = int(group.y);
    if (col0 >= p.n || row >= p.rows) return;

    const int K = p.k;
    const int N = p.n;
    const device ushort* xr = x + ulong(row) * ulong(K);
    const bool v1 = (col0 + 1) < N;
    const bool v2 = (col0 + 2) < N;
    const bool v3 = (col0 + 3) < N;
    const device ushort* w0 = w + ulong(col0) * ulong(K);
    const device ushort* w1 = v1 ? (w + ulong(col0 + 1) * ulong(K)) : w0;
    const device ushort* w2 = v2 ? (w + ulong(col0 + 2) * ulong(K)) : w0;
    const device ushort* w3 = v3 ? (w + ulong(col0 + 3) * ulong(K)) : w0;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int first = 0; first < K; first += 64) {
        const int k0 = first + lane;
        const int k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]);
        const float a1 = tf_wo_bf(xr[k1]);

        float p0 = fma(a0, tf_wo_bf(w0[k0]), 0.0f);
        p0 = fma(a1, tf_wo_bf(w0[k1]), p0);
        float p1 = v1 ? fma(a1, tf_wo_bf(w1[k1]), fma(a0, tf_wo_bf(w1[k0]), 0.0f)) : 0.0f;
        float p2 = v2 ? fma(a1, tf_wo_bf(w2[k1]), fma(a0, tf_wo_bf(w2[k0]), 0.0f)) : 0.0f;
        float p3 = v3 ? fma(a1, tf_wo_bf(w3[k1]), fma(a0, tf_wo_bf(w3[k0]), 0.0f)) : 0.0f;

        for (ushort off = 16; off > 0; off >>= 1) {
            p0 += simd_shuffle_xor(p0, off);
            p1 += simd_shuffle_xor(p1, off);
            p2 += simd_shuffle_xor(p2, off);
            p3 += simd_shuffle_xor(p3, off);
        }
        t0 += p0;
        t1 += p1;
        t2 += p2;
        t3 += p3;
    }
    if (lane == 0) {
        device ushort* dst = out + ulong(row) * ulong(N) + ulong(col0);
        dst[0] = tf_wo_round(t0);
        if (v1) dst[1] = tf_wo_round(t1);
        if (v2) dst[2] = tf_wo_round(t2);
        if (v3) dst[3] = tf_wo_round(t3);
    }
}

// Bit-exact fast BF16 GEMV for deep-K / narrow-N (e.g. hc_down [256, 8192] and block_inject [4, 8192]), rows=1..8.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_wo_bf16_gemv_deepk(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)s; (void)b; (void)repetition;
    const int col = int(group.x);
    const int row = int(group.y);
    if (col >= p.n || row >= p.rows) return;

    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int K = p.k;
    const int NG = K >> 6;
    const device ushort* xr = x + ulong(row) * ulong(K);
    const device ushort* wc = w + ulong(col) * ulong(K);

    threadgroup float grp_sum[256];
    for (int g = sg; g < NG; g += 8) {
        const int k0 = (g << 6) + lane;
        const int k1 = k0 + 32;
        float partial = fma(tf_wo_bf(xr[k0]), tf_wo_bf(wc[k0]), 0.0f);
        partial = fma(tf_wo_bf(xr[k1]), tf_wo_bf(wc[k1]), partial);
        for (ushort off = 16; off > 0; off >>= 1) {
            partial += simd_shuffle_xor(partial, off);
        }
        if (lane == 0) grp_sum[g] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float total = 0.0f;
        for (int g = 0; g < NG; ++g) total += grp_sum[g];
        out[ulong(row) * ulong(p.n) + ulong(col)] = tf_wo_round(total);
    }
}

// Bit-exact tiled multi-row BF16 GEMM for wide-N (e.g. hc_up [8192, 256]), rows>=2, group=64, K%64==0.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_bf16_gemm_wide_4r(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)s; (void)b; (void)repetition;
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int col0 = (int(group.x) * 4 + sg) * 4;
    const int row0 = int(group.y) * 4;
    if (col0 >= p.n || row0 >= p.rows) return;

    const int K = p.k;
    const int N = p.n;
    const int cnt = min(4, p.rows - row0);
    const bool v1 = (col0 + 1) < N;
    const bool v2 = (col0 + 2) < N;
    const bool v3 = (col0 + 3) < N;
    const device ushort* w0 = w + ulong(col0) * ulong(K);
    const device ushort* w1 = v1 ? (w + ulong(col0 + 1) * ulong(K)) : w0;
    const device ushort* w2 = v2 ? (w + ulong(col0 + 2) * ulong(K)) : w0;
    const device ushort* w3 = v3 ? (w + ulong(col0 + 3) * ulong(K)) : w0;

    const device ushort* xr0 = x + ulong(row0) * ulong(K);
    const device ushort* xr1 = (cnt > 1) ? (xr0 + ulong(K)) : xr0;
    const device ushort* xr2 = (cnt > 2) ? (xr0 + 2 * ulong(K)) : xr0;
    const device ushort* xr3 = (cnt > 3) ? (xr0 + 3 * ulong(K)) : xr0;

    float t0_0 = 0.0f, t1_0 = 0.0f, t2_0 = 0.0f, t3_0 = 0.0f;
    float t0_1 = 0.0f, t1_1 = 0.0f, t2_1 = 0.0f, t3_1 = 0.0f;
    float t0_2 = 0.0f, t1_2 = 0.0f, t2_2 = 0.0f, t3_2 = 0.0f;
    float t0_3 = 0.0f, t1_3 = 0.0f, t2_3 = 0.0f, t3_3 = 0.0f;

#define TF_BF16_WIDE_ACC(XR, T0, T1, T2, T3) \
    do { \
        const float a0 = tf_wo_bf((XR)[k0]); \
        const float a1 = tf_wo_bf((XR)[k1]); \
        float p0 = fma(a1, w0_1, fma(a0, w0_0, 0.0f)); \
        float p1 = v1 ? fma(a1, w1_1, fma(a0, w1_0, 0.0f)) : 0.0f; \
        float p2 = v2 ? fma(a1, w2_1, fma(a0, w2_0, 0.0f)) : 0.0f; \
        float p3 = v3 ? fma(a1, w3_1, fma(a0, w3_0, 0.0f)) : 0.0f; \
        for (ushort off = 16; off > 0; off >>= 1) { \
            p0 += simd_shuffle_xor(p0, off); \
            p1 += simd_shuffle_xor(p1, off); \
            p2 += simd_shuffle_xor(p2, off); \
            p3 += simd_shuffle_xor(p3, off); \
        } \
        (T0) += p0; (T1) += p1; (T2) += p2; (T3) += p3; \
    } while (0)

    for (int first = 0; first < K; first += 64) {
        const int k0 = first + lane;
        const int k1 = k0 + 32;
        const float w0_0 = tf_wo_bf(w0[k0]), w0_1 = tf_wo_bf(w0[k1]);
        const float w1_0 = v1 ? tf_wo_bf(w1[k0]) : 0.0f, w1_1 = v1 ? tf_wo_bf(w1[k1]) : 0.0f;
        const float w2_0 = v2 ? tf_wo_bf(w2[k0]) : 0.0f, w2_1 = v2 ? tf_wo_bf(w2[k1]) : 0.0f;
        const float w3_0 = v3 ? tf_wo_bf(w3[k0]) : 0.0f, w3_1 = v3 ? tf_wo_bf(w3[k1]) : 0.0f;

        TF_BF16_WIDE_ACC(xr0, t0_0, t1_0, t2_0, t3_0);
        if (cnt > 1) TF_BF16_WIDE_ACC(xr1, t0_1, t1_1, t2_1, t3_1);
        if (cnt > 2) TF_BF16_WIDE_ACC(xr2, t0_2, t1_2, t2_2, t3_2);
        if (cnt > 3) TF_BF16_WIDE_ACC(xr3, t0_3, t1_3, t2_3, t3_3);
    }
#undef TF_BF16_WIDE_ACC

    if (lane == 0) {
#define TF_BF16_WIDE_ST(R, T0, T1, T2, T3) \
        do { \
            device ushort* dst = out + ulong(row0 + (R)) * ulong(N) + ulong(col0); \
            dst[0] = tf_wo_round((T0)); \
            if (v1) dst[1] = tf_wo_round((T1)); \
            if (v2) dst[2] = tf_wo_round((T2)); \
            if (v3) dst[3] = tf_wo_round((T3)); \
        } while (0)
        TF_BF16_WIDE_ST(0, t0_0, t1_0, t2_0, t3_0);
        if (cnt > 1) TF_BF16_WIDE_ST(1, t0_1, t1_1, t2_1, t3_1);
        if (cnt > 2) TF_BF16_WIDE_ST(2, t0_2, t1_2, t2_2, t3_2);
        if (cnt > 3) TF_BF16_WIDE_ST(3, t0_3, t1_3, t2_3, t3_3);
#undef TF_BF16_WIDE_ST
    }
}

// Bit-exact tiled multi-row BF16 GEMM for deep-K/narrow-N (hc_down [256, 8192]), rows>=2, group=64, K%64==0.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_wo_bf16_gemm_deepk_4r(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)s; (void)b; (void)repetition;
    const int col = int(group.x);
    const int row0 = int(group.y) * 4;
    if (col >= p.n || row0 >= p.rows) return;

    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int K = p.k;
    const int NG = K >> 6;
    const int cnt = min(4, p.rows - row0);
    const device ushort* wc = w + ulong(col) * ulong(K);
    const device ushort* xr0 = x + ulong(row0) * ulong(K);
    const device ushort* xr1 = (cnt > 1) ? (xr0 + ulong(K)) : xr0;
    const device ushort* xr2 = (cnt > 2) ? (xr0 + 2 * ulong(K)) : xr0;
    const device ushort* xr3 = (cnt > 3) ? (xr0 + 3 * ulong(K)) : xr0;

    threadgroup float grp_sum[4][256];
    for (int g = sg; g < NG; g += 8) {
        const int k0 = (g << 6) + lane;
        const int k1 = k0 + 32;
        const float w0 = tf_wo_bf(wc[k0]);
        const float w1 = tf_wo_bf(wc[k1]);

        float p0 = fma(tf_wo_bf(xr0[k1]), w1, fma(tf_wo_bf(xr0[k0]), w0, 0.0f));
        float p1 = (cnt > 1) ? fma(tf_wo_bf(xr1[k1]), w1, fma(tf_wo_bf(xr1[k0]), w0, 0.0f)) : 0.0f;
        float p2 = (cnt > 2) ? fma(tf_wo_bf(xr2[k1]), w1, fma(tf_wo_bf(xr2[k0]), w0, 0.0f)) : 0.0f;
        float p3 = (cnt > 3) ? fma(tf_wo_bf(xr3[k1]), w1, fma(tf_wo_bf(xr3[k0]), w0, 0.0f)) : 0.0f;
        for (ushort off = 16; off > 0; off >>= 1) {
            p0 += simd_shuffle_xor(p0, off);
            p1 += simd_shuffle_xor(p1, off);
            p2 += simd_shuffle_xor(p2, off);
            p3 += simd_shuffle_xor(p3, off);
        }
        if (lane == 0) {
            grp_sum[0][g] = p0;
            if (cnt > 1) grp_sum[1][g] = p1;
            if (cnt > 2) grp_sum[2][g] = p2;
            if (cnt > 3) grp_sum[3][g] = p3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(lid) < cnt) {
        const int r = int(lid);
        float total = 0.0f;
        for (int g = 0; g < NG; ++g) total += grp_sum[r][g];
        out[ulong(row0 + r) * ulong(p.n) + ulong(col)] = tf_wo_round(total);
    }
}
// Fast 8-bit affine (mlx8, group 64, BF16 scale and bias) GEMV, any row count (one row per grid y), K%64==0.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_mlx8_gemv_wide(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int col0 = (int(group.x) * 4 + sg) * 4;
    const int row = int(group.y);
    if (col0 >= p.n || row >= p.rows) return;
    const int K = p.k;
    const int N = p.n;
    const int G = K / 64;
    const bool v1 = (col0 + 1) < N;
    const bool v2 = (col0 + 2) < N;
    const bool v3 = (col0 + 3) < N;
    const device ushort* xr = x + ulong(row) * ulong(K);
    const device uchar* w0 = w + ulong(col0) * ulong(K);
    const device uchar* w1 = v1 ? (w + ulong(col0 + 1) * ulong(K)) : w0;
    const device uchar* w2 = v2 ? (w + ulong(col0 + 2) * ulong(K)) : w0;
    const device uchar* w3 = v3 ? (w + ulong(col0 + 3) * ulong(K)) : w0;
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;
    const device ushort* s0 = sc + ulong(col0) * ulong(G);
    const device ushort* s1 = v1 ? (sc + ulong(col0 + 1) * ulong(G)) : s0;
    const device ushort* s2 = v2 ? (sc + ulong(col0 + 2) * ulong(G)) : s0;
    const device ushort* s3 = v3 ? (sc + ulong(col0 + 3) * ulong(G)) : s0;
    const device ushort* b0 = bi + ulong(col0) * ulong(G);
    const device ushort* b1 = v1 ? (bi + ulong(col0 + 1) * ulong(G)) : b0;
    const device ushort* b2 = v2 ? (bi + ulong(col0 + 2) * ulong(G)) : b0;
    const device ushort* b3 = v3 ? (bi + ulong(col0 + 3) * ulong(G)) : b0;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int g = 0; g < G; ++g) {
        const int k0 = g * 64 + lane;
        const int k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]);
        const float a1 = tf_wo_bf(xr[k1]);

        const float sc0 = simd_broadcast(lane == 0 ? tf_wo_bf(s0[g]) : 0.0f, 0);
        const float bi0 = simd_broadcast(lane == 0 ? tf_wo_bf(b0[g]) : 0.0f, 0);
        float p0 = fma(a1, fma(float(w0[k1]), sc0, bi0), fma(a0, fma(float(w0[k0]), sc0, bi0), 0.0f));

        float p1 = 0.0f;
        if (v1) {
            const float sc1 = simd_broadcast(lane == 0 ? tf_wo_bf(s1[g]) : 0.0f, 0);
            const float bi1 = simd_broadcast(lane == 0 ? tf_wo_bf(b1[g]) : 0.0f, 0);
            p1 = fma(a1, fma(float(w1[k1]), sc1, bi1), fma(a0, fma(float(w1[k0]), sc1, bi1), 0.0f));
        }
        float p2 = 0.0f;
        if (v2) {
            const float sc2 = simd_broadcast(lane == 0 ? tf_wo_bf(s2[g]) : 0.0f, 0);
            const float bi2 = simd_broadcast(lane == 0 ? tf_wo_bf(b2[g]) : 0.0f, 0);
            p2 = fma(a1, fma(float(w2[k1]), sc2, bi2), fma(a0, fma(float(w2[k0]), sc2, bi2), 0.0f));
        }
        float p3 = 0.0f;
        if (v3) {
            const float sc3 = simd_broadcast(lane == 0 ? tf_wo_bf(s3[g]) : 0.0f, 0);
            const float bi3 = simd_broadcast(lane == 0 ? tf_wo_bf(b3[g]) : 0.0f, 0);
            p3 = fma(a1, fma(float(w3[k1]), sc3, bi3), fma(a0, fma(float(w3[k0]), sc3, bi3), 0.0f));
        }

        for (ushort off = 16; off > 0; off >>= 1) {
            p0 += simd_shuffle_xor(p0, off);
            p1 += simd_shuffle_xor(p1, off);
            p2 += simd_shuffle_xor(p2, off);
            p3 += simd_shuffle_xor(p3, off);
        }
        t0 += p0; t1 += p1; t2 += p2; t3 += p3;
    }
    if (lane == 0) {
        device ushort* dst = out + ulong(row) * ulong(N) + ulong(col0);
        dst[0] = tf_wo_round(t0);
        if (v1) dst[1] = tf_wo_round(t1);
        if (v2) dst[2] = tf_wo_round(t2);
        if (v3) dst[3] = tf_wo_round(t3);
    }
}

// Bit-exact fast 8-bit affine (mlx8, group 64, BF16 scale/bias) GEMV for narrow-N/deep-K (hc_down [256, 8192]).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_wo_mlx8_gemv_deepk(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int col = int(group.x);
    const int row = int(group.y);
    if (col >= p.n || row >= p.rows) return;

    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int K = p.k;
    const int NG = K >> 6;
    const device ushort* xr = x + ulong(row) * ulong(K);
    const device uchar* wc = w + ulong(col) * ulong(K);
    const device ushort* sc = (const device ushort*)s + ulong(col) * ulong(NG);
    const device ushort* bi = (const device ushort*)b + ulong(col) * ulong(NG);

    threadgroup float grp_sum[256];
    for (int g = sg; g < NG; g += 8) {
        const int k0 = (g << 6) + lane;
        const int k1 = k0 + 32;
        const float scale = simd_broadcast(lane == 0 ? tf_wo_bf(sc[g]) : 0.0f, 0);
        const float bias = simd_broadcast(lane == 0 ? tf_wo_bf(bi[g]) : 0.0f, 0);
        const float w0 = fma(float(wc[k0]), scale, bias);
        const float w1 = fma(float(wc[k1]), scale, bias);
        float partial = fma(tf_wo_bf(xr[k1]), w1, fma(tf_wo_bf(xr[k0]), w0, 0.0f));
        for (ushort off = 16; off > 0; off >>= 1) {
            partial += simd_shuffle_xor(partial, off);
        }
        if (lane == 0) grp_sum[g] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float total = 0.0f;
        for (int g = 0; g < NG; ++g) total += grp_sum[g];
        out[ulong(row) * ulong(p.n) + ulong(col)] = tf_wo_round(total);
    }
}

// Bit-exact tiled multi-row 8-bit affine (mlx8, group 64, BF16 scale/bias) GEMM for wide-N, rows>=2, K%64==0.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_mlx8_gemm_wide_4r(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int col0 = (int(group.x) * 4 + sg) * 4;
    const int row0 = int(group.y) * 4;
    if (col0 >= p.n || row0 >= p.rows) return;

    const int K = p.k;
    const int N = p.n;
    const int G = K / 64;
    const int cnt = min(4, p.rows - row0);
    const bool v1 = (col0 + 1) < N;
    const bool v2 = (col0 + 2) < N;
    const bool v3 = (col0 + 3) < N;

    const device uchar* w0 = w + ulong(col0) * ulong(K);
    const device uchar* w1 = v1 ? (w + ulong(col0 + 1) * ulong(K)) : w0;
    const device uchar* w2 = v2 ? (w + ulong(col0 + 2) * ulong(K)) : w0;
    const device uchar* w3 = v3 ? (w + ulong(col0 + 3) * ulong(K)) : w0;

    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;
    const device ushort* s0 = sc + ulong(col0) * ulong(G);
    const device ushort* s1 = v1 ? (sc + ulong(col0 + 1) * ulong(G)) : s0;
    const device ushort* s2 = v2 ? (sc + ulong(col0 + 2) * ulong(G)) : s0;
    const device ushort* s3 = v3 ? (sc + ulong(col0 + 3) * ulong(G)) : s0;
    const device ushort* b0 = bi + ulong(col0) * ulong(G);
    const device ushort* b1 = v1 ? (bi + ulong(col0 + 1) * ulong(G)) : b0;
    const device ushort* b2 = v2 ? (bi + ulong(col0 + 2) * ulong(G)) : b0;
    const device ushort* b3 = v3 ? (bi + ulong(col0 + 3) * ulong(G)) : b0;

    const device ushort* xr0 = x + ulong(row0) * ulong(K);
    const device ushort* xr1 = (cnt > 1) ? (xr0 + ulong(K)) : xr0;
    const device ushort* xr2 = (cnt > 2) ? (xr0 + 2 * ulong(K)) : xr0;
    const device ushort* xr3 = (cnt > 3) ? (xr0 + 3 * ulong(K)) : xr0;

    float t0_0 = 0.0f, t1_0 = 0.0f, t2_0 = 0.0f, t3_0 = 0.0f;
    float t0_1 = 0.0f, t1_1 = 0.0f, t2_1 = 0.0f, t3_1 = 0.0f;
    float t0_2 = 0.0f, t1_2 = 0.0f, t2_2 = 0.0f, t3_2 = 0.0f;
    float t0_3 = 0.0f, t1_3 = 0.0f, t2_3 = 0.0f, t3_3 = 0.0f;

#define TF_MLX8_WIDE_ACC(XR, T0, T1, T2, T3) \
    do { \
        const float a0 = tf_wo_bf((XR)[k0]); \
        const float a1 = tf_wo_bf((XR)[k1]); \
        float p0 = fma(a1, w0_1, fma(a0, w0_0, 0.0f)); \
        float p1 = v1 ? fma(a1, w1_1, fma(a0, w1_0, 0.0f)) : 0.0f; \
        float p2 = v2 ? fma(a1, w2_1, fma(a0, w2_0, 0.0f)) : 0.0f; \
        float p3 = v3 ? fma(a1, w3_1, fma(a0, w3_0, 0.0f)) : 0.0f; \
        for (ushort off = 16; off > 0; off >>= 1) { \
            p0 += simd_shuffle_xor(p0, off); \
            p1 += simd_shuffle_xor(p1, off); \
            p2 += simd_shuffle_xor(p2, off); \
            p3 += simd_shuffle_xor(p3, off); \
        } \
        (T0) += p0; (T1) += p1; (T2) += p2; (T3) += p3; \
    } while (0)

    for (int g = 0; g < G; ++g) {
        const int k0 = g * 64 + lane;
        const int k1 = k0 + 32;

        const float sc0 = simd_broadcast(lane == 0 ? tf_wo_bf(s0[g]) : 0.0f, 0);
        const float bi0 = simd_broadcast(lane == 0 ? tf_wo_bf(b0[g]) : 0.0f, 0);
        const float w0_0 = fma(float(w0[k0]), sc0, bi0);
        const float w0_1 = fma(float(w0[k1]), sc0, bi0);

        float w1_0 = 0.0f, w1_1 = 0.0f;
        if (v1) {
            const float sc1 = simd_broadcast(lane == 0 ? tf_wo_bf(s1[g]) : 0.0f, 0);
            const float bi1 = simd_broadcast(lane == 0 ? tf_wo_bf(b1[g]) : 0.0f, 0);
            w1_0 = fma(float(w1[k0]), sc1, bi1);
            w1_1 = fma(float(w1[k1]), sc1, bi1);
        }
        float w2_0 = 0.0f, w2_1 = 0.0f;
        if (v2) {
            const float sc2 = simd_broadcast(lane == 0 ? tf_wo_bf(s2[g]) : 0.0f, 0);
            const float bi2 = simd_broadcast(lane == 0 ? tf_wo_bf(b2[g]) : 0.0f, 0);
            w2_0 = fma(float(w2[k0]), sc2, bi2);
            w2_1 = fma(float(w2[k1]), sc2, bi2);
        }
        float w3_0 = 0.0f, w3_1 = 0.0f;
        if (v3) {
            const float sc3 = simd_broadcast(lane == 0 ? tf_wo_bf(s3[g]) : 0.0f, 0);
            const float bi3 = simd_broadcast(lane == 0 ? tf_wo_bf(b3[g]) : 0.0f, 0);
            w3_0 = fma(float(w3[k0]), sc3, bi3);
            w3_1 = fma(float(w3[k1]), sc3, bi3);
        }

        TF_MLX8_WIDE_ACC(xr0, t0_0, t1_0, t2_0, t3_0);
        if (cnt > 1) TF_MLX8_WIDE_ACC(xr1, t0_1, t1_1, t2_1, t3_1);
        if (cnt > 2) TF_MLX8_WIDE_ACC(xr2, t0_2, t1_2, t2_2, t3_2);
        if (cnt > 3) TF_MLX8_WIDE_ACC(xr3, t0_3, t1_3, t2_3, t3_3);
    }
#undef TF_MLX8_WIDE_ACC

    if (lane == 0) {
#define TF_MLX8_WIDE_ST(R, T0, T1, T2, T3) \
        do { \
            device ushort* dst = out + ulong(row0 + (R)) * ulong(N) + ulong(col0); \
            dst[0] = tf_wo_round((T0)); \
            if (v1) dst[1] = tf_wo_round((T1)); \
            if (v2) dst[2] = tf_wo_round((T2)); \
            if (v3) dst[3] = tf_wo_round((T3)); \
        } while (0)
        TF_MLX8_WIDE_ST(0, t0_0, t1_0, t2_0, t3_0);
        if (cnt > 1) TF_MLX8_WIDE_ST(1, t0_1, t1_1, t2_1, t3_1);
        if (cnt > 2) TF_MLX8_WIDE_ST(2, t0_2, t1_2, t2_2, t3_2);
        if (cnt > 3) TF_MLX8_WIDE_ST(3, t0_3, t1_3, t2_3, t3_3);
#undef TF_MLX8_WIDE_ST
    }
}

// Bit-exact tiled 4-row 8-bit affine (mlx8, group 64, BF16 scale/bias) GEMM for narrow-N/deep-K (rows>=2, K%64==0).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_wo_mlx8_gemm_deepk_4r(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int col = int(group.x);
    const int row0 = int(group.y) * 4;
    if (col >= p.n || row0 >= p.rows) return;

    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int K = p.k;
    const int NG = K >> 6;
    const int cnt = min(4, p.rows - row0);
    const device uchar* wc = w + ulong(col) * ulong(K);
    const device ushort* sc = (const device ushort*)s + ulong(col) * ulong(NG);
    const device ushort* bi = (const device ushort*)b + ulong(col) * ulong(NG);
    const device ushort* xr0 = x + ulong(row0) * ulong(K);
    const device ushort* xr1 = (cnt > 1) ? (xr0 + ulong(K)) : xr0;
    const device ushort* xr2 = (cnt > 2) ? (xr0 + 2 * ulong(K)) : xr0;
    const device ushort* xr3 = (cnt > 3) ? (xr0 + 3 * ulong(K)) : xr0;

    threadgroup float grp_sum[4][256];
    for (int g = sg; g < NG; g += 8) {
        const int k0 = (g << 6) + lane;
        const int k1 = k0 + 32;
        const float scale = simd_broadcast(lane == 0 ? tf_wo_bf(sc[g]) : 0.0f, 0);
        const float bias = simd_broadcast(lane == 0 ? tf_wo_bf(bi[g]) : 0.0f, 0);
        const float w0 = fma(float(wc[k0]), scale, bias);
        const float w1 = fma(float(wc[k1]), scale, bias);

        float p0 = fma(tf_wo_bf(xr0[k1]), w1, fma(tf_wo_bf(xr0[k0]), w0, 0.0f));
        float p1 = (cnt > 1) ? fma(tf_wo_bf(xr1[k1]), w1, fma(tf_wo_bf(xr1[k0]), w0, 0.0f)) : 0.0f;
        float p2 = (cnt > 2) ? fma(tf_wo_bf(xr2[k1]), w1, fma(tf_wo_bf(xr2[k0]), w0, 0.0f)) : 0.0f;
        float p3 = (cnt > 3) ? fma(tf_wo_bf(xr3[k1]), w1, fma(tf_wo_bf(xr3[k0]), w0, 0.0f)) : 0.0f;
        for (ushort off = 16; off > 0; off >>= 1) {
            p0 += simd_shuffle_xor(p0, off);
            p1 += simd_shuffle_xor(p1, off);
            p2 += simd_shuffle_xor(p2, off);
            p3 += simd_shuffle_xor(p3, off);
        }
        if (lane == 0) {
            grp_sum[0][g] = p0;
            if (cnt > 1) grp_sum[1][g] = p1;
            if (cnt > 2) grp_sum[2][g] = p2;
            if (cnt > 3) grp_sum[3][g] = p3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(lid) < cnt) {
        const int r = int(lid);
        float total = 0.0f;
        for (int g = 0; g < NG; ++g) total += grp_sum[r][g];
        out[ulong(row0 + r) * ulong(p.n) + ulong(col)] = tf_wo_round(total);
    }
}
