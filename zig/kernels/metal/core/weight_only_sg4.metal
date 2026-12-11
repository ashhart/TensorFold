
// Metal 3 simdgroup_matrix BM=16, BN=64, BK=32 tiled 4-bit affine (mlx4) GEMM for Fast Mode prefill (rows >= 16).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_mlx4_gemm_sg(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int sg = int(lid >> 5);
    const int row0 = int(group.y) * 16;
    const int col0 = int(group.x) * 64;
    if (row0 >= p.rows || col0 >= p.n) return;

    const int K = p.k;
    const int N = p.n;
    const int G = K >> 6;
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;

    threadgroup half As[16][40];
    threadgroup half Bs[32][72];
    threadgroup float Cs[16][64];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row = int(lid >> 3);
    const int a_col = int(lid & 7u) * 4;
    const int b_n   = int(lid & 63u);
    const int b_kh  = int(lid >> 6) * 16;
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;
    const bool row_valid = (row0 + a_row) < p.rows;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (row_valid) {
            const device ushort* xp = x + ulong(row0 + a_row) * ulong(K) + ulong(k0 + a_col);
            As[a_row][a_col + 0] = half(tf_wo_bf(xp[0]));
            As[a_row][a_col + 1] = half(tf_wo_bf(xp[1]));
            As[a_row][a_col + 2] = half(tf_wo_bf(xp[2]));
            As[a_row][a_col + 3] = half(tf_wo_bf(xp[3]));
        } else {
            As[a_row][a_col + 0] = half(0.0f);
            As[a_row][a_col + 1] = half(0.0f);
            As[a_row][a_col + 2] = half(0.0f);
            As[a_row][a_col + 3] = half(0.0f);
        }

        if (col_valid) {
            const int g = k0 >> 6;
            const float sv = tf_wo_bf(sc[ulong(col_b) * ulong(G) + ulong(g)]);
            const float bv = tf_wo_bf(bi[ulong(col_b) * ulong(G) + ulong(g)]);
            const device uchar* wp = w + ulong(col_b) * ulong(K >> 1) + ulong((k0 + b_kh) >> 1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uchar byte = wp[j];
                Bs[b_kh + j * 2 + 0][b_n] = half(fma(float(byte & 15u), sv, bv));
                Bs[b_kh + j * 2 + 1][b_n] = half(fma(float(byte >> 4), sv, bv));
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) Bs[b_kh + kk][b_n] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int n_off = sg * 16;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[0][ks], 40);
            simdgroup_load(a1, &As[8][ks], 40);
            simdgroup_load(b0, &Bs[ks][n_off + 0], 72);
            simdgroup_load(b1, &Bs[ks][n_off + 8], 72);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_off = sg * 16;
    simdgroup_store(acc00, &Cs[0][n_off + 0], 64);
    simdgroup_store(acc01, &Cs[0][n_off + 8], 64);
    simdgroup_store(acc10, &Cs[8][n_off + 0], 64);
    simdgroup_store(acc11, &Cs[8][n_off + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int out_row = int(lid >> 3);
    const int out_col = int(lid & 7u) * 8;
    if (row0 + out_row < p.rows) {
        device ushort* dst = out + ulong(row0 + out_row) * ulong(N) + ulong(col0 + out_col);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (col0 + out_col + j < N) dst[j] = tf_wo_round(Cs[out_row][out_col + j]);
    }
}

// Metal 3 simdgroup_matrix BM=32, BN=64, BK=32 tiled 4-bit affine (mlx4) GEMM for Fast Mode prefill (rows >= 32).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_mlx4_gemm_sg32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int sg = int(lid >> 5);
    const int sg_m = (sg >> 1) * 16;
    const int sg_n = (sg & 1) * 32;
    const int row0 = int(group.y) * 32;
    const int col0 = int(group.x) * 64;
    if (row0 >= p.rows || col0 >= p.n) return;

    const int K = p.k;
    const int N = p.n;
    const int G = K >> 6;
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;

    threadgroup half As[32][40];
    threadgroup half Bs[32][72];
    threadgroup float Cs[32][64];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row0 = int(lid >> 2);
    const int a_col0 = int(lid & 3u) * 8;
    const bool a_valid = (row0 + a_row0) < p.rows;

    const int b_n  = int(lid & 63u);
    const int b_kh = int(lid >> 6) * 16;
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (a_valid) {
            const device ushort* xp = x + ulong(row0 + a_row0) * ulong(K) + ulong(k0 + a_col0);
            #pragma unroll
            for (int j = 0; j < 8; ++j) As[a_row0][a_col0 + j] = half(tf_wo_bf(xp[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) As[a_row0][a_col0 + j] = half(0.0f);
        }

        if (col_valid) {
            const int g = k0 >> 6;
            const float sv = tf_wo_bf(sc[ulong(col_b) * ulong(G) + ulong(g)]);
            const float bv = tf_wo_bf(bi[ulong(col_b) * ulong(G) + ulong(g)]);
            const device uchar* wp = w + ulong(col_b) * ulong(K >> 1) + ulong((k0 + b_kh) >> 1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uchar byte = wp[j];
                Bs[b_kh + j * 2 + 0][b_n] = half(fma(float(byte & 15u), sv, bv));
                Bs[b_kh + j * 2 + 1][b_n] = half(fma(float(byte >> 4), sv, bv));
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) Bs[b_kh + kk][b_n] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &As[sg_m + 0][ks], 40);
            simdgroup_load(a1, &As[sg_m + 8][ks], 40);
            simdgroup_load(b0, &Bs[ks][sg_n + 0], 72);
            simdgroup_load(b1, &Bs[ks][sg_n + 8], 72);
            simdgroup_load(b2, &Bs[ks][sg_n + 16], 72);
            simdgroup_load(b3, &Bs[ks][sg_n + 24], 72);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &Cs[sg_m + 0][sg_n + 0], 64);
    simdgroup_store(acc01, &Cs[sg_m + 0][sg_n + 8], 64);
    simdgroup_store(acc02, &Cs[sg_m + 0][sg_n + 16], 64);
    simdgroup_store(acc03, &Cs[sg_m + 0][sg_n + 24], 64);
    simdgroup_store(acc10, &Cs[sg_m + 8][sg_n + 0], 64);
    simdgroup_store(acc11, &Cs[sg_m + 8][sg_n + 8], 64);
    simdgroup_store(acc12, &Cs[sg_m + 8][sg_n + 16], 64);
    simdgroup_store(acc13, &Cs[sg_m + 8][sg_n + 24], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int out_row = int(lid >> 2);
    const int out_col = int(lid & 3u) * 16;
    if (row0 + out_row < p.rows) {
        device ushort* dst = out + ulong(row0 + out_row) * ulong(N) + ulong(col0 + out_col);
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (col0 + out_col + j < N) dst[j] = tf_wo_round(Cs[out_row][out_col + j]);
    }
}

// Metal 3 simdgroup_matrix BM=64, BN=64, BK=64 tiled 4-bit affine (mlx4) GEMM for rows >= 64.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_wo_mlx4_gemm_sg64(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    (void)repetition;
    const int sg = int(lid >> 5);
    const int sg_m = (sg >> 1) * 16;
    const int sg_n = (sg & 1) * 32;
    const int row0 = int(group.y) * 64;
    const int col0 = int(group.x) * 64;
    if (row0 >= p.rows || col0 >= p.n) return;

    const int K = p.k;
    const int N = p.n;
    const int G = K >> 6;
    const device ushort* sc = (const device ushort*)s;
    const device ushort* bi = (const device ushort*)b;

    threadgroup union {
        struct {
            half As[64][72];
            half Bs[64][72];
        } ab;
        float Cs[32][64];
    } tg;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row = int(lid >> 2);
    const int a_col = int(lid & 3u) * 16;
    const bool a_valid = (row0 + a_row) < p.rows;

    const int b_n = int(lid >> 2);
    const int b_k = int(lid & 3u) * 16;
    const int col_b = col0 + b_n;
    const bool col_valid = col_b < N;

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (a_valid) {
            const device ushort* xp = x + ulong(row0 + a_row) * ulong(K) + ulong(k0 + a_col);
            #pragma unroll
            for (int j = 0; j < 16; ++j) tg.ab.As[a_row][a_col + j] = half(tf_wo_bf(xp[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) tg.ab.As[a_row][a_col + j] = half(0.0f);
        }

        if (col_valid) {
            const int g = k0 >> 6;
            const float sv = tf_wo_bf(sc[ulong(col_b) * ulong(G) + ulong(g)]);
            const float bv = tf_wo_bf(bi[ulong(col_b) * ulong(G) + ulong(g)]);
            const device uchar* wp = w + ulong(col_b) * ulong(K >> 1) + ulong((k0 + b_k) >> 1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uchar byte = wp[j];
                tg.ab.Bs[b_n][b_k + j * 2 + 0] = half(fma(float(byte & 15u), sv, bv));
                tg.ab.Bs[b_n][b_k + j * 2 + 1] = half(fma(float(byte >> 4), sv, bv));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) tg.ab.Bs[b_n][b_k + j] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &tg.ab.As[sg_m + 0][ks], 72);
            simdgroup_load(a1, &tg.ab.As[sg_m + 8][ks], 72);
            simdgroup_load(b0, &tg.ab.Bs[sg_n + 0][ks], 72, ulong2(0, 0), true);
            simdgroup_load(b1, &tg.ab.Bs[sg_n + 8][ks], 72, ulong2(0, 0), true);
            simdgroup_load(b2, &tg.ab.Bs[sg_n + 16][ks], 72, ulong2(0, 0), true);
            simdgroup_load(b3, &tg.ab.Bs[sg_n + 24][ks], 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int out_r = int(lid >> 3);
    const int out_c = int(lid & 7u) * 8;

    if (sg < 4) {
        simdgroup_store(acc00, &tg.Cs[sg_m + 0][sg_n + 0], 64);
        simdgroup_store(acc01, &tg.Cs[sg_m + 0][sg_n + 8], 64);
        simdgroup_store(acc02, &tg.Cs[sg_m + 0][sg_n + 16], 64);
        simdgroup_store(acc03, &tg.Cs[sg_m + 0][sg_n + 24], 64);
        simdgroup_store(acc10, &tg.Cs[sg_m + 8][sg_n + 0], 64);
        simdgroup_store(acc11, &tg.Cs[sg_m + 8][sg_n + 8], 64);
        simdgroup_store(acc12, &tg.Cs[sg_m + 8][sg_n + 16], 64);
        simdgroup_store(acc13, &tg.Cs[sg_m + 8][sg_n + 24], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + out_r < p.rows) {
        device ushort* dst = out + ulong(row0 + out_r) * ulong(N) + ulong(col0 + out_c);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (col0 + out_c + j < N) dst[j] = tf_wo_round(tg.Cs[out_r][out_c + j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg >= 4) {
        simdgroup_store(acc00, &tg.Cs[sg_m - 32 + 0][sg_n + 0], 64);
        simdgroup_store(acc01, &tg.Cs[sg_m - 32 + 0][sg_n + 8], 64);
        simdgroup_store(acc02, &tg.Cs[sg_m - 32 + 0][sg_n + 16], 64);
        simdgroup_store(acc03, &tg.Cs[sg_m - 32 + 0][sg_n + 24], 64);
        simdgroup_store(acc10, &tg.Cs[sg_m - 32 + 8][sg_n + 0], 64);
        simdgroup_store(acc11, &tg.Cs[sg_m - 32 + 8][sg_n + 8], 64);
        simdgroup_store(acc12, &tg.Cs[sg_m - 32 + 8][sg_n + 16], 64);
        simdgroup_store(acc13, &tg.Cs[sg_m - 32 + 8][sg_n + 24], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 + 32 + out_r < p.rows) {
        device ushort* dst = out + ulong(row0 + 32 + out_r) * ulong(N) + ulong(col0 + out_c);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (col0 + out_c + j < N) dst[j] = tf_wo_round(tg.Cs[out_r][out_c + j]);
    }
}

#undef TF_MLX4_CODE
