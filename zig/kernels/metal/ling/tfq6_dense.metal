// Ling's dense TFQ6 decoders over the shared kernels' pieces. Uniform-rate A16 matrices of one expert only.

// ROWS rows of a 128-row block, TILES 16-row tiles a simdgroup sharing input loads; sums run as in the m1 kernel.
template <uint FIXED_RATE, uint ROWS, uint TILES>
inline void tf_ling_tfq6_tiles_a16(
    const device uint* W_rb, uint tw, uint r2, const device half* sc_row, float unit,
    const device float* X, uint k, uint n_bc, ushort sg, ushort lane, threadgroup float* sm_out
) {
    const uint col8 = (uint(lane) & 1u) * 8u;
    float acc[TILES][ROWS];
    TFQ6_UNROLL for (uint t = 0u; t < TILES; ++t) TFQ6_UNROLL for (uint m = 0u; m < ROWS; ++m) acc[t][m] = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        const device uint* blk = W_rb + ulong(bc) * (64ul * ulong(tw));
        float bacc[TILES][ROWS];
        TFQ6_UNROLL for (uint t = 0u; t < TILES; ++t) TFQ6_UNROLL for (uint m = 0u; m < ROWS; ++m) bacc[t][m] = 0.0f;
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0[TILES], w1[TILES];
            TFQ6_UNROLL for (uint t = 0u; t < TILES; ++t)
                tfq6_decode_lane8<FIXED_RATE>(blk + ulong(8u * tc8 + sg * TILES + t) * ulong(tw), r2, lane, w0[t], w1[t]);
            const uint xoff = bc * 128u + tc8 * 16u + col8;
            TFQ6_UNROLL for (uint m = 0u; m < ROWS; ++m) {
                const device float4* xp = reinterpret_cast<const device float4*>(X + ulong(m) * k + xoff);
                const float4 x0 = xp[0], x1 = xp[1];
                TFQ6_UNROLL for (uint t = 0u; t < TILES; ++t) bacc[t][m] = tfq6_fma8_exact(w0[t], w1[t], x0, x1, bacc[t][m]);
            }
        }
        const float fsc = float(sc_row[bc]) * unit;
        TFQ6_UNROLL for (uint t = 0u; t < TILES; ++t)
            TFQ6_UNROLL for (uint m = 0u; m < ROWS; ++m) acc[t][m] = fma(bacc[t][m], fsc, acc[t][m]);
    }
    TFQ6_UNROLL for (uint t = 0u; t < TILES; ++t) TFQ6_UNROLL for (uint m = 0u; m < ROWS; ++m) {
        const float v = acc[t][m] + simd_shuffle_xor(acc[t][m], 1);
        if ((lane & 1u) == 0u) sm_out[m * 128u + (uint(sg) * TILES + t) * 16u + (uint(lane) >> 1)] = v;
    }
}

// Up to 8 rows a threadgroup of 128 threads: four simdgroups, two tiles each. Uniform rates; the m1 kernel's sums.
template <uint FIXED_RATE>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_tfq6_rows_impl(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device float* X_rot         [[buffer(2)]],
    device bfloat* OUT                [[buffer(3)]],
    const device half* sv             [[buffer(4)]],
    constant Tfq6Params& P            [[buffer(7)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort n_sg                       [[simdgroups_per_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x, m0 = gid.y * 8u, n_rb = P.n >> 7, n_bc = P.k >> 7;
    if (rb >= n_rb || m0 >= P.rows || n_sg != 4u) return;
    const uint nb = min(8u, P.rows - m0);
    const uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : P.rate_x2, tw = 4u * r2;
    const device uint* W_rb = W + ulong(rb) * n_bc * (64ul * ulong(tw));
    const device half* sc_row = scales + ulong(rb) * n_bc;
    const device float* X_e = X_rot + ulong(m0) * P.k;
    threadgroup float sm_out[8 * 128]; // 4 KiB TG SRAM

    // the row count is a constant of each arm: a test in the inner loop costs more than the products
#define TF_LING_ROWS_ARM(R) \
    case R: tf_ling_tfq6_tiles_a16<FIXED_RATE, R, 2u>(W_rb, tw, r2, sc_row, tfq6_unit_f32(r2), X_e, P.k, n_bc, sg, lane, sm_out); break;
    switch (nb) {
        TF_LING_ROWS_ARM(1u) TF_LING_ROWS_ARM(2u) TF_LING_ROWS_ARM(3u) TF_LING_ROWS_ARM(4u)
        TF_LING_ROWS_ARM(5u) TF_LING_ROWS_ARM(6u) TF_LING_ROWS_ARM(7u) TF_LING_ROWS_ARM(8u)
    }
#undef TF_LING_ROWS_ARM

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = sg; m < nb; m += n_sg) {
        const threadgroup float* ys = sm_out + m * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        const uint r0 = rb * 128u;
        if (P.has_sv != 0u) {
            const device half* svp = sv + P.row_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        tfq6_store4_padded(OUT + ulong(m0 + m) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
}

// The shared one-row kernel at 6 bits a weight, the rate of Ling's dense matrices.
template [[host_name("tfq6_decode_m1_a16_bf16_r12")]] [[kernel]] decltype(tfq6_decode_m1_a16_impl<12u, bfloat>) tfq6_decode_m1_a16_impl<12u, bfloat>;

template [[host_name("tf_ling_tfq6_rows_a16_bf16")]]     [[kernel]] decltype(tf_ling_tfq6_rows_impl<0u>)  tf_ling_tfq6_rows_impl<0u>;
template [[host_name("tf_ling_tfq6_rows_a16_bf16_r6")]]  [[kernel]] decltype(tf_ling_tfq6_rows_impl<6u>)  tf_ling_tfq6_rows_impl<6u>;
template [[host_name("tf_ling_tfq6_rows_a16_bf16_r7")]]  [[kernel]] decltype(tf_ling_tfq6_rows_impl<7u>)  tf_ling_tfq6_rows_impl<7u>;
template [[host_name("tf_ling_tfq6_rows_a16_bf16_r8")]]  [[kernel]] decltype(tf_ling_tfq6_rows_impl<8u>)  tf_ling_tfq6_rows_impl<8u>;
template [[host_name("tf_ling_tfq6_rows_a16_bf16_r12")]] [[kernel]] decltype(tf_ling_tfq6_rows_impl<12u>) tf_ling_tfq6_rows_impl<12u>;

// One 16-row tile a threadgroup: simdgroups share its blocks, whose sums are folded in order as in the m1 kernel.
template <uint FIXED_RATE, uint ROWS>
inline void tf_ling_tfq6_split_blocks(
    const device uint* blk0, uint tw, uint r2, const device float* X, uint k, uint n_bc, uint bc0, uint bc1, ushort lane, threadgroup float* sums
) {
    const uint col8 = (uint(lane) & 1u) * 8u;
    for (uint bc = bc0; bc < bc1; ++bc) {
        float b[ROWS];
        TFQ6_UNROLL for (uint m = 0u; m < ROWS; ++m) b[m] = 0.0f;
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<FIXED_RATE>(blk0 + (ulong(bc) * 64ul + 8u * tc8) * ulong(tw), r2, lane, w0, w1);
            const uint xoff = bc * 128u + tc8 * 16u + col8;
            TFQ6_UNROLL for (uint m = 0u; m < ROWS; ++m) {
                const device float4* xp = reinterpret_cast<const device float4*>(X + ulong(m) * k + xoff);
                b[m] = tfq6_fma8_exact(w0, w1, xp[0], xp[1], b[m]);
            }
        }
        TFQ6_UNROLL for (uint m = 0u; m < ROWS; ++m) sums[(m * n_bc + bc) * 32u + lane] = b[m];
    }
}

// Uniform rates only. Writes FP32 rows of P.n rotated values; tf_ling_tfq6_split_out_a16_bf16 finishes them.
template <uint FIXED_RATE>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_tfq6_split_impl(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device float* X_rot         [[buffer(2)]],
    device float* OUT                 [[buffer(3)]],
    constant Tfq6Params& P            [[buffer(7)]],
    threadgroup float* sums           [[threadgroup(0)]],
    uint tile                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort n_sg                       [[simdgroups_per_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    const uint n_bc = P.k >> 7, rb = tile >> 3;
    if (rb >= (P.n >> 7) || P.rows == 0u || P.rows > 8u) return;
    const uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : P.rate_x2, tw = 4u * r2;
    const device uint* blk0 = W + (ulong(rb) * n_bc * 64ul + (tile & 7u)) * ulong(tw);
    const uint bc0 = uint(sg) * n_bc / n_sg, bc1 = (uint(sg) + 1u) * n_bc / n_sg;
#define TFQ6_SPLIT_ARM(R) case R: tf_ling_tfq6_split_blocks<FIXED_RATE, R>(blk0, tw, r2, X_rot, P.k, n_bc, bc0, bc1, lane, sums); break;
    switch (P.rows) {
        TFQ6_SPLIT_ARM(1u) TFQ6_SPLIT_ARM(2u) TFQ6_SPLIT_ARM(3u) TFQ6_SPLIT_ARM(4u)
        TFQ6_SPLIT_ARM(5u) TFQ6_SPLIT_ARM(6u) TFQ6_SPLIT_ARM(7u) TFQ6_SPLIT_ARM(8u)
    }
#undef TFQ6_SPLIT_ARM
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half* sc_row = scales + ulong(rb) * n_bc;
    const float unit = tfq6_unit_f32(r2);
    for (uint m = sg; m < P.rows; m += n_sg) {
        float acc = 0.0f;
        for (uint bc = 0u; bc < n_bc; ++bc) acc = fma(sums[(m * n_bc + bc) * 32u + lane], float(sc_row[bc]) * unit, acc);
        acc += simd_shuffle_xor(acc, 1);
        if ((lane & 1u) == 0u) OUT[ulong(m) * P.n + tile * 16u + (uint(lane) >> 1)] = acc;
    }
}

template <typename T_OUT>
kernel void tf_ling_tfq6_split_out_impl(
    const device float* Y             [[buffer(0)]],
    device T_OUT* OUT                 [[buffer(1)]],
    const device half* sv             [[buffer(2)]],
    constant Tfq6Params& P            [[buffer(3)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    const uint r0 = gid.x * 128u;
    if (r0 >= P.n || gid.y >= P.rows) return;
    const device float* ys = Y + ulong(gid.y) * P.n + r0;
    float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
    tfq6_fwht128_simd4(v, lane);
    if (P.has_sv != 0u) {
        const device half* svp = sv + P.row_off + r0;
        v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
    }
    tfq6_store4_padded(OUT + ulong(gid.y) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
}

template [[host_name("tf_ling_tfq6_split_a16")]]     [[kernel]] decltype(tf_ling_tfq6_split_impl<0u>)      tf_ling_tfq6_split_impl<0u>;
template [[host_name("tf_ling_tfq6_split_a16_r12")]] [[kernel]] decltype(tf_ling_tfq6_split_impl<12u>)     tf_ling_tfq6_split_impl<12u>;
template [[host_name("tf_ling_tfq6_split_out_a16_bf16")]]   [[kernel]] decltype(tf_ling_tfq6_split_out_impl<bfloat>)     tf_ling_tfq6_split_out_impl<bfloat>;
