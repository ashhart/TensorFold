
// Fused RMSNorm + optional residual add + su + FWHT-128 -> FP32 X_ROT for A16 grouped projections.
kernel void tfq6_rmsnorm_fwht128_a16(
    device bfloat* H              [[buffer(0)]],
    const device bfloat* DELTA    [[buffer(1)]],
    const device bfloat* NORM_W   [[buffer(2)]],
    const device half* SU         [[buffer(3)]],
    device bfloat* NORMED_OUT     [[buffer(4)]],
    device float* X_ROT           [[buffer(5)]],
    constant Tfq6RmsNormParams& P [[buffer(6)]],
    uint row                      [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    if (row >= P.rows) return;
    uint n_bc = P.k >> 7;
    device bfloat* hr = H + ulong(row) * P.ldx;
    const device bfloat* dr = DELTA + ulong(row) * P.ldx;
    device bfloat* nr = NORMED_OUT + ulong(row) * P.orig_k;
    device float* xr_row = X_ROT + ulong(row) * P.k;

    float sq = 0.0f;
    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        uint i0 = c0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
        if (P.has_res != 0u) {
            if (i0 < P.orig_k) { bfloat v = bfloat(float(hr[i0]) + float(dr[i0])); hr[i0] = v; float f = float(v); sq = fma(f, f, sq); }
            if (i1 < P.orig_k) { bfloat v = bfloat(float(hr[i1]) + float(dr[i1])); hr[i1] = v; float f = float(v); sq = fma(f, f, sq); }
            if (i2 < P.orig_k) { bfloat v = bfloat(float(hr[i2]) + float(dr[i2])); hr[i2] = v; float f = float(v); sq = fma(f, f, sq); }
            if (i3 < P.orig_k) { bfloat v = bfloat(float(hr[i3]) + float(dr[i3])); hr[i3] = v; float f = float(v); sq = fma(f, f, sq); }
        } else {
            if (i0 < P.orig_k) { float f = float(hr[i0]); sq = fma(f, f, sq); }
            if (i1 < P.orig_k) { float f = float(hr[i1]); sq = fma(f, f, sq); }
            if (i2 < P.orig_k) { float f = float(hr[i2]); sq = fma(f, f, sq); }
            if (i3 < P.orig_k) { float f = float(hr[i3]); sq = fma(f, f, sq); }
        }
    }
    sq = simd_sum(sq);
    threadgroup float sg_sq[8];
    if (lane == 0u) sg_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? sg_sq[lane] : 0.0f);
        if (lane == 0u) sg_sq[0] = rsqrt(tot / float(P.orig_k) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sq[0];

    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        uint i0 = c0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
        float4 v = float4(
            (i0 < P.orig_k) ? (float(hr[i0]) * inv_rms * float(NORM_W[i0])) : 0.0f,
            (i1 < P.orig_k) ? (float(hr[i1]) * inv_rms * float(NORM_W[i1])) : 0.0f,
            (i2 < P.orig_k) ? (float(hr[i2]) * inv_rms * float(NORM_W[i2])) : 0.0f,
            (i3 < P.orig_k) ? (float(hr[i3]) * inv_rms * float(NORM_W[i3])) : 0.0f
        );
        if (P.round_norm_bf16 != 0u || P.write_normed != 0u) {
            bfloat y0 = bfloat(v.x), y1 = bfloat(v.y), y2 = bfloat(v.z), y3 = bfloat(v.w);
            if (P.write_normed != 0u) {
                if (i0 < P.orig_k) nr[i0] = y0;
                if (i1 < P.orig_k) nr[i1] = y1;
                if (i2 < P.orig_k) nr[i2] = y2;
                if (i3 < P.orig_k) nr[i3] = y3;
            }
            if (P.round_norm_bf16 != 0u) {
                v = float4(float(y0), float(y1), float(y2), float(y3));
            }
        }
        if (P.has_su != 0u) {
            uint cs = P.k_off + c0;
            v *= float4(float(SU[cs + lane]), float(SU[cs + lane + 32u]), float(SU[cs + lane + 64u]), float(SU[cs + lane + 96u]));
        }
        tfq6_fwht128_simd4(v, lane);
        device float* dst = xr_row + c0;
        dst[lane]       = v.x;
        dst[lane + 32u] = v.y;
        dst[lane + 64u] = v.z;
        dst[lane + 96u] = v.w;
    }
}

// ============================================================================

// 2. Standalone Input su + FWHT-128 (+ Dynamic A8 INT8 Quant) Kernels

//    Grid: threadgroups(P.k / 128, P.rows, max(1u, P.n_experts)) of 32 threads.

// ============================================================================
template <typename T_IN>
kernel void tfq6_fwht128_x_a16_impl(
    const device T_IN* X       [[buffer(0)]],
    const device half* su      [[buffer(1)]],
    device float* X_rot        [[buffer(2)]],
    constant Tfq6Params& P     [[buffer(3)]],
    uint3 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint bc = gid.x, row = gid.y, e = gid.z;
    uint c0 = bc * 128u;
    uint ne = max(1u, P.n_experts);
    if (row >= P.rows || c0 >= P.k || e >= ne) return;
    ulong src_off = (ulong(e) * P.rows + row) * P.ldx;
    float4 v = tfq6_load4_padded(X + src_off, c0, P.orig_k, lane);
    if (P.has_su != 0u) {
        const device half* sp = su + ulong(e) * P.k + P.k_off + c0;
        v *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    tfq6_fwht128_simd4(v, lane);
    device float* dst = X_rot + (ulong(e) * P.rows + row) * P.k + c0;
    dst[lane]       = v.x;
    dst[lane + 32u] = v.y;
    dst[lane + 64u] = v.z;
    dst[lane + 96u] = v.w;
}

template <typename T_IN>
kernel void tfq6_fwht128_x_a8_impl(
    const device T_IN* X       [[buffer(0)]],
    const device half* su      [[buffer(1)]],
    device int8_t* X_i8        [[buffer(2)]],
    device float* X_sc         [[buffer(3)]],
    constant Tfq6Params& P     [[buffer(4)]],
    uint3 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint bc = gid.x, row = gid.y, e = gid.z;
    uint c0 = bc * 128u;
    uint ne = max(1u, P.n_experts);
    if (row >= P.rows || c0 >= P.k || e >= ne) return;
    ulong src_off = (ulong(e) * P.rows + row) * P.ldx;
    float4 v = tfq6_load4_padded(X + src_off, c0, P.orig_k, lane);
    if (P.has_su != 0u) {
        const device half* sp = su + ulong(e) * P.k + P.k_off + c0;
        v *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    tfq6_fwht128_simd4(v, lane);
    float amax = simd_max(max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    ulong dst_off = (ulong(e) * P.rows + row) * P.k + c0;
    device int8_t* dst = X_i8 + dst_off;
    dst[lane]       = int8_t(clamp(rint(v.x * inv_sc), -127.0f, 127.0f));
    dst[lane + 32u] = int8_t(clamp(rint(v.y * inv_sc), -127.0f, 127.0f));
    dst[lane + 64u] = int8_t(clamp(rint(v.z * inv_sc), -127.0f, 127.0f));
    dst[lane + 96u] = int8_t(clamp(rint(v.w * inv_sc), -127.0f, 127.0f));
    if (lane == 0u) X_sc[(ulong(e) * P.rows + row) * (P.k >> 7) + bc] = sc;
}

template [[host_name("tfq6_fwht128_x_a16_bf16")]] [[kernel]] decltype(tfq6_fwht128_x_a16_impl<bfloat>) tfq6_fwht128_x_a16_impl<bfloat>;
template [[host_name("tfq6_fwht128_x_a16_f16")]]  [[kernel]] decltype(tfq6_fwht128_x_a16_impl<half>)   tfq6_fwht128_x_a16_impl<half>;
template [[host_name("tfq6_fwht128_x_a16_f32")]]  [[kernel]] decltype(tfq6_fwht128_x_a16_impl<float>)  tfq6_fwht128_x_a16_impl<float>;
template [[host_name("tfq6_fwht128_x_a8_bf16")]]  [[kernel]] decltype(tfq6_fwht128_x_a8_impl<bfloat>)  tfq6_fwht128_x_a8_impl<bfloat>;
template [[host_name("tfq6_fwht128_x_a8_f16")]]   [[kernel]] decltype(tfq6_fwht128_x_a8_impl<half>)    tfq6_fwht128_x_a8_impl<half>;
template [[host_name("tfq6_fwht128_x_a8_f32")]]   [[kernel]] decltype(tfq6_fwht128_x_a8_impl<float>)   tfq6_fwht128_x_a8_impl<float>;

// ============================================================================

// 3. Super-Block 2D Dequantization Kernel (`tfq6_dequant_f32`)

//    Decodes all 10 rates (and mixed rowblk) + 2D FWHT-128 + sv/su -> FP32 [orig_n, orig_k].

//    Grid: threadgroups(P.n / 128, P.k / 128, 1) of 256 threads (8 simdgroups).

// ============================================================================
kernel void tfq6_dequant_f32(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device half* su             [[buffer(2)]],
    const device half* sv             [[buffer(3)]],
    const device uchar* rb_rates      [[buffer(4)]],
    const device ulong* rb_woffs      [[buffer(5)]],
    device float* W_OUT               [[buffer(6)]],
    constant Tfq6Params& P            [[buffer(7)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, bc = gid.y;
    uint n_rb = P.n >> 7, n_bc = P.k >> 7;
    if (rb >= n_rb || bc >= n_bc) return;

    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_dense_rb(W, rb_rates, rb_woffs, P, rb, 0u, n_rb, n_bc, r2);
    uint tw = 4u * r2;
    ulong blk_w = ulong(bc) * (64ul * ulong(tw));
    float sc_u = float(scales[ulong(rb) * n_bc + bc]) * tfq6_unit_f32(r2);

    // 16 KiB TG SRAM holds 128x128 int8 -> transform rows -> transform cols -> write FP32.

    // To stay <= 32 KiB TG SRAM (128*128*4 = 64 KiB exceeds 32 KiB!), decode into int8_t sm_b[16384]

    // (16 KiB), run 1D row FWHT-128 into int16_t sm_r[16384]? Max row FWHT of int8 in [-125,125] is

    // 128 * 125 = 16,000 <= 32,767 -> FITS EXACTLY IN signed short (`int16_t`) with ZERO overflow!!
    threadgroup short sm_r[128 * 128]; // 32 KiB exact (max |val| = 16000 <= 32767)!

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
        char4 w0, w1;
        tfq6_decode_lane8<0u>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
        threadgroup short* dst = sm_r + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
        dst[0] = short(w0.x); dst[1] = short(w0.y); dst[2] = short(w0.z); dst[3] = short(w0.w);
        dst[4] = short(w1.x); dst[5] = short(w1.y); dst[6] = short(w1.z); dst[7] = short(w1.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Row-wise unnormalized integer FWHT-128 (exact, |val| <= 16000 <= 32767)
    for (uint r = uint(sg); r < 128u; r += 8u) {
        threadgroup short* row = sm_r + r * 128u;
        int4 v = int4(int(row[lane]), int(row[lane + 32u]), int(row[lane + 64u]), int(row[lane + 96u]));
        TFQ6_UNROLL for (ushort d = 1; d <= 16; d <<= 1) {
            int4 o = simd_shuffle_xor(v, d);
            v = ((lane & d) == 0u) ? (v + o) : (o - v);
        }
        int a0 = v.x + v.y, b0 = v.x - v.y;
        int a1 = v.z + v.w, b1 = v.z - v.w;
        row[lane]       = short(a0 + a1);
        row[lane + 32u] = short(b0 + b1);
        row[lane + 64u] = short(a0 - a1);
        row[lane + 96u] = short(b0 - b1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Column-wise unnormalized integer FWHT-128 + exact 1/128 scale + sv * su -> W_OUT
    float sc_u_inv = sc_u * 0.0078125f; // exact 1 / 128
    uint r0 = rb * 128u, c0 = bc * 128u;
    for (uint c = uint(sg); c < 128u; c += 8u) {
        uint gc = c0 + c;
        if (gc >= P.orig_k) continue;
        float su_val = (P.has_su != 0u) ? float(su[P.k_off + gc]) : 1.0f;
        int4 v = int4(
            int(sm_r[(uint(lane) +  0u) * 128u + c]),
            int(sm_r[(uint(lane) + 32u) * 128u + c]),
            int(sm_r[(uint(lane) + 64u) * 128u + c]),
            int(sm_r[(uint(lane) + 96u) * 128u + c])
        );
        TFQ6_UNROLL for (ushort d = 1; d <= 16; d <<= 1) {
            int4 o = simd_shuffle_xor(v, d);
            v = ((lane & d) == 0u) ? (v + o) : (o - v);
        }
        int a0 = v.x + v.y, b0 = v.x - v.y;
        int a1 = v.z + v.w, b1 = v.z - v.w;
        float4 fv = float4(float(a0 + a1), float(b0 + b1), float(a0 - a1), float(b0 - b1)) * (sc_u_inv * su_val);
        if (P.has_sv != 0u) {
            uint rs = P.row_off + r0;
            fv *= float4(float(sv[rs + lane]), float(sv[rs + lane + 32u]), float(sv[rs + lane + 64u]), float(sv[rs + lane + 96u]));
        }
        uint gr0 = r0 + uint(lane);
        if (gr0 +  0u < P.orig_n) W_OUT[ulong(gr0 +  0u) * P.ldo + gc] = fv.x;
        if (gr0 + 32u < P.orig_n) W_OUT[ulong(gr0 + 32u) * P.ldo + gc] = fv.y;
        if (gr0 + 64u < P.orig_n) W_OUT[ulong(gr0 + 64u) * P.ldo + gc] = fv.z;
        if (gr0 + 96u < P.orig_n) W_OUT[ulong(gr0 + 96u) * P.ldo + gc] = fv.w;
    }
}

// ============================================================================

// 4. Dense A16 Solo Decode (M=1, 512B TG SRAM) & Batched MTP/Prefill (0 Bit Diffs!)

//    Grid:

//      M=1 : threadgroups(P.n / 128, 1, max(1u, P.n_experts)) of 256 threads

//      M>1 : threadgroups(P.n / 128, (P.rows + 7) / 8, max(1u, P.n_experts)) of 256 threads

// ============================================================================
template <uint FIXED_RATE, typename T_OUT>
kernel void tfq6_decode_m1_a16_impl(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device float* X_rot         [[buffer(2)]],
    device T_OUT* OUT                 [[buffer(3)]],
    const device half* sv             [[buffer(4)]],
    const device uchar* rb_rates      [[buffer(5)]],
    const device ulong* rb_woffs      [[buffer(6)]],
    constant Tfq6Params& P            [[buffer(7)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, e = gid.z;
    uint ne = max(1u, P.n_experts);
    uint n_rb = P.n >> 7, n_bc = P.k >> 7;
    if (rb >= n_rb || e >= ne) return;

    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : 6u;
    const device uint* W_rb = (FIXED_RATE >= 3u)
        ? (W + (ulong(e) * n_rb + rb) * n_bc * (64ul * 4ul * ulong(FIXED_RATE)))
        : tfq6_resolve_dense_rb(W, rb_rates, rb_woffs, P, rb, e, n_rb, n_bc, r2);
    uint tw = (FIXED_RATE >= 3u) ? (4u * FIXED_RATE) : (4u * r2);
    float unit = tfq6_unit_f32((FIXED_RATE >= 3u) ? FIXED_RATE : r2);

    const device half* sc_row = scales + (ulong(e) * n_rb + rb) * n_bc;
    const device float* X_e   = X_rot + ulong(e) * P.k;
    threadgroup float sm_out[128]; // ONLY 512 bytes TG SRAM!

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    float acc = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        const device float* xb = X_e + bc * 128u + col8;
        float bacc = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            const device float4* xp = reinterpret_cast<const device float4*>(xb + tc8 * 16u);
            bacc = tfq6_fma8_exact(w0, w1, xp[0], xp[1], bacc);
        }
        acc = fma(bacc, float(sc_row[bc]) * unit, acc);
    }
    acc += simd_shuffle_xor(acc, 1);
    if ((lane & 1u) == 0u) sm_out[uint(sg) * 16u + row_in_tile] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        uint r0 = rb * 128u;
        if (P.has_sv != 0u) {
            const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        tfq6_store4_padded(OUT + ulong(e) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
}

template <uint FIXED_RATE, typename T_OUT>
kernel void tfq6_decode_mtp_a16_impl(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device float* X_rot         [[buffer(2)]],
    device T_OUT* OUT                 [[buffer(3)]],
    const device half* sv             [[buffer(4)]],
    const device uchar* rb_rates      [[buffer(5)]],
    const device ulong* rb_woffs      [[buffer(6)]],
    constant Tfq6Params& P            [[buffer(7)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, m0 = gid.y * 8u, e = gid.z;
    uint ne = max(1u, P.n_experts);
    uint n_rb = P.n >> 7, n_bc = P.k >> 7;
    if (rb >= n_rb || m0 >= P.rows || e >= ne) return;
    uint nb = min(8u, P.rows - m0);

    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : 6u;
    const device uint* W_rb = (FIXED_RATE >= 3u)
        ? (W + (ulong(e) * n_rb + rb) * n_bc * (64ul * 4ul * ulong(FIXED_RATE)))
        : tfq6_resolve_dense_rb(W, rb_rates, rb_woffs, P, rb, e, n_rb, n_bc, r2);
    uint tw = (FIXED_RATE >= 3u) ? (4u * FIXED_RATE) : (4u * r2);
    float unit = tfq6_unit_f32((FIXED_RATE >= 3u) ? FIXED_RATE : r2);

    const device half* sc_row = scales + (ulong(e) * n_rb + rb) * n_bc;
    const device float* X_e   = X_rot + (ulong(e) * P.rows + m0) * P.k;
    threadgroup float sm_out[8 * 128]; // 4 KiB TG SRAM

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

    if (nb <= 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint bc = 0u; bc < n_bc; ++bc) {
            ulong blk_w = ulong(bc) * (64ul * ulong(tw));
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            #pragma clang loop unroll_count(2)
            for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
                uint xoff = bc * 128u + tc8 * 16u + col8;
                { const device float4* xp = reinterpret_cast<const device float4*>(X_e + xoff);
                  b0 = tfq6_fma8_exact(w0, w1, xp[0], xp[1], b0); }
                if (nb > 1u) { const device float4* xp = reinterpret_cast<const device float4*>(X_e + ulong(P.k) + xoff);
                  b1 = tfq6_fma8_exact(w0, w1, xp[0], xp[1], b1); }
                if (nb > 2u) { const device float4* xp = reinterpret_cast<const device float4*>(X_e + 2ul * ulong(P.k) + xoff);
                  b2 = tfq6_fma8_exact(w0, w1, xp[0], xp[1], b2); }
                if (nb > 3u) { const device float4* xp = reinterpret_cast<const device float4*>(X_e + 3ul * ulong(P.k) + xoff);
                  b3 = tfq6_fma8_exact(w0, w1, xp[0], xp[1], b3); }
            }
            float fsc = float(sc_row[bc]) * unit;
            a0 = fma(b0, fsc, a0);
            if (nb > 1u) a1 = fma(b1, fsc, a1);
            if (nb > 2u) a2 = fma(b2, fsc, a2);
            if (nb > 3u) a3 = fma(b3, fsc, a3);
        }
        a0 += simd_shuffle_xor(a0, 1); if ((lane & 1u) == 0u) sm_out[0u * 128u + uint(sg) * 16u + row_in_tile] = a0;
        if (nb > 1u) { a1 += simd_shuffle_xor(a1, 1); if ((lane & 1u) == 0u) sm_out[1u * 128u + uint(sg) * 16u + row_in_tile] = a1; }
        if (nb > 2u) { a2 += simd_shuffle_xor(a2, 1); if ((lane & 1u) == 0u) sm_out[2u * 128u + uint(sg) * 16u + row_in_tile] = a2; }
        if (nb > 3u) { a3 += simd_shuffle_xor(a3, 1); if ((lane & 1u) == 0u) sm_out[3u * 128u + uint(sg) * 16u + row_in_tile] = a3; }
    } else {
        float acc[8];
        TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;
        for (uint bc = 0u; bc < n_bc; ++bc) {
            ulong blk_w = ulong(bc) * (64ul * ulong(tw));
            float bacc[8];
            TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) bacc[m] = 0.0f;
            for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
                uint xoff = bc * 128u + tc8 * 16u + col8;
                TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
                    if (m < nb) {
                        const device float4* xp = reinterpret_cast<const device float4*>(X_e + ulong(m) * P.k + xoff);
                        bacc[m] = tfq6_fma8_exact(w0, w1, xp[0], xp[1], bacc[m]);
                    }
                }
            }
            float fsc = float(sc_row[bc]) * unit;
            TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
                if (m < nb) acc[m] = fma(bacc[m], fsc, acc[m]);
            }
        }
        TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
            if (m < nb) {
                float v = acc[m] + simd_shuffle_xor(acc[m], 1);
                if ((lane & 1u) == 0u) sm_out[m * 128u + uint(sg) * 16u + row_in_tile] = v;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(sg) < nb) {
        const threadgroup float* ys = sm_out + uint(sg) * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        uint r0 = rb * 128u;
        if (P.has_sv != 0u) {
            const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        tfq6_store4_padded(OUT + (ulong(e) * P.rows + m0 + uint(sg)) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
}

// ============================================================================

// 5. Dense Normative A8 INT8 Kernels:

//    - M=1   : exact int32 register SWAR dot (0 bit diffs vs M=4 & M=64 NAX!)

//    - M=2..8: Metal 4 8x128x128 NAX matmul2d (int8 x int8 -> int32), Metal 3.1 exact int32 fallback

//    - M>=16 : Metal 4 64x128x128 NAX matmul2d (int8 x int8 -> int32), Metal 3.1 exact int32 fallback

// ============================================================================
template <uint FIXED_RATE, typename T_OUT>
kernel void tfq6_decode_m1_a8_impl(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device int8_t* X_i8         [[buffer(2)]],
    const device float* X_sc          [[buffer(3)]],
    device T_OUT* OUT                 [[buffer(4)]],
    const device half* sv             [[buffer(5)]],
    const device uchar* rb_rates      [[buffer(6)]],
    const device ulong* rb_woffs      [[buffer(7)]],
    constant Tfq6Params& P            [[buffer(8)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, e = gid.z;
    uint ne = max(1u, P.n_experts);
    uint n_rb = P.n >> 7, n_bc = P.k >> 7;
    if (rb >= n_rb || e >= ne) return;

    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : 6u;
    const device uint* W_rb = (FIXED_RATE >= 3u)
        ? (W + (ulong(e) * n_rb + rb) * n_bc * (64ul * 4ul * ulong(FIXED_RATE)))
        : tfq6_resolve_dense_rb(W, rb_rates, rb_woffs, P, rb, e, n_rb, n_bc, r2);
    uint tw = (FIXED_RATE >= 3u) ? (4u * FIXED_RATE) : (4u * r2);
    float unit = tfq6_unit_f32((FIXED_RATE >= 3u) ? FIXED_RATE : r2);

    const device half* sc_row = scales + (ulong(e) * n_rb + rb) * n_bc;
    const device int8_t* X_e  = X_i8 + ulong(e) * P.k;
    const device float* Xsc_e = X_sc + ulong(e) * n_bc;
    threadgroup float sm_out[128]; // 512 bytes TG SRAM

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    float acc = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        const device int8_t* xb = X_e + bc * 128u + col8;
        float bacc = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            const device char4* xp = reinterpret_cast<const device char4*>(xb + tc8 * 16u);
            bacc = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bacc);
        }
        // Reduce exact integer dot across lane pair BEFORE float scaling -> matches NAX matmul2d bit-for-bit!
        bacc += simd_shuffle_xor(bacc, 1);
        float wsc = float(sc_row[bc]) * unit;
        if ((lane & 1u) == 0u) {
            acc = fma(bacc, wsc * Xsc_e[bc], acc);
        }
    }
    if ((lane & 1u) == 0u) sm_out[uint(sg) * 16u + row_in_tile] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        uint r0 = rb * 128u;
        if (P.has_sv != 0u) {
            const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        tfq6_store4_padded(OUT + ulong(e) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
}
