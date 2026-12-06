
template <uint FIXED_RATE, typename T_OUT>
kernel void tfq6_decode_mtp_a8_impl(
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
    ushort tid                        [[thread_index_in_threadgroup]],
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
    const device int8_t* X_e  = X_i8 + (ulong(e) * P.rows + m0) * P.k;
    const device float* Xsc_e = X_sc + (ulong(e) * P.rows + m0) * n_bc;

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

#if __METAL_VERSION__ >= 400
    threadgroup Tfq6NaxTg16 tg;       // 16 KiB (sm_b in K-loop, out in epilogue)
    threadgroup int8_t sm_a[8 * 128]; // 1 KiB -> ONLY 17 KiB TG SRAM total!

    constexpr auto desc = matmul2d_descriptor(8, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, 8));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 128));

    auto acc_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    TFQ6_UNROLL for (ushort i = 0; i < acc_coop.get_capacity(); ++i) acc_coop[i] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint rl = uint(tid) >> 5, cl = (uint(tid) & 31u) << 2;
        *reinterpret_cast<threadgroup char4*>(sm_a + rl * 128u + cl) =
            (rl < nb) ? *reinterpret_cast<const device char4*>(X_e + ulong(rl) * P.k + bc * 128u + cl) : char4(0);
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            threadgroup int8_t* bp = tg.sm_b + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
            *reinterpret_cast<threadgroup char4*>(bp)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, c_coop);

        float wsc = float(sc_row[bc]) * unit;
        TFQ6_UNROLL for (ushort i = 0; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) {
                auto idx = c_coop.get_multidimensional_index(i);
                if (uint(idx[1]) < nb) {
                    acc_coop[i] = fma(float(c_coop[i]), wsc * Xsc_e[ulong(idx[1]) * n_bc + bc], acc_coop[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(tg.out, dextents<int32_t, 2>(128, 8));
    acc_coop.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(sg) < nb) {
        const threadgroup float* ys = tg.out + uint(sg) * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        uint r0 = rb * 128u;
        if (P.has_sv != 0u) {
            const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        tfq6_store4_padded(OUT + (ulong(e) * P.rows + m0 + uint(sg)) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
#else
    // Metal 3.1 bit-exact int32 fallback (produces 0-ULP identical results to Metal 4 NAX!)
    threadgroup int8_t sm_a[8 * 128];
    threadgroup float  sm_out[8 * 128];
    float acc[8];
    TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint rl = uint(tid) >> 5, cl = (uint(tid) & 31u) << 2;
        *reinterpret_cast<threadgroup char4*>(sm_a + rl * 128u + cl) =
            (rl < nb) ? *reinterpret_cast<const device char4*>(X_e + ulong(rl) * P.k + bc * 128u + cl) : char4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        float bacc[8];
        TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) bacc[m] = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            uint xoff = tc8 * 16u + col8;
            TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
                if (m < nb) {
                    const threadgroup char4* xp = reinterpret_cast<const threadgroup char4*>(sm_a + m * 128u + xoff);
                    bacc[m] = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bacc[m]);
                }
            }
        }
        float wsc = float(sc_row[bc]) * unit;
        TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
            if (m < nb) {
                float s = bacc[m] + simd_shuffle_xor(bacc[m], 1);
                if ((lane & 1u) == 0u) {
                    acc[m] = fma(s, wsc * Xsc_e[ulong(m) * n_bc + bc], acc[m]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((lane & 1u) == 0u) {
        TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
            if (m < nb) sm_out[m * 128u + uint(sg) * 16u + row_in_tile] = acc[m];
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
#endif
}

template <uint FIXED_RATE, typename T_OUT>
kernel void tfq6_prefill_a8_impl(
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
    ushort tid                        [[thread_index_in_threadgroup]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, m0 = gid.y * 64u, e = gid.z;
    uint ne = max(1u, P.n_experts);
    uint n_rb = P.n >> 7, n_bc = P.k >> 7;
    if (rb >= n_rb || m0 >= P.rows || e >= ne) return;
    uint nb = min(64u, P.rows - m0);

    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : 6u;
    const device uint* W_rb = (FIXED_RATE >= 3u)
        ? (W + (ulong(e) * n_rb + rb) * n_bc * (64ul * 4ul * ulong(FIXED_RATE)))
        : tfq6_resolve_dense_rb(W, rb_rates, rb_woffs, P, rb, e, n_rb, n_bc, r2);
    uint tw = (FIXED_RATE >= 3u) ? (4u * FIXED_RATE) : (4u * r2);
    float unit = tfq6_unit_f32((FIXED_RATE >= 3u) ? FIXED_RATE : r2);

    const device half* sc_row = scales + (ulong(e) * n_rb + rb) * n_bc;
    const device int8_t* X_e  = X_i8 + ulong(e) * P.rows * P.k;
    const device float* Xsc_e = X_sc + ulong(e) * P.rows * n_bc;

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

#if __METAL_VERSION__ >= 400
    (void)tid;
    threadgroup Tfq6NaxTg16 tg; // EXACTLY 16 KiB TG SRAM -> 2x TG occupancy!

    constexpr auto desc = matmul2d_descriptor(64, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 128));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA_full(const_cast<device int8_t*>(X_e), dextents<int32_t, 2>(int(P.k), int(P.rows)));
    auto tA_proto = tA_full.slice<128, 64>(0, int(m0));
    auto acc_coop = op.get_destination_cooperative_tensor<decltype(tA_proto), decltype(tB), float>();
    TFQ6_UNROLL for (ushort i = 0; i < acc_coop.get_capacity(); ++i) acc_coop[i] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            threadgroup int8_t* bp = tg.sm_b + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
            *reinterpret_cast<threadgroup char4*>(bp)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA_slice = tA_full.slice<128, 64>(int(bc * 128u), int(m0));
        auto c_coop = op.get_destination_cooperative_tensor<decltype(tA_slice), decltype(tB), int32_t>();
        op.run(tA_slice, tB, c_coop);

        float wsc = float(sc_row[bc]) * unit;
        TFQ6_UNROLL for (ushort i = 0; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) {
                auto idx = c_coop.get_multidimensional_index(i);
                if (uint(idx[1]) < nb) {
                    acc_coop[i] = fma(float(c_coop[i]), wsc * Xsc_e[ulong(m0 + uint(idx[1])) * n_bc + bc], acc_coop[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint r0 = rb * 128u;
    for (uint mp = 0u; mp < 2u; ++mp) {
        uint mb = mp * 32u;
        if (mb >= nb) break;
        uint pr = min(32u, nb - mb);
        TFQ6_UNROLL for (ushort i = 0; i < acc_coop.get_capacity(); ++i) {
            if (acc_coop.is_valid_element(i)) {
                auto idx = acc_coop.get_multidimensional_index(i);
                uint mr = uint(idx[1]);
                if (mr >= mb && mr < mb + pr) tg.out[(mr - mb) * 128u + uint(idx[0])] = acc_coop[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rp = uint(sg); rp < pr; rp += 8u) {
            const threadgroup float* ys = tg.out + rp * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq6_fwht128_simd4(v, lane);
            if (P.has_sv != 0u) {
                const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
                v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
            }
            tfq6_store4_padded(OUT + (ulong(e) * P.rows + m0 + mb + rp) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    // Metal 3.1 bit-exact int32 prefill fallback (tiles 64 rows in 8-row passes, 0-ULP vs Metal 4 NAX!)
    threadgroup int8_t sm_a[8 * 128];
    threadgroup float  sm_out[8 * 128];
    uint r0 = rb * 128u;

    for (uint sub = 0u; sub < nb; sub += 8u) {
        uint sub_nb = min(8u, nb - sub);
        float acc[8];
        TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

        for (uint bc = 0u; bc < n_bc; ++bc) {
            uint rl = uint(tid) >> 5, cl = (uint(tid) & 31u) << 2;
            *reinterpret_cast<threadgroup char4*>(sm_a + rl * 128u + cl) =
                (rl < sub_nb) ? *reinterpret_cast<const device char4*>(X_e + ulong(m0 + sub + rl) * P.k + bc * 128u + cl) : char4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ulong blk_w = ulong(bc) * (64ul * ulong(tw));
            float bacc[8];
            TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) bacc[m] = 0.0f;
            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
                uint xoff = tc8 * 16u + col8;
                TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
                    if (m < sub_nb) {
                        const threadgroup char4* xp = reinterpret_cast<const threadgroup char4*>(sm_a + m * 128u + xoff);
                        bacc[m] = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bacc[m]);
                    }
                }
            }
            float wsc = float(sc_row[bc]) * unit;
            TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
                if (m < sub_nb) {
                    float s = bacc[m] + simd_shuffle_xor(bacc[m], 1);
                    if ((lane & 1u) == 0u) {
                        acc[m] = fma(s, wsc * Xsc_e[ulong(m0 + sub + m) * n_bc + bc], acc[m]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if ((lane & 1u) == 0u) {
            TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
                if (m < sub_nb) sm_out[m * 128u + uint(sg) * 16u + row_in_tile] = acc[m];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (uint(sg) < sub_nb) {
            const threadgroup float* ys = sm_out + uint(sg) * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq6_fwht128_simd4(v, lane);
            if (P.has_sv != 0u) {
                const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
                v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
            }
            tfq6_store4_padded(OUT + (ulong(e) * P.rows + m0 + sub + uint(sg)) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

// Universal (all 10 rates + FLAG_PER_ROWBLK_RATE) instantiations
template [[host_name("tfq6_decode_m1_a16_bf16")]]  [[kernel]] decltype(tfq6_decode_m1_a16_impl<0u, bfloat>)  tfq6_decode_m1_a16_impl<0u, bfloat>;
template [[host_name("tfq6_decode_m1_a16_f32")]]   [[kernel]] decltype(tfq6_decode_m1_a16_impl<0u, float>)   tfq6_decode_m1_a16_impl<0u, float>;
template [[host_name("tfq6_decode_mtp_a16_bf16")]] [[kernel]] decltype(tfq6_decode_mtp_a16_impl<0u, bfloat>) tfq6_decode_mtp_a16_impl<0u, bfloat>;
template [[host_name("tfq6_decode_mtp_a16_f32")]]  [[kernel]] decltype(tfq6_decode_mtp_a16_impl<0u, float>)  tfq6_decode_mtp_a16_impl<0u, float>;
template [[host_name("tfq6_decode_m1_a8_bf16")]]   [[kernel]] decltype(tfq6_decode_m1_a8_impl<0u, bfloat>)   tfq6_decode_m1_a8_impl<0u, bfloat>;
template [[host_name("tfq6_decode_m1_a8_f32")]]    [[kernel]] decltype(tfq6_decode_m1_a8_impl<0u, float>)    tfq6_decode_m1_a8_impl<0u, float>;
template [[host_name("tfq6_decode_mtp_a8_bf16")]]  [[kernel]] decltype(tfq6_decode_mtp_a8_impl<0u, bfloat>)  tfq6_decode_mtp_a8_impl<0u, bfloat>;
template [[host_name("tfq6_decode_mtp_a8_f32")]]   [[kernel]] decltype(tfq6_decode_mtp_a8_impl<0u, float>)   tfq6_decode_mtp_a8_impl<0u, float>;
template [[host_name("tfq6_prefill_a8_bf16")]]     [[kernel]] decltype(tfq6_prefill_a8_impl<0u, bfloat>)     tfq6_prefill_a8_impl<0u, bfloat>;
template [[host_name("tfq6_prefill_a8_f32")]]      [[kernel]] decltype(tfq6_prefill_a8_impl<0u, float>)      tfq6_prefill_a8_impl<0u, float>;

// Hot uniform-rate compile-time specialized instantiations (3.0, 3.5, 4.0 bpw)
template [[host_name("tfq6_decode_m1_a16_bf16_r6")]]  [[kernel]] decltype(tfq6_decode_m1_a16_impl<6u, bfloat>)  tfq6_decode_m1_a16_impl<6u, bfloat>;
template [[host_name("tfq6_decode_m1_a16_bf16_r7")]]  [[kernel]] decltype(tfq6_decode_m1_a16_impl<7u, bfloat>)  tfq6_decode_m1_a16_impl<7u, bfloat>;
template [[host_name("tfq6_decode_m1_a16_bf16_r8")]]  [[kernel]] decltype(tfq6_decode_m1_a16_impl<8u, bfloat>)  tfq6_decode_m1_a16_impl<8u, bfloat>;
template [[host_name("tfq6_decode_m1_a16_f32_r6")]]   [[kernel]] decltype(tfq6_decode_m1_a16_impl<6u, float>)   tfq6_decode_m1_a16_impl<6u, float>;
template [[host_name("tfq6_decode_m1_a16_f32_r7")]]   [[kernel]] decltype(tfq6_decode_m1_a16_impl<7u, float>)   tfq6_decode_m1_a16_impl<7u, float>;
template [[host_name("tfq6_decode_m1_a16_f32_r8")]]   [[kernel]] decltype(tfq6_decode_m1_a16_impl<8u, float>)   tfq6_decode_m1_a16_impl<8u, float>;

template [[host_name("tfq6_decode_mtp_a16_bf16_r6")]] [[kernel]] decltype(tfq6_decode_mtp_a16_impl<6u, bfloat>) tfq6_decode_mtp_a16_impl<6u, bfloat>;
template [[host_name("tfq6_decode_mtp_a16_bf16_r7")]] [[kernel]] decltype(tfq6_decode_mtp_a16_impl<7u, bfloat>) tfq6_decode_mtp_a16_impl<7u, bfloat>;
template [[host_name("tfq6_decode_mtp_a16_bf16_r8")]] [[kernel]] decltype(tfq6_decode_mtp_a16_impl<8u, bfloat>) tfq6_decode_mtp_a16_impl<8u, bfloat>;
template [[host_name("tfq6_decode_mtp_a16_f32_r6")]]  [[kernel]] decltype(tfq6_decode_mtp_a16_impl<6u, float>)  tfq6_decode_mtp_a16_impl<6u, float>;
template [[host_name("tfq6_decode_mtp_a16_f32_r7")]]  [[kernel]] decltype(tfq6_decode_mtp_a16_impl<7u, float>)  tfq6_decode_mtp_a16_impl<7u, float>;
template [[host_name("tfq6_decode_mtp_a16_f32_r8")]]  [[kernel]] decltype(tfq6_decode_mtp_a16_impl<8u, float>)  tfq6_decode_mtp_a16_impl<8u, float>;

template [[host_name("tfq6_decode_m1_a8_bf16_r6")]]   [[kernel]] decltype(tfq6_decode_m1_a8_impl<6u, bfloat>)   tfq6_decode_m1_a8_impl<6u, bfloat>;
template [[host_name("tfq6_decode_m1_a8_bf16_r7")]]   [[kernel]] decltype(tfq6_decode_m1_a8_impl<7u, bfloat>)   tfq6_decode_m1_a8_impl<7u, bfloat>;
template [[host_name("tfq6_decode_m1_a8_bf16_r8")]]   [[kernel]] decltype(tfq6_decode_m1_a8_impl<8u, bfloat>)   tfq6_decode_m1_a8_impl<8u, bfloat>;
template [[host_name("tfq6_decode_m1_a8_f32_r6")]]    [[kernel]] decltype(tfq6_decode_m1_a8_impl<6u, float>)    tfq6_decode_m1_a8_impl<6u, float>;
template [[host_name("tfq6_decode_m1_a8_f32_r7")]]    [[kernel]] decltype(tfq6_decode_m1_a8_impl<7u, float>)    tfq6_decode_m1_a8_impl<7u, float>;
template [[host_name("tfq6_decode_m1_a8_f32_r8")]]    [[kernel]] decltype(tfq6_decode_m1_a8_impl<8u, float>)    tfq6_decode_m1_a8_impl<8u, float>;

template [[host_name("tfq6_decode_mtp_a8_bf16_r6")]]  [[kernel]] decltype(tfq6_decode_mtp_a8_impl<6u, bfloat>)  tfq6_decode_mtp_a8_impl<6u, bfloat>;
template [[host_name("tfq6_decode_mtp_a8_bf16_r7")]]  [[kernel]] decltype(tfq6_decode_mtp_a8_impl<7u, bfloat>)  tfq6_decode_mtp_a8_impl<7u, bfloat>;
template [[host_name("tfq6_decode_mtp_a8_bf16_r8")]]  [[kernel]] decltype(tfq6_decode_mtp_a8_impl<8u, bfloat>)  tfq6_decode_mtp_a8_impl<8u, bfloat>;
template [[host_name("tfq6_decode_mtp_a8_f32_r6")]]   [[kernel]] decltype(tfq6_decode_mtp_a8_impl<6u, float>)   tfq6_decode_mtp_a8_impl<6u, float>;
template [[host_name("tfq6_decode_mtp_a8_f32_r7")]]   [[kernel]] decltype(tfq6_decode_mtp_a8_impl<7u, float>)   tfq6_decode_mtp_a8_impl<7u, float>;
template [[host_name("tfq6_decode_mtp_a8_f32_r8")]]   [[kernel]] decltype(tfq6_decode_mtp_a8_impl<8u, float>)   tfq6_decode_mtp_a8_impl<8u, float>;

template [[host_name("tfq6_prefill_a8_bf16_r6")]]     [[kernel]] decltype(tfq6_prefill_a8_impl<6u, bfloat>)     tfq6_prefill_a8_impl<6u, bfloat>;
template [[host_name("tfq6_prefill_a8_bf16_r7")]]     [[kernel]] decltype(tfq6_prefill_a8_impl<7u, bfloat>)     tfq6_prefill_a8_impl<7u, bfloat>;
template [[host_name("tfq6_prefill_a8_bf16_r8")]]     [[kernel]] decltype(tfq6_prefill_a8_impl<8u, bfloat>)     tfq6_prefill_a8_impl<8u, bfloat>;
template [[host_name("tfq6_prefill_a8_f32_r6")]]      [[kernel]] decltype(tfq6_prefill_a8_impl<6u, float>)      tfq6_prefill_a8_impl<6u, float>;
template [[host_name("tfq6_prefill_a8_f32_r7")]]      [[kernel]] decltype(tfq6_prefill_a8_impl<7u, float>)      tfq6_prefill_a8_impl<7u, float>;
template [[host_name("tfq6_prefill_a8_f32_r8")]]      [[kernel]] decltype(tfq6_prefill_a8_impl<8u, float>)      tfq6_prefill_a8_impl<8u, float>;

// ============================================================================

// 6. Solo / Small-M Routed MoE Helpers & Kernels (2-Proj Ergo + 3-Proj SwiGLU)

//    All 10 rates (3..12) + FLAG_PER_ROWBLK_RATE + exact FP32 FMA matching batched!

// ============================================================================
inline float4 tfq6_moe_eval_rowblk_f32(
    const device uint* W_rb,
    const device half* sc_row,
    const device bfloat* x_row,
    const device half* su_ptr,
    const device half* sv_ptr,
    bool has_su,
    bool has_sv,
    uint r2,
    uint r0,
    uint orig_k,
    uint n_bc,
    threadgroup float* sm_x,
    threadgroup float* sm_out,
    ushort sg,
    ushort lane
) {
    uint tw = 4u * r2;
    float unit = tfq6_unit_f32(r2);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

    float acc = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        if (sg == 0u) {
            uint c0 = bc * 128u;
            float4 vx = tfq6_load4_padded(x_row, c0, orig_k, lane);
            if (has_su) {
                vx *= float4(float(su_ptr[c0 + lane]), float(su_ptr[c0 + lane + 32u]), float(su_ptr[c0 + lane + 64u]), float(su_ptr[c0 + lane + 96u]));
            }
            tfq6_fwht128_simd4(vx, lane);
            sm_x[lane]       = vx.x;
            sm_x[lane + 32u] = vx.y;
            sm_x[lane + 64u] = vx.z;
            sm_x[lane + 96u] = vx.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        float bacc = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_x + tc8 * 16u + col8);
            bacc = tfq6_fma8_exact(w0, w1, xp[0], xp[1], bacc);
        }
        acc = fma(bacc, float(sc_row[bc]) * unit, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc += simd_shuffle_xor(acc, 1);
    if ((lane & 1u) == 0u) sm_out[uint(sg) * 16u + row_in_tile] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 v = float4(0.0f);
    if (sg == 0u) {
        v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

// Solo / small-M 2-proj Ergo MoE: up_proj + ReLU(x)^2 -> BF16

// Grid: threadgroups(P.n / 128, P.top_k, P.rows) of 256 threads.
kernel void tfq6_moe_up_relu2_bf16(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* X             [[buffer(6)]],
    const device uint* expert_inds     [[buffer(7)]],
    device bfloat* ACT_OUT             [[buffer(8)]],
    constant Tfq6MoeParams& P          [[buffer(9)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq6ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;

    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);

    threadgroup float sm_x[128];
    threadgroup float sm_out[128];
    float4 v = tfq6_moe_eval_rowblk_f32(
        W_rb, sc_row, X + ulong(row) * P.orig_k,
        has_su ? (su_sv + desc.su_off) : su_sv,
        has_sv ? (su_sv + desc.sv_off) : su_sv,
        has_su, has_sv, r2, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
    );
    if (sg == 0u) {
        float4 r = max(v, float4(0.0f));
        tfq6_store4_padded(ACT_OUT + (ulong(row) * P.top_k + slot) * P.orig_n, r0, P.orig_n, lane, r * r, 0u);
    }
}
