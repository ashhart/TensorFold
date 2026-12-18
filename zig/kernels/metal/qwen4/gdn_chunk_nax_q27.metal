#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
[[kernel, max_total_threads_per_threadgroup(128)]] void q27_gdn_chunk_recur_marks_nax(
    const device float* SI [[buffer(0)]],
    const device uchar* SCR [[buffer(1)]],
    device bfloat* OUT [[buffer(2)]],
    device float* SO [[buffer(3)]],
    constant Qwen4GdnChunkArgs& a [[buffer(4)]],
    const device uint* mark_rows [[buffer(5)]],
    device float* mark_states [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint C = 64u, DK = 128u, DV = 128u, LD = 36u;
    const uint vb = tg.x, hv = tg.y;
    if (vb >= 4u || hv >= a.nv) return;
    const uint v0 = vb * 32u;
    const uint dk0 = sg * 32u;
    const uint r_pad = a.nc * C;

    const device bfloat* W_h = reinterpret_cast<const device bfloat*>(SCR + a.off_w) + ulong(hv) * r_pad * DK;
    const device bfloat* U_h = reinterpret_cast<const device bfloat*>(SCR + a.off_u) + ulong(hv) * r_pad * DV;
    const device bfloat* Qd_h = reinterpret_cast<const device bfloat*>(SCR + a.off_q) + ulong(hv) * r_pad * DK;
    const device bfloat* KdT_h = reinterpret_cast<const device bfloat*>(SCR + a.off_kdt) + ulong(hv) * a.nc * DK * C;
    const device bfloat* M_h = reinterpret_cast<const device bfloat*>(SCR + a.off_m) + ulong(hv) * a.nc * C * C;
    const device float* Gend_h = reinterpret_cast<const device float*>(SCR + a.off_gend) + ulong(hv) * a.nc;

    threadgroup bfloat Hb[DK * LD];
    threadgroup bfloat Unet[C * LD];

    const short2 h = q4_gdn_nax_home(ushort(lane));
    using namespace mpp::tensor_ops;
    constexpr auto shape_nn = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_nn, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto h0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto h1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

    const device float* SIh = SI + ulong(hv) * DV * DK;
    auto load_h = [&](decltype(h0)& hh, uint dkb) {
        const uint k_a = dkb + uint(h.y), k_b = k_a + 8u;
        const uint v_a = v0 + uint(h.x), v_b = v_a + 16u;
        #pragma unroll
        for (short e = 0; e < 4; ++e) {
            hh[e] = SIh[ulong(v_a + uint(e)) * DK + k_a];
            hh[4 + e] = SIh[ulong(v_a + uint(e)) * DK + k_b];
            hh[8 + e] = SIh[ulong(v_b + uint(e)) * DK + k_a];
            hh[12 + e] = SIh[ulong(v_b + uint(e)) * DK + k_b];
        }
    };
    load_h(h0, dk0);
    load_h(h1, dk0 + 16u);

    auto load_tg_r = [&](decltype(right)& dst_r, const threadgroup bfloat* base, uint k0) {
        const threadgroup bfloat* q0 = base + (k0 + uint(h.y)) * LD + uint(h.x);
        const threadgroup bfloat* q1 = q0 + 16u;
        const bfloat4 a0 = *(const threadgroup bfloat4*)q0;
        const bfloat4 a1 = *(const threadgroup bfloat4*)(q0 + 8u * LD);
        const bfloat4 b0 = *(const threadgroup bfloat4*)q1;
        const bfloat4 b1 = *(const threadgroup bfloat4*)(q1 + 8u * LD);
        dst_r[0] = a0[0]; dst_r[1] = a0[1]; dst_r[2] = a0[2]; dst_r[3] = a0[3];
        dst_r[4] = a1[0]; dst_r[5] = a1[1]; dst_r[6] = a1[2]; dst_r[7] = a1[3];
        dst_r[8] = b0[0]; dst_r[9] = b0[1]; dst_r[10] = b0[2]; dst_r[11] = b0[3];
        dst_r[12] = b1[0]; dst_r[13] = b1[1]; dst_r[14] = b1[2]; dst_r[15] = b1[3];
    };
    auto load_dev_l = [&](decltype(left)& dst_l, const device bfloat* mat, uint ld, uint r0, uint k0) {
        const device bfloat* p0 = mat + ulong(r0 + uint(h.y)) * ld + k0 + uint(h.x);
        const bfloat4 v0b = *(const device bfloat4*)p0;
        const bfloat4 v1b = *(const device bfloat4*)(p0 + 8u * ld);
        dst_l[0] = v0b[0]; dst_l[1] = v0b[1]; dst_l[2] = v0b[2]; dst_l[3] = v0b[3];
        dst_l[4] = v1b[0]; dst_l[5] = v1b[1]; dst_l[6] = v1b[2]; dst_l[7] = v1b[3];
    };
    auto store_h_to = [&](device float* dst_h, const decltype(h0)& hh, uint dkb) {
        const uint k_a = dkb + uint(h.y), k_b = k_a + 8u;
        const uint v_a = v0 + uint(h.x), v_b = v_a + 16u;
        #pragma unroll
        for (short e = 0; e < 4; ++e) {
            dst_h[ulong(v_a + uint(e)) * DK + k_a] = hh[e];
            dst_h[ulong(v_a + uint(e)) * DK + k_b] = hh[4 + e];
            dst_h[ulong(v_b + uint(e)) * DK + k_a] = hh[8 + e];
            dst_h[ulong(v_b + uint(e)) * DK + k_b] = hh[12 + e];
        }
    };

    const uint mr0 = mark_rows[0], mr1 = mark_rows[1], mr2 = mark_rows[2], mr3 = mark_rows[3];
    const ulong state_words = ulong(a.nv) * DV * DK;
    const uint r_sg = sg * 16u;
    for (uint ch = 0u; ch < a.nc; ++ch) {
        auto stage_h = [&](const decltype(h0)& hh, uint dkb) {
            threadgroup bfloat* qa = Hb + (dkb + uint(h.y)) * LD + uint(h.x);
            threadgroup bfloat* qb = qa + 8u * LD;
            *(threadgroup bfloat4*)qa = bfloat4(bfloat(hh[0]), bfloat(hh[1]), bfloat(hh[2]), bfloat(hh[3]));
            *(threadgroup bfloat4*)(qa + 16u) = bfloat4(bfloat(hh[8]), bfloat(hh[9]), bfloat(hh[10]), bfloat(hh[11]));
            *(threadgroup bfloat4*)qb = bfloat4(bfloat(hh[4]), bfloat(hh[5]), bfloat(hh[6]), bfloat(hh[7]));
            *(threadgroup bfloat4*)(qb + 16u) = bfloat4(bfloat(hh[12]), bfloat(hh[13]), bfloat(hh[14]), bfloat(hh[15]));
        };
        stage_h(h0, dk0);
        stage_h(h1, dk0 + 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong c_off = ulong(ch) * C;
        const device bfloat* W_c = W_h + c_off * DK;
        const device bfloat* U_c = U_h + c_off * DV;
        const device bfloat* Qd_c = Qd_h + c_off * DK;
        const device bfloat* KdT_c = KdT_h + ulong(ch) * DK * C;
        const device bfloat* M_c = M_h + ulong(ch) * C * C;

        auto u_acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        auto o_acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) { u_acc[e] = 0.0f; o_acc[e] = 0.0f; }
        for (uint k0 = 0u; k0 < DK; k0 += 16u) {
            load_tg_r(right, Hb, k0);
            load_dev_l(left, W_c, DK, r_sg, k0);
            op.run(left, right, u_acc);
            load_dev_l(left, Qd_c, DK, r_sg, k0);
            op.run(left, right, o_acc);
        }
        {
            const uint ra = r_sg + uint(h.y), rb = ra + 8u;
            const uint ca = uint(h.x), cb = ca + 16u;
            const device bfloat* ua = U_c + ulong(ra) * DV + v0;
            const device bfloat* ub = U_c + ulong(rb) * DV + v0;
            threadgroup bfloat* da = Unet + ra * LD;
            threadgroup bfloat* db = Unet + rb * LD;
            const float4 u_aa = float4(*(const device bfloat4*)(ua + ca));
            const float4 u_ab = float4(*(const device bfloat4*)(ua + cb));
            const float4 u_ba = float4(*(const device bfloat4*)(ub + ca));
            const float4 u_bb = float4(*(const device bfloat4*)(ub + cb));
            *(threadgroup bfloat4*)(da + ca) = bfloat4(u_aa - float4(u_acc[0], u_acc[1], u_acc[2], u_acc[3]));
            *(threadgroup bfloat4*)(da + cb) = bfloat4(u_ab - float4(u_acc[8], u_acc[9], u_acc[10], u_acc[11]));
            *(threadgroup bfloat4*)(db + ca) = bfloat4(u_ba - float4(u_acc[4], u_acc[5], u_acc[6], u_acc[7]));
            *(threadgroup bfloat4*)(db + cb) = bfloat4(u_bb - float4(u_acc[12], u_acc[13], u_acc[14], u_acc[15]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t0 = 0u; t0 <= r_sg; t0 += 16u) {
            load_dev_l(left, M_c, C, r_sg, t0);
            load_tg_r(right, Unet, t0);
            op.run(left, right, o_acc);
        }
        {
            const uint ra = uint(c_off) + r_sg + uint(h.y), rb = ra + 8u;
            const uint ca = v0 + uint(h.x), cb = ca + 16u;
            if (ra < a.rows) {
                device bfloat* oa = OUT + (ulong(ra) * a.nv + hv) * DV;
                *(device bfloat4*)(oa + ca) = bfloat4(bfloat(o_acc[0]), bfloat(o_acc[1]), bfloat(o_acc[2]), bfloat(o_acc[3]));
                *(device bfloat4*)(oa + cb) = bfloat4(bfloat(o_acc[8]), bfloat(o_acc[9]), bfloat(o_acc[10]), bfloat(o_acc[11]));
            }
            if (rb < a.rows) {
                device bfloat* ob = OUT + (ulong(rb) * a.nv + hv) * DV;
                *(device bfloat4*)(ob + ca) = bfloat4(bfloat(o_acc[4]), bfloat(o_acc[5]), bfloat(o_acc[6]), bfloat(o_acc[7]));
                *(device bfloat4*)(ob + cb) = bfloat4(bfloat(o_acc[12]), bfloat(o_acc[13]), bfloat(o_acc[14]), bfloat(o_acc[15]));
            }
        }

        const float g_end = Gend_h[ch];
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) { h0[e] *= g_end; h1[e] *= g_end; }
        for (uint t0 = 0u; t0 < C; t0 += 16u) {
            load_tg_r(right, Unet, t0);
            load_dev_l(left, KdT_c, C, dk0, t0);
            op.run(left, right, h0);
            load_dev_l(left, KdT_c, C, dk0 + 16u, t0);
            op.run(left, right, h1);
        }

        const uint end_row = (ch + 1u) * C;
        if (mr0 == end_row) { device float* d0 = mark_states + 0u * state_words + ulong(hv) * DV * DK; store_h_to(d0, h0, dk0); store_h_to(d0, h1, dk0 + 16u); }
        if (mr1 == end_row) { device float* d1 = mark_states + 1u * state_words + ulong(hv) * DV * DK; store_h_to(d1, h0, dk0); store_h_to(d1, h1, dk0 + 16u); }
        if (mr2 == end_row) { device float* d2 = mark_states + 2u * state_words + ulong(hv) * DV * DK; store_h_to(d2, h0, dk0); store_h_to(d2, h1, dk0 + 16u); }
        if (mr3 == end_row) { device float* d3 = mark_states + 3u * state_words + ulong(hv) * DV * DK; store_h_to(d3, h0, dk0); store_h_to(d3, h1, dk0 + 16u); }
    }

    device float* SOh = SO + ulong(hv) * DV * DK;
    store_h_to(SOh, h0, dk0);
    store_h_to(SOh, h1, dk0 + 16u);
}

// Kernel 1A-q27: pack qwen27 (q, k, v, decay, mixing) into chunk-WY scratch; grid (NV, NC*8), TG 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void q27_gdn_chunk_pack(
    const device bfloat* query [[buffer(0)]],
    const device bfloat* key [[buffer(1)]],
    const device bfloat* value [[buffer(2)]],
    const device float* decay [[buffer(3)]],
    const device bfloat* mixing [[buffer(4)]],
    device uchar* SCR [[buffer(5)]],
    constant Qwen4GdnChunkArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, RB = 8u;
    const uint hv = tg.x;
    const uint r_base = tg.y * RB;
    const uint r_pad = a.nc * 64u;
    if (hv >= a.nv || r_base >= r_pad) return;

    const uint NK = a.nk, NV = a.nv;
    const uint ratio = NV / NK;
    const uint hk = hv / ratio;
    const bool owns_k = (hv % ratio) == 0u;

    device bfloat* Q_buf = reinterpret_cast<device bfloat*>(SCR + a.off_q);
    device bfloat* K_buf = reinterpret_cast<device bfloat*>(SCR + a.off_k);
    device bfloat* V_buf = reinterpret_cast<device bfloat*>(SCR + a.off_v);
    device float* LG_buf = reinterpret_cast<device float*>(SCR + a.off_lg);
    device float* BT_buf = reinterpret_cast<device float*>(SCR + a.off_beta);

    for (uint ri = 0u; ri < RB; ++ri) {
        const uint r = r_base + ri;
        const ulong dst_v = (ulong(hv) * r_pad + r) * DV + tid;
        if (r < a.rows) {
            V_buf[dst_v] = value[(ulong(r) * NV + hv) * DV + tid];
            Q_buf[dst_v] = query[(ulong(r) * NK + hk) * DK + tid];
            if (owns_k) K_buf[(ulong(hk) * r_pad + r) * DK + tid] = key[(ulong(r) * NK + hk) * DK + tid];
            if (tid == 0u) {
                const ulong at = ulong(r) * NV + hv;
                LG_buf[ulong(hv) * r_pad + r] = metal::log(metal::max(decay[at], 1e-30f));
                BT_buf[ulong(hv) * r_pad + r] = float(mixing[at]);
            }
        } else {
            V_buf[dst_v] = bfloat(0.0f);
            Q_buf[dst_v] = bfloat(0.0f);
            if (owns_k) K_buf[(ulong(hk) * r_pad + r) * DK + tid] = bfloat(0.0f);
            if (tid == 0u) {
                LG_buf[ulong(hv) * r_pad + r] = 0.0f;
                BT_buf[ulong(hv) * r_pad + r] = 0.0f;
            }
        }
    }
}
#endif
