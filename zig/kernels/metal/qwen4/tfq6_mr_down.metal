// Multi-row bucketed pre-quantized Down TFP6 kernels for nb==1, nb==2..4, and nb==5..8.

[[max_total_threads_per_threadgroup(512)]]
kernel void tfq6_mr_down_preq_nb1_512(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device Tfq6ExpertDesc* descs [[buffer(3)]],
    const device half* ACT_Q           [[buffer(4)]],
    const device float* ACT_SXS        [[buffer(5)]],
    const device Tfq6MoeTile* tiles    [[buffer(6)]],
    const device uint* bucket_slots    [[buffer(7)]],
    device bfloat* Y_OUT               [[buffer(8)]],
    device bfloat* Y_SHARED            [[buffer(9)]],
    constant Tfq6Blocks& P             [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x, job = gid.y, r0 = rb * 128u, n = P.hidden, routed = P.rows * P.top;
    const Tfq6MoeTile tile = tiles[job];
    if (tile.nb == 0u) return;
    const uint expert = tile.expert;
    const bool is_shared = (expert == P.shared);
    const uint u0 = is_shared ? (routed + tile.pad0) : bucket_slots[tile.off];
    threadgroup half sx[4][128];
    if (sg < 4u) {
        const device half4* src = reinterpret_cast<const device half4*>(ACT_Q + ulong(u0) * 512u + uint(sg) * 128u);
        reinterpret_cast<threadgroup half4*>(sx[sg])[lane] = src[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Tfq6ExpertDesc desc = descs[expert];
    const uint r2 = desc.rate_x2;
    const Tfq6TinyCfg c = tfq6_tiny_cfg(r2, lane);
    const ulong blk_stride = 64ul * ulong(c.tw), tc8_stride = 8ul * ulong(c.tw);
    const uint half_b = uint(sg) >> 3, rsg = uint(sg) & 7u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * 4ul * blk_stride + ulong(rsg) * ulong(c.tw);
    const uint col_off = (uint(lane) & 1u) * 2u;
    threadgroup float sm_out[4][128];
    for (uint bi = 0u; bi < 2u; ++bi) {
        const uint b = half_b * 2u + bi;
        const device uint* blk = W_rb + ulong(b) * blk_stride;
        const threadgroup half4* x0 = reinterpret_cast<const threadgroup half4*>(sx[b]) + col_off;
        float b0 = 0.0f;
        if (c.fb == 3u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl];
                const uint a_p0 = wa[c.f_off0], a_p1 = wa[c.f_off0 + 8u], a_p2 = wa[c.f_off0 + 16u];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl];
                const uint b_p0 = wb[c.f_off0], b_p1 = wb[c.f_off0 + 8u], b_p2 = wb[c.f_off0 + 16u];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb3(c, lane, a_t0, a_t1, a_p0, a_p1, a_p2, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
                tfq6_tiny_decode_fb3(c, lane, b_t0, b_t1, b_p0, b_p1, b_p2, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
            }
        } else if (r2 == 8u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb2_2_10(c, lane, a_t0, a_t1, a_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
                tfq6_tiny_decode_fb2_2_10(c, lane, b_t0, b_t1, b_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
            }
        } else if (r2 == 7u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb2_1_6(c, lane, a_t0, a_t1, a_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
                tfq6_tiny_decode_fb2_1_6(c, lane, b_t0, b_t1, b_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
            }
        } else if (c.fb == 4u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb4_3_4(c, lane, a_t0, a_t1, a_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
                tfq6_tiny_decode_fb4_3_4(c, lane, b_t0, b_t1, b_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
            }
        } else {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl];
                const uint a_p0 = c.fb > 0u ? wa[c.f_off0] : 0u;
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl];
                const uint b_p0 = c.fb > 0u ? wb[c.f_off0] : 0u;
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_other(c, r2, lane, a_t0, a_t1, a_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo], x0[xo + 1u], b0);
                tfq6_tiny_decode_other(c, r2, lane, b_t0, b_t1, b_p0, w0, w1);
                b0 = tfq6_fma8_h4(w0, w1, x0[xo + 4u], x0[xo + 5u], b0);
            }
        }
        const float bacc = b0 + simd_shuffle_xor(b0, 1);
        if ((lane & 1u) == 0u) sm_out[b][rsg * 16u + (uint(lane) >> 1)] = bacc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * 4ul;
        const float unit_sc = tfq6_unit_f32(r2);
        const device float* asx = ACT_SXS + ulong(u0) * 4u;
        float4 v = float4(0.0f);
        for (uint k = 0u; k < 4u; ++k) {
            const float sc_k = (float(sc_row[k]) * unit_sc) * asx[k];
            v.x = fma(sm_out[k][lane],       sc_k, v.x);
            v.y = fma(sm_out[k][lane + 32u], sc_k, v.y);
            v.z = fma(sm_out[k][lane + 64u], sc_k, v.z);
            v.w = fma(sm_out[k][lane + 96u], sc_k, v.w);
        }
        tfq6_fwht128_simd4(v, lane);
        if (((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC)) {
            const device half* svp = su_sv + desc.sv_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        device bfloat* out = u0 < routed ? Y_OUT + ulong(u0) * n : Y_SHARED + ulong(u0 - routed) * n;
        tfq6_store4_padded(out, r0, n, lane, v, 0u);
    }
}

[[max_total_threads_per_threadgroup(512)]]
kernel void tfq6_mr_down_preq_512(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device Tfq6ExpertDesc* descs [[buffer(3)]],
    const device half* ACT_Q           [[buffer(4)]],
    const device float* ACT_SXS        [[buffer(5)]],
    const device Tfq6MoeTile* tiles    [[buffer(6)]],
    const device uint* bucket_slots    [[buffer(7)]],
    device bfloat* Y_OUT               [[buffer(8)]],
    device bfloat* Y_SHARED            [[buffer(9)]],
    constant Tfq6Blocks& P             [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x, job = gid.y, r0 = rb * 128u, n = P.hidden, routed = P.rows * P.top;
    const Tfq6MoeTile tile = tiles[job];
    if (tile.nb == 0u) return;
    const uint nb = min(tile.nb, 4u), expert = tile.expert;
    const bool is_shared = (expert == P.shared);
    uint units[4];
    for (uint m = 0u; m < nb; ++m) units[m] = is_shared ? (routed + tile.pad0 + m) : bucket_slots[tile.off + m];
    threadgroup half sx[4][4][128];
    if (uint(sg) < nb * 4u) {
        const uint qm = uint(sg) >> 2, qb = uint(sg) & 3u, u = units[qm];
        const device half4* src = reinterpret_cast<const device half4*>(ACT_Q + ulong(u) * 512u + qb * 128u);
        reinterpret_cast<threadgroup half4*>(sx[qb][qm])[lane] = src[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Tfq6ExpertDesc desc = descs[expert];
    const uint r2 = desc.rate_x2;
    const Tfq6TinyCfg c = tfq6_tiny_cfg(r2, lane);
    const ulong blk_stride = 64ul * ulong(c.tw), tc8_stride = 8ul * ulong(c.tw);
    const uint half_b = uint(sg) >> 3, rsg = uint(sg) & 7u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * 4ul * blk_stride + ulong(rsg) * ulong(c.tw);
    const uint col_off = (uint(lane) & 1u) * 2u;
    threadgroup float sm_out[4][4][128];
    for (uint bi = 0u; bi < 2u; ++bi) {
        const uint b = half_b * 2u + bi;
        const device uint* blk = W_rb + ulong(b) * blk_stride;
        const threadgroup half4* x0 = reinterpret_cast<const threadgroup half4*>(sx[b][0]) + col_off;
        const threadgroup half4* x1 = reinterpret_cast<const threadgroup half4*>(sx[b][1]) + col_off;
        const threadgroup half4* x2 = reinterpret_cast<const threadgroup half4*>(sx[b][2]) + col_off;
        const threadgroup half4* x3 = reinterpret_cast<const threadgroup half4*>(sx[b][3]) + col_off;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (c.fb == 3u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl];
                const uint a_p0 = wa[c.f_off0], a_p1 = wa[c.f_off0 + 8u], a_p2 = wa[c.f_off0 + 16u];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl];
                const uint b_p0 = wb[c.f_off0], b_p1 = wb[c.f_off0 + 8u], b_p2 = wb[c.f_off0 + 16u];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb3(c, lane, a_t0, a_t1, a_p0, a_p1, a_p2, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                b0 = tfq6_fma4_f(wf1, float4(x0[xo + 1u]), tfq6_fma4_f(wf0, float4(x0[xo]), b0));
                b1 = tfq6_fma4_f(wf1, float4(x1[xo + 1u]), tfq6_fma4_f(wf0, float4(x1[xo]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(x2[xo + 1u]), tfq6_fma4_f(wf0, float4(x2[xo]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(x3[xo + 1u]), tfq6_fma4_f(wf0, float4(x3[xo]), b3));
                tfq6_tiny_decode_fb3(c, lane, b_t0, b_t1, b_p0, b_p1, b_p2, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                const uint xo2 = xo + 4u;
                b0 = tfq6_fma4_f(wf1, float4(x0[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x0[xo2]), b0));
                b1 = tfq6_fma4_f(wf1, float4(x1[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x1[xo2]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(x2[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x2[xo2]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(x3[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x3[xo2]), b3));
            }
        } else if (r2 == 8u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb2_2_10(c, lane, a_t0, a_t1, a_p0, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                b0 = tfq6_fma4_f(wf1, float4(x0[xo + 1u]), tfq6_fma4_f(wf0, float4(x0[xo]), b0));
                b1 = tfq6_fma4_f(wf1, float4(x1[xo + 1u]), tfq6_fma4_f(wf0, float4(x1[xo]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(x2[xo + 1u]), tfq6_fma4_f(wf0, float4(x2[xo]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(x3[xo + 1u]), tfq6_fma4_f(wf0, float4(x3[xo]), b3));
                tfq6_tiny_decode_fb2_2_10(c, lane, b_t0, b_t1, b_p0, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                const uint xo2 = xo + 4u;
                b0 = tfq6_fma4_f(wf1, float4(x0[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x0[xo2]), b0));
                b1 = tfq6_fma4_f(wf1, float4(x1[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x1[xo2]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(x2[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x2[xo2]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(x3[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x3[xo2]), b3));
            }
        } else if (r2 == 7u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb2_1_6(c, lane, a_t0, a_t1, a_p0, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                b0 = tfq6_fma4_f(wf1, float4(x0[xo + 1u]), tfq6_fma4_f(wf0, float4(x0[xo]), b0));
                b1 = tfq6_fma4_f(wf1, float4(x1[xo + 1u]), tfq6_fma4_f(wf0, float4(x1[xo]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(x2[xo + 1u]), tfq6_fma4_f(wf0, float4(x2[xo]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(x3[xo + 1u]), tfq6_fma4_f(wf0, float4(x3[xo]), b3));
                tfq6_tiny_decode_fb2_1_6(c, lane, b_t0, b_t1, b_p0, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                const uint xo2 = xo + 4u;
                b0 = tfq6_fma4_f(wf1, float4(x0[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x0[xo2]), b0));
                b1 = tfq6_fma4_f(wf1, float4(x1[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x1[xo2]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(x2[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x2[xo2]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(x3[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x3[xo2]), b3));
            }
        } else if (c.fb == 4u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb4_3_4(c, lane, a_t0, a_t1, a_p0, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                b0 = tfq6_fma4_f(wf1, float4(x0[xo + 1u]), tfq6_fma4_f(wf0, float4(x0[xo]), b0));
                b1 = tfq6_fma4_f(wf1, float4(x1[xo + 1u]), tfq6_fma4_f(wf0, float4(x1[xo]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(x2[xo + 1u]), tfq6_fma4_f(wf0, float4(x2[xo]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(x3[xo + 1u]), tfq6_fma4_f(wf0, float4(x3[xo]), b3));
                tfq6_tiny_decode_fb4_3_4(c, lane, b_t0, b_t1, b_p0, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                const uint xo2 = xo + 4u;
                b0 = tfq6_fma4_f(wf1, float4(x0[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x0[xo2]), b0));
                b1 = tfq6_fma4_f(wf1, float4(x1[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x1[xo2]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(x2[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x2[xo2]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(x3[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x3[xo2]), b3));
            }
        } else {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl];
                const uint a_p0 = c.fb > 0u ? wa[c.f_off0] : 0u;
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl];
                const uint b_p0 = c.fb > 0u ? wb[c.f_off0] : 0u;
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_other(c, r2, lane, a_t0, a_t1, a_p0, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                b0 = tfq6_fma4_f(wf1, float4(x0[xo + 1u]), tfq6_fma4_f(wf0, float4(x0[xo]), b0));
                b1 = tfq6_fma4_f(wf1, float4(x1[xo + 1u]), tfq6_fma4_f(wf0, float4(x1[xo]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(x2[xo + 1u]), tfq6_fma4_f(wf0, float4(x2[xo]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(x3[xo + 1u]), tfq6_fma4_f(wf0, float4(x3[xo]), b3));
                tfq6_tiny_decode_other(c, r2, lane, b_t0, b_t1, b_p0, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                const uint xo2 = xo + 4u;
                b0 = tfq6_fma4_f(wf1, float4(x0[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x0[xo2]), b0));
                b1 = tfq6_fma4_f(wf1, float4(x1[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x1[xo2]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(x2[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x2[xo2]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(x3[xo2 + 1u]), tfq6_fma4_f(wf0, float4(x3[xo2]), b3));
            }
        }
        const float r0v = b0 + simd_shuffle_xor(b0, 1);
        const float r1v = b1 + simd_shuffle_xor(b1, 1);
        const float r2v = (nb >= 3u) ? (b2 + simd_shuffle_xor(b2, 1)) : 0.0f;
        const float r3v = (nb >= 4u) ? (b3 + simd_shuffle_xor(b3, 1)) : 0.0f;
        if ((lane & 1u) == 0u) {
            const uint row_in_rb = rsg * 16u + (uint(lane) >> 1);
            sm_out[0][b][row_in_rb] = r0v;
            sm_out[1][b][row_in_rb] = r1v;
            if (nb >= 3u) sm_out[2][b][row_in_rb] = r2v;
            if (nb >= 4u) sm_out[3][b][row_in_rb] = r3v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(sg) < nb) {
        const uint m = uint(sg);
        const uint u = units[m];
        const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * 4ul;
        const float unit_sc = tfq6_unit_f32(r2);
        const device float* asx = ACT_SXS + ulong(u) * 4u;
        float4 v = float4(0.0f);
        for (uint k = 0u; k < 4u; ++k) {
            const float sc_k = (float(sc_row[k]) * unit_sc) * asx[k];
            v.x = fma(sm_out[m][k][lane],       sc_k, v.x);
            v.y = fma(sm_out[m][k][lane + 32u], sc_k, v.y);
            v.z = fma(sm_out[m][k][lane + 64u], sc_k, v.z);
            v.w = fma(sm_out[m][k][lane + 96u], sc_k, v.w);
        }
        tfq6_fwht128_simd4(v, lane);
        if (((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC)) {
            const device half* svp = su_sv + desc.sv_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        device bfloat* out = u < routed ? Y_OUT + ulong(u) * n : Y_SHARED + ulong(u - routed) * n;
        tfq6_store4_padded(out, r0, n, lane, v, 0u);
    }
}

[[max_total_threads_per_threadgroup(512)]]
kernel void tfq6_mr_down_preq_nb58(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device Tfq6ExpertDesc* descs [[buffer(3)]],
    const device half* ACT_Q           [[buffer(4)]],
    const device float* ACT_SXS        [[buffer(5)]],
    const device Tfq6MoeTile* tiles    [[buffer(6)]],
    const device uint* bucket_slots    [[buffer(7)]],
    device bfloat* Y_OUT               [[buffer(8)]],
    device bfloat* Y_SHARED            [[buffer(9)]],
    constant Tfq6Blocks& P             [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x, job = gid.y, r0 = rb * 128u, n = P.hidden, routed = P.rows * P.top;
    const Tfq6MoeTile tile = tiles[job];
    if (tile.nb < 5u) return;
    const uint nb = min(tile.nb, 8u), expert = tile.expert;
    const bool is_shared = (expert == P.shared);
    threadgroup uint sm_u[8];
    if (sg == 0u && lane < nb) {
        sm_u[lane] = is_shared ? (routed + tile.pad0 + uint(lane)) : bucket_slots[tile.off + uint(lane)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup union {
        half sx[4][8][128];
        float sm_out[8][4][128];
    } smem;
    const uint tot_q = nb * 4u;
    for (uint q = uint(sg); q < tot_q; q += 16u) {
        const uint qm = q >> 2, qb = q & 3u, u = sm_u[qm];
        const device half4* src = reinterpret_cast<const device half4*>(ACT_Q + ulong(u) * 512u + qb * 128u);
        reinterpret_cast<threadgroup half4*>(smem.sx[qb][qm])[lane] = src[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Tfq6ExpertDesc desc = descs[expert];
    const uint r2 = desc.rate_x2;
    const Tfq6TinyCfg c = tfq6_tiny_cfg(r2, lane);
    const ulong blk_stride = 64ul * ulong(c.tw), tc8_stride = 8ul * ulong(c.tw);
    const uint half_b = uint(sg) >> 3, rsg = uint(sg) & 7u;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * 4ul * blk_stride + ulong(rsg) * ulong(c.tw);
    const uint col_off = (uint(lane) & 1u) * 2u;
    float s0_0 = 0.0f, s1_0 = 0.0f, s2_0 = 0.0f, s3_0 = 0.0f, s4_0 = 0.0f, s5_0 = 0.0f, s6_0 = 0.0f, s7_0 = 0.0f;
    float s0_1 = 0.0f, s1_1 = 0.0f, s2_1 = 0.0f, s3_1 = 0.0f, s4_1 = 0.0f, s5_1 = 0.0f, s6_1 = 0.0f, s7_1 = 0.0f;
    for (uint bi = 0u; bi < 2u; ++bi) {
        const uint b = half_b * 2u + bi;
        const device uint* blk = W_rb + ulong(b) * blk_stride;
        const threadgroup half4* x0 = reinterpret_cast<const threadgroup half4*>(smem.sx[b][0]) + col_off;
        const threadgroup half4* x1 = reinterpret_cast<const threadgroup half4*>(smem.sx[b][1]) + col_off;
        const threadgroup half4* x2 = reinterpret_cast<const threadgroup half4*>(smem.sx[b][2]) + col_off;
        const threadgroup half4* x3 = reinterpret_cast<const threadgroup half4*>(smem.sx[b][3]) + col_off;
        const threadgroup half4* x4 = reinterpret_cast<const threadgroup half4*>(smem.sx[b][4]) + col_off;
        const threadgroup half4* x5 = reinterpret_cast<const threadgroup half4*>(smem.sx[b][5]) + col_off;
        const threadgroup half4* x6 = reinterpret_cast<const threadgroup half4*>(smem.sx[b][6]) + col_off;
        const threadgroup half4* x7 = reinterpret_cast<const threadgroup half4*>(smem.sx[b][7]) + col_off;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        if (c.fb == 3u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl];
                const uint a_p0 = wa[c.f_off0], a_p1 = wa[c.f_off0 + 8u], a_p2 = wa[c.f_off0 + 16u];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl];
                const uint b_p0 = wb[c.f_off0], b_p1 = wb[c.f_off0 + 8u], b_p2 = wb[c.f_off0 + 16u];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb3(c, lane, a_t0, a_t1, a_p0, a_p1, a_p2, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                TFQ6_ACC8(xo)
                tfq6_tiny_decode_fb3(c, lane, b_t0, b_t1, b_p0, b_p1, b_p2, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                TFQ6_ACC8(xo + 4u)
            }
        } else if (r2 == 8u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb2_2_10(c, lane, a_t0, a_t1, a_p0, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                TFQ6_ACC8(xo)
                tfq6_tiny_decode_fb2_2_10(c, lane, b_t0, b_t1, b_p0, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                TFQ6_ACC8(xo + 4u)
            }
        } else if (r2 == 7u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb2_1_6(c, lane, a_t0, a_t1, a_p0, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                TFQ6_ACC8(xo)
                tfq6_tiny_decode_fb2_1_6(c, lane, b_t0, b_t1, b_p0, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                TFQ6_ACC8(xo + 4u)
            }
        } else if (c.fb == 4u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_fb4_3_4(c, lane, a_t0, a_t1, a_p0, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                TFQ6_ACC8(xo)
                tfq6_tiny_decode_fb4_3_4(c, lane, b_t0, b_t1, b_p0, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                TFQ6_ACC8(xo + 4u)
            }
        } else {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl];
                const uint a_p0 = c.fb > 0u ? wa[c.f_off0] : 0u;
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl];
                const uint b_p0 = c.fb > 0u ? wb[c.f_off0] : 0u;
                char4 w0, w1; const uint xo = 4u * tc8;
                tfq6_tiny_decode_other(c, r2, lane, a_t0, a_t1, a_p0, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                TFQ6_ACC8(xo)
                tfq6_tiny_decode_other(c, r2, lane, b_t0, b_t1, b_p0, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                TFQ6_ACC8(xo + 4u)
            }
        }
        const float r0v = b0 + simd_shuffle_xor(b0, 1);
        const float r1v = b1 + simd_shuffle_xor(b1, 1);
        const float r2v = b2 + simd_shuffle_xor(b2, 1);
        const float r3v = b3 + simd_shuffle_xor(b3, 1);
        const float r4v = b4 + simd_shuffle_xor(b4, 1);
        const float r5v = (nb >= 6u) ? (b5 + simd_shuffle_xor(b5, 1)) : 0.0f;
        const float r6v = (nb >= 7u) ? (b6 + simd_shuffle_xor(b6, 1)) : 0.0f;
        const float r7v = (nb >= 8u) ? (b7 + simd_shuffle_xor(b7, 1)) : 0.0f;
        if (bi == 0u) {
            s0_0 = r0v; s1_0 = r1v; s2_0 = r2v; s3_0 = r3v; s4_0 = r4v; s5_0 = r5v; s6_0 = r6v; s7_0 = r7v;
        } else {
            s0_1 = r0v; s1_1 = r1v; s2_1 = r2v; s3_1 = r3v; s4_1 = r4v; s5_1 = r5v; s6_1 = r6v; s7_1 = r7v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((lane & 1u) == 0u) {
        const uint row_in_rb = rsg * 16u + (uint(lane) >> 1);
        const uint b_lo = half_b * 2u;
        const uint b_hi = b_lo + 1u;
        smem.sm_out[0][b_lo][row_in_rb] = s0_0; smem.sm_out[0][b_hi][row_in_rb] = s0_1;
        smem.sm_out[1][b_lo][row_in_rb] = s1_0; smem.sm_out[1][b_hi][row_in_rb] = s1_1;
        smem.sm_out[2][b_lo][row_in_rb] = s2_0; smem.sm_out[2][b_hi][row_in_rb] = s2_1;
        smem.sm_out[3][b_lo][row_in_rb] = s3_0; smem.sm_out[3][b_hi][row_in_rb] = s3_1;
        smem.sm_out[4][b_lo][row_in_rb] = s4_0; smem.sm_out[4][b_hi][row_in_rb] = s4_1;
        if (nb >= 6u) { smem.sm_out[5][b_lo][row_in_rb] = s5_0; smem.sm_out[5][b_hi][row_in_rb] = s5_1; }
        if (nb >= 7u) { smem.sm_out[6][b_lo][row_in_rb] = s6_0; smem.sm_out[6][b_hi][row_in_rb] = s6_1; }
        if (nb >= 8u) { smem.sm_out[7][b_lo][row_in_rb] = s7_0; smem.sm_out[7][b_hi][row_in_rb] = s7_1; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(sg) < nb) {
        const uint m = uint(sg);
        const uint u = sm_u[m];
        const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * 4ul;
        const float unit_sc = tfq6_unit_f32(r2);
        const device float* asx = ACT_SXS + ulong(u) * 4u;
        float4 v = float4(0.0f);
        for (uint k = 0u; k < 4u; ++k) {
            const float sc_k = (float(sc_row[k]) * unit_sc) * asx[k];
            v.x = fma(smem.sm_out[m][k][lane],       sc_k, v.x);
            v.y = fma(smem.sm_out[m][k][lane + 32u], sc_k, v.y);
            v.z = fma(smem.sm_out[m][k][lane + 64u], sc_k, v.z);
            v.w = fma(smem.sm_out[m][k][lane + 96u], sc_k, v.w);
        }
        tfq6_fwht128_simd4(v, lane);
        if (((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC)) {
            const device half* svp = su_sv + desc.sv_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        device bfloat* out = u < routed ? Y_OUT + ulong(u) * n : Y_SHARED + ulong(u - routed) * n;
        tfq6_store4_padded(out, r0, n, lane, v, 0u);
    }
}
