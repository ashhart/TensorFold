// Multi-row bucketed gate+up TFP6 kernels for nb==1, nb==2..4, and nb==5..8.

[[max_total_threads_per_threadgroup(256)]]
kernel void tfq6_mr_gu_k16_rb2_nb1(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device Tfq6ExpertDesc* descs_g [[buffer(3)]],
    const device Tfq6ExpertDesc* descs_u [[buffer(4)]],
    const device bfloat* X             [[buffer(5)]],
    const device Tfq6MoeTile* tiles    [[buffer(6)]],
    const device uint* bucket_slots    [[buffer(7)]],
    device float* DOT                  [[buffer(8)]],
    device float* XSC                  [[buffer(9)]],
    constant Tfq6Blocks& P             [[buffer(10)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    (void)scales;
    const uint bc = gid.x, rb_pair = gid.y, job = gid.z >> 1, proj = gid.z & 1u;
    const Tfq6MoeTile tile = tiles[job];
    if (tile.nb == 0u) return;
    const uint expert = tile.expert, routed = P.rows * P.top;
    const bool is_shared = (expert == P.shared);
    const uint u0 = is_shared ? (routed + tile.pad0) : bucket_slots[tile.off];
    Tfq6ExpertDesc desc = (proj == 0u) ? descs_g[expert] : descs_u[expert];
    const bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    threadgroup half sx[128];
    threadgroup float sxs;
    if (sg == 0u) {
        const uint row_idx = is_shared ? tile.pad0 : (u0 / P.top);
        tfq6_quant128_h16(X + ulong(row_idx) * P.hidden, su_ptr, has_su, bc * 128u, P.hidden, lane, sx, &sxs);
        if (lane == 0u) XSC[ulong(2u * u0 + proj) * 16u + bc] = sxs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r2 = desc.rate_x2;
    const Tfq6TinyCfg c = tfq6_tiny_cfg(r2, lane);
    const ulong blk_stride = 64ul * ulong(c.tw), rb_stride = 16ul * blk_stride, tc8_stride = 8ul * ulong(c.tw);
    const uint col_off = (uint(lane) & 1u) * 2u;
    const threadgroup half4* x0 = reinterpret_cast<const threadgroup half4*>(sx) + col_off;
    (void)rb_pair;
    for (uint rb = 0u; rb < 4u; ++rb) {
        const device uint* blk = W + desc.word_off + ulong(rb) * rb_stride + ulong(bc) * blk_stride + ulong(sg) * ulong(c.tw);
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
        if ((lane & 1u) == 0u) DOT[(ulong(2u * u0 + proj) * 16u + bc) * P.inter + rb * 128u + uint(sg) * 16u + (uint(lane) >> 1)] = bacc;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tfq6_mr_gu_k16_rb2_nb24(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device Tfq6ExpertDesc* descs_g [[buffer(3)]],
    const device Tfq6ExpertDesc* descs_u [[buffer(4)]],
    const device bfloat* X             [[buffer(5)]],
    const device Tfq6MoeTile* tiles    [[buffer(6)]],
    const device uint* bucket_slots    [[buffer(7)]],
    device float* DOT                  [[buffer(8)]],
    device float* XSC                  [[buffer(9)]],
    constant Tfq6Blocks& P             [[buffer(10)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    (void)scales;
    const uint bc = gid.x, rb_pair = gid.y, job = gid.z >> 1, proj = gid.z & 1u;
    const Tfq6MoeTile tile = tiles[job];
    if (tile.nb < 2u) return;
    const uint nb = min(tile.nb, 4u), expert = tile.expert, routed = P.rows * P.top;
    const bool is_shared = (expert == P.shared);
    Tfq6ExpertDesc desc = (proj == 0u) ? descs_g[expert] : descs_u[expert];
    const bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    threadgroup half sx[4][128];
    threadgroup float sxs[4];
    threadgroup uint sm_u[4];
    if (uint(sg) < nb) {
        const uint m = uint(sg);
        const uint u = is_shared ? (routed + tile.pad0 + m) : bucket_slots[tile.off + m];
        if (lane == 0u) sm_u[m] = u;
        const uint row_idx = is_shared ? (tile.pad0 + m) : (u / P.top);
        tfq6_quant128_h16(X + ulong(row_idx) * P.hidden, su_ptr, has_su, bc * 128u, P.hidden, lane, sx[m], &sxs[m]);
        if (lane == 0u && rb_pair == 0u) XSC[ulong(2u * u + proj) * 16u + bc] = sxs[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r2 = desc.rate_x2;
    const Tfq6TinyCfg c = tfq6_tiny_cfg(r2, lane);
    const ulong blk_stride = 64ul * ulong(c.tw), rb_stride = 16ul * blk_stride, tc8_stride = 8ul * ulong(c.tw);
    const uint col_off = (uint(lane) & 1u) * 2u;
    for (uint dr = 0u; dr < 2u; ++dr) {
        const uint rb = rb_pair * 2u + dr;
        const device uint* blk = W + desc.word_off + ulong(rb) * rb_stride + ulong(bc) * blk_stride + ulong(sg) * ulong(c.tw);
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (c.fb == 3u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl];
                const uint a_p0 = wa[c.f_off0], a_p1 = wa[c.f_off0 + 8u], a_p2 = wa[c.f_off0 + 16u];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl];
                const uint b_p0 = wb[c.f_off0], b_p1 = wb[c.f_off0 + 8u], b_p2 = wb[c.f_off0 + 16u];
                char4 w0, w1;
                tfq6_tiny_decode_fb3(c, lane, a_t0, a_t1, a_p0, a_p1, a_p2, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                const uint xo = 4u * tc8 + col_off;
                b0 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[0])[xo + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[0])[xo]), b0));
                b1 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[1])[xo + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[1])[xo]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[2])[xo + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[2])[xo]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[3])[xo + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[3])[xo]), b3));
                tfq6_tiny_decode_fb3(c, lane, b_t0, b_t1, b_p0, b_p1, b_p2, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                const uint xo2 = xo + 4u;
                b0 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[0])[xo2 + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[0])[xo2]), b0));
                b1 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[1])[xo2 + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[1])[xo2]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[2])[xo2 + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[2])[xo2]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[3])[xo2 + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[3])[xo2]), b3));
            }
        } else if (r2 == 8u || r2 == 7u || c.fb == 4u) {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.r_ge32 ? 0u : wa[c.widx_cl], a_p0 = wa[c.f_off0];
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.r_ge32 ? 0u : wb[c.widx_cl], b_p0 = wb[c.f_off0];
                char4 w0, w1;
                if (r2 == 8u) tfq6_tiny_decode_fb2_2_10(c, lane, a_t0, a_t1, a_p0, w0, w1);
                else if (r2 == 7u) tfq6_tiny_decode_fb2_1_6(c, lane, a_t0, a_t1, a_p0, w0, w1);
                else tfq6_tiny_decode_fb4_3_4(c, lane, a_t0, a_t1, a_p0, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                const uint xo = 4u * tc8 + col_off;
                b0 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[0])[xo + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[0])[xo]), b0));
                b1 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[1])[xo + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[1])[xo]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[2])[xo + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[2])[xo]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[3])[xo + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[3])[xo]), b3));
                if (r2 == 8u) tfq6_tiny_decode_fb2_2_10(c, lane, b_t0, b_t1, b_p0, w0, w1);
                else if (r2 == 7u) tfq6_tiny_decode_fb2_1_6(c, lane, b_t0, b_t1, b_p0, w0, w1);
                else tfq6_tiny_decode_fb4_3_4(c, lane, b_t0, b_t1, b_p0, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                const uint xo2 = xo + 4u;
                b0 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[0])[xo2 + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[0])[xo2]), b0));
                b1 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[1])[xo2 + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[1])[xo2]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[2])[xo2 + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[2])[xo2]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[3])[xo2 + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[3])[xo2]), b3));
            }
        } else {
            for (uint tc8 = 0u; tc8 < 8u; tc8 += 2u) {
                const device uint* wa = blk + ulong(tc8) * tc8_stride, *wb = wa + tc8_stride;
                const uint a_t0 = c.widx == 0u ? TFQ6_SEED : wa[c.widx - 1u], a_t1 = c.R >= 32u ? 0u : wa[c.widx_cl];
                const uint a_p0 = c.fb > 0u ? wa[c.f_off0] : 0u;
                const uint b_t0 = c.widx == 0u ? TFQ6_SEED : wb[c.widx - 1u], b_t1 = c.R >= 32u ? 0u : wb[c.widx_cl];
                const uint b_p0 = c.fb > 0u ? wb[c.f_off0] : 0u;
                char4 w0, w1;
                tfq6_tiny_decode_other(c, r2, lane, a_t0, a_t1, a_p0, w0, w1);
                float4 wf0 = float4(w0), wf1 = float4(w1);
                const uint xo = 4u * tc8 + col_off;
                b0 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[0])[xo + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[0])[xo]), b0));
                b1 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[1])[xo + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[1])[xo]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[2])[xo + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[2])[xo]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[3])[xo + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[3])[xo]), b3));
                tfq6_tiny_decode_other(c, r2, lane, b_t0, b_t1, b_p0, w0, w1);
                wf0 = float4(w0); wf1 = float4(w1);
                const uint xo2 = xo + 4u;
                b0 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[0])[xo2 + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[0])[xo2]), b0));
                b1 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[1])[xo2 + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[1])[xo2]), b1));
                if (nb >= 3u) b2 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[2])[xo2 + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[2])[xo2]), b2));
                if (nb >= 4u) b3 = tfq6_fma4_f(wf1, float4(reinterpret_cast<const threadgroup half4*>(sx[3])[xo2 + 1u]), tfq6_fma4_f(wf0, float4(reinterpret_cast<const threadgroup half4*>(sx[3])[xo2]), b3));
            }
        }
        const float r0 = b0 + simd_shuffle_xor(b0, 1);
        const float r1 = b1 + simd_shuffle_xor(b1, 1);
        const float r2v = (nb >= 3u) ? (b2 + simd_shuffle_xor(b2, 1)) : 0.0f;
        const float r3 = (nb >= 4u) ? (b3 + simd_shuffle_xor(b3, 1)) : 0.0f;
        if ((lane & 1u) == 0u) {
            const uint out_row = rb * 128u + uint(sg) * 16u + (uint(lane) >> 1);
            DOT[(ulong(2u * sm_u[0] + proj) * 16u + bc) * P.inter + out_row] = r0;
            DOT[(ulong(2u * sm_u[1] + proj) * 16u + bc) * P.inter + out_row] = r1;
            if (nb >= 3u) DOT[(ulong(2u * sm_u[2] + proj) * 16u + bc) * P.inter + out_row] = r2v;
            if (nb >= 4u) DOT[(ulong(2u * sm_u[3] + proj) * 16u + bc) * P.inter + out_row] = r3;
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tfq6_mr_gu_k16_rb2_nb58(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device Tfq6ExpertDesc* descs_g [[buffer(3)]],
    const device Tfq6ExpertDesc* descs_u [[buffer(4)]],
    const device bfloat* X             [[buffer(5)]],
    const device Tfq6MoeTile* tiles    [[buffer(6)]],
    const device uint* bucket_slots    [[buffer(7)]],
    device float* DOT                  [[buffer(8)]],
    device float* XSC                  [[buffer(9)]],
    constant Tfq6Blocks& P             [[buffer(10)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    (void)scales;
    const uint bc = gid.x, rb_pair = gid.y, job = gid.z >> 1, proj = gid.z & 1u;
    const Tfq6MoeTile tile = tiles[job];
    if (tile.nb < 5u) return;
    const uint nb = min(tile.nb, 8u), expert = tile.expert, routed = P.rows * P.top;
    const bool is_shared = (expert == P.shared);
    Tfq6ExpertDesc desc = (proj == 0u) ? descs_g[expert] : descs_u[expert];
    const bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    threadgroup half sx[8][128];
    threadgroup float sxs[8];
    threadgroup uint sm_u[8];
    if (uint(sg) < nb) {
        const uint m = uint(sg);
        const uint u = is_shared ? (routed + tile.pad0 + m) : bucket_slots[tile.off + m];
        if (lane == 0u) sm_u[m] = u;
        const uint row_idx = is_shared ? (tile.pad0 + m) : (u / P.top);
        tfq6_quant128_h16(X + ulong(row_idx) * P.hidden, su_ptr, has_su, bc * 128u, P.hidden, lane, sx[m], &sxs[m]);
        if (lane == 0u && rb_pair == 0u) XSC[ulong(2u * u + proj) * 16u + bc] = sxs[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r2 = desc.rate_x2;
    const Tfq6TinyCfg c = tfq6_tiny_cfg(r2, lane);
    const ulong blk_stride = 64ul * ulong(c.tw), rb_stride = 16ul * blk_stride, tc8_stride = 8ul * ulong(c.tw);
    const uint col_off = (uint(lane) & 1u) * 2u;
    const threadgroup half4* x0 = reinterpret_cast<const threadgroup half4*>(sx[0]) + col_off;
    const threadgroup half4* x1 = reinterpret_cast<const threadgroup half4*>(sx[1]) + col_off;
    const threadgroup half4* x2 = reinterpret_cast<const threadgroup half4*>(sx[2]) + col_off;
    const threadgroup half4* x3 = reinterpret_cast<const threadgroup half4*>(sx[3]) + col_off;
    const threadgroup half4* x4 = reinterpret_cast<const threadgroup half4*>(sx[4]) + col_off;
    const threadgroup half4* x5 = reinterpret_cast<const threadgroup half4*>(sx[5]) + col_off;
    const threadgroup half4* x6 = reinterpret_cast<const threadgroup half4*>(sx[6]) + col_off;
    const threadgroup half4* x7 = reinterpret_cast<const threadgroup half4*>(sx[7]) + col_off;
    for (uint dr = 0u; dr < 2u; ++dr) {
        const uint rb = rb_pair * 2u + dr;
        const device uint* blk = W + desc.word_off + ulong(rb) * rb_stride + ulong(bc) * blk_stride + ulong(sg) * ulong(c.tw);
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
        if ((lane & 1u) == 0u) {
            const uint out_row = rb * 128u + uint(sg) * 16u + (uint(lane) >> 1);
            DOT[(ulong(2u * sm_u[0] + proj) * 16u + bc) * P.inter + out_row] = r0v;
            DOT[(ulong(2u * sm_u[1] + proj) * 16u + bc) * P.inter + out_row] = r1v;
            DOT[(ulong(2u * sm_u[2] + proj) * 16u + bc) * P.inter + out_row] = r2v;
            DOT[(ulong(2u * sm_u[3] + proj) * 16u + bc) * P.inter + out_row] = r3v;
            DOT[(ulong(2u * sm_u[4] + proj) * 16u + bc) * P.inter + out_row] = r4v;
            if (nb >= 6u) DOT[(ulong(2u * sm_u[5] + proj) * 16u + bc) * P.inter + out_row] = r5v;
            if (nb >= 7u) DOT[(ulong(2u * sm_u[6] + proj) * 16u + bc) * P.inter + out_row] = r6v;
            if (nb >= 8u) DOT[(ulong(2u * sm_u[7] + proj) * 16u + bc) * P.inter + out_row] = r7v;
        }
    }
}
