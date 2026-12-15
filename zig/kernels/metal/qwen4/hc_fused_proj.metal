// HC down/inject projections with their stream activations, and the up projection fused with the stream mix.

TF_INLINE ushort tf_hc_fused_act(float raw_val, uint streams, bool injection) {
    const float divided = tf_wo_bf(tf_wo_round(tf_wo_bf(tf_wo_round(raw_val)) / float(streams)));
    const float e = metal::precise::exp(-metal::abs(divided));
    if (injection) {
        const float sig = (divided < 0.0f ? e : 1.0f) / (1.0f + e);
        return tf_wo_round(2.0f * tf_wo_bf(tf_wo_round(sig)));
    }
    const float silu = (divided < 0.0f ? divided * e : divided) / (1.0f + e);
    return tf_wo_round(silu);
}

// One row: grid ((n_down + n_inj + 1) / 2) at two columns per group; more rows: grid (n_down + n_inj, (rows + 3) / 4).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_hc_down_inject_act_fused(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_down [[buffer(1)]], device const uchar* s_down [[buffer(2)]], device const uchar* b_down [[buffer(3)]],
    device const uchar* w_inj [[buffer(4)]], device const uchar* s_inj [[buffer(5)]], device const uchar* b_inj [[buffer(6)]],
    device ushort* out_low [[buffer(7)]], device ushort* out_inj [[buffer(8)]],
    constant TfHcDownInjP& p [[buffer(9)]],
    uint lid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint k_u = p.k;
    const uint lane = lid & 31u, sg = lid >> 5;
    const uint total_cols = p.n_down + p.n_inj;
    if (p.rows == 1u) {
        const uint gcol0 = group.x * 2u;
        if (gcol0 >= total_cols) return;
        const uint gcol1 = gcol0 + 1u;
        const bool has1 = (gcol1 < total_cols);
        const bool is_inj0 = (gcol0 >= p.n_down);
        const bool is_inj1 = has1 ? (gcol1 >= p.n_down) : is_inj0;
        const uint col0 = is_inj0 ? (gcol0 - p.n_down) : gcol0;
        const uint col1 = has1 ? (is_inj1 ? (gcol1 - p.n_down) : gcol1) : col0;
        const device uchar* w0_base = is_inj0 ? w_inj : w_down;
        const device uchar* s0_base = is_inj0 ? s_inj : s_down;
        const device uchar* b0_base = is_inj0 ? b_inj : b_down;
        const device uchar* w1_base = is_inj1 ? w_inj : w_down;
        const device uchar* s1_base = is_inj1 ? s_inj : s_down;
        const device uchar* b1_base = is_inj1 ? b_inj : b_down;
        float a0 = 0.0f, a1 = 0.0f;
        if (p.format == 2u) {
            const uint kgroups = k_u >> 6;
            device const uchar* wc0 = w0_base + (TF_INDEX)col0 * k_u;
            device const ushort* sc0 = reinterpret_cast<device const ushort*>(s0_base) + (TF_INDEX)col0 * kgroups;
            device const ushort* bi0 = reinterpret_cast<device const ushort*>(b0_base) + (TF_INDEX)col0 * kgroups;
            device const uchar* wc1 = w1_base + (TF_INDEX)col1 * k_u;
            device const ushort* sc1 = reinterpret_cast<device const ushort*>(s1_base) + (TF_INDEX)col1 * kgroups;
            device const ushort* bi1 = reinterpret_cast<device const ushort*>(b1_base) + (TF_INDEX)col1 * kgroups;
            for (uint k0 = lid * 16u; k0 < k_u; k0 += 4096u) {
                const uint gi = k0 >> 6;
                const float4 x0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(x + k0)[0]);
                const float4 x1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(x + k0)[1]);
                const float4 x2 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(x + k0)[2]);
                const float4 x3 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(x + k0)[3]);
                {
                    const float s = tf_wo_bf(sc0[gi]), b = tf_wo_bf(bi0[gi]);
                    const uchar4 u0 = reinterpret_cast<device const uchar4*>(wc0 + k0)[0];
                    const uchar4 u1 = reinterpret_cast<device const uchar4*>(wc0 + k0)[1];
                    const uchar4 u2 = reinterpret_cast<device const uchar4*>(wc0 + k0)[2];
                    const uchar4 u3 = reinterpret_cast<device const uchar4*>(wc0 + k0)[3];
                    a0 = TF_FMA(x0.x, TF_FMA(float(u0.x), s, b), a0); a0 = TF_FMA(x0.y, TF_FMA(float(u0.y), s, b), a0);
                    a0 = TF_FMA(x0.z, TF_FMA(float(u0.z), s, b), a0); a0 = TF_FMA(x0.w, TF_FMA(float(u0.w), s, b), a0);
                    a0 = TF_FMA(x1.x, TF_FMA(float(u1.x), s, b), a0); a0 = TF_FMA(x1.y, TF_FMA(float(u1.y), s, b), a0);
                    a0 = TF_FMA(x1.z, TF_FMA(float(u1.z), s, b), a0); a0 = TF_FMA(x1.w, TF_FMA(float(u1.w), s, b), a0);
                    a0 = TF_FMA(x2.x, TF_FMA(float(u2.x), s, b), a0); a0 = TF_FMA(x2.y, TF_FMA(float(u2.y), s, b), a0);
                    a0 = TF_FMA(x2.z, TF_FMA(float(u2.z), s, b), a0); a0 = TF_FMA(x2.w, TF_FMA(float(u2.w), s, b), a0);
                    a0 = TF_FMA(x3.x, TF_FMA(float(u3.x), s, b), a0); a0 = TF_FMA(x3.y, TF_FMA(float(u3.y), s, b), a0);
                    a0 = TF_FMA(x3.z, TF_FMA(float(u3.z), s, b), a0); a0 = TF_FMA(x3.w, TF_FMA(float(u3.w), s, b), a0);
                }
                if (has1) {
                    const float s = tf_wo_bf(sc1[gi]), b = tf_wo_bf(bi1[gi]);
                    const uchar4 u0 = reinterpret_cast<device const uchar4*>(wc1 + k0)[0];
                    const uchar4 u1 = reinterpret_cast<device const uchar4*>(wc1 + k0)[1];
                    const uchar4 u2 = reinterpret_cast<device const uchar4*>(wc1 + k0)[2];
                    const uchar4 u3 = reinterpret_cast<device const uchar4*>(wc1 + k0)[3];
                    a1 = TF_FMA(x0.x, TF_FMA(float(u0.x), s, b), a1); a1 = TF_FMA(x0.y, TF_FMA(float(u0.y), s, b), a1);
                    a1 = TF_FMA(x0.z, TF_FMA(float(u0.z), s, b), a1); a1 = TF_FMA(x0.w, TF_FMA(float(u0.w), s, b), a1);
                    a1 = TF_FMA(x1.x, TF_FMA(float(u1.x), s, b), a1); a1 = TF_FMA(x1.y, TF_FMA(float(u1.y), s, b), a1);
                    a1 = TF_FMA(x1.z, TF_FMA(float(u1.z), s, b), a1); a1 = TF_FMA(x1.w, TF_FMA(float(u1.w), s, b), a1);
                    a1 = TF_FMA(x2.x, TF_FMA(float(u2.x), s, b), a1); a1 = TF_FMA(x2.y, TF_FMA(float(u2.y), s, b), a1);
                    a1 = TF_FMA(x2.z, TF_FMA(float(u2.z), s, b), a1); a1 = TF_FMA(x2.w, TF_FMA(float(u2.w), s, b), a1);
                    a1 = TF_FMA(x3.x, TF_FMA(float(u3.x), s, b), a1); a1 = TF_FMA(x3.y, TF_FMA(float(u3.y), s, b), a1);
                    a1 = TF_FMA(x3.z, TF_FMA(float(u3.z), s, b), a1); a1 = TF_FMA(x3.w, TF_FMA(float(u3.w), s, b), a1);
                }
            }
        } else {
            device const ushort* wc0 = reinterpret_cast<device const ushort*>(w0_base) + (TF_INDEX)col0 * k_u;
            device const ushort* wc1 = reinterpret_cast<device const ushort*>(w1_base) + (TF_INDEX)col1 * k_u;
            for (uint k0 = lid * 8u; k0 < k_u; k0 += 2048u) {
                const float4 x0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(x + k0)[0]);
                const float4 x1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(x + k0)[1]);
                const float4 u0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wc0 + k0)[0]);
                const float4 u1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wc0 + k0)[1]);
                a0 = TF_FMA(x0.x, u0.x, a0); a0 = TF_FMA(x0.y, u0.y, a0); a0 = TF_FMA(x0.z, u0.z, a0); a0 = TF_FMA(x0.w, u0.w, a0);
                a0 = TF_FMA(x1.x, u1.x, a0); a0 = TF_FMA(x1.y, u1.y, a0); a0 = TF_FMA(x1.z, u1.z, a0); a0 = TF_FMA(x1.w, u1.w, a0);
                if (has1) {
                    const float4 v0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wc1 + k0)[0]);
                    const float4 v1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wc1 + k0)[1]);
                    a1 = TF_FMA(x0.x, v0.x, a1); a1 = TF_FMA(x0.y, v0.y, a1); a1 = TF_FMA(x0.z, v0.z, a1); a1 = TF_FMA(x0.w, v0.w, a1);
                    a1 = TF_FMA(x1.x, v1.x, a1); a1 = TF_FMA(x1.y, v1.y, a1); a1 = TF_FMA(x1.z, v1.z, a1); a1 = TF_FMA(x1.w, v1.w, a1);
                }
            }
        }
        threadgroup float sm0[8], sm1[8];
        const float s0 = simd_sum(a0), s1 = simd_sum(a1);
        if (lane == 0u) { sm0[sg] = s0; sm1[sg] = s1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            const float v0 = sm0[0] + sm0[1] + sm0[2] + sm0[3] + sm0[4] + sm0[5] + sm0[6] + sm0[7];
            const ushort b0 = tf_hc_fused_act(v0, p.streams, is_inj0);
            if (is_inj0) out_inj[col0] = b0; else out_low[col0] = b0;
            if (has1) {
                const float v1 = sm1[0] + sm1[1] + sm1[2] + sm1[3] + sm1[4] + sm1[5] + sm1[6] + sm1[7];
                const ushort b1 = tf_hc_fused_act(v1, p.streams, is_inj1);
                if (is_inj1) out_inj[col1] = b1; else out_low[col1] = b1;
            }
        }
        return;
    }
    const uint gcol = group.x;
    if (gcol >= total_cols) return;
    const bool is_inj = (gcol >= p.n_down);
    const uint col = is_inj ? (gcol - p.n_down) : gcol;
    const device uchar* w = is_inj ? w_inj : w_down;
    const device uchar* s = is_inj ? s_inj : s_down;
    const device uchar* b = is_inj ? b_inj : b_down;
    const uint row0 = group.y * 4u;
    if (row0 >= p.rows) return;
    const uint nrows = min(4u, p.rows - row0);
    device const ushort* xrow[4];
    for (uint r = 0u; r < 4u; ++r)
        xrow[r] = x + (TF_INDEX)(row0 + r < p.rows ? row0 + r : p.rows - 1u) * k_u;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (p.format == 2u) {
        const uint kgroups = k_u >> 6;
        device const uchar* wcol = w + (TF_INDEX)col * k_u;
        device const ushort* scol = reinterpret_cast<device const ushort*>(s) + (TF_INDEX)col * kgroups;
        device const ushort* bcol = reinterpret_cast<device const ushort*>(b) + (TF_INDEX)col * kgroups;
        for (uint k0 = lid * 8u; k0 < k_u; k0 += 2048u) {
            const uint gi = k0 >> 6;
            const float sc = tf_wo_bf(scol[gi]);
            const float bi = tf_wo_bf(bcol[gi]);
            const uchar4 w0 = reinterpret_cast<device const uchar4*>(wcol + k0)[0];
            const uchar4 w1 = reinterpret_cast<device const uchar4*>(wcol + k0)[1];
            const float4 wf0 = float4(TF_FMA(float(w0.x), sc, bi), TF_FMA(float(w0.y), sc, bi), TF_FMA(float(w0.z), sc, bi), TF_FMA(float(w0.w), sc, bi));
            const float4 wf1 = float4(TF_FMA(float(w1.x), sc, bi), TF_FMA(float(w1.y), sc, bi), TF_FMA(float(w1.z), sc, bi), TF_FMA(float(w1.w), sc, bi));
            for (uint r = 0u; r < 4u; ++r) {
                const float4 x0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(xrow[r] + k0)[0]);
                const float4 x1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(xrow[r] + k0)[1]);
                float a = acc[r];
                a = TF_FMA(x0.x, wf0.x, a); a = TF_FMA(x0.y, wf0.y, a); a = TF_FMA(x0.z, wf0.z, a); a = TF_FMA(x0.w, wf0.w, a);
                a = TF_FMA(x1.x, wf1.x, a); a = TF_FMA(x1.y, wf1.y, a); a = TF_FMA(x1.z, wf1.z, a); a = TF_FMA(x1.w, wf1.w, a);
                acc[r] = a;
            }
        }
    } else {
        device const ushort* wcol = reinterpret_cast<device const ushort*>(w) + (TF_INDEX)col * k_u;
        for (uint k0 = lid * 8u; k0 < k_u; k0 += 2048u) {
            const float4 wf0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wcol + k0)[0]);
            const float4 wf1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wcol + k0)[1]);
            for (uint r = 0u; r < 4u; ++r) {
                const float4 x0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(xrow[r] + k0)[0]);
                const float4 x1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(xrow[r] + k0)[1]);
                float a = acc[r];
                a = TF_FMA(x0.x, wf0.x, a); a = TF_FMA(x0.y, wf0.y, a); a = TF_FMA(x0.z, wf0.z, a); a = TF_FMA(x0.w, wf0.w, a);
                a = TF_FMA(x1.x, wf1.x, a); a = TF_FMA(x1.y, wf1.y, a); a = TF_FMA(x1.z, wf1.z, a); a = TF_FMA(x1.w, wf1.w, a);
                acc[r] = a;
            }
        }
    }
    threadgroup float smem[8][4];
    for (uint r = 0u; r < 4u; ++r) {
        float sr = simd_sum(acc[r]);
        if (lane == 0u) smem[sg][r] = sr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint r = 0u; r < nrows; ++r) {
            float v = (lane < 8u) ? smem[lane][r] : 0.0f;
            v = simd_sum(v);
            if (lane == 0u) {
                const ushort bits = tf_hc_fused_act(v, p.streams, is_inj);
                if (is_inj) out_inj[(TF_INDEX)(row0 + r) * p.n_inj + col] = bits;
                else out_low[(TF_INDEX)(row0 + r) * p.n_down + col] = bits;
            }
        }
    }
}

// Up projection [streams * hidden, 256] plus the stream mix: grid (hidden / 8, (rows + 3) / 4) with 256 threads.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_hc_up_mix_fused(
    device const ushort* low [[buffer(0)]], device const ushort* normed [[buffer(1)]],
    device const uchar* w_up [[buffer(2)]], device const uchar* s_up [[buffer(3)]], device const uchar* b_up [[buffer(4)]],
    device ushort* out_mixed [[buffer(5)]], constant TfHcUpMixP& p [[buffer(6)]],
    uint lid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, sg = lid >> 5;
    const uint d = group.x * 8u + sg;
    if (d >= p.hidden) return;
    const uint D = p.hidden, S = p.streams, W = S * D;
    const uint k0 = lane * 8u, gi = lane >> 3;
    if (p.rows == 1u) {
        const float4 x0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(low + k0)[0]);
        const float4 x1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(low + k0)[1]);
        float mix_total = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            const uint wrow = s * D + d;
            float acc = 0.0f;
            if (p.format == 2u) {
                device const uchar* wp = w_up + (TF_INDEX)wrow * 256u + k0;
                const float sc = tf_wo_bf(reinterpret_cast<device const ushort*>(s_up)[(TF_INDEX)wrow * 4u + gi]);
                const float bi = tf_wo_bf(reinterpret_cast<device const ushort*>(b_up)[(TF_INDEX)wrow * 4u + gi]);
                const uchar4 w0 = reinterpret_cast<device const uchar4*>(wp)[0];
                const uchar4 w1 = reinterpret_cast<device const uchar4*>(wp)[1];
                acc = TF_FMA(x0.x, TF_FMA(float(w0.x), sc, bi), acc); acc = TF_FMA(x0.y, TF_FMA(float(w0.y), sc, bi), acc);
                acc = TF_FMA(x0.z, TF_FMA(float(w0.z), sc, bi), acc); acc = TF_FMA(x0.w, TF_FMA(float(w0.w), sc, bi), acc);
                acc = TF_FMA(x1.x, TF_FMA(float(w1.x), sc, bi), acc); acc = TF_FMA(x1.y, TF_FMA(float(w1.y), sc, bi), acc);
                acc = TF_FMA(x1.z, TF_FMA(float(w1.z), sc, bi), acc); acc = TF_FMA(x1.w, TF_FMA(float(w1.w), sc, bi), acc);
            } else {
                device const ushort* wp = reinterpret_cast<device const ushort*>(w_up) + (TF_INDEX)wrow * 256u + k0;
                const float4 w0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wp)[0]);
                const float4 w1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wp)[1]);
                acc = TF_FMA(x0.x, w0.x, acc); acc = TF_FMA(x0.y, w0.y, acc); acc = TF_FMA(x0.z, w0.z, acc); acc = TF_FMA(x0.w, w0.w, acc);
                acc = TF_FMA(x1.x, w1.x, acc); acc = TF_FMA(x1.y, w1.y, acc); acc = TF_FMA(x1.z, w1.z, acc); acc = TF_FMA(x1.w, w1.w, acc);
            }
            const float up_val = simd_sum(acc);
            if (lane == 0u) {
                const float uv = tf_wo_bf(tf_wo_round(up_val));
                const float sig = tf_wo_bf(tf_wo_round(1.0f / (1.0f + metal::exp(-uv))));
                const float nv = tf_wo_bf(normed[wrow]);
                mix_total += tf_wo_bf(tf_wo_round(sig * nv));
            }
        }
        if (lane == 0u) out_mixed[d] = tf_wo_round(mix_total / float(S));
        return;
    }
    const uint row0 = group.y * 4u;
    if (row0 >= p.rows) return;
    const uint nrows = min(4u, p.rows - row0);
    float4 x0[4], x1[4];
    for (uint r = 0u; r < 4u; ++r) {
        const uint rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1u);
        x0[r] = tf_wo_bf4(reinterpret_cast<device const ushort4*>(low + (TF_INDEX)rr * 256u + k0)[0]);
        x1[r] = tf_wo_bf4(reinterpret_cast<device const ushort4*>(low + (TF_INDEX)rr * 256u + k0)[1]);
    }
    float mix_total[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint s = 0u; s < S; ++s) {
        const uint wrow = s * D + d;
        float4 wf0, wf1;
        if (p.format == 2u) {
            device const uchar* wp = w_up + (TF_INDEX)wrow * 256u + k0;
            const float sc = tf_wo_bf(reinterpret_cast<device const ushort*>(s_up)[(TF_INDEX)wrow * 4u + gi]);
            const float bi = tf_wo_bf(reinterpret_cast<device const ushort*>(b_up)[(TF_INDEX)wrow * 4u + gi]);
            const uchar4 w0 = reinterpret_cast<device const uchar4*>(wp)[0];
            const uchar4 w1 = reinterpret_cast<device const uchar4*>(wp)[1];
            wf0 = float4(TF_FMA(float(w0.x), sc, bi), TF_FMA(float(w0.y), sc, bi), TF_FMA(float(w0.z), sc, bi), TF_FMA(float(w0.w), sc, bi));
            wf1 = float4(TF_FMA(float(w1.x), sc, bi), TF_FMA(float(w1.y), sc, bi), TF_FMA(float(w1.z), sc, bi), TF_FMA(float(w1.w), sc, bi));
        } else {
            device const ushort* wp = reinterpret_cast<device const ushort*>(w_up) + (TF_INDEX)wrow * 256u + k0;
            wf0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wp)[0]);
            wf1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wp)[1]);
        }
        for (uint r = 0u; r < 4u; ++r) {
            float acc = 0.0f;
            acc = TF_FMA(x0[r].x, wf0.x, acc); acc = TF_FMA(x0[r].y, wf0.y, acc); acc = TF_FMA(x0[r].z, wf0.z, acc); acc = TF_FMA(x0[r].w, wf0.w, acc);
            acc = TF_FMA(x1[r].x, wf1.x, acc); acc = TF_FMA(x1[r].y, wf1.y, acc); acc = TF_FMA(x1[r].z, wf1.z, acc); acc = TF_FMA(x1[r].w, wf1.w, acc);
            const float up_val = simd_sum(acc);
            if (lane == 0u && r < nrows) {
                const float uv = tf_wo_bf(tf_wo_round(up_val));
                const float sig = tf_wo_bf(tf_wo_round(1.0f / (1.0f + metal::exp(-uv))));
                const float nv = tf_wo_bf(normed[(TF_INDEX)(row0 + r) * W + wrow]);
                mix_total[r] += tf_wo_bf(tf_wo_round(sig * nv));
            }
        }
    }
    if (lane == 0u) {
        for (uint r = 0u; r < nrows; ++r)
            out_mixed[(TF_INDEX)(row0 + r) * D + d] = tf_wo_round(mix_total[r] / float(S));
    }
}
