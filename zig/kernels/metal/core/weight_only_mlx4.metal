// Vectorized MLX4 group-64 decode/prefill GEMM, fused HC up-mix, fused shared SwiGLU, and Metal 4 NAX16 kernels.
inline float tf_wo_meta_fast(device const uchar* bytes, ulong idx, int scale_kind) {
    if (scale_kind == 0) return tf_wo_bf(((const device ushort*)bytes)[idx]);
    if (scale_kind == 1) return float(((const device half*)bytes)[idx]);
    return ((const device float*)bytes)[idx];
}

inline ushort tf_wo_post(float x, uint act_mode, uint streams) {
    if (act_mode == 0u) return tf_wo_round(x);
    const float divided = tf_wo_bf(tf_wo_round(tf_wo_bf(tf_wo_round(x)) / float(streams)));
    const float e = metal::precise::exp(-metal::abs(divided));
    if (act_mode == 2u) {
        const float sig = tf_wo_bf(tf_wo_round((divided < 0.0f ? e : 1.0f) / (1.0f + e)));
        return tf_wo_round(2.0f * sig);
    }
    const float silu = (divided < 0.0f ? divided * e : divided) / (1.0f + e);
    return tf_wo_round(silu);
}

inline ushort tf_wo_swiglu_bf(float g_in, float u_in) {
    const float g = tf_wo_bf(tf_wo_round(g_in));
    const float u = tf_wo_bf(tf_wo_round(u_in));
    const float e = metal::precise::exp(-metal::abs(g));
    return tf_wo_round(tf_wo_bf(tf_wo_round((g < 0.0f ? g * e : g) / (1.0f + e))) * u);
}

inline float tf_wo_hc_sig(float u_in) {
    const float uf = tf_wo_bf(tf_wo_round(u_in));
    const float e = metal::precise::exp(-metal::abs(uf));
    return tf_wo_bf(tf_wo_round((uf < 0.0f ? e : 1.0f) / (1.0f + e)));
}

inline float tf_wo_nib8(uint q, float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7) {
    return fma(x0, float(q & 15u), fma(x1, float((q >> 4) & 15u), fma(x2, float((q >> 8) & 15u),
           fma(x3, float((q >> 12) & 15u), fma(x4, float((q >> 16) & 15u),
           fma(x5, float((q >> 20) & 15u), fma(x6, float((q >> 24) & 15u), x7 * float(q >> 28))))))));
}

inline float tf_wo_step8(ushort4 xa, ushort4 xb, uint q, float sc, float bi, float acc) {
    const float x0 = tf_wo_bf(xa.x), x1 = tf_wo_bf(xa.y), x2 = tf_wo_bf(xa.z), x3 = tf_wo_bf(xa.w);
    const float x4 = tf_wo_bf(xb.x), x5 = tf_wo_bf(xb.y), x6 = tf_wo_bf(xb.z), x7 = tf_wo_bf(xb.w);
    const float sx = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
    return fma(tf_wo_nib8(q, x0, x1, x2, x3, x4, x5, x6, x7), sc, fma(sx, bi, acc));
}

// Fast single-row MLX4 group-64 decode GEMV: 4 cols/SG (16 cols/TG), coalesced uint32 + ushort4 loads, 1 simd_sum.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_r1(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant uint4& layout [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, sg = lid >> 5;
    const uint col0 = group.x * 16u + sg * 4u;
    if (col0 >= uint(p.n)) return;
    const uint rem = min(4u, uint(p.n) - col0);
    const uint n_groups = uint(p.k) >> 6;
    const uint w_stride = uint(p.k) >> 3;
    const device uint* w0_ptr = (const device uint*)w + ulong(col0) * w_stride;
    const device uint* w1_ptr = (rem > 1u) ? (w0_ptr + w_stride) : w0_ptr;
    const device uint* w2_ptr = (rem > 2u) ? (w0_ptr + 2ul * w_stride) : w0_ptr;
    const device uint* w3_ptr = (rem > 3u) ? (w0_ptr + 3ul * w_stride) : w0_ptr;
    const device ushort4* x4 = (const device ushort4*)x;
    const ulong sb0 = ulong(col0) * n_groups;
    const ulong sb1 = (rem > 1u) ? (sb0 + n_groups) : sb0;
    const ulong sb2 = (rem > 2u) ? (sb0 + 2ul * n_groups) : sb0;
    const ulong sb3 = (rem > 3u) ? (sb0 + 3ul * n_groups) : sb0;
    const uint g_lane = lane >> 3, wi_lane = lane & 7u;
    const device ushort* s16 = (const device ushort*)s;
    const device ushort* b16 = (const device ushort*)b;
    const bool is_bf16 = (p.scale_kind == 0);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g0 = 0u; g0 < n_groups; g0 += 4u) {
        const uint g = g0 + g_lane;
        if (g < n_groups) {
            const uint word_idx = (g << 3) | wi_lane;
            const uint k4 = word_idx << 1;
            const ushort4 xa = x4[k4];
            const ushort4 xb = x4[k4 + 1u];
            const float x0 = tf_wo_bf(xa.x), x1 = tf_wo_bf(xa.y), x2 = tf_wo_bf(xa.z), x3 = tf_wo_bf(xa.w);
            const float x4f = tf_wo_bf(xb.x), x5 = tf_wo_bf(xb.y), x6 = tf_wo_bf(xb.z), x7 = tf_wo_bf(xb.w);
            const float sx = ((x0 + x1) + (x2 + x3)) + ((x4f + x5) + (x6 + x7));
            auto acc_col = [&](const device uint* wp, ulong sbi, thread float& acc) {
                const uint q = wp[word_idx];
                const float sc = is_bf16 ? tf_wo_bf(s16[sbi + g]) : tf_wo_meta_fast(s, sbi + g, p.scale_kind);
                const float bi = is_bf16 ? tf_wo_bf(b16[sbi + g]) : tf_wo_meta_fast(b, sbi + g, p.scale_kind);
                const float sq = tf_wo_nib8(q, x0, x1, x2, x3, x4f, x5, x6, x7);
                acc = fma(sq, sc, fma(sx, bi, acc));
            };
            acc_col(w0_ptr, sb0, a0);
            if (rem > 1u) acc_col(w1_ptr, sb1, a1);
            if (rem > 2u) acc_col(w2_ptr, sb2, a2);
            if (rem > 3u) acc_col(w3_ptr, sb3, a3);
        }
    }
    const ulong dst = ulong(layout.y) + col0;
    const float sum0 = simd_sum(a0);
    if (lane == 0u) out[dst] = tf_wo_post(sum0, layout.z, layout.w);
    if (rem > 1u) { const float sum1 = simd_sum(a1); if (lane == 0u) out[dst + 1u] = tf_wo_post(sum1, layout.z, layout.w); }
    if (rem > 2u) { const float sum2 = simd_sum(a2); if (lane == 0u) out[dst + 2u] = tf_wo_post(sum2, layout.z, layout.w); }
    if (rem > 3u) { const float sum3 = simd_sum(a3); if (lane == 0u) out[dst + 3u] = tf_wo_post(sum3, layout.z, layout.w); }
}

// Fast multi-row MLX4 group-64 GEMV/GEMM (4 cols/TG, up to 4 rows reused per weight read).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_fast(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant uint4& layout [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, col = group.x * 4u + (lid >> 5), row0 = group.y * 4u;
    if (col >= uint(p.n) || row0 >= uint(p.rows)) return;
    const uint n_rows = min(4u, uint(p.rows) - row0);
    const uint n_groups = uint(p.k) >> 6;
    const uint k4 = uint(p.k) >> 2;
    const device uint* w_ptr = (const device uint*)w + ulong(col) * (uint(p.k) >> 3);
    const device ushort4* x4 = (const device ushort4*)x + ulong(row0) * k4;
    const ulong sb_base = ulong(col) * n_groups;
    const uint g_lane = lane >> 3, wi_lane = lane & 7u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g0 = 0u; g0 < n_groups; g0 += 4u) {
        const uint g = g0 + g_lane;
        if (g < n_groups) {
            const uint word_idx = (g << 3) | wi_lane;
            const uint q = w_ptr[word_idx];
            const float sc = tf_wo_meta_fast(s, sb_base + g, p.scale_kind);
            const float bi = tf_wo_meta_fast(b, sb_base + g, p.scale_kind);
            const uint k4i = word_idx << 1;
            a0 = tf_wo_step8(x4[k4i], x4[k4i + 1u], q, sc, bi, a0);
            if (n_rows > 1u) a1 = tf_wo_step8(x4[ulong(k4) + k4i], x4[ulong(k4) + k4i + 1u], q, sc, bi, a1);
            if (n_rows > 2u) a2 = tf_wo_step8(x4[2ul * k4 + k4i], x4[2ul * k4 + k4i + 1u], q, sc, bi, a2);
            if (n_rows > 3u) a3 = tf_wo_step8(x4[3ul * k4 + k4i], x4[3ul * k4 + k4i + 1u], q, sc, bi, a3);
        }
    }
    const ulong stride = layout.x > 0u ? ulong(layout.x) : ulong(p.n);
    const ulong dst = ulong(layout.y) + col;
    const float s0 = simd_sum(a0);
    if (lane == 0u) out[ulong(row0) * stride + dst] = tf_wo_post(s0, layout.z, layout.w);
    if (n_rows > 1u) { const float s1 = simd_sum(a1); if (lane == 0u) out[ulong(row0 + 1u) * stride + dst] = tf_wo_post(s1, layout.z, layout.w); }
    if (n_rows > 2u) { const float s2 = simd_sum(a2); if (lane == 0u) out[ulong(row0 + 2u) * stride + dst] = tf_wo_post(s2, layout.z, layout.w); }
    if (n_rows > 3u) { const float s3 = simd_sum(a3); if (lane == 0u) out[ulong(row0 + 3u) * stride + dst] = tf_wo_post(s3, layout.z, layout.w); }
}

// Wide K-split MLX4 group-64 GEMV/GEMM (4 simdgroups = 128 threads/col = 1024 K-elems/iter, up to 4 rows reused).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_wide(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant uint4& layout [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint col = group.x, row0 = group.y * 4u;
    if (col >= uint(p.n) || row0 >= uint(p.rows)) return;
    const uint n_rows = min(4u, uint(p.rows) - row0);
    const uint n_groups = uint(p.k) >> 6;
    const uint k4 = uint(p.k) >> 2;
    const uint lane = lid & 31u, sg = lid >> 5;
    const device uint* w_ptr = (const device uint*)w + ulong(col) * (uint(p.k) >> 3);
    const device ushort4* x4 = (const device ushort4*)x + ulong(row0) * k4;
    const ulong sb_base = ulong(col) * n_groups;
    const uint g_off = lid >> 3, wi_off = lid & 7u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g0 = 0u; g0 < n_groups; g0 += 16u) {
        const uint g = g0 + g_off;
        if (g < n_groups) {
            const uint word_idx = (g << 3) | wi_off;
            const uint q = w_ptr[word_idx];
            const float sc = tf_wo_meta_fast(s, sb_base + g, p.scale_kind);
            const float bi = tf_wo_meta_fast(b, sb_base + g, p.scale_kind);
            const uint k4i = word_idx << 1;
            a0 = tf_wo_step8(x4[k4i], x4[k4i + 1u], q, sc, bi, a0);
            if (n_rows > 1u) a1 = tf_wo_step8(x4[ulong(k4) + k4i], x4[ulong(k4) + k4i + 1u], q, sc, bi, a1);
            if (n_rows > 2u) a2 = tf_wo_step8(x4[2ul * k4 + k4i], x4[2ul * k4 + k4i + 1u], q, sc, bi, a2);
            if (n_rows > 3u) a3 = tf_wo_step8(x4[3ul * k4 + k4i], x4[3ul * k4 + k4i + 1u], q, sc, bi, a3);
        }
    }
    threadgroup float part[4][4];
    const float s0 = simd_sum(a0);
    const float s1 = n_rows > 1u ? simd_sum(a1) : 0.0f;
    const float s2 = n_rows > 2u ? simd_sum(a2) : 0.0f;
    const float s3 = n_rows > 3u ? simd_sum(a3) : 0.0f;
    if (lane == 0u) { part[sg][0] = s0; part[sg][1] = s1; part[sg][2] = s2; part[sg][3] = s3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < n_rows) {
        const float total = (part[0][lid] + part[1][lid]) + (part[2][lid] + part[3][lid]);
        const ulong stride = layout.x > 0u ? ulong(layout.x) : ulong(p.n);
        out[ulong(row0 + lid) * stride + ulong(layout.y) + col] = tf_wo_post(total, layout.z, layout.w);
    }
}

// Fused MLX4 g64 HC up-proj + stream sigmoid mix (rows == 1, 2 cols/SG = 8 cols/TG, single-pass for k == 256).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_hc_up_mix_r1(
    device const ushort* low [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device const ushort* normed [[buffer(4)]], device ushort* mixed [[buffer(5)]],
    constant TfWeightOnly& p [[buffer(6)]], constant uint4& cfg [[buffer(7)]],
    uint lid [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    const uint hidden = cfg.x, streams = cfg.y;
    const uint lane = lid & 31u, sg = lid >> 5;
    const uint d0 = group * 8u + sg * 2u, d1 = d0 + 1u;
    if (d0 >= hidden) return;
    const bool has1 = d1 < hidden;
    const uint n_groups = uint(p.k) >> 6;
    const uint w_stride = uint(p.k) >> 3;
    const device uint* w32 = (const device uint*)w;
    const device ushort4* x4 = (const device ushort4*)low;
    const device ushort* s16 = (const device ushort*)s;
    const device ushort* b16 = (const device ushort*)b;
    const bool is_bf16 = (p.scale_kind == 0);
    const uint g_lane = lane >> 3, wi_lane = lane & 7u;
    float t0 = 0.0f, t1 = 0.0f;
    if (n_groups == 4u) {
        const uint k4 = lane << 1;
        const ushort4 xa = x4[k4], xb = x4[k4 + 1u];
        const float x0 = tf_wo_bf(xa.x), x1 = tf_wo_bf(xa.y), x2 = tf_wo_bf(xa.z), x3 = tf_wo_bf(xa.w);
        const float x4f = tf_wo_bf(xb.x), x5 = tf_wo_bf(xb.y), x6 = tf_wo_bf(xb.z), x7 = tf_wo_bf(xb.w);
        const float sx = ((x0 + x1) + (x2 + x3)) + ((x4f + x5) + (x6 + x7));
        for (uint st = 0u; st < streams; ++st) {
            const ulong c0 = ulong(st) * hidden + d0;
            const uint q0 = w32[c0 * 32ul + lane];
            const float sc0 = is_bf16 ? tf_wo_bf(s16[c0 * 4ul + g_lane]) : tf_wo_meta_fast(s, c0 * 4ul + g_lane, p.scale_kind);
            const float bi0 = is_bf16 ? tf_wo_bf(b16[c0 * 4ul + g_lane]) : tf_wo_meta_fast(b, c0 * 4ul + g_lane, p.scale_kind);
            const float sq0 = tf_wo_nib8(q0, x0, x1, x2, x3, x4f, x5, x6, x7);
            const float u0 = simd_sum(fma(sq0, sc0, fma(sx, bi0, 0.0f)));
            float u1 = 0.0f;
            if (has1) {
                const ulong c1 = c0 + 1ul;
                const uint q1 = w32[c1 * 32ul + lane];
                const float sc1 = is_bf16 ? tf_wo_bf(s16[c1 * 4ul + g_lane]) : tf_wo_meta_fast(s, c1 * 4ul + g_lane, p.scale_kind);
                const float bi1 = is_bf16 ? tf_wo_bf(b16[c1 * 4ul + g_lane]) : tf_wo_meta_fast(b, c1 * 4ul + g_lane, p.scale_kind);
                const float sq1 = tf_wo_nib8(q1, x0, x1, x2, x3, x4f, x5, x6, x7);
                u1 = simd_sum(fma(sq1, sc1, fma(sx, bi1, 0.0f)));
            }
            if (lane == 0u) {
                t0 += tf_wo_bf(tf_wo_round(tf_wo_hc_sig(u0) * tf_wo_bf(normed[c0])));
                if (has1) t1 += tf_wo_bf(tf_wo_round(tf_wo_hc_sig(u1) * tf_wo_bf(normed[c0 + 1ul])));
            }
        }
    } else {
        for (uint st = 0u; st < streams; ++st) {
            const ulong c0 = ulong(st) * hidden + d0;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint g0 = 0u; g0 < n_groups; g0 += 4u) {
                const uint g = g0 + g_lane;
                if (g < n_groups) {
                    const uint word_idx = (g << 3) | wi_lane;
                    const uint k4 = word_idx << 1;
                    const ushort4 xa = x4[k4], xb = x4[k4 + 1u];
                    const float x0 = tf_wo_bf(xa.x), x1 = tf_wo_bf(xa.y), x2 = tf_wo_bf(xa.z), x3 = tf_wo_bf(xa.w);
                    const float x4f = tf_wo_bf(xb.x), x5 = tf_wo_bf(xb.y), x6 = tf_wo_bf(xb.z), x7 = tf_wo_bf(xb.w);
                    const float sx = ((x0 + x1) + (x2 + x3)) + ((x4f + x5) + (x6 + x7));
                    const uint q0 = w32[c0 * w_stride + word_idx];
                    const float sc0 = tf_wo_meta_fast(s, c0 * n_groups + g, p.scale_kind);
                    const float bi0 = tf_wo_meta_fast(b, c0 * n_groups + g, p.scale_kind);
                    const float sq0 = tf_wo_nib8(q0, x0, x1, x2, x3, x4f, x5, x6, x7);
                    a0 = fma(sq0, sc0, fma(sx, bi0, a0));
                    if (has1) {
                        const ulong c1 = c0 + 1ul;
                        const uint q1 = w32[c1 * w_stride + word_idx];
                        const float sc1 = tf_wo_meta_fast(s, c1 * n_groups + g, p.scale_kind);
                        const float bi1 = tf_wo_meta_fast(b, c1 * n_groups + g, p.scale_kind);
                        const float sq1 = tf_wo_nib8(q1, x0, x1, x2, x3, x4f, x5, x6, x7);
                        a1 = fma(sq1, sc1, fma(sx, bi1, a1));
                    }
                }
            }
            const float u0 = simd_sum(a0);
            const float u1 = has1 ? simd_sum(a1) : 0.0f;
            if (lane == 0u) {
                t0 += tf_wo_bf(tf_wo_round(tf_wo_hc_sig(u0) * tf_wo_bf(normed[c0])));
                if (has1) t1 += tf_wo_bf(tf_wo_round(tf_wo_hc_sig(u1) * tf_wo_bf(normed[c0 + 1ul])));
            }
        }
    }
    if (lane == 0u) {
        const float inv_s = 1.0f / float(streams);
        mixed[d0] = tf_wo_round(t0 * inv_s);
        if (has1) mixed[d1] = tf_wo_round(t1 * inv_s);
    }
}

// Multi-row fused MLX4 g64 HC up-projection + stream sigmoid mix (4 cols/TG, up to 4 rows/TG).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_hc_up_mix_fast(
    device const ushort* low [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device const ushort* normed [[buffer(4)]], device ushort* mixed [[buffer(5)]],
    constant TfWeightOnly& p [[buffer(6)]], constant uint4& cfg [[buffer(7)]],
    uint lid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint hidden = cfg.x, streams = cfg.y;
    const uint lane = lid & 31u, d = group.x * 4u + (lid >> 5), row0 = group.y * 4u;
    if (d >= hidden || row0 >= uint(p.rows)) return;
    const uint n_rows = min(4u, uint(p.rows) - row0);
    const uint n_groups = uint(p.k) >> 6;
    const uint k4 = uint(p.k) >> 2;
    const uint w_stride = uint(p.k) >> 3;
    const device uint* w32 = (const device uint*)w;
    const device ushort4* x4 = (const device ushort4*)low + ulong(row0) * k4;
    const uint g_lane = lane >> 3, wi_lane = lane & 7u;
    const ulong wide = ulong(streams) * hidden;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (uint st = 0u; st < streams; ++st) {
        const ulong c = ulong(st) * hidden + d;
        const device uint* wp = w32 + c * w_stride;
        const ulong sb_base = c * n_groups;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint g0 = 0u; g0 < n_groups; g0 += 4u) {
            const uint g = g0 + g_lane;
            if (g < n_groups) {
                const uint word_idx = (g << 3) | wi_lane;
                const uint q = wp[word_idx];
                const float sc = tf_wo_meta_fast(s, sb_base + g, p.scale_kind);
                const float bi = tf_wo_meta_fast(b, sb_base + g, p.scale_kind);
                const uint k4i = word_idx << 1;
                a0 = tf_wo_step8(x4[k4i], x4[k4i + 1u], q, sc, bi, a0);
                if (n_rows > 1u) a1 = tf_wo_step8(x4[ulong(k4) + k4i], x4[ulong(k4) + k4i + 1u], q, sc, bi, a1);
                if (n_rows > 2u) a2 = tf_wo_step8(x4[2ul * k4 + k4i], x4[2ul * k4 + k4i + 1u], q, sc, bi, a2);
                if (n_rows > 3u) a3 = tf_wo_step8(x4[3ul * k4 + k4i], x4[3ul * k4 + k4i + 1u], q, sc, bi, a3);
            }
        }
        const float u0 = simd_sum(a0);
        const float u1 = n_rows > 1u ? simd_sum(a1) : 0.0f;
        const float u2 = n_rows > 2u ? simd_sum(a2) : 0.0f;
        const float u3 = n_rows > 3u ? simd_sum(a3) : 0.0f;
        if (lane == 0u) {
            t0 += tf_wo_bf(tf_wo_round(tf_wo_hc_sig(u0) * tf_wo_bf(normed[ulong(row0) * wide + c])));
            if (n_rows > 1u) t1 += tf_wo_bf(tf_wo_round(tf_wo_hc_sig(u1) * tf_wo_bf(normed[ulong(row0 + 1u) * wide + c])));
            if (n_rows > 2u) t2 += tf_wo_bf(tf_wo_round(tf_wo_hc_sig(u2) * tf_wo_bf(normed[ulong(row0 + 2u) * wide + c])));
            if (n_rows > 3u) t3 += tf_wo_bf(tf_wo_round(tf_wo_hc_sig(u3) * tf_wo_bf(normed[ulong(row0 + 3u) * wide + c])));
        }
    }
    if (lane == 0u) {
        const float inv_s = 1.0f / float(streams);
        mixed[ulong(row0) * hidden + d] = tf_wo_round(t0 * inv_s);
        if (n_rows > 1u) mixed[ulong(row0 + 1u) * hidden + d] = tf_wo_round(t1 * inv_s);
        if (n_rows > 2u) mixed[ulong(row0 + 2u) * hidden + d] = tf_wo_round(t2 * inv_s);
        if (n_rows > 3u) mixed[ulong(row0 + 3u) * hidden + d] = tf_wo_round(t3 * inv_s);
    }
}

// Fused MLX4 g64 shared gate + up + SwiGLU (4 SGs/col = 128 threads/col, up to 4 rows/TG, reads X once).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_gu_swiglu_wide(
    device const ushort* x [[buffer(0)]],
    device const uchar* wg [[buffer(1)]], device const uchar* sg_buf [[buffer(2)]], device const uchar* bg_buf [[buffer(3)]],
    device const uchar* wu [[buffer(4)]], device const uchar* su_buf [[buffer(5)]], device const uchar* bu_buf [[buffer(6)]],
    device ushort* act [[buffer(7)]], constant TfWeightOnly& p [[buffer(8)]],
    uint lid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint col = group.x, row0 = group.y * 4u;
    if (col >= uint(p.n) || row0 >= uint(p.rows)) return;
    const uint n_rows = min(4u, uint(p.rows) - row0);
    const uint n_groups = uint(p.k) >> 6;
    const uint k4 = uint(p.k) >> 2;
    const uint lane = lid & 31u, sg = lid >> 5;
    const ulong w_off = ulong(col) * (uint(p.k) >> 3);
    const device uint* wg_ptr = (const device uint*)wg + w_off;
    const device uint* wu_ptr = (const device uint*)wu + w_off;
    const device ushort4* x4 = (const device ushort4*)x + ulong(row0) * k4;
    const ulong sb_base = ulong(col) * n_groups;
    const uint g_off = lid >> 3, wi_off = lid & 7u;
    float g0a = 0.0f, g1a = 0.0f, g2a = 0.0f, g3a = 0.0f;
    float u0a = 0.0f, u1a = 0.0f, u2a = 0.0f, u3a = 0.0f;
    for (uint g0 = 0u; g0 < n_groups; g0 += 16u) {
        const uint g = g0 + g_off;
        if (g < n_groups) {
            const uint word_idx = (g << 3) | wi_off;
            const uint qg = wg_ptr[word_idx], qu = wu_ptr[word_idx];
            const float scg = tf_wo_meta_fast(sg_buf, sb_base + g, p.scale_kind);
            const float big = tf_wo_meta_fast(bg_buf, sb_base + g, p.scale_kind);
            const float scu = tf_wo_meta_fast(su_buf, sb_base + g, p.scale_kind);
            const float biu = tf_wo_meta_fast(bu_buf, sb_base + g, p.scale_kind);
            const uint k4i = word_idx << 1;
            auto step_row = [&](ulong r_off, thread float& ga, thread float& ua) {
                const ushort4 xa = x4[r_off + k4i], xb = x4[r_off + k4i + 1u];
                const float x0 = tf_wo_bf(xa.x), x1 = tf_wo_bf(xa.y), x2 = tf_wo_bf(xa.z), x3 = tf_wo_bf(xa.w);
                const float x4f = tf_wo_bf(xb.x), x5 = tf_wo_bf(xb.y), x6 = tf_wo_bf(xb.z), x7 = tf_wo_bf(xb.w);
                const float sx = ((x0 + x1) + (x2 + x3)) + ((x4f + x5) + (x6 + x7));
                const float sqg = tf_wo_nib8(qg, x0, x1, x2, x3, x4f, x5, x6, x7);
                const float squ = tf_wo_nib8(qu, x0, x1, x2, x3, x4f, x5, x6, x7);
                ga = fma(sqg, scg, fma(sx, big, ga));
                ua = fma(squ, scu, fma(sx, biu, ua));
            };
            step_row(0ul, g0a, u0a);
            if (n_rows > 1u) step_row(ulong(k4), g1a, u1a);
            if (n_rows > 2u) step_row(2ul * k4, g2a, u2a);
            if (n_rows > 3u) step_row(3ul * k4, g3a, u3a);
        }
    }
    threadgroup float pg[4][4], pu[4][4];
    const float sg0 = simd_sum(g0a), su0 = simd_sum(u0a);
    const float sg1 = n_rows > 1u ? simd_sum(g1a) : 0.0f, su1 = n_rows > 1u ? simd_sum(u1a) : 0.0f;
    const float sg2 = n_rows > 2u ? simd_sum(g2a) : 0.0f, su2 = n_rows > 2u ? simd_sum(u2a) : 0.0f;
    const float sg3 = n_rows > 3u ? simd_sum(g3a) : 0.0f, su3 = n_rows > 3u ? simd_sum(u3a) : 0.0f;
    if (lane == 0u) {
        pg[sg][0] = sg0; pg[sg][1] = sg1; pg[sg][2] = sg2; pg[sg][3] = sg3;
        pu[sg][0] = su0; pu[sg][1] = su1; pu[sg][2] = su2; pu[sg][3] = su3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < n_rows) {
        const float gt = (pg[0][lid] + pg[1][lid]) + (pg[2][lid] + pg[3][lid]);
        const float ut = (pu[0][lid] + pu[1][lid]) + (pu[2][lid] + pu[3][lid]);
        act[ulong(row0 + lid) * uint(p.n) + col] = tf_wo_swiglu_bf(gt, ut);
    }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
inline uint2 tf_wo_swizzle_tg(uint2 tg, uint2 tgs, uint gm_max) {
    const uint lin = tg.y * tgs.x + tg.x;
    const uint band_tiles = gm_max * tgs.x;
    const uint band = lin / band_tiles;
    const uint m_start = band * gm_max;
    const uint gm = min(gm_max, tgs.y - m_start);
    const uint rem = lin - band * band_tiles;
    const uint tn = rem / gm;
    const uint tm = m_start + (rem - tn * gm);
    return uint2(tn, tm);
}

template <int BM>
inline void tf_wo_compute_xsum(
    const device ushort4* x4, uint k4, uint rows, uint m0, uint g, uint lid, threadgroup float* xsum_cur
) {
    static_assert(BM == 16, "tf_wo_compute_xsum expects BM == 16");
    const uint sr = lid >> 3, sub = lid & 7u, gr = m0 + sr;
    float sp = 0.0f;
    if (gr < rows) {
        const device ushort4* xr = x4 + ulong(gr) * k4 + (g << 4) + (sub << 1);
        const ushort4 xa = xr[0], xb = xr[1];
        sp = ((tf_wo_bf(xa.x) + tf_wo_bf(xa.y)) + (tf_wo_bf(xa.z) + tf_wo_bf(xa.w))) +
             ((tf_wo_bf(xb.x) + tf_wo_bf(xb.y)) + (tf_wo_bf(xb.z) + tf_wo_bf(xb.w)));
    }
    sp += simd_shuffle_xor(sp, 1);
    sp += simd_shuffle_xor(sp, 2);
    sp += simd_shuffle_xor(sp, 4);
    if (sub == 0u) xsum_cur[sr] = sp;
}

// Metal 4 NAX hardware uint4b_format MLX4 group-64 GEMM for prefill (zero weight repack, zero dequant).
template <int BM, int BN, bool HAS_ACT>
inline void tf_wo_mlx4_g64_nax_impl(
    device const ushort* x,
    device const uchar* w,
    device const uchar* s,
    device const uchar* b,
    device ushort* out,
    constant TfWeightOnly& p,
    constant uint4& layout,
    uint lid,
    uint2 tg_in,
    uint2 tgs,
    threadgroup float* xsum
) {
    const uint2 tg = tf_wo_swizzle_tg(tg_in, tgs, 8u);
    const uint m0 = tg.y * uint(BM);
    const uint n0 = tg.x * uint(BN);
    if (m0 >= uint(p.rows) || n0 >= uint(p.n)) return;

    const uint n_groups = uint(p.k) >> 6;
    const uint k4 = uint(p.k) >> 2;
    const device ushort4* x4 = (const device ushort4*)x;
    const device ushort* s16 = (const device ushort*)s;
    const device ushort* b16 = (const device ushort*)b;
    const bool is_bf16 = (p.scale_kind == 0);

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>((const device bfloat*)x), dextents<int32_t, 2>(p.k, p.rows));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device uchar*>(w), dextents<int32_t, 2>(p.k, p.n));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice(0, int(m0));
    auto sB0 = tB.slice(0, int(n0));
    auto P = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    for (uint g = 0u; g < n_groups; ++g) {
        threadgroup float* xsum_cur = xsum + (g & 1u) * uint(BM);
        tf_wo_compute_xsum<BM>(x4, k4, uint(p.rows), m0, g, lid, xsum_cur);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice(int(g << 6), int(m0));
        auto sB = tB.slice(int(g << 6), int(n0));
        op.run(sA, sB, P);

        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto idx = acc.get_multidimensional_index(i);
                const uint c = n0 + uint(idx[0]);
                const uint lr = uint(idx[1]);
                if (c < uint(p.n) && (m0 + lr) < uint(p.rows)) {
                    const ulong gidx = ulong(c) * n_groups + g;
                    const float sc = is_bf16 ? tf_wo_bf(s16[gidx]) : tf_wo_meta_fast(s, gidx, p.scale_kind);
                    const float bi = is_bf16 ? tf_wo_bf(b16[gidx]) : tf_wo_meta_fast(b, gidx, p.scale_kind);
                    acc[i] = fma(P[i], sc, fma(xsum_cur[lr], bi, acc[i]));
                }
            }
        }
    }

    const ulong stride = layout.x > 0u ? ulong(layout.x) : ulong(p.n);
    const ulong col_off = ulong(layout.y);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto idx = acc.get_multidimensional_index(i);
            const uint r = m0 + uint(idx[1]);
            const uint c = n0 + uint(idx[0]);
            if (r < uint(p.rows) && c < uint(p.n)) {
                out[ulong(r) * stride + col_off + c] = HAS_ACT ? tf_wo_post(acc[i], layout.z, layout.w) : tf_wo_round(acc[i]);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_nax16(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant uint4& layout [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 tg_in [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]]) {
    threadgroup float xsum[32];
    tf_wo_mlx4_g64_nax_impl<16, 64, false>(x, w, s, b, out, p, layout, lid, tg_in, tgs, xsum);
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_nax16_act(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant uint4& layout [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 tg_in [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]]) {
    threadgroup float xsum[32];
    tf_wo_mlx4_g64_nax_impl<16, 64, true>(x, w, s, b, out, p, layout, lid, tg_in, tgs, xsum);
}
#endif
