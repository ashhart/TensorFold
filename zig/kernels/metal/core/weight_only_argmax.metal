// ---- Opt-in exact fused BF16 LM-head greedy argmax (matches fz_argmax tie/NaN rule) ----

struct TfWoArgmaxMeta {
    int cols_per_tg;
    int num_parts;
    int aligned16;
    int reserved;
};

inline void tf_wo_m_argmax_leaf(thread float& best_v, thread uint& best_c, float total, uint col) {
    const float v = tf_wo_bf(tf_wo_round(total));
    if (v > best_v || (best_v > -INFINITY && v == best_v && col < best_c)) {
        best_v = v;
        best_c = col;
    }
}

inline void tf_wo_m_argmax_merge(thread float& best_v, thread uint& best_c, float ov, uint oc) {
    if (ov > best_v || (ov == best_v && oc < best_c)) {
        best_v = ov;
        best_c = oc;
    }
}

template<int RM>
inline void tf_wo_m_bf16_argmax_part_run(
    device const ushort* x, device const uchar* w, device uint* parts,
    constant TfWeightOnly& p, constant TfWoArgmaxMeta& meta,
    uint lid, uint2 group, threadgroup float* tg_v, threadgroup uint* tg_c) {
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    const int part = int(group.x);
    const int row0 = int(group.y) * RM;
    if (part >= meta.num_parts || row0 >= p.rows) return;
    const int col_lo = part * meta.cols_per_tg;
    const int col_hi = (p.n - col_lo < meta.cols_per_tg) ? p.n : (col_lo + meta.cols_per_tg);
    const int g = lane >> 2, t = lane & 3;
    const ulong k_u4 = ulong(p.k >> 3);
    float best_v[RM];
    uint best_c[RM];
    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        best_v[r] = -INFINITY;
        best_c[r] = 0xffffffffu;
    }
    if (RM == 1 && meta.aligned16 != 0 && p.k >= 512) {
        device const uint4* xv = reinterpret_cast<device const uint4*>(x + ulong(row0) * ulong(p.k));
        device const ushort* x_row = x + ulong(row0) * ulong(p.k);
        for (int col0 = col_lo + sg * 2; col0 < col_hi; col0 += 8) {
            const int col1 = col0 + 1;
            const bool has1 = col1 < col_hi;
            const int safe_col1 = has1 ? col1 : col0;
            device const uchar* w_c0 = w + ulong(col0) * ulong(p.k) * 2ul;
            device const uchar* w_c1 = w + ulong(safe_col1) * ulong(p.k) * 2ul;
            device const uint4* wv0 = reinterpret_cast<device const uint4*>(w_c0);
            device const uint4* wv1 = reinterpret_cast<device const uint4*>(w_c1);
            float t0 = 0.0f, t1 = 0.0f;
            int first = 0;
            for (; first + 512 <= p.k; first += 512) {
                const int idx0 = (first >> 3) + g * 8 + t;
                const int idx1 = idx0 + 4;
                const uint4 x0 = xv[idx0];
                const uint4 x1 = xv[idx1];
                const uint4 w0_0 = wv0[idx0];
                const uint4 w1_0 = wv0[idx1];
                const uint4 w0_1 = wv1[idx0];
                const uint4 w1_1 = wv1[idx1];
                t0 = tf_wo_m_gather8_add<0>(t0, tf_wo_m_bf16_group4t<0>(x0, x1, w0_0, w1_0), lane);
                t1 = tf_wo_m_gather8_add<0>(t1, tf_wo_m_bf16_group4t<0>(x0, x1, w0_1, w1_1), lane);
            }
            device const ushort* wu0 = reinterpret_cast<device const ushort*>(w_c0);
            device const ushort* wu1 = reinterpret_cast<device const ushort*>(w_c1);
            for (; first + 64 <= p.k; first += 64) {
                const float a0 = tf_wo_bf(x_row[first + lane]);
                const float a1 = tf_wo_bf(x_row[first + 32 + lane]);
                const float r0 = tf_wo_m_reduce32<0>(tf_wo_m_pair_fma<0>(a0, tf_wo_bf(wu0[first + lane]), a1, tf_wo_bf(wu0[first + 32 + lane])));
                const float r1 = tf_wo_m_reduce32<0>(tf_wo_m_pair_fma<0>(a0, tf_wo_bf(wu1[first + lane]), a1, tf_wo_bf(wu1[first + 32 + lane])));
                if (lane == 0) { t0 += r0; t1 += r1; }
            }
            for (; first < p.k; first += 64) {
                const float r0 = tf_wo_m_reduce32<0>(tf_wo_bf16_tail_lane(x_row, w_c0, p.k, first, lane, 0));
                const float r1 = tf_wo_m_reduce32<0>(tf_wo_bf16_tail_lane(x_row, w_c1, p.k, first, lane, 0));
                if (lane == 0) { t0 += r0; t1 += r1; }
            }
            if (lane == 0) {
                tf_wo_m_argmax_leaf(best_v[0], best_c[0], t0, uint(col0));
                if (has1) tf_wo_m_argmax_leaf(best_v[0], best_c[0], t1, uint(col1));
            }
        }
    } else if (meta.aligned16 != 0) {
        device const uint4* xv_base = reinterpret_cast<device const uint4*>(x);
        for (int col = col_lo + sg; col < col_hi; col += 4) {
            device const uchar* w_col = w + ulong(col) * ulong(p.k) * 2ul;
            device const uint4* wv = reinterpret_cast<device const uint4*>(w_col);
            float total[RM];
            #pragma unroll
            for (int r = 0; r < RM; ++r) total[r] = 0.0f;
            int first = 0;
            for (; first + 512 <= p.k; first += 512) {
                const int idx0 = (first >> 3) + g * 8 + t;
                const int idx1 = idx0 + 4;
                const uint4 w0 = wv[idx0];
                const uint4 w1 = wv[idx1];
                #pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                    device const uint4* xv = xv_base + ulong(rr) * k_u4;
                    total[r] = tf_wo_m_gather8_add<0>(total[r], tf_wo_m_bf16_group4t<0>(xv[idx0], xv[idx1], w0, w1), lane);
                }
            }
            device const ushort* wu = reinterpret_cast<device const ushort*>(w_col);
            for (; first + 64 <= p.k; first += 64) {
                const float bw0 = tf_wo_bf(wu[first + lane]);
                const float bw1 = tf_wo_bf(wu[first + 32 + lane]);
                #pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                    device const ushort* xr = x + ulong(rr) * ulong(p.k);
                    const float res = tf_wo_m_reduce32<0>(tf_wo_m_pair_fma<0>(tf_wo_bf(xr[first + lane]), bw0, tf_wo_bf(xr[first + 32 + lane]), bw1));
                    if (lane == 0) total[r] += res;
                }
            }
            for (; first < p.k; first += 64) {
                #pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                    const float res = tf_wo_m_reduce32<0>(tf_wo_bf16_tail_lane(x + ulong(rr) * ulong(p.k), w_col, p.k, first, lane, 0));
                    if (lane == 0) total[r] += res;
                }
            }
            if (lane == 0) {
                #pragma unroll
                for (int r = 0; r < RM; ++r) {
                    if (row0 + r < p.rows) tf_wo_m_argmax_leaf(best_v[r], best_c[r], total[r], uint(col));
                }
            }
        }
    } else {
        for (int col = col_lo + sg; col < col_hi; col += 4) {
            device const uchar* w_col = w + ulong(col) * ulong(p.k) * 2ul;
            float total[RM];
            #pragma unroll
            for (int r = 0; r < RM; ++r) total[r] = 0.0f;
            for (int first = 0; first < p.k; first += 64) {
                #pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                    const float res = tf_wo_m_reduce32<0>(tf_wo_bf16_tail_lane(x + ulong(rr) * ulong(p.k), w_col, p.k, first, lane, 0));
                    if (lane == 0) total[r] += res;
                }
            }
            if (lane == 0) {
                #pragma unroll
                for (int r = 0; r < RM; ++r) {
                    if (row0 + r < p.rows) tf_wo_m_argmax_leaf(best_v[r], best_c[r], total[r], uint(col));
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < RM; ++r) {
            tg_v[sg * RM + r] = best_v[r];
            tg_c[sg * RM + r] = best_c[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        #pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (row0 + r < p.rows) {
                float bv = tg_v[r];
                uint bc = tg_c[r];
                for (int s = 1; s < 4; ++s) {
                    tf_wo_m_argmax_merge(bv, bc, tg_v[s * RM + r], tg_c[s * RM + r]);
                }
                const ulong at = (ulong(row0 + r) * ulong(meta.num_parts) + ulong(part)) * 2ul;
                parts[at] = as_type<uint>(bv);
                parts[at + 1ul] = bc;
            }
        }
    }
}

#define TF_WO_METAL_ARGMAX_PART(NAME, RM) \
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void NAME( \
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]], \
    device uint* parts [[buffer(2)]], constant TfWeightOnly& p [[buffer(3)]], \
    constant TfWoArgmaxMeta& meta [[buffer(4)]], uint lid [[thread_index_in_threadgroup]], \
    uint2 group [[threadgroup_position_in_grid]]) { \
    threadgroup float tg_v[4 * RM]; \
    threadgroup uint tg_c[4 * RM]; \
    tf_wo_m_bf16_argmax_part_run<RM>(x, w, parts, p, meta, lid, group, tg_v, tg_c); \
}

TF_WO_METAL_ARGMAX_PART(tf_wo_bf16_argmax_part_m1, 1)
TF_WO_METAL_ARGMAX_PART(tf_wo_bf16_argmax_part_m2, 2)
TF_WO_METAL_ARGMAX_PART(tf_wo_bf16_argmax_part_m4, 4)
TF_WO_METAL_ARGMAX_PART(tf_wo_bf16_argmax_part_m8, 8)
TF_WO_METAL_ARGMAX_PART(tf_wo_bf16_argmax_part_m16, 16)

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_wo_bf16_argmax_join(
    device const uint* parts [[buffer(0)]], device uint* out [[buffer(1)]],
    constant int& rows [[buffer(2)]], constant int& num_parts [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= rows) return;
    const int lane = int(lid & 31u);
    const int sg = int(lid >> 5);
    float best_v = -INFINITY;
    uint best_c = 0xffffffffu;
    const ulong base = ulong(row) * ulong(num_parts) * 2ul;
    for (int i = int(lid); i < num_parts; i += 128) {
        const float v = as_type<float>(parts[base + ulong(i) * 2ul]);
        const uint c = parts[base + ulong(i) * 2ul + 1ul];
        tf_wo_m_argmax_merge(best_v, best_c, v, c);
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(best_v, o);
        const uint oc = simd_shuffle_xor(best_c, o);
        tf_wo_m_argmax_merge(best_v, best_c, ov, oc);
    }
    threadgroup float tg_v[4];
    threadgroup uint tg_c[4];
    if (lane == 0) { tg_v[sg] = best_v; tg_c[sg] = best_c; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float bv = tg_v[0];
        uint bc = tg_c[0];
        for (int s = 1; s < 4; ++s) tf_wo_m_argmax_merge(bv, bc, tg_v[s], tg_c[s]);
        out[row] = bc;
    }
}
