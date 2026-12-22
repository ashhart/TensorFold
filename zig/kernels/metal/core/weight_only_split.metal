
// The split launch's block after TfWeightOnly: columns a thread takes and the row's 64-wide groups.
struct TfWoSplit { int cpt, groups, reserved0, reserved1; };

// Elements i, i + 16, i + 32, i + 48 (t[0..3]) for i = 4c..4c + 3 of one 64-group, matching production.
TF_INLINE void tf_wo_split_weights(device const uchar* wg, int format, float scale, float bias, int c, thread float4* t) {
    for (int qd = 0; qd < 4; ++qd) {
        float v[4];
        if (format == 0) {
            const ushort4 u = reinterpret_cast<device const ushort4*>(wg)[c + 4 * qd];
            v[0] = tf_wo_bf(u.x), v[1] = tf_wo_bf(u.y), v[2] = tf_wo_bf(u.z), v[3] = tf_wo_bf(u.w);
        } else if (format == 2) {
            const uchar4 u = reinterpret_cast<device const uchar4*>(wg)[c + 4 * qd];
            v[0] = TF_FMA(float(u.x), scale, bias), v[1] = TF_FMA(float(u.y), scale, bias);
            v[2] = TF_FMA(float(u.z), scale, bias), v[3] = TF_FMA(float(u.w), scale, bias);
        } else {
            const ushort u = reinterpret_cast<device const ushort*>(wg)[4 * qd + c];
            for (int j = 0; j < 4; ++j) v[j] = TF_FMA(float((u >> (4 * j)) & 15), scale, bias);
        }
        t[qd] = float4(v[0], v[1], v[2], v[3]);
    }
}

// One row's 64-group partial, a chunk at a time (fewest live registers): the same order as tf_wo_split_rows.
TF_INLINE float tf_wo_split_one(device const uchar* wg, int format, float scale, float bias, device const ushort* xg) {
    device const ushort4* xv = reinterpret_cast<device const ushort4*>(xg);
    float s[16];
    for (int c = 0; c < 4; ++c) {
        float4 t[4];
        tf_wo_split_weights(wg, format, scale, bias, c, t);
        const ushort4 x0 = xv[c], x1 = xv[c + 4], x2 = xv[c + 8], x3 = xv[c + 12];
        for (int j = 0; j < 4; ++j) {
            const float lo = TF_FMA(tf_wo_bf(x2[j]), t[2][j], TF_FMA(tf_wo_bf(x0[j]), t[0][j], 0.0f));
            const float hi = TF_FMA(tf_wo_bf(x3[j]), t[3][j], TF_FMA(tf_wo_bf(x1[j]), t[1][j], 0.0f));
            s[4 * c + j] = lo + hi;
        }
    }
    for (int i = 0; i < 8; ++i) s[i] = s[i] + s[i + 8];
    for (int i = 0; i < 4; ++i) s[i] = s[i] + s[i + 4];
    for (int i = 0; i < 2; ++i) s[i] = s[i] + s[i + 2];
    return s[0] + s[1];
}

// Up to R rows of a 64-group, production's lane FMAs and lane-0 butterfly; chunks pair (0, 2), (1, 3) as s2 joins.
template <int R>
TF_INLINE void tf_wo_split_rows(device const uchar* wg, int format, float scale, float bias, device const ushort* xg,
                                int k, int nr, threadgroup float* dst, int stride) {
    float acc[R][8];
    for (int pr = 0; pr < 2; ++pr) {
        float4 ta[4], tb[4];
        tf_wo_split_weights(wg, format, scale, bias, pr, ta);
        tf_wo_split_weights(wg, format, scale, bias, pr + 2, tb);
        for (int r = 0; r < R; ++r) {
            device const ushort4* xv = reinterpret_cast<device const ushort4*>(xg + (TF_INDEX)(r < nr ? r : nr - 1) * k);
            const ushort4 a0 = xv[pr], a1 = xv[pr + 4], a2 = xv[pr + 8], a3 = xv[pr + 12];
            const ushort4 b0 = xv[pr + 2], b1 = xv[pr + 6], b2 = xv[pr + 10], b3 = xv[pr + 14];
            for (int j = 0; j < 4; ++j) {
                const float lo = TF_FMA(tf_wo_bf(a2[j]), ta[2][j], TF_FMA(tf_wo_bf(a0[j]), ta[0][j], 0.0f));
                const float hi = TF_FMA(tf_wo_bf(a3[j]), ta[3][j], TF_FMA(tf_wo_bf(a1[j]), ta[1][j], 0.0f));
                const float lo8 = TF_FMA(tf_wo_bf(b2[j]), tb[2][j], TF_FMA(tf_wo_bf(b0[j]), tb[0][j], 0.0f));
                const float hi8 = TF_FMA(tf_wo_bf(b3[j]), tb[3][j], TF_FMA(tf_wo_bf(b1[j]), tb[1][j], 0.0f));
                acc[r][4 * pr + j] = (lo + hi) + (lo8 + hi8);
            }
        }
    }
    for (int r = 0; r < nr; ++r) {
        float s4[4];
        for (int i = 0; i < 4; ++i) s4[i] = acc[r][i] + acc[r][i + 4];
        const float a = s4[0] + s4[2], b = s4[1] + s4[3];
        dst[r * stride] = a + b;
    }
}

// 1-8 rows: thread (set, gt) takes groups gt, gt + Tg, ...; each column then adds its partials in group order.
template <bool BadGroups>
TF_INLINE void tf_wo_split_body(
    device const ushort* x, device const uchar* w, device const uchar* s, device const uchar* b,
    device ushort* out, constant TfWeightOnly& p, constant TfWoSplit& q,
    uint tid, uint threads, uint group, threadgroup float* part) {
    const int G = q.groups, cpt = q.cpt, rows = p.rows;
    const int Tg = G < int(threads) ? G : int(threads);
    const int sets = int(threads) / Tg, per_tg = sets * cpt;
    const TF_INDEX base = TF_INDEX(group) * TF_INDEX(per_tg);
    const int set = int(tid) / Tg, gt = int(tid) % Tg;
    for (int j = 0; set < sets && j < cpt; ++j) {
        const int local = set * cpt + j;
        const TF_INDEX col = base + TF_INDEX(local);
        if (col >= TF_INDEX(p.n)) continue;
        for (int g = gt; g < G; g += Tg) {
            const TF_INDEX at = (TF_INDEX)col * p.k + (TF_INDEX)g * 64;
            device const uchar* wg = w + (p.format == 0 ? at * 2 : p.format == 2 ? at : at >> 1);
            float scale = 0.0f, bias = 0.0f;
            if (p.format != 0) {
                const TF_INDEX gi = (TF_INDEX)col * G + g;
                scale = tf_wo_meta(s, gi, p.scale_kind), bias = tf_wo_meta(b, gi, p.scale_kind);
            }
            for (int r0 = 0; r0 < rows; r0 += 4) {
                const int nr = rows - r0 < 4 ? rows - r0 : 4;
                device const ushort* xg = x + (TF_INDEX)r0 * p.k + (TF_INDEX)g * 64;
                threadgroup float* dst = part + (local * rows + r0) * G + g;
                if (nr == 1) dst[0] = tf_wo_split_one(wg, p.format, scale, bias, xg);
                else if (nr == 2) tf_wo_split_rows<2>(wg, p.format, scale, bias, xg, p.k, nr, dst, G);
                else tf_wo_split_rows<4>(wg, p.format, scale, bias, xg, p.k, nr, dst, G);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int item = int(tid); item < per_tg * rows; item += int(threads)) {
        const int local = item / rows, r = item % rows;
        const TF_INDEX col = base + TF_INDEX(local);
        if (col >= TF_INDEX(p.n)) continue;
        float total = 0.0f;
        for (int gi = 0; gi < G; ++gi) if (!BadGroups || gi != 0) total += part[(local * rows + r) * G + gi];
        out[(TF_INDEX)r * p.n + col] = tf_wo_round(total);
    }
}

// The control drops group zero from the same split body; runtime builds instantiate only the production arm.
#define TF_WO_SPLIT_METAL(NAME, BAD) \
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void NAME( \
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]], \
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]], \
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]], \
    constant TfWoSplit& q [[buffer(6)]], uint tid [[thread_index_in_threadgroup]], \
    uint threads [[threads_per_threadgroup]], uint group [[threadgroup_position_in_grid]]) { \
    threadgroup float part[4096]; \
    tf_wo_split_body<BAD>(x, w, s, b, out, p, q, tid, threads, group, part); \
}
TF_WO_SPLIT_METAL(tf_weight_only_split, false)
#ifdef TF_KERNEL_CONTRACT
TF_WO_SPLIT_METAL(tf_weight_only_split_bad_groups, true)
#endif
#undef TF_WO_SPLIT_METAL
