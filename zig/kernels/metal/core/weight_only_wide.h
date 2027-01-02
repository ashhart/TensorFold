// Wide-load weight-only body: quad lane t holds virtual lanes 8t..8t+7 and repeats tf_wo_partial's FMAs per lane.
#ifndef TF_WEIGHT_ONLY_WIDE_BODY
#define TF_WEIGHT_ONLY_WIDE_BODY
TF_INLINE float tf_wo_wide_round(float x, int control) { return control == 4 ? tf_wo_bf(tf_wo_round(x)) : x; }
// One 8-element chunk's weight, decoded as tf_wo_weight decodes element kk + j of the column.
TF_INLINE float tf_wo_wide_weight(TfWeightOnly p, const unsigned int words[4], int j, float scale, float bias) {
    if (p.format == 0) return tf_wo_bf((unsigned short)(words[j >> 1] >> (16 * (j & 1))));
    if (p.format == 5) return TF_HALF((unsigned short)(words[j >> 1] >> (16 * (j & 1))));
    if (p.format == 3) return tf_wo_fp8((unsigned char)(words[j >> 2] >> (8 * (j & 3)))) * p.global_scale;
    if (p.format == 2) return TF_FMA(float((words[j >> 2] >> (8 * (j & 3))) & 255u), scale, bias);
    const unsigned code = (words[0] >> (4 * j)) & 15u;
    if (p.format == 4) return (tf_wo_fp4(code) * scale) * p.global_scale;
    return TF_FMA(float(code), scale, bias);
}
// Requires p.k % 8 == 0 and 16-byte aligned x and w, so each chunk is whole and its words are aligned.
TF_INLINE void tf_wo_wide_sums(TF_DATA const unsigned short* x, TF_DATA const unsigned char* w,
                              TF_DATA const unsigned char* s, TF_DATA const unsigned char* b,
                              TfWeightOnly p, int row, int col, int first, int t, int control, float sums[8]) {
    for (int j = 0; j < 8; ++j) sums[j] = 0.0f;
    const int end = first + p.group < p.k ? first + p.group : p.k;
    for (int kk = first + 8 * t; kk < end; kk += 32) {
        const TF_INDEX at = (TF_INDEX)col * p.k + kk;
        unsigned int xs[4], ws[4];
        TF_WIDE_WORDS(x + (TF_INDEX)row * p.k + kk, xs, 4);
        float scale = 0.0f, bias = 0.0f;
        if (p.format == 0 || p.format == 5) TF_WIDE_WORDS(w + 2 * at, ws, 4);
        else if (p.format == 2 || p.format == 3) TF_WIDE_WORDS(w + at, ws, 2);
        else TF_WIDE_WORDS(w + at / 2, ws, 1);
        if (p.format == 4) scale = tf_wo_fp8(s[(TF_INDEX)col * (p.k / 16) + kk / 16]);
        if (p.format == 1 || p.format == 2) {
            const TF_INDEX group = (TF_INDEX)col * (p.k / p.group) + kk / p.group;
            scale = tf_wo_meta(s, group, p.scale_kind);
            bias = tf_wo_meta(b, group, p.scale_kind);
        }
        for (int j = 0; j < 8; ++j) {
            if (control == 3 && kk + j == p.k - 1) continue;
            const float a = tf_wo_bf((unsigned short)(xs[j >> 1] >> (16 * (j & 1))));
            sums[j] = tf_wo_wide_round(TF_FMA(a, tf_wo_wide_weight(p, ws, j, scale, bias), sums[j]), control);
        }
    }
}
// After xor 2 and xor 1 (tree offsets 16 and 8), offsets 4, 2 and 1 stay in registers, own value on the left.
TF_INLINE float tf_wo_wide_quad(const float q[8], int control) {
    float c[4];
    for (int j = 0; j < 4; ++j) c[j] = tf_wo_wide_round(q[j] + q[j + 4], control);
    const float d0 = tf_wo_wide_round(c[0] + c[2], control), d1 = tf_wo_wide_round(c[1] + c[3], control);
    return tf_wo_wide_round(d0 + d1, control);
}
// A full SIMD group covers 32 whole groups of 64 BF16 weights in one pass.
TF_INLINE bool tf_wo_wide_single(TfWeightOnly p) {
    return p.rows == 1 && p.format == 0 && p.group == 64 && p.n <= 8192 &&
           (p.k == 2048 || p.k == 4096 || p.k == 8192);
}
// Keep the four virtual lanes' xor-2 and xor-1 additions in registers, then use the same eight-way tree.
TF_INLINE float tf_wo_wide_group(TF_DATA const unsigned short* x, TF_DATA const unsigned char* w,
                                 TF_DATA const unsigned char* s, TF_DATA const unsigned char* b,
                                 TfWeightOnly p, int col, int first, int control) {
    float q[4][8];
    for (int t = 0; t < 4; ++t) tf_wo_wide_sums(x, w, s, b, p, 0, col, first, t, control, q[t]);
    for (int j = 0; j < 8; ++j) {
        const float even = tf_wo_wide_round(q[0][j] + q[2][j], control);
        const float odd = tf_wo_wide_round(q[1][j] + q[3][j], control);
        q[0][j] = tf_wo_wide_round(even + odd, control);
    }
    return tf_wo_wide_quad(q[0], control);
}
#endif
