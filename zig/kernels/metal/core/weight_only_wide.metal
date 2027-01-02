// One SIMD group per column. A lane handles a full BF16 group on selected shapes, otherwise a quad shares one.
#include <metal_stdlib>
using namespace metal;
#define TF_INLINE inline
#define TF_DATA device
#define TF_INDEX ulong
#define TF_FROM_BITS as_type<float>
#define TF_TO_BITS as_type<uint>
#define TF_LDEXP ldexp
#define TF_FMA fma
#define TF_HALF(bits) float(as_type<half>(ushort(bits)))
#define TF_WIDE_WORDS(ptr, out, count) do { \
    if ((count) == 4) { const uint4 v = *(device const uint4*)(ptr); out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w; } \
    else if ((count) == 2) { const uint2 v = *(device const uint2*)(ptr); out[0] = v.x; out[1] = v.y; } \
    else out[0] = *(device const uint*)(ptr); \
} while (0)
// TF_WEIGHT_ONLY_HEADER

#define TF_WO_WIDE_METAL(NAME, CONTROL) \
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void NAME( \
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]], \
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]], \
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]], \
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]], \
    uint2 group [[threadgroup_position_in_grid]]) { \
    const int lane = lid & 31, col = int(group.x) * 4 + int(lid >> 5), row = int(group.y); \
    if (col >= p.n || row >= p.rows) return; \
    const int quad = lane >> 2, t = lane & 3, groups = (p.k + p.group - 1) / p.group; \
    float total = 0.0f; \
    if (tf_wo_wide_single(p)) { \
        for (int base = 0; base < groups; base += 32) { \
            const float partial = tf_wo_wide_group(x, w, s, b, p, col, (base + lane) * 64, CONTROL); \
            for (int g = 0; g < 32; ++g) \
                total = tf_wo_wide_round(total + simd_shuffle(partial, ushort(g)), CONTROL); \
        } \
    } else { \
        for (int base = 0; base < groups; base += 8) { \
            float q[8]; \
            tf_wo_wide_sums(x, w, s, b, p, row, col, (base + quad) * p.group, t, CONTROL, q); \
            for (int j = 0; j < 8; ++j) q[j] = tf_wo_wide_round(q[j] + simd_shuffle_xor(q[j], ushort(2)), CONTROL); \
            for (int j = 0; j < 8; ++j) q[j] = tf_wo_wide_round(q[j] + simd_shuffle_xor(q[j], ushort(1)), CONTROL); \
            const float partial = tf_wo_wide_quad(q, CONTROL); \
            for (int g = 0; g < 8 && base + g < groups; ++g) { \
                total += simd_shuffle(partial, ushort(4 * g)); if (CONTROL == 4) total = tf_wo_bf(tf_wo_round(total)); \
            } \
        } \
    } \
    if (CONTROL == 1 && isnan(total)) total = 0.0f; \
    if (CONTROL == 2) total += float(repetition); \
    if (lane == 0) out[ulong(row) * p.n + col] = tf_wo_round(total); \
}
TF_WO_WIDE_METAL(tf_weight_only_wide, 0)
#ifdef TF_KERNEL_CONTRACT
TF_WO_WIDE_METAL(tf_weight_only_wide_bad_nan, 1)
TF_WO_WIDE_METAL(tf_weight_only_wide_bad_repeat, 2)
TF_WO_WIDE_METAL(tf_weight_only_wide_bad_tail, 3)
TF_WO_WIDE_METAL(tf_weight_only_wide_bad_sums, 4)
#endif
