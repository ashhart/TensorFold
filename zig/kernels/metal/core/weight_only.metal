// The build prefixes the shared weight-only header under these Metal scalar and pointer definitions.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
#define TF_INLINE inline
#define TF_DATA device
#define TF_INDEX ulong
#define TF_FROM_BITS as_type<float>
#define TF_TO_BITS as_type<uint>
#define TF_LDEXP ldexp
#define TF_FMA fma
#define TF_HALF(bits) float(as_type<half>(ushort(bits)))
// TF_WEIGHT_ONLY_HEADER

TF_INLINE float tf_wo_fp8_fast(unsigned char code) {
    // Exact e4m3 -> f32 bit surgery matching reference ldexp for all 256 codes including NaN and signed zeros.
    const unsigned e = (code >> 3) & 15, m = code & 7;
    if (e == 15 && m == 7) return TF_FROM_BITS(0x7fc00000u);
    const float v = e == 0 ? float(m) * 0.001953125f : TF_FROM_BITS(((e + 120) << 23) | (m << 20));
    return (code & 128) ? -v : v;
}
TF_INLINE float tf_wo_fp4_fast(unsigned code) {
    // Identical value mapping to the reference tf_wo_fp4 (exact small constants, no rounding).
    const unsigned magnitude = code & 7;
    float v = magnitude < 4 ? float(magnitude) * 0.5f : (magnitude == 4 ? 2.0f : magnitude == 5 ? 3.0f : magnitude == 6 ? 4.0f : 6.0f);
    return (code & 8) ? -v : v;
}

// Optimized production path preserving exact lane-strided FMA, 5-step shuffle, and group order.
#define TF_WO_TILE_R 4
#define TF_WO_COLS 2
#define TF_WO_PRE_COLS 4

template <int TILE, int CPW>
TF_INLINE void tf_wo_prod_body(device const ushort* x, device const uchar* w, device const uchar* s,
                               device const uchar* b, device ushort* out, constant TfWeightOnly& p,
                               int colbase, int row0, int nrows, int lane) {
    device const ushort* xrow[TILE];
    for (int r = 0; r < TILE; ++r)
        xrow[r] = x + (TF_INDEX)(row0 + r < p.rows ? row0 + r : p.rows - 1) * p.k;
    int ccol[CPW];  // clamped column for loads; stores are masked by colbase + c < p.n
    for (int c = 0; c < CPW; ++c) ccol[c] = colbase + c < p.n ? colbase + c : p.n - 1;
    float total[TILE][CPW], partial[TILE][CPW];
    for (int r = 0; r < TILE; ++r)
        for (int c = 0; c < CPW; ++c) total[r][c] = 0.0f;
    switch (p.format) {
        case 0: {  // bf16: 2 bytes per weight, alignment-guarded ushort fast path.
            device const uchar* wcol[CPW];
            for (int c = 0; c < CPW; ++c) wcol[c] = w + (TF_INDEX)ccol[c] * p.k * 2;
            const bool aligned = (TF_INDEX)(reinterpret_cast<const device uchar*>(w)) % 2 == 0;
            for (int first = 0; first < p.k; first += p.group) {
                const int end = first + p.group < p.k ? first + p.group : p.k;
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c) partial[r][c] = 0.0f;
                for (int k = first + lane; k < end; k += 32) {
                    float a[TILE];
                    for (int r = 0; r < TILE; ++r) a[r] = tf_wo_bf(xrow[r][k]);
                    for (int c = 0; c < CPW; ++c) {
                        float weight;
                        if (aligned) {
                            weight = tf_wo_bf(reinterpret_cast<const device ushort*>(wcol[c] + 2 * k)[0]);
                        } else {
                            weight = tf_wo_bf((unsigned short)((unsigned)wcol[c][2 * k] | ((unsigned)wcol[c][2 * k + 1] << 8)));
                        }
                        for (int r = 0; r < TILE; ++r) partial[r][c] = TF_FMA(a[r], weight, partial[r][c]);
                    }
                }
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c)
                        for (int offset = 16; offset; offset >>= 1) partial[r][c] += simd_shuffle_xor(partial[r][c], offset);
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c) total[r][c] += partial[r][c];
            }
            break;
        }
        case 1: {  // mlx4: 4-bit codes, 2 per byte; scale/bias hoisted per group.
            const int kgroups = p.k / p.group;
            const int mstride = p.scale_kind == 2 ? 4 : 2;  // tf_wo_meta scales its index by 2 (bf16/f16) or 4 (f32)
            device const uchar* wcol[CPW];
            device const uchar* scol[CPW];
            device const uchar* bcol[CPW];
            for (int c = 0; c < CPW; ++c) {
                wcol[c] = w + (TF_INDEX)ccol[c] * (p.k >> 1);
                scol[c] = s + (TF_INDEX)ccol[c] * kgroups * mstride;
                bcol[c] = b + (TF_INDEX)ccol[c] * kgroups * mstride;
            }
            for (int first = 0, gi = 0; first < p.k; first += p.group, ++gi) {
                float scale[CPW], bias[CPW];
                for (int c = 0; c < CPW; ++c) {
                    scale[c] = tf_wo_meta(scol[c], gi, p.scale_kind);
                    bias[c] = tf_wo_meta(bcol[c], gi, p.scale_kind);
                }
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c) partial[r][c] = 0.0f;
                for (int k = lane; k < p.group; k += 32) {
                    float a[TILE], t[CPW];
                    for (int c = 0; c < CPW; ++c) {
                        const int at = first + k;
                        t[c] = TF_FMA(float((wcol[c][at >> 1] >> ((at & 1) * 4)) & 15), scale[c], bias[c]);
                    }
                    for (int r = 0; r < TILE; ++r) {
                        const int at = first + k;
                        a[r] = tf_wo_bf(xrow[r][at]);
                        for (int c = 0; c < CPW; ++c) partial[r][c] = TF_FMA(a[r], t[c], partial[r][c]);
                    }
                }
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c)
                        for (int offset = 16; offset; offset >>= 1) partial[r][c] += simd_shuffle_xor(partial[r][c], offset);
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c) total[r][c] += partial[r][c];
            }
            break;
        }
        case 2: {  // mlx8: 8-bit codes; scale/bias hoisted per group.
            const int kgroups = p.k / p.group;
            const int mstride = p.scale_kind == 2 ? 4 : 2;
            device const uchar* wcol[CPW];
            device const uchar* scol[CPW];
            device const uchar* bcol[CPW];
            for (int c = 0; c < CPW; ++c) {
                wcol[c] = w + (TF_INDEX)ccol[c] * p.k;
                scol[c] = s + (TF_INDEX)ccol[c] * kgroups * mstride;
                bcol[c] = b + (TF_INDEX)ccol[c] * kgroups * mstride;
            }
            for (int first = 0, gi = 0; first < p.k; first += p.group, ++gi) {
                float scale[CPW], bias[CPW];
                for (int c = 0; c < CPW; ++c) {
                    scale[c] = tf_wo_meta(scol[c], gi, p.scale_kind);
                    bias[c] = tf_wo_meta(bcol[c], gi, p.scale_kind);
                }
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c) partial[r][c] = 0.0f;
                for (int k = lane; k < p.group; k += 32) {
                    const int at = first + k;
                    float a[TILE], t[CPW];
                    for (int c = 0; c < CPW; ++c) t[c] = TF_FMA(float(wcol[c][at]), scale[c], bias[c]);
                    for (int r = 0; r < TILE; ++r) {
                        a[r] = tf_wo_bf(xrow[r][at]);
                        for (int c = 0; c < CPW; ++c) partial[r][c] = TF_FMA(a[r], t[c], partial[r][c]);
                    }
                }
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c)
                        for (int offset = 16; offset; offset >>= 1) partial[r][c] += simd_shuffle_xor(partial[r][c], offset);
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c) total[r][c] += partial[r][c];
            }
            break;
        }
        case 3: {  // fp8: exact bit-surgery decode, no ldexp, no constant gather.
            const float gs = p.global_scale;
            device const uchar* wcol[CPW];
            for (int c = 0; c < CPW; ++c) wcol[c] = w + (TF_INDEX)ccol[c] * p.k;
            for (int first = 0; first < p.k; first += p.group) {
                const int end = first + p.group < p.k ? first + p.group : p.k;
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c) partial[r][c] = 0.0f;
                for (int k = first + lane; k < end; k += 32) {
                    float a[TILE], t[CPW];
                    for (int c = 0; c < CPW; ++c) t[c] = tf_wo_fp8_fast(wcol[c][k]) * gs;
                    for (int r = 0; r < TILE; ++r) {
                        a[r] = tf_wo_bf(xrow[r][k]);
                        for (int c = 0; c < CPW; ++c) partial[r][c] = TF_FMA(a[r], t[c], partial[r][c]);
                    }
                }
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c)
                        for (int offset = 16; offset; offset >>= 1) partial[r][c] += simd_shuffle_xor(partial[r][c], offset);
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c) total[r][c] += partial[r][c];
            }
            break;
        }
        case 4: {  // nvfp4: 4-bit codes + per-16 fp8 local scales.
            const float gs = p.global_scale;
            device const uchar* wcol[CPW];
            device const uchar* scol[CPW];
            for (int c = 0; c < CPW; ++c) {
                wcol[c] = w + (TF_INDEX)ccol[c] * (p.k >> 1);
                scol[c] = s + (TF_INDEX)ccol[c] * (p.k >> 4);
            }
            for (int first = 0; first < p.k; first += p.group) {
                const int end = first + p.group < p.k ? first + p.group : p.k;
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c) partial[r][c] = 0.0f;
                for (int k = first + lane; k < end; k += 32) {
                    float a[TILE], t[CPW];
                    for (int c = 0; c < CPW; ++c)
                        t[c] = (tf_wo_fp4_fast((wcol[c][k >> 1] >> ((k & 1) * 4)) & 15) * tf_wo_fp8_fast(scol[c][k >> 4])) * gs;
                    for (int r = 0; r < TILE; ++r) {
                        a[r] = tf_wo_bf(xrow[r][k]);
                        for (int c = 0; c < CPW; ++c) partial[r][c] = TF_FMA(a[r], t[c], partial[r][c]);
                    }
                }
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c)
                        for (int offset = 16; offset; offset >>= 1) partial[r][c] += simd_shuffle_xor(partial[r][c], offset);
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c) total[r][c] += partial[r][c];
            }
            break;
        }
        case 5: {  // f16: 2 bytes per weight, alignment-guarded ushort fast path.
            device const uchar* wcol[CPW];
            for (int c = 0; c < CPW; ++c) wcol[c] = w + (TF_INDEX)ccol[c] * p.k * 2;
            const bool aligned = (TF_INDEX)(reinterpret_cast<const device uchar*>(w)) % 2 == 0;
            for (int first = 0; first < p.k; first += p.group) {
                const int end = first + p.group < p.k ? first + p.group : p.k;
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c) partial[r][c] = 0.0f;
                for (int k = first + lane; k < end; k += 32) {
                    float a[TILE];
                    for (int r = 0; r < TILE; ++r) a[r] = tf_wo_bf(xrow[r][k]);
                    for (int c = 0; c < CPW; ++c) {
                        float weight;
                        if (aligned) {
                            weight = TF_HALF(reinterpret_cast<const device ushort*>(wcol[c] + 2 * k)[0]);
                        } else {
                            weight = TF_HALF((unsigned short)((unsigned)wcol[c][2 * k] | ((unsigned)wcol[c][2 * k + 1] << 8)));
                        }
                        for (int r = 0; r < TILE; ++r) partial[r][c] = TF_FMA(a[r], weight, partial[r][c]);
                    }
                }
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c)
                        for (int offset = 16; offset; offset >>= 1) partial[r][c] += simd_shuffle_xor(partial[r][c], offset);
                for (int r = 0; r < TILE; ++r)
                    for (int c = 0; c < CPW; ++c) total[r][c] += partial[r][c];
            }
            break;
        }
        default:
            break;
    }
    if (lane == 0) {
        for (int r = 0; r < nrows; ++r)
            for (int c = 0; c < CPW; ++c)
                if (colbase + c < p.n) out[(TF_INDEX)(row0 + r) * p.n + colbase + c] = tf_wo_round(total[r][c]);
    }
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_projection(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const int lane = lid & 31;
    if (p.rows == 1) {
        // Decode: 4 warps x TF_WO_COLS columns per threadgroup.
        const int colbase = int(group.x) * (4 * TF_WO_COLS) + int(lid >> 5) * TF_WO_COLS;
        if (colbase >= p.n) return;
        tf_wo_prod_body<1, TF_WO_COLS>(x, w, s, b, out, p, colbase, 0, 1, lane);
    } else {
        // Prefill: TF_WO_PRE_COLS columns per warp, TF_WO_TILE_R rows per thread.
        const int colbase = int(group.x) * (4 * TF_WO_PRE_COLS) + int(lid >> 5) * TF_WO_PRE_COLS;
        if (colbase >= p.n) return;
        const int row0 = int(group.y) * TF_WO_TILE_R;
        if (row0 >= p.rows) return;
        const int nrows = p.rows - row0 < TF_WO_TILE_R ? p.rows - row0 : TF_WO_TILE_R;
        tf_wo_prod_body<TF_WO_TILE_R, TF_WO_PRE_COLS>(x, w, s, b, out, p, colbase, row0, nrows, lane);
    }
}

#ifdef TF_KERNEL_CONTRACT
#define TF_WO_METAL(NAME, CONTROL) \
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void NAME( \
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]], \
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]], \
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]], \
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]], \
    uint2 group [[threadgroup_position_in_grid]]) { \
    const int lane = lid & 31, col = int(group.x) * 4 + int(lid >> 5), row = int(group.y); \
    if (col >= p.n || row >= p.rows) return; \
    float total = 0.0f; \
    for (int first = 0; first < p.k; first += p.group) { \
        float partial = tf_wo_partial(x, w, s, b, p, row, col, first, lane, CONTROL); \
        for (int offset = 16; offset; offset >>= 1) { \
            partial += simd_shuffle_xor(partial, offset); \
            if (CONTROL == 4) partial = tf_wo_bf(tf_wo_round(partial)); \
        } \
        total += partial; if (CONTROL == 4) total = tf_wo_bf(tf_wo_round(total)); \
    } \
    if (CONTROL == 1 && isnan(total)) total = 0.0f; \
    if (CONTROL == 2) total += float(repetition); \
    if (lane == 0) out[ulong(row) * p.n + col] = tf_wo_round(total); \
}
TF_WO_METAL(tf_weight_only_projection_bad_nan, 1)
TF_WO_METAL(tf_weight_only_projection_bad_repeat, 2)
TF_WO_METAL(tf_weight_only_projection_bad_tail, 3)
TF_WO_METAL(tf_weight_only_projection_bad_sums, 4)
#endif