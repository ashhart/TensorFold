// Apple GPUs flush FP32 subnormals even in safe math mode.
#include <metal_stdlib>
using namespace metal;

// Shift a normalized significand, folding all discarded bits into the sticky bit.
inline uint clef_jam(uint v, int n) {
    if (n <= 0) return v;
    if (n >= 32) return uint(v != 0);
    uint s = uint(min(n, 31));
    return (v >> s) | uint((v << (32 - s)) != 0);
}

// Add two exact signed dyadics m * 2^e, rounding once to FP32 including gradual underflow.
inline float clef_sum_bits(uint x, int ex, uint sx, uint y, int ey, uint sy) {
    if (!(x | y)) return as_type<float>(sx & sy);
    int lx = int(clz(x)) - 1, ly = int(clz(y)) - 1;
    ex = x ? ex - lx : -512;
    ey = y ? ey - ly : -512;
    int e = max(ex, ey);
    x = clef_jam(x << lx, e - ex);
    y = clef_jam(y << ly, e - ey);
    uint v = sx == sy ? x + y : max(x,y) - min(x,y);
    if (!v) return 0.0f;
    uint sign = x >= y ? sx : sy;
    int top = 31 - int(clz(v));
    int shift = max(top - 23, -149 - e);
    uint q = 0;
    if (shift > 0) {
        // Keep guard and sticky distinct, including ties at the normal/subnormal boundary.
        uint t = shift == 1 ? v << 1 : clef_jam(v, shift - 2);
        q = (t >> 2) + uint((t & 3) == 3 || (t & 7) == 6);
    }
    else q = v << -shift;
    int biased = max(1, e + top + 127);
    uint bits = biased >= 255 ? 0x7f800000u : (uint(biased - 1) << 23) + q;
    return as_type<float>(sign | bits);
}

inline uint clef_sig(uint x) {
    return (x & 0x7fffffu) | ((x & 0x7f800000u) ? 0x800000u : 0u);
}

inline float clef_add(float a, float b) {
    uint x = as_type<uint>(a), y = as_type<uint>(b);
    int ex = int((x >> 23) & 255), ey = int((y >> 23) & 255);
    if (min(ex, ey) > 0 && max(ex, ey) > 24) return a + b;
    if (!((x | y) & 0x7fffffffu) || max(ex, ey) == 255) return a + b;
    if (!(x & 0x7fffffffu)) return b;
    if (!(y & 0x7fffffffu)) return a;
    return clef_sum_bits(clef_sig(x), max(1,ex)-150, x & 0x80000000u,
                         clef_sig(y), max(1,ey)-150, y & 0x80000000u);
}

inline float clef_fma(ushort a, ushort b, float acc) {
    uint x = uint(a) << 16, y = uint(b) << 16, z = as_type<uint>(acc);
    int ex = int((x >> 23) & 255), ey = int((y >> 23) & 255), ez = int((z >> 23) & 255);
    if (max(ex,ey) == 255) {
        float ax = (a & 0x7fff) && !ex ? 1.0f : as_type<float>(x);
        float by = (b & 0x7fff) && !ey ? 1.0f : as_type<float>(y);
        return fma(copysign(ax, as_type<float>(x)), copysign(by, as_type<float>(y)), acc);
    }
    if (ez == 255) return acc;
    // Just below 2^-102 the spacing is 2^-126, so a subnormal can round the product down one FP32 step.
    if (min(ex,ey) > 0 && ex + ey > 152)
        return fma(as_type<float>(x), as_type<float>(y), acc);
    if (!(a & 0x7fff) || !(b & 0x7fff)) return (z & 0x7fffffffu) ? acc : as_type<float>((x ^ y) & z);
    uint product = (clef_sig(x) >> 16) * (clef_sig(y) >> 16);
    return clef_sum_bits(product, max(1,ex) + max(1,ey) - 268, (x ^ y) & 0x80000000u,
                         clef_sig(z), max(1,ez)-150, z & 0x80000000u);
}

inline bfloat clef_rne(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return as_type<bfloat>(ushort((u >> 16) | 64));
    return as_type<bfloat>(ushort((u + 0x7fffu + ((u >> 16) & 1)) >> 16));
}

template<uint N> inline float mma(float acc, thread const ushort *a, thread const ushort *b) {
    // A BF16 product above 2^-103 cannot leave a subnormal cancellation residual in FP32.
    bool tiny = (as_type<uint>(acc) & 0x7fffffffu) - 1u < 0x7fffffu;
    float fast = acc;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint x = a[i] & 0x7fffu, y = b[i] & 0x7fffu;
        tiny |= x && y && (min(x,y) < 128u || (x >> 7) + (y >> 7) <= 151u);
        fast = fma(as_type<float>(uint(a[i]) << 16), as_type<float>(uint(b[i]) << 16), fast);
    }
    if (!tiny) return fast;
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < N; ++i) acc = clef_fma(a[i], b[i], acc);
    return acc;
}

inline float mma16(float acc, thread const ushort *a, thread const ushort *b) {
    return mma<16>(acc, a, b);
}
