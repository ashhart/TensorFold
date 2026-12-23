// GB10 aligns BF16 products and the FP32 accumulator to one exponent, keeps two guard bits and truncates.
#include <metal_stdlib>
using namespace metal;

inline int aligned_term(uint mag, int shift, uint sign) {
    int t = int(mag >> min(shift, 31));
    return sign ? -t : t;
}

template<uint N> inline float mma(float acc, thread const ushort *a, thread const ushort *b) {
    uint bits = as_type<uint>(acc);
    int ea = int((bits >> 23) & 255) - 127;
    int e = max(-126, ea);
    bool special = ea == 128;
    int ep[N];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        int x = (a[i] >> 7) & 255;
        int y = (b[i] >> 7) & 255;
        special |= x == 255 || y == 255;
        ep[i] = (x && y) ? x + y - 254 : -512;
        e = max(e, ep[i]);
    }
    if (special) {
        for (uint i = 0; i < N; ++i) acc += as_type<float>(uint(a[i]) << 16) * as_type<float>(uint(b[i]) << 16);
        return acc;
    }
    // Widen before the sixteenth product can overflow int. The magnitude still fits in uint.
    int partial = aligned_term(((bits & 0x7fffff) | 0x800000) << 2, e - ea, bits >> 31);
    if (ea == -127) partial = 0;
    long sum = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint m = ((a[i] & 127u) | 128u) * ((b[i] & 127u) | 128u);
        int term = aligned_term(m << 11, e - ep[i], (a[i] ^ b[i]) & 0x8000u);
        if (i + 1 == N) sum = long(partial) + term;
        else partial += term;
    }
    uint v = uint(abs(sum));
    if (v == 0) return 0.0f;
    int top = 31 - int(clz(v));
    uint frac = top >= 23 ? v >> (top - 23) : v << (23 - top);
    int exp = e + top + 102;
    if (exp <= 0) return 0.0f;
    if (exp >= 255) return as_type<float>((uint(sum < 0) << 31) | 0x7f800000u);
    return as_type<float>((uint(sum < 0) << 31) | (uint(exp) << 23) | (frac & 0x7fffffu));
}

inline float mma16(float acc, thread const ushort *a, thread const ushort *b) {
    return mma<16>(acc, a, b);
}
