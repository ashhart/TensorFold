// Reproduce the BF16 tensor-core reduction used by the GB10 reference.
// One instruction aligns sixteen products and the running FP32 accumulator
// to a common exponent, retains two guard bits and truncates the result.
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
    int ep[N];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        int x = (a[i] >> 7) & 255;
        int y = (b[i] >> 7) & 255;
        ep[i] = (x && y) ? x + y - 254 : -512;
        e = max(e, ep[i]);
    }
    // 15 aligned products plus the accumulator fit in signed 32 bits.
    // The 16th can cross either limit when a repeated key has one sign.
    // Widen before that addition. The absolute result still fits in uint.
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
