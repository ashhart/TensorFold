#include <metal_stdlib>
using namespace metal;

// Match the CUDA sinf/cosf range reduction and polynomials for Clef-2's
// bounded rotary angles. A one-ULP change can cross the BF16 midpoint.
inline float2 rotary_pair(float angle) {
    float q = rint(angle * as_type<float>(0x3f22f983u));
    float x = fma(q, as_type<float>(0xbfc90fdau), angle);
    x = fma(q, as_type<float>(0xb3a22168u), x);
    x = fma(q, as_type<float>(0xa7c234c5u), x);
    float z = x*x;
    float s = fma(as_type<float>(0xb94d4153u), z, as_type<float>(0x3c0885e4u));
    s = fma(s, z, as_type<float>(0xbe2aaaa8u));
    s = fma(s, z*x, x);
    float c = fma(as_type<float>(0x37cbac00u), z, as_type<float>(0xbab607edu));
    c = fma(c, z, as_type<float>(0x3d2aaabbu));
    c = fma(c, z, as_type<float>(0xbeffffffu));
    c = fma(c, z, 1.0f);
    float2 cs = (int(q) & 1) ? float2(-s, c) : float2(c, s);
    return (int(q) & 2) ? -cs : cs;
}
