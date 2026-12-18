#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

struct tf_fitq_args {
    uint n, k, code, rot_in, rot_out, experts, tokens, topk;
    float unit;
};

constant uint tf_fitq_words[8] = {16, 20, 24, 28, 32, 40, 48, 64};
constant uint tf_fitq_step[7] = {8, 10, 12, 6, 8, 8, 8};
constant uint tf_fitq_fine[7] = {0, 0, 0, 2, 2, 3, 4};
constant uint tf_fitq_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint tf_fitq_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
constant uint tf_fitq_syav[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constant float tf_fitq_centre[8] = {
    126.35546875f, 126.35546875f, 126.35546875f, 21.0f, 28.5f, 114.5f, 112.5f, 128.0f
};

inline uint tf_fitq_u32(const device uchar* p, ulong i) {
    p += 4 * i;
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

inline float tf_fitq_half(const device uchar* p, ulong i) {
    const uint h = uint(p[2*i]) | (uint(p[2*i+1]) << 8);
    const uint s = (h & 0x8000u) << 16, e = (h >> 10) & 31;
    uint m = h & 1023;
    if (e == 31) return as_type<float>(s | 0x7F800000u | (m << 13));
    if (e != 0) return as_type<float>(s | ((e + 112) << 23) | (m << 13));
    if (m == 0) return as_type<float>(s);
    uint ex = 113;
    while ((m & 1024) == 0) { m <<= 1; --ex; }
    return as_type<float>(s | (ex << 23) | ((m & 1023) << 13));
}

inline uint tf_fitq_window(const device uchar* p, uint words, uint end) {
    const uint b = (end + words * 32 - 32) % (words * 32), j = b / 32, r = b % 32;
    const uint a = tf_fitq_u32(p, j);
    return r == 0 ? a : (a << r) | (tf_fitq_u32(p, (j + 1) % words) >> (32 - r));
}

inline uint tf_fitq_fine_word(const device uchar* p, uint t, uint bits) {
    if (bits == 2) return (tf_fitq_u32(p, t / 4) >> (2 * (t % 4))) & 0x03030303u;
    if (bits == 4) return (tf_fitq_u32(p, t / 2) >> (4 * (t % 2))) & 0x0F0F0F0Fu;
    const uint g = 3 * (t / 8), s = t % 8;
    const uint a = tf_fitq_u32(p, g), b = tf_fitq_u32(p, g + 1), c = tf_fitq_u32(p, g + 2);
    switch (s) {
        case 0: return a & 0x07070707u;
        case 1: return (a >> 3) & 0x07070707u;
        case 2: return b & 0x07070707u;
        case 3: return (b >> 3) & 0x07070707u;
        case 4: return c & 0x07070707u;
        case 5: return (c >> 3) & 0x07070707u;
        case 6: return ((a >> 6) & 0x03030303u) | ((b >> 4) & 0x04040404u);
        default: return ((b >> 7) & 0x01010101u) | ((c >> 5) & 0x06060606u);
    }
}

inline uchar tf_fitq_q(const device uchar* p, constant tf_fitq_args& a, uint e, uint r, uint c) {
    if (a.code == 7) return p[(ulong(e) * a.n + r) * a.k + c];
    const uint words = tf_fitq_words[a.code], step = tf_fitq_step[a.code];
    const uint v = (r % 16) * 16 + c % 16, t = v / 4;
    p += (((ulong(e) * (a.n / 16) + r / 16) * (a.k / 16)) + c / 16) * words * 4;
    const uint coarse = a.code < 3 ? words : 2 * step;
    uint x = tf_fitq_window(p, coarse, (t + 1) * step);
    uint q;
    if (a.code < 3) {
        const uint m = x * tf_fitq_syav[t % 4];
        q = (m & 0x87878787u) * 0x11u + m;
    } else {
        if (a.code == 3) x &= 0x00FFFFFFu;
        const uint m = x * tf_fitq_k0[t % 4];
        q = (m & 0x0F0F0F0Fu) + ((m >> 4) & 0x0F0F0F0Fu);
        if (a.code != 3) q += (x * tf_fitq_k1[t % 4]) & 0x0F0F0F0Fu;
        const uint f = tf_fitq_fine_word(p + coarse * 4, t, tf_fitq_fine[a.code]);
        q = (a.code >= 5 ? 4u : 1u) * q + (a.code == 5 ? 7u : a.code == 6 ? 3u : 4u) * f;
    }
    return uchar(q >> (8 * (v % 4)));
}

inline float tf_fitq_weight(const device uchar* p, const device uchar* scales,
                           constant tf_fitq_args& a, uint e, uint r, uint c) {
    const float q = float(tf_fitq_q(p, a, e, r, c)) - tf_fitq_centre[a.code];
    const float u = a.code == 7 ? q : q * a.unit;
    return u * tf_fitq_half(scales, ulong(e) * a.n + r);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq_dequant(const device uchar* p [[buffer(0)]],
    const device uchar* scales [[buffer(1)]], constant tf_fitq_args& a [[buffer(2)]],
    device uchar* q [[buffer(3)]], device float* w [[buffer(4)]], uint3 i [[thread_position_in_grid]]) {
    if (i.x >= a.k || i.y >= a.n || i.z >= a.experts) return;
    const ulong at = (ulong(i.z) * a.n + i.y) * a.k + i.x;
    q[at] = tf_fitq_q(p, a, i.z, i.y, i.x);
    w[at] = tf_fitq_weight(p, scales, a, i.z, i.y, i.x);
}
