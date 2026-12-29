// FITQ 2.0 tiles in the EXL3 kernels' layout, exact in fp16; from FITQ (github.com/Morrowmake/fitq, Apache-2.0).
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

namespace tf_fitq2 {

// One V = 4 code: a coarse ring of 64 steps of KSC bits, then the planar fine bits. Values are q - centre, q in 0..240.
template <int LBITS, int KSC_, int FBITS, int NIBBLES, int SC_, int DELTA_, int CENTRE2_>
struct Code {
    static constexpr int L = LBITS, KSC = KSC_, FB = FBITS, NIB = NIBBLES, SC = SC_, DELTA = DELTA_;
    static constexpr int CENTRE2 = CENTRE2_;             // twice the centre: every centre is a whole or a half
    static constexpr int WC = 2 * KSC, WORDS = WC + 8 * FB;  // u32 words of the ring, and of the tile
    static constexpr bool PLAIN = false;
};
// plain8: a tile's 256 bytes u, a word a step in step order (the loader's layout of FITQ's rows); values u - 128.
struct Plain8 {
    static constexpr int CENTRE2 = 256, FB = 0, WORDS = 64;
    static constexpr bool PLAIN = true;
};
using Fq2 = Code<32, 8, 0, 3, 1, 0, 45>;
using Fq2p5 = Code<32, 10, 0, 3, 1, 0, 45>;
using Fq3 = Code<32, 8, 1, 2, 1, 8, 38>;
using Fq3p5 = Code<24, 6, 2, 2, 1, 4, 42>;
using Fq4 = Code<32, 8, 2, 3, 1, 4, 57>;
using Fq4p5 = Code<32, 10, 2, 3, 1, 4, 57>;
using Fq5 = Code<32, 8, 3, 3, 4, 7, 229>;
using Fq6 = Code<32, 8, 4, 4, 3, 4, 240>;

// One of four constants by step, in masks: written as a choice it compiles to branches, a lane's every step.
template <uint32_t A, uint32_t B, uint32_t C, uint32_t D>
__host__ __device__ constexpr uint32_t pick(int t) {
    const uint32_t lo = 0u - (uint32_t)(t & 1), hi = 0u - (uint32_t)((t >> 1) & 1);
    return A ^ (lo & (A ^ B)) ^ (hi & ((A ^ C) ^ (lo & (A ^ B ^ C ^ D))));
}
__host__ __device__ constexpr uint32_t k0(int t) { return pick<0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u>(t); }
__host__ __device__ constexpr uint32_t k1(int t) { return pick<0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u>(t); }
static_assert(k0(0) == 0xA4B0A0D3u && k0(1) == 0x56A38BFBu && k0(2) == 0x67BC822Du && k0(3) == 0xED744423u);
static_assert(k1(0) == 0xCA260199u && k1(1) == 0xE0A3BAE7u && k1(2) == 0x30541CA5u && k1(3) == 0x6764AA37u);

// A lane's values: outputs lane / 4 and + 8, inputs 4 (lane % 4) + 0..3; the rows' fragments take that order too.
constexpr int INPUT_STEP = 4, INPUT_PAIR = 2;
__host__ __device__ constexpr int step_of(int lane, int half) { return 4 * ((lane >> 2) + 8 * half) + (lane & 3); }
template <class C>
__host__ __device__ constexpr int first_bit(int t) { return ((t + 1) * C::KSC - 32 + 32 * C::WC) % (32 * C::WC); }

// Words a step takes: its window's two of the ring, then its fine ones.
template <class C>
__host__ __device__ constexpr int step_words() { return C::PLAIN ? 1 : 2 + (C::FB == 0 ? 0 : C::FB == 3 ? 2 : 1); }
template <class C>
__host__ __device__ constexpr int lane_words() { return 2 * step_words<C>(); }

// Where the loader puts a tile's stored word i (fitq2_tiles.zig's pairWords), so a lane's reads are whole pairs.
template <class C>
__host__ __device__ constexpr int paired(int i) {
    const int base = i < C::WC ? 0 : C::WC, half = i < C::WC ? C::KSC : 4 * C::FB, j = i - base;
    return base + (j < half ? 2 * j : 2 * (j - half) + 1);
}

// The tile's word that `lane` reads as its i-th (i < lane_words): one output's step, then the other's.
template <class C>
__host__ __device__ constexpr int word_at(int lane, int i) {
    const int t = step_of(lane, i / step_words<C>()), j = i % step_words<C>();
    if constexpr (C::PLAIN) {
        return t;
    } else {
        if (j < 2) return paired<C>(((first_bit<C>(t) >> 5) + j) % C::WC);
        if (C::FB != 3) return paired<C>(C::WC + t * C::FB / 8);
        const int s = t & 7;                                // 3 fine bits: steps 6 and 7 of 8 span two of three words
        return paired<C>(C::WC + 3 * (t >> 3) + (s < 6 ? s >> 1 : s - 6 + j - 2));
    }
}

// Every lane's words i and i + step_words are one aligned pair, turned round only in a used word 0.
template <class C>
__host__ __device__ constexpr bool pairs_hold() {
    for (int l = 0; l < 32; ++l)
        for (int i = 0; i < step_words<C>(); ++i) {
            const int p = word_at<C>(l, i);
            if ((p ^ 1) != word_at<C>(l, i + step_words<C>())) return false;
            if (i > 0 && (p & 1) && !(i == 1 && (first_bit<C>(step_of(l, 0)) & 31) == 0)) return false;
        }
    return true;
}

// A lane's words of a tile, a pair a read; pair(at) reads words at and at + 1 (at even).
template <class C, class Pair>
__device__ __forceinline__ void read_pairs(Pair pair, int lane, uint32_t* w) {
    static_assert(pairs_hold<C>());
#pragma unroll
    for (int i = 0; i < step_words<C>(); ++i) {
        const int p = word_at<C>(lane, i);
        const uint2 u = pair(p & ~1);
        const bool turned = i == 0 && (p & 1);
        w[i] = turned ? u.y : u.x;
        w[i + step_words<C>()] = turned ? u.x : u.y;
    }
}

// Four 8-bit fine values of step t from its fine words.
template <class C>
__device__ __forceinline__ uint32_t fine(const uint32_t* w, int t) {
    if constexpr (C::FB == 0) return 0u;
    else if constexpr (C::FB == 1) return (w[0] >> (t & 7)) & 0x01010101u;
    else if constexpr (C::FB == 2) return (w[0] >> (2 * (t & 3))) & 0x03030303u;
    else if constexpr (C::FB == 4) return (w[0] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
    else {
        const int s = t & 7;
        if (s == 6) return ((w[0] >> 6) & 0x03030303u) | ((w[1] >> 4) & 0x04040404u);
        if (s == 7) return ((w[0] >> 7) & 0x01010101u) | ((w[1] >> 5) & 0x06060606u);
        return (w[0] >> (3 * (s & 1))) & 0x07070707u;
    }
}

// Two values (bytes 0 and 2 of two) less the centre, as fp16: 512 + q, whose last place is a half, less 512 + centre.
template <class C>
__device__ __forceinline__ uint32_t centred(uint32_t two) {
    const uint32_t up = 0x60006000u + 2u * two;
    const half2 less = __half2half2(__ushort_as_half((unsigned short)(0xE000 + C::CENTRE2)));
    const half2 v = __hadd2(*reinterpret_cast<const half2*>(&up), less);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Step t's four values from its words, as bytes before the centre is taken off.
template <class C>
__device__ __forceinline__ uint32_t step_values(const uint32_t* w, int t) {
    uint32_t x = __funnelshift_l(w[1], w[0], first_bit<C>(t) & 31);
    if constexpr (C::L < 32) x &= (1u << C::L) - 1u;
    const uint32_t A = x * k0(t), B = x * k1(t);
    uint32_t q = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    if constexpr (C::NIB == 3) q += B & 0x0F0F0F0Fu;
    if constexpr (C::NIB == 4) q += B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
    return C::SC * q + C::DELTA * fine<C>(w + 2, t);
}

// The same as one output's B fragment.
template <class C>
__device__ __forceinline__ void decode_step(const uint32_t* w, int t, uint32_t (&b)[2]) {
    uint32_t q;
    if constexpr (C::PLAIN) q = w[0];
    else q = step_values<C>(w, t);
    b[0] = centred<C>(__byte_perm(q, 0u, 0x4140));
    b[1] = centred<C>(__byte_perm(q, 0u, 0x4342));
}

// This lane's 8 values as the B fragments of the tile's two n8 halves: outputs 0-7 in b0, 8-15 in b1.
template <class C>
__device__ __forceinline__ void decode_lane(const uint32_t (&w)[lane_words<C>()], int lane, uint32_t (&b0)[2],
                                            uint32_t (&b1)[2]) {
    decode_step<C>(w, step_of(lane, 0), b0);
    decode_step<C>(w + step_words<C>(), step_of(lane, 1), b1);
}

}  // namespace tf_fitq2
