#pragma once

// The host tests include these operators without a HIP runtime or a device.
#include <stddef.h>
#include <stdint.h>
#include <math.h>

#if defined(__HIP__)
#include "../common/arch.hpp"
#include "../common/wmma.hpp"
#define TF_NC_INLINE __device__ __forceinline__
#else
#define TF_NC_INLINE inline
#endif
#include "../common/bf16_pair.hpp"

namespace tf::nc {

using Bf16 = uint16_t;
constexpr size_t experts = 512;
constexpr uint32_t nowhere = UINT32_MAX;

struct ExpertPtrs {
    const uint8_t *w1p, *w1s, *w2p, *w2s;
};

struct XpArgs {
    uint32_t K, N, topk, rows;
    float clamp_scale;
};

struct XpTile {
    uint32_t expert, start, count, reserved;
};

// The fourth field selects the Vulkan variant. Use zero for the checkpoint's sigmoid-plus-bias ranking.
struct RouteArgs {
    uint32_t experts, topk;
    float routed_scale;
    uint32_t bias_on_logits;
};

struct DenseArgs {
    uint32_t K, N, rows, x_stride, y_stride;
    float clamp_scale;
};

struct NormArgs {
    uint32_t D, x_stride, y_stride;
    float eps;
};

// BF16-rounded factors: ww = 2 sigmoid(write), rt = 1 - max_forget sigmoid(-retention), f = sigmoid(read).
struct WideFastArgs {
    uint32_t D, rows;
    float eps;
    uint32_t flags;  // Bits: 0 extra update, 1 second read, 2 single-stream MTP residual.
    float ww[3], rt[3], f1[3], f2[3];
};

// Byte positions passed by nemochonk/hip/abi.zig.
static_assert(sizeof(ExpertPtrs) == 32 && alignof(ExpertPtrs) == 8);
static_assert(offsetof(ExpertPtrs, w1p) == 0 && offsetof(ExpertPtrs, w1s) == 8 && offsetof(ExpertPtrs, w2p) == 16 &&
              offsetof(ExpertPtrs, w2s) == 24);
static_assert(sizeof(XpTile) == 16 && alignof(XpTile) == 4);
static_assert(offsetof(XpTile, expert) == 0 && offsetof(XpTile, start) == 4 && offsetof(XpTile, count) == 8 &&
              offsetof(XpTile, reserved) == 12);
static_assert(sizeof(XpArgs) == 20 && alignof(XpArgs) == 4);
static_assert(offsetof(XpArgs, K) == 0 && offsetof(XpArgs, N) == 4 && offsetof(XpArgs, topk) == 8 &&
              offsetof(XpArgs, rows) == 12 && offsetof(XpArgs, clamp_scale) == 16);
static_assert(sizeof(RouteArgs) == 16 && alignof(RouteArgs) == 4);
static_assert(offsetof(RouteArgs, experts) == 0 && offsetof(RouteArgs, topk) == 4 &&
              offsetof(RouteArgs, routed_scale) == 8 && offsetof(RouteArgs, bias_on_logits) == 12);
static_assert(sizeof(DenseArgs) == 24 && alignof(DenseArgs) == 4);
static_assert(offsetof(DenseArgs, K) == 0 && offsetof(DenseArgs, N) == 4 && offsetof(DenseArgs, rows) == 8 &&
              offsetof(DenseArgs, x_stride) == 12 && offsetof(DenseArgs, y_stride) == 16 &&
              offsetof(DenseArgs, clamp_scale) == 20);
static_assert(sizeof(NormArgs) == 16 && alignof(NormArgs) == 4);
static_assert(offsetof(NormArgs, D) == 0 && offsetof(NormArgs, x_stride) == 4 && offsetof(NormArgs, y_stride) == 8 &&
              offsetof(NormArgs, eps) == 12);
static_assert(sizeof(WideFastArgs) == 64 && alignof(WideFastArgs) == 4);
static_assert(offsetof(WideFastArgs, D) == 0 && offsetof(WideFastArgs, rows) == 4 &&
              offsetof(WideFastArgs, eps) == 8 && offsetof(WideFastArgs, flags) == 12 &&
              offsetof(WideFastArgs, ww) == 16 && offsetof(WideFastArgs, rt) == 28 &&
              offsetof(WideFastArgs, f1) == 40 && offsetof(WideFastArgs, f2) == 52);
static_assert(sizeof(size_t) == 8);

// Raw checkpoint offsets need only element alignment, even for the 16-byte and 32-byte loads.
template <class T>
TF_NC_INLINE T load(const void* p) {
    T value;
    __builtin_memcpy(&value, p, sizeof(T));
    return value;
}

// Stream each decode weight once. Keep the much smaller activation rows cacheable.
template <class T>
TF_NC_INLINE T stream128(const void* p) {
    static_assert(sizeof(T) == 16);
#if defined(__HIP_DEVICE_COMPILE__)
    using Vec = uint32_t __attribute__((ext_vector_type(4), aligned(1), may_alias));
    return __builtin_bit_cast(T, __builtin_nontemporal_load(static_cast<const Vec*>(p)));
#else
    return load<T>(p);
#endif
}

struct Pack8 { Bf16 v[8]; };
struct Frag16 { Bf16 v[16]; };
struct Codes32 { uint32_t v[4]; };

TF_NC_INLINE float fp32(Bf16 b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}

TF_NC_INLINE Bf16 bits(float x) {
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return Bf16((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

TF_NC_INLINE float rounded(float x) { return fp32(bits(x)); }

// Packed LUT of twice the E2M1 magnitudes: 0, 1, 2, 3, 4, 6, 8, 12. Keep the sign of zero.
TF_NC_INLINE float e2m1(unsigned code) {
    const float level = float((0xc8643210u >> (4 * (code & 7u))) & 15u) * 0.5f;
    return (code & 8u) ? -level : level;
}

// E8M0 has no zero: exponent zero is 2^-127 and 255 is NaN, including on zero nibbles.
TF_NC_INLINE float e8m0(uint8_t e) {
    const uint32_t u = e == 255 ? 0x7fc00000u : e == 0 ? 0x00400000u : uint32_t(e) << 23;
    return __builtin_bit_cast(float, u);
}

TF_NC_INLINE Bf16 scaled_bits(unsigned code, uint8_t e) {
    if (e == 255) return 0x7fc0u;
    const unsigned m = code & 7u;
    const unsigned sign = (code & 8u) << 12;
    if (m == 0) return Bf16(sign);
    if (e == 0) return Bf16(sign | (m < 4 ? m << 5 : (m - 2) << 6));
    if (e == 1) return Bf16(sign | (m << 6));
    const unsigned magnitude = ((unsigned(e) - 1) << 7) + (m == 1 ? 0u : m << 6);
    return Bf16(sign | (magnitude < 0x7f80u ? magnitude : 0x7f80u));
}

// Each selector byte indexes the concatenated eight bytes of lo, hi. The host emulates this register lookup.
TF_NC_INLINE uint32_t permute(uint32_t lo, uint32_t hi, uint32_t selectors) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, selectors);
#else
    const uint64_t table = (uint64_t(hi) << 32) | lo;
    uint32_t out = 0;
    for (unsigned i = 0; i < 32; i += 8) {
        const unsigned byte = (selectors >> i) & 7u;
        out |= uint32_t((table >> (8 * byte)) & 255u) << i;
    }
    return out;
#endif
}

// Two byte planes for all eight positive BF16 magnitudes. The default table is unscaled (E8M0 127).
struct MxLevels {
    uint32_t lo0 = 0xc0800000u, lo1 = 0xc0804000u;
    uint32_t hi0 = 0x3f3f3f00u, hi1 = 0x40404040u;
    uint32_t signs = 0x80808080u;
};

TF_NC_INLINE MxLevels mx_levels(uint8_t e) {
    // Each half exponent increments the high byte. Its low bit flips bit 7 except for signed zero.
    const bool odd = e & 1;
    MxLevels t{odd ? 0xc0800000u : 0x40008000u, odd ? 0xc0804000u : 0x4000c080u,
               (e >> 1) * 0x01010100u - (odd ? 0 : 0x100u),
               ((e + 1) >> 1) * 0x01010101u + (odd ? 0 : 0x01010000u)};
    if (e == 0) return {0x60402000u, 0x4000c080u, 0, 0x01010000u};
    if (e == 1) return {0xc0804000u, 0xc0804000u, 0, 0x01010101u};
    if (e == 253) t.lo1 = 0x80804000u;
    if (e == 254) return {0x40008000u, 0x80808080u, 0x7f7f7e00u, 0x7f7f7f7fu};
    if (e == 255) return {0xc0c0c0c0u, 0xc0c0c0c0u, 0x7f7f7f7fu, 0x7f7f7f7fu, 0};
    return t;
}

// Interleave low and high nibbles, look up each byte of a BF16 magnitude, then restore sign bits.
TF_NC_INLINE Codes32 level_pairs(uint32_t word, MxLevels t = {}) {
    Codes32 out;
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const unsigned four = permute(word, word >> 4, j == 0 ? 0x05010400u : 0x07030602u);
        const unsigned idx = four & 0x07070707u;
        const unsigned lo = permute(t.lo0, t.lo1, idx);
        const unsigned hi = permute(t.hi0, t.hi1, idx) | ((four << 4) & t.signs);
        out.v[2 * j] = permute(lo, hi, 0x05010400u);
        out.v[2 * j + 1] = permute(lo, hi, 0x07030602u);
    }
    return out;
}

// The two-matrix checkpoint rounds the clamped positive value before squaring it.
TF_NC_INLINE float project(float x, float scale) {
    if (!(scale > 0)) return x;
    if (!(x > 0)) return 0;
    const float c = rounded(scale * tanhf(x / scale));
    return c * c;
}

TF_NC_INLINE void store(Bf16* out, float v, float scale) { *out = bits(project(v, scale)); }
TF_NC_INLINE void store(float* out, float v, float scale) { *out = project(v, scale); }

TF_NC_INLINE float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// A separate gate/up epilogue for explicitly paired BF16 projections, not the checkpoint's squared ReLU.
TF_NC_INLINE Bf16 swiglu(Bf16 gate, Bf16 up) {
    const float g = fp32(gate);
    return bits(rounded(g / (1.0f + expf(-g))) * fp32(up));
}

template <unsigned Width>
TF_NC_INLINE unsigned xor_mask(unsigned step) {
    static_assert(Width == 8 || Width == 32);
    return Width == 8 ? 1u << step : 16u >> step;
}

// Every fourth hit owns up to three following pairs. Each index of the 16 x 10 verify table fits in one byte.
struct DecodeGroup {
    uint32_t p, rank = 0, count = 1, followers = 0;

    TF_NC_INLINE bool visit(uint32_t base, uint32_t mask) {
        if (base + 32 <= p) {
            rank += __builtin_popcount(mask);
            return false;
        }
        if (base <= p) {
            const uint32_t bit = 1u << (p - base);
            if ((rank + __builtin_popcount(mask & (bit - 1))) % 4) {
                count = 0;
                return true;
            }
            mask &= ~(bit | (bit - 1));
        }
        while (mask) {
            followers |= (base + __builtin_ctz(mask)) << (8 * (count - 1));
            if (++count == 4) return true;
            mask &= mask - 1;
        }
        return false;
    }

    TF_NC_INLINE unsigned at(unsigned i) const {
        return i == 0 ? p : (followers >> (8 * (i - 1))) & 255;
    }
};

struct MxRow {
    const uint8_t *packed, *scales;

    TF_NC_INLINE Frag16 fragment(size_t k) const {
        const uint64_t codes = load<uint64_t>(packed + k / 2);
        const auto levels = mx_levels(scales[k / 32]);
        Frag16 frag;
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const auto part = level_pairs(uint32_t(codes >> (32 * j)), levels);
            __builtin_memcpy(frag.v + 8 * j, &part, sizeof(part));
        }
        return frag;
    }

    // Decode accumulates 32 unscaled products in checkpoint order, then folds the scale once.
    template <bool Staged, unsigned Rows>
    TF_NC_INLINE static void group(const Bf16* const (&x)[Rows], size_t g, Codes32 q, float scale,
                                   float (&acc)[Rows]) {
        Pack8 packs[Rows][4];
        if constexpr (Staged) {
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r)
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) packs[r][j] = load<Pack8>(x[r] + g * 32 + j * 8);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        float dot[Rows]{};
#pragma unroll
        for (size_t j = 0; j < 4; ++j) {
#if defined(__HIP_DEVICE_COMPILE__)
            if (!Staged && j == 2) __builtin_amdgcn_sched_barrier(0);
#endif
            const Pack8 w = __builtin_bit_cast(Pack8, level_pairs(q.v[j]));
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                const Pack8 a = Staged ? packs[r][j] : load<Pack8>(x[r] + g * 32 + j * 8);
#pragma unroll
                for (unsigned i = 0; i < 8; i += 2)
                    dot[r] = tf_bf16_pair(fp32(a.v[i]), fp32(a.v[i + 1]), fp32(w.v[i]), fp32(w.v[i + 1]), dot[r]);
            }
        }
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) acc[r] = __builtin_fmaf(dot[r], scale, acc[r]);
    }

    // Only the two checkpoint shapes use this schedule. Each lane prefetches 3 or 4
    // packed groups; a repeated expert shares every code, scale and unpack across rows.
    template <unsigned Width, unsigned K, unsigned Rows>
    TF_NC_INLINE void batch(const Bf16* const (&x)[Rows], unsigned lane, float (&acc)[Rows]) const {
        static_assert((Width == 8 && K == 768) || (Width == 32 && K == 4096));
        constexpr unsigned count = K / (32 * Width);
        Codes32 q[count];
        float scale[count];
#pragma unroll
        for (unsigned u = 0; u < count; ++u) {
            const unsigned g = lane + u * Width;
            q[u] = stream128<Codes32>(packed + g * 16);
            scale[u] = e8m0(scales[g]);
        }
#pragma unroll
        for (unsigned u = 0; u < count; ++u) {
            group<true>(x, lane + u * Width, q[u], scale[u], acc);
#if defined(__HIP_DEVICE_COMPILE__)
            // Keep unpacked weights from multiple groups out of the same live range.
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    }

    template <unsigned Width>
    TF_NC_INLINE float partial(const Bf16* x, size_t k, unsigned lane) const {
        const Bf16* input[] = {x};
        float acc[1]{};
        size_t g = lane;
        for (; g < k / 32; g += Width)
            group<false>(input, g, load<Codes32>(packed + g * 16), e8m0(scales[g]), acc);
        if (g * 32 < k) {
            float dot = 0.0f;
            for (size_t i = g * 32; i < k; ++i)
                dot = __builtin_fmaf(fp32(x[i]), e2m1(packed[i / 2] >> (4 * (i & 1))), dot);
            acc[0] = __builtin_fmaf(dot, e8m0(scales[g]), acc[0]);
        }
        return acc[0];
    }
};

TF_NC_INLINE MxRow mx_row(const uint8_t* packed, const uint8_t* scales, size_t n, size_t k) {
    return {packed + n * ((k + 1) / 2), scales + n * ((k + 31) / 32)};
}

struct DenseRow {
    const Bf16* w;

    TF_NC_INLINE Frag16 fragment(size_t k) const { return load<Frag16>(w + k); }

    TF_NC_INLINE static float add_pack(Pack8 a, Pack8 b, float sum) {
#pragma unroll
        for (unsigned j = 0; j < 8; j += 2)
            sum = tf_bf16_pair(fp32(a.v[j]), fp32(a.v[j + 1]), fp32(b.v[j]), fp32(b.v[j + 1]), sum);
        return sum;
    }

    template <unsigned Width>
    TF_NC_INLINE float partial(const Bf16* x, size_t k, unsigned lane) const {
        float sum = 0.0f;
        size_t i = size_t(lane) * 8;
        for (; i + 8 <= k; i += Width * 8)
            sum = add_pack(load<Pack8>(x + i), load<Pack8>(w + i), sum);
        for (; i < k; ++i) sum = __builtin_fmaf(fp32(x[i]), fp32(w[i]), sum);
        return sum;
    }

    // Issue independent 128-bit reads before consuming a stripe. Each row still has a single ordered FP32 chain.
    // Inactive rows alias the first input, never a row outside the caller's span.
    template <unsigned Width, unsigned Packs, unsigned Rows>
    TF_NC_INLINE void accumulate(const Bf16* x, size_t k, unsigned lane, size_t stride,
                                 unsigned count, float (&acc)[Rows]) const {
        const Bf16* src[Rows];
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) src[r] = x + (r < count ? r : 0) * stride;
#pragma unroll 1
        for (size_t i = lane * 8; i < k; i += Width * 8 * Packs) {
            Pack8 b[Packs], a[Packs][Rows];
#pragma unroll
            for (unsigned j = 0; j < Packs; ++j) {
                const size_t off = i + j * Width * 8;
                b[j] = stream128<Pack8>(w + off);
#pragma unroll
                for (unsigned r = 0; r < Rows; ++r) a[j][r] = load<Pack8>(src[r] + off);
            }
#pragma unroll
            for (unsigned j = 0; j < Packs; ++j) {
#if defined(__HIP_DEVICE_COMPILE__)
                if (j) __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
                for (unsigned r = 0; r < Rows; ++r) {
#if defined(__HIP_DEVICE_COMPILE__)
                    if (r == 4) __builtin_amdgcn_sched_barrier(0);
#endif
                    acc[r] = add_pack(a[j][r], b[j], acc[r]);
                }
            }
        }
    }

    template <unsigned Width, unsigned Rows>
    TF_NC_INLINE void batch(const Bf16* x, size_t k, unsigned lane, size_t stride,
                            unsigned count, float (&acc)[Rows]) const {
        if constexpr (Rows == 1) {
            if (k % (Width * 64) == 0) return accumulate<Width, 8>(x, k, lane, stride, count, acc);
        }
        if constexpr (Rows <= 2) {
            if (k % (Width * 32) == 0) return accumulate<Width, 4>(x, k, lane, stride, count, acc);
        }
        if constexpr (Rows <= 8) {
            if (k % (Width * 16) == 0) return accumulate<Width, 2>(x, k, lane, stride, count, acc);
        }
        if (k % (Width * 8) == 0) return accumulate<Width, 1>(x, k, lane, stride, count, acc);
        for (unsigned r = 0; r < count; ++r) acc[r] = partial<Width>(x + r * stride, k, lane);
    }
};

TF_NC_INLINE DenseRow dense_row(const Bf16* w, const uint32_t* lut, size_t n, size_t k) {
    return {w + (lut ? size_t(lut[n]) : n) * k};
}

struct Pick {
    float key;
    uint32_t id;
    float score;
};

TF_NC_INLINE Pick no_pick() { return {-INFINITY, nowhere, 0.0f}; }

TF_NC_INLINE Pick better(Pick a, Pick b) {
    return b.key > a.key || (b.key == a.key && b.id < a.id) ? b : a;
}

TF_NC_INLINE float route_factor(float sum, float scale) { return sum > 0.0f ? scale / sum : 0.0f; }

struct RouterLane {
    float keys[16], scores[16];
    uint32_t taken;

    TF_NC_INLINE void init(const float* logits, const float* bias, unsigned lane, RouteArgs a) {
        taken = 0;
#pragma unroll
        for (size_t j = 0; j < 16; ++j) {
            const size_t id = lane + 32 * j;
            if (id >= a.experts) continue;
            const float raw = logits[id];
            scores[j] = sigmoid(raw);
            const float key = (a.bias_on_logits ? raw : scores[j]) + bias[id];
            keys[j] = __builtin_isnan(key) ? INFINITY : key;
        }
    }

    TF_NC_INLINE Pick best(unsigned lane, unsigned n) const {
        Pick winner = no_pick();
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            const unsigned id = lane + 32 * j;
            if (id < n && !(taken & (1u << j))) winner = better(winner, {keys[j], id, scores[j]});
        }
        return winner;
    }

    // A bit mask, not a -infinity sentinel: even a row of all -infinity keys has distinct winners.
    TF_NC_INLINE void remove(unsigned id) { taken |= 1u << (id >> 5); }
};

TF_NC_INLINE size_t emit_tiles(XpTile* tiles, size_t index, uint32_t expert, size_t start, size_t count) {
    for (size_t offset = 0; offset < count; offset += 16) {
        const size_t left = count - offset;
        tiles[index++] = {expert, uint32_t(start + offset), uint32_t(left < 16 ? left : 16), 0};
    }
    return index;
}

// Pair full tiles relative to each expert's first tile, even when it begins at an odd tile index.
// A consumed tile returns zero. The final partial tile always keeps its scalar reduction.
TF_NC_INLINE unsigned panel_rows(const XpTile* tiles, size_t count, size_t t, size_t pairs) {
    const auto tile = tiles[t];
    if (tile.count != 16) return tile.count;
    size_t base = t;
    while (base && tiles[base - 1].expert == tile.expert) --base;
    const size_t other = base + ((t - base) ^ 1);
    if (other >= count) return 16;
    const auto next = tiles[other];
    if (next.expert != tile.expert || next.count != 16 || size_t(next.start) + 16 > pairs) return 16;
    if (other < t) return size_t(next.start) + 16 == tile.start ? 0 : 16;
    return size_t(tile.start) + 16 == next.start ? 32 : 16;
}

TF_NC_INLINE size_t gather_wave(const Bf16* x, uint32_t* where, Bf16* sorted, size_t topk, size_t k,
                               uint32_t active, size_t base, size_t lane, size_t pos) {
    while (active != 0) {
        const size_t pair = base + __builtin_ctz(active);
        if (lane == 0) where[pair] = uint32_t(pos);
        const Bf16* src = x + (pair / topk) * k;
        Bf16* dst = sorted + pos * k;
        for (size_t i = 8 * lane; i + 8 <= k; i += 256) __builtin_memcpy(dst + i, src + i, sizeof(Pack8));
        const size_t tail = (k & ~size_t(7)) + lane;
        if (tail < k) dst[tail] = src[tail];
        active &= active - 1;
        ++pos;
    }
    return pos;
}

TF_NC_INLINE Bf16 combine(const Bf16* xout, const uint32_t* where, const float* weights,
                          size_t base, size_t topk, size_t width, size_t d) {
    float sum = 0.0f;
    for (size_t p = base; p < base + topk; ++p) {
        const size_t slot = where ? where[p] : p;
        if (slot != nowhere) sum = __builtin_fmaf(weights[p], fp32(xout[slot * width + d]), sum);
    }
    return bits(sum);
}

template <unsigned Pack>
TF_NC_INLINE float variance_part(const Bf16* x, size_t dim, unsigned tid) {
    float ss = 0.0f;
    for (size_t i = size_t(tid) * Pack; i < dim; i += 256 * Pack) {
#pragma unroll
        for (size_t j = 0; j < Pack; ++j) {
            if (i + j >= dim) break;
            const float v = fp32(x[i + j]);
            ss = __builtin_fmaf(v, v, ss);
        }
    }
    return ss;
}

TF_NC_INLINE float rms_inverse(float total, size_t dim, float eps) {
    return 1.0f / sqrtf(total / float(dim) + eps);
}

TF_NC_INLINE Bf16 normalize_one(Bf16 x, float inv, Bf16 w) { return bits(fp32(x) * inv * fp32(w)); }

TF_NC_INLINE void wide_write(Bf16* p, const Bf16* update, const Bf16* extra, size_t i,
                             const WideFastArgs& a, size_t stride) {
    const float raw = fp32(update[i]);
    const float u = a.flags & 1 ? rounded(raw + fp32(extra[i])) : raw;
#pragma unroll
    for (size_t j = 0; j < 3; ++j) {
        const size_t d = j * stride;
        p[d] = bits(__builtin_fmaf(u, a.ww[j], fp32(p[d]) * a.rt[j]));
    }
}

TF_NC_INLINE Bf16 wide_mix(const Bf16* p, size_t dim, const float* f) {
    return bits(__builtin_fmaf(f[2], fp32(p[dim * 2]), __builtin_fmaf(f[1], fp32(p[dim]), f[0] * fp32(p[0]))));
}

// Each thread stages a contiguous pack from all three streams before it overwrites any stream.
template <bool Write, size_t Count, class Stream>
TF_NC_INLINE void mix_columns(Stream* p, const Bf16* update, const Bf16* extra, Bf16* y1,
                              Bf16* y2, size_t first, const WideFastArgs& a, float& ss1, float& ss2) {
    constexpr size_t bytes = Count * sizeof(Bf16);
    Bf16 streams[3 * Count], u[Count], ext[Count], one[Count], two[Count];
#pragma unroll
    for (size_t j = 0; j < 3; ++j) __builtin_memcpy(streams + j * Count, p + j * a.D, bytes);
    if constexpr (Write) {
        __builtin_memcpy(u, update + first, bytes);
        if (a.flags & 1) __builtin_memcpy(ext, extra + first, bytes);
    }
#pragma unroll
    for (size_t j = 0; j < Count; ++j) {
        Bf16* column = streams + j;
        if constexpr (Write) wide_write(column, u, ext, j, a, Count);
        one[j] = wide_mix(column, Count, a.f1);
        ss1 = __builtin_fmaf(fp32(one[j]), fp32(one[j]), ss1);
        if (a.flags & 2) {
            two[j] = wide_mix(column, Count, a.f2);
            ss2 = __builtin_fmaf(fp32(two[j]), fp32(two[j]), ss2);
        }
    }
    if constexpr (Write) {
#pragma unroll
        for (size_t j = 0; j < 3; ++j) __builtin_memcpy(p + j * a.D, streams + j * Count, bytes);
    }
    __builtin_memcpy(y1 + first, one, bytes);
    if (a.flags & 2) __builtin_memcpy(y2 + first, two, bytes);
}

template <bool Write, class Stream>
TF_NC_INLINE void mix_part(Stream* streams, const Bf16* update, const Bf16* extra, Bf16* y1, Bf16* y2,
                           size_t base, unsigned tid, const WideFastArgs& a, float& ss1, float& ss2) {
    size_t i = size_t(tid) * 8;
    for (; i + 8 <= a.D; i += 256 * 8)
        mix_columns<Write, 8>(streams + base * 3 + i, update, extra, y1, y2, base + i, a, ss1, ss2);
    for (; i < a.D; ++i)
        mix_columns<Write, 1>(streams + base * 3 + i, update, extra, y1, y2, base + i, a, ss1, ss2);
}

}  // namespace tf::nc

#undef TF_NC_INLINE
