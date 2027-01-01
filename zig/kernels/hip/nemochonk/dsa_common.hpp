#pragma once

#include "gdp_dsa_math.hpp"
#include "../quant/e4m3_decode.hpp"

namespace tf::nc::dsa {
constexpr unsigned width = 256, heads = 16, ix_width = 128, ix_heads = 4;
constexpr unsigned stripes = 64, top = 2048;
constexpr float attn_scale = 1.f / 16;
constexpr float weight_scale = 0.04419417382415922f;

struct Row {
    uint32_t slot, pos, anc_mask, base_pos;
};

struct Args {
    uint32_t rows, slot_keys, topk, use_sparse, splits, qkv_stride, has_ix, row_base, n_heads;
};

// All four query heads share one key. The served mode (2) keeps all BF16 bits, including after compaction.
constexpr unsigned ix_bf16 = 2;
struct Bf16IndexKey {
    bf values[ix_width];
};

// Packed mode (1) is only for the original kernel ABI, not the native serving layout.
struct IndexKey {
    uint8_t bytes[ix_width];
    float scale;
};
// Byte positions passed by nemochonk/hip/abi.zig.
static_assert(sizeof(Bf16IndexKey) == 256 && alignof(Bf16IndexKey) == 2);
static_assert(offsetof(Bf16IndexKey, values) == 0);
static_assert(sizeof(Row) == 16 && alignof(Row) == 4);
static_assert(offsetof(Row, slot) == 0 && offsetof(Row, pos) == 4 && offsetof(Row, anc_mask) == 8 &&
              offsetof(Row, base_pos) == 12);
static_assert(sizeof(Args) == 36 && alignof(Args) == 4);
static_assert(offsetof(Args, rows) == 0 && offsetof(Args, slot_keys) == 4 && offsetof(Args, topk) == 8 &&
              offsetof(Args, use_sparse) == 12 && offsetof(Args, splits) == 16 && offsetof(Args, qkv_stride) == 20 &&
              offsetof(Args, has_ix) == 24 && offsetof(Args, row_base) == 28 && offsetof(Args, n_heads) == 32);
static_assert(sizeof(IndexKey) == 132 && offsetof(IndexKey, scale) == ix_width);
static_assert(2 * width * sizeof(bf) == 1024);

NC_INLINE size_t entry(Row row, size_t capacity, size_t key) { return size_t(row.slot) * capacity + key; }

NC_INLINE bool visible(Row row, unsigned key) {
    if (key > row.pos) return false;
    if (!row.anc_mask || key < row.base_pos) return true;
    const unsigned bit = key - row.base_pos;
    return bit < 32 && ((row.anc_mask >> bit) & 1u);
}

// A valid tree mask names the current node and its ancestors, never an uncommitted sibling.
NC_INLINE unsigned visible_count(Row row) {
    return row.anc_mask ? row.base_pos + __builtin_popcount(row.anc_mask) : row.pos + 1;
}

NC_INLINE unsigned key_at(Row row, unsigned logical) {
    if (!row.anc_mask || logical < row.base_pos) return logical;
    uint32_t bits = row.anc_mask;
    for (unsigned i = row.base_pos; i < logical; ++i) bits &= bits - 1;
    return row.base_pos + __builtin_ctz(bits);
}

// Sum the four wave partials left to right, then normalize over the complete key.
NC_INLINE float index_mean(const float* p) { return (p[0] + p[1] + p[2] + p[3]) * (1.f / ix_width); }

NC_INLINE float index_norm(float diff, float var, bf weight, bf bias) {
    return round_bf(fmaf(diff * inv_sqrt(var + 1e-6f), unpack(weight), unpack(bias)));
}

NC_INLINE float index_scale(float amax) {
    const float s = fmaxf(amax, 1e-10f) * (1.f / 448.f);
    const uint32_t bits = __builtin_bit_cast(uint32_t, s);
    const uint32_t exp = (bits >> 23) + ((bits & 0x7fffff) != 0);
    return __builtin_bit_cast(float, (exp > 254 ? 254u : exp) << 23);
}

// OCP E4M3FN, saturating to the largest finite magnitude. Preserve the sign of a rounded zero.
NC_INLINE uint8_t quantize(float x) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, x);
    const unsigned sign = (bits >> 24) & 128;
    const float ax = fabsf(x);
    if (ax != ax) return 127;
    if (ax >= 448.f) return uint8_t(sign | 126);
    if (ax < 0x1p-6f) return uint8_t(sign | unsigned(rintf(ax * 512.f)));
    const uint32_t raw = (bits & 0x7fffffffu) - (120u << 23);
    return uint8_t(sign | ((raw + 0x7ffffu + ((raw >> 20) & 1u)) >> 20));
}

NC_INLINE float decode_byte(unsigned b) { return tf::rocm::e4m3_to_f32_branchless(b); }

NC_INLINE void load_key(const IndexKey* ix, size_t key, unsigned lane, unsigned mode, float* k) {
    if (mode == ix_bf16) {
        bf raw[4];
        __builtin_memcpy(raw, reinterpret_cast<const Bf16IndexKey*>(ix)[key].values + size_t(lane) * 4, sizeof(raw));
        for (unsigned i = 0; i < 4; ++i) k[i] = unpack(raw[i]);
    } else {
        const IndexKey& record = ix[key];
        uint32_t word;
        __builtin_memcpy(&word, record.bytes + size_t(lane) * 4, sizeof(word));
        for (unsigned i = 0; i < 4; ++i) k[i] = decode_byte((word >> (8 * i)) & 255) * record.scale;
    }
}

NC_INLINE float index_dot4(const float* q, const float* k) {
    return ((q[0] * k[0] + q[1] * k[1]) + q[2] * k[2]) + q[3] * k[3];
}

NC_INLINE float weighted(float total, float weight, float dot) {
    return dot > 0.f ? fmaf(weight, dot, total) : total;
}

NC_INLINE uint32_t ordered(float value) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, value);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

NC_INLINE unsigned digit(uint32_t key, unsigned pass) { return key >> (24 - 8 * pass) & 255u; }

// Four descending IEEE radix bins identify the threshold. Only its first quota occurrences are retained.
struct Cut {
    uint32_t prefix, quota;

    NC_INLINE bool matches(uint32_t key, unsigned pass) const {
        return (key & ~(0xffffffffu >> (8 * pass))) == prefix;
    }

    NC_INLINE void select(const uint32_t* hist, unsigned pass) {
        for (int i = 255; i >= 0; --i) {
            if (hist[i] >= quota) {
                prefix |= uint32_t(i) << (24 - 8 * pass);
                break;
            }
            quota -= hist[i];
        }
    }

    NC_INLINE bool take(uint32_t key, unsigned equal) const {
        return key > prefix || (key == prefix && equal < quota);
    }

    NC_INLINE unsigned offset(unsigned above, unsigned equal) const {
        return above + (equal < quota ? equal : quota);
    }
};

struct Part { unsigned begin, end; };

NC_INLINE Part part(unsigned count, unsigned id, unsigned parts) {
    const unsigned span = (count + parts - 1) / parts;
    const unsigned first = span * id;
    return {first < count ? first : count, first + span < count ? first + span : count};
}

struct Factors {
    float past, next;
    NC_INLINE float mix(float acc, float value) const { return fmaf(acc, past, next * value); }
};

struct Softmax {
    float m = -INFINITY, l = 0.f;

    NC_INLINE Factors add(float score) {
        const float peak = fmaxf(m, score);
        const Factors f{m == -INFINITY ? 0.f : expf(m - peak), expf(score - peak)};
        l = fmaf(l, f.past, f.next);
        m = peak;
        return f;
    }
};

// The order here is the logical part number, never workgroup completion order.
NC_INLINE float merge(const float* partial, unsigned parts, size_t col) {
    float peak = -INFINITY;
    for (size_t s = 0; s < parts; ++s) peak = fmaxf(peak, partial[s * (width + 2) + width]);
    float acc = 0.f, sum = 0.f;
    for (size_t s = 0; s < parts; ++s) {
        const float* p = partial + s * (width + 2);
        if (p[width + 1] > 0.f) {
            const float scale = expf(p[width] - peak);
            acc = fmaf(p[col], scale, acc);
            sum = fmaf(p[width + 1], scale, sum);
        }
    }
    return sum > 0.f ? acc / sum : 0.f;
}
}  // namespace tf::nc::dsa
