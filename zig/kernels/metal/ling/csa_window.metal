// tf_ling_mla_sparse_attend for windows, in three steps with its bits: every key's score side by side, a head's
// running maximum as one weight a key, then the ordered sums of the 512 latent dims on 256 simdgroups a row.

/// Keys between two heads' scores: the picked blocks and a trailing one, rounded up so that a lane may read eight.
inline uint ling_csa_room(constant LingCsaArgs& a) { return (a.budget * 4u + 4u + 255u) & ~255u; }

/// A row's keys in the order they are summed: its picked blocks, or all complete ones, then the trailing keys.
struct LingCsaKeys {
    const device bfloat* keys;
    const device uint* top;
    uint blocks, complete, count, all;
    bool picked;

    /// Where the `i`th block lies in the cache, in blocks.
    uint place(uint i) const { return i >= blocks ? complete : (picked ? top[i] : i); }
};

/// More keys than the scores have room for, or a row past the cache, give a count of ~0.
inline LingCsaKeys ling_csa_keys(constant LingCsaArgs& a, LingCsaRow mr, const device uint* top, uint picked) {
    LingCsaKeys k;
    const uint visible = mr.pos + 1u;
    k.complete = visible / 4u;
    k.picked = picked > 0u;
    k.blocks = k.picked ? picked : k.complete;
    k.count = k.blocks * 4u + (visible & 3u);
    k.all = (k.count + 3u) / 4u;
    k.keys = a.mla_cache + ulong(mr.slot) * ulong(a.slot_keys) * 576u;
    k.top = top;
    if (a.ratio != 4u || mr.pos >= a.slot_keys || k.blocks > min(a.budget, k.complete)) k.count = ~0u;
    return k;
}

// Sixteen heads against 32 keys a threadgroup, two heads a simdgroup. Grid (heads / 16, room / 32, rows).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_csa_key_scores(
    const device bfloat* q [[buffer(0)]],            // [rows, q_stride]
    const device float* qlat [[buffer(1)]],          // [rows, heads, 512]
    const device LingCsaRow* mrows [[buffer(2)]],    // [rows]
    const device uint* top_blocks [[buffer(3)]],     // [rows, budget]
    const device uint* top_counts [[buffer(4)]],     // [rows]
    device float* scores [[buffer(5)]],              // [rows, heads, room]
    constant LingCsaArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg.z, head = (tg.x * 8u + sg) * 2u, first = tg.y * 8u;
    if (row >= a.rows || head >= a.heads) return;
    const LingCsaKeys keys = ling_csa_keys(a, mrows[row], top_blocks + ulong(row) * a.budget, top_counts[row]);
    if (keys.count == ~0u) return;
    // Each lane holds 16 latent dims and 2 rope dims, as in tf_ling_mla_sparse_attend.
    float4 qv[2][4];
    float2 qr[2];
#pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
        const uint at = min(head + h, a.heads - 1u);
        const device float4* ql = (const device float4*)(qlat + (ulong(row) * a.heads + at) * 512u + lane * 16u);
        qv[h][0] = ql[0]; qv[h][1] = ql[1]; qv[h][2] = ql[2]; qv[h][3] = ql[3];
        qr[h] = float2(*(const device bfloat2*)(q + ulong(row) * a.q_stride + at * 192u + 128u + lane * 2u));
    }
    device float* out = scores + (ulong(row) * a.heads + head) * ling_csa_room(a);
    for (uint b = first; b < min(first + 8u, keys.all); ++b) {
        const device bfloat* kb = keys.keys + ulong(keys.place(b)) * 2304u;
        bfloat4 k[4][4];
        bfloat2 kr[4];
#pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const device bfloat4* kt = (const device bfloat4*)(kb + t * 576u + lane * 16u);
            k[t][0] = kt[0]; k[t][1] = kt[1]; k[t][2] = kt[2]; k[t][3] = kt[3];
            kr[t] = *(const device bfloat2*)(kb + t * 576u + 512u + lane * 2u);
        }
        float4 s[2];
#pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            float dot[2] = {0.0f, 0.0f};
#pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                const float key = float(k[t][j >> 2][j & 3u]);
                dot[0] = fma(qv[0][j >> 2][j & 3u], key, dot[0]);
                dot[1] = fma(qv[1][j >> 2][j & 3u], key, dot[1]);
            }
#pragma clang loop unroll(full)
            for (uint h = 0u; h < 2u; ++h) {
                dot[h] = fma(qr[h].x, float(kr[t].x), dot[h]);
                dot[h] = fma(qr[h].y, float(kr[t].y), dot[h]);
                s[h][t] = simd_sum(dot[h]) * a.mla_scale;
            }
        }
        if (lane < 2u && head + lane < a.heads) *(device float4*)(out + lane * ling_csa_room(a) + b * 4u) = s[lane];
    }
}

// The two factors of a key's step are exp(old max - new max) and exp(s - new max), and one of them is always 1:
// the other one is kept, negative when it is the first. Grid (heads, rows), a simdgroup a head.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ling_csa_key_weights(
    const device float* scores [[buffer(0)]],        // [rows, heads, room]
    const device LingCsaRow* mrows [[buffer(1)]],    // [rows]
    const device uint* top_blocks [[buffer(2)]],     // [rows, budget]
    const device uint* top_counts [[buffer(3)]],     // [rows]
    device float* weights [[buffer(4)]],             // [rows, room, heads]
    constant LingCsaArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg.y, head = tg.x, room = ling_csa_room(a);
    if (row >= a.rows || head >= a.heads) return;
    const uint count = ling_csa_keys(a, mrows[row], top_blocks + ulong(row) * a.budget, top_counts[row]).count;
    if (count == ~0u) return;
    const uint span = (count + 255u) / 256u * 8u, from = lane * span; // keys a lane
    const device float4* s = (const device float4*)(scores + (ulong(row) * a.heads + head) * room + from);
    device float* w = weights + ulong(row) * room * a.heads + ulong(from) * a.heads + head;
    float top = -INFINITY;
    for (uint i = 0u; i < span && from + i < count; i += 8u) {
        const float4 v[2] = {s[i / 4u], s[i / 4u + 1u]};
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) top = from + i + j < count ? max(top, v[j >> 2][j & 3u]) : top;
    }
    // the maximum of all keys before this lane's
    float m = simd_shuffle_up(top, 1);
    if (lane == 0u) m = -INFINITY;
#pragma clang loop unroll(full)
    for (uint d = 1u; d < 32u; d <<= 1u) {
        const float before = simd_shuffle_up(m, ushort(d));
        m = lane >= d ? max(m, before) : m;
    }
    for (uint i = 0u; i < span && from + i < count; i += 8u) {
        const float4 v[2] = {s[i / 4u], s[i / 4u + 1u]};
        float x[8];
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float score = v[j >> 2][j & 3u], e = precise::exp(-abs(m - score));
            x[j] = as_type<float>((as_type<uint>(e) & 0x7FFFFFFFu) | (score > m ? 0x80000000u : 0u));
            m = max(m, score);
        }
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j)
            if (from + i + j < count) w[ulong(i + j) * a.heads] = x[j];
    }
}

/// Four blocks of a simdgroup's four dims, and a head's weights for them.
struct LingCsaStep {
    bfloat4 k[16];
    float w[16];
};

// 32 heads a simdgroup, four latent dims each, key after key. Grid (16, heads / 32, rows), eight simdgroups.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_csa_key_sums(
    const device float* weights [[buffer(0)]],       // [rows, room, heads]
    const device LingCsaRow* mrows [[buffer(1)]],    // [rows]
    const device uint* top_blocks [[buffer(2)]],     // [rows, budget]
    const device uint* top_counts [[buffer(3)]],     // [rows]
    device float* olat [[buffer(4)]],                // [rows, heads, 512]
    constant LingCsaArgs& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg.z, head = tg.y * 32u + lane, dims = (tg.x * 8u + sg) * 4u;
    if (row >= a.rows || dims >= 512u || tg.y * 32u >= a.heads) return;
    const bool live = head < a.heads;
    const LingCsaKeys keys = ling_csa_keys(a, mrows[row], top_blocks + ulong(row) * a.budget, top_counts[row]);
    device float4* out = (device float4*)(olat + (ulong(row) * a.heads + head) * 512u + dims);
    if (keys.count == ~0u) {
        if (live) *out = NAN;
        return;
    }
    const device float* w = weights + ulong(row) * ling_csa_room(a) * a.heads + (live ? head : 0u);
    // Reads take longer than sums: a step's keys are on their way while the step before it is summed, and where
    // its blocks lie is known a step earlier still.
    const uint last = keys.all - 1u, heads = a.heads;
    auto find = [&](uint b) {
        return uint4(keys.place(min(b, last)), keys.place(min(b + 1u, last)), keys.place(min(b + 2u, last)), keys.place(min(b + 3u, last)));
    };
    auto fetch = [&](uint b, uint4 at) {
        LingCsaStep s;
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const device bfloat* kb = keys.keys + ulong(at[i]) * 2304u + dims;
            const device float* wb = w + ulong(min(b + i, last)) * 4u * heads;
#pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                s.k[i * 4u + t] = *(const device bfloat4*)(kb + t * 576u);
                s.w[i * 4u + t] = wb[t * heads];
            }
        }
        return s;
    };
    float4 o = 0.0f;
    float l = 0.0f;
    uint4 at = find(4u);
    LingCsaStep now = fetch(0u, find(0u));
    for (uint b = 0u; b < keys.all; b += 4u) {
        const uint4 after = find(b + 8u);
        const LingCsaStep next = fetch(b + 4u, at);
#pragma clang loop unroll(full)
        for (uint t = 0u; t < 16u; ++t) {
            if (b * 4u + t >= keys.count) break;
            const bool rises = (as_type<uint>(now.w[t]) >> 31) != 0u;
            const float decay = rises ? -now.w[t] : 1.0f, p = rises ? 1.0f : now.w[t];
            l = fma(l, decay, p);
            o = fma(o, float4(decay), p * float4(now.k[t]));
        }
        now = next;
        at = after;
    }
    if (live) *out = o * (l > 0.0f ? 1.0f / l : 0.0f);
}
