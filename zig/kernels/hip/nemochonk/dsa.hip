// NemoChonk NoPE MQA. KV entries and indexer records are separate allocations with the same physical key.
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__)
#include "unserved.hpp"
TF_NC_TRAP(tf_nc_dsa_kv_ix_write, 256)
TF_NC_TRAP(tf_nc_dsa_ix_scores, 128)
TF_NC_TRAP(tf_nc_dsa_kv_compact, 256)
TF_NC_TRAP(tf_nc_dsa_mqa_direct, 256)
TF_NC_TRAP(tf_nc_dsa_mqa_prefill, 256)
TF_NC_TRAP(tf_nc_dsa_mqa_attend, 256)
TF_NC_TRAP(tf_nc_dsa_mqa_merge, 256)
TF_NC_TRAP(tf_nc_dsa_ix_topk, 256)
TF_NC_TRAP(tf_nc_dsa_ix_topk_init, 256)
TF_NC_TRAP(tf_nc_dsa_ix_topk_hist, 256)
TF_NC_TRAP(tf_nc_dsa_ix_topk_pick, 256)
TF_NC_TRAP(tf_nc_dsa_ix_topk_count, 256)
TF_NC_TRAP(tf_nc_dsa_ix_topk_scatter, 256)
#else
#include "dsa_common.hpp"
#include "dsa_select.hpp"

namespace tf::nc::dsa {
// Grid (rows), block 256. QKV is [16*256 Q, 256 K, 256 V, optional 128 IX] in BF16.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_dsa_kv_ix_write(const bf* qkv, bf* kv, const bf* ln_w, const bf* ln_b, IndexKey* ix,
                      const Row* rows, Args a) {
    // Separate partials keep faster waves from overwriting the preceding reduction's inputs.
    __shared__ float part_sum[4], part_var[4], part_max[4];
    const size_t r = blockIdx.x, t = threadIdx.x;
    const unsigned sg = tf::subwave_id(threadIdx.x), lane = t & 31;
    if (r >= a.rows) return;
    const Row row = rows[r];
    const size_t id = entry(row, a.slot_keys, row.pos);
    const bf* src = qkv + r * a.qkv_stride + size_t(a.n_heads) * width;
    bf* dst = kv + id * (2 * width);
    dst[t] = src[t];
    dst[width + t] = src[width + t];
    if (!a.has_ix) return;

    float x = 0.f;
    if (t < ix_width) {
        x = unpack(src[2 * width + t]);
        const float sum = wave_sum(x);
        if (lane == 0) part_sum[sg] = sum;
    }
    __syncthreads();
    float diff = 0.f;
    if (t < ix_width) {
        diff = x - index_mean(part_sum);
        const float v = wave_sum(diff * diff);
        if (lane == 0) part_var[sg] = v;
    }
    __syncthreads();
    float norm = 0.f;
    if (t < ix_width) {
        norm = index_norm(diff, index_mean(part_var), ln_w[t], ln_b[t]);
        if (a.has_ix == ix_bf16) {
            reinterpret_cast<Bf16IndexKey*>(ix)[id].values[t] = pack(norm);
        } else {
            const float mx = wave_max(fabsf(norm));
            if (lane == 0) part_max[sg] = mx;
        }
    }
    if (a.has_ix == ix_bf16) return;
    __syncthreads();
    if (t < ix_width) {
        const float mx = fmaxf(fmaxf(part_max[0], part_max[1]), fmaxf(part_max[2], part_max[3]));
        const float scale = index_scale(mx);
        ix[id].bytes[t] = quantize(norm * (1.f / scale));
        if (t == 0) ix[id].scale = scale;
    }
}

// Keep the wave_sum XOR tree. Only the first exchange crosses a 16-lane DPP row.
template <unsigned Mask>
NC_INLINE float row_xor(float x) {
    const int bits = __builtin_bit_cast(int, x);
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(bits, 0x160 + Mask, 15, 15, false));
}

NC_INLINE float index_score(const float (&q)[ix_heads][4], const float* weight, const float* k) {
    float total = 0.f;
#pragma unroll
    for (unsigned h = 0; h < ix_heads; ++h) {
        float dot = index_dot4(q[h], k);
        dot += __shfl_xor(dot, 16, 32);
        dot += row_xor<8>(dot);
        dot += row_xor<4>(dot);
        dot += row_xor<2>(dot);
        dot += row_xor<1>(dot);
        total = weighted(total, weight[h], dot);
    }
    return total;
}

// Each octet scores two keys. Lane c folds XOR 16 then 8 locally over original lanes c + {0, 8, 16, 24}.
NC_INLINE void prefix_scores(const bf* q_ix, const bf* w_ix, const IndexKey* ix, Row row, Args a, size_t r,
                             size_t start, unsigned lane, float* scores) {
    const unsigned col = lane & 7;
    const size_t key = start + (lane & 24);
    float query[ix_heads][4][4], weight[ix_heads];
#pragma unroll
    for (unsigned h = 0; h < ix_heads; ++h) {
        const size_t src = r * ix_heads + h;
        weight[h] = unpack(w_ix[src]) * weight_scale;
#pragma unroll
        for (unsigned p = 0; p < 4; ++p)
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                query[h][p][i] = unpack(q_ix[src * ix_width + (col + p * 8) * 4 + i]);
    }
    float keys[2][4][4];
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const size_t id = entry(row, a.slot_keys, key + 4 * i);
#pragma unroll
        for (unsigned p = 0; p < 4; ++p) load_key(ix, id, col + p * 8, ix_bf16, keys[i][p]);
    }
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        float total = 0.f;
#pragma unroll
        for (unsigned h = 0; h < ix_heads; ++h) {
            float d[4];
#pragma unroll
            for (unsigned p = 0; p < 4; ++p) d[p] = index_dot4(query[h][p], keys[i][p]);
            float dot = (d[0] + d[2]) + (d[1] + d[3]);
            dot += row_xor<4>(dot);
            dot += row_xor<2>(dot);
            dot += row_xor<1>(dot);
            total = weighted(total, weight[h], dot);
        }
        if (col == 0) scores[key + 4 * i] = total;
    }
}

// Grid (ceil(active_len/32), sub_rows), block 128. Each wave reuses its four queries across eight keys.
extern "C" __global__ void __launch_bounds__(128)
tf_nc_dsa_ix_scores(const bf* q_ix, const bf* w_ix, const IndexKey* ix, const Row* rows, float* scores, Args a) {
    const size_t local = blockIdx.y, r = size_t(a.row_base) + local;
    if (local >= a.rows) return;
    const Row row = rows[r];
    const unsigned lane = threadIdx.x & 31, wave = tf::subwave_id(threadIdx.x);
    const size_t start = size_t(blockIdx.x) * 32 + wave;
    if (start > row.pos || visible_count(row) <= a.topk) return;

    // Never prefetch beyond the visible prefix. Tree nodes and partial tiles need individual key checks.
    const size_t last = start + 28;
    if (a.has_ix == ix_bf16 && last <= row.pos && (!row.anc_mask || last < row.base_pos)) {
        prefix_scores(q_ix, w_ix, ix, row, a, r, start, lane, scores + local * a.slot_keys);
        return;
    }
    float query[ix_heads][4], weight[ix_heads];
#pragma unroll
    for (unsigned h = 0; h < ix_heads; ++h) {
        const size_t q = r * ix_heads + h;
        weight[h] = unpack(w_ix[q]) * weight_scale;
        for (unsigned i = 0; i < 4; ++i) query[h][i] = unpack(q_ix[q * ix_width + lane * 4 + i]);
    }
#pragma nounroll
    for (size_t j = start; j < start + 32 && j <= row.pos; j += 4) {
        float total = -INFINITY;
        if (visible(row, j)) {
            float k[4];
            load_key(ix, entry(row, a.slot_keys, j), lane, a.has_ix, k);
            total = index_score(query, weight, k);
        }
        if (lane == 0) scores[local * a.slot_keys + j] = total;
    }
}

// One block of 256 per accepted tree. Gather before publishing, including for overlapping source and target slots.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_dsa_kv_compact(bf* kv, IndexKey* ix, uint32_t slot, uint32_t slot_keys, uint32_t base,
                     uint32_t kept, uint64_t keep_path, uint32_t has_ix) {
    __shared__ bf saved[16][2 * width];
    __shared__ uint8_t keys[16][sizeof(Bf16IndexKey)];
    const size_t bytes = has_ix == ix_bf16 ? sizeof(Bf16IndexKey) : sizeof(IndexKey);
    uint8_t* data = reinterpret_cast<uint8_t*>(ix);
    const size_t t = threadIdx.x, first = size_t(slot) * slot_keys + base;
    if (kept > 16) return;
    for (size_t i = 0; i < kept; ++i) {
        const size_t src = first + ((keep_path >> (4 * i)) & 15u);
        saved[i][t] = kv[src * (2 * width) + t];
        saved[i][width + t] = kv[src * (2 * width) + width + t];
        if (has_ix && t < bytes) keys[i][t] = data[src * bytes + t];
    }
    __syncthreads();
    for (size_t i = 0; i < kept; ++i) {
        const size_t dst = first + i;
        kv[dst * (2 * width) + t] = saved[i][t];
        kv[dst * (2 * width) + width + t] = saved[i][width + t];
        if (has_ix && t < bytes) data[dst * bytes + t] = keys[i][t];
    }
}

namespace {
// Each wave loads one complete KV pair. The last dimension maps packed BF16 pairs to the 32 LDS banks.
template <unsigned Tile>
struct Keys {
    uint32_t pairs[Tile][8][32];

    NC_INLINE void load(const bf* kv, const uint32_t* idx, Row row, Args a, size_t r, unsigned start,
                        unsigned count, bool sparse, unsigned wave, unsigned lane) {
#pragma unroll
        for (unsigned i = 0; i < Tile; i += 8) {
            const unsigned j = wave + i;
            if (j >= count) continue;
            const size_t logical = size_t(start) + j;
            const unsigned key = sparse ? idx[r * a.topk + logical] : key_at(row, logical);
            const bf* src = kv + entry(row, a.slot_keys, key) * (2 * width) + size_t(lane) * 8;
            uint32_t packed[8];
            __builtin_memcpy(packed, src, 16);
            __builtin_memcpy(packed + 4, src + width, 16);
#pragma unroll
            for (unsigned k = 0; k < 8; ++k) pairs[j][k][lane] = packed[k];
        }
    }

    NC_INLINE void read(unsigned j, unsigned lane, float* k, float* v) const {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned kw = pairs[j][i][lane], vw = pairs[j][i + 4][lane];
            k[2 * i] = unpack(bf(kw));
            k[2 * i + 1] = unpack(bf(kw >> 16));
            v[2 * i] = unpack(bf(vw));
            v[2 * i + 1] = unpack(bf(vw >> 16));
        }
    }
};

// Two heads per wave, eight coordinates per lane. Tiling changes the loads, not the dot or softmax order.
template <unsigned Tile, bool Split>
NC_INLINE void attention(const bf* qkv, const bf* kv, const Row* rows, const uint32_t* idx, bf* out,
                         float* partial, Args a) {
    __shared__ Keys<Tile> keys;
    const size_t r = Split ? blockIdx.y : blockIdx.x;
    const unsigned id = Split ? blockIdx.x : 0, parts = Split ? a.splits : 1;
    const unsigned wave = tf::subwave_id(threadIdx.x), lane = threadIdx.x & 31;
    if (r >= a.rows || id >= parts || a.n_heads != heads) return;
    const Row row = rows[r];
    const unsigned n = visible_count(row);
    const bool sparse = a.use_sparse && n > a.topk;
    const Part range = part(sparse ? a.topk : n, id, parts);
    const size_t h0 = 2 * wave;
    float q[2][8], acc[2][8]{};
    Softmax state[2]{};
#pragma unroll
    for (unsigned h = 0; h < 2; ++h) {
        const bf* src = qkv + r * a.qkv_stride + (h0 + h) * width + size_t(lane) * 8;
        for (unsigned i = 0; i < 8; ++i) q[h][i] = unpack(src[i]) * attn_scale;
    }
    for (unsigned start = range.begin; start < range.end; start += Tile) {
        const unsigned count = range.end - start < Tile ? range.end - start : Tile;
        keys.load(kv, idx, row, a, r, start, count, sparse, wave, lane);
        __syncthreads();
#pragma nounroll
        for (unsigned j = 0; j < count; ++j) {
            float k[8], v[8], dot[2]{};
            keys.read(j, lane, k, v);
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) dot[h] = fmaf(q[h][i], k[i], dot[h]);
            }
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const Factors f = state[h].add(wave_sum(dot[h]));
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) acc[h][i] = f.mix(acc[h][i], v[i]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned h = 0; h < 2; ++h) {
        const size_t row_head = r * heads + h0 + h, col = size_t(lane) * 8;
        if constexpr (Split) {
            float* dst = partial + (row_head * parts + id) * (width + 2);
            for (unsigned i = 0; i < 8; ++i) dst[col + i] = acc[h][i];
            if (lane == 0) {
                dst[width] = state[h].m;
                dst[width + 1] = state[h].l;
            }
        } else {
            const float inv = state[h].l > 0.f ? 1.f / state[h].l : 0.f;
            for (unsigned i = 0; i < 8; ++i) out[row_head * width + col + i] = pack(acc[h][i] * inv);
        }
    }
}
}  // namespace

// Direct and prefill: grid (rows), block 256. Both retain FP32 softmax weights through the final BF16 store.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_dsa_mqa_direct(const bf* qkv, const bf* kv, const Row* rows, const uint32_t* idx, bf* out, Args a) {
    attention<8, false>(qkv, kv, rows, idx, out, nullptr, a);
}

extern "C" __global__ void __launch_bounds__(256)
tf_nc_dsa_mqa_prefill(const bf* qkv, const bf* kv, const Row* rows, const uint32_t* idx, bf* out, Args a) {
    attention<16, false>(qkv, kv, rows, idx, out, nullptr, a);
}

// Grid (splits, rows), block 256. Keep splits fixed for plain and speculative decode, including empty tails.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_dsa_mqa_attend(const bf* qkv, const bf* kv, const Row* rows, const uint32_t* idx, float* partial, Args a) {
    attention<8, true>(qkv, kv, rows, idx, nullptr, partial, a);
}

// Grid (16, rows), block 256. Part records contain [256 numerator coordinates, maximum, denominator].
extern "C" __global__ void __launch_bounds__(256)
tf_nc_dsa_mqa_merge(const float* partial, bf* out, Args a) {
    const size_t h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
    if (r >= a.rows || h >= heads) return;
    const size_t row_head = r * heads + h;
    out[row_head * width + t] = pack(merge(partial + row_head * a.splits * (width + 2), a.splits, t));
}
}  // namespace tf::nc::dsa
#endif
