// NemoChonk OCP MXFP4 experts. All buffers are row-major; P = rows * topk, in token then rank order.
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__)
#include "unserved.hpp"
TF_NC_TRAP(nc_router_topk, 32)
TF_NC_TRAP(nc_route_plan, 512)
TF_NC_TRAP(nc_xp_gather_x, 128)
TF_NC_TRAP(nc_xp_w1, 128)
TF_NC_TRAP(nc_xp_w2, 128)
TF_NC_TRAP(nc_xp_w1_wmma, 256)
TF_NC_TRAP(nc_xp_w2_wmma, 256)
TF_NC_TRAP(nc_xp_w1_swiglu, 256)
TF_NC_TRAP(nc_xp_w2_combine, 256)
#else
#include "mxfp4_panel.hpp"

using namespace tf::nc;

// One wave per token. A NaN key ranks first; the original sigmoid, not the biased key, sets the weight.
extern "C" __global__ void __launch_bounds__(32)
nc_router_topk(const float* logits, const float* bias, uint32_t* ids, float* weights, RouteArgs a) {
    if (a.experts > experts || a.topk > a.experts || a.topk > 32) return;
    const size_t r = blockIdx.x;
    const unsigned lane = threadIdx.x;
    RouterLane local;
    local.init(logits + r * a.experts, bias, lane, a);
    float score = 0.0f, sum = 0.0f;
    uint32_t id = nowhere;
    for (unsigned rank = 0; rank < a.topk; ++rank) {
        Pick winner = local.best(lane, a.experts);
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            winner = better(winner, {__shfl_xor(winner.key, mask, 32), __shfl_xor(winner.id, mask, 32),
                                     __shfl_xor(winner.score, mask, 32)});
        }
        if ((winner.id & 31) == lane) local.remove(winner.id);
        if (rank == lane) {
            id = winner.id;
            score = winner.score;
        }
        sum += winner.score;
    }
    if (lane < a.topk) {
        const size_t p = r * a.topk + lane;
        ids[p] = id;
        weights[p] = score * route_factor(sum, a.routed_scale);
    }
}

// One block of 512. offsets has 513 entries; ceil(P / 16) + 512 descriptors suffice without a host count read.
extern "C" __global__ void __launch_bounds__(512)
nc_route_plan(const uint32_t* ids, uint32_t* offsets, XpTile* tiles, uint32_t* n_tiles, XpArgs a) {
    __shared__ uint32_t histogram[experts];
    __shared__ uint2 totals[16];
    const unsigned e = threadIdx.x;
    const unsigned lane = e & 31, wave = e >> 5;
    const size_t pairs = size_t(a.rows) * a.topk;
    if (pairs > UINT32_MAX) return;
    histogram[e] = 0;
    __syncthreads();
    for (size_t p = e; p < pairs; p += experts) {
        const uint32_t id = ids[p];
        if (id < experts) atomicAdd(histogram + id, 1u);
    }
    __syncthreads();

    const uint32_t count = histogram[e];
    const uint32_t chunks = uint32_t((size_t(count) + 15) / 16);
    uint32_t pos = count, tile = chunks;
#pragma unroll
    for (unsigned step = 1; step < 32; step *= 2) {
        const uint32_t prev_pos = __shfl_up(pos, step, 32);
        const uint32_t prev_tile = __shfl_up(tile, step, 32);
        if (lane >= step) {
            pos += prev_pos;
            tile += prev_tile;
        }
    }
    if (lane == 31) totals[wave] = make_uint2(pos, tile);
    __syncthreads();
    for (unsigned i = 0; i < wave; ++i) {
        pos += totals[i].x;
        tile += totals[i].y;
    }
    if (e == experts - 1) {
        offsets[experts] = pos;
        *n_tiles = tile;
    }
    const size_t start = pos - count;
    offsets[size_t(e)] = uint32_t(start);
    emit_tiles(tiles, tile - chunks, e, start, count);
}

// 128 blocks of 128. Each wave visits one expert's pairs in increasing order and copies eight BF16 per lane.
extern "C" __global__ void __launch_bounds__(128)
nc_xp_gather_x(const Bf16* x, const uint32_t* ids, const uint32_t* offsets, uint32_t* where,
               Bf16* x_sorted, XpArgs a) {
    const size_t e = size_t(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const size_t lane = threadIdx.x & 31;
    const size_t pairs = size_t(a.rows) * a.topk;
    if (e >= experts || pairs > UINT32_MAX) return;
    size_t pos = offsets[e];
    const size_t end = offsets[e + 1];
    for (size_t base = 0; base < pairs && (e == 0 || pos < end); base += 32) {
        const size_t p = base + lane;
        const uint32_t id = p < pairs ? ids[p] : nowhere;
        if (e == 0 && p < pairs && id >= experts) where[p] = nowhere;
        const uint32_t active = tf::subwave_ballot(id == e);
        pos = gather_wave(x, where, x_sorted, a.topk, a.K, active, base, lane, pos);
    }
}

namespace {

template <bool First>
__device__ __forceinline__ MxMatrix matrix(ExpertPtrs e) {
    return First ? MxMatrix{e.w1p, e.w1s} : MxMatrix{e.w2p, e.w2s};
}

template <bool First, unsigned Rows>
__device__ __forceinline__ void grouped(const Bf16* x, MxRow w, DecodeGroup group, Bf16* y,
                                         size_t col, unsigned lane, float scale) {
    constexpr unsigned K = First ? 768 : 4096, N = First ? 4096 : 768;
    constexpr unsigned width = First ? 8 : 32;
    const Bf16* inputs[Rows];
#pragma unroll
    for (unsigned i = 0; i < Rows; ++i) {
        const size_t p = group.at(i);
        inputs[i] = x + (First ? p / 10 : p) * K;
    }
    float acc[Rows]{};
    w.batch<width, K>(inputs, lane, acc);
    // Finish all lane exchanges before any lane exits or writes an activation.
#pragma unroll
    for (unsigned i = 0; i < Rows; ++i) acc[i] = wave_sum<width>(acc[i]);
    if (lane != 0) return;
#pragma unroll
    for (unsigned i = 0; i < Rows; ++i) store(y + size_t(group.at(i)) * N + col, acc[i], scale);
}

template <bool First>
__device__ __forceinline__ void decode(const Bf16* x, const ExpertPtrs* table, const uint32_t* ids,
                                       Bf16* y, XpArgs a) {
    constexpr unsigned width = First ? 8 : 32;
    const unsigned lane = threadIdx.x % width;
    const size_t col = size_t(blockIdx.x) * (128 / width) + threadIdx.x / width;
    const size_t p = blockIdx.y;
    if (col >= a.N || p >= size_t(a.rows) * a.topk) return;
    const size_t id = ids[p];
    if (id >= experts) {
        if (lane == 0) y[p * a.N + col] = 0;
        return;
    }
    constexpr unsigned K = First ? 768 : 4096;
    const bool checkpoint = a.K == K && a.N == (First ? 4096 : 768) && a.topk == 10;
    DecodeGroup group{uint32_t(p)};
    // The checkpoint shape guarantees a full wave for each ballot over 32 verify pairs.
    if (checkpoint && a.rows >= 2 && a.rows <= 16) {
        for (unsigned base = 0; base < a.rows * 10; base += 32) {
            const unsigned i = base + (threadIdx.x & 31);
            const unsigned mask = tf::subwave_ballot(i < a.rows * 10 && ids[i] == id);
            if (group.visit(base, mask)) break;
        }
        if (!group.count) return;
    }
    const MxRow w = matrix<First>(table[id]).row(col, a.K);
    const float scale = First ? a.clamp_scale : 0.0f;
    if (!checkpoint) {
        const Bf16* input = x + (First ? p / a.topk : p) * a.K;
        const float dot = wave_sum<width>(w.partial<width>(input, a.K, lane));
        if (lane == 0) store(y + p * a.N + col, dot, scale);
        return;
    }
    if (group.count == 1) return grouped<First, 1>(x, w, group, y, col, lane, scale);
    if (group.count == 2) return grouped<First, 2>(x, w, group, y, col, lane, scale);
    if (group.count == 3) return grouped<First, 3>(x, w, group, y, col, lane, scale);
    grouped<First, 4>(x, w, group, y, col, lane, scale);
}

template <bool First>
__device__ __forceinline__ void prefill(const Bf16* x, const ExpertPtrs* table, const XpTile* tiles,
                                        const uint32_t* n_tiles, Bf16* y, XpArgs a) {
    // Grid.y covers the planner's full tile capacity, including one possible tail per expert.
    const size_t count = *n_tiles;
    const size_t t = blockIdx.y;
    if (t >= count || count > gridDim.y) return;
    const XpTile tile = tiles[t];
    const size_t start = tile.start;
    const size_t pairs = size_t(a.rows) * a.topk;
    if (tile.expert >= experts || tile.count > 16 || start + tile.count > pairs) return;
    const auto w = matrix<First>(table[tile.expert]);
    const float scale = First ? a.clamp_scale : 0.0f;
#if TF_DEVICE_WMMA_GFX11 && TF_MATRIX && TF_WAVE == 32
    using Panel = MxPanel<First>;
    if (a.K == Panel::K && a.N == Panel::N) {
        __shared__ typename Panel::Shared s;
        const auto rows = panel_rows(tiles, count, t, pairs);
        if (!rows) return;
        x += start * Panel::K;
        y += start * Panel::N;
        if (rows < 16) Panel::tail(s, x, w, y, rows, scale);
        else Panel::full(s.stripe, x, w, y, rows == 32, scale);
        return;
    }
#endif
    project_tile(x + start * a.K, w, y + start * a.N, tile.count, a.K, a.N, a.K, a.N, scale, First,
                 size_t(blockIdx.x) * 128);
}

}  // namespace

// W1 reads token rows and applies clamped squared ReLU (scale 16). Grid (ceil(N / 16), P), block 128.
extern "C" __global__ void __launch_bounds__(128)
nc_xp_w1(const Bf16* x, const ExpertPtrs* table, const uint32_t* ids, Bf16* act, XpArgs a) {
    decode<true>(x, table, ids, act, a);
}

// W2 reads pairs. Grid (ceil(N / 4), P), block 128.
extern "C" __global__ void __launch_bounds__(128)
nc_xp_w2(const Bf16* act, const ExpertPtrs* table, const uint32_t* ids, Bf16* xout, XpArgs a) {
    decode<false>(act, table, ids, xout, a);
}

// Prefill: grid (ceil(N / 128), tile capacity), block 256. Both matrices read and write sorted pairs.
extern "C" __global__ void __launch_bounds__(256)
nc_xp_w1_wmma(const Bf16* x_sorted, const ExpertPtrs* table, const XpTile* tiles, const uint32_t* n_tiles,
              Bf16* act, XpArgs a) {
    prefill<true>(x_sorted, table, tiles, n_tiles, act, a);
}

extern "C" __global__ void __launch_bounds__(256)
nc_xp_w2_wmma(const Bf16* act, const ExpertPtrs* table, const XpTile* tiles, const uint32_t* n_tiles,
              Bf16* xout, XpArgs a) {
    prefill<false>(act, table, tiles, n_tiles, xout, a);
}

// Optional paired projection epilogue. A zero W1 clamp_scale returns the unactivated BF16 projection.
extern "C" __global__ void __launch_bounds__(256)
nc_xp_w1_swiglu(const Bf16* gate, const Bf16* up, Bf16* act, uint64_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) act[i] = swiglu(gate[i], up[i]);
}

// One block of 256 per token. Decode has no inverse map. Normalize the rounded latent sum before up projection.
extern "C" __global__ void __launch_bounds__(256)
nc_xp_w2_combine(const Bf16* xout, const uint32_t* where, const float* weights, const Bf16* nw,
                 Bf16* y, XpArgs a, float eps) {
    __shared__ float part[8];
    const size_t r = blockIdx.x;
    if (r >= a.rows || a.N == 0) return;
    Bf16* out = y + r * a.N;
    float ss = 0.0f;
    for (size_t d = threadIdx.x; d < a.N; d += 256) {
        const Bf16 v = combine(xout, where, weights, r * a.topk, a.topk, a.N, d);
        out[d] = v;
        ss = __builtin_fmaf(fp32(v), fp32(v), ss);
    }
    if (!nw) return;
    const float inv = block_inverse(ss, part, a.N, eps);
    for (size_t d = threadIdx.x; d < a.N; d += 256) out[d] = normalize_one(out[d], inv, nw[d]);
}
#endif
