#pragma once

#include "decode/anchor.hpp"

namespace tf {
namespace rocm {

// Deferred anchor GDN step for DK = 128: replays prev_n accepted rows on S_anchor, stores S_committed once,
__device__ __forceinline__ void gdn_anchor_128_body(const float* __restrict__ q, float* __restrict__ y, AnchorRound r,
                                                    int li, int slot, int slots, int key_heads, int value_heads,
                                                    int dv, int max_window, bool flush_only) {
    constexpr int DK = 128;
    constexpr int ROWS = 8;
    constexpr int STEPS = 16;
    constexpr int SPAN = 4;
    constexpr int WIDTH = 32 * ROWS;

    const int length = flush_only ? 0 : r.count[slot];
    const int prev_n = r.prev_n[slot];
    if (length == 0 && prev_n <= 0) return;

    const int lane = threadIdx.x;
    const int local = threadIdx.y;
    const int row = blockIdx.x * ROWS + local;
    const int head = blockIdx.y;
    if (row >= dv) return;
    const int key_head = head / (value_heads / key_heads);
    const int tid = local * 32 + lane;

    __shared__ float ks[STEPS][DK];
    __shared__ float qs[STEPS][DK];
    __shared__ float gs[STEPS];
    __shared__ float bs[STEPS];
    __shared__ float vs[STEPS][ROWS];

    const AnchorSlot as = r.layer_slots[static_cast<size_t>(li) * slots + slot];
    float* state = reinterpret_cast<float*>(as.state);
    const size_t state_row = (static_cast<size_t>(head) * dv + row) * DK;
    __attribute__((address_space(1))) float* gstate =
        (__attribute__((address_space(1))) float*)(state + state_row);

    float s[SPAN];
#pragma unroll
    for (int i = 0; i < SPAN; ++i) s[i] = __builtin_nontemporal_load(gstate + lane + i * 32);

    const size_t kw = static_cast<size_t>(key_heads) * DK;
    const size_t vw = static_cast<size_t>(value_heads) * dv;
    const size_t vh = static_cast<size_t>(value_heads);

    // Phase 1: replay prev_n accepted rows from prev_kept onto S_anchor.
    if (prev_n > 0) {
        const float* pk = reinterpret_cast<const float*>(as.prev_kept);
        const float* pv = pk + static_cast<size_t>(max_window) * kw;
        const float* pg = pv + static_cast<size_t>(max_window) * vw;
        const float* pb = pg + static_cast<size_t>(max_window) * vh;
        const int* pidx = r.prev_idx + static_cast<size_t>(slot) * max_window;
        const int nvec = prev_n * (DK / 4);
        for (int i = tid; i < nvec; i += WIDTH) {
            const int elem = i * 4;
            const int step = elem / DK;
            const int col = elem - step * DK;
            const int src_row = pidx[step];
            const size_t at = (static_cast<size_t>(src_row) * key_heads + key_head) * DK + col;
            const float4 key = *reinterpret_cast<const float4*>(pk + at);
            ks[step][col] = key.x;
            ks[step][col + 1] = key.y;
            ks[step][col + 2] = key.z;
            ks[step][col + 3] = key.w;
        }
        for (int i = tid; i < prev_n; i += WIDTH) {
            const int src_row = pidx[i];
            const size_t step = static_cast<size_t>(src_row) * vh + head;
            gs[i] = pg[step];
            bs[i] = pb[step];
        }
        for (int i = tid; i < prev_n * ROWS; i += WIDTH) {
            const int step = i / ROWS;
            const int which = i - step * ROWS;
            const int src_row = pidx[step];
            vs[step][which] = pv[(static_cast<size_t>(src_row) * vh + head) * dv + blockIdx.x * ROWS + which];
        }
        __syncthreads();
        for (int tt = 0; tt < prev_n; ++tt) {
            const float decay = gs[tt];
            const float step_beta = bs[tt];
            const float value = vs[tt][local];
            float remembered = 0.f;
            float held[SPAN];
#pragma unroll
            for (int i = 0; i < SPAN; ++i) {
                const int idx = lane + i * 32;
                held[i] = ks[tt][idx];
                s[i] = s[i] * decay;
                remembered = remembered + s[i] * held[i];
            }
            const float delta = (value - lane0_sum(remembered)) * step_beta;
#pragma unroll
            for (int i = 0; i < SPAN; ++i) s[i] = s[i] + held[i] * delta;
        }
        // Write committed anchor once unless length == 1 (which writes S_after_1 directly below).
        if (length != 1) {
#pragma unroll
            for (int i = 0; i < SPAN; ++i) __builtin_nontemporal_store(s[i], gstate + lane + i * 32);
        }
        if (length == 0) return;
        __syncthreads();
    }
    if (length == 0) return;

    // Phase 2: verify current round rows from cur_kept and flat q into flat y.
    const long long row0 = r.first[slot];
    const float* q0 = q + row0 * kw;
    float* y0 = y + row0 * vw;
    const float* ck = reinterpret_cast<const float*>(as.cur_kept);
    const float* cv = ck + static_cast<size_t>(max_window) * kw;
    const float* cg = cv + static_cast<size_t>(max_window) * vw;
    const float* cb = cg + static_cast<size_t>(max_window) * vh;

    const int nvec = length * (DK / 4);
    for (int i = tid; i < nvec; i += WIDTH) {
        const int elem = i * 4;
        const int step = elem / DK;
        const int col = elem - step * DK;
        const size_t at = (static_cast<size_t>(step) * key_heads + key_head) * DK + col;
        const float4 key = *reinterpret_cast<const float4*>(ck + at);
        ks[step][col] = key.x;
        ks[step][col + 1] = key.y;
        ks[step][col + 2] = key.z;
        ks[step][col + 3] = key.w;
        const float4 query = *reinterpret_cast<const float4*>(q0 + at);
        qs[step][col] = query.x;
        qs[step][col + 1] = query.y;
        qs[step][col + 2] = query.z;
        qs[step][col + 3] = query.w;
    }
    for (int i = tid; i < length; i += WIDTH) {
        const size_t step = static_cast<size_t>(i) * vh + head;
        gs[i] = cg[step];
        bs[i] = cb[step];
    }
    for (int i = tid; i < length * ROWS; i += WIDTH) {
        const int step = i / ROWS;
        const int which = i - step * ROWS;
        vs[step][which] = cv[(static_cast<size_t>(step) * vh + head) * dv + blockIdx.x * ROWS + which];
    }
    __syncthreads();
    for (int tt = 0; tt < length; ++tt) {
        const float decay = gs[tt];
        const float step_beta = bs[tt];
        const float value = vs[tt][local];
        float remembered = 0.f;
        float held[SPAN];
#pragma unroll
        for (int i = 0; i < SPAN; ++i) {
            const int idx = lane + i * 32;
            held[i] = ks[tt][idx];
            s[i] = s[i] * decay;
            remembered = remembered + s[i] * held[i];
        }
        const float delta = (value - lane0_sum(remembered)) * step_beta;
        float readout = 0.f;
#pragma unroll
        for (int i = 0; i < SPAN; ++i) {
            const int idx = lane + i * 32;
            s[i] = s[i] + held[i] * delta;
            readout = readout + s[i] * qs[tt][idx];
        }
        readout = lane0_sum(readout);
        if (lane == 0) y0[(static_cast<size_t>(tt) * vh + head) * dv + row] = readout;
    }
    if (length == 1) {
#pragma unroll
        for (int i = 0; i < SPAN; ++i) __builtin_nontemporal_store(s[i], gstate + lane + i * 32);
    }
}

}  // namespace rocm
}  // namespace tf

extern "C" __global__ void __launch_bounds__(256)
tf_gdn_anchor_128(const float* __restrict__ q, float* __restrict__ y, AnchorRound r, int li, int slots, int key_heads,
                  int value_heads, int dv, int max_window) {
    tf::rocm::gdn_anchor_128_body(q, y, r, li, blockIdx.z, slots, key_heads, value_heads, dv, max_window, false);
}

extern "C" __global__ void __launch_bounds__(256)
tf_gdn_anchor_flush_128(AnchorRound r, int slots, int key_heads, int value_heads, int dv, int max_window) {
    const int slot = blockIdx.z % slots;
    const int li = blockIdx.z / slots;
    tf::rocm::gdn_anchor_128_body(nullptr, nullptr, r, li, slot, slots, key_heads, value_heads, dv, max_window, true);
}
