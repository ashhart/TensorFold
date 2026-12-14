#pragma once

#include "tree.hpp"

// Flash Next tree-speculative Gated DeltaNet kernels: Conv1D + split/norm/gates and tiled DeltaNet recurrence.

namespace {

// Tree Conv1D + split into q, k, v + RMS norm on q/k heads (128) + GDN gates; writes per-row conv snapshots.
struct FnTreeConvArgs {
    const void* x;
    int kind;
    const float* weight;
    const float* state;
    float* states;
    float* qn;
    float* kn;
    float* v;
    const int* tree_tab;
    int channels, kernel, rows, kw, vw;
    const float* qw;
    const float* kw_w;
    float eps;
    int norm;
    const void* ga;
    const void* gb;
    const float* a_log;
    const float* dt_bias;
    float* gate;
    float* beta;
    int gcount, heads;
};

__device__ __forceinline__ float tree_lane0_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) x += __shfl_xor(x, mask, 32);
    return __shfl(x, 0, 32);
}

extern "C" __global__ void __launch_bounds__(128) tf_fn_conv_split_tree(FnTreeConvArgs c) {
    __shared__ float sq[128];
    __shared__ float inv_s;
    __shared__ float init_hist[7][128];
    __shared__ float s_in[kFnTreeMaxRows][128];
    const int conv_blocks = (c.channels + 127) / 128;
    if (blockIdx.x >= conv_blocks) {
        const int i = (blockIdx.x - conv_blocks) * 128 + threadIdx.x;
        if (c.ga == nullptr || i >= c.gcount) return;
        const int h = i % c.heads;
        c.beta[i] = 1.f / (1.f + expf(-load(c.gb, c.kind, i)));
        const float xg = load(c.ga, c.kind, i) + c.dt_bias[h];
        const float soft = xg > 20.f ? xg : log1pf(expf(xg));
        c.gate[i] = expf(-expf(c.a_log[h]) * soft);
        return;
    }
    const int channel = blockIdx.x * 128 + threadIdx.x;
    const bool live = channel < c.channels;
    const bool head = c.norm == 128 && static_cast<int>(blockIdx.x) * 128 < 2 * c.kw;
    const float* taps = c.weight + static_cast<long long>(live ? channel : 0) * c.kernel;
    const int kept = c.kernel - 1;
    const int lane = threadIdx.x;
    if (live) {
        const int cache_kept = kept < 7 ? kept : 7;
        for (int tap = 0; tap < cache_kept; ++tap)
            init_hist[tap][lane] = c.state[static_cast<long long>(tap) * c.channels + channel];
        for (int r = 0; r < c.rows; ++r)
            s_in[r][lane] = load(c.x, c.kind, static_cast<long long>(r) * c.channels + channel);
    }
    for (int r = 0; r < c.rows; ++r) {
        const int depth = c.tree_tab[r * kFnTreeStride + 1];
        float y = 0.f;
        if (live) {
            float acc = 0.f;
            for (int tap = 0; tap < kept; ++tap) {
                const int pos = depth - kept + tap;
                const float val = pos < 0
                    ? (kept <= 7 ? init_hist[kept + pos][lane]
                                 : c.state[static_cast<long long>(kept + pos) * c.channels + channel])
                    : s_in[c.tree_tab[r * kFnTreeStride + kFnTreeAnc + pos]][lane];
                acc += val * taps[tap];
            }
            acc += s_in[r][lane] * taps[kept];
            y = acc * (1.f / (1.f + expf(-acc)));
        }
        if (head) {
            __syncthreads();
            sq[lane] = y * y;
            __syncthreads();
            if (lane < 32) {
                float sum = 0.f;
                for (int j = 0; j < 4; ++j) sum += sq[lane + 32 * j];
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
                if (lane == 0) inv_s = rsqrtf(sum / 128.f + c.eps);
            }
            __syncthreads();
            const bool is_q = channel < c.kw;
            y = y * inv_s * (is_q ? c.qw : c.kw_w)[lane];
        }
        if (live) {
            if (channel < c.kw) {
                c.qn[static_cast<long long>(r) * c.kw + channel] = y;
            } else if (channel < 2 * c.kw) {
                c.kn[static_cast<long long>(r) * c.kw + channel - c.kw] = y;
            } else {
                c.v[static_cast<long long>(r) * c.vw + channel - 2 * c.kw] = y;
            }
            if (c.states != nullptr) {
                for (int tap = 0; tap < kept; ++tap) {
                    const int pos = depth + 1 - kept + tap;
                    const float val = pos < 0
                        ? (kept <= 7 ? init_hist[kept + pos][lane]
                                     : c.state[static_cast<long long>(kept + pos) * c.channels + channel])
                        : s_in[c.tree_tab[r * kFnTreeStride + kFnTreeAnc + pos]][lane];
                    c.states[(static_cast<long long>(r) * kept + tap) * c.channels + channel] = val;
                }
            }
        }
    }
}

// Tiled tree Gated DeltaNet: walks `length <= 16` rows, reloading `s` from `snaps[parent]` on branch switches.
template <int DK, int ROWS, int STEPS>
__device__ __forceinline__ void
gdn_tree_tile_body(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                   const float* __restrict__ gate, const float* __restrict__ beta, const float* __restrict__ state,
                   float* __restrict__ y, float* __restrict__ snaps, const int* __restrict__ tree_tab, int length,
                   int key_heads, int value_heads, int dv) {
    constexpr int SPAN = (DK + 31) / 32;
    constexpr int WIDTH = 32 * ROWS;
    const int lane = threadIdx.x;
    const int local = threadIdx.y;
    const int row = blockIdx.x * ROWS + local;
    const int head = blockIdx.y;
    const int key_head = head / (value_heads / key_heads);
    const int tid = local * 32 + lane;

    __shared__ float ks[STEPS][DK];
    __shared__ float qs[STEPS][DK];
    __shared__ float gs[STEPS];
    __shared__ float bs[STEPS];
    __shared__ float vs[STEPS][ROWS];

    float s[4] = {0.f, 0.f, 0.f, 0.f};
    const size_t state_row = (static_cast<size_t>(head) * dv + row) * DK;
#pragma unroll
    for (int i = 0; i < SPAN; ++i) {
        const int idx = lane + i * 32;
        if (idx < DK) s[i] = state[state_row + idx];
    }

    const int n = min(STEPS, length);
    const int nvec = n * (DK / 4);
    for (int i = tid; i < nvec; i += WIDTH) {
        const int elem = i * 4;
        const int step = elem / DK;
        const int col = elem - step * DK;
        const size_t at = (static_cast<size_t>(step) * key_heads + key_head) * DK + col;
        const float4 key = *reinterpret_cast<const float4*>(k + at);
        ks[step][col] = key.x;
        ks[step][col + 1] = key.y;
        ks[step][col + 2] = key.z;
        ks[step][col + 3] = key.w;
        const float4 query = *reinterpret_cast<const float4*>(q + at);
        qs[step][col] = query.x;
        qs[step][col + 1] = query.y;
        qs[step][col + 2] = query.z;
        qs[step][col + 3] = query.w;
    }
    for (int i = tid; i < n; i += WIDTH) {
        const size_t step = static_cast<size_t>(i) * value_heads + head;
        gs[i] = gate[step];
        bs[i] = beta[step];
    }
    for (int i = tid; i < n * ROWS; i += WIDTH) {
        const int step = i / ROWS;
        const int which = i - step * ROWS;
        vs[step][which] = v[(static_cast<size_t>(step) * value_heads + head) * dv + blockIdx.x * ROWS + which];
    }
    __syncthreads();

    for (int tt = 0; tt < n; ++tt) {
        if (tt > 0) {
            const int parent = tree_tab[tt * kFnTreeStride];
            if (parent != tt - 1) {
                const size_t psnap = ((static_cast<size_t>(parent) * value_heads + head) * dv + row) * DK;
#pragma unroll
                for (int i = 0; i < SPAN; ++i) {
                    const int idx = lane + i * 32;
                    if (idx < DK) s[i] = snaps[psnap + idx];
                }
            }
        }
        const float decay = gs[tt];
        const float step_beta = bs[tt];
        const float value = vs[tt][local];
        float remembered = 0.f;
        float held[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < SPAN; ++i) {
            const int idx = lane + i * 32;
            if (idx < DK) {
                held[i] = ks[tt][idx];
                s[i] = s[i] * decay;
                remembered = remembered + s[i] * held[i];
            }
        }
        const float delta = (value - tree_lane0_sum(remembered)) * step_beta;
#pragma unroll
        for (int i = 0; i < SPAN; ++i) {
            const int idx = lane + i * 32;
            if (idx < DK) s[i] = s[i] + held[i] * delta;
        }
        if (tree_tab[tt * kFnTreeStride + 2] != 0) {
            const size_t snap = ((static_cast<size_t>(tt) * value_heads + head) * dv + row) * DK;
#pragma unroll
            for (int i = 0; i < SPAN; ++i) {
                const int idx = lane + i * 32;
                if (idx < DK) snaps[snap + idx] = s[i];
            }
        }
        float readout = 0.f;
#pragma unroll
        for (int i = 0; i < SPAN; ++i) {
            const int idx = lane + i * 32;
            if (idx < DK) readout = readout + s[i] * qs[tt][idx];
        }
        readout = tree_lane0_sum(readout);
        if (lane == 0) {
            y[(static_cast<size_t>(tt) * value_heads + head) * dv + row] = readout;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_gdn_tree_128(const float* q, const float* k, const float* v, const float* gate, const float* beta,
                   const float* state, float* y, float* snaps, const int* tree_tab, int length, int key_heads,
                   int value_heads, int dv) {
    gdn_tree_tile_body<128, 8, kFnTreeMaxRows>(q, k, v, gate, beta, state, y, snaps, tree_tab, length, key_heads,
                                               value_heads, dv);
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_gdn_tree_16(const float* q, const float* k, const float* v, const float* gate, const float* beta,
                  const float* state, float* y, float* snaps, const int* tree_tab, int length, int key_heads,
                  int value_heads, int dv) {
    gdn_tree_tile_body<16, 8, kFnTreeMaxRows>(q, k, v, gate, beta, state, y, snaps, tree_tab, length, key_heads,
                                              value_heads, dv);
}

// Replays every linear layer's GDN state in-place through kept `path` rows from section-major `kept_base`.
template <int DK, int ROWS>
__device__ __forceinline__ void
gdn_replay_tree_body(void* mem_linear_base, const void* kept_base, long long kept_stride_bytes, long long conv_bytes,
                     long long state_bytes, int room, int key_heads, int value_heads, int dv, FnTreePath path) {
    constexpr int SPAN = (DK + 31) / 32;
    constexpr int WIDTH = 32 * ROWS;
    const int lane = threadIdx.x;
    const int local = threadIdx.y;
    const int row = blockIdx.x * ROWS + local;
    const int head = blockIdx.y;
    const int layer = blockIdx.z;
    const int key_head = head / (value_heads / key_heads);
    const int tid = local * 32 + lane;

    __shared__ float ks[kFnTreeMaxRows][DK];
    __shared__ float gs[kFnTreeMaxRows];
    __shared__ float bs[kFnTreeMaxRows];
    __shared__ float vs[kFnTreeMaxRows][ROWS];

    char* lbase = static_cast<char*>(mem_linear_base) + static_cast<long long>(layer) * (conv_bytes + state_bytes);
    float* state = reinterpret_cast<float*>(lbase + conv_bytes);
    const float* k = reinterpret_cast<const float*>(static_cast<const char*>(kept_base) +
                                                    static_cast<long long>(layer) * kept_stride_bytes);
    const float* v = k + static_cast<size_t>(room) * key_heads * DK;
    const float* gate = v + static_cast<size_t>(room) * value_heads * dv;
    const float* beta = gate + static_cast<size_t>(room) * value_heads;

    float s[4] = {0.f, 0.f, 0.f, 0.f};
    const size_t state_row = (static_cast<size_t>(head) * dv + row) * DK;
#pragma unroll
    for (int i = 0; i < SPAN; ++i) {
        const int idx = lane + i * 32;
        if (idx < DK) s[i] = state[state_row + idx];
    }

    const int n = path.len;
    const int nvec = n * (DK / 4);
    for (int i = tid; i < nvec; i += WIDTH) {
        const int elem = i * 4;
        const int step = elem / DK;
        const int col = elem - step * DK;
        const int src = path.rows[step];
        const size_t at = (static_cast<size_t>(src) * key_heads + key_head) * DK + col;
        const float4 key = *reinterpret_cast<const float4*>(k + at);
        ks[step][col] = key.x;
        ks[step][col + 1] = key.y;
        ks[step][col + 2] = key.z;
        ks[step][col + 3] = key.w;
    }
    for (int i = tid; i < n; i += WIDTH) {
        const size_t step = static_cast<size_t>(path.rows[i]) * value_heads + head;
        gs[i] = gate[step];
        bs[i] = beta[step];
    }
    for (int i = tid; i < n * ROWS; i += WIDTH) {
        const int step = i / ROWS;
        const int which = i - step * ROWS;
        vs[step][which] = v[(static_cast<size_t>(path.rows[step]) * value_heads + head) * dv + blockIdx.x * ROWS + which];
    }
    __syncthreads();

    for (int tt = 0; tt < n; ++tt) {
        const float decay = gs[tt];
        const float step_beta = bs[tt];
        const float value = vs[tt][local];
        float remembered = 0.f;
        float held[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < SPAN; ++i) {
            const int idx = lane + i * 32;
            if (idx < DK) {
                held[i] = ks[tt][idx];
                s[i] = s[i] * decay;
                remembered = remembered + s[i] * held[i];
            }
        }
        const float delta = (value - tree_lane0_sum(remembered)) * step_beta;
#pragma unroll
        for (int i = 0; i < SPAN; ++i) {
            const int idx = lane + i * 32;
            if (idx < DK) s[i] = s[i] + held[i] * delta;
        }
    }
#pragma unroll
    for (int i = 0; i < SPAN; ++i) {
        const int idx = lane + i * 32;
        if (idx < DK) state[state_row + idx] = s[i];
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_gdn_replay_tree_128(void* mem_linear_base, const void* kept_base, long long kept_stride_bytes,
                          long long conv_bytes, long long state_bytes, int room, int key_heads, int value_heads,
                          int dv, FnTreePath path) {
    gdn_replay_tree_body<128, 8>(mem_linear_base, kept_base, kept_stride_bytes, conv_bytes, state_bytes, room,
                                 key_heads, value_heads, dv, path);
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_gdn_replay_tree_16(void* mem_linear_base, const void* kept_base, long long kept_stride_bytes,
                         long long conv_bytes, long long state_bytes, int room, int key_heads, int value_heads, int dv,
                         FnTreePath path) {
    gdn_replay_tree_body<16, 8>(mem_linear_base, kept_base, kept_stride_bytes, conv_bytes, state_bytes, room, key_heads,
                                value_heads, dv, path);
}

}  // namespace
