#pragma once

#include "decode/anchor.hpp"

// Arguments for batched rolling conv-split + gate/beta into each slot cur_kept buffer.
struct ConvRingArgs {
    const void* x;
    int kind;
    const float* weight;
    float* qn;
    int channels, kernel, kw, vw;
    const float* qw;
    const float* kw_w;
    float eps;
    int norm;
    const void* ga;
    const void* gb;
    const float* a_log;
    const float* dt_bias;
    int heads, li, slots, max_window;
    AnchorRound round;
    const void* x_in;
    int x_k;
};

namespace {

__device__ __forceinline__ float conv_round_kind(float v, int kind) {
    if (kind == 1) return __half2float(__float2half_rn(v));
    if (v != v) return __uint_as_float(0x7fc00000u);
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float(((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16) << 16);
}

// Batched conv-split with deferred rolling history commit from prev_samples + prev_idx.
__device__ void conv_split_ring_body(const ConvRingArgs& c) {
    __shared__ union {
        float sq[128];
        struct {
            float a[4][16];
            float b[4][16];
        } ab;
    } sm;
    __shared__ float inv_s;
    const int slot = blockIdx.y;
    const int rows = c.round.count[slot];
    if (rows <= 0) return;
    const long long row0 = c.round.first[slot];
    const AnchorSlot as = c.round.layer_slots[static_cast<size_t>(c.li) * c.slots + slot];
    const size_t kw = static_cast<size_t>(c.kw);
    const size_t vw = static_cast<size_t>(c.vw);
    const size_t vh = static_cast<size_t>(c.heads);
    float* cur_k = reinterpret_cast<float*>(as.cur_kept);
    float* cur_v = cur_k + static_cast<size_t>(c.max_window) * kw;
    float* cur_g = cur_v + static_cast<size_t>(c.max_window) * vw;
    float* cur_b = cur_g + static_cast<size_t>(c.max_window) * vh;

    const int conv_blocks = (c.channels + 127) / 128;
    if (blockIdx.x >= conv_blocks) {
        if (c.x_in != nullptr && c.x_k > 0) {
            const int h = static_cast<int>(blockIdx.x) - conv_blocks;
            if (h >= c.heads || rows > 16) return;
            const int tid = threadIdx.x;
            const int lw = tid >> 5;
            const int lane = tid & 31;
            const int kv = c.x_k >> 3;
            const uint4* wa_g = reinterpret_cast<const uint4*>(static_cast<const __half*>(c.ga) + static_cast<long long>(h) * c.x_k);
            const uint4* wb_g = reinterpret_cast<const uint4*>(static_cast<const __half*>(c.gb) + static_cast<long long>(h) * c.x_k);
            const uint4* x_g = reinterpret_cast<const uint4*>(c.x_in) + row0 * kv;
            float aa[16], ab[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                aa[r] = 0.f;
                ab[r] = 0.f;
            }
            for (int iv = tid; iv < kv; iv += 128) {
                const uint4 va = wa_g[iv];
                const uint4 vb = wb_g[iv];
                const unsigned int ua[4] = {va.x, va.y, va.z, va.w};
                const unsigned int ub[4] = {vb.x, vb.y, vb.z, vb.w};
                for (int r = 0; r < rows; ++r) {
                    const uint4 vx = x_g[static_cast<long long>(r) * kv + iv];
                    const unsigned int ux[4] = {vx.x, vx.y, vx.z, vx.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const __half2 ha = __builtin_bit_cast(__half2, ua[j]);
                        const __half2 hb = __builtin_bit_cast(__half2, ub[j]);
                        float fx0, fx1;
                        if (c.kind == 2) {
                            fx0 = __uint_as_float((ux[j] & 0xffffu) << 16);
                            fx1 = __uint_as_float(ux[j] & 0xffff0000u);
                        } else {
                            const __half2 hx = __builtin_bit_cast(__half2, ux[j]);
                            fx0 = __low2float(hx);
                            fx1 = __high2float(hx);
                        }
                        aa[r] = fmaf(fx1, __high2float(ha), fmaf(fx0, __low2float(ha), aa[r]));
                        ab[r] = fmaf(fx1, __high2float(hb), fmaf(fx0, __low2float(hb), ab[r]));
                    }
                }
            }
            for (int r = 0; r < rows; ++r) {
                float sa = aa[r], sb = ab[r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sa += __shfl_xor(sa, off, 32);
                    sb += __shfl_xor(sb, off, 32);
                }
                if (lane == 0) {
                    sm.ab.a[lw][r] = sa;
                    sm.ab.b[lw][r] = sb;
                }
            }
            __syncthreads();
            if (tid < rows) {
                const float av = conv_round_kind((sm.ab.a[0][tid] + sm.ab.a[1][tid]) + (sm.ab.a[2][tid] + sm.ab.a[3][tid]), c.kind);
                const float bv = conv_round_kind((sm.ab.b[0][tid] + sm.ab.b[1][tid]) + (sm.ab.b[2][tid] + sm.ab.b[3][tid]), c.kind);
                const int out_i = tid * c.heads + h;
                cur_b[out_i] = 1.f / (1.f + expf(-bv));
                const float xg = av + c.dt_bias[h];
                const float soft = xg > 20.f ? xg : log1pf(expf(xg));
                cur_g[out_i] = expf(-expf(c.a_log[h]) * soft);
            }
            return;
        }
        const int i = (blockIdx.x - conv_blocks) * 128 + threadIdx.x;
        if (c.ga == nullptr || i >= rows * c.heads) return;
        const int h = i % c.heads;
        const long long gi = row0 * c.heads + i;
        cur_b[i] = 1.f / (1.f + expf(-load_kind(c.gb, c.kind, gi)));
        const float xg = load_kind(c.ga, c.kind, gi) + c.dt_bias[h];
        const float soft = xg > 20.f ? xg : log1pf(expf(xg));
        cur_g[i] = expf(-expf(c.a_log[h]) * soft);
        return;
    }

    const int channel = blockIdx.x * 128 + threadIdx.x;
    const bool live = channel < c.channels;
    const bool head = c.norm == 128 && static_cast<int>(blockIdx.x) * 128 < 2 * c.kw;
    const float* taps = c.weight + static_cast<long long>(live ? channel : 0) * c.kernel;
    const int kept = c.kernel - 1;
    const int prev_n = c.round.prev_n[slot];
    const int* pidx = c.round.prev_idx + static_cast<size_t>(slot) * c.max_window;
    float* conv_state = reinterpret_cast<float*>(as.conv);
    float* samples = reinterpret_cast<float*>(as.samples);

    // Assemble committed conv taps from old anchor conv_state and previous round accepted samples.
    float history[7];
    if (live) {
        for (int t = 0; t < kept; ++t) {
            const int at = prev_n - kept + t;
            if (at < 0) {
                history[t] = conv_state[static_cast<long long>(kept + at) * c.channels + channel];
            } else {
                const int sr = pidx[at];
                history[t] = samples[static_cast<long long>(sr) * c.channels + channel];
            }
        }
        // Commit the assembled anchor conv tail when rows > 1 and prev_n > 0.
        if (prev_n > 0 && rows > 1) {
            for (int t = 0; t < kept; ++t) conv_state[static_cast<long long>(t) * c.channels + channel] = history[t];
        }
    }

    const char* xbase = static_cast<const char*>(c.x) + row0 * c.channels * 2;
    float* qout = c.qn + row0 * kw;
    for (int r = 0; r < rows; ++r) {
        float y = 0.f;
        float sample = 0.f;
        if (live) {
            float acc = 0.f;
            for (int tap = 0; tap < kept; ++tap) acc += history[tap] * taps[tap];
            sample = load_kind(xbase, c.kind, static_cast<long long>(r) * c.channels + channel);
            acc += sample * taps[kept];
            y = acc * (1.f / (1.f + expf(-acc)));
        }
        if (head) {
            __syncthreads();
            sm.sq[threadIdx.x] = y * y;
            __syncthreads();
            if (threadIdx.x < 32) {
                float sum = 0.f;
                for (int j = 0; j < 4; ++j) sum += sm.sq[threadIdx.x + 32 * j];
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
                if (threadIdx.x == 0) inv_s = rsqrtf(sum / 128.f + c.eps);
            }
            __syncthreads();
            const bool is_q = channel < c.kw;
            y = y * inv_s * (is_q ? c.qw : c.kw_w)[threadIdx.x];
        }
        if (live) {
            if (channel < c.kw) {
                qout[static_cast<long long>(r) * c.kw + channel] = y;
            } else if (channel < 2 * c.kw) {
                cur_k[static_cast<long long>(r) * c.kw + channel - c.kw] = y;
            } else {
                cur_v[static_cast<long long>(r) * c.vw + channel - 2 * c.kw] = y;
            }
            for (int tap = 0; tap < kept - 1; ++tap) history[tap] = history[tap + 1];
            if (kept > 0) history[kept - 1] = sample;
            if (rows > 1) samples[static_cast<long long>(r) * c.channels + channel] = sample;
        }
    }
    // Single-row round commits updated conv tail immediately so prev_n resets to 0.
    if (live && rows == 1) {
        for (int t = 0; t < kept; ++t) conv_state[static_cast<long long>(t) * c.channels + channel] = history[t];
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128) tf_conv_split_ring(ConvRingArgs c) { conv_split_ring_body(c); }

extern "C" __global__ void __launch_bounds__(128)
tf_conv_flush_ring(AnchorRound r, int slots, int channels, int kept, int max_window) {
    const int channel = blockIdx.x * 128 + threadIdx.x;
    if (channel >= channels) return;
    const int slot = blockIdx.y;
    const int li = blockIdx.z;
    const int prev_n = r.prev_n[slot];
    if (prev_n <= 0) return;
    const AnchorSlot as = r.layer_slots[static_cast<size_t>(li) * slots + slot];
    float* conv_state = reinterpret_cast<float*>(as.conv);
    const float* samples = reinterpret_cast<const float*>(as.samples);
    const int* pidx = r.prev_idx + static_cast<size_t>(slot) * max_window;
    float history[7];
    for (int t = 0; t < kept; ++t) {
        const int at = prev_n - kept + t;
        history[t] = at < 0 ? conv_state[static_cast<long long>(kept + at) * channels + channel]
                            : samples[static_cast<long long>(pidx[at]) * channels + channel];
    }
    for (int t = 0; t < kept; ++t) conv_state[static_cast<long long>(t) * channels + channel] = history[t];
}
