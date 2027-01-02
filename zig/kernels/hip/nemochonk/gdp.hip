// NemoChonk GDP. One launch processes one layer. Stream order owns the segment log and the WY scratch.
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__)
#include "unserved.hpp"
TF_NC_TRAP(tf_nc_gdp_dec, 512)
TF_NC_TRAP(tf_nc_gdp_chunk_qkv, 128)
TF_NC_TRAP(tf_nc_gdp_onorm, 128)
TF_NC_TRAP(tf_nc_gdp_chunk_wy, 128)
TF_NC_TRAP(tf_nc_gdp_chunk_recur, 128)
#else
#include "gdp_common.hpp"

namespace tf::nc::gdp {
namespace {
constexpr unsigned commit_flag = 1, tree_flag = 2;

// A wave owns four value rows. Lane l owns key columns 4l..4l+3 throughout decode, replay and tree restoration.
struct Tile {
    alignas(16) float s[4][4];

    NC_INLINE void load(const float* src, size_t v, size_t d) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) __builtin_memcpy(s[j], src + (v + j) * dk + d, 16);
    }

    NC_INLINE void store(float* dst, size_t v, size_t d) const {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) __builtin_memcpy(dst + (v + j) * dk + d, s[j], 16);
    }

    NC_INLINE void decay(float x) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) s[j][i] *= x;
    }

    NC_INLINE void replay(const State& st, size_t log, size_t v, size_t d) {
        decay(st.log_g[log]);
#pragma unroll
        for (unsigned m = 0; m < reflections; ++m) {
            const size_t step = log * reflections + m;
            float k[4];
            __builtin_memcpy(k, st.log_k + step * dk + d, 16);
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) update4(s[j], k, st.log_u[step * dv + v + j]);
        }
    }
};

// Both c = lane + constant and c = 4 * lane + i permute the low five bank bits.
NC_INLINE unsigned bank(unsigned c) { return c ^ ((c >> 2) & 31u); }

NC_INLINE void normalized(const float* x, unsigned channel, float scale, float* row) {
    for (unsigned i = 0; i < 4; ++i) row[i] = x[bank(channel + i)];
    const float factor = norm_scale(wave_sum(dot4(row, row)), scale);
    for (unsigned i = 0; i < 4; ++i) row[i] *= factor;
}

NC_INLINE void normalize_output(const float* u, const bf* weight, bf* y, float eps, size_t lane) {
    const float a = u[lane], b = u[lane + 32];
    const float inv = inv_sqrt(wave_sum(fmaf(a, a, b * b)) * (1.f / dv) + eps);
    y[lane] = pack(a * inv * unpack(weight[lane]));
    y[lane + 32] = pack(b * inv * unpack(weight[lane + 32]));
}

struct History {
    Window qk, val;

    NC_INLINE void load(const bf* conv, size_t c) {
        qk.load(conv, c);
        if (c < channels - v_start) val.load(conv, v_start + c);
    }

    NC_INLINE void store(bf* conv, size_t c) const {
        qk.store(conv, c);
        if (c < channels - v_start) val.store(conv, v_start + c);
    }

    NC_INLINE void replay(const bf* raw, size_t c) {
        qk.push(raw[c]);
        if (c < channels - v_start) val.push(raw[v_start + c]);
    }
};

NC_INLINE Window prompt_window(const bf* raw, const bf* conv, size_t h, size_t c, size_t begin) {
    Window win;
    for (unsigned i = 0; i < 3; ++i) {
        const size_t pos = begin + i;
        win.x[i] = pos < 3 ? conv[pos * channels + c] : raw[(pos - 3) * stride + column(h, c)];
    }
    return win;
}
}  // namespace

// Grid (24, segments), block 512. Slots are disjoint. A launch with a tree has one segment and up to 16 rows.
extern "C" __global__ void __launch_bounds__(512)
tf_nc_gdp_dec(const bf* qkvg, bf* y, const Segment* segments, State st, Weights w, Args a) {
    __shared__ float x[channels], gates[4], u[dv];
    const size_t h = blockIdx.x, t = threadIdx.x;
    const unsigned wave = tf::subwave_id(threadIdx.x), lane = t & 31;
    const unsigned v = 4 * wave, d = 4 * lane;
    const Segment seg = segments[size_t(blockIdx.y)];
    const bool commit = seg.flags & commit_flag, tree = seg.flags & tree_flag;
    if (h >= heads || a.h_num != heads || seg.kept > 16 || seg.kept > a.log_rows) return;
    if ((!commit && seg.rows > a.log_rows) || (tree && seg.rows > 16)) return;

    const size_t slot = size_t(seg.slot) * heads + h;
    const size_t first_log = size_t(seg.slot) * a.log_rows * heads + h;
    bf* conv = st.conv + slot * 3 * channels;
    float* state = st.S + slot * dv * dk;
    History hist;
    Tile tile;
    hist.load(conv, t);
    tile.load(state, v, d);
    for (unsigned i = 0; i < seg.kept; ++i) {
        const size_t row = nibble(seg.keep_path, i);
        const size_t log = first_log + row * heads;
        hist.replay(st.log_x + log * channels, t);
        tile.replay(st, log, v, d);
    }
    if (seg.kept && !commit) {
        hist.store(conv, t);
        tile.store(state, v, d);
        // No wave may replace a shared log row until every wave has consumed the accepted path.
        __syncthreads();
    }

    for (unsigned r = 0; r < seg.rows; ++r) {
        if (tree && r > 0) {
            const unsigned parent = nibble(seg.parent_nibbles, r);
            if (parent != r - 1) {
                const size_t saved = nibble(seg.save_nibbles, parent);
                const size_t src = saved * heads + h;
                hist.load(st.tree_conv + src * 3 * channels, t);
                tile.load(st.tree_S + src * dv * dk, v, d);
            }
        }

        const size_t row = size_t(seg.first) + r, log = first_log + size_t(r) * heads;
        const bf* raw = qkvg + row * stride;
        const bf qk = raw[column(h, t)];
        x[bank(t)] = hist.qk.apply(taps(w, h, t), qk);
        if (!commit) st.log_x[log * channels + t] = qk;
        if (t < channels - v_start) {
            const size_t c = v_start + t;
            const bf val = raw[column(h, c)];
            x[bank(c)] = hist.val.apply(taps(w, h, c), val);
            if (!commit) st.log_x[log * channels + c] = val;
        }
        if (t == 0) {
            const float decay = log_decay(unpack(raw[decay_start + h]), unpack(w.dt_bias[h]), unpack(w.a_log[h]));
            gates[0] = expf(decay);
            if (!commit) st.log_g[log] = gates[0];
        }
        if (t < reflections) gates[t + 1] = logistic(unpack(raw[beta_start + h * reflections + t]));
        __syncthreads();

        tile.decay(gates[0]);
#pragma unroll
        for (unsigned m = 0; m < reflections; ++m) {
            const size_t step = log * reflections + m;
            float k[4];
            normalized(x, dk + m * dk + d, 1.f, k);
            if (!commit && wave == 0) __builtin_memcpy(st.log_k + step * dk + d, k, 16);
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const float val = x[bank(v_start + m * dv + v + j)];
                const float delta = (val - wave_sum(dot4(tile.s[j], k))) * gates[m + 1];
                update4(tile.s[j], k, delta);
                if (!commit && lane == 0) st.log_u[step * dv + v + j] = delta;
            }
        }
        float q[4];
        normalized(x, d, q_scale, q);
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const float output = wave_sum(dot4(tile.s[j], q));
            if (lane == 0) u[v + j] = gated(output, raw[gate_start + h * dv + v + j]);
        }
        __syncthreads();
        if (wave == 0) normalize_output(u, w.o_norm + h * dv, y + (row * heads + h) * dv, a.eps, lane);
        if (tree) {
            const size_t save = nibble(seg.save_nibbles, r);
            if (save != 15) {
                const size_t dst = save * heads + h;
                tile.store(st.tree_S + dst * dv * dk, v, d);
                hist.store(st.tree_conv + dst * 3 * channels, t);
            }
        }
        if (r + 1 < seg.rows) __syncthreads();
    }
    if (commit) {
        tile.store(state, v, d);
        hist.store(conv, t);
    }
}

// Grid (24, ceil(rows/21)), block 128. Only the recurrence writes conv, after every panel has read its history.
extern "C" __global__ void __launch_bounds__(128)
tf_nc_gdp_chunk_qkv(const bf* qkvg, uint8_t* scratch, State st, Weights w, ChunkArgs a) {
    __shared__ float partial[2][4][4];
    const size_t h = blockIdx.x, panel = blockIdx.y, t = threadIdx.x;
    const unsigned wave = tf::subwave_id(threadIdx.x), lane = t & 31;
    const size_t begin = panel * tokens;
    if (h >= heads || a.h_num != heads || panel >= a.nc || begin >= a.rows) return;
    const Chunk out(scratch, a, h, panel);
    const bf* conv = st.conv + (size_t(a.slot) * heads + h) * 3 * channels;
    Window qk[4], val[2];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) qk[i] = prompt_window(qkvg, conv, h, t + i * dk, begin);
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const size_t c = v_start + t + i * dk;
        if (c < channels) val[i] = prompt_window(qkvg, conv, h, c, begin);
    }

    if (t < steps) {
        const size_t row = begin + t / reflections;
        const bool active = t < tokens * reflections && row < a.rows;
        float lg = 0.f, beta = 0.f;
        if (active) {
            const bf* raw = qkvg + row * stride;
            if (t % reflections == 0)
                lg = log_decay(unpack(raw[decay_start + h]), unpack(w.dt_bias[h]), unpack(w.a_log[h]));
            beta = logistic(unpack(raw[beta_start + h * reflections + t % reflections]));
        }
        out.lg[t] = lg;
        out.bt[t] = beta;
    }

    const size_t live = a.rows - begin < tokens ? a.rows - begin : tokens;
#pragma nounroll
    for (size_t r = 0; r < live; ++r) {
        const bf* raw = qkvg + (begin + r) * stride;
        float z[4];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const size_t c = t + i * dk;
            z[i] = qk[i].apply(taps(w, h, c), raw[column(h, c)]);
            const float sum = wave_sum(z[i] * z[i]);
            if (lane == 0) partial[r & 1][i][wave] = sum;
        }
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const size_t c = v_start + t + i * dk;
            if (c < channels)
                out.v[r * reflections * dv + c - v_start] = pack(val[i].apply(taps(w, h, c), raw[column(h, c)]));
        }
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const float* p = partial[r & 1][i];
            const float inv = norm_scale((p[0] + p[1]) + (p[2] + p[3]), i == 0 ? q_scale : 1.f);
            if (i == 0) out.q[r * dk + t] = pack(z[i] * inv);
            else out.k[(r * reflections + i - 1) * dk + t] = pack(z[i] * inv);
        }
    }
    for (size_t i = live; i < queries; ++i) out.q[i * dk + t] = 0;
    for (size_t i = live * reflections; i < steps; ++i) {
        out.k[i * dk + t] = 0;
        if (t < dv) out.v[i * dv + t] = 0;
    }
}

// Grid (rows, 6), block 128. Row is grid.x so an unpartitioned prompt can exceed 65535 tokens.
extern "C" __global__ void __launch_bounds__(128)
tf_nc_gdp_onorm(const float* u, const bf* weight, bf* y, float eps, uint32_t h_num) {
    const size_t h = size_t(blockIdx.y) * 4 + tf::subwave_id(threadIdx.x);
    if (h >= h_num) return;
    const size_t base = (size_t(blockIdx.x) * h_num + h) * dv;
    normalize_output(u + base, weight + h * dv, y + base, eps, threadIdx.x & 31);
}
}  // namespace tf::nc::gdp

#include "gdp_wy.hpp"
#endif
