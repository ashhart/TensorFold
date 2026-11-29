// Inkling 2's short convolutions on HIP under HIP-CONV-S4/D4 and HIP-RESID, their rewind, and the router's picks.
#include "inkling2/route.hpp"
#include "inkling2/zmath.hpp"

namespace ink2c {

using ink2z::bf;
using ink2z::roundbf;
using ink2z::tobf;

constexpr int kThreads = 256;                  // a conv or rewind block: a channel a thread
constexpr int kSites = 2;                      // a conv launch's sites: a layer's k and v, or one attention or MLP conv
constexpr int kBlockRows = 32;                 // rows a conv block walks in order
constexpr float kSqrt5 = 2.2360679774997896f;  // binary32(sqrt 5), HIP-CONV-S4's divisor

// What a control plants in a conv; kServed is HIP-CONV-S4/D4 with HIP-RESID (hip_conv.zig's Plant order).
enum Plant { kServed, kXFirst, kReversed, kRecip, kUnfused, kWsumBf16, kRawY, kZeroBase, kStateLate };

// One site (hip_conv.zig's Site): x bf16 [rows][c] through its taps, its f32 state [3][c] read and written in place.
struct Site {
    const uint16_t* x;
    float* state;
    const uint16_t* w;     // static [c][4] oldest tap first, or a dynamic conv's static part [4][c] lag 0 first
    const uint16_t* dyn;   // a dynamic conv's bf16 taps [rows][heads][4], or null
    const uint16_t* base;  // mode t's bf16 p, or null at a block boundary
    float* resid;          // f32 t: mode t writes it, mode p reads it
    uint16_t* out;         // bf16: modes y and p
    float* hist;           // each row's input, or null
    int c, heads, mode, pad;
};

struct Sites {
    Site s[kSites];
};

// One tap, fmaf(w, a, acc); the unfused control rounds the product before its add.
template <int P>
__device__ __forceinline__ float mac(float w, float a, float acc) {
    return P == kUnfused ? acc + w * a : fmaf(w, a, acc);
}

// HIP-CONV-S4/D4's sum and epilogue: from +0 over the taps in stored order, then + x, then a correctly rounded / div.
template <int P>
__device__ __forceinline__ float chain(const float (&w)[4], const float (&a)[4], float x, float div) {
    float s = P == kXFirst ? x : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = P == kReversed ? 3 - j : j;
        s = mac<P>(w[i], a[i], s);
    }
    if (P != kXFirst) s = s + x;
    return P == kRecip ? s * (1.0f / div) : s / div;
}

// HIP-RESID: mode y out = bf16(y); t: t = f32(p) + bf16(y), bf16(y) alone at a boundary; p: out = bf16(t + bf16(y)).
template <int P>
__device__ __forceinline__ void resid(const Site& s, size_t at, float y) {
    const float yb = P == kRawY ? y : roundbf(y);
    if (s.mode == 0)
        s.out[at] = tobf(y);
    else if (s.mode == 1)
        s.resid[at] = s.base ? bf(s.base[at]) + yb : (P == kZeroBase ? 0.0f + yb : yb);
    else
        s.out[at] = tobf(s.resid[at] + yb);
}

// Block (256 channels, a site, 32 rows): its rows in order from the three inputs before them; block 0 owns the state.
template <int P>
__device__ __forceinline__ void conv(const Sites& ss, int count, int rows) {
    if (static_cast<int>(blockIdx.y) >= count) return;
    const Site s = blockIdx.y == 0 ? ss.s[0] : ss.s[1];
    const int C = s.c, c = blockIdx.x * kThreads + threadIdx.x, r0 = blockIdx.z * kBlockRows;
    if (c >= C) return;  // past a site's channels whole waves leave here
    const auto input = [&](int t) { return bf(s.x[static_cast<size_t>(t) * C + c]); };
    float h0, h1, h2, gone = 0.0f;  // the three inputs before row t, oldest first, and the one before them
    if (r0 == 0) {
        h0 = s.state[c];
        h1 = s.state[C + c];
        h2 = s.state[2 * C + c];
    } else {
        h0 = input(r0 - 3);
        h1 = input(r0 - 2);
        h2 = input(r0 - 1);
    }
    const bool dynamic = s.dyn != nullptr;
    const int head = dynamic ? c / (C / s.heads) : 0;
    float ws[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) ws[l] = bf(dynamic ? s.w[static_cast<size_t>(l) * C + c] : s.w[static_cast<size_t>(c) * 4 + l]);
    const int end = min(rows, r0 + kBlockRows);
    for (int t = r0; t < end; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float x = input(t);
        if (s.hist) s.hist[at] = x;
        float y;
        if (dynamic) {
            const uint16_t* tap = s.dyn + (static_cast<size_t>(t) * s.heads + head) * 4;
            float w[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const float v = ws[l] + bf(tap[l]);
                w[l] = P == kWsumBf16 ? roundbf(v) : v;
            }
            const float a[4] = {x, h2, h1, h0};
            y = chain<P>(w, a, x, 3.0f);
        } else {
            const float a[4] = {h0, h1, h2, x};
            y = chain<P>(ws, a, x, kSqrt5);
        }
        resid<P>(s, at, y);
        gone = h0, h0 = h1, h1 = h2, h2 = x;
    }
    if (r0 != 0) return;
    // the call's last three inputs: block 0's own if it walked every row, else read again (state_late: a row behind)
    const bool last = rows <= kBlockRows;
    float k0 = h0, k1 = h1, k2 = h2;
    if (P == kStateLate)
        k0 = last ? gone : input(rows - 4), k1 = last ? h0 : input(rows - 3), k2 = last ? h1 : input(rows - 2);
    else if (!last)
        k0 = input(rows - 3), k1 = input(rows - 2), k2 = input(rows - 1);
    s.state[c] = k0;
    s.state[C + c] = k1;
    s.state[2 * C + c] = k2;
}

// What a control plants in a rewind; kKeep keeps the kept rows' last three inputs.
enum RewindPlant { kKeep, kLate };

// A conv site's rewind entry (hip_conv.zig's RewindSite): its state, byte offsets of its rows in a hist and a backup.
struct RewindSite {
    float* state;
    long long hist, backup;
    int c, pad;
};

// Grid (channels / 256, sites): each state becomes the last three of (its backup's three, its first kept hist rows).
template <int P>
__device__ __forceinline__ void rewind(const RewindSite* sites, const char* backup, const char* hist, int kept) {
    const RewindSite s = sites[blockIdx.y];
    const int c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= s.c) return;  // past a site's channels whole waves leave here
    const float* b = reinterpret_cast<const float*>(backup + s.backup);
    const float* x = reinterpret_cast<const float*>(hist + s.hist);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = kept - 3 + k + (P == kLate ? 1 : 0);
        s.state[k * s.c + c] = i < 0 ? b[(3 + i) * s.c + c] : x[static_cast<size_t>(i) * s.c + c];
    }
}

}  // namespace ink2c

// Grid (channels / 256, sites, rows / 32), blocks of 256: count sites of up to 2,048 rows each.
#define INK2_CONV(name, plant)                                                                                     \
    extern "C" __global__ void __launch_bounds__(ink2c::kThreads) name(ink2c::Sites ss, int count, int rows) {     \
        ink2c::conv<plant>(ss, count, rows);                                                                       \
    }
#define INK2_REWIND(name, plant)                                                                                   \
    extern "C" __global__ void __launch_bounds__(ink2c::kThreads)                                                  \
        name(const ink2c::RewindSite* sites, const char* backup, const char* hist, int kept) {                     \
        ink2c::rewind<plant>(sites, backup, hist, kept);                                                           \
    }
// Grid (rows / 8), blocks of 256: a wave a row of dots f32 [rows][experts]; ids and weights [rows][topk].
#define INK2_ROUTE(name, plant)                                                                                    \
    extern "C" __global__ void __launch_bounds__(ink2r::kThreads) name(const float* dots, const float* bias, int* ids, \
                                                                       float* weights, int rows, int experts,     \
                                                                       int topk, float scale) {                   \
        ink2r::route<plant>(dots, bias, ids, weights, rows, experts, topk, scale);                                 \
    }

// Each kernel, then the contract's controls (hip_conv.zig's Plant, RewindPlant and RoutePlant order).
INK2_CONV(tf_ink2_conv, ink2c::kServed)
INK2_CONV(tf_ink2_conv_ctl_x_first, ink2c::kXFirst)
INK2_CONV(tf_ink2_conv_ctl_reversed, ink2c::kReversed)
INK2_CONV(tf_ink2_conv_ctl_recip, ink2c::kRecip)
INK2_CONV(tf_ink2_conv_ctl_unfused, ink2c::kUnfused)
INK2_CONV(tf_ink2_conv_ctl_wsum_bf16, ink2c::kWsumBf16)
INK2_CONV(tf_ink2_conv_ctl_raw_y, ink2c::kRawY)
INK2_CONV(tf_ink2_conv_ctl_zero_base, ink2c::kZeroBase)
INK2_CONV(tf_ink2_conv_ctl_state_late, ink2c::kStateLate)
INK2_REWIND(tf_ink2_conv_rewind, ink2c::kKeep)
INK2_REWIND(tf_ink2_conv_rewind_ctl_late, ink2c::kLate)
INK2_ROUTE(tf_ink2_route, ink2r::kServed)
INK2_ROUTE(tf_ink2_route_ctl_high_id, ink2r::kHighId)
INK2_ROUTE(tf_ink2_route_ctl_nan_last, ink2r::kNanLast)
INK2_ROUTE(tf_ink2_route_ctl_sel_den, ink2r::kSelDen)
INK2_ROUTE(tf_ink2_route_ctl_eps_first, ink2r::kEpsFirst)
INK2_ROUTE(tf_ink2_route_ctl_sel_order, ink2r::kSelOrder)
INK2_ROUTE(tf_ink2_route_ctl_expf, ink2r::kExpf)
