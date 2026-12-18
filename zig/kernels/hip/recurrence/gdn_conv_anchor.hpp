#pragma once

// Fuse convolution, normalization, gate/beta, accepted-anchor replay and verification for DK=128 windows.

#include "decode/anchor.hpp"
#include "recurrence/gdn_wave_sum.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace tf {
namespace rocm {

struct GdnConvAnchorArgs {
    const void* x;        // qkv [total_rows, channels] in kind (1=f16, 2=bf16)
    int kind;
    const float* weight;  // conv weights [channels, kernel]
    const float* qw;      // q head rms weight [128]
    const float* kw_w;    // k head rms weight [128]
    float eps;
    const void* ga;       // wa [value_heads, x_k] fp16 when x_in!=null, else precomputed a [total_rows, value_heads]
    const void* gb;       // wb [value_heads, x_k] fp16 when x_in!=null, else precomputed b [total_rows, value_heads]
    const float* a_log;   // [value_heads]
    const float* dt_bias; // [value_heads]
    const void* x_in;     // mixed hidden [total_rows, x_k] for fused gdn.a+b (null -> read precomputed ga/gb)
    int x_k;
    float* y;             // output [total_rows, value_heads, dv]
    unsigned int* flags;  // zero-init Q/K conv_state/samples arrival counters [slots * key_heads]
    AnchorRound round;
    int li;
    int slots;
    int max_window;
    int channels;
    int kernel;
    int key_heads;
    int value_heads;
    int dv;
};

__device__ __forceinline__ void gca_lds_barrier() {
#if defined(__GFX11__) || defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}
__device__ __forceinline__ float gca_bf16_up(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float gca_load_kind(const void* p, int kind, long long i) {
    if (kind == 1) return __half2float(static_cast<const __half*>(p)[i]);
    return gca_bf16_up(static_cast<const uint16_t*>(p)[i]);
}

__device__ __forceinline__ float gca_round_kind(float v, int kind) {
    if (kind == 1) return __half2float(__float2half_rn(v));
    if (v != v) return __uint_as_float(0x7fc00000u);
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16) << 16);
}

// Exact 16->8->4->2->1 xor-butterfly wave sum: 0-ULP bit-exact to lane0_sum, 0 ds_bpermute on gfx11/12.
__device__ __forceinline__ float gca_wave_sum(float v) {
#if defined(__GFX11__) || defined(__GFX12__)
    auto step = [&](auto xchg) { v += __uint_as_float(xchg(__float_as_uint(v))); };
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
    return v;
#else
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
    return __shfl(v, 0, 32);
#endif
}

__device__ __forceinline__ float gca_hist_val(const float* conv_state, const float* samples, const int* pidx,
                                              int prev_n, int kept, int channels, int ch, int idx) {
    const int at = prev_n - kept + idx;
    return (at < 0) ? conv_state[static_cast<long long>(kept + at) * channels + ch]
                    : samples[static_cast<long long>(pidx[at]) * channels + ch];
}

template <int ROWS_WG, int STEPS>
struct GdnConvAnchorSm {
    union {
        __attribute__((aligned(16))) float p1_ks[16][128];
        struct {
            __attribute__((aligned(16))) float ks[STEPS][128];
            __attribute__((aligned(16))) float qs[STEPS][128];
        } p2;
    } qk_sm;
    float vs[16][ROWS_WG];
    float gs[16], bs[16], ab_a[4][STEPS], ab_b[4][STEPS];
    int is_qk_last;
};

template <int ROWS_WG>
__device__ __forceinline__ void gca_load_state(float* __restrict__ state, int dv, int bx, int hv, int wave, int lane,
                                               float (&s)[ROWS_WG / 8][4]) {
    const int row_base = bx * ROWS_WG;
#pragma unroll
    for (int p = 0; p < ROWS_WG / 8; ++p) {
        const size_t sr = (static_cast<size_t>(hv) * dv + row_base + p * 8 + wave) * 128;
        __attribute__((address_space(1))) float* gs = (__attribute__((address_space(1))) float*)(state + sr);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[p][i] = __builtin_nontemporal_load(gs + lane + i * 32);
    }
}

template <int ROWS_WG, int STEPS = 16>
__device__ __forceinline__ void gca_replay_phase1(const GdnConvAnchorArgs& a, GdnConvAnchorSm<ROWS_WG, STEPS>& sm,
                                                  int bx, int hv, int slot, float (&s)[ROWS_WG / 8][4],
                                                  const AnchorSlot& as, int length, int prev_n) {
    if (prev_n <= 0) return;
    constexpr int DK = 128, WAVES = 8, RPW = ROWS_WG / WAVES;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int hk = hv / (a.value_heads / a.key_heads), row_base = bx * ROWS_WG;
    const size_t kw = static_cast<size_t>(a.key_heads) * DK, vw = static_cast<size_t>(a.value_heads) * a.dv;
    const size_t vh = static_cast<size_t>(a.value_heads);
    float* __restrict__ state = reinterpret_cast<float*>(as.state);
    const int* pidx = a.round.prev_idx + static_cast<size_t>(slot) * a.max_window;
    const float* pk = reinterpret_cast<const float*>(as.prev_kept);
    const float* pv = pk + static_cast<size_t>(a.max_window) * kw;
    const float* pg = pv + static_cast<size_t>(a.max_window) * vw;
    const float* pb = pg + static_cast<size_t>(a.max_window) * vh;

    const int nvec = prev_n * (DK / 4);
    for (int i = tid; i < nvec; i += 256) {
        const int elem = i * 4, step = elem / DK, col = elem - step * DK, src_row = pidx[step];
        const float4 key = *reinterpret_cast<const float4*>(pk + (static_cast<size_t>(src_row) * a.key_heads + hk) * DK + col);
        sm.qk_sm.p1_ks[step][col] = key.x; sm.qk_sm.p1_ks[step][col + 1] = key.y;
        sm.qk_sm.p1_ks[step][col + 2] = key.z; sm.qk_sm.p1_ks[step][col + 3] = key.w;
    }
    for (int i = tid; i < prev_n; i += 256) {
        const size_t step = static_cast<size_t>(pidx[i]) * vh + hv;
        sm.gs[i] = pg[step]; sm.bs[i] = pb[step];
    }
    for (int i = tid; i < prev_n * ROWS_WG; i += 256) {
        const int step = i / ROWS_WG, which = i - step * ROWS_WG;
        sm.vs[step][which] = pv[(static_cast<size_t>(pidx[step]) * vh + hv) * a.dv + row_base + which];
    }
    gca_lds_barrier();
    for (int tt = 0; tt < prev_n; ++tt) {
        const float decay = sm.gs[tt], step_beta = sm.bs[tt];
        float held[4], rem[RPW];
#pragma unroll
        for (int i = 0; i < 4; ++i) held[i] = sm.qk_sm.p1_ks[tt][lane + i * 32];
#pragma unroll
        for (int p = 0; p < RPW; ++p) rem[p] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float hi = held[i];
#pragma unroll
            for (int p = 0; p < RPW; ++p) {
                s[p][i] = s[p][i] * decay;
                rem[p] = rem[p] + s[p][i] * hi;
            }
        }
        gca_wave_sum_arr<RPW>(rem);
        float dlt[RPW];
#pragma unroll
        for (int p = 0; p < RPW; ++p) dlt[p] = (sm.vs[tt][p * WAVES + wave] - rem[p]) * step_beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float hi = held[i];
#pragma unroll
            for (int p = 0; p < RPW; ++p) s[p][i] = s[p][i] + hi * dlt[p];
        }
    }
    if (length != 1) {
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            const size_t sr = (static_cast<size_t>(hv) * a.dv + row_base + p * WAVES + wave) * DK;
            __attribute__((address_space(1))) float* gso = (__attribute__((address_space(1))) float*)(state + sr);
#pragma unroll
            for (int i = 0; i < 4; ++i) __builtin_nontemporal_store(s[p][i], gso + lane + i * 32);
        }
    }
    gca_lds_barrier();
}

template <int ROWS_WG, int STEPS = 16, bool DO_PHASE1 = true>
__device__ __forceinline__ void gdn_conv_anchor_128_core(const GdnConvAnchorArgs& a, GdnConvAnchorSm<ROWS_WG, STEPS>& sm,
                                                         int bx, int hv, int slot, float (&s)[ROWS_WG / 8][4],
                                                         const AnchorSlot& as, int length, int prev_n) {
    static_assert(ROWS_WG == 16 || ROWS_WG == 32 || ROWS_WG == 64, "ROWS_WG must be 16, 32, or 64");
    constexpr int DK = 128, WAVES = 8, RPW = ROWS_WG / WAVES, V_WAVES = (ROWS_WG + 31) / 32;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int v_per_k = a.value_heads / a.key_heads, hk = hv / v_per_k, row_base = bx * ROWS_WG;
    const size_t kw = static_cast<size_t>(a.key_heads) * DK, vw = static_cast<size_t>(a.value_heads) * a.dv;
    const size_t vh = static_cast<size_t>(a.value_heads);
    float* __restrict__ state = reinterpret_cast<float*>(as.state);
    auto& ks = sm.qk_sm.p2.ks;
    auto& qs = sm.qk_sm.p2.qs;
    auto& vs = sm.vs;
    auto& gs = sm.gs;
    auto& bs = sm.bs;
    auto& ab_a = sm.ab_a;
    auto& ab_b = sm.ab_b;
    auto& is_qk_last = sm.is_qk_last;
    const int* pidx = a.round.prev_idx + static_cast<size_t>(slot) * a.max_window;

    if constexpr (DO_PHASE1) gca_replay_phase1<ROWS_WG, STEPS>(a, sm, bx, hv, slot, s, as, length, prev_n);
    if (length <= 0) return;

    // Phase 2AB: 8-wave concurrent conv+SiLU+RMSNorm (wave 0=Q, wave 1=K, waves 2..2+V_WAVES-1=V) + a/b (waves 4..7).
    const long long row0 = a.round.first[slot];
    const int kept = a.kernel - 1;
    const char* xbase = static_cast<const char*>(a.x) + row0 * a.channels * 2;
    float* __restrict__ conv_state = reinterpret_cast<float*>(as.conv);
    float* __restrict__ samples = reinterpret_cast<float*>(as.samples);
    float* __restrict__ cur_k = reinterpret_cast<float*>(as.cur_kept);
    float* __restrict__ cur_v = cur_k + static_cast<size_t>(a.max_window) * kw;
    float* __restrict__ cur_g = cur_v + static_cast<size_t>(a.max_window) * vw;
    float* __restrict__ cur_b = cur_g + static_cast<size_t>(a.max_window) * vh;

    if (wave < 2) {
        // Wave 0 = Q (128 ch), Wave 1 = K (128 ch): 4 channels/lane, 0 barriers in r loop, 0-ULP wave sum.
        const bool is_q = (wave == 0);
        const int base_ch = (is_q ? 0 : static_cast<int>(kw)) + hk * DK;
        const float* qkw_p = is_q ? a.qw : a.kw_w;
        float qkw[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) qkw[j] = qkw_p[lane + 32 * j];

        if (kept == 3) {
            float h0[4], h1[4], h2[4];
            float4 tw[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ch = base_ch + lane + 32 * j;
                tw[j] = *reinterpret_cast<const float4*>(a.weight + static_cast<long long>(ch) * 4);
                h0[j] = gca_hist_val(conv_state, samples, pidx, prev_n, 3, a.channels, ch, 0);
                h1[j] = gca_hist_val(conv_state, samples, pidx, prev_n, 3, a.channels, ch, 1);
                h2[j] = gca_hist_val(conv_state, samples, pidx, prev_n, 3, a.channels, ch, 2);
            }
            for (int r = 0; r < length; ++r) {
                float yv[4];
                float sum = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ch = base_ch + lane + 32 * j;
                    const float smp = gca_load_kind(xbase, a.kind, static_cast<long long>(r) * a.channels + ch);
                    float acc = 0.f;
                    acc += h0[j] * tw[j].x;
                    acc += h1[j] * tw[j].y;
                    acc += h2[j] * tw[j].z;
                    acc += smp * tw[j].w;
                    const float yval = acc * (1.f / (1.f + expf(-acc)));
                    yv[j] = yval;
                    float ysq = yval * yval;
                    asm("" : "+v"(ysq));
                    sum += ysq;
                    h0[j] = h1[j];
                    h1[j] = h2[j];
                    h2[j] = smp;
                }
                const float inv = rsqrtf(gca_wave_sum(sum) / 128.f + a.eps);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = lane + 32 * j;
                    if (is_q) qs[r][d] = yv[j] * inv * qkw[j];
                    else ks[r][d] = yv[j] * inv * qkw[j];
                }
            }
        } else {
            for (int r = 0; r < length; ++r) {
                float yv[4];
                float sum = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ch = base_ch + lane + 32 * j;
                    const float* taps = a.weight + static_cast<long long>(ch) * a.kernel;
                    float acc = 0.f;
                    for (int tap = 0; tap < kept; ++tap) {
                        const int src_r = r - kept + tap;
                        const float v =
                            (src_r >= 0) ? gca_load_kind(xbase, a.kind, static_cast<long long>(src_r) * a.channels + ch)
                                         : gca_hist_val(conv_state, samples, pidx, prev_n, kept, a.channels, ch,
                                                        kept + src_r);
                        acc += v * taps[tap];
                    }
                    const float smp = gca_load_kind(xbase, a.kind, static_cast<long long>(r) * a.channels + ch);
                    acc += smp * taps[kept];
                    const float yval = acc * (1.f / (1.f + expf(-acc)));
                    yv[j] = yval;
                    float ysq = yval * yval;
                    asm("" : "+v"(ysq));
                    sum += ysq;
                }
                const float inv = rsqrtf(gca_wave_sum(sum) / 128.f + a.eps);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = lane + 32 * j;
                    if (is_q) qs[r][d] = yv[j] * inv * qkw[j];
                    else ks[r][d] = yv[j] * inv * qkw[j];
                }
            }
        }
    } else if (wave < 2 + V_WAVES) {
        // Waves 2..2+V_WAVES-1 = V (ROWS_WG disjoint channels): 1 channel/lane, 0 barriers in r loop.
        const int vi = (wave - 2) * 32 + lane;
        if (vi < ROWS_WG) {
        const int v_ch = 2 * static_cast<int>(kw) + hv * a.dv + row_base + vi;
        if (kept == 3) {
            const float4 vw4 = *reinterpret_cast<const float4*>(a.weight + static_cast<long long>(v_ch) * 4);
            float h0 = gca_hist_val(conv_state, samples, pidx, prev_n, 3, a.channels, v_ch, 0);
            float h1 = gca_hist_val(conv_state, samples, pidx, prev_n, 3, a.channels, v_ch, 1);
            float h2 = gca_hist_val(conv_state, samples, pidx, prev_n, 3, a.channels, v_ch, 2);
            if (prev_n > 0 && length > 1) {
                conv_state[0LL * a.channels + v_ch] = h0;
                conv_state[1LL * a.channels + v_ch] = h1;
                conv_state[2LL * a.channels + v_ch] = h2;
            }
            for (int r = 0; r < length; ++r) {
                const float vsmp = gca_load_kind(xbase, a.kind, static_cast<long long>(r) * a.channels + v_ch);
                float vacc = 0.f;
                vacc += h0 * vw4.x;
                vacc += h1 * vw4.y;
                vacc += h2 * vw4.z;
                vacc += vsmp * vw4.w;
                const float vy = vacc * (1.f / (1.f + expf(-vacc)));
                vs[r][vi] = vy;
                cur_v[static_cast<long long>(r) * vw + static_cast<long long>(hv) * a.dv + row_base + vi] = vy;
                h0 = h1;
                h1 = h2;
                h2 = vsmp;
                if (length > 1) samples[static_cast<long long>(r) * a.channels + v_ch] = vsmp;
            }
            if (length == 1) {
                conv_state[0LL * a.channels + v_ch] = h0;
                conv_state[1LL * a.channels + v_ch] = h1;
                conv_state[2LL * a.channels + v_ch] = h2;
            }
        } else {
            const float* vtaps = a.weight + static_cast<long long>(v_ch) * a.kernel;
            if (prev_n > 0 && length > 1) {
                for (int t = 0; t < kept; ++t) {
                    const float v = gca_hist_val(conv_state, samples, pidx, prev_n, kept, a.channels, v_ch, t);
                    conv_state[static_cast<long long>(t) * a.channels + v_ch] = v;
                }
            }
            for (int r = 0; r < length; ++r) {
                float vacc = 0.f;
                for (int tap = 0; tap < kept; ++tap) {
                    const int src_r = r - kept + tap;
                    const float v =
                        (src_r >= 0) ? gca_load_kind(xbase, a.kind, static_cast<long long>(src_r) * a.channels + v_ch)
                                     : gca_hist_val(conv_state, samples, pidx, prev_n, kept, a.channels, v_ch,
                                                    kept + src_r);
                    vacc += v * vtaps[tap];
                }
                const float vsmp = gca_load_kind(xbase, a.kind, static_cast<long long>(r) * a.channels + v_ch);
                vacc += vsmp * vtaps[kept];
                const float vy = vacc * (1.f / (1.f + expf(-vacc)));
                vs[r][vi] = vy;
                cur_v[static_cast<long long>(r) * vw + static_cast<long long>(hv) * a.dv + row_base + vi] = vy;
                if (length > 1) samples[static_cast<long long>(r) * a.channels + v_ch] = vsmp;
            }
            if (length == 1) {
                const float vsmp = gca_load_kind(xbase, a.kind, v_ch);
                for (int t = 0; t < kept - 1; ++t) {
                    const float v = gca_hist_val(conv_state, samples, pidx, prev_n, kept, a.channels, v_ch, t + 1);
                    conv_state[static_cast<long long>(t) * a.channels + v_ch] = v;
                }
                if (kept > 0) conv_state[static_cast<long long>(kept - 1) * a.channels + v_ch] = vsmp;
            }
        }
        }
    } else if (wave >= 4) {
        // Waves 4..7 = fused FP16 gdn.a+b dot (128 threads, 0-ULP identical 4-wave split) or precomputed ga/gb.
        if (a.x_in != nullptr && a.x_k > 0) {
            const int lw = wave - 4;
            const int ltid = lw * 32 + lane;
            const int kv = a.x_k >> 3;
            const uint4* wa_g =
                reinterpret_cast<const uint4*>(static_cast<const __half*>(a.ga) + static_cast<long long>(hv) * a.x_k);
            const uint4* wb_g =
                reinterpret_cast<const uint4*>(static_cast<const __half*>(a.gb) + static_cast<long long>(hv) * a.x_k);
            const uint4* x_g = reinterpret_cast<const uint4*>(a.x_in) + row0 * kv;
            for (int r0 = 0; r0 < length; r0 += 8) {
                const int rn = (length - r0 < 8) ? (length - r0) : 8;
                float aa[8], ab[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) { aa[r] = 0.f; ab[r] = 0.f; }
                for (int iv = ltid; iv < kv; iv += 128) {
                    const uint4 va = wa_g[iv];
                    const uint4 vb = wb_g[iv];
                    const unsigned int ua[4] = {va.x, va.y, va.z, va.w};
                    const unsigned int ub[4] = {vb.x, vb.y, vb.z, vb.w};
                    for (int r = 0; r < rn; ++r) {
                        const uint4 vx = x_g[static_cast<long long>(r0 + r) * kv + iv];
                        const unsigned int ux[4] = {vx.x, vx.y, vx.z, vx.w};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const __half2 ha = __builtin_bit_cast(__half2, ua[j]);
                            const __half2 hb = __builtin_bit_cast(__half2, ub[j]);
                            float fx0, fx1;
                            if (a.kind == 2) {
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
                for (int r = 0; r < rn; ++r) {
                    const float sa = gca_wave_sum(aa[r]);
                    const float sb = gca_wave_sum(ab[r]);
                    if (lane == 0) { ab_a[lw][r0 + r] = sa; ab_b[lw][r0 + r] = sb; }
                }
            }
        } else if (wave == 4 && lane < length) {
            const long long gi = (row0 + lane) * a.value_heads + hv;
            const float beta_v = 1.f / (1.f + expf(-gca_load_kind(a.gb, a.kind, gi)));
            const float xg = gca_load_kind(a.ga, a.kind, gi) + a.dt_bias[hv];
            const float soft = xg > 20.f ? xg : log1pf(expf(xg));
            const float gate_v = expf(-expf(a.a_log[hv]) * soft);
            gs[lane] = gate_v;
            bs[lane] = beta_v;
            if (bx == 0) { const int out_i = lane * a.value_heads + hv; cur_g[out_i] = gate_v; cur_b[out_i] = beta_v; }
        }
    }
    gca_lds_barrier();
    asm volatile("" ::: "memory");

    // Finalize gs/bs (if fused a/b) and arrive on Q/K flag (all WGs have now finished reading Q/K conv_state/samples).
    if (a.x_in != nullptr && a.x_k > 0 && tid < length) {
        const float av = gca_round_kind((ab_a[0][tid] + ab_a[1][tid]) + (ab_a[2][tid] + ab_a[3][tid]), a.kind);
        const float bv = gca_round_kind((ab_b[0][tid] + ab_b[1][tid]) + (ab_b[2][tid] + ab_b[3][tid]), a.kind);
        const float beta_v = 1.f / (1.f + expf(-bv));
        const float xg = av + a.dt_bias[hv];
        const float soft = xg > 20.f ? xg : log1pf(expf(xg));
        const float gate_v = expf(-expf(a.a_log[hv]) * soft);
        gs[tid] = gate_v;
        bs[tid] = beta_v;
        if (bx == 0) { const int out_i = tid * a.value_heads + hv; cur_g[out_i] = gate_v; cur_b[out_i] = beta_v; }
    }
    if (tid == 0) {
        const int fidx = slot * a.key_heads + hk;
        const int total_qk_wgs = (a.dv / ROWS_WG) * v_per_k;
        const unsigned int prev =
            __scoped_atomic_fetch_add(&a.flags[fidx], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        is_qk_last = (static_cast<int>(prev) == total_qk_wgs - 1) ? 1 : 0;
        if (is_qk_last) __scoped_atomic_store_n(&a.flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    gca_lds_barrier();

    // Phase 2C: verify current round rows on in-register S_committed, writing flat y directly.
    float* __restrict__ y0 = a.y + row0 * vw;
    for (int tt = 0; tt < length; ++tt) {
        const float decay = gs[tt];
        const float step_beta = bs[tt];
        float held[4], qv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            held[i] = ks[tt][lane + i * 32];
            qv[i] = qs[tt][lane + i * 32];
        }
        float rem[RPW];
#pragma unroll
        for (int p = 0; p < RPW; ++p) rem[p] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float hi = held[i];
#pragma unroll
            for (int p = 0; p < RPW; ++p) {
                s[p][i] = s[p][i] * decay;
                rem[p] = rem[p] + s[p][i] * hi;
            }
        }
        gca_wave_sum_arr<RPW>(rem);
        float dlt[RPW], ro[RPW];
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            dlt[p] = (vs[tt][p * WAVES + wave] - rem[p]) * step_beta;
            ro[p] = 0.f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float hi = held[i], qi = qv[i];
#pragma unroll
            for (int p = 0; p < RPW; ++p) {
                s[p][i] = s[p][i] + hi * dlt[p];
                ro[p] = ro[p] + s[p][i] * qi;
            }
        }
        gca_wave_sum_arr<RPW>(ro);
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            if (lane == 0) {
                const int row = row_base + p * WAVES + wave;
                y0[(static_cast<size_t>(tt) * vh + hv) * a.dv + row] = ro[p];
            }
        }
    }
    if (length == 1) {
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            const int row = row_base + p * WAVES + wave;
            const size_t sr = (static_cast<size_t>(hv) * a.dv + row) * DK;
            __attribute__((address_space(1))) float* gso = (__attribute__((address_space(1))) float*)(state + sr);
#pragma unroll
            for (int i = 0; i < 4; ++i) __builtin_nontemporal_store(s[p][i], gso + lane + i * 32);
        }
    }

    // Zero-WAR-race commit of Q/K conv_state, samples, and cur_k by the last arriving WG (all 256 threads coalesced).
    if (is_qk_last) {
        asm volatile("" ::: "memory");
        const bool is_q = (tid < 128);
        const int d = tid & 127;
        const int ch = (is_q ? 0 : static_cast<int>(kw)) + hk * DK + d;
        if (length > 1) {
            if (prev_n > 0) {
                if (kept == 3) {
                    const float c0 = gca_hist_val(conv_state, samples, pidx, prev_n, 3, a.channels, ch, 0);
                    const float c1 = gca_hist_val(conv_state, samples, pidx, prev_n, 3, a.channels, ch, 1);
                    const float c2 = gca_hist_val(conv_state, samples, pidx, prev_n, 3, a.channels, ch, 2);
                    conv_state[0LL * a.channels + ch] = c0;
                    conv_state[1LL * a.channels + ch] = c1;
                    conv_state[2LL * a.channels + ch] = c2;
                } else {
                    for (int t = 0; t < kept; ++t) conv_state[static_cast<long long>(t) * a.channels + ch] = gca_hist_val(conv_state, samples, pidx, prev_n, kept, a.channels, ch, t);
                }
            }
            for (int r = 0; r < length; ++r) {
                samples[static_cast<long long>(r) * a.channels + ch] =
                    gca_load_kind(xbase, a.kind, static_cast<long long>(r) * a.channels + ch);
            }
        } else {
            const float x0 = gca_load_kind(xbase, a.kind, ch);
            if (kept == 3) {
                const float c0 = gca_hist_val(conv_state, samples, pidx, prev_n, 3, a.channels, ch, 1);
                const float c1 = gca_hist_val(conv_state, samples, pidx, prev_n, 3, a.channels, ch, 2);
                conv_state[0LL * a.channels + ch] = c0;
                conv_state[1LL * a.channels + ch] = c1;
                conv_state[2LL * a.channels + ch] = x0;
            } else {
                for (int t = 0; t < kept - 1; ++t) conv_state[static_cast<long long>(t) * a.channels + ch] = gca_hist_val(conv_state, samples, pidx, prev_n, kept, a.channels, ch, t + 1);
                if (kept > 0) conv_state[static_cast<long long>(kept - 1) * a.channels + ch] = x0;
            }
        }
        if (!is_q) {
            for (int r = 0; r < length; ++r)
                cur_k[static_cast<long long>(r) * kw + static_cast<long long>(hk) * DK + d] = ks[r][d];
        }
    }
}

// Grid = (dv / ROWS_WG, value_heads, slots), block = (256, 1, 1) (8 waves, ROWS_WG/8 rows/wave).
template <int ROWS_WG, int STEPS = 16>
__device__ __forceinline__ void gdn_conv_anchor_128_body(const GdnConvAnchorArgs a) {
    const int slot = blockIdx.z, length = a.round.count[slot], prev_n = a.round.prev_n[slot];
    if (length <= 0 && prev_n <= 0) return;
    const int bx = blockIdx.x, hv = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const AnchorSlot as = a.round.layer_slots[static_cast<size_t>(a.li) * a.slots + slot];
    float s[ROWS_WG / 8][4];
    gca_load_state<ROWS_WG>(reinterpret_cast<float*>(as.state), a.dv, bx, hv, wave, lane, s);
    __shared__ GdnConvAnchorSm<ROWS_WG, STEPS> sm;
    gdn_conv_anchor_128_core<ROWS_WG, STEPS>(a, sm, bx, hv, slot, s, as, length, prev_n);
}

}  // namespace rocm
}  // namespace tf
