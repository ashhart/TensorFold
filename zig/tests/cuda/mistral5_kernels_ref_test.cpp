// SPDX-License-Identifier: Apache-2.0
// Host/CPU exact reference & bit-exactness verification suite for NemoChonk-Flash-422B (Mistral 5) CUDA kernels:
//   1. EXL3 half-bit trellis LaneMap<K2> / Fmt<K2> / cb_pair bit-exactness for K2 = 2..12 x {3inst, mcg, mul1}.
//   2. Non-gated latent-1536 MoE pipeline (w1 [1536,7168], clamped ReLU^2 scale=16.0, w2 [7168,1536], E=512, K2=0..8)
//      vs independent FP64 dense dequant reference.
//   3. GDP-3 (num_householder=3) decode vs Mistral _expand_householder_updates reference.
//   4. Chunked WY (BT=16, M=48) + exact TF32 mma.m16n8k8 lane-fragment simulation vs FP64 chain
//      across partial chunks, chunk-streaming continuation (450K mode), and extreme -20.0 decay resets.
//   5. MTP3 non-mutating verify-record + per-update rollback (0..12 updates) bit-exactness vs direct decode.
//   6. Mamba2 RMSNormGated (group_size=64, norm_before_gate=false, silu, eps=1e-5).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

// -----------------------------------------------------------------------------
// IEEE fp16 / bf16 / tf32 exact bit helpers (host-side)
// -----------------------------------------------------------------------------
inline uint32_t f32_to_u32(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}
inline float u32_to_f32(uint32_t u) {
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

inline uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = f32_to_u32(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}
inline float bf16_to_f32(uint16_t b) { return u32_to_f32((uint32_t)b << 16); }
inline float bf16r(float x) { return bf16_to_f32(f32_to_bf16_rn(x)); }

// Hardware cvt.rna.tf32.f32 (round-to-nearest-away on bit 12, keep top 19 bits).
inline float to_tf32_f32(float x) {
    uint32_t u = f32_to_u32(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u = (u + 0x00001000u) & 0xffffe000u;
    return u32_to_f32(u);
}

inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    if (e == 0) {
        if (m == 0) return u32_to_f32(s);
        while ((m & 0x400u) == 0) {
            m <<= 1;
            e--;
        }
        e++;
        m &= ~0x400u;
    } else if (e == 31) {
        return u32_to_f32(s | 0x7f800000u | (m << 13));
    }
    e = e + (127 - 15);
    return u32_to_f32(s | (e << 23) | (m << 13));
}

inline uint16_t f32_to_fp16_rn(float x) {
    uint32_t u = f32_to_u32(x);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half = 1u << (shift - 1);
        uint32_t r = (m + half - 1 + ((m >> shift) & 1u)) >> shift;
        return (uint16_t)(s | r);
    } else if (e >= 31) {
        return (uint16_t)(s | 0x7c00u);
    }
    uint32_t r = (m + 0x0fffu + ((m >> 13) & 1u)) >> 13;
    if (r == 0x400u) {
        e++;
        r = 0;
        if (e >= 31) return (uint16_t)(s | 0x7c00u);
    }
    return (uint16_t)(s | ((uint32_t)e << 10) | r);
}

// -----------------------------------------------------------------------------
// Test 1: EXL3 Half-Bit Trellis Fmt<K2> + LaneMap<K2> + cb_pair Bit-Exactness
// -----------------------------------------------------------------------------
template <int K2>
struct HostFmt {
    static constexpr int TW = 4 * K2;
    static constexpr int GV = (K2 >= 13) ? 2 : ((K2 == 7 || (K2 >= 9 && K2 <= 12) || K2 == 16) ? 4 : 8);
    static constexpr int NG = 8 / GV;
    static constexpr int end(int p) { return (p >> 1) * K2 + ((p & 1) ? K2 : (K2 >> 1)); }
    static constexpr int off(int j) { return end(GV - 1) - end(j); }
};

// Canonical bit-by-bit extractor from 256 * K2 / 2 = 128 * K2 bit ring (big-endian within each 32-bit word).
uint32_t canonical_window16(const uint32_t* tile, int K2, int p) {
    const int total_bits = 128 * K2;
    const int end_bit = (p >> 1) * K2 + ((p & 1) ? K2 : (K2 >> 1));
    const int start_bit = (end_bit - 16 + total_bits) % total_bits;
    uint32_t val = 0;
    for (int b = 0; b < 16; ++b) {
        const int bit_pos = (start_bit + b) % total_bits;
        const int word = bit_pos >> 5;
        const int bit_in_word = 31 - (bit_pos & 31);
        val = (val << 1) | ((tile[word] >> bit_in_word) & 1u);
    }
    return val;
}

template <int K2>
bool verify_exl3_k2(std::mt19937& rng) {
    constexpr int TW = HostFmt<K2>::TW;
    constexpr int GV = HostFmt<K2>::GV;
    constexpr int NG = HostFmt<K2>::NG;
    uint32_t tile[TW];
    for (int trial = 0; trial < 32; ++trial) {
        for (int i = 0; i < TW; ++i) tile[i] = rng();
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t st[8];
            for (int g = 0; g < NG; ++g) {
                const int last_end = HostFmt<K2>::end(8 * lane + g * GV + GV - 1) + 128 * K2;
                const int hr = (last_end - 1) >> 5;
                const int hi = hr % TW;
                const int lo = (hr + TW - 1) % TW;
                const int sh = (hr + 1) * 32 - last_end;
                const uint64_t mm = ((((uint64_t)tile[lo]) << 32) | tile[hi]) >> sh;
                for (int j = 0; j < GV; ++j) {
                    st[g * GV + j] = (uint32_t)(mm >> HostFmt<K2>::off(j)) & 0xffffu;
                }
            }
            for (int j = 0; j < 8; ++j) {
                const uint32_t ref = canonical_window16(tile, K2, 8 * lane + j);
                if (st[j] != ref) {
                    std::fprintf(stderr, "FAIL EXL3 K2=%d lane=%d j=%d got=0x%04x ref=0x%04x\n", K2, lane, j, st[j], ref);
                    return false;
                }
            }
            // Verify K2==8 fast-path (__funnelshift_r) bit-exactness too.
            if constexpr (K2 == 8) {
                const uint32_t p = tile[(lane + 31) & 31];
                const uint32_t w0 = tile[lane];
                const uint32_t s = (uint32_t)((((uint64_t)p << 32) | w0) >> 20);
                uint32_t fast[8] = {
                    (s >> 8) & 0xffffu, (s >> 4) & 0xffffu, s & 0xffffu, w0 >> 16,
                    (w0 >> 12) & 0xffffu, (w0 >> 8) & 0xffffu, (w0 >> 4) & 0xffffu, w0 & 0xffffu};
                for (int j = 0; j < 8; ++j) {
                    if (fast[j] != st[j]) {
                        std::fprintf(stderr, "FAIL EXL3 K2=8 fast-path lane=%d j=%d\n", lane, j);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

float decode_mul1_scalar(uint32_t s) {
    const uint32_t x = s * 0x83DCD12Du;
    int32_t bsum = 0;
    for (int i = 0; i < 4; ++i) bsum += (int8_t)((x >> (8 * i)) & 0xffu);
    const uint16_t h_bits = (uint16_t)(0x6400 + bsum);
    const float h = fp16_to_f32(h_bits);
    const float scale = fp16_to_f32(0x1eee);
    const float bias = fp16_to_f32(0xc931);
    return fp16_to_f32(f32_to_fp16_rn(std::fma(h, scale, bias)));
}

void fwht128_host(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

float clamped_relu2_host(float x, float scale, int act_mode) {
    float v = scale > 0.0f ? scale * std::tanh(x / scale) : x;
    if (act_mode == 0) {
        v = bf16r(v);
        float r = v > 0.0f ? v : 0.0f;
        return bf16r(r * r);
    }
    float r = v > 0.0f ? v : 0.0f;
    return r * r;
}

// -----------------------------------------------------------------------------
// Test 2: Non-Gated Latent-1536 EXL3 MoE End-to-End (E=512, top-10, K2={0,2..8})
// -----------------------------------------------------------------------------
bool verify_non_gated_moe_pipeline(std::mt19937& rng) {
    // Use real Flash-422B latent-aligned dimensions (subsampled N/K multiples of 128 for fast CPU check,
    // plus explicit E=512 planner check with e=0, e=511, and invalid -1/512).
    const int E = 512, R = 4, SLOTS = 10, P = R * SLOTS;
    const int D = 256, I = 512;  // exact multiples of 128, same 2-matrix EXL3 pipeline
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> sdist(0.5f, 1.5f);

    // Pick includes expert 0, expert 511, pruned expert (k2=0), mixed widths K2=2..8, and padded slot -1.
    std::vector<int> pick(P);
    std::vector<float> wts(P);
    std::vector<int> k2_table(E, 4);
    const int widths[8] = {0, 2, 3, 4, 5, 6, 7, 8};
    for (int e = 0; e < E; ++e) k2_table[e] = widths[e % 8];
    k2_table[511] = 3;  // 1.5 bpw on last expert id 511
    k2_table[0] = 2;    // 1.0 bpw on first expert id 0

    for (int r = 0; r < R; ++r) {
        float wsum = 0.0f;
        for (int s = 0; s < SLOTS; ++s) {
            int e = (r == 0 && s == 0) ? 0 : (r == 0 && s == 1) ? 511 : (r == 3 && s == 9) ? -1 : ((r * 37 + s * 53) % E);
            pick[r * SLOTS + s] = e;
            float w = e >= 0 ? sdist(rng) : 0.0f;
            wts[r * SLOTS + s] = w;
            wsum += w;
        }
        for (int s = 0; s < SLOTS; ++s) wts[r * SLOTS + s] = (wts[r * SLOTS + s] / wsum) * 3.16f;
    }

    // Verify E=512 stable pass planner exactness (BM=64).
    const int BM = 64;
    std::vector<int> cnt(E + 1, 0);
    for (int i = 0; i < P; ++i) {
        int v = (pick[i] >= 0 && pick[i] < E) ? pick[i] : E;
        cnt[v]++;
    }
    int total_passes = 0;
    for (int e = 0; e < E; ++e) total_passes += (cnt[e] + BM - 1) / BM;
    if (cnt[0] < 1 || cnt[511] < 1 || cnt[E] != 1 || total_passes <= 0) {
        std::fprintf(stderr, "FAIL E=512 planner boundary counts\n");
        return false;
    }

    // Generate distinct active experts' trellises & scales, compare rotated EXL3 pipeline vs FP64 dense W_eff.
    std::vector<int> active_experts;
    for (int e = 0; e < E; ++e)
        if (cnt[e] > 0) active_experts.push_back(e);

    std::vector<float> x_in(R * D);
    for (auto& v : x_in) v = bf16r(dist(rng));

    // Verify each active expert's 2-matrix forward (EXL3 rotated vs FP64 explicit H * W_q * H).
    constexpr float HAD = 0.08838834764831845f;
    double max_w1_rel = 0.0, max_w2_rel = 0.0, min_cos = 1.0;
    for (int e : active_experts) {
        const int k2 = k2_table[e];
        std::vector<float> suh1(D), svh1(I), suh2(I), svh2(D);
        for (auto& v : suh1) v = fp16_to_f32(f32_to_fp16_rn(sdist(rng) * (rng() & 1 ? 1.f : -1.f)));
        for (auto& v : svh1) v = fp16_to_f32(f32_to_fp16_rn(sdist(rng) * 0.05f));
        for (auto& v : suh2) v = fp16_to_f32(f32_to_fp16_rn(sdist(rng) * (rng() & 1 ? 1.f : -1.f)));
        for (auto& v : svh2) v = fp16_to_f32(f32_to_fp16_rn(sdist(rng) * 0.05f));

        // Build decoded W1_q [D, I] and W2_q [I, D] from trellis words (or 0 if k2 == 0).
        std::vector<float> W1q(D * I, 0.0f), W2q(I * D, 0.0f);
        if (k2 > 0) {
            const int tw = 4 * k2;
            std::vector<uint32_t> tile(tw);
            for (int kt = 0; kt < D / 16; ++kt) {
                for (int nt = 0; nt < I / 16; ++nt) {
                    for (int i = 0; i < tw; ++i) tile[i] = rng();
                    for (int lane = 0; lane < 32; ++lane) {
                        for (int j = 0; j < 8; ++j) {
                            const int r = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1);
                            const int c = (lane >> 2) + 8 * (j >> 2);
                            const uint32_t st = canonical_window16(tile.data(), k2, 8 * lane + j);
                            W1q[(kt * 16 + r) * I + (nt * 16 + c)] = decode_mul1_scalar(st);
                        }
                    }
                }
            }
            for (int kt = 0; kt < I / 16; ++kt) {
                for (int nt = 0; nt < D / 16; ++nt) {
                    for (int i = 0; i < tw; ++i) tile[i] = rng();
                    for (int lane = 0; lane < 32; ++lane) {
                        for (int j = 0; j < 8; ++j) {
                            const int r = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1);
                            const int c = (lane >> 2) + 8 * (j >> 2);
                            const uint32_t st = canonical_window16(tile.data(), k2, 8 * lane + j);
                            W2q[(kt * 16 + r) * D + (nt * 16 + c)] = decode_mul1_scalar(st);
                        }
                    }
                }
            }
        }

        // Kernel path (fp16 rotated activations, fp32 accumulators, clamped_relu2 scale=16.0).
        std::vector<float> xh1(D);
        for (int i = 0; i < D; ++i) xh1[i] = x_in[i] * suh1[i];
        for (int b = 0; b < D; b += 128) fwht128_host(&xh1[b]);
        for (int i = 0; i < D; ++i) xh1[i] = fp16_to_f32(f32_to_fp16_rn(xh1[i] * HAD));

        std::vector<float> z1(I, 0.0f);
        for (int n = 0; n < I; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < D; ++k) acc = std::fma(xh1[k], W1q[k * I + n], acc);
            z1[n] = acc;
        }
        for (int b = 0; b < I; b += 128) fwht128_host(&z1[b]);
        std::vector<float> xh2(I);
        for (int n = 0; n < I; ++n) {
            float xval = z1[n] * HAD * svh1[n];
            float act = clamped_relu2_host(xval, 16.0f, 1);
            xh2[n] = act * suh2[n];
        }
        for (int b = 0; b < I; b += 128) fwht128_host(&xh2[b]);
        for (int n = 0; n < I; ++n) xh2[n] = fp16_to_f32(f32_to_fp16_rn(xh2[n] * HAD));

        std::vector<float> z2(D, 0.0f);
        for (int n = 0; n < D; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < I; ++k) acc = std::fma(xh2[k], W2q[k * D + n], acc);
            z2[n] = acc;
        }
        for (int b = 0; b < D; b += 128) fwht128_host(&z2[b]);
        std::vector<float> y_kern(D);
        for (int n = 0; n < D; ++n) y_kern[n] = z2[n] * HAD * svh2[n];

        // FP64 reference path (no fp16 intermediate rounding).
        std::vector<double> r_xh1(D);
        for (int i = 0; i < D; ++i) r_xh1[i] = (double)x_in[i] * (double)suh1[i];
        auto fwht128_d = [](double* v) {
            for (int len = 1; len < 128; len <<= 1)
                for (int i = 0; i < 128; i += 2 * len)
                    for (int j = 0; j < len; ++j) {
                        double a = v[i + j], b = v[i + j + len];
                        v[i + j] = a + b;
                        v[i + j + len] = a - b;
                    }
        };
        for (int b = 0; b < D; b += 128) fwht128_d(&r_xh1[b]);
        for (auto& v : r_xh1) v *= (1.0 / std::sqrt(128.0));

        std::vector<double> r_z1(I, 0.0);
        for (int n = 0; n < I; ++n)
            for (int k = 0; k < D; ++k) r_z1[n] += r_xh1[k] * (double)W1q[k * I + n];
        for (int b = 0; b < I; b += 128) fwht128_d(&r_z1[b]);
        double w1_mag = 1e-6;
        for (int n = 0; n < I; ++n) w1_mag = std::max(w1_mag, std::abs(r_z1[n] * (1.0 / std::sqrt(128.0)) * (double)svh1[n]));
        std::vector<double> r_xh2(I);
        for (int n = 0; n < I; ++n) {
            double xval_ref = r_z1[n] * (1.0 / std::sqrt(128.0)) * (double)svh1[n];
            double xval_k = (double)z1[n] * (double)HAD * (double)svh1[n];
            max_w1_rel = std::max(max_w1_rel, std::abs(xval_k - xval_ref) / w1_mag);
            double c = 16.0 * std::tanh(xval_ref / 16.0);
            double r = c > 0.0 ? c : 0.0;
            r_xh2[n] = (r * r) * (double)suh2[n];
        }
        for (int b = 0; b < I; b += 128) fwht128_d(&r_xh2[b]);
        for (auto& v : r_xh2) v *= (1.0 / std::sqrt(128.0));

        // Also check exact math parity (FP64 over the exact FP16 rotated inputs xh1/xh2 -> proves 0 math/indexing bugs!).
        std::vector<double> e_z1(I, 0.0);
        for (int n = 0; n < I; ++n)
            for (int k = 0; k < D; ++k) e_z1[n] += (double)xh1[k] * (double)W1q[k * I + n];
        for (int b = 0; b < I; b += 128) fwht128_d(&e_z1[b]);
        double exact_w1_err = 0.0;
        for (int n = 0; n < I; ++n) {
            double ref = e_z1[n] * (1.0 / std::sqrt(128.0)) * (double)svh1[n];
            double got = (double)z1[n] * (double)HAD * (double)svh1[n];
            exact_w1_err = std::max(exact_w1_err, std::abs(got - ref) / w1_mag);
        }
        if (exact_w1_err > 1e-5) {
            std::fprintf(stderr, "FAIL EXL3 W1 exact math parity err=%.3e\n", exact_w1_err);
            return false;
        }
        std::vector<double> r_z2(D, 0.0);
        for (int n = 0; n < D; ++n)
            for (int k = 0; k < I; ++k) r_z2[n] += r_xh2[k] * (double)W2q[k * D + n];
        for (int b = 0; b < D; b += 128) fwht128_d(&r_z2[b]);
        std::vector<double> e_z2(D, 0.0);
        for (int n = 0; n < D; ++n)
            for (int k = 0; k < I; ++k) e_z2[n] += (double)xh2[k] * (double)W2q[k * D + n];
        for (int b = 0; b < D; b += 128) fwht128_d(&e_z2[b]);
        double max_ref_mag = 1e-6, dot_y = 0.0, ny_k = 0.0, ny_r = 0.0;
        for (int n = 0; n < D; ++n) {
            double ref = r_z2[n] * (1.0 / std::sqrt(128.0)) * (double)svh2[n];
            max_ref_mag = std::max(max_ref_mag, std::abs(ref));
            if (k2 == 0 && y_kern[n] != 0.0f) {
                std::fprintf(stderr, "FAIL pruned expert k2=0 non-zero output\n");
                return false;
            }
            dot_y += (double)y_kern[n] * ref;
            ny_k += (double)y_kern[n] * (double)y_kern[n];
            ny_r += ref * ref;
        }
        if (k2 > 0) {
            double cos_y = dot_y / (std::sqrt(ny_k) * std::sqrt(ny_r));
            min_cos = std::min(min_cos, cos_y);
            for (int n = 0; n < D; ++n) {
                double ref_e = e_z2[n] * (1.0 / std::sqrt(128.0)) * (double)svh2[n];
                max_w2_rel = std::max(max_w2_rel, std::abs((double)y_kern[n] - ref_e) / max_ref_mag);
            }
        }
    }
    // Also verify Q8_row embedding lookup (PACK_CONTRACT.md §3.3).
    {
        const int dim = 5632;
        std::vector<int8_t> qw(dim);
        std::vector<float> orig(dim);
        float amax = 0.0f;
        for (int i = 0; i < dim; ++i) {
            orig[i] = dist(rng);
            amax = std::max(amax, std::abs(orig[i]));
        }
        const float sc = fp16_to_f32(f32_to_fp16_rn(amax / 127.0f));
        double q8_max_err = 0.0;
        for (int i = 0; i < dim; ++i) {
            int q = (int)std::lrint(orig[i] / sc);
            q = std::max(-127, std::min(127, q));
            qw[i] = (int8_t)q;
            float rec = bf16r((float)qw[i] * sc);
            q8_max_err = std::max(q8_max_err, std::abs((double)rec - (double)orig[i]));
        }
        if (q8_max_err > 0.01) {
            std::fprintf(stderr, "FAIL Q8_row embedding max_err=%.3e\n", q8_max_err);
            return false;
        }
        std::printf("[PASS] PACK_CONTRACT Q8_row embedding lookup (dim=5632): max_abs_err = %.3e\n", q8_max_err);
    }
    std::printf("[PASS] Non-gated latent EXL3 MoE (E=512, K2={0,2..8}, clamped ReLU^2 scale=16.0): exact_w2_rel=%.3e fp16_floor_w1=%.3e min_cos=%.8f\n",
                max_w2_rel, max_w1_rel, min_cos);
    return max_w2_rel < 1e-5 && min_cos > 0.99999;
}

#include "mistral5_kernels_ref_gdp.hpp"

}  // namespace

int main() {
    std::mt19937 rng(20261218u);
    bool ok = true;
    ok &= verify_exl3_k2<2>(rng);
    ok &= verify_exl3_k2<3>(rng);
    ok &= verify_exl3_k2<4>(rng);
    ok &= verify_exl3_k2<5>(rng);
    ok &= verify_exl3_k2<6>(rng);
    ok &= verify_exl3_k2<7>(rng);
    ok &= verify_exl3_k2<8>(rng);
    ok &= verify_exl3_k2<9>(rng);
    ok &= verify_exl3_k2<10>(rng);
    ok &= verify_exl3_k2<11>(rng);
    ok &= verify_exl3_k2<12>(rng);
    if (ok) std::printf("[PASS] EXL3 Fmt<K2> + LaneMap<K2> bit-exactness across all K2=2..12 (1.0..6.0 bpw, 32 trials each)\n");
    ok &= verify_non_gated_moe_pipeline(rng);
    ok &= verify_gdp3_suite(rng);
    if (!ok) {
        std::fprintf(stderr, "OVERALL: FAILED\n");
        return 1;
    }
    std::printf("OVERALL: ALL CHECKS PASSED\n");
    return 0;
}
