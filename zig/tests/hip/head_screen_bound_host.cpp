// Host harness compiling production head_screen_bound.hpp with bit-accurate full-head and screen simulators.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "exl3/head_screen_bound.hpp"

namespace {

constexpr float kHadScale = 0.08838834764831845f;

inline float ftz_f32(float v, bool ftz) {
    if (!ftz) return v;
    const uint32_t u = tf_exl3::f32_to_u32(v);
    const uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u != 0u && abs_u < 0x00800000u) return tf_exl3::u32_to_f32(u & 0x80000000u);
    return v;
}

inline float fadd(float a, float b, bool ftz) { return ftz_f32(ftz_f32(a, ftz) + ftz_f32(b, ftz), ftz); }
inline float fsub(float a, float b, bool ftz) { return ftz_f32(ftz_f32(a, ftz) - ftz_f32(b, ftz), ftz); }
inline float fmul(float a, float b, bool ftz) { return ftz_f32(ftz_f32(a, ftz) * ftz_f32(b, ftz), ftz); }

inline float daz_f16(float v, bool f16_daz) {
    if (!f16_daz) return v;
    if (tf_exl3::f16_bits_is_subnormal(tf_exl3::screen_f32_to_f16_bits_rn(v))) {
        return tf_exl3::u32_to_f32(tf_exl3::f32_to_u32(v) & 0x80000000u);
    }
    return v;
}

inline float fdot2_sim(float a0, float a1, float b0, float b1, float c, bool ftz, bool f16_daz) {
    const double exact = static_cast<double>(daz_f16(a0, f16_daz)) * static_cast<double>(daz_f16(b0, f16_daz)) +
                         static_cast<double>(daz_f16(a1, f16_daz)) * static_cast<double>(daz_f16(b1, f16_daz)) +
                         static_cast<double>(ftz_f32(c, ftz));
    return ftz_f32(static_cast<float>(exact), ftz);
}

// Worst-case 0-guard-bit truncated 16-term FP16->FP32 WMMA step (adversarial upper bound on hardware truncation).
inline float f32_trunc_from_f64(double d, bool ftz) {
    if (!std::isfinite(d)) return static_cast<float>(d);
    if (d == 0.0) return static_cast<float>(d);
    float f = static_cast<float>(d);
    if (std::isfinite(f)) {
        if (d > 0.0 && static_cast<double>(f) > d) {
            f = tf_exl3::u32_to_f32(tf_exl3::f32_to_u32(f) - 1u);
        } else if (d < 0.0 && static_cast<double>(f) < d) {
            f = tf_exl3::u32_to_f32(tf_exl3::f32_to_u32(f) - 1u);
        }
    }
    return ftz_f32(f, ftz);
}

inline float wmma16_trunc_sim(const float* x16, const float* b16, float acc, bool ftz, bool f16_daz) {
    float s = ftz_f32(acc, ftz);
    for (int k = 0; k < 16; ++k) {
        const double p = static_cast<double>(daz_f16(x16[k], f16_daz)) * static_cast<double>(daz_f16(b16[k], f16_daz));
        s = f32_trunc_from_f64(static_cast<double>(s) + p, ftz);
    }
    return s;
}

// Exact butterfly order of exl3.hip::fwht128 across 128 elements (32 lanes x 4 values).
void fwht128_sim(float v[128], bool ftz) {
    for (int lane = 0; lane < 32; ++lane) {
        float* p = v + 4 * lane;
        const float a = fadd(p[0], p[1], ftz), b = fsub(p[0], p[1], ftz);
        const float c = fadd(p[2], p[3], ftz), d = fsub(p[2], p[3], ftz);
        p[0] = fadd(a, c, ftz);
        p[1] = fadd(b, d, ftz);
        p[2] = fsub(a, c, ftz);
        p[3] = fsub(b, d, ftz);
    }
    for (int m = 1; m < 32; m <<= 1) {
        float next[128];
        for (int lane = 0; lane < 32; ++lane) {
            const int other = lane ^ m;
            for (int j = 0; j < 4; ++j) {
                const float self = v[4 * lane + j];
                const float o = v[4 * other + j];
                next[4 * lane + j] = (lane & m) ? fsub(o, self, ftz) : fadd(self, o, ftz);
            }
        }
        std::memcpy(v, next, sizeof(next));
    }
}

inline float q4_sim(float v, float inv) { return fminf(fmaxf(rintf(v * inv + 7.5f), 0.0f), 15.0f); }

inline float round_kind(float v, int y_kind) {
    if (y_kind == 2) return tf_exl3::screen_round_bf16_rn(v);
    if (y_kind == 1) return tf_exl3::screen_round_f16_rn(v);
    return v;
}

inline float old_ub_safe(float yhat, float xnorm, float enorm) {
    const float raw = yhat + xnorm * enorm;
    if (!tf_exl3::f32_is_finite(raw)) return tf_exl3::f32_pos_inf();
    return raw + tf_exl3::f32_abs(raw) * (1.0f / 254.0f) + 1.0e-5f;
}

}  // namespace

struct TfHsPackBlock {
    int K;
    std::vector<uint8_t> c4;
    std::vector<float> s4;
    std::vector<uint8_t> c2;
    std::vector<float> s2;
    float enorm4[128];
    float enorm6[128];
    float old_e4[128];
    float old_e6[128];
    std::vector<float> w_packed;
};

extern "C" {

float tf_hs_xnorm_ub(float tot, int n_groups) { return tf_exl3::screen_xnorm_ub(tot, n_groups); }

float tf_hs_sqrt_up_from(float s_hat, float a) { return tf_exl3::sqrt_up_from(s_hat, a); }

float tf_hs_old_sqrt_up_from(float s_hat, float a) {
    if (!tf_exl3::f32_is_finite(a) || a < 0.0f) return tf_exl3::f32_pos_inf();
    if (a == 0.0f) return 0.0f;
    return tf_exl3::mul_up(s_hat, 1.0f + 4.0f * tf_exl3::kF32U);
}

float tf_hs_accum_xnorm2(float ss, float xv, uint16_t xbits) {
    return tf_exl3::screen_accum_xnorm2(ss, xv, xbits);
}

uint16_t tf_hs_f32_to_f16_bits(float f) { return tf_exl3::screen_f32_to_f16_bits_rn(f); }

void tf_hs_enorm_bounds(float tot_e4, float tot_e8, float blk_usq, float tot_s4, float tot_s2, float sv, int n_groups,
                        float* out_e4, float* out_e6) {
    tf_exl3::screen_enorm_bounds(tot_e4, tot_e8, blk_usq, tot_s4, tot_s2, sv, n_groups, *out_e4, *out_e6);
}

float tf_hs_ub_safe(float yhat, float xnorm, float enorm, int y_kind) {
    return tf_exl3::screen_ub_safe(yhat, xnorm, enorm, y_kind);
}

float tf_hs_old_ub_safe(float yhat, float xnorm, float enorm) { return old_ub_safe(yhat, xnorm, enorm); }

float tf_hs_round_f16(float f) { return tf_exl3::screen_round_f16_rn(f); }
float tf_hs_round_bf16(float f) { return tf_exl3::screen_round_bf16_rn(f); }

void tf_hs_simulate_block(const float* t_blk, const float* svh_blk, const float* xh, int K, int wk, int screen_mode,
                          int y_kind, int ftz_flag, int f16_daz_flag, float* out_full_f32, float* out_full_rnd,
                          float* out_ub4, float* out_ub6, float* out_old_ub4, float* out_old_ub6,
                          float* out_unguarded_ub4, float* out_unguarded_ub6, float* out_enorm4, float* out_enorm6,
                          float* out_xnorm, float* out_e4_vec_col0, float* out_e8_vec_col0) {
    const bool ftz = (ftz_flag != 0);
    const bool f16_daz = (f16_daz_flag != 0);
    const int G = K / 128;
    std::vector<float> u_mat(static_cast<size_t>(K) * 128);
    for (int k = 0; k < K; ++k) {
        float row[128];
        for (int c = 0; c < 128; ++c) row[c] = tf_exl3::screen_round_f16_rn(t_blk[k * 128 + c]);
        fwht128_sim(row, ftz);
        for (int c = 0; c < 128; ++c) u_mat[k * 128 + c] = fmul(row[c], kHadScale, ftz);
    }

    std::vector<uint8_t> c4(static_cast<size_t>(K) * 128);
    std::vector<uint8_t> c2(static_cast<size_t>(K) * 128);
    std::vector<float> s4(static_cast<size_t>(G) * 128);
    std::vector<float> s2(static_cast<size_t>(G) * 128);
    float tot_u[128] = {}, tot_w[128] = {}, tot_s4[128] = {}, tot_s2[128] = {};
    float tot_e4[128] = {}, tot_e8[128] = {};

    for (int g = 0; g < G; ++g) {
        for (int j = 0; j < 128; ++j) {
            const float sv = tf_exl3::screen_round_f16_rn(svh_blk[j]);
            float ss = 0.0f, u_ss = 0.0f;
            for (int i = 0; i < 128; ++i) {
                const float u = u_mat[(g * 128 + i) * 128 + j];
                const float v = fmul(u, sv, ftz);
                u_ss = fadd(u_ss, fmul(u, u, ftz), ftz);
                ss = fadd(ss, fmul(v, v, ftz), ftz);
            }
            float s4v = 0.3352f * sqrtf(ss * (1.0f / 128.0f));
            for (int it = 0; it < 4 && s4v > 0.0f; ++it) {
                const float inv = 1.0f / s4v;
                float num = 0.0f, den = 0.0f;
                for (int i = 0; i < 128; ++i) {
                    const float v = fmul(u_mat[(g * 128 + i) * 128 + j], sv, ftz);
                    const float l = q4_sim(v, inv) - 7.5f;
                    num += v * l;
                    den += l * l;
                }
                if (!(num > 0.0f) || !(den > 0.0f)) break;
                s4v = num / den;
            }
            const float s4q = tf_exl3::screen_round_f16_rn(s4v);
            const float inv4 = s4q > 0.0f ? 1.0f / s4q : 0.0f;
            s4[g * 128 + j] = s4q;
            float err4_ss = 0.0f;
            for (int i = 0; i < 128; ++i) {
                const int idx = (g * 128 + i) * 128 + j;
                const float v = fmul(u_mat[idx], sv, ftz);
                const float cf = q4_sim(v, inv4);
                c4[idx] = static_cast<uint8_t>(cf);
                const float e4 = fsub(v, fmul(cf - 7.5f, s4q, ftz), ftz);
                if (j == 0 && out_e4_vec_col0 != nullptr) out_e4_vec_col0[g * 128 + i] = e4;
                err4_ss = fadd(err4_ss, fmul(e4, e4, ftz), ftz);
            }
            float s2v = 0.3352f * sqrtf(err4_ss * (1.0f / 128.0f));
            for (int it = 0; it < 4 && s2v > 0.0f; ++it) {
                const float inv = 1.0f / s2v;
                float num = 0.0f, den = 0.0f;
                for (int i = 0; i < 128; ++i) {
                    const int idx = (g * 128 + i) * 128 + j;
                    const float v = fmul(u_mat[idx], sv, ftz);
                    const float r4 = fsub(v, fmul(static_cast<float>(c4[idx]) - 7.5f, s4q, ftz), ftz);
                    const float l = q4_sim(r4, inv) - 7.5f;
                    num += r4 * l;
                    den += l * l;
                }
                if (!(num > 0.0f) || !(den > 0.0f)) break;
                s2v = num / den;
            }
            const float s2q = tf_exl3::screen_round_f16_rn(s2v);
            const float inv2 = s2q > 0.0f ? 1.0f / s2q : 0.0f;
            s2[g * 128 + j] = s2q;
            float err8_ss = 0.0f;
            for (int i = 0; i < 128; ++i) {
                const int idx = (g * 128 + i) * 128 + j;
                const float v = fmul(u_mat[idx], sv, ftz);
                const float r4 = fsub(v, fmul(static_cast<float>(c4[idx]) - 7.5f, s4q, ftz), ftz);
                const float cf = q4_sim(r4, inv2);
                c2[idx] = static_cast<uint8_t>(cf);
                const float e8 = fsub(r4, fmul(cf - 7.5f, s2q, ftz), ftz);
                if (j == 0 && out_e8_vec_col0 != nullptr) out_e8_vec_col0[g * 128 + i] = e8;
                err8_ss = fadd(err8_ss, fmul(e8, e8, ftz), ftz);
            }
            tot_u[j] = fadd(tot_u[j], u_ss, ftz);
            tot_w[j] = fadd(tot_w[j], ss, ftz);
            tot_s4[j] = fadd(tot_s4[j], fmul(s4q, s4q, ftz), ftz);
            tot_s2[j] = fadd(tot_s2[j], fmul(s2q, s2q, ftz), ftz);
            tot_e4[j] = fadd(tot_e4[j], err4_ss, ftz);
            tot_e8[j] = fadd(tot_e8[j], err8_ss, ftz);
        }
    }

    float sh_u[4] = {};
    for (int w = 0; w < 4; ++w) {
        float lane_v[32];
        for (int l = 0; l < 32; ++l) lane_v[l] = tot_u[w * 32 + l];
        for (int o = 16; o > 0; o >>= 1) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = fadd(lane_v[l], lane_v[l ^ o], ftz);
            std::memcpy(lane_v, nxt, sizeof(nxt));
        }
        sh_u[w] = lane_v[0];
    }
    const float blk_usq = fadd(fadd(sh_u[0], sh_u[1], ftz), fadd(sh_u[2], sh_u[3], ftz), ftz);

    float enorm4[128], enorm6[128], old_e4[128], old_e6[128];
    for (int j = 0; j < 128; ++j) {
        const float sv = tf_exl3::screen_round_f16_rn(svh_blk[j]);
        tf_exl3::screen_enorm_bounds(tot_e4[j], tot_e8[j], blk_usq, tot_s4[j], tot_s2[j], sv, G, enorm4[j], enorm6[j]);
        const float old_eps = 1.0e-3f * sqrtf(tot_w[j]);
        old_e4[j] = sqrtf(tot_e4[j]) * 1.0001f + old_eps;
        old_e6[j] = sqrtf(tot_e8[j]) * 1.0001f + old_eps;
        if (out_enorm4 != nullptr) out_enorm4[j] = enorm4[j];
        if (out_enorm6 != nullptr) out_enorm6[j] = enorm6[j];
    }

    // Full-head exl3.hip linear_body_nb<K2, wk> simulation.
    std::vector<float> xr(static_cast<size_t>(K));
    std::vector<uint16_t> xbits(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        xr[k] = tf_exl3::screen_round_f16_rn(xh[k]);
        xbits[k] = tf_exl3::screen_f32_to_f16_bits_rn(xh[k]);
    }
    const int per_wave = (K >> 4) / wk;
    float wave_acc[8][128] = {};
    for (int w = 0; w < wk; ++w) {
        const int kt0 = w * per_wave;
        for (int c = 0; c < 128; ++c) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int kt = 0; kt < per_wave; ++kt) {
                const int kbase = 16 * (kt0 + kt);
                for (int q = 0; q < 4; ++q) {
                    const int k0 = kbase + 2 * q;
                    const float t0 = tf_exl3::screen_round_f16_rn(t_blk[k0 * 128 + c]);
                    const float t1 = tf_exl3::screen_round_f16_rn(t_blk[(k0 + 1) * 128 + c]);
                    s0 = fdot2_sim(t0, t1, xr[k0], xr[k0 + 1], s0, ftz, f16_daz);
                }
                for (int q = 0; q < 4; ++q) {
                    const int k0 = kbase + 8 + 2 * q;
                    const float t0 = tf_exl3::screen_round_f16_rn(t_blk[k0 * 128 + c]);
                    const float t1 = tf_exl3::screen_round_f16_rn(t_blk[(k0 + 1) * 128 + c]);
                    s1 = fdot2_sim(t0, t1, xr[k0], xr[k0 + 1], s1, ftz, f16_daz);
                }
            }
            wave_acc[w][c] = fadd(s0, s1, ftz);
        }
    }
    float full_v[128];
    for (int c = 0; c < 128; ++c) {
        float sum = wave_acc[0][c];
        for (int w = 1; w < wk; ++w) sum = fadd(sum, wave_acc[w][c], ftz);
        full_v[c] = sum;
    }
    fwht128_sim(full_v, ftz);
    for (int c = 0; c < 128; ++c) {
        const float sv = tf_exl3::screen_round_f16_rn(svh_blk[c]);
        const float v = fmul(fmul(full_v[c], kHadScale, ftz), sv, ftz);
        out_full_f32[c] = v;
        out_full_rnd[c] = round_kind(v, y_kind);
    }

    // Stage 1 and Stage 2 screen simulation.
    std::vector<float> gsum(static_cast<size_t>(G), 0.0f);
    std::vector<float> gnorm2(static_cast<size_t>(G), 0.0f);
    std::vector<float> gnorm2_ung(static_cast<size_t>(G), 0.0f);
    std::vector<float> gsum32(static_cast<size_t>(4 * G), 0.0f);
    for (int g = 0; g < G; ++g) {
        float s = 0.0f, ss = 0.0f, ss_ung = 0.0f;
        for (int i = 0; i < 128; ++i) {
            const float xv = xr[g * 128 + i];
            s = fadd(s, xv, ftz);
            ss = tf_exl3::screen_accum_xnorm2(ss, xv, xbits[g * 128 + i]);
            ss_ung = fadd(ss_ung, fmul(xv, xv, ftz), ftz);
        }
        gsum[g] = s;
        gnorm2[g] = ss;
        gnorm2_ung[g] = ss_ung;
    }
    for (int gh = 0; gh < 4 * G; ++gh) {
        float sh = 0.0f;
        for (int i = 0; i < 32; ++i) sh = fadd(sh, xr[gh * 32 + i], ftz);
        gsum32[gh] = sh;
    }
    float tot_x = 0.0f, tot_x_ung = 0.0f;
    for (int g = 0; g < G; ++g) {
        tot_x = fadd(tot_x, gnorm2[g], ftz);
        tot_x_ung = fadd(tot_x_ung, gnorm2_ung[g], ftz);
    }
    const float xn = tf_exl3::screen_xnorm_ub(tot_x, G);
    const float xn_ung = tf_exl3::screen_xnorm_ub(tot_x_ung, G);
    const float old_xn = sqrtf(tot_x_ung) * 1.0001f;
    if (out_xnorm != nullptr) *out_xnorm = xn;

    for (int j = 0; j < 128; ++j) {
        float yhat4 = 0.0f;
        for (int g = 0; g < G; ++g) {
            float acc = 0.0f;
            if (screen_mode == 0) {
                for (int i = 0; i < 128; i += 2) {
                    const float h0 = 16.0f + static_cast<float>(c4[(g * 128 + i) * 128 + j]);
                    const float h1 = 16.0f + static_cast<float>(c4[(g * 128 + i + 1) * 128 + j]);
                    acc = fdot2_sim(h0, h1, xr[g * 128 + i], xr[g * 128 + i + 1], acc, ftz, f16_daz);
                }
            } else {
                for (int k16 = 0; k16 < 8; ++k16) {
                    float b16[16];
                    for (int i = 0; i < 16; ++i) b16[i] = 16.0f + static_cast<float>(c4[(g * 128 + k16 * 16 + i) * 128 + j]);
                    acc = wmma16_trunc_sim(&xr[g * 128 + k16 * 16], b16, acc, ftz, f16_daz);
                }
            }
            const float diff = fsub(acc, fmul(23.5f, gsum[g], ftz), ftz);
            yhat4 = fadd(yhat4, fmul(s4[g * 128 + j], diff, ftz), ftz);
        }
        out_ub4[j] = tf_exl3::screen_ub_safe(yhat4, xn, enorm4[j], y_kind);
        out_old_ub4[j] = old_ub_safe(yhat4, old_xn, old_e4[j]);
        if (out_unguarded_ub4 != nullptr) {
            out_unguarded_ub4[j] = tf_exl3::screen_ub_safe(yhat4, xn_ung, enorm4[j], y_kind);
        }

        // Stage 2: 32 lanes summing chunks gh = lane, lane + 32, ... then 5-stage shfl_xor tree.
        float lane_d[32] = {};
        const int n_q = 4 * G;
        for (int lane = 0; lane < 32; ++lane) {
            float d = 0.0f;
            for (int gh = lane; gh < n_q; gh += 32) {
                float acc = 0.0f;
                for (int i = 0; i < 32; i += 2) {
                    const float h0 = 16.0f + static_cast<float>(c2[(gh * 32 + i) * 128 + j]);
                    const float h1 = 16.0f + static_cast<float>(c2[(gh * 32 + i + 1) * 128 + j]);
                    acc = fdot2_sim(h0, h1, xr[gh * 32 + i], xr[gh * 32 + i + 1], acc, ftz, f16_daz);
                }
                const float diff = fsub(acc, fmul(23.5f, gsum32[gh], ftz), ftz);
                d = fadd(d, fmul(s2[(gh >> 2) * 128 + j], diff, ftz), ftz);
            }
            lane_d[lane] = d;
        }
        for (int o = 16; o > 0; o >>= 1) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = fadd(lane_d[l], lane_d[l ^ o], ftz);
            std::memcpy(lane_d, nxt, sizeof(nxt));
        }
        const float yhat8 = fadd(yhat4, lane_d[0], ftz);
        out_ub6[j] = tf_exl3::screen_ub_safe(yhat8, xn, enorm6[j], y_kind);
        out_old_ub6[j] = old_ub_safe(yhat8, old_xn, old_e6[j]);
        if (out_unguarded_ub6 != nullptr) {
            out_unguarded_ub6[j] = tf_exl3::screen_ub_safe(yhat8, xn_ung, enorm6[j], y_kind);
        }
    }
}

}  // extern "C"
