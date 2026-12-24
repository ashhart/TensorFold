#pragma once

// Certified IEEE-754 a-priori bounds for 4b+4b EXL3 head screen (IEEE/FTZ FP32; fails closed on FP16 subnormal xh).

#include <cmath>
#include <cstdint>

#if defined(__HIPCC__)
#define TF_HS_HD __host__ __device__ __forceinline__
#else
#define TF_HS_HD inline
#endif

namespace tf_exl3 {

// FP32 round-to-nearest-even unit roundoff u = 2^-24 and normal minimum / FTZ floor eta = 2^-126.
constexpr float kF32U = 0x1p-24f;
constexpr float kF32MinNormal = 0x1p-126f;
// Strict FP32 upper bound on sqrt(128) = 11.31370849898476... (0x1.6a09e667...p+3).
constexpr float kSqrt128Up = 0x1.6a09e8p+3f;
// Additive FTZ floor covering full-head (K <= 4096, finite FP16 xh/svh <= 65504) plus Stage 1 and Stage 2 terms.
constexpr float kScreenAbsFloor = 0x1p-74f;

TF_HS_HD uint32_t f32_to_u32(float v) { return __builtin_bit_cast(uint32_t, v); }
TF_HS_HD float u32_to_f32(uint32_t u) { return __builtin_bit_cast(float, u); }
TF_HS_HD float f32_pos_inf() { return u32_to_f32(0x7f800000u); }
TF_HS_HD bool f32_is_finite(float v) { return (f32_to_u32(v) & 0x7f800000u) != 0x7f800000u; }
TF_HS_HD float f32_abs(float v) { return u32_to_f32(f32_to_u32(v) & 0x7fffffffu); }

// Strict upward step on an FP32 RN or FTZ result: >= exact pre-rounding value, failing closed to +Inf on non-finite.
TF_HS_HD float f32_up(float v) {
    if (!f32_is_finite(v)) return f32_pos_inf();
    if (v == 0.0f) return kF32MinNormal;
    const uint32_t u = f32_to_u32(v);
    if (v > 0.0f) return (u < 0x00800000u) ? kF32MinNormal : u32_to_f32(u + 1u);
    return ((u & 0x7fffffffu) <= 0x00800000u) ? 0.0f : u32_to_f32(u - 1u);
}

TF_HS_HD float add_up(float a, float b) {
    if (!f32_is_finite(a) || !f32_is_finite(b)) return f32_pos_inf();
    if (a == 0.0f) return b;
    if (b == 0.0f) return a;
    return f32_up(a + b);
}

TF_HS_HD float mul_up(float a, float b) {
    if (!f32_is_finite(a) || !f32_is_finite(b)) return f32_pos_inf();
    if (a == 0.0f || b == 0.0f) return 0.0f;
    return f32_up(a * b);
}

// Certified >= sqrt(a) for <=3.5-ULP-low s_hat (1+8u > 1+3.5*2u) and FTZ/DAZ subnormal a; bad inputs return +Inf.
TF_HS_HD float sqrt_up_from(float s_hat, float a) {
    if (!f32_is_finite(a) || a < 0.0f) return f32_pos_inf();
    if (a == 0.0f) return 0.0f;
    if (a < kF32MinNormal) return 0x1p-63f;
    if (!f32_is_finite(s_hat) || s_hat < 0.0f) return f32_pos_inf();
    return mul_up(s_hat, 1.0f + 8.0f * kF32U);
}

TF_HS_HD float sqrt_up(float a) { return sqrt_up_from(sqrtf(a), a); }

// Nonzero IEEE-754 binary16 subnormal (0 < |x| < 2^-14): fail closed so FP16 DAZ cannot break acc - 23.5*gsum.
TF_HS_HD bool f16_bits_is_subnormal(uint16_t h) {
    const uint32_t ab = h & 0x7fffu;
    return ab != 0u && ab < 0x0400u;
}

TF_HS_HD float screen_accum_xnorm2(float ss, float xv, uint16_t xbits) {
    return f16_bits_is_subnormal(xbits) ? f32_pos_inf() : (ss + xv * xv);
}

// Certified upper bound on Higham's gamma_n = n*u / (1 - n*u) for 0 <= n*u <= 0.5 using x*(1 + 2*x) >= x/(1 - x).
TF_HS_HD float screen_gamma_ub(int n) {
    const float nu = mul_up(static_cast<float>(n), kF32U);
    return mul_up(nu, add_up(1.0f, mul_up(2.0f, nu)));
}

// Certified upper bound on ||x||_2 from sum of squares tot (exact FP16 squares summed at depth 126 + G).
TF_HS_HD float screen_xnorm_ub(float tot, int n_groups) {
    if (!f32_is_finite(tot) || tot < 0.0f) return f32_pos_inf();
    if (tot == 0.0f) return 0.0f;
    const float rel = f32_up(1.0f + (0.5f * static_cast<float>(126 + n_groups) + 1.0f) * kF32U);
    return mul_up(sqrt_up(tot), rel);
}

TF_HS_HD float screen_round_bf16_rn(float f) {
    const uint32_t u = f32_to_u32(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return u32_to_f32(0x7fc00000u);
    const uint32_t bias = ((u >> 16) & 1u) + 0x7fffu;
    return u32_to_f32((u + bias) & 0xffff0000u);
}

#if !defined(__HIP_DEVICE_COMPILE__)
TF_HS_HD uint16_t screen_f32_to_f16_bits_rn(float f) {
    const uint32_t u = f32_to_u32(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    if (exp > 142u) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp < 113u) {
        if (exp < 102u) return static_cast<uint16_t>(sign);
        const uint32_t shift = 126u - exp;
        const uint32_t sig = 0x00800000u | mant;
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t rem = sig & ((1u << shift) - 1u);
        uint32_t frac = sig >> shift;
        if (rem > half_bit || (rem == half_bit && (frac & 1u))) frac += 1u;
        return static_cast<uint16_t>(sign | frac);
    }
    const uint32_t he = exp - 112u;
    const uint32_t rounded = mant + 0x0fffu + ((mant >> 13) & 1u);
    const uint32_t he_out = he + (rounded >> 23);
    if (he_out >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (he_out << 10) | ((rounded >> 13) & 0x03ffu));
}
#endif

TF_HS_HD float screen_round_f16_rn(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__float2half_rn(f));
#else
    const uint16_t h = screen_f32_to_f16_bits_rn(f);
    const uint32_t hs = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t h_exp = (h >> 10) & 0x1fu;
    const uint32_t h_mant = h & 0x03ffu;
    if (h_exp == 0u) {
        if (h_mant == 0u) return u32_to_f32(hs);
        uint32_t e = 113u;
        uint32_t m = h_mant;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        return u32_to_f32(hs | (e << 23) | ((m & 0x03ffu) << 13));
    }
    if (h_exp == 31u) return u32_to_f32(hs | 0x7f800000u | (h_mant ? 0x00400000u : 0u));
    return u32_to_f32(hs | ((h_exp + 112u) << 23) | (h_mant << 13));
#endif
}

// Certified upper bound on round_{y_kind}(y_full): upward FP32 sum then monotonic RN projection to y_kind.
TF_HS_HD float screen_ub_safe(float yhat, float xnorm, float enorm, int y_kind) {
    if (!f32_is_finite(yhat) || !f32_is_finite(xnorm) || !f32_is_finite(enorm) || xnorm < 0.0f || enorm < 0.0f) {
        return f32_pos_inf();
    }
    const float prod = mul_up(xnorm, enorm);
    const float err = add_up(prod, kScreenAbsFloor);
    const float raw_hi = add_up(yhat, err);
    if (!f32_is_finite(raw_hi)) return f32_pos_inf();
    if (y_kind == 2) return screen_round_bf16_rn(raw_hi);
    if (y_kind == 1) return screen_round_f16_rn(raw_hi);
    return raw_hi;
}

// Certified per-column L2 error bounds covering residual e4/e8, full-head K+FWHT+svh spread, and screen fdot2/WMMA.
TF_HS_HD void screen_enorm_bounds(float tot_e4, float tot_e8, float blk_usq, float tot_s4, float tot_s2, float sv,
                                  int n_groups, float& out_e4, float& out_e6) {
    if (!f32_is_finite(tot_e4) || !f32_is_finite(tot_e8) || !f32_is_finite(blk_usq) || !f32_is_finite(tot_s4) ||
        !f32_is_finite(tot_s2) || !f32_is_finite(sv) || tot_e4 < 0.0f || tot_e8 < 0.0f || blk_usq < 0.0f ||
        tot_s4 < 0.0f || tot_s2 < 0.0f) {
        out_e4 = f32_pos_inf();
        out_e6 = f32_pos_inf();
        return;
    }
    const float g = static_cast<float>(n_groups);
    const float rel_e = f32_up(1.0f + (0.5f * (127.0f + g) + 2.0f) * kF32U);
    const float rel_u = f32_up(1.0f + (0.5f * (134.0f + g) + 11.0f) * kF32U);
    const float rel_s = f32_up(1.0f + (0.5f * g + 1.0f) * kF32U);
    const float ub_e4 = add_up(mul_up(sqrt_up(tot_e4), rel_e), 0x1p-55f);
    const float ub_e8 = add_up(add_up(mul_up(sqrt_up(tot_e8), rel_e), 0x1p-55f), mul_up(3.0f * kF32U, ub_e4));
    const float blk_tnorm = add_up(mul_up(sqrt_up(blk_usq), rel_u), 0x1p-52f);
    const float e_full = mul_up(screen_gamma_ub(16 * n_groups + 24), mul_up(f32_abs(sv), blk_tnorm));
    const float ub_s4 = mul_up(sqrt_up(tot_s4), rel_s);
    const float ub_s2 = mul_up(sqrt_up(tot_s2), rel_s);
    const float s4_l1 = mul_up(kSqrt128Up, ub_s4);
    const float s2_l1 = mul_up(kSqrt128Up, ub_s2);
    const float e_s1 = mul_up(screen_gamma_ub(11464 + 8 * n_groups), s4_l1);
    const float e_s1_s2 = mul_up(screen_gamma_ub(11473 + 8 * n_groups), s4_l1);
    const float e_s2 = mul_up(screen_gamma_ub(1840), s2_l1);
    out_e4 = add_up(add_up(ub_e4, e_full), e_s1);
    out_e6 = add_up(add_up(ub_e8, e_full), add_up(e_s1_s2, e_s2));
}

}  // namespace tf_exl3

#undef TF_HS_HD
