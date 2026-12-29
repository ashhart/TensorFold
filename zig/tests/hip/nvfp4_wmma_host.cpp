// Host verification of quant/nvfp4_wmma.hpp and muse_glimmer/nvfp4_prefill_common.hpp arithmetic without a GPU.
#include <cmath>
#include <cstdint>
#include <cstring>

#define TF_NV4_NO_ENTRIES
#include "quant/nvfp4_wmma.hpp"
#include "muse_glimmer/nvfp4_prefill_common.hpp"

namespace {

static uint16_t sep_bf16(float f) { return tf::rocm::nv4_bf16_bits(f); }
static float sep_bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}
static uint16_t sep_silu_mul_bf16(float gate_f32, float up_f32) {
    const float g = sep_bf16_to_f32(sep_bf16(gate_f32));
    const float u = sep_bf16_to_f32(sep_bf16(up_f32));
    const float s = sep_bf16_to_f32(sep_bf16(g / (1.0f + expf(-g))));
    return sep_bf16(s * u);
}

static uint16_t e2m1_ref_bf16(unsigned code) {
    static constexpr uint16_t kMag[8] = {0x0000, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0};
    return static_cast<uint16_t>(kMag[code & 7u] | ((code & 8u) ? 0x8000u : 0u));
}

}  // namespace

extern "C" uint16_t tf_host_nv4_swiglu(float gate, float up, bool rounded) {
    return rounded ? tf::rocm::nv4_swiglu_bf16<true>(gate, up) : tf::rocm::nv4_swiglu_bf16<false>(gate, up);
}

extern "C" bool tf_host_nv4_swiglu_matches_separate() {
    const float edges[] = {
        0.0f, -0.0f, 0.5f, 0.501953125f, -0.501953125f, 1.0f, -1.2784645f, -90.0f, 90.0f,
        sep_bf16_to_f32(0x7f7f), sep_bf16_to_f32(0xff7f), INFINITY, -INFINITY, NAN,
    };
    for (float g : edges) {
        for (float u : edges) {
            const uint16_t want = sep_silu_mul_bf16(g, u);
            const uint16_t got_dec = tf::rocm::nv4_swiglu_bf16<true>(g, u);
            const uint16_t got_pre = mg_pre::f2bf(
                mg_pre::bf2f(mg_pre::f2bf(mg_pre::silu(mg_pre::bf2f(mg_pre::f2bf(g))))) * mg_pre::bf2f(mg_pre::f2bf(u)));
            if (got_dec != want || got_pre != want) return false;
        }
    }
    uint32_t rng = 0x12345678u;
    auto next_f = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>(rng & 0xffffffu) / 16777216.0f) * 12.0f - 6.0f;
    };
    for (int i = 0; i < 4096; ++i) {
        const float g = next_f(), u = next_f();
        const uint16_t want = sep_silu_mul_bf16(g, u);
        if (tf::rocm::nv4_swiglu_bf16<true>(g, u) != want) return false;
    }
    return true;
}

extern "C" bool tf_host_nv4_dequant_exact() {
    for (unsigned base = 0; base < 16; ++base) {
        unsigned word = 0;
        uint16_t want[8];
        for (unsigned k = 0; k < 8; ++k) {
            const unsigned code = (base + k * 3u) & 15u;
            word |= code << (4u * k);
            want[k] = e2m1_ref_bf16(code);
        }
        const unsigned deint = tf::rocm::nv4_deinterleave_word(word);
        const tf::rocm::nv4_bf16x8 d_dec = tf::rocm::nv4_dequant_unscaled(deint);
        const mg_pre::u32x4 d_rec = mg_pre::dq8_bf16<true>(deint);
        const mg_pre::u32x4 d_nat = mg_pre::dq8_bf16<false>(word);
        uint16_t b_dec[8], b_rec[8], b_nat[8];
        memcpy(b_dec, &d_dec, sizeof(b_dec));
        memcpy(b_rec, &d_rec, sizeof(b_rec));
        memcpy(b_nat, &d_nat, sizeof(b_nat));
        for (int k = 0; k < 8; ++k) {
            if (b_dec[k] != want[k] || b_rec[k] != want[k] || b_nat[k] != want[k]) return false;
        }
    }
    return true;
}

extern "C" uint32_t tf_host_nv4_scale_placement(uint16_t x_bf16, unsigned code, float scale, bool post_scale) {
    const float xf = sep_bf16_to_f32(x_bf16);
    const float wf = sep_bf16_to_f32(e2m1_ref_bf16(code));
    float out;
    if (post_scale) {
        const tf::rocm::nv4_f32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        const tf::rocm::nv4_f32x8 q = {fmaf(wf, xf, 0.0f), 0, 0, 0, 0, 0, 0, 0};
        const tf::rocm::nv4_f32x8 folded = tf::rocm::Nv4Exact::fold(acc0, q, scale);
        out = folded[0];
    } else {
        const float pre = sep_bf16_to_f32(sep_bf16(wf * scale));
        out = fmaf(pre, xf, 0.0f);
    }
    uint32_t bits;
    memcpy(&bits, &out, sizeof(bits));
    return bits;
}
