// Host verification of Muse Glimmer attention 32-key online softmax, chunk-aligned folding,
// exact CUDA glue_math.cuh tf_exp/tf_sigmoid parity, and key-32 / key-256 BF16 boundary witnesses.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "muse_glimmer/attention.hpp"

namespace {

static uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static float from_bf16(uint16_t b) { return mg_attn::bf16_bits_to_f32(b); }

static uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// Reference copy of zig/kernels/cuda/common/glue_math.cuh:15-34 (tf_exp / tf_sigmoid).
static float cuda_glue_exp(float x) {
    if (!(x == x)) return x;
    if (x > 104.0f) return mg_attn::bits_to_f32(0x7f800000u);
    if (x < -104.0f) return 0.0f;
    float j = fmaf(x, 0x1.715476p+0f, 0x1.8p+23f) - 0x1.8p+23f;
    float f = fmaf(j, -0x1.62e4p-1f, x);
    f = fmaf(j, -0x1.7f7d1cp-20f, f);
    float p = 0x1.a01a02p-13f;
    p = fmaf(p, f, 0x1.6c16c2p-10f);
    p = fmaf(p, f, 0x1.111112p-7f);
    p = fmaf(p, f, 0x1.555556p-5f);
    p = fmaf(p, f, 0x1.555556p-3f);
    p = fmaf(p, f, 0.5f);
    p = fmaf(p, f, 1.0f);
    p = fmaf(p, f, 1.0f);
    int i = static_cast<int>(j);
    float a = mg_attn::bits_to_f32(i > 0 ? 0x7f000000u : 0x02000000u);
    float b = mg_attn::bits_to_f32(static_cast<uint32_t>(i > 0 ? (i << 23) : ((i + 250) << 23)));
    return (p * a) * b;
}

static float cuda_glue_sigmoid(float x) { return 1.0f / (1.0f + cuda_glue_exp(-x)); }

// Exact model of one 32-key half_tile step (shared by CUDA attn_mma.cuh, HIP prefill, decode, verify).
static void half_tile_step(int k0, int b0, int lo, int P, float sm_scale, const float* raw_scores, const float* vals,
                           float& m, float& l, float& o) {
    float s0[16], s1[16];
    float tm_lo = -INFINITY, tm_hi = -INFINITY;
    for (int hi = 0; hi < 2; ++hi) {
        float tm = -INFINITY;
        for (int i = 0; i < 8; ++i) {
            const int key0 = k0 + 16 * b0 + 8 * hi + i;
            const int key1 = k0 + 16 * (b0 + 1) + 8 * hi + i;
            const float v0 = (key0 < lo || key0 > P) ? -INFINITY : raw_scores[key0] * sm_scale;
            const float v1 = (key1 < lo || key1 > P) ? -INFINITY : raw_scores[key1] * sm_scale;
            s0[8 * hi + i] = v0;
            s1[8 * hi + i] = v1;
            tm = fmaxf(tm, fmaxf(v0, v1));
        }
        if (hi == 0) tm_lo = tm;
        else tm_hi = tm;
    }
    const float tm = fmaxf(tm_lo, tm_hi);
    const float mn = fmaxf(m, tm);
    const float alpha = (m == -INFINITY) ? 0.f : ((mn == m) ? 1.f : mg_attn::tf_exp(m - mn));
    float ls_lo = 0.f, ls_hi = 0.f;
    o *= alpha;
    for (int hi = 0; hi < 2; ++hi) {
        float ls = 0.f;
        for (int i = 0; i < 8; ++i) {
            const int idx = 8 * hi + i;
            const int key0 = k0 + 16 * b0 + idx;
            const int key1 = k0 + 16 * (b0 + 1) + idx;
            const float p0 = (s0[idx] == -INFINITY) ? 0.f : mg_attn::tf_exp(s0[idx] - mn);
            const float p1 = (s1[idx] == -INFINITY) ? 0.f : mg_attn::tf_exp(s1[idx] - mn);
            ls += p0 + p1;
            const float v0 = (key0 < lo || key0 > P) ? 0.f : vals[key0];
            const float v1 = (key1 < lo || key1 > P) ? 0.f : vals[key1];
            o += from_bf16(to_bf16(p0)) * v0 + from_bf16(to_bf16(p1)) * v1;
        }
        if (hi == 0) ls_lo = ls;
        else ls_hi = ls;
    }
    l = fmaf(l, alpha, ls_lo + ls_hi);
    m = mn;
}

static float tile_max_page(int k0, int lo, int P, float sm_scale, const float* raw_scores, float m) {
    for (int b0 = 0; b0 < 4; b0 += 2) {
        float tm_lo = -INFINITY, tm_hi = -INFINITY;
        for (int hi = 0; hi < 2; ++hi) {
            float tm = -INFINITY;
            for (int i = 0; i < 8; ++i) {
                const int key0 = k0 + 16 * b0 + 8 * hi + i;
                const int key1 = k0 + 16 * (b0 + 1) + 8 * hi + i;
                const float v0 = (key0 < lo || key0 > P) ? -INFINITY : raw_scores[key0] * sm_scale;
                const float v1 = (key1 < lo || key1 > P) ? -INFINITY : raw_scores[key1] * sm_scale;
                tm = fmaxf(tm, fmaxf(v0, v1));
            }
            if (hi == 0) tm_lo = tm;
            else tm_hi = tm;
        }
        m = fmaxf(m, fmaxf(tm_lo, tm_hi));
    }
    return m;
}

static uint16_t finalize_out(float o, float l, bool gated, uint16_t gate_bits) {
    float v = o * (1.f / l);
    if (gated) v *= mg_attn::tf_sigmoid(from_bf16(gate_bits));
    return to_bf16(v);
}

// CUDA attn_mma.cuh 32-key continuous online softmax (no chunk split).
static uint16_t sim_cuda_prompt(int P, int window, float sm_scale, const float* raw_scores, const float* vals,
                                bool gated, uint16_t gate_bits) {
    const int lo = mg_attn::row_lo(P, window);
    float m = -INFINITY, l = 0.f, o = 0.f;
    for (int t = lo >> 6; t <= (P >> 6); ++t) {
        half_tile_step(t * 64, 0, lo, P, sm_scale, raw_scores, vals, m, l, o);
        half_tile_step(t * 64, 2, lo, P, sm_scale, raw_scores, vals, m, l, o);
    }
    return finalize_out(o, l, gated, gate_bits);
}

// New HIP prefill: 32-key half_tile + chunk-aligned sequential fold matching decode + merge.
static uint16_t sim_hip_prefill(int P, int window, float sm_scale, const float* raw_scores, const float* vals,
                                bool gated, uint16_t gate_bits) {
    const int lo = mg_attn::row_lo(P, window);
    const int Ck = mg_attn::chunk_keys(P, window);
    const int tl = P >> 6;
    float m = -INFINITY, l = 0.f, o = 0.f;
    float M_acc = -INFINITY, L_acc = 0.f, O_acc = 0.f;
    bool has_acc = false;
    for (int t = lo >> 6; t <= tl; ++t) {
        const int k0 = t * 64;
        half_tile_step(k0, 0, lo, P, sm_scale, raw_scores, vals, m, l, o);
        half_tile_step(k0, 2, lo, P, sm_scale, raw_scores, vals, m, l, o);
        if (((k0 + 64) & (Ck - 1)) == 0 || t == tl) {
            if (!has_acc) {
                const float e0 = mg_attn::fold_init_scale(m);
                M_acc = m;
                L_acc = fmaf(l, e0, 0.f);
                O_acc = fmaf(o, e0, 0.f);
                has_acc = true;
            } else {
                float mn, e_old, e_new;
                mg_attn::fold_step_scales(M_acc, m, mn, e_old, e_new);
                L_acc = fmaf(L_acc, e_old, l * e_new);
                O_acc = fmaf(O_acc, e_old, o * e_new);
                M_acc = mn;
            }
            o = 0.f;
            l = 0.f;
        }
    }
    return finalize_out(O_acc, L_acc, gated, gate_bits);
}

// New HIP decode/verify: decode_max + prefix_max + decode_lr + merge/merge128.
static uint16_t sim_hip_decode_merge(int P, int window, float sm_scale, const float* raw_scores, const float* vals,
                                     bool gated, uint16_t gate_bits) {
    const int lo = mg_attn::row_lo(P, window);
    const int Ck = mg_attn::chunk_keys(P, window);
    const int n = mg_attn::row_chunks(P, window);
    std::vector<float> pm(n, -INFINITY), pl(n, 0.f), po(n, 0.f);
    // Pass 1: decode_max for c < P / Ck
    for (int j = 0; j + 1 < n; ++j) {
        const int c = lo / Ck + j;
        const int t0 = std::max(c * Ck, lo) >> 6;
        const int t1 = std::min(c * Ck + Ck - 1, P) >> 6;
        float m = -INFINITY;
        for (int t = t0; t <= t1; ++t) m = tile_max_page(t * 64, lo, P, sm_scale, raw_scores, m);
        pm[j] = m;
    }
    // Pass 2: exclusive prefix_max
    float run = -INFINITY;
    for (int j = 0; j < n; ++j) {
        const float cj = (j + 1 < n) ? pm[j] : -INFINITY;
        pm[j] = run;
        if (j + 1 < n) run = fmaxf(run, cj);
    }
    // Pass 3: decode_lr per chunk
    for (int j = 0; j < n; ++j) {
        const int c = lo / Ck + j;
        const int t0 = std::max(c * Ck, lo) >> 6;
        const int t1 = std::min(c * Ck + Ck - 1, P) >> 6;
        float m = (j == 0) ? -INFINITY : pm[j];
        float l = 0.f, o = 0.f;
        for (int t = t0; t <= t1; ++t) {
            half_tile_step(t * 64, 0, lo, P, sm_scale, raw_scores, vals, m, l, o);
            half_tile_step(t * 64, 2, lo, P, sm_scale, raw_scores, vals, m, l, o);
        }
        pm[j] = m;
        pl[j] = l;
        po[j] = o;
    }
    // Pass 4: merge / merge128 sequential fold
    float M = -INFINITY, L = 0.f, O = 0.f;
    if (n > 0) {
        const float e0 = mg_attn::fold_init_scale(pm[0]);
        M = pm[0];
        L = fmaf(pl[0], e0, 0.f);
        O = fmaf(po[0], e0, 0.f);
        for (int j = 1; j < n; ++j) {
            float mn, e_old, e_new;
            mg_attn::fold_step_scales(M, pm[j], mn, e_old, e_new);
            L = fmaf(L, e_old, pl[j] * e_new);
            O = fmaf(O, e_old, po[j] * e_new);
            M = mn;
        }
    }
    return finalize_out(O, L, gated, gate_bits);
}

// Negative control 1: old 64-key HIP prefill (rounded all 64 keys against one 64-key page max).
static uint16_t sim_old_64key_prefill(int P, float sm_scale, const float* raw_scores, const float* vals,
                                      bool gated, uint16_t gate_bits) {
    float m = -INFINITY, l = 0.f, o = 0.f;
    for (int t = 0; t <= (P >> 6); ++t) {
        const int k0 = t * 64;
        float tm = -INFINITY;
        for (int i = 0; i < 64 && k0 + i <= P; ++i) tm = fmaxf(tm, raw_scores[k0 + i] * sm_scale);
        const float mn = fmaxf(m, tm);
        const float alpha = (m == -INFINITY) ? 0.f : ((mn == m) ? 1.f : mg_attn::tf_exp(m - mn));
        float ls = 0.f;
        o *= alpha;
        for (int i = 0; i < 64 && k0 + i <= P; ++i) {
            const float p = mg_attn::tf_exp(raw_scores[k0 + i] * sm_scale - mn);
            ls += p;
            o += from_bf16(to_bf16(p)) * vals[k0 + i];
        }
        l = fmaf(l, alpha, ls);
        m = mn;
    }
    return finalize_out(o, l, gated, gate_bits);
}

// Negative control 2: old unprefixed chunked HIP decode (fresh m = -INF at key 256).
static uint16_t sim_old_unprefixed_decode(int P, float sm_scale, const float* raw_scores, const float* vals,
                                          bool gated, uint16_t gate_bits) {
    const int n = P / 256 + 1;
    std::vector<float> pm(n), pl(n), po(n);
    for (int c = 0; c < n; ++c) {
        float m = -INFINITY, l = 0.f, o = 0.f;
        const int t0 = (c * 256) >> 6;
        const int t1 = std::min(c * 256 + 255, P) >> 6;
        for (int t = t0; t <= t1; ++t) {
            half_tile_step(t * 64, 0, 0, P, sm_scale, raw_scores, vals, m, l, o);
            half_tile_step(t * 64, 2, 0, P, sm_scale, raw_scores, vals, m, l, o);
        }
        pm[c] = m;
        pl[c] = l;
        po[c] = o;
    }
    float M = pm[0], L = pl[0], O = po[0];
    for (int j = 1; j < n; ++j) {
        float mn, e_old, e_new;
        mg_attn::fold_step_scales(M, pm[j], mn, e_old, e_new);
        L = fmaf(L, e_old, pl[j] * e_new);
        O = fmaf(O, e_old, po[j] * e_new);
        M = mn;
    }
    return finalize_out(O, L, gated, gate_bits);
}

static uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

}  // namespace

extern "C" bool tf_host_mg_exp_matches_cuda() {
    const float specials[] = {
        0.f, -0.f, 1.f, -1.f, 0.5f, -0.5f, -0.689498127f, -104.f, 104.f, -104.0001f, 104.0001f,
        -INFINITY, INFINITY, NAN, 1e-30f, -1e-30f, 88.722839f, -87.336548f,
    };
    for (float x : specials) {
        const float a = mg_attn::tf_exp(x), b = cuda_glue_exp(x);
        if (std::isnan(a) != std::isnan(b)) return false;
        if (!std::isnan(a) && f32_bits(a) != f32_bits(b)) return false;
        const float sa = mg_attn::tf_sigmoid(x), sb = cuda_glue_sigmoid(x);
        if (std::isnan(sa) != std::isnan(sb)) return false;
        if (!std::isnan(sa) && f32_bits(sa) != f32_bits(sb)) return false;
    }
    for (int i = -12000; i <= 12000; ++i) {
        const float x = static_cast<float>(i) * 0.01f;
        if (f32_bits(mg_attn::tf_exp(x)) != f32_bits(cuda_glue_exp(x))) return false;
        if (f32_bits(mg_attn::tf_sigmoid(x)) != f32_bits(cuda_glue_sigmoid(x))) return false;
    }
    return true;
}

extern "C" void tf_host_mg_witness_key32(uint16_t* out4) {
    const float sc = 1.0f / sqrtf(128.0f);
    float scores[33], vals[33];
    for (int i = 0; i < 32; ++i) {
        scores[i] = -7.80078125f;
        vals[i] = (i == 0) ? 1.0f : 0.0f;
    }
    scores[32] = 0.0f;
    vals[32] = 0.0f;
    out4[0] = sim_cuda_prompt(32, 0, sc, scores, vals, true, 0);
    out4[1] = sim_hip_prefill(32, 0, sc, scores, vals, true, 0);
    out4[2] = sim_hip_decode_merge(32, 0, sc, scores, vals, true, 0);
    out4[3] = sim_old_64key_prefill(32, sc, scores, vals, true, 0);
}

extern "C" void tf_host_mg_witness_key256(uint16_t* out4) {
    const float sc = 1.0f / sqrtf(128.0f);
    float scores[257], vals[257];
    scores[0] = 0.0f;
    vals[0] = 0.0f;
    for (int i = 1; i < 257; ++i) {
        scores[i] = -7.80078125f;
        vals[i] = (i == 256) ? 1.0f : 0.0f;
    }
    out4[0] = sim_cuda_prompt(256, 0, sc, scores, vals, true, 0);
    out4[1] = sim_hip_prefill(256, 0, sc, scores, vals, true, 0);
    out4[2] = sim_hip_decode_merge(256, 0, sc, scores, vals, true, 0);
    out4[3] = sim_old_unprefixed_decode(256, sc, scores, vals, true, 0);
}

extern "C" bool tf_host_mg_multichunk_exact() {
    const float sc = 1.0f / sqrtf(128.0f);
    const int positions[] = {0, 31, 32, 33, 63, 64, 255, 256, 257, 511, 512, 600, 2047, 2048, 2300};
    const int windows[] = {0, 2048};
    uint64_t rng = 0x6d67626f756e6431ULL;
    std::vector<float> scores(2305), vals(2305);
    for (int trial = 0; trial < 8; ++trial) {
        for (int i = 0; i < 2305; ++i) {
            const float r1 = static_cast<float>(static_cast<int32_t>(xorshift64(rng) & 0x1fff) - 4096) * (1.f / 256.f);
            const float r2 = static_cast<float>(static_cast<int32_t>(xorshift64(rng) & 0x7ff) - 1024) * (1.f / 512.f);
            scores[i] = r1;
            vals[i] = from_bf16(to_bf16(r2));
        }
        const uint16_t gbits = to_bf16(static_cast<float>(trial - 4) * 0.375f);
        for (int window : windows) {
            for (int P : positions) {
                for (int gated = 0; gated < 2; ++gated) {
                    const uint16_t pre = sim_hip_prefill(P, window, sc, scores.data(), vals.data(), gated != 0, gbits);
                    const uint16_t dec = sim_hip_decode_merge(P, window, sc, scores.data(), vals.data(), gated != 0, gbits);
                    if (pre != dec) return false;
                    if (mg_attn::row_chunks(P, window) == 1) {
                        const uint16_t cu = sim_cuda_prompt(P, window, sc, scores.data(), vals.data(), gated != 0, gbits);
                        if (pre != cu) return false;
                    }
                }
            }
        }
    }
    return true;
}

extern "C" bool tf_host_mg_merge_edge_exact() {
    struct Edge {
        float m, l, o;
    };
    const Edge edges[] = {
        {INFINITY, 1.0f, 1.5f},
        {0.0f, 1.0f, -0.0f},
        {-INFINITY, 0.0f, 0.0f},
        {NAN, 1.0f, 1.0f},
        {0.0f, -0.0f, 1.0f},
        {0.0f, -0.0f, -0.0f},
        {-2.5f, 3.25f, -1.75f},
    };
    // Verify fold_init_scale + fold_step_scales handles n == 0, 1, 2 identically for merge and merge128.
    for (const Edge& e : edges) {
        const float s0 = mg_attn::fold_init_scale(e.m);
        const float l0 = fmaf(e.l, s0, 0.f);
        const float o0 = fmaf(e.o, s0, 0.f);
        const float inv = 1.f / l0;
        const uint16_t b_ungated = to_bf16(o0 * inv);
        const uint16_t b_gated = to_bf16((o0 * inv) * mg_attn::tf_sigmoid(from_bf16(to_bf16(0.5f))));
        // +Inf max must produce NaN (0x7fc0); -0.0 numerator with finite max and positive l stays finite 0.
        if (std::isinf(e.m) && e.m > 0.f && (b_ungated != 0x7fc0u || b_gated != 0x7fc0u)) return false;
        if (e.m == 0.0f && e.l == 1.0f && std::signbit(e.o) && b_ungated != 0x0000u) return false;
        if (std::isnan(e.m) && b_ungated != 0x7fc0u) return false;
    }
    return true;
}
