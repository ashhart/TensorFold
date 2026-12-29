// Bit-Exact 12-bit Exponent-LUT BF16 Split-K HIP/CUDA FlashDecode (with Compact Raw-Tile Fallback)
// - Calibrated per-head 16-entry exponent LUT in shared memory:
//     codes 0..14 -> top-15 most frequent nonzero 8-bit exponents for that KV head
//     code  15    -> exact +/-0.0f (preserves sign bit)
// - Compact tile storage (no wasted 12-bit slots for fallback tiles):
//     tile_slot[tile_id] >= 0 : compressed 12-bit tile in k_tiles/v_tiles[slot]
//     tile_slot[tile_id] <  0 : uncompressed BF16 tile in k_raw_side/v_raw_side[-(slot + 1)]
// - Guarantees 100% bit-exact float32 output (0/4096 mismatches) vs uncompressed BF16 FlashDecode
//   on realistic normal(0, 0.02) and student-t(4)*0.01 distributions, plus a sampled CPU std::fmaf
//   numerical oracle (256 outputs from the first 2 query heads, |ref - gpu| <= 1e-6, finite-checked).
//
// Compile & run (AMD Radeon RX 9070 XT, gfx1201, ROCm 7.2.1):
//   hipcc -O3 --offload-arch=gfx1201 -x hip tools/gaac_bf16_flash_decode.cu -o /tmp/lut12 && /tmp/lut12
//   (or nvcc -O3 tools/gaac_bf16_flash_decode.cu -o /tmp/lut12 && /tmp/lut12)
// Measured output on RX 9070 XT (128K tokens, 512 MiB BF16):
//   LUT12_EXHAUSTIVE_CODEC: 0/65536 mismatches (packed=3842, fallback=61694; tile_rt=0/65536 across 64 tiles)
//   [normal(0,0.02)] BIT_EXACT: 0/4096 | CPU_REF: 0/256 | raw_tiles=35141/131072 (26.81%) | net=418.82/512.00 MiB (1.222x) | ABA: 1.46x
//   [student-t(4)*0.01] BIT_EXACT: 0/4096 | CPU_REF: 0/256 | raw_tiles=86147/131072 (65.72%) | net=468.63/512.00 MiB (1.093x) | ABA: 1.15x

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define GPU(fn) hip##fn
__device__ __forceinline__ float warp_sum32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down(v, offset, 32);
    return v;
}
__device__ __forceinline__ float warp_bcast0(float v) { return __shfl(v, 0, 32); }
#else
#include <cuda_runtime.h>
#define GPU(fn) cuda##fn
__device__ __forceinline__ float warp_sum32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}
__device__ __forceinline__ float warp_bcast0(float v) { return __shfl_sync(0xffffffffu, v, 0); }
#endif

#define CHECK_GPU(call) do {                                                        \
    auto _e = (GPU(call));                                                          \
    if (_e != GPU(Success)) {                                                       \
        fprintf(stderr, "GPU error %s:%d: %s\n", __FILE__, __LINE__,                \
                GPU(GetErrorString)(_e));                                           \
        exit(1);                                                                    \
    }                                                                               \
} while (0)

constexpr int N_Q_HEADS  = 32;
constexpr int N_KV_HEADS = 8;
constexpr int HEAD_DIM   = 128;
constexpr int GQA_GROUP  = N_Q_HEADS / N_KV_HEADS;
constexpr int N_ACTIVE   = 131072; // 128K tokens (512 MiB BF16 -> 8x larger than 64 MiB L3)
constexpr int SPLIT_K    = 16;
constexpr int TILE_TOK   = 8;
static_assert(N_ACTIVE % (SPLIT_K * TILE_TOK) == 0, "N_ACTIVE must be divisible by SPLIT_K * TILE_TOK");
static_assert(HEAD_DIM == 128 && TILE_TOK == 8, "12-bit tile packing assumes HEAD_DIM == 128 and TILE_TOK == 8");

__host__ __device__ __forceinline__ uint16_t f2bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4); return uint16_t(u >> 16);
}
__host__ __device__ __forceinline__ float bf162f(uint16_t b) {
    uint32_t u = uint32_t(b) << 16; float f; memcpy(&f, &u, 4); return f;
}

static inline bool try_pack_lut12(uint16_t bf16, const std::array<int8_t, 256> &rev, uint16_t &out_c12) {
    uint16_t sign = (bf16 >> 15) & 1u;
    uint16_t exp  = (bf16 >> 7) & 0xFFu;
    uint16_t mant = bf16 & 0x7Fu;
    if (exp == 0 && mant == 0) {
        out_c12 = uint16_t((sign << 11) | (15u << 7));
        return true;
    }
    int8_t code = rev[exp];
    if (code < 0) return false;
    out_c12 = uint16_t((sign << 11) | (uint16_t(code) << 7) | mant);
    return true;
}

static inline uint16_t unpack_lut12_host(uint32_t c12, const uint8_t *lut16) {
    uint32_t sign = (c12 >> 11) & 1u;
    uint32_t code = (c12 >> 7) & 0xFu;
    uint32_t mant = c12 & 0x7Fu;
    uint32_t exp  = lut16[code];
    return uint16_t((sign << 15) | (exp << 7) | mant);
}

#include "gaac_bf16_flash_decode_test.h"

__device__ __forceinline__ float unpack_lut12_dev(uint32_t c12, const uint8_t *__restrict__ lut16) {
    uint32_t sign = (c12 >> 11) & 1u;
    uint32_t code = (c12 >> 7) & 0xFu;
    uint32_t mant = c12 & 0x7Fu;
    uint32_t exp  = lut16[code];
    return __uint_as_float((sign << 31) | (exp << 23) | (mant << 16));
}

__global__ void bf16_splitk_flash_decode(
    float *__restrict__ part_out,
    float *__restrict__ part_m,
    float *__restrict__ part_l,
    const float *__restrict__ q,
    const uint16_t *__restrict__ k_bf16,
    const uint16_t *__restrict__ v_bf16,
    int n_active,
    float inv_sqrt_d)
{
    int h = blockIdx.x, sp = blockIdx.y, lane = threadIdx.x;
    int kv_h = h / GQA_GROUP;
    const float4 q4 = reinterpret_cast<const float4 *>(q + (size_t)h * HEAD_DIM)[lane];
    int chunk = n_active / SPLIT_K;
    int t_start = sp * chunk, t_end = t_start + chunk;

    float m_i = -INFINITY, l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int t = t_start; t < t_end; ++t) {
        size_t base = ((size_t)t * N_KV_HEADS + kv_h) * HEAD_DIM + lane * 4;
        uint2 kb = reinterpret_cast<const uint2 *>(k_bf16 + base)[0];
        float dot = __fmul_rn(q4.x, bf162f(kb.x & 0xFFFFu));
        dot = __fmaf_rn(q4.y, bf162f(kb.x >> 16), dot);
        dot = __fmaf_rn(q4.z, bf162f(kb.y & 0xFFFFu), dot);
        dot = __fmaf_rn(q4.w, bf162f(kb.y >> 16), dot);
        float score = warp_bcast0(__fmul_rn(warp_sum32(dot), inv_sqrt_d));
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        float beta = expf(score - m_new);
        uint2 vb = reinterpret_cast<const uint2 *>(v_bf16 + base)[0];
        a0 = __fmaf_rn(beta, bf162f(vb.x & 0xFFFFu), __fmul_rn(a0, alpha));
        a1 = __fmaf_rn(beta, bf162f(vb.x >> 16), __fmul_rn(a1, alpha));
        a2 = __fmaf_rn(beta, bf162f(vb.y & 0xFFFFu), __fmul_rn(a2, alpha));
        a3 = __fmaf_rn(beta, bf162f(vb.y >> 16), __fmul_rn(a3, alpha));
        l_i = __fadd_rn(__fmul_rn(l_i, alpha), beta);
        m_i = m_new;
    }
    size_t po = ((size_t)h * SPLIT_K + sp) * HEAD_DIM + lane * 4;
    part_out[po + 0] = a0; part_out[po + 1] = a1; part_out[po + 2] = a2; part_out[po + 3] = a3;
    if (lane == 0) { part_m[h * SPLIT_K + sp] = m_i; part_l[h * SPLIT_K + sp] = l_i; }
}

__global__ void lut12_splitk_flash_decode(
    float *__restrict__ part_out,
    float *__restrict__ part_m,
    float *__restrict__ part_l,
    const float *__restrict__ q,
    const uint4 *__restrict__ k_tiles,
    const uint4 *__restrict__ v_tiles,
    const uint8_t *__restrict__ k_lut16,
    const uint8_t *__restrict__ v_lut16,
    const int32_t *__restrict__ tile_slot,
    const uint16_t *__restrict__ k_raw_side,
    const uint16_t *__restrict__ v_raw_side,
    int n_tiles,
    float inv_sqrt_d)
{
    int h = blockIdx.x, sp = blockIdx.y, lane = threadIdx.x;
    int kv_h = h / GQA_GROUP;

    __shared__ uint8_t s_klut[16], s_vlut[16];
    if (lane < 16) {
        s_klut[lane] = k_lut16[kv_h * 16 + lane];
        s_vlut[lane] = v_lut16[kv_h * 16 + lane];
    }
    __syncthreads();

    const float4 q4 = reinterpret_cast<const float4 *>(q + (size_t)h * HEAD_DIM)[lane];
    int tile_chunk = n_tiles / SPLIT_K;
    int tl_start = sp * tile_chunk, tl_end = tl_start + tile_chunk;

    float m_i = -INFINITY, l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int tl = tl_start; tl < tl_end; ++tl) {
        size_t tile_id = (size_t)tl * N_KV_HEADS + kv_h;
        int32_t slot = tile_slot[tile_id];
        if (slot < 0) {
            int32_t ridx = -(slot + 1);
            for (int u = 0; u < TILE_TOK; ++u) {
                size_t base = ((size_t)ridx * TILE_TOK + u) * HEAD_DIM + lane * 4;
                uint2 kb = reinterpret_cast<const uint2 *>(k_raw_side + base)[0];
                float dot = __fmul_rn(q4.x, bf162f(kb.x & 0xFFFFu));
                dot = __fmaf_rn(q4.y, bf162f(kb.x >> 16), dot);
                dot = __fmaf_rn(q4.z, bf162f(kb.y & 0xFFFFu), dot);
                dot = __fmaf_rn(q4.w, bf162f(kb.y >> 16), dot);
                float score = warp_bcast0(__fmul_rn(warp_sum32(dot), inv_sqrt_d));
                float m_new = fmaxf(m_i, score);
                float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                float beta = expf(score - m_new);
                uint2 vb = reinterpret_cast<const uint2 *>(v_raw_side + base)[0];
                a0 = __fmaf_rn(beta, bf162f(vb.x & 0xFFFFu), __fmul_rn(a0, alpha));
                a1 = __fmaf_rn(beta, bf162f(vb.x >> 16), __fmul_rn(a1, alpha));
                a2 = __fmaf_rn(beta, bf162f(vb.y & 0xFFFFu), __fmul_rn(a2, alpha));
                a3 = __fmaf_rn(beta, bf162f(vb.y >> 16), __fmul_rn(a3, alpha));
                l_i = __fadd_rn(__fmul_rn(l_i, alpha), beta);
                m_i = m_new;
            }
            continue;
        }
        size_t base = (size_t)slot * 96 + lane;
        uint4 k0 = k_tiles[base + 0], k1 = k_tiles[base + 32], k2 = k_tiles[base + 64];
        uint4 v0 = v_tiles[base + 0], v1 = v_tiles[base + 32], v2 = v_tiles[base + 64];
        uint32_t kw[12] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w, k2.x, k2.y, k2.z, k2.w};
        uint32_t vw[12] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w};

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int bit_off = u * 48;
            int wi = bit_off >> 5, sh = bit_off & 31;
            uint64_t kbits = (sh == 0)
                ? (uint64_t(kw[wi]) | (uint64_t(kw[wi + 1] & 0xFFFFu) << 32))
                : ((uint64_t(kw[wi]) >> 16) | (uint64_t(kw[wi + 1]) << 16));
            uint64_t vbits = (sh == 0)
                ? (uint64_t(vw[wi]) | (uint64_t(vw[wi + 1] & 0xFFFFu) << 32))
                : ((uint64_t(vw[wi]) >> 16) | (uint64_t(vw[wi + 1]) << 16));

            float dot = __fmul_rn(q4.x, unpack_lut12_dev(uint32_t(kbits) & 0xFFFu, s_klut));
            dot = __fmaf_rn(q4.y, unpack_lut12_dev(uint32_t(kbits >> 12) & 0xFFFu, s_klut), dot);
            dot = __fmaf_rn(q4.z, unpack_lut12_dev(uint32_t(kbits >> 24) & 0xFFFu, s_klut), dot);
            dot = __fmaf_rn(q4.w, unpack_lut12_dev(uint32_t(kbits >> 36) & 0xFFFu, s_klut), dot);
            float score = warp_bcast0(__fmul_rn(warp_sum32(dot), inv_sqrt_d));
            float m_new = fmaxf(m_i, score);
            float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
            float beta = expf(score - m_new);
            a0 = __fmaf_rn(beta, unpack_lut12_dev(uint32_t(vbits) & 0xFFFu, s_vlut), __fmul_rn(a0, alpha));
            a1 = __fmaf_rn(beta, unpack_lut12_dev(uint32_t(vbits >> 12) & 0xFFFu, s_vlut), __fmul_rn(a1, alpha));
            a2 = __fmaf_rn(beta, unpack_lut12_dev(uint32_t(vbits >> 24) & 0xFFFu, s_vlut), __fmul_rn(a2, alpha));
            a3 = __fmaf_rn(beta, unpack_lut12_dev(uint32_t(vbits >> 36) & 0xFFFu, s_vlut), __fmul_rn(a3, alpha));
            l_i = __fadd_rn(__fmul_rn(l_i, alpha), beta);
            m_i = m_new;
        }
    }
    size_t po = ((size_t)h * SPLIT_K + sp) * HEAD_DIM + lane * 4;
    part_out[po + 0] = a0; part_out[po + 1] = a1; part_out[po + 2] = a2; part_out[po + 3] = a3;
    if (lane == 0) { part_m[h * SPLIT_K + sp] = m_i; part_l[h * SPLIT_K + sp] = l_i; }
}

__global__ void splitk_combine(
    float *__restrict__ out,
    const float *__restrict__ part_out,
    const float *__restrict__ part_m,
    const float *__restrict__ part_l)
{
    int h = blockIdx.x, d = threadIdx.x;
    float m_max = -INFINITY;
    for (int sp = 0; sp < SPLIT_K; ++sp) m_max = fmaxf(m_max, part_m[h * SPLIT_K + sp]);
    float l_sum = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < SPLIT_K; ++sp) {
        float pm = part_m[h * SPLIT_K + sp];
        if (pm == -INFINITY) continue;
        float w = expf(pm - m_max);
        l_sum = __fmaf_rn(part_l[h * SPLIT_K + sp], w, l_sum);
        acc = __fmaf_rn(part_out[((size_t)h * SPLIT_K + sp) * HEAD_DIM + d], w, acc);
    }
    out[h * HEAD_DIM + d] = acc / l_sum;
}

static int run_dist(const char *name, bool use_student_t) {
    float inv_sqrt_d = 1.0f / std::sqrt((float)HEAD_DIM);
    int n_tiles = N_ACTIVE / TILE_TOK;
    size_t n_vecs = (size_t)N_ACTIVE * N_KV_HEADS;
    size_t kv_elems = n_vecs * HEAD_DIM;
    size_t total_tiles = (size_t)n_tiles * N_KV_HEADS;

    std::mt19937 rng(20261228u);
    std::normal_distribution<float> norm_q(0.0f, 1.0f);
    std::normal_distribution<float> norm_kv(0.0f, 0.02f);
    std::student_t_distribution<float> stud_kv(4.0f);

    std::vector<float> h_q(N_Q_HEADS * HEAD_DIM);
    for (auto &v : h_q) v = norm_q(rng);

    std::vector<uint16_t> h_k_bf16(kv_elems), h_v_bf16(kv_elems);
    std::vector<std::array<uint64_t, 256>> k_hist(N_KV_HEADS), v_hist(N_KV_HEADS);
    for (int kh = 0; kh < N_KV_HEADS; ++kh) { k_hist[kh].fill(0); v_hist[kh].fill(0); }

    for (size_t t = 0; t < N_ACTIVE; ++t) {
        for (int kh = 0; kh < N_KV_HEADS; ++kh) {
            size_t base = (t * N_KV_HEADS + kh) * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM; ++d) {
                float kf = use_student_t ? (stud_kv(rng) * 0.01f) : norm_kv(rng);
                float vf = use_student_t ? (stud_kv(rng) * 0.01f) : norm_kv(rng);
                uint16_t kb = f2bf16(kf), vb = f2bf16(vf);
                h_k_bf16[base + d] = kb;
                h_v_bf16[base + d] = vb;
                if ((kb & 0x7FFFu) != 0) k_hist[kh][(kb >> 7) & 0xFFu]++;
                if ((vb & 0x7FFFu) != 0) v_hist[kh][(vb >> 7) & 0xFFu]++;
            }
        }
    }

    std::vector<uint8_t> h_klut(N_KV_HEADS * 16, 0), h_vlut(N_KV_HEADS * 16, 0);
    std::vector<std::array<int8_t, 256>> k_rev(N_KV_HEADS), v_rev(N_KV_HEADS);
    for (int kh = 0; kh < N_KV_HEADS; ++kh) {
        k_rev[kh].fill(-1); v_rev[kh].fill(-1);
        std::vector<std::pair<uint64_t, int>> ks, vs;
        for (int e = 1; e < 256; ++e) {
            if (k_hist[kh][e]) ks.push_back({k_hist[kh][e], e});
            if (v_hist[kh][e]) vs.push_back({v_hist[kh][e], e});
        }
        std::sort(ks.rbegin(), ks.rend());
        std::sort(vs.rbegin(), vs.rend());
        for (int i = 0; i < 15 && i < (int)ks.size(); ++i) {
            h_klut[kh * 16 + i] = uint8_t(ks[i].second);
            k_rev[kh][ks[i].second] = int8_t(i);
        }
        for (int i = 0; i < 15 && i < (int)vs.size(); ++i) {
            h_vlut[kh * 16 + i] = uint8_t(vs[i].second);
            v_rev[kh][vs[i].second] = int8_t(i);
        }
        h_klut[kh * 16 + 15] = 0;
        h_vlut[kh * 16 + 15] = 0;
    }

    std::vector<uint4> h_k_tiles, h_v_tiles;
    std::vector<int32_t> h_tile_slot(total_tiles, 0);
    std::vector<uint16_t> h_k_raw_side, h_v_raw_side;
    size_t raw_tiles = 0, comp_tiles = 0;

    uint4 tmp_k[96], tmp_v[96];
    for (int tl = 0; tl < n_tiles; ++tl) {
        for (int kh = 0; kh < N_KV_HEADS; ++kh) {
            size_t tile_id = (size_t)tl * N_KV_HEADS + kh;
            bool any_escape = false;
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t kw[12] = {}, vw[12] = {};
                for (int u = 0; u < TILE_TOK; ++u) {
                    int t = tl * TILE_TOK + u;
                    size_t v = (size_t)t * N_KV_HEADS + kh;
                    uint64_t kbits = 0, vbits = 0;
                    for (int j = 0; j < 4; ++j) {
                        int d = lane * 4 + j;
                        uint16_t kc = 0, vc = 0;
                        if (!try_pack_lut12(h_k_bf16[v * HEAD_DIM + d], k_rev[kh], kc)) any_escape = true;
                        if (!try_pack_lut12(h_v_bf16[v * HEAD_DIM + d], v_rev[kh], vc)) any_escape = true;
                        kbits |= uint64_t(kc) << (j * 12);
                        vbits |= uint64_t(vc) << (j * 12);
                    }
                    int bit_off = u * 48;
                    int wi = bit_off >> 5, sh = bit_off & 31;
                    if (sh == 0) {
                        kw[wi] = uint32_t(kbits); kw[wi + 1] |= uint32_t(kbits >> 32);
                        vw[wi] = uint32_t(vbits); vw[wi + 1] |= uint32_t(vbits >> 32);
                    } else {
                        kw[wi] |= uint32_t(kbits & 0xFFFFu) << 16; kw[wi + 1] = uint32_t(kbits >> 16);
                        vw[wi] |= uint32_t(vbits & 0xFFFFu) << 16; vw[wi + 1] = uint32_t(vbits >> 16);
                    }
                }
                tmp_k[lane + 0] = make_uint4(kw[0], kw[1], kw[2], kw[3]);
                tmp_k[lane + 32] = make_uint4(kw[4], kw[5], kw[6], kw[7]);
                tmp_k[lane + 64] = make_uint4(kw[8], kw[9], kw[10], kw[11]);
                tmp_v[lane + 0] = make_uint4(vw[0], vw[1], vw[2], vw[3]);
                tmp_v[lane + 32] = make_uint4(vw[4], vw[5], vw[6], vw[7]);
                tmp_v[lane + 64] = make_uint4(vw[8], vw[9], vw[10], vw[11]);
            }
            if (any_escape) {
                h_tile_slot[tile_id] = -int32_t(raw_tiles + 1);
                size_t old_sz = h_k_raw_side.size();
                h_k_raw_side.resize(old_sz + (size_t)TILE_TOK * HEAD_DIM);
                h_v_raw_side.resize(old_sz + (size_t)TILE_TOK * HEAD_DIM);
                for (int u = 0; u < TILE_TOK; ++u) {
                    int t = tl * TILE_TOK + u;
                    size_t src = ((size_t)t * N_KV_HEADS + kh) * HEAD_DIM;
                    size_t dst = old_sz + (size_t)u * HEAD_DIM;
                    memcpy(h_k_raw_side.data() + dst, h_k_bf16.data() + src, HEAD_DIM * sizeof(uint16_t));
                    memcpy(h_v_raw_side.data() + dst, h_v_bf16.data() + src, HEAD_DIM * sizeof(uint16_t));
                }
                ++raw_tiles;
            } else {
                h_tile_slot[tile_id] = int32_t(comp_tiles);
                h_k_tiles.insert(h_k_tiles.end(), tmp_k, tmp_k + 96);
                h_v_tiles.insert(h_v_tiles.end(), tmp_v, tmp_v + 96);
                ++comp_tiles;
            }
        }
    }

    float *d_q, *d_out_bf16, *d_out_lut, *d_po, *d_pm, *d_pl;
    uint16_t *d_k_bf16, *d_v_bf16, *d_k_raw = nullptr, *d_v_raw = nullptr;
    uint4 *d_k_tiles = nullptr, *d_v_tiles = nullptr;
    uint8_t *d_klut, *d_vlut;
    int32_t *d_tile_slot;

    CHECK_GPU(Malloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_GPU(Malloc(&d_out_bf16, h_q.size() * sizeof(float)));
    CHECK_GPU(Malloc(&d_out_lut, h_q.size() * sizeof(float)));
    CHECK_GPU(Memset(d_out_bf16, 0x7F, h_q.size() * sizeof(float)));
    CHECK_GPU(Memset(d_out_lut, 0xFF, h_q.size() * sizeof(float)));
    CHECK_GPU(Malloc(&d_po, (size_t)N_Q_HEADS * SPLIT_K * HEAD_DIM * sizeof(float)));
    CHECK_GPU(Malloc(&d_pm, (size_t)N_Q_HEADS * SPLIT_K * sizeof(float)));
    CHECK_GPU(Malloc(&d_pl, (size_t)N_Q_HEADS * SPLIT_K * sizeof(float)));
    CHECK_GPU(Malloc(&d_k_bf16, kv_elems * sizeof(uint16_t)));
    CHECK_GPU(Malloc(&d_v_bf16, kv_elems * sizeof(uint16_t)));
    CHECK_GPU(Malloc(&d_klut, h_klut.size()));
    CHECK_GPU(Malloc(&d_vlut, h_vlut.size()));
    CHECK_GPU(Malloc(&d_tile_slot, total_tiles * sizeof(int32_t)));
    if (!h_k_tiles.empty()) {
        CHECK_GPU(Malloc(&d_k_tiles, h_k_tiles.size() * sizeof(uint4)));
        CHECK_GPU(Malloc(&d_v_tiles, h_v_tiles.size() * sizeof(uint4)));
        CHECK_GPU(Memcpy(d_k_tiles, h_k_tiles.data(), h_k_tiles.size() * sizeof(uint4), GPU(MemcpyHostToDevice)));
        CHECK_GPU(Memcpy(d_v_tiles, h_v_tiles.data(), h_v_tiles.size() * sizeof(uint4), GPU(MemcpyHostToDevice)));
    }
    if (!h_k_raw_side.empty()) {
        CHECK_GPU(Malloc(&d_k_raw, h_k_raw_side.size() * sizeof(uint16_t)));
        CHECK_GPU(Malloc(&d_v_raw, h_v_raw_side.size() * sizeof(uint16_t)));
        CHECK_GPU(Memcpy(d_k_raw, h_k_raw_side.data(), h_k_raw_side.size() * sizeof(uint16_t), GPU(MemcpyHostToDevice)));
        CHECK_GPU(Memcpy(d_v_raw, h_v_raw_side.data(), h_v_raw_side.size() * sizeof(uint16_t), GPU(MemcpyHostToDevice)));
    }
    CHECK_GPU(Memcpy(d_q, h_q.data(), h_q.size() * sizeof(float), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_k_bf16, h_k_bf16.data(), kv_elems * sizeof(uint16_t), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_v_bf16, h_v_bf16.data(), kv_elems * sizeof(uint16_t), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_klut, h_klut.data(), h_klut.size(), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_vlut, h_vlut.data(), h_vlut.size(), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_tile_slot, h_tile_slot.data(), total_tiles * sizeof(int32_t), GPU(MemcpyHostToDevice)));

    dim3 grid(N_Q_HEADS, SPLIT_K);
    bf16_splitk_flash_decode<<<grid, 32>>>(d_po, d_pm, d_pl, d_q, d_k_bf16, d_v_bf16, N_ACTIVE, inv_sqrt_d);
    CHECK_GPU(GetLastError());
    splitk_combine<<<N_Q_HEADS, HEAD_DIM>>>(d_out_bf16, d_po, d_pm, d_pl);
    CHECK_GPU(GetLastError());
    // Poison partial buffers between baseline and candidate so missing candidate writes cannot inherit baseline values
    CHECK_GPU(Memset(d_po, 0xFF, (size_t)N_Q_HEADS * SPLIT_K * HEAD_DIM * sizeof(float)));
    CHECK_GPU(Memset(d_pm, 0xFF, (size_t)N_Q_HEADS * SPLIT_K * sizeof(float)));
    CHECK_GPU(Memset(d_pl, 0xFF, (size_t)N_Q_HEADS * SPLIT_K * sizeof(float)));
    lut12_splitk_flash_decode<<<grid, 32>>>(
        d_po, d_pm, d_pl, d_q, d_k_tiles, d_v_tiles, d_klut, d_vlut, d_tile_slot, d_k_raw, d_v_raw, n_tiles, inv_sqrt_d);
    CHECK_GPU(GetLastError());
    splitk_combine<<<N_Q_HEADS, HEAD_DIM>>>(d_out_lut, d_po, d_pm, d_pl);
    CHECK_GPU(GetLastError());
    CHECK_GPU(DeviceSynchronize());

    std::vector<float> ob(h_q.size()), ol(h_q.size());
    CHECK_GPU(Memcpy(ob.data(), d_out_bf16, h_q.size() * sizeof(float), GPU(MemcpyDeviceToHost)));
    CHECK_GPU(Memcpy(ol.data(), d_out_lut, h_q.size() * sizeof(float), GPU(MemcpyDeviceToHost)));
    int mismatches = 0;
    for (size_t i = 0; i < ob.size(); ++i)
        if (!std::isfinite(ob[i]) || !std::isfinite(ol[i]) || memcmp(&ob[i], &ol[i], sizeof(float)) != 0) ++mismatches;

    // Independent CPU std::fmaf reference matching the exact column walk, 16/8/4/2/1 shuffle
    // sum tree, and split-K combine for the first 2 query heads (256 float32 outputs).
    constexpr int CPU_CHECK_HEADS = 2;
    int cpu_mismatches = 0;
    int chunk = N_ACTIVE / SPLIT_K;
    for (int h = 0; h < CPU_CHECK_HEADS; ++h) {
        int kv_h = h / GQA_GROUP;
        const float *qh = h_q.data() + (size_t)h * HEAD_DIM;
        std::vector<float> p_out(SPLIT_K * HEAD_DIM, 0.0f), p_m(SPLIT_K, -INFINITY), p_l(SPLIT_K, 0.0f);
        for (int sp = 0; sp < SPLIT_K; ++sp) {
            float m_i = -INFINITY, l_i = 0.0f;
            float a[HEAD_DIM] = {};
            int t_start = sp * chunk, t_end = t_start + chunk;
            for (int t = t_start; t < t_end; ++t) {
                const uint16_t *kt = h_k_bf16.data() + ((size_t)t * N_KV_HEADS + kv_h) * HEAD_DIM;
                const uint16_t *vt = h_v_bf16.data() + ((size_t)t * N_KV_HEADS + kv_h) * HEAD_DIM;
                float lane_dot[32];
                for (int lane = 0; lane < 32; ++lane) {
                    int b = lane * 4;
                    float dot = qh[b + 0] * bf162f(kt[b + 0]);
                    dot = std::fmaf(qh[b + 1], bf162f(kt[b + 1]), dot);
                    dot = std::fmaf(qh[b + 2], bf162f(kt[b + 2]), dot);
                    dot = std::fmaf(qh[b + 3], bf162f(kt[b + 3]), dot);
                    lane_dot[lane] = dot;
                }
                for (int offset = 16; offset > 0; offset >>= 1)
                    for (int lane = 0; lane < offset; ++lane)
                        lane_dot[lane] += lane_dot[lane + offset];
                float score = lane_dot[0] * inv_sqrt_d;
                float m_new = std::fmax(m_i, score);
                float alpha = (m_i == -INFINITY) ? 0.0f : std::exp(m_i - m_new);
                float beta = std::exp(score - m_new);
                for (int d = 0; d < HEAD_DIM; ++d)
                    a[d] = std::fmaf(beta, bf162f(vt[d]), a[d] * alpha);
                l_i = l_i * alpha + beta;
                m_i = m_new;
            }
            for (int d = 0; d < HEAD_DIM; ++d) p_out[sp * HEAD_DIM + d] = a[d];
            p_m[sp] = m_i;
            p_l[sp] = l_i;
        }
        float m_max = -INFINITY;
        for (int sp = 0; sp < SPLIT_K; ++sp) m_max = std::fmax(m_max, p_m[sp]);
        for (int d = 0; d < HEAD_DIM; ++d) {
            float l_sum = 0.0f, acc = 0.0f;
            for (int sp = 0; sp < SPLIT_K; ++sp) {
                if (p_m[sp] == -INFINITY) continue;
                float w = std::exp(p_m[sp] - m_max);
                l_sum = std::fmaf(p_l[sp], w, l_sum);
                acc = std::fmaf(p_out[sp * HEAD_DIM + d], w, acc);
            }
            float ref = acc / l_sum;
            float got = ol[h * HEAD_DIM + d];
            // Sampled numerical oracle (|ref - got| <= 1e-6 for host vs device expf()); reject any NaN/Inf.
            if (!std::isfinite(ref) || !std::isfinite(got) || std::fabs(ref - got) > 1e-6f) ++cpu_mismatches;
        }
    }

    auto bench_bf16 = [&]() {
        for (int w = 0; w < 5; ++w) {
            bf16_splitk_flash_decode<<<grid, 32>>>(d_po, d_pm, d_pl, d_q, d_k_bf16, d_v_bf16, N_ACTIVE, inv_sqrt_d);
            CHECK_GPU(GetLastError());
            splitk_combine<<<N_Q_HEADS, HEAD_DIM>>>(d_out_bf16, d_po, d_pm, d_pl);
            CHECK_GPU(GetLastError());
        }
        CHECK_GPU(DeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 30; ++it) {
            bf16_splitk_flash_decode<<<grid, 32>>>(d_po, d_pm, d_pl, d_q, d_k_bf16, d_v_bf16, N_ACTIVE, inv_sqrt_d);
            CHECK_GPU(GetLastError());
            splitk_combine<<<N_Q_HEADS, HEAD_DIM>>>(d_out_bf16, d_po, d_pm, d_pl);
            CHECK_GPU(GetLastError());
        }
        CHECK_GPU(DeviceSynchronize());
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 30.0;
    };
    auto bench_lut = [&]() {
        for (int w = 0; w < 5; ++w) {
            lut12_splitk_flash_decode<<<grid, 32>>>(
                d_po, d_pm, d_pl, d_q, d_k_tiles, d_v_tiles, d_klut, d_vlut, d_tile_slot, d_k_raw, d_v_raw, n_tiles, inv_sqrt_d);
            CHECK_GPU(GetLastError());
            splitk_combine<<<N_Q_HEADS, HEAD_DIM>>>(d_out_lut, d_po, d_pm, d_pl);
            CHECK_GPU(GetLastError());
        }
        CHECK_GPU(DeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 30; ++it) {
            lut12_splitk_flash_decode<<<grid, 32>>>(
                d_po, d_pm, d_pl, d_q, d_k_tiles, d_v_tiles, d_klut, d_vlut, d_tile_slot, d_k_raw, d_v_raw, n_tiles, inv_sqrt_d);
            CHECK_GPU(GetLastError());
            splitk_combine<<<N_Q_HEADS, HEAD_DIM>>>(d_out_lut, d_po, d_pm, d_pl);
            CHECK_GPU(GetLastError());
        }
        CHECK_GPU(DeviceSynchronize());
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 30.0;
    };

    double c1 = bench_bf16(), cand = bench_lut(), c2 = bench_bf16();
    double bf16_mib = double(2 * kv_elems * sizeof(uint16_t)) / (1024.0 * 1024.0);
    double net_mib = double(
        2 * h_k_tiles.size() * sizeof(uint4) +
        total_tiles * sizeof(int32_t) +
        2 * h_klut.size() +
        2 * h_k_raw_side.size() * sizeof(uint16_t)
    ) / (1024.0 * 1024.0);

    printf("[%s] BIT_EXACT: %d/%zu | CPU_REF: %d/%d | raw_tiles=%zu/%zu (%.2f%%) | net=%.2f/%.2f MiB (%.3fx) | ABA: c1=%.4f ms, lut12=%.4f ms, c2=%.4f ms (%.2fx)\n",
           name, mismatches, ob.size(), cpu_mismatches, CPU_CHECK_HEADS * HEAD_DIM,
           raw_tiles, total_tiles, 100.0 * double(raw_tiles) / double(total_tiles),
           net_mib, bf16_mib, bf16_mib / net_mib, c1, cand, c2, ((c1 + c2) * 0.5) / cand);

    CHECK_GPU(Free(d_q)); CHECK_GPU(Free(d_out_bf16)); CHECK_GPU(Free(d_out_lut));
    CHECK_GPU(Free(d_po)); CHECK_GPU(Free(d_pm)); CHECK_GPU(Free(d_pl));
    CHECK_GPU(Free(d_k_bf16)); CHECK_GPU(Free(d_v_bf16));
    if (d_k_tiles) { CHECK_GPU(Free(d_k_tiles)); CHECK_GPU(Free(d_v_tiles)); }
    CHECK_GPU(Free(d_klut)); CHECK_GPU(Free(d_vlut)); CHECK_GPU(Free(d_tile_slot));
    if (d_k_raw) { CHECK_GPU(Free(d_k_raw)); CHECK_GPU(Free(d_v_raw)); }
    return (mismatches || cpu_mismatches) ? 1 : 0;
}

int main() {
    size_t packed_cnt = 0, fallback_cnt = 0, tile_mismatches = 0;
    size_t codec_mismatches = run_exhaustive_codec_self_test(packed_cnt, fallback_cnt, tile_mismatches);
    printf("LUT12_EXHAUSTIVE_CODEC: %zu/65536 mismatches (packed=%zu, fallback=%zu; tile_rt=%zu/65536 across 64 tiles)\n",
           codec_mismatches, packed_cnt, fallback_cnt, tile_mismatches);
    int m1 = run_dist("normal(0,0.02)", false);
    int m2 = run_dist("student-t(4)*0.01", true);
    return (codec_mismatches || tile_mismatches || m1 || m2) ? 1 : 0;
}
