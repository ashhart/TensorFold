// Bit-Exact Interval-Conditioned BF16 KV Cache Residual Recovery (PanoSpec, arXiv:2612.42594)
// on AMD HIP / NVIDIA CUDA.
//
// Models long-context self-speculative verification with offloaded BF16 KV cache:
//   - GPU VRAM holds a 4-bit symmetric draft KV cache (group=32, 0.5 B/elem + 8 B BlockMeta).
//   - Each nonzero 4-bit draft code q in {+-1..+-7} defines an exact BF16 ordinal interval [ord_lo, ord_hi]
//     of width <= 207 (< 256), so its exact residual fits in a single coalesced uint8_t byte (8 bits/elem).
//   - Interval endpoints (q +- 0.5) * bf16(scale) have <= 11 mantissa bits and are exact in FP32 when
//     in range; extreme scales near max-finite BF16 (0x7F7F, where 7.5 * scale overflows FP32) are
//     explicitly clamped to [-bf16(0x7F7F), +bf16(0x7F7F)] identically on CPU, HIP, and CUDA as part
//     of the codec contract. Elements with q == 0 (or non-finite / wide-span blocks) store their low
//     byte in the coalesced uint8_t stream and their high byte in a compact escape stream indexed in
//     parallel via a single warp ballot + popc (~9.07 bits/elem total, 1.77x smaller PCIe H2D than BF16).
//   - Baseline and PanoSpec share the identical 4-warp GQA Split-K FlashDecode math & reduction tree so
//     the A/B/A benchmark isolates H2D bandwidth + bit-exact recovery with 0/2048 bit mismatches.
//
// Guarantees:
//   1. Exhaustive 131,136-word BF16 GPU codec round-trip: all 65,536 ordered patterns + all 65,536
//      shuffled patterns + 2 mixed-scale blocks (normal ~1.0 and max-finite 0x7F7F with escaped
//      zeros and nonzero subnormals 0x0001..0x807F): 0/131136 bit mismatches.
//   2. Exhaustive independent FP64 CPU attention oracle across ALL H_Q * D outputs (2,048 outputs).
//   3. 100% bit-exact GPU output parity vs raw BF16 PCIe H2D baseline (memcmp + std::isfinite).
//
// Compile & run (AMD Radeon RX 9070 XT, gfx1201, ROCm 7.2.1):
//   hipcc -O3 --offload-arch=gfx1201 -x hip tools/panospec_bf16_kv_recovery.cu -o /tmp/panospec && /tmp/panospec
// Compile & run (NVIDIA CUDA, e.g. RTX 3060 sm_86):
//   nvcc -O3 -arch=sm_86 tools/panospec_bf16_kv_recovery.cu -o /tmp/panospec && /tmp/panospec
// Measured output on RX 9070 XT (gfx1201, ROCm 7.2.1):
//   PANOSPEC_CODEC_131136: 0/131136 GPU round-trip bit mismatches (seq+shuf 65536 + mixed-scale 64)
//   PANOSPEC_GPU_BIT_EXACT: 0/2048 output bit mismatches vs raw BF16 baseline
//   PANOSPEC_CPU_FP64_REF: 0/2048 outputs exceeding 1e-5 (max_abs_err=1.93e-10)
//   PANOSPEC_PCIE_TRAFFIC: raw=128.00 MiB | panospec=72.52 MiB (9.07 bits/elem, 1.77x smaller H2D)
//   PANOSPEC_ABA_64K_KV: base1=3.001 ms | panospec=2.820 ms | base2=3.001 ms (1.06x vs base mean)
// Measured output on RTX 3060 (sm_86, CUDA nvcc):
//   PANOSPEC_CODEC_131136: 0/131136 GPU round-trip bit mismatches (seq+shuf 65536 + mixed-scale 64)
//   PANOSPEC_GPU_BIT_EXACT: 0/2048 output bit mismatches vs raw BF16 baseline
//   PANOSPEC_CPU_FP64_REF: 0/2048 outputs exceeding 1e-5 (max_abs_err=1.72e-10)
//   PANOSPEC_PCIE_TRAFFIC: raw=128.00 MiB | panospec=72.52 MiB (9.07 bits/elem, 1.77x smaller H2D)
//   PANOSPEC_ABA_64K_KV: base1=10.983 ms | panospec=7.472 ms | base2=10.902 ms (1.46x vs base mean)

#include <algorithm>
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
static inline hipError_t gpu_host_malloc(void **p, size_t n) { return hipHostMalloc(p, n); }
static inline hipError_t gpu_host_free(void *p) { return hipHostFree(p); }
__device__ __forceinline__ float warp_sum32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}
__device__ __forceinline__ float warp_bcast0(float v) { return __shfl(v, 0, 32); }
__device__ __forceinline__ uint32_t warp_ballot32(bool pred) {
    uint64_t mask = __ballot(pred);
    return (warpSize == 64 && (threadIdx.x & 32)) ? uint32_t(mask >> 32) : uint32_t(mask);
}
#else
#include <cuda_runtime.h>
#define GPU(fn) cuda##fn
static inline cudaError_t gpu_host_malloc(void **p, size_t n) { return cudaMallocHost(p, n); }
static inline cudaError_t gpu_host_free(void *p) { return cudaFreeHost(p); }
__device__ __forceinline__ float warp_sum32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_bcast0(float v) { return __shfl_sync(0xffffffffu, v, 0); }
__device__ __forceinline__ uint32_t warp_ballot32(bool pred) { return __ballot_sync(0xffffffffu, pred); }
#endif

#define CHECK_GPU_ERR(err) do {                                                     \
    auto _e = (err);                                                                \
    if (_e != GPU(Success)) {                                                       \
        fprintf(stderr, "GPU error %s:%d: %s\n", __FILE__, __LINE__,                \
                GPU(GetErrorString)(_e));                                           \
        exit(1);                                                                    \
    }                                                                               \
} while (0)
#define CHECK_GPU(call) CHECK_GPU_ERR(GPU(call))

constexpr int BLK      = 32;    // Elements per PanoSpec draft-quantization block (= 32-lane sub-warp)
constexpr int D_HEAD   = 128;   // Head dim (4 blocks of 32)
constexpr int SEGS     = D_HEAD / BLK;
constexpr int H_KV     = 4;     // KV heads
constexpr int GQA_GRP  = 4;     // Query heads per KV head
constexpr int H_Q      = H_KV * GQA_GRP;
constexpr int N_KV     = 65536; // Offloaded KV tokens (128 MiB raw BF16 total for K+V)
constexpr int N_SPLITS = 64;    // Split-K partitions per KV head
constexpr int TILE_T   = 4;     // Tokens staged per __syncthreads() to cut barrier overhead 4x

static_assert(D_HEAD == BLK * SEGS && GQA_GRP == SEGS && (N_KV / N_SPLITS) % TILE_T == 0,
              "Invalid FlashDecode geometry");

__host__ __device__ __forceinline__ uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
__host__ __device__ __forceinline__ float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
__host__ __device__ __forceinline__ float bf162f(uint16_t b) { return u2f(uint32_t(b) << 16); }
__host__ __device__ __forceinline__ uint16_t f2bf16_rn(float f) {
    uint32_t u = f2u(f);
    if ((u & 0x7F800000u) == 0x7F800000u)
        return (u & 0x007FFFFFu) ? uint16_t((u >> 16) | 0x0040u) : uint16_t(u >> 16);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__host__ __device__ __forceinline__ uint16_t bf16_to_ord(uint16_t u) {
    return (u & 0x8000u) ? uint16_t(~u) : uint16_t(u ^ 0x8000u);
}
__host__ __device__ __forceinline__ uint16_t ord_to_bf16(uint16_t o) {
    return (o & 0x8000u) ? uint16_t(o ^ 0x8000u) : uint16_t(~o);
}
__host__ __device__ __forceinline__ uint16_t f32_to_bf16_floor_ord(float f) {
    if (f <= -bf162f(0x7F7Fu)) return bf16_to_ord(0xFF7Fu);
    if (f >=  bf162f(0x7F7Fu)) return bf16_to_ord(0x7F7Fu);
    uint32_t u = f2u(f);
    uint16_t o = bf16_to_ord(uint16_t(u >> 16));
    if ((u & 0xFFFFu) != 0u && (u & 0x80000000u) && o > 0u) --o;
    return o;
}
__host__ __device__ __forceinline__ uint16_t f32_to_bf16_ceil_ord(float f) {
    if (f <= -bf162f(0x7F7Fu)) return bf16_to_ord(0xFF7Fu);
    if (f >=  bf162f(0x7F7Fu)) return bf16_to_ord(0x7F7Fu);
    uint32_t u = f2u(f);
    uint16_t o = bf16_to_ord(uint16_t(u >> 16));
    if ((u & 0xFFFFu) != 0u && !(u & 0x80000000u) && o < 0xFFFFu) ++o;
    return o;
}

// Exact in FP32 when in range ((q +- 0.5) has <= 4 mantissa bits, bf16(scale) has 7); extreme
// scales near max-finite BF16 (0x7F7F) rely on the explicit finite-range clamp in floor/ceil_ord.
__host__ __device__ __forceinline__ uint16_t panospec_ord_lo(int q, uint16_t scale_bf16) {
    float lo_m = (q == -7) ? -7.5f : (float(q) - 0.5f);
    uint16_t lo = f32_to_bf16_floor_ord(lo_m * bf162f(scale_bf16));
    return (lo > 0u) ? uint16_t(lo - 1u) : 0u;
}
static inline bool panospec_interval_u8(int q, uint16_t scale_bf16, uint16_t &ord_lo) {
    if (scale_bf16 == 0u || q == 0) return false;
    float hi_m = (q == 7) ? 7.5f : (float(q) + 0.5f);
    uint16_t lo = panospec_ord_lo(q, scale_bf16);
    uint16_t hi = f32_to_bf16_ceil_ord(hi_m * bf162f(scale_bf16));
    if (hi < 0xFFFFu) ++hi;
    if (uint32_t(hi) - uint32_t(lo) > 255u) return false;
    ord_lo = lo;
    return true;
}

struct alignas(8) BlockMeta { uint32_t esc_off; uint16_t scale_bf16; uint16_t pad; };
struct PanoSpecPacked {
    std::vector<uint8_t>   q4;      // GPU-resident 4-bit draft codes (16 B / 32-elem block)
    std::vector<BlockMeta> meta;    // GPU-resident {esc_off, scale_bf16} (8 B / block)
    std::vector<uint8_t>   res_u8;  // Host-streamed coalesced 8-bit residual (or raw lo-byte)
    std::vector<uint8_t>   esc_hi;  // Host-streamed compact raw hi-byte escape (~12% of elems)
};

static PanoSpecPacked encode_panospec(const uint16_t *src, size_t n_elems) {
    size_t n_blks = n_elems / BLK;
    PanoSpecPacked out;
    out.q4.resize(n_blks * (BLK / 2), 0u);
    out.meta.resize(n_blks);
    out.res_u8.resize(n_elems, 0u);
    out.esc_hi.reserve(n_elems / 4);

    for (size_t b = 0; b < n_blks; ++b) {
        const uint16_t *blk = src + b * BLK;
        bool has_nonfinite = false;
        float amax = 0.0f;
        for (int i = 0; i < BLK; ++i) {
            if ((blk[i] & 0x7F80u) == 0x7F80u) { has_nonfinite = true; break; }
            amax = std::max(amax, std::fabs(bf162f(blk[i])));
        }
        uint16_t s_bf16 = 0u;
        if (!has_nonfinite && amax > 0.0f) {
            uint16_t cand = ord_to_bf16(f32_to_bf16_ceil_ord(amax * (1.0f / 7.0f)));
            if ((cand & 0x7F80u) != 0x7F80u && bf162f(cand) > 0.0f && 7.5f * bf162f(cand) >= amax)
                s_bf16 = cand;
        }
        out.meta[b] = {uint32_t(out.esc_hi.size()), s_bf16, 0u};
        float s_f = bf162f(s_bf16);
        int q[BLK];
        for (int i = 0; i < BLK; ++i) {
            uint16_t ord_lo = 0u;
            if (s_bf16 != 0u) {
                int qi = std::max(-7, std::min(7, int(std::nearbyint(bf162f(blk[i]) / s_f))));
                uint16_t o = bf16_to_ord(blk[i]);
                if (qi != 0 && panospec_interval_u8(qi, s_bf16, ord_lo)
                    && o >= ord_lo && uint32_t(o - ord_lo) <= 255u) {
                    q[i] = qi;
                    out.res_u8[b * BLK + i] = uint8_t(o - ord_lo);
                    continue;
                }
            }
            q[i] = 0;
            out.res_u8[b * BLK + i] = uint8_t(blk[i] & 0xFFu);
            out.esc_hi.push_back(uint8_t(blk[i] >> 8));
        }
        for (int i = 0; i < BLK; i += 2)
            out.q4[b * (BLK / 2) + (i >> 1)] = uint8_t(((q[i] + 8) & 0x0Fu) | (((q[i + 1] + 8) & 0x0Fu) << 4));
    }
    if (out.esc_hi.empty()) out.esc_hi.push_back(0u);
    return out;
}

__device__ __forceinline__ uint16_t decode_panospec_lane(
    const uint8_t *__restrict__ q4, const BlockMeta *__restrict__ meta,
    const uint8_t *__restrict__ res_u8, const uint8_t *__restrict__ esc_hi,
    size_t blk_idx, int lane)
{
    uint8_t packed = q4[blk_idx * (BLK / 2) + (lane >> 1)];
    int q = int((lane & 1) ? (packed >> 4) : (packed & 0x0Fu)) - 8;
    BlockMeta bm = meta[blk_idx];
    uint8_t rb = res_u8[blk_idx * BLK + lane];
    bool is_esc = (bm.scale_bf16 == 0u || q == 0);
    uint32_t esc_mask = warp_ballot32(is_esc);
    if (is_esc) {
        uint32_t rank = __popc(esc_mask & ((lane == 0) ? 0u : ((1u << lane) - 1u)));
        return uint16_t(rb) | (uint16_t(esc_hi[size_t(bm.esc_off) + rank]) << 8);
    }
    return ord_to_bf16(uint16_t(panospec_ord_lo(q, bm.scale_bf16) + uint16_t(rb)));
}

__global__ void panospec_roundtrip_kernel(
    const uint8_t *__restrict__ q4, const BlockMeta *__restrict__ meta,
    const uint8_t *__restrict__ res_u8, const uint8_t *__restrict__ esc_hi,
    uint16_t *__restrict__ out_bf16, int n_blks)
{
    int b = blockIdx.x, lane = threadIdx.x & 31;
    if (b < n_blks) out_bf16[size_t(b) * BLK + lane] = decode_panospec_lane(q4, meta, res_u8, esc_hi, size_t(b), lane);
}

// Baseline 4-warp GQA Split-K FlashDecode reading raw BF16 K/V transferred from pinned host RAM.
__global__ void flash_decode_bf16_gqa_splitk(
    const float *__restrict__ Q, const uint16_t *__restrict__ K, const uint16_t *__restrict__ V,
    float *__restrict__ part_o, float *__restrict__ part_m, float *__restrict__ part_l, float inv_sqrt_d)
{
    __shared__ float sh_k[TILE_T][D_HEAD], sh_v[TILE_T][D_HEAD];
    int hkv = blockIdx.x, sp = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int hq = hkv * GQA_GRP + warp, seg_len = N_KV / N_SPLITS, t0 = sp * seg_len, t1 = t0 + seg_len;
    float qv[SEGS], acc[SEGS];
    for (int s = 0; s < SEGS; ++s) { qv[s] = Q[hq * D_HEAD + s * BLK + lane]; acc[s] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (int t = t0; t < t1; t += TILE_T) {
        for (int dt = 0; dt < TILE_T; ++dt) {
            size_t base = (size_t(hkv) * N_KV + (t + dt)) * D_HEAD;
            sh_k[dt][warp * BLK + lane] = bf162f(K[base + warp * BLK + lane]);
            sh_v[dt][warp * BLK + lane] = bf162f(V[base + warp * BLK + lane]);
        }
        __syncthreads();
        for (int dt = 0; dt < TILE_T; ++dt) {
            float dot = 0.0f;
            for (int s = 0; s < SEGS; ++s) dot = __fmaf_rn(qv[s], sh_k[dt][s * BLK + lane], dot);
            float score = warp_bcast0(warp_sum32(dot)) * inv_sqrt_d;
            float m_new = fmaxf(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            float p = expf(score - m_new);
            for (int s = 0; s < SEGS; ++s) acc[s] = __fmaf_rn(p, sh_v[dt][s * BLK + lane], acc[s] * alpha);
            l = __fmaf_rn(l, alpha, p);
            m = m_new;
        }
        __syncthreads();
    }
    size_t po = (size_t(hq) * N_SPLITS + sp) * D_HEAD;
    for (int s = 0; s < SEGS; ++s) part_o[po + s * BLK + lane] = acc[s];
    if (lane == 0) { part_m[hq * N_SPLITS + sp] = m; part_l[hq * N_SPLITS + sp] = l; }
}

// Fused PanoSpec 4-warp GQA Split-K FlashDecode with identical Q*K/softmax/V math.
__global__ void flash_decode_panospec_gqa_splitk(
    const float *__restrict__ Q,
    const uint8_t *__restrict__ k_q4, const BlockMeta *__restrict__ k_meta,
    const uint8_t *__restrict__ k_ru8, const uint8_t *__restrict__ k_ehi,
    const uint8_t *__restrict__ v_q4, const BlockMeta *__restrict__ v_meta,
    const uint8_t *__restrict__ v_ru8, const uint8_t *__restrict__ v_ehi,
    float *__restrict__ part_o, float *__restrict__ part_m, float *__restrict__ part_l, float inv_sqrt_d)
{
    __shared__ float sh_k[TILE_T][D_HEAD], sh_v[TILE_T][D_HEAD];
    int hkv = blockIdx.x, sp = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int hq = hkv * GQA_GRP + warp, seg_len = N_KV / N_SPLITS, t0 = sp * seg_len, t1 = t0 + seg_len;
    float qv[SEGS], acc[SEGS];
    for (int s = 0; s < SEGS; ++s) { qv[s] = Q[hq * D_HEAD + s * BLK + lane]; acc[s] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (int t = t0; t < t1; t += TILE_T) {
        for (int dt = 0; dt < TILE_T; ++dt) {
            size_t bi = (size_t(hkv) * N_KV + (t + dt)) * SEGS + warp;
            sh_k[dt][warp * BLK + lane] = bf162f(decode_panospec_lane(k_q4, k_meta, k_ru8, k_ehi, bi, lane));
            sh_v[dt][warp * BLK + lane] = bf162f(decode_panospec_lane(v_q4, v_meta, v_ru8, v_ehi, bi, lane));
        }
        __syncthreads();
        for (int dt = 0; dt < TILE_T; ++dt) {
            float dot = 0.0f;
            for (int s = 0; s < SEGS; ++s) dot = __fmaf_rn(qv[s], sh_k[dt][s * BLK + lane], dot);
            float score = warp_bcast0(warp_sum32(dot)) * inv_sqrt_d;
            float m_new = fmaxf(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            float p = expf(score - m_new);
            for (int s = 0; s < SEGS; ++s) acc[s] = __fmaf_rn(p, sh_v[dt][s * BLK + lane], acc[s] * alpha);
            l = __fmaf_rn(l, alpha, p);
            m = m_new;
        }
        __syncthreads();
    }
    size_t po = (size_t(hq) * N_SPLITS + sp) * D_HEAD;
    for (int s = 0; s < SEGS; ++s) part_o[po + s * BLK + lane] = acc[s];
    if (lane == 0) { part_m[hq * N_SPLITS + sp] = m; part_l[hq * N_SPLITS + sp] = l; }
}

__global__ void flash_decode_combine(
    const float *__restrict__ part_o, const float *__restrict__ part_m,
    const float *__restrict__ part_l, float *__restrict__ out)
{
    int hq = blockIdx.x, d = threadIdx.x;
    float m = -INFINITY;
    for (int sp = 0; sp < N_SPLITS; ++sp) m = fmaxf(m, part_m[hq * N_SPLITS + sp]);
    float num = 0.0f, den = 0.0f;
    for (int sp = 0; sp < N_SPLITS; ++sp) {
        float w = expf(part_m[hq * N_SPLITS + sp] - m);
        num = __fmaf_rn(w, part_o[(size_t(hq) * N_SPLITS + sp) * D_HEAD + d], num);
        den = __fmaf_rn(w, part_l[hq * N_SPLITS + sp], den);
    }
    out[hq * D_HEAD + d] = num / den;
}

static int run_exhaustive_65536_gpu_test() {
    // 65,536 ordered + 65,536 shuffled + 2 mixed-scale blocks (normal + max-finite with escaped subnormals).
    constexpr size_t N_ALL = 65536;
    constexpr size_t N_TOT = N_ALL * 2 + BLK * 2;
    std::vector<uint16_t> all_bf16(N_TOT);
    for (size_t i = 0; i < N_ALL; ++i) { all_bf16[i] = uint16_t(i); all_bf16[N_ALL + i] = uint16_t(i); }
    std::mt19937 perm_rng(12345u);
    std::shuffle(all_bf16.begin() + N_ALL, all_bf16.begin() + N_ALL * 2, perm_rng);
    // Mixed-scale block 0: normal values (~1.0) + escaped zeros and nonzero subnormals (0x0001..0x807F).
    for (size_t i = 0; i < BLK; ++i) all_bf16[N_ALL * 2 + i] = uint16_t(0x3F80u + (i & 7u) * 8u);
    const uint16_t sub_esc[6] = {0x0000u, 0x8000u, 0x0001u, 0x007Fu, 0x8001u, 0x807Fu};
    for (size_t i = 0; i < 6; ++i) all_bf16[N_ALL * 2 + 1 + i * 5] = sub_esc[i];
    // Mixed-scale block 1: max-finite 0x7F7F (scale 0x7E12 -> 7.5*scale FP32 overflow clamp) + subnormals.
    for (size_t i = 0; i < BLK; ++i) all_bf16[N_ALL * 2 + BLK + i] = (i & 1u) ? 0x7F7Fu : 0xFF7Fu;
    for (size_t i = 0; i < 6; ++i) all_bf16[N_ALL * 2 + BLK + i * 5] = sub_esc[i];

    PanoSpecPacked pk = encode_panospec(all_bf16.data(), N_TOT);
    const size_t mix_b0 = (N_ALL * 2) / BLK;
    if (pk.meta[mix_b0].scale_bf16 == 0u || pk.meta[mix_b0 + 1].scale_bf16 == 0u) {
        fprintf(stderr, "Mixed-scale blocks unexpectedly fell back to raw scale=0\n");
        return -1;
    }

    uint8_t *d_q4 = nullptr, *d_ru8 = nullptr, *d_ehi = nullptr;
    BlockMeta *d_meta = nullptr;
    uint16_t *d_out = nullptr;
    CHECK_GPU(Malloc(&d_q4, pk.q4.size()));
    CHECK_GPU(Malloc(&d_meta, pk.meta.size() * sizeof(BlockMeta)));
    CHECK_GPU(Malloc(&d_ru8, pk.res_u8.size()));
    CHECK_GPU(Malloc(&d_ehi, pk.esc_hi.size()));
    CHECK_GPU(Malloc(&d_out, N_TOT * sizeof(uint16_t)));
    CHECK_GPU(Memset(d_out, 0xA5, N_TOT * sizeof(uint16_t)));
    CHECK_GPU(Memcpy(d_q4, pk.q4.data(), pk.q4.size(), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_meta, pk.meta.data(), pk.meta.size() * sizeof(BlockMeta), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_ru8, pk.res_u8.data(), pk.res_u8.size(), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_ehi, pk.esc_hi.data(), pk.esc_hi.size(), GPU(MemcpyHostToDevice)));

    panospec_roundtrip_kernel<<<int(N_TOT / BLK), 32>>>(d_q4, d_meta, d_ru8, d_ehi, d_out, int(N_TOT / BLK));
    CHECK_GPU(GetLastError());
    CHECK_GPU(DeviceSynchronize());

    std::vector<uint16_t> got(N_TOT);
    CHECK_GPU(Memcpy(got.data(), d_out, N_TOT * sizeof(uint16_t), GPU(MemcpyDeviceToHost)));
    int mismatches = 0;
    for (size_t i = 0; i < N_TOT; ++i) if (got[i] != all_bf16[i]) ++mismatches;
    CHECK_GPU(Free(d_out)); CHECK_GPU(Free(d_ehi)); CHECK_GPU(Free(d_ru8));
    CHECK_GPU(Free(d_meta)); CHECK_GPU(Free(d_q4));
    return mismatches;
}

int main() {
    int codec_mismatches = run_exhaustive_65536_gpu_test();

    const size_t kv_elems = size_t(H_KV) * N_KV * D_HEAD, kv_bytes = kv_elems * sizeof(uint16_t);
    const size_t out_elems = size_t(H_Q) * D_HEAD;
    const float inv_sqrt_d = 1.0f / std::sqrt(float(D_HEAD));

    std::mt19937 rng(20261231u);
    std::normal_distribution<float> dist_q(0.0f, 0.25f), dist_kv(0.0f, 0.02f);
    std::vector<float> h_Q(out_elems);
    for (auto &v : h_Q) v = dist_q(rng);

    uint16_t *h_K = nullptr, *h_V = nullptr;
    CHECK_GPU_ERR(gpu_host_malloc(reinterpret_cast<void **>(&h_K), kv_bytes));
    CHECK_GPU_ERR(gpu_host_malloc(reinterpret_cast<void **>(&h_V), kv_bytes));
    for (size_t i = 0; i < kv_elems; ++i) { h_K[i] = f2bf16_rn(dist_kv(rng)); h_V[i] = f2bf16_rn(dist_kv(rng)); }
    h_K[0] = 0x8000u; h_K[1] = 0x0000u; h_K[2] = 0x0001u; h_K[3] = 0x807Fu;
    h_V[0] = 0x8000u; h_V[1] = 0x0000u; h_V[2] = 0x0001u; h_V[3] = 0x807Fu;

    PanoSpecPacked pkK = encode_panospec(h_K, kv_elems), pkV = encode_panospec(h_V, kv_elems);
    const size_t raw_h2d_bytes = 2 * kv_bytes;
    const size_t ps_h2d_bytes = pkK.res_u8.size() + pkK.esc_hi.size() + pkV.res_u8.size() + pkV.esc_hi.size();

    uint8_t *h_k_ru8 = nullptr, *h_k_ehi = nullptr, *h_v_ru8 = nullptr, *h_v_ehi = nullptr;
    CHECK_GPU_ERR(gpu_host_malloc(reinterpret_cast<void **>(&h_k_ru8), pkK.res_u8.size()));
    CHECK_GPU_ERR(gpu_host_malloc(reinterpret_cast<void **>(&h_k_ehi), pkK.esc_hi.size()));
    CHECK_GPU_ERR(gpu_host_malloc(reinterpret_cast<void **>(&h_v_ru8), pkV.res_u8.size()));
    CHECK_GPU_ERR(gpu_host_malloc(reinterpret_cast<void **>(&h_v_ehi), pkV.esc_hi.size()));
    memcpy(h_k_ru8, pkK.res_u8.data(), pkK.res_u8.size());
    memcpy(h_k_ehi, pkK.esc_hi.data(), pkK.esc_hi.size());
    memcpy(h_v_ru8, pkV.res_u8.data(), pkV.res_u8.size());
    memcpy(h_v_ehi, pkV.esc_hi.data(), pkV.esc_hi.size());

    float *d_Q = nullptr, *d_part_o = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;
    float *d_out_base = nullptr, *d_out_ps = nullptr;
    uint16_t *d_K = nullptr, *d_V = nullptr;
    BlockMeta *d_k_meta = nullptr, *d_v_meta = nullptr;
    uint8_t *d_k_q4 = nullptr, *d_v_q4 = nullptr;
    uint8_t *d_k_ru8 = nullptr, *d_k_ehi = nullptr, *d_v_ru8 = nullptr, *d_v_ehi = nullptr;

    CHECK_GPU(Malloc(&d_Q, out_elems * sizeof(float)));
    CHECK_GPU(Malloc(&d_K, kv_bytes)); CHECK_GPU(Malloc(&d_V, kv_bytes));
    CHECK_GPU(Malloc(&d_k_q4, pkK.q4.size())); CHECK_GPU(Malloc(&d_v_q4, pkV.q4.size()));
    CHECK_GPU(Malloc(&d_k_meta, pkK.meta.size() * sizeof(BlockMeta)));
    CHECK_GPU(Malloc(&d_v_meta, pkV.meta.size() * sizeof(BlockMeta)));
    CHECK_GPU(Malloc(&d_k_ru8, pkK.res_u8.size())); CHECK_GPU(Malloc(&d_k_ehi, pkK.esc_hi.size()));
    CHECK_GPU(Malloc(&d_v_ru8, pkV.res_u8.size())); CHECK_GPU(Malloc(&d_v_ehi, pkV.esc_hi.size()));
    CHECK_GPU(Malloc(&d_part_o, size_t(H_Q) * N_SPLITS * D_HEAD * sizeof(float)));
    CHECK_GPU(Malloc(&d_part_m, size_t(H_Q) * N_SPLITS * sizeof(float)));
    CHECK_GPU(Malloc(&d_part_l, size_t(H_Q) * N_SPLITS * sizeof(float)));
    CHECK_GPU(Malloc(&d_out_base, out_elems * sizeof(float)));
    CHECK_GPU(Malloc(&d_out_ps, out_elems * sizeof(float)));

    CHECK_GPU(Memcpy(d_Q, h_Q.data(), out_elems * sizeof(float), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_k_q4, pkK.q4.data(), pkK.q4.size(), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_v_q4, pkV.q4.data(), pkV.q4.size(), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_k_meta, pkK.meta.data(), pkK.meta.size() * sizeof(BlockMeta), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_v_meta, pkV.meta.data(), pkV.meta.size() * sizeof(BlockMeta), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memset(d_out_base, 0x7F, out_elems * sizeof(float)));
    CHECK_GPU(Memset(d_out_ps, 0xFF, out_elems * sizeof(float)));

    dim3 grid_sk(H_KV, N_SPLITS);
    auto run_base = [&]() {
        CHECK_GPU(Memcpy(d_K, h_K, kv_bytes, GPU(MemcpyHostToDevice)));
        CHECK_GPU(Memcpy(d_V, h_V, kv_bytes, GPU(MemcpyHostToDevice)));
        flash_decode_bf16_gqa_splitk<<<grid_sk, GQA_GRP * 32>>>(
            d_Q, d_K, d_V, d_part_o, d_part_m, d_part_l, inv_sqrt_d);
        CHECK_GPU(GetLastError());
        flash_decode_combine<<<H_Q, D_HEAD>>>(d_part_o, d_part_m, d_part_l, d_out_base);
        CHECK_GPU(GetLastError());
        CHECK_GPU(DeviceSynchronize());
    };
    auto run_panospec = [&]() {
        CHECK_GPU(Memcpy(d_k_ru8, h_k_ru8, pkK.res_u8.size(), GPU(MemcpyHostToDevice)));
        CHECK_GPU(Memcpy(d_k_ehi, h_k_ehi, pkK.esc_hi.size(), GPU(MemcpyHostToDevice)));
        CHECK_GPU(Memcpy(d_v_ru8, h_v_ru8, pkV.res_u8.size(), GPU(MemcpyHostToDevice)));
        CHECK_GPU(Memcpy(d_v_ehi, h_v_ehi, pkV.esc_hi.size(), GPU(MemcpyHostToDevice)));
        flash_decode_panospec_gqa_splitk<<<grid_sk, GQA_GRP * 32>>>(
            d_Q, d_k_q4, d_k_meta, d_k_ru8, d_k_ehi, d_v_q4, d_v_meta, d_v_ru8, d_v_ehi,
            d_part_o, d_part_m, d_part_l, inv_sqrt_d);
        CHECK_GPU(GetLastError());
        flash_decode_combine<<<H_Q, D_HEAD>>>(d_part_o, d_part_m, d_part_l, d_out_ps);
        CHECK_GPU(GetLastError());
        CHECK_GPU(DeviceSynchronize());
    };

    run_base();
    CHECK_GPU(Memset(d_part_o, 0xFF, size_t(H_Q) * N_SPLITS * D_HEAD * sizeof(float)));
    CHECK_GPU(Memset(d_part_m, 0xFF, size_t(H_Q) * N_SPLITS * sizeof(float)));
    CHECK_GPU(Memset(d_part_l, 0xFF, size_t(H_Q) * N_SPLITS * sizeof(float)));
    run_panospec();

    std::vector<float> ob(out_elems), op(out_elems);
    CHECK_GPU(Memcpy(ob.data(), d_out_base, out_elems * sizeof(float), GPU(MemcpyDeviceToHost)));
    CHECK_GPU(Memcpy(op.data(), d_out_ps, out_elems * sizeof(float), GPU(MemcpyDeviceToHost)));

    int gpu_mismatches = 0;
    for (size_t i = 0; i < out_elems; ++i)
        if (!std::isfinite(ob[i]) || !std::isfinite(op[i]) || memcmp(&ob[i], &op[i], sizeof(float)) != 0)
            ++gpu_mismatches;

    int cpu_mismatches = 0;
    double max_abs_err = 0.0;
    for (int hq = 0; hq < H_Q; ++hq) {
        int hkv = hq / GQA_GRP;
        std::vector<double> scores(N_KV);
        double m = -INFINITY;
        for (int t = 0; t < N_KV; ++t) {
            const uint16_t *kr = h_K + (size_t(hkv) * N_KV + t) * D_HEAD;
            double dot = 0.0;
            for (int d = 0; d < D_HEAD; ++d) dot += double(h_Q[hq * D_HEAD + d]) * double(bf162f(kr[d]));
            scores[t] = dot * double(inv_sqrt_d);
            if (scores[t] > m) m = scores[t];
        }
        double den = 0.0;
        std::vector<double> acc(D_HEAD, 0.0);
        for (int t = 0; t < N_KV; ++t) {
            double p = std::exp(scores[t] - m);
            den += p;
            const uint16_t *vr = h_V + (size_t(hkv) * N_KV + t) * D_HEAD;
            for (int d = 0; d < D_HEAD; ++d) acc[d] += p * double(bf162f(vr[d]));
        }
        for (int d = 0; d < D_HEAD; ++d) {
            double ref = acc[d] / den, got = double(op[hq * D_HEAD + d]), err = std::fabs(ref - got);
            if (err > max_abs_err) max_abs_err = err;
            if (!std::isfinite(ref) || !std::isfinite(got) || err > 1e-5) ++cpu_mismatches;
        }
    }

    auto bench = [&](auto fn) {
        for (int w = 0; w < 3; ++w) fn();
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 15; ++it) fn();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 15.0;
    };
    double c1 = bench(run_base), cand = bench(run_panospec), c2 = bench(run_base);

    printf("PANOSPEC_CODEC_131136: %d/131136 GPU round-trip bit mismatches (seq+shuf 65536 + mixed-scale 64)\n", codec_mismatches);
    printf("PANOSPEC_GPU_BIT_EXACT: %d/%zu output bit mismatches vs raw BF16 baseline\n", gpu_mismatches, out_elems);
    printf("PANOSPEC_CPU_FP64_REF: %d/%zu outputs exceeding 1e-5 (max_abs_err=%.2e)\n", cpu_mismatches, out_elems, max_abs_err);
    printf("PANOSPEC_PCIE_TRAFFIC: raw=%.2f MiB | panospec=%.2f MiB (%.2f bits/elem, %.2fx smaller H2D)\n",
           double(raw_h2d_bytes) / 1048576.0, double(ps_h2d_bytes) / 1048576.0,
           8.0 * double(ps_h2d_bytes) / double(2 * kv_elems), double(raw_h2d_bytes) / double(ps_h2d_bytes));
    printf("PANOSPEC_ABA_64K_KV: base1=%.3f ms | panospec=%.3f ms | base2=%.3f ms (%.2fx vs base mean)\n",
           c1, cand, c2, ((c1 + c2) * 0.5) / cand);

    CHECK_GPU(Free(d_out_ps)); CHECK_GPU(Free(d_out_base));
    CHECK_GPU(Free(d_part_l)); CHECK_GPU(Free(d_part_m)); CHECK_GPU(Free(d_part_o));
    CHECK_GPU(Free(d_v_ehi)); CHECK_GPU(Free(d_v_ru8)); CHECK_GPU(Free(d_k_ehi)); CHECK_GPU(Free(d_k_ru8));
    CHECK_GPU(Free(d_v_meta)); CHECK_GPU(Free(d_k_meta)); CHECK_GPU(Free(d_v_q4)); CHECK_GPU(Free(d_k_q4));
    CHECK_GPU(Free(d_V)); CHECK_GPU(Free(d_K)); CHECK_GPU(Free(d_Q));
    CHECK_GPU_ERR(gpu_host_free(h_v_ehi)); CHECK_GPU_ERR(gpu_host_free(h_v_ru8));
    CHECK_GPU_ERR(gpu_host_free(h_k_ehi)); CHECK_GPU_ERR(gpu_host_free(h_k_ru8));
    CHECK_GPU_ERR(gpu_host_free(h_V)); CHECK_GPU_ERR(gpu_host_free(h_K));
    return (codec_mismatches || gpu_mismatches || cpu_mismatches) ? 1 : 0;
}
