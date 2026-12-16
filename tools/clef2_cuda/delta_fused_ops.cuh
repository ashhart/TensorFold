#pragma once
#include "common.cuh"
#include <cooperative_groups.h>

// Device helpers and shared-memory layout of the fused gated delta-net kernel (delta_fused_chunks.cuh).
namespace clef {
namespace fused_delta_detail {
constexpr int heads = 32, rows = 64, dim = 128, threads = 256;
namespace cg = cooperative_groups;

// Shared memory regions (bytes). Later stages reuse regions whose contents are dead.
template <int P> struct Layout {
    static constexpr int V = dim / P;      // value columns a CTA owns
    static constexpr int off_q = 0;        // queries, then Q, bf16 [64][128]; then local bf16 [64][64]
    static constexpr int off_local = 0;
    static constexpr int off_f = 8192;     // P > 1: update^T bf16 [V][64], after local
    static constexpr int off_qd = 16384;   // q_decay bf16 [64][128]
    static constexpr int off_ks = 32768;   // conv+SiLU keys before the norm, bf16 [64][128]
    // By P: P = 1 lays u^T over values and K; P > 1 shares one region for K, L^T, u^T and one for values, cur, y.
    static constexpr int off_vs = P == 1 ? 49152 : 65536;  // values bf16 [64][128] row-major, P > 1 [64][V]
    static constexpr int off_u = 49152;  // u^T fp32 [128][64], P > 1 [V][64]
    static constexpr int off_k = P == 1 ? 65536 : 49152;  // K, then L^T, fp32 [64][64]
    static constexpr int off_l = off_k;
    static constexpr int off_cur = P == 1 ? 81920 : 65536;  // cur, then y, bf16 [64][128], P > 1 [64][V]
    static constexpr int off_y = off_cur;
    static constexpr int off_s = 81920;  // P > 1: the state rounded to BF16, S^T [V][128]
    // Per-row cum, beta, 1/|k|, left, right, 1/|q|.
    static constexpr int off_sc = P == 1 ? 98304 : off_s + V * dim * 2;
    static constexpr int smem_bytes = off_sc + 6 * rows * 4;
};
// A chunk's slot in global memory, read through L2 (DSMEM is slower on GB10): queries, keys after SiLU, bf16 [64][128];
constexpr int slot_q_at = 0, slot_k_at = rows * dim * 2, slot_v_at = 2 * slot_k_at, slot_s_at = 2 * slot_v_at;
constexpr int slot_bytes = slot_s_at + 6 * rows * 4;  // values bf16 [64][256]; rows 1/|q|, 1/|k|, cum A, B, beta A, B
// Global bytes a cluster uses: two slots, by chunk parity.
constexpr int share_bytes = 2 * slot_bytes;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
// Fast tier: approximate exp and divide (a few FP32 ulp) ahead of the same BF16 roundings as the reference.
__device__ __forceinline__ float fast_silu(float u) { return __fdividef(u, 1.f + __expf(-u)); }
__device__ __forceinline__ float fast_sigmoid(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }

// Same reduction order as delta_detail::squares.
__device__ __forceinline__ float squares(const float (&a)[4]) {
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) sum += a[j] * a[j];
    #pragma unroll
    for (int s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffff, sum, s);
    return __shfl_sync(0xffffffff, sum, 0);
}

// Swizzled byte offsets: XOR the 16-byte chunk with row&7 so ldmatrix rows hit distinct banks.
__device__ __forceinline__ int sw128(int r, int c) { return r * 256 + ((((c >> 3) ^ (r & 7))) << 4) + ((c & 7) << 1); }
__device__ __forceinline__ int sw64(int r, int c) { return r * 128 + ((((c >> 3) ^ (r & 7))) << 4) + ((c & 7) << 1); }
__device__ __forceinline__ int swu(int v, int tok) { return v * 256 + ((((tok >> 1) ^ ((v & 7) << 2))) << 3) + ((tok & 1) << 2); }

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ float lo16(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi16(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Split cluster barrier: arrive releases this CTA's shared writes (and orders its reads of peers), wait acquires.
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }

} // namespace fused_delta_detail
} // namespace clef
