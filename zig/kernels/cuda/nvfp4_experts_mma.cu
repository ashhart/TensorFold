// Opt-in Qwen4 NVFP4 experts on the block-scaled FP4 mma (sm_120a / sm_121a): NVFP4 rows times NVFP4 weights.

#include <cuda_bf16.h>
#include <stdint.h>

#include "mma4.cuh"
#include "common/qmm_frag.cuh"

namespace tf_nvfp4_mma {

constexpr int ROWS = 16;              // a plan item's pairs at most (the Qwen4 router's tile)
constexpr int TJ = 4;                 // n8 tiles a warp: 32 output columns
constexpr int WARPS = 4;              // a block's warps side by side over columns
constexpr int COLS = WARPS * 8 * TJ;  // a block's 128 columns
constexpr int STAGES = 4;             // 64-input steps in flight

// One staged 64-input step of an item's rows: 32-byte rows whose two chunks sit where mma4::chunk<A4> puts them.
struct Stage {
    uint4 a[2 * ROWS];
    uint32_t sa[ROWS];  // a row's four e4m3 block scales
};

// Row r's 16-byte chunk c in a stage: the loader writes it there and ldmatrix reads it back.
__device__ __forceinline__ int slot(int r, int c) { return 2 * r + mma4::chunk<mma4::A4>(r, c); }

// ldmatrix x4's row addresses: lane l gives row (l % 8) + 8 ((l / 8) % 2) of chunk l / 16.
__device__ __forceinline__ int ld_row(int lane) { return (lane & 7) + ((lane >> 3) & 1) * 8; }
__device__ __forceinline__ int ld_chunk(int lane) { return lane >> 4; }

// Plane m's 64-column tile of expert e holding column n0, at its first step: tf_ck_pack4's order, planes outermost.
__device__ __forceinline__ size_t tile_of(int m, int experts, int e, int N, int n0, int KG) {
    return ((static_cast<size_t>(m) * experts + e) * (N / 64) + n0 / 64) * KG;
}

// A lane's uint2 of n8 tile j at step kg: lane (g, t) holds column n0 + 8 j + g, inputs 8 t and 32 + 8 t on.
__device__ __forceinline__ size_t word_at(size_t tile, int n0, int lane, int j, int kg) {
    return (tile + kg) * 256 + (n0 % 64 / 8 + j) * 32 + lane;
}

// Column n0 + 8 j + g's four e4m3 block scales at step kg, a u32 of tf_ck_pack4_scales' tiles.
__device__ __forceinline__ size_t scale_at(size_t tile, int n0, int g, int j, int kg) {
    return (tile + kg) * 64 + n0 % 64 + j * 8 + g;
}

__device__ __forceinline__ float bf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// SiLU(gate) times up on the bf16-rounded sums, each product rounded to bf16 as the CUDA-core epilogue rounds it.
__device__ __forceinline__ float swiglu(float g, float u) {
    const float gv = bf(g), uv = bf(u);
    return bf(gv / (1.0f + expf(-gv))) * uv;
}

}  // namespace tf_nvfp4_mma

// A block: one plan item's pairs (16 at most) by 128 columns; PLANES 2 gate and up planes to SwiGLU, 1 a plain down.
template <int PLANES>
__device__ __forceinline__ void mma_experts(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                            int slots, const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                            const float* __restrict__ alpha, int K, int N, int experts,
                                            const int* __restrict__ items, const int* __restrict__ counts,
                                            const int* __restrict__ members, __nv_bfloat16* __restrict__ out) {
    using namespace tf_nvfp4_mma;
    __shared__ __align__(128) Stage st[STAGES];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int NB = N / COLS, KG = K / 64, units = __ldg(counts) * NB;
    // loader roles: threads 0-31 a row's 16-byte chunk (row tid / 2, chunk tid % 2), threads 32-47 a row's scales
    const int lrow_load = tid < 2 * ROWS ? tid >> 1 : (tid - 2 * ROWS) & (ROWS - 1), half = tid & 1;
    const bool load_a = tid < 2 * ROWS, load_s = tid >= 2 * ROWS && tid < 3 * ROWS;
    const int lrow = ld_row(lane), lchunk = ld_chunk(lane);
    for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
        const int it = unit / NB, n0 = (unit - it * NB) * COLS + warp * 8 * TJ;
        const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
        const bool live = lrow_load < cnt;  // rows past the item read the first pair's row as zeros, never stored
        const int pair = __ldg(members + first + (live ? lrow_load : 0));
        const size_t xr = slots ? pair / slots : pair;
        const uint8_t* a_src = codes + xr * (K / 2) + half * 16;
        const uint8_t* s_src = xs + xr * (K / 16);
        size_t tile[PLANES];
#pragma unroll
        for (int m = 0; m < PLANES; ++m) tile[m] = tile_of(m, experts, e, N, n0, KG);
        auto load = [&](int kg) {
            Stage& p = st[kg % STAGES];
            if (load_a) qmm_frag::cp16z(&p.a[slot(lrow_load, half)], a_src + kg * 32, live);
            if (load_s) qmm_frag::cp4(&p.sa[lrow_load], s_src + kg * 4);
        };
        float acc[PLANES][TJ][4] = {};
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < KG) load(s);
            qmm_frag::commit();
        }
        for (int kg = 0; kg < KG; ++kg) {  // a column's sum takes its 64-input steps in order
            qmm_frag::wait<STAGES - 2>();
            __syncthreads();
            if (kg + STAGES - 1 < KG) load(kg + STAGES - 1);
            qmm_frag::commit();
            const Stage& p = st[kg % STAGES];
            uint32_t a[4];
            qmm_frag::ldmatrix4(a, &p.a[slot(lrow, lchunk)]);
            const uint32_t sa = p.sa[g + (t & 1) * 8];  // lanes t 0 and 1 give rows g and g + 8's scales
#pragma unroll
            for (int m = 0; m < PLANES; ++m)
#pragma unroll
                for (int j = 0; j < TJ; ++j) {
                    const uint2 b = __ldg(reinterpret_cast<const uint2*>(w) + word_at(tile[m], n0, lane, j, kg));
                    const uint32_t sb = __ldg(reinterpret_cast<const uint32_t*>(ws) + scale_at(tile[m], n0, g, j, kg));
                    mma4::mma_fp4(acc[m][j], a, b.x, b.y, sa, sb);
                }
        }
        __syncthreads();  // every warp is past the last stage before the next unit's first loads
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (g + 8 * h >= cnt) continue;
            const size_t row = static_cast<size_t>(__ldg(members + first + g + 8 * h)) * N;
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                const int col = n0 + j * 8 + 2 * t;
                float o0, o1;
                if constexpr (PLANES == 2) {
                    const float ag = __ldg(alpha + e), au = __ldg(alpha + experts + e);
                    o0 = swiglu(acc[0][j][2 * h] * ag, acc[1][j][2 * h] * au);
                    o1 = swiglu(acc[0][j][2 * h + 1] * ag, acc[1][j][2 * h + 1] * au);
                } else {
                    const float ad = __ldg(alpha + e);
                    o0 = acc[0][j][2 * h] * ad;
                    o1 = acc[0][j][2 * h + 1] * ad;
                }
                *reinterpret_cast<__nv_bfloat162*>(out + row + col) = __floats2bfloat162_rn(o0, o1);
            }
        }
    }
}

// Up: NVFP4 token rows (row = pair / slots) times gate and up planes to SwiGLU bf16 [pairs][N].
extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_mma_up(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, int slots,
                    const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, const float* __restrict__ alpha,
                    int K, int N, int experts, const int* __restrict__ items, const int* __restrict__ counts,
                    const int* __restrict__ members, __nv_bfloat16* __restrict__ out) {
    mma_experts<2>(codes, xs, slots, w, ws, alpha, K, N, experts, items, counts, members, out);
}

// Down: NVFP4 pair rows times the down plane to bf16 [pairs][N].
extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_mma_down(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, int slots,
                      const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, const float* __restrict__ alpha,
                      int K, int N, int experts, const int* __restrict__ items, const int* __restrict__ counts,
                      const int* __restrict__ members, __nv_bfloat16* __restrict__ out) {
    mma_experts<1>(codes, xs, slots, w, ws, alpha, K, N, experts, items, counts, members, out);
}
