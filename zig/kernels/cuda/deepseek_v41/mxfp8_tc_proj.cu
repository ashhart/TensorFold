// Blackwell sm_100a/sm_120a/sm_121a native MXFP8 (E4M3) + UE8M0 block-scaled tensor-core projections for DeepSeek-V4.1.
#include <cuda_bf16.h>
#include <stdint.h>

namespace mxfp8_tc {

constexpr int kBlockK = 32;
constexpr int kMmaM = 16;
constexpr int kMmaN = 8;

struct Lane {
    int g;
    int t;
};

__device__ __forceinline__ Lane lane_of(int lane) { return {lane >> 2, lane & 3}; }

__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// Blackwell block-scaled m16n8k32 E4M3 x E4M3 MMA with UE8M0 scales (1 scale per 32 K-elements, zero BF16 expansion).
__device__ __forceinline__ void mma_m16n8k32_e4m3_ue8m0(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                                        uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, %12}, %13, {%14, %15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z),
          "h"(z));
#else
    __trap();
#endif
}

__device__ __forceinline__ int2 slice_range(int k_groups, int slice, int split_k) {
    return make_int2((int)((long long)slice * k_groups / split_k), (int)((long long)(slice + 1) * k_groups / split_k));
}

// Fixed binary-tree merge over s in {2, 4, 8} FP32 split-K partials so output bits are independent of batch row count.
__device__ __forceinline__ float tree_combine(const float* part, long long mn, long long idx, int s) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = i < s ? part[(long long)i * mn + idx] : 0.0f;
    if (s == 8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = v[2 * i] + v[2 * i + 1];
    }
    if (s >= 4) {
#pragma unroll
        for (int i = 0; i < 2; ++i) v[i] = v[2 * i] + v[2 * i + 1];
    }
    return v[0] + v[1];
}

}  // namespace mxfp8_tc

// ABI-pinned projection launch descriptor mirroring mxfp8_tc.zig:ProjParams (96 bytes).
struct Mxfp8TcProj {
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const uint8_t* w_codes;
    const uint8_t* w_scales;
    void* out;
    float* part;
    int64_t out_ld;
    int64_t expert_stride_w;
    int64_t expert_stride_s;
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t split_k;
    int32_t expert_id;
    int32_t out_f32;
};

// ABI-pinned split-K reduction descriptor mirroring mxfp8_tc.zig:CombineParams (40 bytes).
struct Mxfp8TcCombine {
    const float* part;
    void* out;
    int64_t out_ld;
    int32_t m;
    int32_t n;
    int32_t split_k;
    int32_t out_f32;
};

template <int TILE_M, int TILE_N, int WARPS>
__device__ void run_mxfp8_tc_tiles(Mxfp8TcProj p) {
    const int warp = threadIdx.x >> 5;
    const mxfp8_tc::Lane l = mxfp8_tc::lane_of(threadIdx.x & 31);
    const int k_groups = p.k / mxfp8_tc::kBlockK;
    const int tiles_m = (p.m + TILE_M - 1) / TILE_M;
    const int tiles_n = (p.n + TILE_N - 1) / TILE_N;
    const int tiles_mn = tiles_m * tiles_n;
    const int total = tiles_mn * p.split_k;

    const uint8_t* w_base = p.w_codes + (int64_t)p.expert_id * p.expert_stride_w;
    const uint8_t* ws_base = p.w_scales + (int64_t)p.expert_id * p.expert_stride_s;

    for (int tile_id = blockIdx.x; tile_id < total; tile_id += gridDim.x) {
        const int slice = tile_id / tiles_mn;
        const int mn_id = tile_id % tiles_mn;
        const int tm = (mn_id / tiles_n) * TILE_M;
        const int tn = (mn_id % tiles_n) * TILE_N;
        const int2 kg_span = mxfp8_tc::slice_range(k_groups, slice, p.split_k);

        constexpr int kSubM = TILE_M / mxfp8_tc::kMmaM;
        constexpr int kSubN = TILE_N / mxfp8_tc::kMmaN;
        for (int w_idx = warp; w_idx < kSubM * kSubN; w_idx += WARPS) {
            const int rm = w_idx / kSubN;
            const int rn = w_idx % kSubN;
            const int row0 = tm + rm * mxfp8_tc::kMmaM;
            const int col0 = tn + rn * mxfp8_tc::kMmaN;
            if (row0 >= p.m || col0 >= p.n) continue;

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int kg = kg_span.x; kg < kg_span.y; ++kg) {
                const int kb = kg * mxfp8_tc::kBlockK;
                const int r_lo = row0 + l.g;
                const int r_hi = r_lo + 8;
                uint32_t a[4] = {0u, 0u, 0u, 0u};
                if (r_lo < p.m) {
                    const uint8_t* ap = p.a_codes + (int64_t)r_lo * p.k + kb + 4 * l.t;
                    a[0] = mxfp8_tc::ld32(ap);
                    a[2] = mxfp8_tc::ld32(ap + 16);
                }
                if (r_hi < p.m) {
                    const uint8_t* ap = p.a_codes + (int64_t)r_hi * p.k + kb + 4 * l.t;
                    a[1] = mxfp8_tc::ld32(ap);
                    a[3] = mxfp8_tc::ld32(ap + 16);
                }
                const int c_col = col0 + l.g;
                uint32_t b[2] = {0u, 0u};
                if (c_col < p.n) {
                    const uint8_t* wp = w_base + (int64_t)c_col * p.k + kb + 4 * l.t;
                    b[0] = mxfp8_tc::ld32(wp);
                    b[1] = mxfp8_tc::ld32(wp + 16);
                }
                const int sa_row = row0 + l.g + ((l.t & 1) << 3);
                const uint32_t sa = sa_row < p.m ? (uint32_t)p.a_scales[(int64_t)sa_row * k_groups + kg] : 127u;
                const uint32_t sb = c_col < p.n ? (uint32_t)ws_base[(int64_t)c_col * k_groups + kg] : 127u;
                mxfp8_tc::mma_m16n8k32_e4m3_ue8m0(acc, a, b, sa, sb);
            }

#pragma unroll
            for (int c = 0; c < 4; c += 2) {
                const int row = row0 + l.g + 8 * (c >> 1);
                const int col = col0 + l.t * 2;
                if (row >= p.m || col >= p.n) continue;
                const float v0 = acc[c];
                const float v1 = acc[c + 1];
                if (p.split_k > 1) {
                    const int64_t off = ((int64_t)slice * p.m + row) * p.n + col;
                    *reinterpret_cast<float2*>(p.part + off) = make_float2(v0, v1);
                } else if (p.out_f32) {
                    float* o = static_cast<float*>(p.out) + (int64_t)row * p.out_ld + col;
                    o[0] = v0;
                    o[1] = v1;
                } else {
                    __nv_bfloat16* o = static_cast<__nv_bfloat16*>(p.out) + (int64_t)row * p.out_ld + col;
                    o[0] = __float2bfloat16_rn(v0);
                    o[1] = __float2bfloat16_rn(v1);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(64) tf_dsv41_mxfp8_tc_decode(Mxfp8TcProj p) {
    run_mxfp8_tc_tiles<16, 64, 2>(p);
}

extern "C" __global__ void __launch_bounds__(128) tf_dsv41_mxfp8_tc_mid(Mxfp8TcProj p) {
    run_mxfp8_tc_tiles<64, 64, 4>(p);
}

extern "C" __global__ void __launch_bounds__(256) tf_dsv41_mxfp8_tc_prompt(Mxfp8TcProj p) {
    run_mxfp8_tc_tiles<128, 128, 8>(p);
}

extern "C" __global__ void __launch_bounds__(128) tf_dsv41_mxfp8_tc_expert_proj(Mxfp8TcProj p) {
    run_mxfp8_tc_tiles<16, 64, 4>(p);
}

extern "C" __global__ void __launch_bounds__(256) tf_dsv41_mxfp8_tc_combine(Mxfp8TcCombine p) {
    const int64_t mn = (int64_t)p.m * p.n;
    for (int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x; i < mn; i += (int64_t)gridDim.x * 256) {
        const float r = mxfp8_tc::tree_combine(p.part, mn, i, p.split_k);
        const int64_t row = i / p.n;
        const int64_t col = i % p.n;
        const int64_t at = row * p.out_ld + col;
        if (p.out_f32) {
            static_cast<float*>(p.out)[at] = r;
        } else {
            static_cast<__nv_bfloat16*>(p.out)[at] = __float2bfloat16_rn(r);
        }
    }
}
