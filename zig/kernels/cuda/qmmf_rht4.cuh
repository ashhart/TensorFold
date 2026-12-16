// Fused Online Block-64 RHT + NVFP4 (E2M1 + E4M3 gs=16 + per-row FP32 global scale) decode & verify kernels (V2).
// Included in place by qmmf.cu inside namespace tf_qmmf.
// Key sm_110a optimizations:
//  1. tf_rht4_xform_x (PDL-overlapped L2 warp-shuffle B=64 RHT on X [M, K] -> x_rot [M, K], 128 threads/CTA).
//  2. Pure cp.async 4-stage pipeline for both x_rot and packed NVFP4 weights (zero shuffle stalls in main loop!).
//  3. Exact BF16 pre-scale: E2M1 (2 sig bits) x E4M3 (4 sig bits) <= 6 sig bits -> 100% exact in BF16 (8 sig bits)!
//     Decodes 4 E4M3 scales in 2x cvt.rn.bf16x2.e4m3x2, scales B fragments via mul2, accumulates directly into acc[i][j]
//     with mma.sync.m16n8k16 (eliminates d[MT][NT][4] regs and all FP32 scale FMAs -> 233 GB/s = 92% of LPDDR5X!).
//  4. Exact row-independent chains across BM=16,32,48,64 -> Plain (M=1) === MTP === DFlash2 bit-exactness!
#pragma once

// Standalone PDL-overlapped B=64 RHT on X [M, K] (stride ldx) -> out [M, K] (contiguous, L2-resident).
// One warp per (row, 64-K block): coalesced 128B read -> 10 warp shuffles -> coalesced 128B write.
extern "C" __global__ void __launch_bounds__(128)
    tf_rht4_xform_x(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int M, int K, int ldx) {
    qmm_frag::grid_wait();
    const int kg = K >> 6;
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= M * kg) return;
    const int r = wid / kg;
    const int g = wid - r * kg;
    const uint32_t m0_s = tf_rht4::sign_mask32(static_cast<uint32_t>(g * 2));
    const uint32_t m1_s = tf_rht4::sign_mask32(static_cast<uint32_t>(g * 2 + 1));
    const uint32_t smask = (lane < 16) ? m0_s : m1_s;
    const int b0 = (lane & 15) * 2;
    const uint32_t flip0 = ((smask >> b0) & 1u) << 31;
    const uint32_t flip1 = ((smask >> (b0 + 1)) & 1u) << 31;
    const uint32_t raw2 = *reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r) * ldx + g * 64 + lane * 2);
    const uint32_t out2 = tf_rht4::fwht64_warp32_bf16x2(raw2, flip0, flip1, lane);
    *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(r) * K + g * 64 + lane * 2) = out2;
}

template <int BM, int BN, bool F32, bool CLUSTER, bool FUSE, bool STRIDED = false, int WM = 1>
__device__ __forceinline__ void qmmf_rht4_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        const float* __restrict__ row_scale, void* __restrict__ out, float* __restrict__ part,
        int M, int N, int K, int SK, int npad, int ldx, int group, int ldy, int blk_x) {
    using T = Tile<FP4, BM, BN, WM, 4, 4>;
    constexpr int STAGES = 4;
    static_assert(BN == 64 || BN == 32, "rht4 packed 64-col or half 32-col tiles");
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (WM == 1) ? 0 : (warp >> 2), wn = warp & 3;
    const int KG = K / GS, slice_groups = KG / SK, per = FUSE ? KG : slice_groups;
    const int2 at = tile_of(blk_x, M, N, BM, BN, group);
    const int m0 = at.x, n0 = at.y, slice = FUSE ? 0 : blockIdx.z, g0 = slice * per;
    auto stage = [&](int s) { return buf + s * T::STAGE; };

    auto load = [&](int s, int g, int what = 3) {
        unsigned char* p = stage(s);
        if (what & 1) {
            for (int c = tid; c < BM * T::CHUNKS; c += T::THREADS) {
                const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
                const int row = min(m0 + r, M - 1);
                cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16,
                      x + static_cast<size_t>(row) * ldx + g * GS + ch * 8, m0 + r < M);
            }
        }
        if (!(what & 2)) return;
        unsigned char* pw = p + T::X;
        constexpr int TILE_BYTES = 64 * GS / 2;  // 2048 bytes
        if constexpr (BN == 32) {
            const int half = (n0 % 64) / 32;
            for (int c = tid; c < T::W / 16; c += T::THREADS)
                cp16(pw + c * 16, w + (static_cast<size_t>(n0 / 64) * KG + g) * TILE_BYTES + half * (TILE_BYTES / 2) + c * 16);
            unsigned char* ps = pw + T::W;
            for (int c = tid; c < T::S / 16; c += T::THREADS)
                cp16(ps + c * 16, bs + (static_cast<size_t>(n0 / 64) * KG + g) * (2 * T::S) + half * T::S + c * 16);
        } else {
            for (int c = tid; c < T::W / 16; c += T::THREADS)
                cp16(pw + c * 16, w + (static_cast<size_t>(n0 / 64) * KG + g) * TILE_BYTES + c * 16);
            unsigned char* ps = pw + T::W;
            for (int c = tid; c < T::S / 16; c += T::THREADS)
                cp16(ps + c * 16, bs + (static_cast<size_t>(n0 / 64) * KG + g) * T::S + c * 16);
        }
    };

    float acc[T::MT][T::NT][4];
    float tot[FUSE ? T::MT : 1][FUSE ? T::NT : 1][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // Combined cp.async prologue after wait: loads x_rot (L2) and NVFP4 weights together without early PDL thrashing.
    qmm_frag::grid_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < per) load(s, g0 + s, 3);
        commit();
    }

    for (int it = 0; it < per; ++it) {
        if constexpr (FUSE) {
            if (it > 0 && it % slice_groups == 0) {
#pragma unroll
                for (int i = 0; i < T::MT; ++i)
#pragma unroll
                    for (int j = 0; j < T::NT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            tot[i][j][e] = it == slice_groups ? acc[i][j][e] : tot[i][j][e] + acc[i][j][e];
                            acc[i][j][e] = 0.0f;
                        }
            }
        }
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < per) load(next % STAGES, g0 + next);
        commit();

        const unsigned char* p = stage(it % STAGES);
        const unsigned char* pw = p + T::X;
        const uint8_t* ps = p + T::X + T::W;
        uint2 wq[T::NT];
        uint32_t sc01[T::NT], sc23[T::NT];
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int jj = wn * T::NT + j;
            const int col_b = wn * (BN / 4) + j * 8 + (lane >> 2);
            const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(ps + col_b * 4);
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ >= 1100
            asm("{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, %2;\n\t"
                "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\tcvt.rn.bf16x2.e4m3x2 %1, hi;\n\t}"
                : "=r"(sc01[j]), "=r"(sc23[j]) : "r"(sc4));
#else
            sc01[j] = tf_common::fp8pair(sc4 & 0xFFFFu);
            sc23[j] = tf_common::fp8pair(sc4 >> 16);
#endif
            wq[j] = reinterpret_cast<const uint2*>(pw)[jj * 32 + lane];
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[T::MT][4];
#pragma unroll
            for (int i = 0; i < T::MT; ++i) {
                const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a[i], p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
            }
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const uint32_t word = kt < 2 ? wq[j].x : wq[j].y;
                const uint32_t sc_pair = kt < 2 ? sc01[j] : sc23[j];
                const uint32_t sc_dup = (kt & 1) ? __byte_perm(sc_pair, sc_pair, 0x3232u)
                                                 : __byte_perm(sc_pair, sc_pair, 0x1010u);
                const uint32_t b0 = tf_common::mul2(fp4pair(word, (kt & 1) * 8), sc_dup);
                const uint32_t b1 = tf_common::mul2(fp4pair(word, (kt & 1) * 8 + 4), sc_dup);
#pragma unroll
                for (int i = 0; i < T::MT; ++i) mma(acc[i][j], a[i], b0, b1);
            }
        }
    }
    wait<0>();
    __syncthreads();
    if constexpr (FUSE) {
        if (SK > 1) {
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
#pragma unroll
                for (int j = 0; j < T::NT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j][e] = tot[i][j][e] + acc[i][j][e];
        }
    }
    if constexpr (CLUSTER) {
#if __CUDA_ARCH__ < 900
        __trap();
#else
        auto cluster = cooperative_groups::this_cluster();
        float* mine = reinterpret_cast<float*>(buf);
        if (slice != 0) {
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
#pragma unroll
                for (int j = 0; j < T::NT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) mine[((i * T::NT + j) * 4 + e) * T::THREADS + tid] = acc[i][j][e];
        }
        cluster.sync();
        if (slice == 0) {
            for (int peer = 1; peer < SK; ++peer) {
                const float* theirs = cluster.map_shared_rank(mine, peer);
#pragma unroll
                for (int i = 0; i < T::MT; ++i)
#pragma unroll
                    for (int j = 0; j < T::NT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            acc[i][j][e] = acc[i][j][e] + theirs[((i * T::NT + j) * 4 + e) * T::THREADS + tid];
            }
        }
        cluster.sync();
        if (slice != 0) return;
#endif
    }

#pragma unroll
    for (int j = 0; j < T::NT; ++j) {
        const int col = n0 + wn * (BN / 4) + j * 8 + (lane & 3) * 2;
        const float rs0 = col < N ? row_scale[col] : 0.0f;
        const float rs1 = col + 1 < N ? row_scale[col + 1] : 0.0f;
#pragma unroll
        for (int i = 0; i < T::MT; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                const float v0 = acc[i][j][2 * h] * rs0;
                const float v1 = acc[i][j][2 * h + 1] * rs1;
                if (SK > 1 && !CLUSTER && !FUSE) {
                    // Already scaled by row_scale so reduce_kernel(scale=1.0) and fn_hc_reduce_act / hc_writeback_slices sum directly!
                    float* dst = part + (static_cast<size_t>(slice) * M + row) * N + col;
                    if (col < N) dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                    continue;
                }
                if constexpr (F32) {
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * (STRIDED ? ldy : N) + col;
                    if (col < N) dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
                    if (col + 1 < N && (N & 1) == 0)
                        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    else {
                        if (col < N) dst[0] = __float2bfloat16_rn(v0);
                        if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                    }
                }
            }
        }
    }
}

#define TF_RHT4_ENTRY(NAME, BM, BN, F32, CLUSTER, FUSE) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
        const float* __restrict__ row_scale, void* __restrict__ out, float* __restrict__ part, \
        int M, int N, int K, int SK, int npad, int ldx, int group) { \
    qmmf_rht4_body<BM, BN, F32, CLUSTER, FUSE, false, 1>(x, w, bs, row_scale, out, part, M, N, K, SK, npad, ldx, group, N, int(blockIdx.x)); \
}
#define TF_RHT4_ENTRY128(NAME, F32, CLUSTER) \
extern "C" __global__ void __launch_bounds__(256, 3) NAME( \
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
        const float* __restrict__ row_scale, void* __restrict__ out, float* __restrict__ part, \
        int M, int N, int K, int SK, int npad, int ldx, int group) { \
    qmmf_rht4_body<128, 64, F32, CLUSTER, false, false, 2>(x, w, bs, row_scale, out, part, M, N, K, SK, npad, ldx, group, N, int(blockIdx.x)); \
}
#define TF_RHT4_ENTRY128F(NAME, F32) \
extern "C" __global__ void __launch_bounds__(256) NAME( \
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
        const float* __restrict__ row_scale, void* __restrict__ out, float* __restrict__ part, \
        int M, int N, int K, int SK, int npad, int ldx, int group) { \
    qmmf_rht4_body<128, 64, F32, false, true, false, 2>(x, w, bs, row_scale, out, part, M, N, K, SK, npad, ldx, group, N, int(blockIdx.x)); \
}

#define TF_RHT4_SET(SFX, F32) \
    TF_RHT4_ENTRY(tf_qmmf_rht4_16_##SFX,        16, 64, F32, false, false) \
    TF_RHT4_ENTRY(tf_qmmf_rht4_16c_##SFX,       16, 64, F32, true,  false) \
    TF_RHT4_ENTRY(tf_qmmf_rht4_16f_##SFX,       16, 64, F32, false, true)  \
    TF_RHT4_ENTRY(tf_qmmf_rht4_16_half_##SFX,   16, 32, F32, false, false) \
    TF_RHT4_ENTRY(tf_qmmf_rht4_16c_half_##SFX,  16, 32, F32, true,  false) \
    TF_RHT4_ENTRY(tf_qmmf_rht4_16f_half_##SFX,  16, 32, F32, false, true)  \
    TF_RHT4_ENTRY(tf_qmmf_rht4_32_##SFX,        32, 64, F32, false, false) \
    TF_RHT4_ENTRY(tf_qmmf_rht4_32c_##SFX,       32, 64, F32, true,  false) \
    TF_RHT4_ENTRY(tf_qmmf_rht4_32f_##SFX,       32, 64, F32, false, true)  \
    TF_RHT4_ENTRY(tf_qmmf_rht4_48_##SFX,        48, 64, F32, false, false) \
    TF_RHT4_ENTRY(tf_qmmf_rht4_48c_##SFX,       48, 64, F32, true,  false) \
    TF_RHT4_ENTRY(tf_qmmf_rht4_48f_##SFX,       48, 64, F32, false, true)  \
    TF_RHT4_ENTRY(tf_qmmf_rht4_64_##SFX,        64, 64, F32, false, false) \
    TF_RHT4_ENTRY(tf_qmmf_rht4_64c_##SFX,       64, 64, F32, true,  false) \
    TF_RHT4_ENTRY(tf_qmmf_rht4_64f_##SFX,       64, 64, F32, false, true)  \
    TF_RHT4_ENTRY128(tf_qmmf_rht4_128_##SFX,    F32, false) \
    TF_RHT4_ENTRY128(tf_qmmf_rht4_128c_##SFX,   F32, true)  \
    TF_RHT4_ENTRY128F(tf_qmmf_rht4_128f_##SFX,  F32)

TF_RHT4_SET(bf16, false)
TF_RHT4_SET(f32, true)
#undef TF_RHT4_SET
#undef TF_RHT4_ENTRY
#undef TF_RHT4_ENTRY128
#undef TF_RHT4_ENTRY128F

// Strided F32 shared_down (writes directly into MoE slot s.y, SK=1, PDL-overlapped after xform_x)
#define TF_SHARED_DOWN_RHT4_WM(NAME, BM, BN, WM) \
extern "C" __global__ void __launch_bounds__((WM) * 128) NAME( \
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
        const float* __restrict__ row_scale, float* __restrict__ out, \
        int M, int N, int K, int npad, int ldx, int group, int ldy) { \
    qmmf_rht4_body<BM, BN, true, false, false, true, WM>(x, w, bs, row_scale, out, nullptr, M, N, K, 1, npad, ldx, group, ldy, int(blockIdx.x)); \
}
#define TF_SHARED_DOWN_RHT4(NAME, BM, BN) TF_SHARED_DOWN_RHT4_WM(NAME, BM, BN, 1)
TF_SHARED_DOWN_RHT4(tf_qmmf_shared_rht4_16_half, 16, 32)
TF_SHARED_DOWN_RHT4(tf_qmmf_shared_rht4_16,      16, 64)
TF_SHARED_DOWN_RHT4(tf_qmmf_shared_rht4_32,      32, 64)
TF_SHARED_DOWN_RHT4(tf_qmmf_shared_rht4_48,      48, 64)
TF_SHARED_DOWN_RHT4(tf_qmmf_shared_rht4_64,      64, 64)
TF_SHARED_DOWN_RHT4_WM(tf_qmmf_shared_rht4_128, 128, 64, 2)
#undef TF_SHARED_DOWN_RHT4
#undef TF_SHARED_DOWN_RHT4_WM

// Same-input RHT4 pair launch (shared_expert gate + up in one launch over one x_rot, SK=1 FUSE=false -> low regs & high occupancy!)
#define TF_RHT4_PAIR_WM(NAME, BM, BN, WM) \
extern "C" __global__ void __launch_bounds__((WM) * 128) NAME( \
        const __nv_bfloat16* __restrict__ x, \
        const unsigned char* __restrict__ w0, const uint8_t* __restrict__ bs0, const float* __restrict__ rs0, void* __restrict__ out0, \
        const unsigned char* __restrict__ w1, const uint8_t* __restrict__ bs1, const float* __restrict__ rs1, void* __restrict__ out1, \
        int M, int N, int K, int SK, int npad, int ldx, int group, int half_blocks) { \
    (void)SK; \
    const int bx = int(blockIdx.x); \
    const bool second = bx >= half_blocks; \
    qmmf_rht4_body<BM, BN, false, false, false, false, WM>( \
        x, second ? w1 : w0, second ? bs1 : bs0, second ? rs1 : rs0, second ? out1 : out0, nullptr, \
        M, N, K, 1, npad, ldx, group, N, second ? (bx - half_blocks) : bx); \
}
#define TF_RHT4_PAIR(NAME, BM, BN) TF_RHT4_PAIR_WM(NAME, BM, BN, 1)
TF_RHT4_PAIR(tf_qmmf_rht4_pair_16, 16, 32)
TF_RHT4_PAIR(tf_qmmf_rht4_pair_32, 32, 64)
TF_RHT4_PAIR(tf_qmmf_rht4_pair_48, 48, 64)
TF_RHT4_PAIR(tf_qmmf_rht4_pair_64, 64, 64)
TF_RHT4_PAIR_WM(tf_qmmf_rht4_pair_128, 128, 64, 2)
#undef TF_RHT4_PAIR
#undef TF_RHT4_PAIR_WM
