// EXL3 M-tiled dense, multi-matrix grouped, and shared gate/up projections on HIP (gfx12 256T FP16 WMMA).

#include "exl3/exl3_dense_body.hpp"

namespace {

using namespace tf::exl3;

struct Exl3RotGroupArgs {
    const void* x;
    int x_kind;
    const __half* suh[kMaxGroup];
    __half* xh[kMaxGroup];
    int count;
    int M;
    int K;
    int m0;
};

struct Exl3DenseMat {
    const __half* xh;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* y;
    int y_kind;
    int N;
};

struct Exl3DenseArgs {
    Exl3DenseMat mat;
    int M;
    int K;
    int m0;
    int m_count;
    int nb0;
};

struct Exl3DenseGroupArgs {
    Exl3DenseMat mats[kMaxGroup];
    int count;
    int M;
    int K;
    int m0;
    int m_count;
    int nb0;
};

struct Exl3DenseGateUpArgs {
    const __half* xg;
    const __half* xu;  // nullptr shares xg
    const uint32_t* tg;
    const uint32_t* tu;
    long long stride_k;
    long long stride_nb;
    const __half* svh_g;
    const __half* svh_u;
    const __half* suh_d;
    __half* xd;
    int M;
    int K;
    int N;
    float limit;
    int act_mode;
    int m0;
    int m_count;
    int nb0;
};

template <int K2>
__device__ __forceinline__ void dense_tile(const Exl3DenseMat& mat, int block_row0, int rows_end, int nb, int K) {
    dense_tile_f16_core<K2>(mat.xh, mat.T, mat.stride_k, mat.stride_nb, mat.svh, block_row0, rows_end, nb, K,
                            [&](long long g_row, int col_base, const float (&o4)[4], int) {
                                store4_out(mat.y, mat.y_kind, g_row * mat.N + col_base, o4);
                            });
}

// Fused dense gate + up + SwiGLU + down rot_in (256 threads: 4 gate waves + 4 up waves, BM=128, BN=128).
template <int K2>
__device__ __forceinline__ void dense_gateup_body(const Exl3DenseGateUpArgs& a) {
    constexpr int TW = 4 * K2;
    constexpr int kMatWWords = 8 * TW;
    constexpr int kWWords = 2 * kMatWWords;
    constexpr int kWVec4 = kWWords / 4;

    int bx, by;
    band_tile(bx, by);
    const int nb = a.nb0 + bx;
    const int block_row0 = a.m0 + by * kGuBM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int block_cnt = min(kGuBM, rows_end - block_row0);
    if (block_cnt <= 0 || nb * 128 >= a.N) return;

    union StageMem {
        struct {
            _Float16 xs[2][2][kGuPassBM * kDenLDA];
            uint32_t ws[2][kWWords];
        } k;
        float epi[2][kDenEpiRows][kDenLDE];
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;
    const int wave = tf::subwave_id(tid);
    const int lane = tid & 31;
    const int mat = wave >> 2;
    const int wn = wave & 3;
    const bool shared_x = (a.xu == nullptr);
    const int xmat = shared_x ? 0 : mat;

    const uint32_t* tg = uniform_ptr(a.tg + nb * a.stride_nb);
    const uint32_t* tu = uniform_ptr(a.tu + nb * a.stride_nb);
    const int col_base = nb * 128 + 4 * lane;
    const int h = lane >> 4, c = lane & 15;
    const bool w_ok = tid < kWVec4;
    const int wm_t = tid / (2 * TW);
    const int woff_t = (tid - wm_t * 2 * TW) * 4;
    const uint32_t* w_base = wm_t ? tu : tg;
    const int steps = a.K / kDenBK;
    const CompactWin<K2> win(lane);

    constexpr int kGuPasses = (kGuBM + kGuPassBM - 1) / kGuPassBM;
    for (int pass = 0; pass < kGuPasses; ++pass) {
        const int p0 = pass * kGuPassBM;
        if (p0 >= block_cnt) break;
        if (pass > 0) lds_barrier();
        const int row0 = block_row0 + p0;
        const int cnt = min(kGuPassBM, block_cnt - p0);
        const int m_tiles = (cnt + 15) >> 4;
        const _Float16* xg_ptr = reinterpret_cast<const _Float16*>(a.xg) + static_cast<long long>(row0) * a.K;
        const _Float16* xu_ptr =
            shared_x ? xg_ptr : (reinterpret_cast<const _Float16*>(a.xu) + static_cast<long long>(row0) * a.K);

        const int xr = tid >> 1, xc = tid & 1;
        const bool x_ok = (xr < cnt);
        const u32x4* xg_src = reinterpret_cast<const u32x4*>(xg_ptr + static_cast<long long>(x_ok ? xr : 0) * a.K) + xc;
        const u32x4* xu_src = reinterpret_cast<const u32x4*>(xu_ptr + static_cast<long long>(x_ok ? xr : 0) * a.K) + xc;

        u32x4 rxg = u32x4{0, 0, 0, 0}, rxu = u32x4{0, 0, 0, 0}, rw = u32x4{0, 0, 0, 0};

        auto fetch = [&](int s) {
            const u32x4 zero = u32x4{0, 0, 0, 0};
            if (kGuPassBM == 128 || tid < kGuPassBM * 2) {
                rxg = x_ok ? *gl(xg_src + s * 2) : zero;
                if (!shared_x) rxu = x_ok ? *gl(xu_src + s * 2) : zero;
            }
            if (w_ok) {
                const u32x4* wp = reinterpret_cast<const u32x4*>(w_base + static_cast<long long>(s) * a.stride_k + woff_t);
                rw = *gl(wp);
            }
        };

        auto stash = [&](int buf) {
            if (kGuPassBM == 128 || tid < kGuPassBM * 2) {
                *reinterpret_cast<u32x4*>(sm.k.xs[buf][0] + xr * kDenLDA + xc * 8) = rxg;
                if (!shared_x) *reinterpret_cast<u32x4*>(sm.k.xs[buf][1] + xr * kDenLDA + xc * 8) = rxu;
            }
            if (w_ok) *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
        };

        f32x8 acc[kGuMT][2];
#pragma unroll
        for (int i = 0; i < kGuMT; ++i) {
            acc[i][0] = f32x8{};
            acc[i][1] = f32x8{};
        }

        fetch(0);
        stash(0);
        lds_barrier();

        for (int s = 0; s < steps; ++s) {
            const int buf = s & 1;
#if TF_DEVICE_WMMA_GFX12
            if (s + 1 < steps) fetch(s + 1);
            const _Float16* xs = sm.k.xs[buf][xmat];
            const uint32_t* wt = sm.k.ws[buf] + mat * kMatWWords + wn * 2 * TW;
            mma_step_gfx12<K2, kDenLDA, kGuMT>(xs, 0, wt, win, acc, lane);
#else
            const _Float16* xs = sm.k.xs[buf][xmat];
            const uint32_t* wt = sm.k.ws[buf] + mat * kMatWWords + wn * 2 * TW;
            const f16x8 b0 = decode_tile_b<K2>(wt, win);
            const f16x8 b1 = decode_tile_b<K2>(wt + TW, win);
#pragma unroll
            for (int i = 0; i < kGuMT; ++i) {
                if (i < m_tiles) mma_pair_16x16x16<kDenLDA>(xs, 16 * i, 0, b0, b1, acc[i][0], acc[i][1], lane);
            }
            if (s + 1 < steps) fetch(s + 1);
#endif
            if (s + 1 < steps) stash(buf ^ 1);
            lds_barrier();
        }

        float sg[4], su[4], sd[4];
        load4_f16(a.svh_g, col_base, sg);
        load4_f16(a.svh_u, col_base, su);
        load4_f16(a.suh_d, col_base, sd);

#pragma unroll
        for (int i = 0; i < kGuMT; ++i) {
            if (16 * i >= cnt) break;
            if (i > 0) lds_barrier();
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = wn * 32 + j * 16 + c;
#pragma unroll
                for (int r = 0; r < 8; ++r) sm.epi[mat][8 * h + r][col] = acc[i][j][r];
            }
            lds_barrier();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int rloc = wave + 8 * p;
                const int row = 16 * i + rloc;
                if (row < cnt) {
                    const f32x4 g4 = *reinterpret_cast<const f32x4*>(&sm.epi[0][rloc][4 * lane]);
                    const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.epi[1][rloc][4 * lane]);
                    float gv[4] = {g4[0], g4[1], g4[2], g4[3]};
                    float uv[4] = {u4[0], u4[1], u4[2], u4[3]};
                    fwht128(gv, lane);
                    fwht128(uv, lane);
                    float v[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float act = swiglu_act(gv[j] * kHadScale * sg[j], uv[j] * kHadScale * su[j], a.limit, a.act_mode);
                        v[j] = act * sd[j];
                    }
                    fwht128(v, lane);
                    float out4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
                    store4_f16(a.xd, static_cast<long long>(row0 + row) * a.N + col_base, out4);
                }
            }
        }
    }
}

}  // namespace

// Vectorized input rotation of x once against up to 4 suh vectors in one launch.
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_rot_in_group(const Exl3RotGroupArgs a) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int row = a.m0 + static_cast<int>(blockIdx.y);
    if (blk * 128 >= a.K || row >= a.M) return;
    const long long k = blk * 128 + 4 * lane;
    const long long at = static_cast<long long>(row) * a.K + k;
    float xv[4];
    load4(a.x, a.x_kind, at, xv);
#pragma unroll
    for (int m = 0; m < kMaxGroup; ++m) {
        if (m >= a.count) break;
        float sv[4];
        load4_f16(a.suh[m], k, sv);
        float v[4] = {xv[0] * sv[0], xv[1] * sv[1], xv[2] * sv[2], xv[3] * sv[3]};
        fwht128(v, lane);
        float o4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
        store4_f16(a.xh[m], at, o4);
    }
}

#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_DEN_LB __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#define TF_EXL3_GU_LB __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define TF_EXL3_DEN_LB __launch_bounds__(256)
#define TF_EXL3_GU_LB __launch_bounds__(256)
#endif

#define TF_EXL3_DENSE_KERNELS(K2_)                                                                                     \
    extern "C" __global__ void TF_EXL3_DEN_LB tf_exl3_dense_k##K2_(const Exl3DenseArgs a) {                            \
        int bx, by;                                                                                                    \
        band_tile(bx, by);                                                                                             \
        const int nb = a.nb0 + bx;                                                                                     \
        if (nb * 128 >= a.mat.N) return;                                                                               \
        dense_tile<K2_>(a.mat, a.m0 + by * kDenBM, min(a.M, a.m0 + a.m_count), nb, a.K);                               \
    }                                                                                                                  \
    extern "C" __global__ void TF_EXL3_DEN_LB tf_exl3_dense_group_k##K2_(const Exl3DenseGroupArgs a) {                 \
        int bx, by;                                                                                                    \
        band_tile(bx, by);                                                                                             \
        int nb = a.nb0 + bx;                                                                                           \
        int sel = -1;                                                                                                  \
        for (int m = 0; m < kMaxGroup; ++m) {                                                                          \
            if (m >= a.count) break;                                                                                   \
            const int blocks = a.mats[m].N >> 7;                                                                       \
            if (sel < 0 && nb < blocks) sel = m;                                                                       \
            else if (sel < 0) nb -= blocks;                                                                            \
        }                                                                                                              \
        if (sel < 0) return;                                                                                           \
        Exl3DenseMat chosen = a.mats[0];                                                                               \
        if (sel == 1) chosen = a.mats[1];                                                                              \
        else if (sel == 2) chosen = a.mats[2];                                                                         \
        else if (sel == 3) chosen = a.mats[3];                                                                         \
        dense_tile<K2_>(chosen, a.m0 + by * kDenBM, min(a.M, a.m0 + a.m_count), nb, a.K);                              \
    }                                                                                                                  \
    extern "C" __global__ void TF_EXL3_GU_LB tf_exl3_dense_gateup_k##K2_(const Exl3DenseGateUpArgs a) {                \
        dense_gateup_body<K2_>(a);                                                                                     \
    }

TF_EXL3_DENSE_KERNELS(4)
TF_EXL3_DENSE_KERNELS(6)
TF_EXL3_DENSE_KERNELS(8)
TF_EXL3_DENSE_KERNELS(10)
TF_EXL3_DENSE_KERNELS(12)
TF_EXL3_DENSE_KERNELS(16)
#undef TF_EXL3_DENSE_KERNELS
