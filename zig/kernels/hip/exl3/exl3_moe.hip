// EXL3 grouped MoE on HIP (gfx12 TM=8 FP16 WMMA, 0-spill fdot2 fallback): route, rot_in, gate/up, down, combine.

#include "exl3/exl3_common.hpp"

namespace {

using namespace tf::exl3;

constexpr int kMoeTile = 128;  // max rows per routed item (eliminates Poisson(64) tail splits at M=2048)
#if TF_DEVICE_WMMA_GFX12
constexpr int kPassBM = 128;   // gfx12: 1 pass of 128 rows (TM=8, TN=2 -> 8:1 WMMA-to-decode ratio!)
constexpr int kPassMT = 8;
#else
constexpr int kPassBM = 64;    // non-gfx12: 2 passes of 64 rows (TM=4, TN=2 -> guaranteed 0-spill)
constexpr int kPassMT = 4;
#endif
constexpr int kMoeBK = 16;
constexpr int kMoeLDA = kMoeBK + 8;  // 24 halves = 48 bytes: bank-conflict-free 16-byte LDS loads
constexpr int kMoeEpiRows = 16;      // 16 rows per epilogue pass (2 rows per wave across 8 waves)
constexpr int kMoeGuLDE = 128 + 4;
constexpr int kMoeDnLDE = 256 + 4;

struct Exl3MoeGateUpArgs {
    const __half* xg;          // [pairs, K] FP16 sorted by members
    const __half* xu;          // [pairs, K] FP16 sorted, or nullptr to share xg
    const uint32_t* tg_base;   // stacked [E, ...] gate trellis words (when tg_ptrs == nullptr)
    const uint32_t* tu_base;   // stacked [E, ...] up trellis words (when tu_ptrs == nullptr)
    const uint64_t* tg_ptrs;   // [E] per-expert gate trellis device pointers, or nullptr
    const uint64_t* tu_ptrs;   // [E] per-expert up trellis device pointers, or nullptr
    long long stride_e;        // 32-bit words per expert (when *_ptrs == nullptr)
    long long stride_k;        // 32-bit words per k16 step
    long long stride_nb;       // 32-bit words per 128-col block
    const int* items;          // [n_items, 3]: (expert, first, count <= 128)
    const int* item_count;     // [1]: active item count
    const __half* svh_g;       // [E, N] FP16
    const __half* svh_u;       // [E, N] FP16
    const __half* suh_d;       // [E, N] FP16
    __half* xd;                // [pairs, N] FP16 sorted output (input to down)
    int K;
    int N;
    float limit;
    int act_mode;              // 0: bf16 SwiGLU, 1: fp32 SwiGLU, 2: fp32 then bf16-rounded act
    int item_start;            // first item for sub-1ms launch slicing
};

struct Exl3MoeDownArgs {
    const __half* xd;          // [pairs, K] FP16 sorted
    const uint32_t* td_base;   // stacked [E, ...] down trellis words (when td_ptrs == nullptr)
    const uint64_t* td_ptrs;   // [E] per-expert down trellis device pointers, or nullptr
    long long stride_e;        // 32-bit words per expert
    long long stride_k;        // 32-bit words per k16 step
    long long stride_nb;       // 32-bit words per 128-col block
    const int* items;          // [n_items, 3]: (expert, first, count <= 128)
    const int* item_count;     // [1]: active item count
    const int* members;        // [pairs]: sorted pair indices (row * slots + slot)
    const __half* svh_d;       // [E, D] FP16
    void* y;                   // [pairs, D] scatter output, or [M, D] fp32 fused-combine output when wts != nullptr
    const float* wts;          // [pairs] routing weights for fused atomicAdd combine, or nullptr for exact scatter
    int y_kind;
    int K;
    int D;
    int x_div;                 // top_k (used when wts != nullptr to map pair -> token)
    int item_start;            // first item for sub-1ms launch slicing
};

template <int K2>
__device__ __forceinline__ void moe_gateup_body(const Exl3MoeGateUpArgs& a) {
    constexpr int TW = 4 * K2;
    constexpr int kWWords = 2 * 8 * TW;   // 2 mats x 1 k16 x 8 n16 x TW words
    constexpr int kWVec4 = kWWords / 4;   // 16 * K2 <= 256 u32x4 chunks (at most 1 global_load_b128/thread!)

    const int nb = blockIdx.x;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int item_first = uniform_i32(a.items[3 * item + 1]);
    const int item_cnt = uniform_i32(a.items[3 * item + 2]);
    if (item_cnt <= 0) return;

    union StageMem {
        struct { _Float16 xs[2][2][kPassBM * kMoeLDA]; uint32_t ws[2][kWWords]; } k;
        float epi[2][kMoeEpiRows][kMoeGuLDE];
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;
    const int wave = tf::subwave_id(tid);
    const int lane = tid & 31;
    const int mat = wave >> 2;
    const int wn = wave & 3;
    const bool shared_x = (a.xu == nullptr);
    const int xmat = shared_x ? 0 : mat;

    const uint32_t* tg = uniform_ptr((a.tg_ptrs ? reinterpret_cast<const uint32_t*>(a.tg_ptrs[e])
                                                : a.tg_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    const uint32_t* tu = uniform_ptr((a.tu_ptrs ? reinterpret_cast<const uint32_t*>(a.tu_ptrs[e])
                                                : a.tu_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);

    const int col_base = nb * 128 + 4 * lane;
    const int h = lane >> 4, c = lane & 15;

    const bool w_ok = tid < kWVec4;
    const int wm_t = tid / (2 * TW);  // 0: gate, 1: up (each matrix has 8*TW/4 = 2*TW u32x4s)
    const int woff_t = (tid - wm_t * (2 * TW)) * 4;
    const uint32_t* w_base = wm_t ? tu : tg;
    const int steps = a.K / kMoeBK;
    const CompactWin<K2> win(lane);

    constexpr int kMoePasses = (kMoeTile + kPassBM - 1) / kPassBM;
    const int clamped_cnt = min(kMoeTile, item_cnt);
    for (int pass = 0; pass < kMoePasses; ++pass) {
        const int p0 = pass * kPassBM;
        if (p0 >= clamped_cnt) break;
        if (pass > 0) lds_barrier();
        const int first = item_first + p0;
        const int cnt = min(kPassBM, clamped_cnt - p0);
        const int m_tiles = (cnt + 15) >> 4;
        const _Float16* xg_ptr = reinterpret_cast<const _Float16*>(a.xg) + static_cast<long long>(first) * a.K;
        const _Float16* xu_ptr = shared_x ? xg_ptr : (reinterpret_cast<const _Float16*>(a.xu) + static_cast<long long>(first) * a.K);

        // kPassBM rows x 2 u32x4 chunks per row: 256 chunks on gfx12 (1/thread), 128 off gfx12 (tid < 128).
        const int xr = tid >> 1, xc = tid & 1;
        const bool x_ok = (xr < cnt);
        const u32x4* xg_src = reinterpret_cast<const u32x4*>(xg_ptr + static_cast<long long>(x_ok ? xr : 0) * a.K) + xc;
        const u32x4* xu_src = reinterpret_cast<const u32x4*>(xu_ptr + static_cast<long long>(x_ok ? xr : 0) * a.K) + xc;
        u32x4 rxg = u32x4{0, 0, 0, 0}, rxu = u32x4{0, 0, 0, 0}, rw = u32x4{0, 0, 0, 0};

        auto fetch = [&](int s) {
            const u32x4 zero = u32x4{0, 0, 0, 0};
            if (kPassBM == 128 || tid < kPassBM * 2) {
                rxg = x_ok ? *gl(xg_src + s * 2) : zero;
                if (!shared_x) rxu = x_ok ? *gl(xu_src + s * 2) : zero;
            }
            if (w_ok) {
                const u32x4* wp = reinterpret_cast<const u32x4*>(w_base + static_cast<long long>(s) * a.stride_k + woff_t);
                rw = __builtin_nontemporal_load(gl(wp));
            }
        };

        auto stash = [&](int buf) {
            if (kPassBM == 128 || tid < kPassBM * 2) {
                *reinterpret_cast<u32x4*>(sm.k.xs[buf][0] + xr * kMoeLDA + xc * 8) = rxg;
                if (!shared_x) *reinterpret_cast<u32x4*>(sm.k.xs[buf][1] + xr * kMoeLDA + xc * 8) = rxu;
            }
            if (w_ok) *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
        };

        f32x8 acc[kPassMT][2];
#pragma unroll
        for (int i = 0; i < kPassMT; ++i) { acc[i][0] = f32x8{}; acc[i][1] = f32x8{}; }

        fetch(0);
        stash(0);
        lds_barrier();

        for (int s = 0; s < steps; ++s) {
            const int buf = s & 1;
#if TF_DEVICE_WMMA_GFX12
            if (s + 1 < steps) fetch(s + 1);
            const _Float16* xs = sm.k.xs[buf][xmat];
            const uint32_t* wt = sm.k.ws[buf] + mat * (8 * TW) + wn * 2 * TW;
            mma_moe_gfx12<K2, kMoeLDA>(xs, 0, wt, win, acc, lane, m_tiles);
#else
            const _Float16* xs = sm.k.xs[buf][xmat];
            const uint32_t* wt = sm.k.ws[buf] + mat * (8 * TW) + wn * 2 * TW;
            const f16x8 b0 = decode_tile_b<K2>(wt, win);
            const f16x8 b1 = decode_tile_b<K2>(wt + TW, win);
#pragma unroll
            for (int i = 0; i < kPassMT; ++i) {
                if (i < m_tiles) mma_pair_16x16x16<kMoeLDA>(xs, 16 * i, 0, b0, b1, acc[i][0], acc[i][1], lane);
            }
            if (s + 1 < steps) fetch(s + 1);
#endif
            if (s + 1 < steps) stash(buf ^ 1);
            lds_barrier();
        }

        float sg[4], su[4], sd[4];
        load4_f16(a.svh_g, static_cast<long long>(e) * a.N + col_base, sg);
        load4_f16(a.svh_u, static_cast<long long>(e) * a.N + col_base, su);
        load4_f16(a.suh_d, static_cast<long long>(e) * a.N + col_base, sd);
#pragma unroll
        for (int i = 0; i < kPassMT; ++i) {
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
                    store4_f16(a.xd, static_cast<long long>(first + row) * a.N + col_base, out4);
                }
            }
        }
    }
}

template <int K2>
__device__ __forceinline__ void moe_down_body(const Exl3MoeDownArgs& a) {
    constexpr int TW = 4 * K2;
    constexpr int kDnKSteps = (TF_DEVICE_WMMA_GFX12 && K2 == 8) ? 2 : 1;  // BK=32 on gfx12 K2=8 (28 KiB LDS, 2 WG/CU)
    constexpr int kDnBK = 16 * kDnKSteps;
    constexpr int kDnLDA = kDnBK + 8;
    constexpr int kStepWWords = 16 * TW;
    constexpr int kWWords = kDnKSteps * kStepWWords;
    constexpr int kWVec4 = kWWords / 4;   // <= 256 u32x4 chunks (at most 1 global_load_b128/thread!)

    const int nb2 = blockIdx.x;
    const int nb0 = nb2 * 2;
    const int n_blocks = a.D >> 7;
    const bool has_hi = (nb0 + 1) < n_blocks;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int item_first = uniform_i32(a.items[3 * item + 1]);
    const int item_cnt = uniform_i32(a.items[3 * item + 2]);
    if (item_cnt <= 0) return;

    union StageMem {
        struct { _Float16 xs[2][kPassBM * kDnLDA]; uint32_t ws[2][kWWords]; } k;
        float epi[kMoeEpiRows][kMoeDnLDE];
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;
    const int wave = tf::subwave_id(tid);
    const int lane = tid & 31;
    const int blk_w = wave >> 2;
    const int wn = wave & 3;

    const uint32_t* td_base = uniform_ptr(a.td_ptrs ? reinterpret_cast<const uint32_t*>(a.td_ptrs[e])
                                                    : a.td_base + static_cast<long long>(e) * a.stride_e);
    const uint32_t* td0 = td_base + nb0 * a.stride_nb;
    const uint32_t* td1 = has_hi ? (td_base + (nb0 + 1) * a.stride_nb) : td0;

    const int h = lane >> 4, c = lane & 15;
    const int col0 = nb0 * 128 + 4 * lane;
    const int col1 = (nb0 + 1) * 128 + 4 * lane;

    const bool w_ok = tid < kWVec4;
    const int ks_t = tid / (4 * TW);
    const int rem_t = tid - ks_t * (4 * TW);
    const int wblk = rem_t / (2 * TW);
    const int woff = (rem_t - wblk * (2 * TW)) * 4;
    const uint32_t* w_base = (wblk ? td1 : td0) + static_cast<long long>(ks_t) * a.stride_k;
    const int steps = a.K / kDnBK;
    const CompactWin<K2> win(lane);

    constexpr int kMoePasses = (kMoeTile + kPassBM - 1) / kPassBM;
    const int clamped_cnt = min(kMoeTile, item_cnt);
    for (int pass = 0; pass < kMoePasses; ++pass) {
        const int p0 = pass * kPassBM;
        if (p0 >= clamped_cnt) break;
        if (pass > 0) lds_barrier();
        const int first = item_first + p0;
        const int cnt = min(kPassBM, clamped_cnt - p0);
        const int m_tiles = (cnt + 15) >> 4;
        const _Float16* xd_ptr = reinterpret_cast<const _Float16*>(a.xd) + static_cast<long long>(first) * a.K;

        const int xr = tid >> 1, xc = tid & 1;
        const bool x_ok = (xr < cnt);
        const u32x4* x_src = reinterpret_cast<const u32x4*>(xd_ptr + static_cast<long long>(x_ok ? xr : 0) * a.K) + xc;
        u32x4 rx0 = u32x4{0, 0, 0, 0}, rx1 = u32x4{0, 0, 0, 0}, rw = u32x4{0, 0, 0, 0};

        auto fetch = [&](int s) {
            const u32x4 zero = u32x4{0, 0, 0, 0};
            if (kPassBM == 128 || tid < kPassBM * 2) {
                rx0 = x_ok ? *gl(x_src + s * (2 * kDnKSteps)) : zero;
                if constexpr (kDnKSteps == 2) rx1 = x_ok ? *gl(x_src + s * 4 + 2) : zero;
            }
            if (w_ok) {
                const u32x4* wp = reinterpret_cast<const u32x4*>(
                    w_base + static_cast<long long>(s * kDnKSteps) * a.stride_k + woff);
                rw = __builtin_nontemporal_load(gl(wp));
            }
        };

        auto stash = [&](int buf) {
            if (kPassBM == 128 || tid < kPassBM * 2) {
                *reinterpret_cast<u32x4*>(sm.k.xs[buf] + xr * kDnLDA + xc * 8) = rx0;
                if constexpr (kDnKSteps == 2) *reinterpret_cast<u32x4*>(sm.k.xs[buf] + xr * kDnLDA + 16 + xc * 8) = rx1;
            }
            if (w_ok) *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
        };

        f32x8 acc[kPassMT][2];
#pragma unroll
        for (int i = 0; i < kPassMT; ++i) { acc[i][0] = f32x8{}; acc[i][1] = f32x8{}; }

        fetch(0);
        stash(0);
        lds_barrier();

        for (int s = 0; s < steps; ++s) {
            const int buf = s & 1;
#if TF_DEVICE_WMMA_GFX12
            if (s + 1 < steps) fetch(s + 1);
            const _Float16* xs = sm.k.xs[buf];
#pragma unroll
            for (int ks = 0; ks < kDnKSteps; ++ks) {
                const uint32_t* wt = sm.k.ws[buf] + ks * kStepWWords + blk_w * (8 * TW) + wn * 2 * TW;
                mma_moe_gfx12<K2, kDnLDA>(xs, ks * 16, wt, win, acc, lane, m_tiles);
            }
#else
            const _Float16* xs = sm.k.xs[buf];
            const uint32_t* wt = sm.k.ws[buf] + blk_w * (8 * TW) + wn * 2 * TW;
            const f16x8 b0 = decode_tile_b<K2>(wt, win);
            const f16x8 b1 = decode_tile_b<K2>(wt + TW, win);
#pragma unroll
            for (int i = 0; i < kPassMT; ++i) {
                if (i < m_tiles) mma_pair_16x16x16<kDnLDA>(xs, 16 * i, 0, b0, b1, acc[i][0], acc[i][1], lane);
            }
            if (s + 1 < steps) fetch(s + 1);
#endif
            if (s + 1 < steps) stash(buf ^ 1);
            lds_barrier();
        }

        float sv0[4], sv1[4] = {0.f, 0.f, 0.f, 0.f};
        load4_f16(a.svh_d, static_cast<long long>(e) * a.D + col0, sv0);
        if (has_hi) load4_f16(a.svh_d, static_cast<long long>(e) * a.D + col1, sv1);
#pragma unroll
        for (int i = 0; i < kPassMT; ++i) {
            if (16 * i >= cnt) break;
            if (i > 0) lds_barrier();
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = wave * 32 + j * 16 + c;
#pragma unroll
                for (int r = 0; r < 8; ++r) sm.epi[8 * h + r][col] = acc[i][j][r];
            }
            lds_barrier();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int rloc = wave + 8 * p;
                const int row = 16 * i + rloc;
                if (row < cnt) {
                    const int pair = a.members[first + row];
                    const bool fuse_c = (a.wts != nullptr);
                    const float wt = fuse_c ? a.wts[pair] : 1.f;
                    const int dst_row = fuse_c ? (a.x_div > 1 ? pair / a.x_div : pair) : pair;
                    const long long yrow = static_cast<long long>(dst_row) * a.D;
                    const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.epi[rloc][4 * lane]);
                    float v0[4] = {u0[0], u0[1], u0[2], u0[3]};
                    fwht128(v0, lane);
                    float o0[4] = {v0[0] * kHadScale * sv0[0] * wt, v0[1] * kHadScale * sv0[1] * wt,
                                   v0[2] * kHadScale * sv0[2] * wt, v0[3] * kHadScale * sv0[3] * wt};
                    if (fuse_c) {
                        float* out0 = static_cast<float*>(a.y) + yrow + col0;
#pragma unroll
                        for (int q = 0; q < 4; ++q) atomicAdd(out0 + q, o0[q]);
                    } else {
                        store4_out(a.y, a.y_kind, yrow + col0, o0);
                    }
                    if (has_hi) {
                        const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.epi[rloc][128 + 4 * lane]);
                        float v1[4] = {u1[0], u1[1], u1[2], u1[3]};
                        fwht128(v1, lane);
                        float o1[4] = {v1[0] * kHadScale * sv1[0] * wt, v1[1] * kHadScale * sv1[1] * wt,
                                       v1[2] * kHadScale * sv1[2] * wt, v1[3] * kHadScale * sv1[3] * wt};
                        if (fuse_c) {
                            float* out1 = static_cast<float*>(a.y) + yrow + col1;
#pragma unroll
                            for (int q = 0; q < 4; ++q) atomicAdd(out1 + q, o1[q]);
                        } else {
                            store4_out(a.y, a.y_kind, yrow + col1, o1);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

// Stable-sorts routed pairs [0..pairs) by expert into `members` and emits compact items (e, first, count <= tile).
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_moe_route(const int* __restrict__ pick, int pairs, int experts, int tile, int* __restrict__ members,
                  int* __restrict__ items, int* __restrict__ item_count, int capacity) {
    extern __shared__ int shared[];
    int* counts = shared;
    int* starts = shared + experts;
    int* ends = shared + 2 * experts;
    unsigned short* seg = reinterpret_cast<unsigned short*>(shared + 3 * experts);
    const int segs = experts <= 320 ? 64 : 16;
    const int span = (pairs + segs - 1) / segs;
    const int t = threadIdx.x;

    for (int i = t; i < segs * experts; i += 256) seg[i] = 0;
    __syncthreads();
    if (t < segs) {
        const int stop = min(pairs, (t + 1) * span);
        for (int p = t * span; p < stop; ++p) {
            const int e = pick[p];
            if (e >= 0 && e < experts) seg[t * experts + e] += 1;
        }
    }
    __syncthreads();

    for (int e = t; e < experts; e += 256) {
        int run = 0;
        for (int g = 0; g < segs; ++g) {
            const int c = seg[g * experts + e];
            seg[g * experts + e] = static_cast<unsigned short>(run);
            run += c;
        }
        counts[e] = run;
    }
    __syncthreads();

    int* scan_c = reinterpret_cast<int*>(seg + segs * experts + ((segs * experts) & 1));
    int* scan_n = scan_c + 256;
    const int per = (experts + 255) >> 8;
    const int lo = min(experts, t * per), hi = min(experts, lo + per);
    int own_c = 0, own_n = 0;
    for (int e = lo; e < hi; ++e) {
        own_c += counts[e];
        own_n += (counts[e] + tile - 1) / tile;
    }
    scan_c[t] = own_c;
    scan_n[t] = own_n;
    __syncthreads();

    for (int off = 1; off < 256; off <<= 1) {
        const int vc = t >= off ? scan_c[t - off] : 0;
        const int vn = t >= off ? scan_n[t - off] : 0;
        __syncthreads();
        scan_c[t] += vc;
        scan_n[t] += vn;
        __syncthreads();
    }

    int start = scan_c[t] - own_c, end = scan_n[t] - own_n;
    for (int e = lo; e < hi; ++e) {
        starts[e] = start;
        start += counts[e];
        end += (counts[e] + tile - 1) / tile;
        ends[e] = end;
    }
    __syncthreads();

    const int total_items = min(capacity, scan_n[255]);
    if (t == 0) item_count[0] = total_items;

    if (t < segs) {
        const int stop = min(pairs, (t + 1) * span);
        for (int p = t * span; p < stop; ++p) {
            const int e = pick[p];
            if (e >= 0 && e < experts) {
                members[starts[e] + seg[t * experts + e]] = p;
                seg[t * experts + e] += 1;
            }
        }
    }

    for (int slot = t; slot < total_items; slot += 256) {
        int l = 0, r = experts;
        while (l < r) {
            const int mid = (l + r) >> 1;
            if (ends[mid] <= slot) l = mid + 1;
            else r = mid;
        }
        const int e = min(l, experts - 1);
        const int reps = (counts[e] + tile - 1) / tile;
        const int within = slot - (ends[e] - reps);
        const int base_cnt = counts[e] / reps;
        const int extra = counts[e] - base_cnt * reps;
        const int off = within * base_cnt + min(within, extra);
        const int cnt = base_cnt + (within < extra ? 1 : 0);
        items[3 * slot] = e;
        items[3 * slot + 1] = starts[e] + off;
        items[3 * slot + 2] = cnt;
    }
}

// Vectorized input rotation into sorted contiguous xg (and xu when suh1 != nullptr), reading suh once per item.
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_moe_rot_in(const void* __restrict__ x, int x_kind, const int* __restrict__ items,
                   const int* __restrict__ item_count, const int* __restrict__ members, const __half* __restrict__ suh0,
                   const __half* __restrict__ suh1, __half* __restrict__ out0, __half* __restrict__ out1, int K,
                   int x_div, int item_start) {
    const int item = item_start + static_cast<int>(blockIdx.y);
    if (item >= item_count[0]) return;
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;

    const int e = items[3 * item];
    const int first = items[3 * item + 1];
    const int cnt = items[3 * item + 2];
    const int k = blk * 128 + 4 * lane;

    float s0[4], s1[4];
    load4_f16(suh0, static_cast<long long>(e) * K + k, s0);
    if (suh1 != nullptr) load4_f16(suh1, static_cast<long long>(e) * K + k, s1);

    for (int i = 0; i < cnt; ++i) {
        const int p = members[first + i];
        const int row = x_div > 1 ? (p / x_div) : p;
        float xv[4];
        load4(x, x_kind, static_cast<long long>(row) * K + k, xv);

        float v0[4] = {xv[0] * s0[0], xv[1] * s0[1], xv[2] * s0[2], xv[3] * s0[3]};
        fwht128(v0, lane);
        float o0[4] = {v0[0] * kHadScale, v0[1] * kHadScale, v0[2] * kHadScale, v0[3] * kHadScale};
        store4_f16(out0, static_cast<long long>(first + i) * K + k, o0);

        if (suh1 != nullptr) {
            float v1[4] = {xv[0] * s1[0], xv[1] * s1[1], xv[2] * s1[2], xv[3] * s1[3]};
            fwht128(v1, lane);
            float o1[4] = {v1[0] * kHadScale, v1[1] * kHadScale, v1[2] * kHadScale, v1[3] * kHadScale};
            store4_f16(out1, static_cast<long long>(first + i) * K + k, o1);
        }
    }
}

// Vectorized deterministic slot-order reduction of routed down outputs plus optional shared expert output.
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_moe_combine(const void* __restrict__ y, int y_kind, const float* __restrict__ wts,
                    const float* __restrict__ shared, void* __restrict__ out, int out_kind, int rows, int top_k,
                    int wts_stride, int D) {
    const int row = blockIdx.y;
    const int col = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (row >= rows || col >= D) return;
    const long long base_w = static_cast<long long>(row) * wts_stride;
    if (col + 4 <= D) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < top_k; ++s) {
            const float w = wts[base_w + s];
            float v[4];
            load4(y, y_kind, (base_w + s) * D + col, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += v[j] * w;
        }
        if (shared != nullptr) {
            const float sw = (wts_stride > top_k) ? wts[base_w + top_k] : 1.f;
            float sv[4];
            load4(shared, 0, static_cast<long long>(row) * D + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += sv[j] * sw;
        }
        store4_out(out, out_kind, static_cast<long long>(row) * D + col, acc);
    } else {
        for (int j = 0; j < 4 && col + j < D; ++j) {
            float acc = 0.f;
            for (int s = 0; s < top_k; ++s) acc += load(y, y_kind, (base_w + s) * D + col + j) * wts[base_w + s];
            if (shared != nullptr) {
                const float sw = (wts_stride > top_k) ? wts[base_w + top_k] : 1.f;
                acc += shared[static_cast<long long>(row) * D + col + j] * sw;
            }
            store(out, out_kind, static_cast<long long>(row) * D + col + j, acc);
        }
    }
}

#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_MOE_LB __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define TF_EXL3_MOE_LB __launch_bounds__(256)
#endif

#define TF_EXL3_MOE_KERNELS(K2_)                                                                                       \
    extern "C" __global__ void TF_EXL3_MOE_LB tf_exl3_moe_gateup_k##K2_(const Exl3MoeGateUpArgs a) {                   \
        moe_gateup_body<K2_>(a);                                                                                       \
    }                                                                                                                  \
    extern "C" __global__ void TF_EXL3_MOE_LB tf_exl3_moe_down_k##K2_(const Exl3MoeDownArgs a) {                       \
        moe_down_body<K2_>(a);                                                                                         \
    }

TF_EXL3_MOE_KERNELS(4)
TF_EXL3_MOE_KERNELS(6)
TF_EXL3_MOE_KERNELS(8)
TF_EXL3_MOE_KERNELS(10)
TF_EXL3_MOE_KERNELS(12)
TF_EXL3_MOE_KERNELS(16)
#undef TF_EXL3_MOE_KERNELS
