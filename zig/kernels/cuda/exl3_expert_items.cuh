// Folded gate/up and fused down for 16-pair routed expert items. Included inside namespace tf_exl3.
#pragma once
struct DownItemArgs {
    GroupedArgs g; // x0: the rotated activations; x1, tp1, k2_1, z, sk (1), mats and maxm are not read
    const half* svh_d; // fp16 [E, D]
    float* y; // fp32 [P, D]
};

template <int CB, int LOAD>
__device__ __forceinline__ void down_item_body(const DownItemArgs& b) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    constexpr int NT = 8, W = 4, M = 16;
    const GroupedArgs& a = b.g;
    const int u = blockIdx.x, nblock = blockIdx.y;
    if (u >= a.ucount[0]) return;
    const int e = a.uids[3 * u];
    if (e == a.skip) return;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(a.tp0[e]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (a.n >> 4);

    __shared__ int rows_sh[M];
    if (threadIdx.x < M) {
        const int m = threadIdx.x;
        rows_sh[m] = m < a.uids[3 * u + 2] ? a.members[a.uids[3 * u + 1] + m] : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;
    const int r0[1] = {rows_sh[g]}, r1[1] = {rows_sh[g + 8]};
    const half* x0[1] = {a.x0 + (size_t)(r0[0] < 0 ? 0 : r0[0]) * a.k + 2 * t};
    const half* x1[1] = {a.x0 + (size_t)(r1[0] < 0 ? 0 : r1[0]) * a.k + 2 * t};
    const int per_warp = (a.k >> 4) / W;
    const int kt0 = warp * per_warp;
    const int nt0 = nblock * NT;

    float acc[1][NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[0][i][h][c] = 0.f;

    __shared__ __align__(16) float red[W][M][NT * 16];
    switch (a.k2_0[e]) {
#define TF_EXL3D_CASE(K2_)                                                                                   \
    case K2_:                                                                                                \
        warp_tiles<CB, K2_, NT, LOAD, 1>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0, r1, lane, acc);        \
        break;
        TF_EXL3D_CASE(2)
        TF_EXL3D_CASE(3)
        TF_EXL3D_CASE(4)
        TF_EXL3D_CASE(5)
        TF_EXL3D_CASE(6)
        TF_EXL3D_CASE(7)
        TF_EXL3D_CASE(8)
        TF_EXL3D_CASE(9)
        TF_EXL3D_CASE(10)
        TF_EXL3D_CASE(11)
        TF_EXL3D_CASE(12)
        TF_EXL3D_CASE(13)
        TF_EXL3D_CASE(14)
        TF_EXL3D_CASE(15)
        TF_EXL3D_CASE(16)
#undef TF_EXL3D_CASE
        default:
            __trap();
    }

#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            red[warp][g][col] = acc[0][i][h][0];
            red[warp][g][col + 1] = acc[0][i][h][1];
            red[warp][g + 8][col] = acc[0][i][h][2];
            red[warp][g + 8][col + 1] = acc[0][i][h][3];
        }
    __syncthreads();
    const int n = nblock * 128 + 4 * lane;
    for (int row = warp; row < M; row += W) {
        const int p = rows_sh[row];
        if (p < 0) continue;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = red[0][row][4 * lane + j];
#pragma unroll
            for (int w = 1; w < W; ++w) s += red[w][row][4 * lane + j];
            v[j] = 0.f + s; // tf_exl3_down_combine's sum of the one partial, from zero
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            b.y[(size_t)p * a.n + n + j] = v[j] * HAD_SCALE * __half2float(b.svh_d[(size_t)e * a.n + n + j]);
    }
}

// mul1; grid (items, D / 128), 128 threads.
extern "C" __global__ void tf_exl3_down_items_2(const DownItemArgs a) {
    down_item_body<2, GROUPED_LOAD>(a);
}

template <int CB, int K2, int LOAD>
__device__ __forceinline__ void fold_split(const uint32_t* T, int ntiles, int per_warp, int nt0,
                                           const half* (&x0)[1], const half* (&x1)[1], const int (&r0)[1],
                                           const int (&r1)[1], float (*mine)[8 * 16]) {
    constexpr int NT = 8, W = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
#pragma unroll 1
    for (int q = 0; q < W; ++q) {
        float acc[1][NT][2][4];
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[0][i][h][c] = 0.f;
        warp_tiles<CB, K2, NT, LOAD, 1>(T, ntiles, warp * (per_warp * W) + q * per_warp, per_warp, nt0, x0, x1, r0, r1,
                                         lane, acc);
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                float2* lo = reinterpret_cast<float2*>(&mine[g][col]);
                float2* hi = reinterpret_cast<float2*>(&mine[g + 8][col]);
                if (q == 0) {
                    *lo = make_float2(acc[0][i][h][0], acc[0][i][h][1]);
                    *hi = make_float2(acc[0][i][h][2], acc[0][i][h][3]);
                } else {
                    const float2 pl = *lo, ph = *hi;
                    *lo = make_float2(pl.x + acc[0][i][h][0], pl.y + acc[0][i][h][1]);
                    *hi = make_float2(ph.x + acc[0][i][h][2], ph.y + acc[0][i][h][3]);
                }
            }
    }
}

template <int CB, int LOAD>
__device__ __forceinline__ void gateup_fold_body(const GroupedArgs& a, int first) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    constexpr int NT = 8, W = 4, M = 16;
    const int u = first + blockIdx.x, nblock = blockIdx.y, mat = blockIdx.z;
    if (u >= a.ucount[0]) return;
    const int e = a.uids[3 * u];
    if (e == a.skip) return;
    const half* X = mat ? a.x1 : a.x0;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.tp1[e] : a.tp0[e]);
    const int k2 = mat ? a.k2_1[e] : a.k2_0[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (a.n >> 4);

    __shared__ int rows_sh[M];
    if (threadIdx.x < M) {
        const int m = threadIdx.x;
        rows_sh[m] = m < a.uids[3 * u + 2] ? a.members[a.uids[3 * u + 1] + m] : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;
    const int r0[1] = {rows_sh[g]}, r1[1] = {rows_sh[g + 8]};
    const half* x0[1] = {X + (size_t)(r0[0] < 0 ? 0 : r0[0]) * a.k + 2 * t};
    const half* x1[1] = {X + (size_t)(r1[0] < 0 ? 0 : r1[0]) * a.k + 2 * t};
    const int per_warp = (a.k >> 4) / W / W; // the host takes this kernel for four splits only
    const int nt0 = nblock * NT;

    __shared__ __align__(16) float red[W][M][NT * 16];
    switch (k2) {
#define TF_EXL3F_CASE(K2_)                                                                 \
    case K2_:                                                                              \
        fold_split<CB, K2_, LOAD>(T, NTILES, per_warp, nt0, x0, x1, r0, r1, red[warp]);   \
        break;
        TF_EXL3F_CASE(2)
        TF_EXL3F_CASE(3)
        TF_EXL3F_CASE(4)
        TF_EXL3F_CASE(5)
        TF_EXL3F_CASE(6)
        TF_EXL3F_CASE(7)
        TF_EXL3F_CASE(8)
        TF_EXL3F_CASE(9)
        TF_EXL3F_CASE(10)
        TF_EXL3F_CASE(11)
        TF_EXL3F_CASE(12)
        TF_EXL3F_CASE(13)
        TF_EXL3F_CASE(14)
        TF_EXL3F_CASE(15)
        TF_EXL3F_CASE(16)
#undef TF_EXL3F_CASE
        default:
            __trap();
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < M * NT * 16; idx += W * 32) {
        const int row = idx / (NT * 16), col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < W; ++w) s += red[w][row][col];
        a.z[((size_t)mat * a.p + r) * a.n + nt0 * 16 + col] = s;
    }
}

struct FoldArgs {
    GroupedArgs g;
    long long first; // eight bytes: the host's argument list then places it where this struct does
};

// mul1; grid (items of the run, N / 128, 2), 128 threads.
extern "C" __global__ void tf_exl3_gateup_fold_2(const FoldArgs a) {
    gateup_fold_body<2, GROUPED_LOAD>(a.g, (int)a.first);
}
