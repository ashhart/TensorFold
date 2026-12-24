// Opt-in native BF16 Tensor Core prompt GEMM (TF_QWEN4_TC_PREFILL=1): m16n8k16 over row-major X [M, K] and W [N, K].
#include "common/qmm_frag.cuh"

namespace tf_wo_tc {
using namespace qmm_frag;

constexpr int BM = 64, BN = 128, BK = 32, WM = 2, WN = 4, STAGES = 3;
constexpr int THREADS = WM * WN * 32;
constexpr int CHUNKS = BK / 8;

__device__ __forceinline__ int swz4(int r, int c) { return c ^ ((r >> 1) & 3); }

extern "C" __global__ void __launch_bounds__(THREADS, 2) tf_qwen4_tc_bf16_gemm(
        const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
        unsigned short* __restrict__ out, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(128) uint4 As[STAGES][BM][CHUNKS];
    __shared__ __align__(128) uint4 Bs[STAGES][BN][CHUNKS];
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int2 tile = tile_of(int(blockIdx.x), M, N, BM, BN, 8);
    const int m0 = tile.x, n0 = tile.y;
    const int ar = tid >> 2, ac = tid & 3;
    const int br0 = tid >> 2, bc = tid & 3;
    const bool a_ok = m0 + ar < M;
    const bool b0_ok = n0 + br0 < N;
    const bool b1_ok = n0 + br0 + 64 < N;
    const unsigned short* x_row = a_ok ? (x + (size_t)(m0 + ar) * K + ac * 8) : x;
    const unsigned short* w_row0 = b0_ok ? (w + (size_t)(n0 + br0) * K + bc * 8) : w;
    const unsigned short* w_row1 = b1_ok ? (w + (size_t)(n0 + br0 + 64) * K + bc * 8) : w;
    const int a_dst_c = swz4(ar, ac);
    const int b0_dst_c = swz4(br0, bc);
    const int b1_dst_c = swz4(br0 + 64, bc);
    const int panels = K / BK;

    auto enqueue = [&](int p) {
        if (p < panels) {
            const int s = p % STAGES;
            const size_t koff = (size_t)p * BK;
            cp16z(&As[s][ar][a_dst_c], a_ok ? (x_row + koff) : x, a_ok);
            cp16z(&Bs[s][br0][b0_dst_c], b0_ok ? (w_row0 + koff) : w, b0_ok);
            cp16z(&Bs[s][br0 + 64][b1_dst_c], b1_ok ? (w_row1 + koff) : w, b1_ok);
        }
        commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

#pragma unroll
    for (int p = 0; p < STAGES - 1; ++p) enqueue(p);

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) << 3) | (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;

    for (int p = 0; p < panels; ++p) {
        wait<STAGES - 2>();
        __syncthreads();
        enqueue(p + STAGES - 1);
        const int s = p % STAGES;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int rr = wm * 32 + mt * 16 + a_lane_r;
                ldmatrix4(a[mt], &As[s][rr][swz4(rr, ks * 2 + a_lane_c)]);
            }
            uint32_t b[2][4];
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int rr = wn * 32 + pair * 16 + b_lane_r;
                ldmatrix4(b[pair], &Bs[s][rr][swz4(rr, ks * 2 + b_lane_c)]);
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                mma(acc[mt][0], a[mt], b[0][0], b[0][1]);
                mma(acc[mt][1], a[mt], b[0][2], b[0][3]);
                mma(acc[mt][2], a[mt], b[1][0], b[1][1]);
                mma(acc[mt][3], a[mt], b[1][2], b[1][3]);
            }
        }
    }
    wait<0>();

    const int gq = lane >> 2, t = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = m0 + wm * 32 + mt * 16 + gq;
        const int r1 = r0 + 8;
        const bool v0 = r0 < M, v1 = r1 < M;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = n0 + wn * 32 + nt * 8 + t * 2;
            if (c0 + 1 < N) {
                if (v0) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r0 * N + c0) =
                            __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
                if (v1) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r1 * N + c0) =
                            __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
            } else if (c0 < N) {
                if (v0) out[(size_t)r0 * N + c0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[mt][nt][0]));
                if (v1) out[(size_t)r1 * N + c0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[mt][nt][2]));
            }
        }
    }
#else
    (void)x; (void)w; (void)out; (void)M; (void)N; (void)K;
#endif
}

}  // namespace tf_wo_tc
