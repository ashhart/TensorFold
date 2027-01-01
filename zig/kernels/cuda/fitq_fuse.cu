// FITQ producer inside the rows writing a group's input; qwen35.cu's flags keep tf_q35_norm's and mlp_act's bits.
#include "common/qmm_frag.cuh"
#include "fitq_inputs.cuh"
#include "fitq_rot.cuh"

namespace {

// tf_q35_norm's rows, then rot_row over X rows first.. as they stand (a padding row's too) by rot_threads(D, E) <= 25
template <int E, int BS>
__device__ __forceinline__ void norm_feed(__nv_bfloat16* H, const __nv_bfloat16* R, const __nv_bfloat16* W, __nv_bfloat16* X,
                                          float eps, int D, const int* P, float* XS, int first, const uint32_t* isign,
                                          int8_t* xq, int ldq, float* xamax, int* xsum) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int row = blockIdx.x;
    if (!tf_q35::past_rows(P, row)) tf_q35::norm_row(H, R, W, X, eps, D, XS, row);
    if (row < first) return;
    __syncthreads();
    const int nt = tf_fitq::rot_threads(D, E);
    if ((int)threadIdx.x >= nt) return;
    const uint16_t* in = reinterpret_cast<const uint16_t*>(X) + (size_t)first * D;
    tf_fitq::rot_row<E, BS>(row - first, threadIdx.x, nt, in, D, D, isign, nullptr, 0, xq, ldq, xamax, xsum);
}

// tf_q35_mlp_act's row (and group sums), then rot_row over it; max(256, rot_threads(D, E)) threads.
template <int E, int BS>
__device__ __forceinline__ void act_feed(const __nv_bfloat16* GATE, const __nv_bfloat16* UP, __nv_bfloat16* OUT,
                                         const int* P, int D, float* XS, const uint32_t* isign, int8_t* xq, int ldq,
                                         float* xamax, int* xsum) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int row = blockIdx.x;
    const bool live = !tf_q35::past_rows(P, row);
    if (live)
        for (int c = threadIdx.x * 4; c < D; c += blockDim.x * 4) {
            const long long i = (long long)row * D + c;
            *reinterpret_cast<uint2*>(OUT + i) = tf_q35::mlp_act4(GATE, UP, i);
        }
    __syncthreads();
    if (live && XS != nullptr)
        for (int g = threadIdx.x; g < D / 64; g += blockDim.x) XS[(size_t)row * (D / 64) + g] = tf_q35::group_sum(OUT + (size_t)row * D + g * 64);
    const int nt = tf_fitq::rot_threads(D, E);
    if ((int)threadIdx.x >= nt) return;
    tf_fitq::rot_row<E, BS>(row, threadIdx.x, nt, reinterpret_cast<const uint16_t*>(OUT), D, D, isign, nullptr, 0, xq, ldq, xamax, xsum);
}

// tf_fitq_moe_act's sorted pair rows (gate | up), then rot_row over each with its expert's sign row (Kernels.produce)
template <int E, int BS>
__device__ __forceinline__ void moe_act_feed(const __nv_bfloat16* H, int ldh, int D, __nv_bfloat16* OUT, int ldo,
                                             const uint32_t* isign, const int* sidx, int sstride, int8_t* xq, int ldq,
                                             float* xamax, int* xsum) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int row = blockIdx.x;
    const __nv_bfloat16* g = H + (size_t)row * ldh;
    __nv_bfloat16* o = OUT + (size_t)row * ldo;
    for (int c = threadIdx.x * 4; c < D; c += blockDim.x * 4) *reinterpret_cast<uint2*>(o + c) = tf_q35::mlp_act4(g, g + D, c);
    __syncthreads();
    const int nt = tf_fitq::rot_threads(D, E);
    if ((int)threadIdx.x >= nt) return;
    tf_fitq::rot_row<E, BS>(row, threadIdx.x, nt, reinterpret_cast<const uint16_t*>(OUT), ldo, D, isign, sidx, sstride, xq, ldq, xamax, xsum);
}

}  // namespace

#define TF_FITQ_NORM(BS, E)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) tf_fitq_norm_##BS##_##E(                                           \
            __nv_bfloat16* H, const __nv_bfloat16* R, const __nv_bfloat16* W, __nv_bfloat16* X, float eps, int D,        \
            const int* P, float* XS, int first, const uint32_t* isign, int8_t* xq, int ldq, float* xamax, int* xsum) {   \
        norm_feed<E, BS>(H, R, W, X, eps, D, P, XS, first, isign, xq, ldq, xamax, xsum);                                \
    }
// Each activation instance and its routed-expert twin (tf_fitq_moe_act_BS_E: fitq_moe.zig Experts.run's pair rows).
#define TF_FITQ_ACT(BS, E, MAXT)                                                                                         \
    extern "C" __global__ void __launch_bounds__(MAXT) tf_fitq_act_##BS##_##E(                                           \
            const __nv_bfloat16* GATE, const __nv_bfloat16* UP, __nv_bfloat16* OUT, const int* P, int D, float* XS,      \
            const uint32_t* isign, int8_t* xq, int ldq, float* xamax, int* xsum) {                                       \
        act_feed<E, BS>(GATE, UP, OUT, P, D, XS, isign, xq, ldq, xamax, xsum);                                           \
    }                                                                                                                    \
    extern "C" __global__ void __launch_bounds__(MAXT) tf_fitq_moe_act_##BS##_##E(                                       \
            const __nv_bfloat16* H, int ldh, int D, __nv_bfloat16* OUT, int ldo, const uint32_t* isign, const int* sidx, \
            int sstride, int8_t* xq, int ldq, float* xamax, int* xsum) {                                                 \
        moe_act_feed<E, BS>(H, ldh, D, OUT, ldo, isign, sidx, sstride, xq, ldq, xamax, xsum);                            \
    }

// Norm rows (D <= 8192): the producer instances whose threads fit 256 (fitq_plan.zig perThread picks them).
TF_FITQ_NORM(1, 8) TF_FITQ_NORM(2, 8) TF_FITQ_NORM(4, 8) TF_FITQ_NORM(8, 8) TF_FITQ_NORM(16, 8) TF_FITQ_NORM(32, 8)
TF_FITQ_NORM(64, 8) TF_FITQ_NORM(128, 8) TF_FITQ_NORM(256, 8) TF_FITQ_NORM(512, 8) TF_FITQ_NORM(1024, 8)
TF_FITQ_NORM(2048, 16) TF_FITQ_NORM(2048, 64) TF_FITQ_NORM(4096, 32) TF_FITQ_NORM(4096, 128)

// Activation rows: every producer instance of fitq_rot.cu.
#define TF_FITQ_ACT_WIDE(BS) TF_FITQ_ACT(BS, 64, 256) TF_FITQ_ACT(BS, 128, 256)
#define TF_FITQ_ACT_NARROW(BS) TF_FITQ_ACT(BS, 8, 1024) TF_FITQ_ACT_WIDE(BS)
TF_FITQ_ACT_NARROW(1) TF_FITQ_ACT_NARROW(2) TF_FITQ_ACT_NARROW(4) TF_FITQ_ACT_NARROW(8) TF_FITQ_ACT_NARROW(16)
TF_FITQ_ACT_NARROW(32) TF_FITQ_ACT_NARROW(64) TF_FITQ_ACT_NARROW(128) TF_FITQ_ACT_NARROW(256) TF_FITQ_ACT_NARROW(512)
TF_FITQ_ACT_NARROW(1024)
TF_FITQ_ACT(2048, 16, 256) TF_FITQ_ACT_WIDE(2048)
TF_FITQ_ACT(4096, 32, 256) TF_FITQ_ACT(4096, 128, 256)
