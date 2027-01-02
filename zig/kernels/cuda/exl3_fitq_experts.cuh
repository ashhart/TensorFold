// FITQ 2.0 routed experts on the EXL3 plan: grouped products a width each, and output steps on fp32 scales [E, N].
#pragma once

#define TF_EXL3_FITQ_GROUPED(HALVES)                                                                   \
    extern "C" __global__ void tf_exl3_grouped_fitq_##HALVES(tf_exl3::GroupedArgs a) {                 \
        constexpr int K2 = tf_exl3::FITQ + HALVES;                                                     \
        tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 1, K2>(a, blockIdx.x, blockIdx.y, blockIdx.z);    \
    }
TF_EXL3_FITQ_GROUPED(4)  // 2 bits
TF_EXL3_FITQ_GROUPED(5)  // 2.5 bits
TF_EXL3_FITQ_GROUPED(8)  // 4 bits
#undef TF_EXL3_FITQ_GROUPED

namespace tf_exl3 {

// Pair p's partials over the K splits, added in order, 4 outputs a lane.
__device__ __forceinline__ void split_sum(const float* z, int sk, int p, int pairs, int n, int col, float (&v)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float s = 0.f;
        for (int q = 0; q < sk; ++q) s += z[((size_t)q * pairs + p) * n + col + j];
        v[j] = s;
    }
}

struct FitqGateUpArgs {
    GateUpArgs g;  // svh_g and svh_u: fp32 s_row with the outputs' signs
    const int* k2_g;  // int32 [E], the width tables the grouped products took
    const int* k2_u;
    float unit;  // the width's (fitq_unit)
};

// tf_exl3_gateup_epilogue (bf16 roundings, act_mode 0) with FITQ's output step; zeros past an expert's share.
extern "C" __global__ void tf_exl3_gateup_fitq(const FitqGateUpArgs c) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const GateUpArgs& a = c.g;
    const int p = blockIdx.x, lane = threadIdx.x, col = blockIdx.y * 128 + 4 * lane;
    const int e = a.pick[p];
    if (e < 0 || e >= a.experts) return;
    const size_t at = (size_t)e * a.n + col;
    float g[4] = {0.f, 0.f, 0.f, 0.f}, u[4];
    if ((int)blockIdx.y >= min(blocks_held(c.k2_g[e]), blocks_held(c.k2_u[e]))) {  // no partials were written here
        gateup_store(a, p, col, lane, g);
        return;
    }
    split_sum(a.z, a.sk, p, a.p, a.n, col, g);
    split_sum(a.z + (size_t)a.sk * a.p * a.n, a.sk, p, a.p, a.n, col, u);
    fitq_finish(g, lane, reinterpret_cast<const float*>(a.svh_g) + at, c.unit);
    fitq_finish(u, lane, reinterpret_cast<const float*>(a.svh_u) + at, c.unit);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float gg = bf16r(g[j]), uu = bf16r(u[j]);
        if (a.limit > 0) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
        g[j] = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu) * __half2float(a.suh_d[at + j]);
    }
    gateup_store(a, p, col, lane, g);
}

struct FitqDownArgs {
    DownArgs d;  // svh_d: fp32 s_row with the outputs' signs
    float unit;  // at byte 72: DownArgs pads its 68
};
static_assert(offsetof(FitqGateUpArgs, unit) == 88 && offsetof(FitqDownArgs, unit) == 72);

// tf_exl3_down_combine with FITQ's output step: the slots' rows, then their weighted sum if there are weights.
extern "C" __global__ void tf_exl3_down_fitq(const FitqDownArgs c) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const DownArgs& a = c.d;
    __shared__ float4 part[32][32];                          // [slot][lane]: the slot's 4 outputs of the lane
    const int r = blockIdx.x, k = threadIdx.x >> 5, lane = threadIdx.x & 31, col = blockIdx.y * 128 + 4 * lane;
    const int p = r * a.slots + k, e = a.pick[p];
    float4* y = reinterpret_cast<float4*>(a.y + (size_t)p * a.d + col);
    if (e >= 0 && e < a.experts) {
        float v[4];
        split_sum(a.z, a.sk, p, a.p, a.d, col, v);
        fitq_finish(v, lane, reinterpret_cast<const float*>(a.svh_d) + (size_t)e * a.d + col, c.unit);
        *y = make_float4(v[0], v[1], v[2], v[3]);
        if (a.wts) part[k][lane] = make_float4(v[0], v[1], v[2], v[3]);
    } else if (a.wts) {
        part[k][lane] = *y;                                  // a shared slot's row, already there
    }
    if (!a.wts) return;
    __syncthreads();
    if (k != 0) return;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int q = 0; q < a.slots; ++q) {
        const float w = a.wts[r * a.slots + q];
        const float4 v = part[q][lane];
        s = make_float4(fmaf(w, v.x, s.x), fmaf(w, v.y, s.y), fmaf(w, v.z, s.z), fmaf(w, v.w, s.w));
    }
    *reinterpret_cast<float4*>(a.out + (size_t)r * a.d + col) = s;
}

}  // namespace tf_exl3
