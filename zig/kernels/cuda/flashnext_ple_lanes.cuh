// Batched multi-lane fn_ple_conv (blockIdx.z selects lane; bit-exact with per-lane fn_ple_conv).
namespace fn_ple {
struct Lane {
    __nv_bfloat16* tail;
    int row0, rows;
};
}  // namespace fn_ple

extern "C" __global__ void __launch_bounds__(512) fn_ple_conv_lanes(
        const __nv_bfloat16* GATED, const float* PSS,
        const float* NC, const __nv_bfloat16* CW,
        const __nv_bfloat16* H, __nv_bfloat16* HOUT, __nv_bfloat16* NROW,
        float eps, int D, int S, int TAPS, int DIL, const fn_ple::Lane* lanes) { flashnext_pdl::enter();
    const fn_ple::Lane ln = lanes[blockIdx.z];
    const int r = blockIdx.x;
    if (r >= ln.rows) return;
    const int w = S * D, nt = (TAPS - 1) * DIL;
    const int e = blockIdx.y * blockDim.x + threadIdx.x;
    if (e >= w) return;
    const __nv_bfloat16* TAIL = ln.tail;
    const __nv_bfloat16* gbase = GATED + static_cast<long long>(ln.row0) * w;
    const float* pbase = PSS + static_cast<long long>(ln.row0) * S;
    const __nv_bfloat16* hbase = H + static_cast<long long>(ln.row0) * w;
    __nv_bfloat16* hobase = HOUT + static_cast<long long>(ln.row0) * w;
    __nv_bfloat16* nbase = NROW + static_cast<long long>(ln.row0) * w;
    const int s = e / D;
    const float fd = static_cast<float>(D);
    float acc = 0.0f;
    for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap * DIL;
        float xv;
        if (at < nt) {
            xv = bf(TAIL[static_cast<long long>(at) * w + e]);
        } else {
            const int rr = at - nt;
            const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(pbase[rr * S + s], fd), eps)));
            xv = rbf(__fmul_rn(__fmul_rn(bf(gbase[static_cast<long long>(rr) * w + e]), rinv), NC[e]));
        }
        acc = __fmaf_rn(bf(CW[static_cast<long long>(e) * TAPS + tap]), xv, acc);
    }
    const float act = bsilu(rbf(acc));
    const float g = bf(gbase[static_cast<long long>(r) * w + e]);
    const float ple = rbf(__fadd_rn(g, act));
    const long long at = static_cast<long long>(r) * w + e;
    hobase[at] = __float2bfloat16_rn(__fadd_rn(bf(hbase[at]), ple));
    const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(pbase[r * S + s], fd), eps)));
    nbase[at] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(g, rinv), NC[e]));
}
