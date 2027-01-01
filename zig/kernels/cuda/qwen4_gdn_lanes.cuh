// Each block owns one value head and a disjoint slice of each raw convolution snapshot.
struct GdnLane {
    const __nv_bfloat16* conv;
    const float* state;
    __nv_bfloat16* conv_out;
    float* state_out;
    int row0, rows;
};

extern "C" __global__ void __launch_bounds__(1024) qwen4_gdn_lanes(
        const GdnLane* lanes, const __nv_bfloat16* x, const void* cw, const float* alog,
        const float* dt, const void* norm, __nv_bfloat16* y, float eps, int nk, int nv,
        int gate, int flags, unsigned long long stride) {
    const GdnLane l = lanes[blockIdx.y];
    const int c = 2 * nk * DK + nv * DV;
    const int pw = c + nv * (DV + 2);
    const auto* p = x + size_t(l.row0) * pw;
    const int width = c / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        const auto* prior = reinterpret_cast<const uint4*>(l.conv);
        auto* dst = reinterpret_cast<uint4*>(l.conv_out);
        for (int r = 0; r < l.rows; ++r) {
            for (int k = 0; k < TAPS - 1; ++k) {
                const int at = r + k + 1;
                dst[size_t(r) * (stride / 16) + k * width + i] = at < TAPS - 1
                    ? prior[at * width + i]
                    : reinterpret_cast<const uint4*>(p + size_t(at - TAPS + 1) * pw)[i];
            }
        }
    }
    qwen4_lane_chain(p, l.conv, cw, l.state, alog, dt, norm, eps, l.rows,
                     y + size_t(l.row0) * nv * DV, nullptr, l.state_out, nk, nv, gate, flags, stride / 4);
}
