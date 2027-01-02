struct PleLane {
    const __nv_bfloat16* tail;
    __nv_bfloat16* kept;
    int row0, rows;
};

extern "C" __global__ void __launch_bounds__(512) qwen4_ple_lanes(
        const PleLane* lanes, const __nv_bfloat16* gated, const float* sums, const float* norm,
        const float* cw, __nv_bfloat16* h, __nv_bfloat16* rows, float eps, int d, int s, int taps, int dil) {
    const PleLane l = lanes[blockIdx.z];
    if (int(blockIdx.x) >= l.rows) return;
    const size_t start = size_t(l.row0) * s * d;
    qwen4_lane_conv(gated + start, sums + l.row0 * s, norm, l.tail, cw, h + start, h + start,
                    rows + start, eps, d, s, taps, dil);
}

// All normalized rows are available after the convolution. Save the entire tail of each prefix.
extern "C" __global__ void __launch_bounds__(256) qwen4_ple_tails(
        const PleLane* lanes, const uint4* rows, unsigned long long stride, int width, int taps) {
    const PleLane l = lanes[blockIdx.z];
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= l.rows || i >= width * taps) return;
    const int at = (r + 1) * width + i;
    reinterpret_cast<uint4*>(l.kept)[size_t(r) * stride + i] = at < width * taps
        ? reinterpret_cast<const uint4*>(l.tail)[at]
        : rows[size_t(l.row0) * width + at - width * taps];
}
