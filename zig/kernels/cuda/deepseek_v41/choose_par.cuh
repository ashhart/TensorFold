// TF_DSV41_CHOOSE=par: vs_choose_kernel with its FP64 work shared among the block's 256 threads.

// The same arguments, keys, pairwise total, running sum and first-wins pick.
#pragma once

extern "C" __global__ void __launch_bounds__(256)
dsv41_vs_choose_par(const float* __restrict__ g, int W, int n, int k, int count, unsigned long long seed, long long pos0,
                    int top_k, double temp, double top_p, double min_p, long long* __restrict__ out) {
    using namespace dsv41_glue;
    __shared__ unsigned long long keys[VS_MAX];
    __shared__ double work[1024];
    __shared__ int s_keep;
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, C = W * k;
    if (C > VS_MAX) { if (t == 0) out[r] = -1; return; }
    for (int i = t; i < C; i += VS_NT) {
        const int w = i / k, j = i - w * k;
        const float* row = g + ((long long)w * n + r) * 2 * k;
        const unsigned int bits = __float_as_uint(row[j] + 0.0f);
        const unsigned int mono = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        keys[i] = ((unsigned long long)mono << 32) | (0xFFFFFFFFull - __float_as_uint(row[k + j]));
    }
    int m = 1;
    while (m < C) m <<= 1;
    for (int i = C + t; i < m; i += VS_NT) keys[i] = 0;
    __syncthreads();
    for (int size = 2; size <= m; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = t; i < m; i += VS_NT) {
                const int j = i ^ stride;
                if (j > i) {
                    const unsigned long long a = keys[i], b = keys[j];
                    if ((i & size) == 0 ? a < b : a > b) { keys[i] = b; keys[j] = a; }
                }
            }
            __syncthreads();
        }
    const bool cut = top_p > 0.0 && top_p < 1.0;
    if (!(temp > 0.0) || (top_k == 0 && cut)) {                // greedy: the first; a nucleus row: the host's statistics
        if (t == 0) out[r] = temp > 0.0 ? -1 : (long long)(0xFFFFFFFFull - (keys[0] & 0xFFFFFFFFull));
        return;
    }
    const int width = (count > 0 && count < C) ? count : C;
    const int kk = min(max(top_k != 0 ? min(top_k, width) : width, 1), 1024);
    const double tt = temp > 1e-6 ? temp : 1e-6;
    const double s0 = (double)vs_value(keys[0]) / tt;
    const double floor_ = s0 + (min_p > 0.0 ? log(min_p) : -INFINITY);

    // every thread its own candidates: weights, one running sum, scores, then the best of all, the first of a tie
    if (cut) {
        for (int j = t; j < kk; j += VS_NT) work[j] = exp((double)vs_value(keys[j]) / tt - s0);
        __syncthreads();
    }
    if (t == 0) {
        int keep = kk;
        if (cut) {
            const double total = vs_pairwise<3>(work, kk);
            double cum = 0.0;
            int below = 0;
            for (int j = 0; j < kk; j++) {
                cum += work[j] / total;
                if (cum < top_p) below++;
            }
            keep = below + 1;
        }
        s_keep = keep < kk ? keep : kk;
    }
    __syncthreads();
    const int lim = s_keep;
    double score = -INFINITY;
    int best = 0;                                              // no score above -inf: the first, as the walk leaves it
    bool nan0 = false;
    for (int j = t; j < lim; j += VS_NT) {
        double x = (double)vs_value(keys[j]) / tt;
        if (min_p > 0.0 && x < floor_) continue;
        x -= log(-log(vs_uniform(seed, (unsigned long long)(pos0 + r), 0xFFFFFFFFull - (keys[j] & 0xFFFFFFFFull))));
        if (j == 0) nan0 = !(x == x);                          // nothing beats a first score that is NaN
        if (x > score) { score = x; best = j; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const double x = __shfl_xor_sync(0xFFFFFFFFu, score, o);
        const int b = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        if (x > score || (x == score && b < best)) { score = x; best = b; }
    }
    if (lane == 0) { work[t >> 5] = score; keys[1024 + (t >> 5)] = (unsigned long long)best; }
    __syncthreads();
    if (t != 0) return;
    for (int w = 1; w < VS_NT / 32; ++w) {
        const int b = (int)keys[1024 + w];
        if (work[w] > score || (work[w] == score && b < best)) { score = work[w]; best = b; }
    }
    if (nan0 || !(score > -INFINITY)) best = 0;
    out[r] = (long long)(0xFFFFFFFFull - (keys[best] & 0xFFFFFFFFull));
}
