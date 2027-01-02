// DeepSeek-V4.1 keyed sampling, device part; --fmad=false: torch rounds v / t, the subtraction and exp separately.

// stats: per-row (m, s) in float64, sum order not torch's (the keep-count guard absorbs it); pack: [vals, cols + id0].

#include <cstdint>
#include "common/qmm_frag.cuh"

namespace dsv41_sampling {

constexpr int NT = 1024;

__device__ __forceinline__ double warp_max(double v) {
    for (int o = 16; o > 0; o >>= 1) {
        const double u = __shfl_xor_sync(0xFFFFFFFFu, v, o);
        v = u > v ? u : v;
    }
    return v;
}

__device__ __forceinline__ double warp_sum(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// One CTA a row: rows [rows, C] fp32 (row stride ld), out float64 [rows, 2].
__global__ void __launch_bounds__(NT) stats_kernel(const float* lg, long long ld, int C, double t,
                                                   double* __restrict__ out) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    __shared__ double red[NT / 32];
    __shared__ double s_m;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* row = lg + (long long)blockIdx.x * ld;
    double m = -__longlong_as_double(0x7FF0000000000000LL);   // -inf
    for (int c = tid; c < C; c += NT) {
        const double v = (double)row[c];
        m = v > m ? v : m;
    }
    m = warp_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (warp == 0) {
        double v = red[lane];
        v = warp_max(v);
        if (lane == 0) s_m = v;
    }
    __syncthreads();
    const double mx = s_m;
    const double mt = mx / t;                                  // (m / t)[:, None]
    double s = 0.0;
    for (int c = tid; c < C; c += NT) s += exp((double)row[c] / t - mt);
    s = warp_sum(s);
    __syncthreads();                                           // red is reused
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (warp == 0) {
        double v = red[lane];
        v = warp_sum(v);
        if (lane == 0) {
            out[2 * (long long)blockIdx.x] = mx;
            out[2 * (long long)blockIdx.x + 1] = v;
        }
    }
}

// One CTA a row: vals fp32 [rows, k], cols int64 [rows, k] -> out fp32 [rows, 2k].
__global__ void __launch_bounds__(256) pack_kernel(const float* vals, const long long* cols,
                                                   int k, int id0, float* __restrict__ out) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const long long r = blockIdx.x;
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        out[r * 2 * k + j] = vals[r * k + j];
        out[r * 2 * k + k + j] = __int_as_float((int)cols[r * k + j] + id0);
    }
}

}  // namespace dsv41_sampling

// Split stats: same (m, s) as stats_kernel, sum in fixed chunk order; max, sum per chunk, fin adds chunks in order.
namespace dsv41_sampling_split {

constexpr int NT = 256;

__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) {
        const float u = __shfl_xor_sync(0xFFFFFFFFu, v, o);
        v = u > v ? u : v;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = lane < NT / 32 ? red[lane] : -__int_as_float(0x7F800000);
    for (int o = 16; o > 0; o >>= 1) {
        const float u = __shfl_xor_sync(0xFFFFFFFFu, v, o);
        v = u > v ? u : v;
    }
    return v;                                                  // valid in warp 0
}

// the row's max from its chunk maxima, every thread
__device__ __forceinline__ float row_max(const float* pm, int chunks) {
    float m = -__int_as_float(0x7F800000);
    for (int j = 0; j < chunks; ++j) m = pm[j] > m ? pm[j] : m;
    return m;
}

}  // namespace dsv41_sampling_split

extern "C" __global__ void __launch_bounds__(dsv41_sampling_split::NT)
dsv41_sampling_stats_max(const float* lg, long long ld, int C, int chunk, float* __restrict__ pmax) {
    using namespace dsv41_sampling_split;
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    __shared__ float red[NT / 32];
    const float* row = lg + (long long)blockIdx.y * ld;
    const int c0 = blockIdx.x * chunk, c1 = min(C, c0 + chunk);
    float m = -__int_as_float(0x7F800000);
    for (int c = c0 + threadIdx.x; c < c1; c += NT) {
        const float v = row[c];
        m = v > m ? v : m;
    }
    m = block_max(m, red);
    if (threadIdx.x == 0) pmax[(long long)blockIdx.y * gridDim.x + blockIdx.x] = m;
}

extern "C" __global__ void __launch_bounds__(dsv41_sampling_split::NT)
dsv41_sampling_stats_sum(const float* lg, long long ld, int C, int chunk, double t,
                         const float* pmax, double* __restrict__ psum) {
    using namespace dsv41_sampling_split;
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    __shared__ double red[NT / 32];
    const int chunks = gridDim.x;
    const float* row = lg + (long long)blockIdx.y * ld;
    const double mt = (double)row_max(pmax + (long long)blockIdx.y * chunks, chunks) / t;
    const int c0 = blockIdx.x * chunk, c1 = min(C, c0 + chunk);
    double s = 0.0;
    for (int c = c0 + threadIdx.x; c < c1; c += NT) s += exp((double)row[c] / t - mt);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double v = 0.0;
        for (int w = 0; w < NT / 32; ++w) v += red[w];
        psum[(long long)blockIdx.y * chunks + blockIdx.x] = v;
    }
}

extern "C" __global__ void __launch_bounds__(32)
dsv41_sampling_stats_fin(const float* pmax, const double* psum, int chunks,
                         double* __restrict__ out) {
    using namespace dsv41_sampling_split;
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    if (threadIdx.x != 0) return;
    const long long i = blockIdx.x;
    double s = 0.0;
    for (int j = 0; j < chunks; ++j) s += psum[i * chunks + j];
    out[2 * i] = (double)row_max(pmax + i * chunks, chunks);
    out[2 * i + 1] = s;
}

// Device candidates use original-logit tie order; host verification owns every published choice.
namespace dsv41_sampling_gumbel {

constexpr int NT = 256;

__device__ __forceinline__ unsigned long long g_mix(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ double g_uniform(unsigned long long seed, unsigned long long pos, unsigned long long id) {
    unsigned long long x = g_mix(seed + 0x9E3779B97F4A7C15ull);
    x = g_mix(x ^ (pos * 0xD1B54A32D192ED03ull));
    x = g_mix(x ^ id);
    return (double)(x >> 11) * 0x1p-53 + 0x1p-54;
}

__device__ __forceinline__ bool better(double sa, unsigned long long ka, double sb, unsigned long long kb) {
    return ka != 0 && !isnan(sa) && (kb == 0 || sa > sb || (sa == sb && ka > kb));
}

}  // namespace dsv41_sampling_gumbel

extern "C" __global__ void __launch_bounds__(dsv41_sampling_gumbel::NT)
dsv41_sampling_gumbel_chunk_v2(const float* lg, long long ld, int C, int chunk, int id0,
                            const unsigned long long* bcast, double t,
                            double* __restrict__ pscore, unsigned long long* __restrict__ pid) {
    using namespace dsv41_sampling_gumbel;
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    __shared__ double red_s[NT / 32];
    __shared__ unsigned long long red_i[NT / 32];
    __shared__ unsigned int red_bad[NT / 32];
    const int r = blockIdx.y;
    const float* row = lg + (long long)r * ld;
    const int c0 = blockIdx.x * chunk, c1 = min(C, c0 + chunk);
    const unsigned long long seed = bcast[0];
    const unsigned long long p = bcast[1 + r];
    const double tt = t > 1e-6 ? t : 1e-6;
    double best_s = -__longlong_as_double(0x7FF0000000000000LL);
    unsigned long long best_id = 0;
    unsigned int bad = 0;
    for (int c = c0 + threadIdx.x; c < c1; c += NT) {
        const unsigned int id = (unsigned int)(id0 + c);
        const double u = g_uniform(seed, p, (unsigned long long)id);
        const double sc = (double)row[c] / tt - log(-log(u));
        bad |= !isfinite(row[c]) || !isfinite(sc);
        const unsigned int bits = __float_as_uint(row[c] + 0.0f);
        const unsigned int mono = (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
        const unsigned long long order = ((unsigned long long)mono << 32) | (0xFFFFFFFFu - id);
        if (better(sc, order, best_s, best_id)) {
            best_s = sc;
            best_id = order;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const double os = __shfl_xor_sync(0xFFFFFFFFu, best_s, o);
        const unsigned long long oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, o);
        bad |= __shfl_xor_sync(0xFFFFFFFFu, bad, o);
        if (better(os, oi, best_s, best_id)) {
            best_s = os;
            best_id = oi;
        }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) {
        red_s[warp] = best_s;
        red_i[warp] = best_id;
        red_bad[warp] = bad;
    }
    __syncthreads();
    if (warp == 0) {
        best_s = lane < NT / 32 ? red_s[lane] : -__longlong_as_double(0x7FF0000000000000LL);
        best_id = lane < NT / 32 ? red_i[lane] : 0;
        bad = lane < NT / 32 ? red_bad[lane] : 0;
        for (int o = 16; o > 0; o >>= 1) {
            const double os = __shfl_xor_sync(0xFFFFFFFFu, best_s, o);
            const unsigned long long oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, o);
            bad |= __shfl_xor_sync(0xFFFFFFFFu, bad, o);
            if (better(os, oi, best_s, best_id)) {
                best_s = os;
                best_id = oi;
            }
        }
        if (lane == 0) {
            const long long idx = (long long)r * gridDim.x + blockIdx.x;
            pscore[idx] = best_s;
            pid[idx] = bad ? 0 : best_id;
        }
    }
}

extern "C" __global__ void __launch_bounds__(32)
dsv41_sampling_gumbel_fin_v2(const double* pscore, const unsigned long long* pid, int chunks,
                          double* __restrict__ out) {
    using namespace dsv41_sampling_gumbel;
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    if (threadIdx.x != 0) return;
    const long long r = blockIdx.x;
    double best_s = -__longlong_as_double(0x7FF0000000000000LL);
    unsigned long long best_id = 0;
    unsigned int bad = 0;
    for (int j = 0; j < chunks; ++j) {
        const double sc = pscore[r * chunks + j];
        const unsigned long long id = pid[r * chunks + j];
        bad |= id == 0 || !isfinite(sc);
        if (better(sc, id, best_s, best_id)) {
            best_s = sc;
            best_id = id;
        }
    }
    out[2 * r] = best_s;
    out[2 * r + 1] = __longlong_as_double((long long)(bad ? 0 : best_id));
}
