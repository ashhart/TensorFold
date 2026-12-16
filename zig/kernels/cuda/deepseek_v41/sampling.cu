// DeepSeek-V4.1 keyed sampling, device part; --fmad=false: torch rounds v / t, the subtraction and exp separately.

// stats: per-row (m, s) in float64, sum order not torch's (the keep-count guard absorbs it); pack: [vals, cols + id0].

#include <cstdint>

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
__global__ void __launch_bounds__(NT) stats_kernel(const float* __restrict__ lg, long long ld, int C, double t,
                                                   double* __restrict__ out) {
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
__global__ void __launch_bounds__(256) pack_kernel(const float* __restrict__ vals, const long long* __restrict__ cols,
                                                   int k, int id0, float* __restrict__ out) {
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
dsv41_sampling_stats_max(const float* __restrict__ lg, long long ld, int C, int chunk, float* __restrict__ pmax) {
    using namespace dsv41_sampling_split;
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
dsv41_sampling_stats_sum(const float* __restrict__ lg, long long ld, int C, int chunk, double t,
                         const float* __restrict__ pmax, double* __restrict__ psum) {
    using namespace dsv41_sampling_split;
    __shared__ double red[NT / 32];
    const int chunks = gridDim.x;
    const float* row = lg + (long long)blockIdx.y * ld;
    const double mt = (double)row_max(pmax + (long long)blockIdx.y * chunks, chunks) / t;
    const int c0 = blockIdx.x * chunk, c1 = min(C, c0 + chunk);
    double s = 0.0;
    for (int c = c0 + threadIdx.x; c < c1; c += NT) {
        const double arg = (double)row[c] / t - mt;
        if (arg >= -746.0) s += exp(arg);
    }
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
dsv41_sampling_stats_fin(const float* __restrict__ pmax, const double* __restrict__ psum, int chunks,
                         double* __restrict__ out) {
    using namespace dsv41_sampling_split;
    if (threadIdx.x != 0) return;
    const long long i = blockIdx.x;
    double s = 0.0;
    for (int j = 0; j < chunks; ++j) s += psum[i * chunks + j];
    out[2 * i] = (double)row_max(pmax + i * chunks, chunks);
    out[2 * i + 1] = s;
}

// GPU exact keyed Gumbel-Max (full-vocab T>0, top_k=0, top_p>=1) and GPU nucleus choose (T>0, top_k=0, 0<top_p<1).
// Compiled with --fmad=false, matching lanes/sampling.zig and serve/sampling.zig bit for bit.
namespace dsv41_sampling_gpu {

constexpr int NT = 256;
constexpr int NUC_MAX = 2048;

struct GumbelRowParam {
    unsigned long long seed;
    unsigned long long pos;
    double temp;
    double min_p;
};

struct NucleusRowParam {
    unsigned long long seed;
    unsigned long long pos;
    double temp;
    double top_p;
    double min_p;
    int count;
    int pad_;
};

struct GumbelPair {
    double score;
    unsigned long long key;
};

__device__ __forceinline__ unsigned long long gb_mix(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ unsigned long long gb_key_base(unsigned long long seed, unsigned long long pos) {
    unsigned long long x = gb_mix(seed + 0x9E3779B97F4A7C15ull);
    return gb_mix(x ^ (pos * 0xD1B54A32D192ED03ull));
}

__device__ __forceinline__ double gb_uniform(unsigned long long base, unsigned long long id) {
    unsigned long long x = gb_mix(base ^ id);
    return (double)(x >> 11) * 0x1p-53 + 0x1p-54;
}

__device__ __forceinline__ unsigned long long gb_logit_key(float v, unsigned int id) {
    const unsigned int bits = __float_as_uint(v + 0.0f);
    const unsigned int mono = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return ((unsigned long long)mono << 32) | (0xFFFFFFFFull - (unsigned long long)id);
}

__device__ __forceinline__ float gb_key_val(unsigned long long k) {
    const unsigned int mono = (unsigned int)(k >> 32);
    return __uint_as_float((mono & 0x80000000u) ? (mono & 0x7FFFFFFFu) : ~mono);
}

__device__ __forceinline__ bool gb_better(double sc_a, unsigned long long key_a, bool has_a,
                                          double sc_b, unsigned long long key_b, bool has_b) {
    if (!has_a) return false;
    if (!has_b) return true;
    return (sc_a > sc_b) || (sc_a == sc_b && key_a > key_b);
}

struct DraftChainSlot {
    unsigned long long seed;
    unsigned long long pos0;
    int anchor;
    int top_k;
    int sampled;
    int _pad;
    double temp;
    double top_p;
    double min_p;
};

struct EmcProposal {
    int draft_tok;         // -1 if no draft (bonus/plain row)
    int keep;              // 0..128 nonzero entries in q (ids sorted ascending)
    double q_chosen;       // exact FP64 q(draft_tok)
    int ids[128];          // sorted ascending token IDs in supp(q)
    double probs[128];     // exact FP64 q(ids[j])
};

constexpr unsigned long long EMC_DRAFT_SALT = 0xA5A5A5A55A5A5A5Aull;
constexpr unsigned long long EMC_ACC_SALT   = 0x517CC1B727220A95ull;
constexpr unsigned long long EMC_RES_SALT   = 0x94D049BB133111EBull;

__device__ __forceinline__ double emc_lookup_q(const int* __restrict__ qids, const double* __restrict__ qprobs,
                                               int qkeep, int id) {
    int lo = 0, hi = qkeep;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const int v = qids[mid];
        if (v < id) lo = mid + 1;
        else hi = mid;
    }
    return (lo < qkeep && qids[lo] == id) ? qprobs[lo] : 0.0;
}

__device__ __forceinline__ bool gb_beneath(double d, double u, double x, double lead) {
    if (!(u > 0.0 && u < 1.0)) return false;
    if (!(fabs(x) <= 1e6 && fabs(lead) <= 1e6)) return false;
    if (d >= 38.0) return true;
    if (d >= 16.0) return u < 0.9999998;
    if (d >= 8.0)  return u < 0.9994;
    if (d >= 4.0)  return u < 0.97;
    if (d >= 2.0)  return u < 0.80;
    if (d >= 1.0)  return u < 0.54;
    return false;
}

struct GumbelTop3 {
    GumbelPair p[3];
};

__device__ __forceinline__ void gb_top3_init(double (&sc)[3], unsigned long long (&key)[3], bool (&has)[3]) {
    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        sc[i] = neg_inf;
        key[i] = 0ull;
        has[i] = false;
    }
}

__device__ __forceinline__ void gb_top3_insert(double (&sc)[3], unsigned long long (&key)[3], bool (&has)[3],
                                               double vsc, unsigned long long vkey, bool vhas) {
    if (!vhas) return;
    if ((has[0] && vkey == key[0]) || (has[1] && vkey == key[1]) || (has[2] && vkey == key[2])) return;
    if (gb_better(vsc, vkey, true, sc[0], key[0], has[0])) {
        sc[2] = sc[1]; key[2] = key[1]; has[2] = has[1];
        sc[1] = sc[0]; key[1] = key[0]; has[1] = has[0];
        sc[0] = vsc;   key[0] = vkey;   has[0] = true;
    } else if (gb_better(vsc, vkey, true, sc[1], key[1], has[1])) {
        sc[2] = sc[1]; key[2] = key[1]; has[2] = has[1];
        sc[1] = vsc;   key[1] = vkey;   has[1] = true;
    } else if (gb_better(vsc, vkey, true, sc[2], key[2], has[2])) {
        sc[2] = vsc;   key[2] = vkey;   has[2] = true;
    }
}

__device__ __forceinline__ unsigned int gb_bf16_key32(float v, unsigned int col) {
    const unsigned int bits = __float_as_uint(v + 0.0f);
    const unsigned int b16 = bits >> 16;
    const unsigned int mono16 = (b16 & 0x8000u) ? ((~b16) & 0xFFFFu) : (b16 | 0x8000u);
    return (mono16 << 16) | (0xFFFFu - (col & 0xFFFFu));
}

__device__ __forceinline__ float nuc_packed_max(const float* wrow, int compact) {
    return compact ? __uint_as_float(__float_as_uint(wrow[0]) & 0xFFFF0000u) : wrow[0];
}

__device__ __forceinline__ const double* nuc_packed_stats(const float* wrow, int k, int compact) {
    return reinterpret_cast<const double*>(wrow + (compact ? k : 2 * k));
}

__device__ __forceinline__ unsigned long long nuc_packed_key(const float* wrow, int w, int j, int k, int compact, int lo1) {
    if (compact) {
        const unsigned int rec = __float_as_uint(wrow[j]);
        const float val = __uint_as_float(rec & 0xFFFF0000u);
        const unsigned int gid = (unsigned int)((w == 0 ? 0 : lo1) + (rec & 0xFFFFu));
        return gb_logit_key(val, gid);
    }
    const int lid = __float_as_int(wrow[k + j]);
    return (lid >= 0) ? gb_logit_key(wrow[j], (unsigned int)lid) : 0ull;
}

__device__ __forceinline__ float gb_bf16_to_f32(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

}  // namespace dsv41_sampling_gpu

// Reduce per-rank chunk maxima (from dsv41_sampling_stats_max) to one float per row.
extern "C" __global__ void __launch_bounds__(32)
dsv41_sampling_max_fin(const float* __restrict__ pmax, int chunks, float* __restrict__ out) {
    if (threadIdx.x != 0) return;
    const long long i = blockIdx.x;
    float m = -__int_as_float(0x7F800000);
    for (int j = 0; j < chunks; ++j) {
        const float v = pmax[i * chunks + j];
        if (v > m) m = v;
    }
    out[i] = m;
}

// Merge gathered per-rank row maxima [W][rows] into global_max[rows].
extern "C" __global__ void __launch_bounds__(32)
dsv41_sampling_max_merge(const float* __restrict__ gmax, int W, int rows, float* __restrict__ out) {
    if (threadIdx.x != 0) return;
    const long long r = blockIdx.x;
    float m = -__int_as_float(0x7F800000);
    for (int w = 0; w < W; ++w) {
        const float v = gmax[(long long)w * rows + r];
        if (v > m) m = v;
    }
    out[r] = m;
}

// Split full-vocab Gumbel-Max across all SMs: grid=(chunks, rows, 1), block=256.
// Writes GumbelPair { score, key } to part[row * chunks + chunk_idx].
extern "C" __global__ void __launch_bounds__(dsv41_sampling_gpu::NT)
dsv41_sampling_gumbel_chunk(const float* __restrict__ lg, long long ld, int C, int chunk, int id0,
                            const dsv41_sampling_gpu::GumbelRowParam* __restrict__ params,
                            const float* __restrict__ global_max,
                            dsv41_sampling_gpu::GumbelPair* __restrict__ part) {
    using namespace dsv41_sampling_gpu;
    __shared__ double s_sc[NT / 32];
    __shared__ unsigned long long s_key[NT / 32];
    __shared__ int s_has[NT / 32];

    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const GumbelRowParam pr = params[r];
    const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;
    const bool use_minp = (pr.min_p > 0.0 && global_max != nullptr);
    const double floor_val = use_minp ? ((double)global_max[r] / tt + log(pr.min_p))
                                      : -__longlong_as_double(0x7FF0000000000000LL);
    const unsigned long long base = gb_key_base(pr.seed, pr.pos);

    const float* row = lg + (long long)r * ld;
    const int c0 = blockIdx.x * chunk;
    const int c1 = min(C, c0 + chunk);

    double best_sc = -__longlong_as_double(0x7FF0000000000000LL);
    unsigned long long best_key = 0ull;
    bool best_has = false;

    // Fast register-only path for chunk <= 8*NT (default chunk=2048, NT=256 => exactly 8 elements/thread):
    // Evaluate the max-logit element first to seed a tight warp-wide lower bound, skipping >98% of fp64 logs.
    if (chunk <= 8 * NT) {
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f, v4 = 0.f, v5 = 0.f, v6 = 0.f, v7 = 0.f;
        unsigned int mask = 0u;
        int best_local = -1;
        double max_x = -__longlong_as_double(0x7FF0000000000000LL);
        auto load_slot = [&](int slot, float& dst) {
            const int c = c0 + tid + slot * NT;
            if (c < c1) {
                const float vf = row[c];
                const double x = (double)vf / tt;
                if (!use_minp || x >= floor_val) {
                    dst = vf;
                    mask |= (1u << slot);
                    if (best_local < 0 || x > max_x) {
                        max_x = x;
                        best_local = slot;
                    }
                }
            }
        };
        load_slot(0, v0); load_slot(1, v1); load_slot(2, v2); load_slot(3, v3);
        load_slot(4, v4); load_slot(5, v5); load_slot(6, v6); load_slot(7, v7);
        if (best_local >= 0) {
            const float vf = (best_local == 0) ? v0 : (best_local == 1) ? v1 : (best_local == 2) ? v2 : (best_local == 3) ? v3 :
                             (best_local == 4) ? v4 : (best_local == 5) ? v5 : (best_local == 6) ? v6 : v7;
            const int c = c0 + tid + best_local * NT;
            const double x = (double)vf / tt;
            const unsigned int id = (unsigned int)(id0 + c);
            const double sc = x - log(-log(gb_uniform(base, (unsigned long long)id)));
            const unsigned long long k = gb_logit_key(vf, id);
            best_sc = sc;
            best_key = k;
            best_has = true;
        }
        double thresh = best_sc;
        for (int o = 16; o > 0; o >>= 1) {
            const double osc = __shfl_xor_sync(0xFFFFFFFFu, thresh, o);
            if (osc > thresh) thresh = osc;
        }
        const bool has_thresh = (thresh > -__longlong_as_double(0x7FF0000000000000LL));
        auto eval_slot = [&](int slot, float vf) {
            if (!(mask & (1u << slot)) || slot == best_local) return;
            const int c = c0 + tid + slot * NT;
            const double x = (double)vf / tt;
            const unsigned int id = (unsigned int)(id0 + c);
            const double u = gb_uniform(base, (unsigned long long)id);
            const double bound = (best_has && best_sc > thresh) ? best_sc : thresh;
            if (has_thresh && gb_beneath(bound - x, u, x, bound)) return;
            const double sc = x - log(-log(u));
            const unsigned long long k = gb_logit_key(vf, id);
            if (gb_better(sc, k, true, best_sc, best_key, best_has)) {
                best_sc = sc;
                best_key = k;
                best_has = true;
            }
        };
        eval_slot(0, v0); eval_slot(1, v1); eval_slot(2, v2); eval_slot(3, v3);
        eval_slot(4, v4); eval_slot(5, v5); eval_slot(6, v6); eval_slot(7, v7);
    } else {
        for (int c = c0 + tid; c < c1; c += NT) {
            const float vf = row[c];
            const double x = (double)vf / tt;
            if (use_minp && x < floor_val) continue;
            const unsigned int id = (unsigned int)(id0 + c);
            const double u = gb_uniform(base, (unsigned long long)id);
            if (best_has && gb_beneath(best_sc - x, u, x, best_sc)) continue;
            const double sc = x - log(-log(u));
            const unsigned long long k = gb_logit_key(vf, id);
            if (gb_better(sc, k, true, best_sc, best_key, best_has)) {
                best_sc = sc;
                best_key = k;
                best_has = true;
            }
        }
    }

    for (int o = 16; o > 0; o >>= 1) {
        const double osc = __shfl_xor_sync(0xFFFFFFFFu, best_sc, o);
        const unsigned long long okey = __shfl_xor_sync(0xFFFFFFFFu, best_key, o);
        const int ohas = __shfl_xor_sync(0xFFFFFFFFu, best_has ? 1 : 0, o);
        if (gb_better(osc, okey, ohas != 0, best_sc, best_key, best_has)) {
            best_sc = osc;
            best_key = okey;
            best_has = true;
        }
    }
    if (lane == 0) {
        s_sc[warp] = best_sc;
        s_key[warp] = best_key;
        s_has[warp] = best_has ? 1 : 0;
    }
    __syncthreads();

    if (warp == 0) {
        double wsc = (lane < NT / 32) ? s_sc[lane] : -__longlong_as_double(0x7FF0000000000000LL);
        unsigned long long wkey = (lane < NT / 32) ? s_key[lane] : 0ull;
        bool whas = (lane < NT / 32) ? (s_has[lane] != 0) : false;
        for (int o = 16; o > 0; o >>= 1) {
            const double osc = __shfl_xor_sync(0xFFFFFFFFu, wsc, o);
            const unsigned long long okey = __shfl_xor_sync(0xFFFFFFFFu, wkey, o);
            const int ohas = __shfl_xor_sync(0xFFFFFFFFu, whas ? 1 : 0, o);
            if (gb_better(osc, okey, ohas != 0, wsc, wkey, whas)) {
                wsc = osc;
                wkey = okey;
                whas = true;
            }
        }
        if (lane == 0) {
            const long long idx = (long long)r * gridDim.x + blockIdx.x;
            part[idx].score = whas ? wsc : -__longlong_as_double(0x7FF0000000000000LL);
            part[idx].key = whas ? wkey : 0ull;
        }
    }
}

// Finalize per-rank chunk winners into local_best[rows] (16 B per row, ready for 2*rows f64 allGather).
extern "C" __global__ void __launch_bounds__(32)
dsv41_sampling_gumbel_fin(const dsv41_sampling_gpu::GumbelPair* __restrict__ part, int chunks,
                          dsv41_sampling_gpu::GumbelPair* __restrict__ out) {
    using namespace dsv41_sampling_gpu;
    if (threadIdx.x != 0) return;
    const long long r = blockIdx.x;
    const GumbelPair* row = part + r * chunks;
    double best_sc = row[0].score;
    unsigned long long best_key = row[0].key;
    bool best_has = (best_key != 0ull) || (best_sc > -__longlong_as_double(0x7FF0000000000000LL));
    for (int j = 1; j < chunks; ++j) {
        const double sc = row[j].score;
        const unsigned long long k = row[j].key;
        const bool has = (k != 0ull) || (sc > -__longlong_as_double(0x7FF0000000000000LL));
        if (gb_better(sc, k, has, best_sc, best_key, best_has)) {
            best_sc = sc;
            best_key = k;
            best_has = true;
        }
    }
    out[r].score = best_sc;
    out[r].key = best_key;
}

// Merge gathered [W][rows] GumbelPairs into chosen token ids [rows] (int64).
extern "C" __global__ void __launch_bounds__(32)
dsv41_sampling_gumbel_merge(const dsv41_sampling_gpu::GumbelPair* __restrict__ gathered, int W, int rows,
                            long long* __restrict__ out) {
    using namespace dsv41_sampling_gpu;
    if (threadIdx.x != 0) return;
    const long long r = blockIdx.x;
    double best_sc = gathered[r].score;
    unsigned long long best_key = gathered[r].key;
    bool best_has = (best_key != 0ull) || (best_sc > -__longlong_as_double(0x7FF0000000000000LL));
    for (int w = 1; w < W; ++w) {
        const GumbelPair p = gathered[(long long)w * rows + r];
        const bool has = (p.key != 0ull) || (p.score > -__longlong_as_double(0x7FF0000000000000LL));
        if (gb_better(p.score, p.key, has, best_sc, best_key, best_has)) {
            best_sc = p.score;
            best_key = p.key;
            best_has = true;
        }
    }
    out[r] = (long long)(0xFFFFFFFFull - (best_key & 0xFFFFFFFFull));
}

// Exact GPU nucleus choose (T>0, top_k=0, 0<top_p<1) from gathered [W][n][2k] + stats [W][n][2].
// Writes out_dev[r] (always valid token id for speculative after_sample) and out_status[r] (token id, or -1 if wholeRow fallback needed).
extern "C" __global__ void __launch_bounds__(dsv41_sampling_gpu::NT)
dsv41_sampling_nucleus_choose(const float* __restrict__ g, const double* __restrict__ stats,
                              int W, int n, int k,
                              const dsv41_sampling_gpu::NucleusRowParam* __restrict__ params,
                              long long* __restrict__ out_dev,
                              long long* __restrict__ out_status) {
    using namespace dsv41_sampling_gpu;
    __shared__ unsigned long long keys[NUC_MAX];
    __shared__ double s_w[NUC_MAX];
    __shared__ double s_z, s_s0;
    __shared__ int s_keep, s_ok_init;
    __shared__ double s_sc[NT / 32];
    __shared__ int s_idx[NT / 32];

    const int r = blockIdx.x;
    const int t = threadIdx.x;
    const int C = W * k;
    if (C > NUC_MAX) {
        if (t == 0) { out_dev[r] = 0; out_status[r] = -1; }
        return;
    }

    for (int i = t; i < C; i += NT) {
        const int w = i / k;
        const int j = i - w * k;
        const float* row = g + ((long long)w * n + r) * 2 * k;
        const unsigned int id = __float_as_uint(row[k + j]);
        keys[i] = gb_logit_key(row[j], id);
    }
    int m = 1;
    while (m < C) m <<= 1;
    for (int i = C + t; i < m; i += NT) keys[i] = 0ull;
    __syncthreads();

    for (int size = 2; size <= m; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = t; i < m; i += NT) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long a = keys[i], b = keys[j];
                    if (desc ? a < b : a > b) { keys[i] = b; keys[j] = a; }
                }
            }
            __syncthreads();
        }
    }

    const NucleusRowParam pr = params[r];
    const int n_cand = (pr.count > 0 && pr.count < C) ? pr.count : C;
    const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;

    if (t == 0) {
        const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
        double max_m = neg_inf;
        for (int w = 0; w < W; ++w) {
            const double sm = stats[2 * ((long long)w * n + r)];
            if (sm > max_m) max_m = sm;
        }
        double z = 0.0;
        for (int w = 0; w < W; ++w) {
            const double sm = stats[2 * ((long long)w * n + r)];
            const double ss = stats[2 * ((long long)w * n + r) + 1];
            if (sm != neg_inf) z += ss * exp(sm / tt - max_m / tt);
        }
        const double top = (double)gb_key_val(keys[0]);
        if (n_cand >= 2 && isfinite(top) && isfinite(z) && z > 0.0 && top == max_m) {
            s_z = z;
            s_s0 = top / tt;
            s_ok_init = 1;
        } else {
            s_ok_init = 0;
            s_keep = -1;
        }
    }
    __syncthreads();

    if (s_ok_init) {
        const double s0 = s_s0;
        for (int j = t; j < n_cand; j += NT) {
            const double x = (double)gb_key_val(keys[j]) / tt;
            s_w[j] = exp(x - s0);
        }
        __syncthreads();
        if (t == 0) {
            const double z = s_z;
            double cum = 0.0;
            int below = 0;
            bool ok = true;
            for (int j = 0; j < n_cand; ++j) {
                cum += s_w[j] / z;
                if (fabs(cum - pr.top_p) <= 1e-9) { ok = false; break; }
                if (cum < pr.top_p) {
                    below++;
                } else {
                    break;  // s_w[j]/z >= 0, so cum is non-decreasing and strictly > top_p + 1e-9
                }
            }
            int keep = -1;
            if (ok) {
                int kp = below + 1;
                if (kp < n_cand && gb_key_val(keys[kp - 1]) > gb_key_val(keys[n_cand - 1])) {
                    if (pr.min_p > 0.0) {
                        const double floor_val = s0 + log(pr.min_p);
                        int okc = 0;
                        for (int j = 0; j < kp; ++j) {
                            if ((double)gb_key_val(keys[j]) / tt >= floor_val) okc++;
                        }
                        if (okc < kp) kp = okc;
                    }
                    keep = kp > 1 ? kp : 1;
                }
            }
            s_keep = keep;
        }
    }
    __syncthreads();

    const int keep = s_keep;
    if (keep < 0) {
        if (t == 0) {
            out_dev[r] = (long long)(0xFFFFFFFFull - (keys[0] & 0xFFFFFFFFull));
            out_status[r] = -1;
        }
        return;
    }

    const unsigned long long base = gb_key_base(pr.seed, pr.pos);
    double best_sc = -__longlong_as_double(0x7FF0000000000000LL);
    int best_j = keep;
    for (int j = t; j < keep; j += NT) {
        const unsigned long long kk = keys[j];
        const unsigned long long id = 0xFFFFFFFFull - (kk & 0xFFFFFFFFull);
        const double sc = (double)gb_key_val(kk) / tt - log(-log(gb_uniform(base, id)));
        if (best_j == keep || sc > best_sc || (sc == best_sc && j < best_j)) {
            best_sc = sc;
            best_j = j;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const double osc = __shfl_xor_sync(0xFFFFFFFFu, best_sc, o);
        const int oj = __shfl_xor_sync(0xFFFFFFFFu, best_j, o);
        if (oj < keep && (best_j == keep || osc > best_sc || (osc == best_sc && oj < best_j))) {
            best_sc = osc;
            best_j = oj;
        }
    }
    const int lane = t & 31;
    const int warp = t >> 5;
    if (lane == 0) { s_sc[warp] = best_sc; s_idx[warp] = best_j; }
    __syncthreads();

    if (warp == 0) {
        double wsc = (lane < NT / 32) ? s_sc[lane] : -__longlong_as_double(0x7FF0000000000000LL);
        int wj = (lane < NT / 32) ? s_idx[lane] : keep;
        for (int o = 16; o > 0; o >>= 1) {
            const double osc = __shfl_xor_sync(0xFFFFFFFFu, wsc, o);
            const int oj = __shfl_xor_sync(0xFFFFFFFFu, wj, o);
            if (oj < keep && (wj == keep || osc > wsc || (osc == wsc && oj < wj))) {
                wsc = osc;
                wj = oj;
            }
        }
        if (lane == 0) {
            const long long tok = (long long)(0xFFFFFFFFull - (keys[wj] & 0xFFFFFFFFull));
            out_dev[r] = tok;
            out_status[r] = tok;
        }
    }
}

// Fast batched parallel nucleus pipeline (k <= 128, single combined RoCE allGather):
// 1. dsv41_sampling_nuc_top_part:  grid=(parts, n), block=256 -> top-k keys per partition (8*n CTAs across SMs).
// 2. dsv41_sampling_nuc_top_merge: grid=(n), block=512 -> bitonic sort into packed[r * row_stride + 0..2k-1], row_stride = 2k+4.
// 3. dsv41_sampling_stats_sum_fast: grid=(chunks, n), block=256 -> FP32 SFU expf sum reusing packed[r*row_stride] as exact row_max.
// 4. dsv41_sampling_stats_fin_pack: grid=(n), block=32 -> writes double (max, sum) into packed[r*row_stride + 2k..2k+3].
// 5. One RoCE allGather over n*(2k+4) floats.
// 6. dsv41_sampling_nucleus_choose_packed: exact FP64 nucleus choose with 1e-4 fallback guard (bit-identical to FP64 wholeRow).

extern "C" __global__ void __launch_bounds__(256)
dsv41_sampling_nuc_top_part(const float* __restrict__ lg, long long ld, int C, int k, int parts,
                            unsigned long long* __restrict__ part_keys) {
    using namespace dsv41_sampling_gpu;
    __shared__ int hist[256];
    __shared__ unsigned long long s_prefix, s_mask;
    __shared__ int s_need, s_done, s_n;
    const int tid = threadIdx.x;
    const int part = blockIdx.x;
    const int r = blockIdx.y;
    const float* row = lg + (long long)r * ld;
    const int chunk = (C + parts - 1) / parts;
    const int c0 = part * chunk;
    const int c1 = (c0 + chunk < C) ? (c0 + chunk) : C;
    const int n_part = c1 > c0 ? (c1 - c0) : 0;
    const int c = n_part < k ? n_part : k;
    unsigned long long* o = part_keys + ((long long)r * parts + part) * k;
    if (c == 0) {
        for (int i = tid; i < k; i += 256) o[i] = 0ull;
        return;
    }
    if (tid == 0) { s_prefix = 0; s_mask = 0; s_need = c; s_done = 0; }
    __syncthreads();
    for (int shift = 56; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const unsigned long long prefix = s_prefix, mask = s_mask;
        for (int i = c0 + tid; i < c1; i += 256) {
            const unsigned long long u = gb_logit_key(row[i], (unsigned int)i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int need = s_need, d = 255;
            for (; d > 0 && hist[d] < need; --d) need -= hist[d];
            s_need = need;
            s_prefix = prefix | ((unsigned long long)d << shift);
            s_mask = mask | (255ull << shift);
            s_done = hist[d] == need;
        }
        __syncthreads();
        if (s_done) break;
    }
    const unsigned long long prefix = s_prefix, mask = s_mask;
    if (tid == 0) s_n = 0;
    __syncthreads();
    for (int i = c0 + tid; i < c1; i += 256) {
        const unsigned long long u = gb_logit_key(row[i], (unsigned int)i);
        if ((u & mask) >= prefix) {
            const int at = atomicAdd(&s_n, 1);
            if (at < k) o[at] = u;
        }
    }
    for (int i = c + tid; i < k; i += 256) o[i] = 0ull;
}

// 0060: 4-pass 32-bit radix top-k for BF16-valued EXL3 target logits (C <= 65536, k <= 128).
extern "C" __global__ void __launch_bounds__(256)
dsv41_sampling_nuc_top_part_bf16(const float* __restrict__ lg, long long ld, int C, int k, int parts,
                                 unsigned int* __restrict__ part_keys) {
    using namespace dsv41_sampling_gpu;
    __shared__ int hist[256];
    __shared__ unsigned int s_prefix, s_mask;
    __shared__ int s_need, s_done, s_n;
    const int tid = threadIdx.x;
    const int part = blockIdx.x;
    const int r = blockIdx.y;
    const float* row = lg + (long long)r * ld;
    const int chunk = (C + parts - 1) / parts;
    const int c0 = part * chunk;
    const int c1 = (c0 + chunk < C) ? (c0 + chunk) : C;
    const int n_part = c1 > c0 ? (c1 - c0) : 0;
    const int c = n_part < k ? n_part : k;
    unsigned int* o = part_keys + ((long long)r * parts + part) * k;
    if (c == 0) {
        for (int i = tid; i < k; i += 256) o[i] = 0u;
        return;
    }
    if (tid == 0) { s_prefix = 0u; s_mask = 0u; s_need = c; s_done = 0; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const unsigned int prefix = s_prefix, mask = s_mask;
        for (int i = c0 + tid; i < c1; i += 256) {
            const unsigned int u = gb_bf16_key32(row[i], (unsigned int)i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int need = s_need, d = 255;
            for (; d > 0 && hist[d] < need; --d) need -= hist[d];
            s_need = need;
            s_prefix = prefix | ((unsigned int)d << shift);
            s_mask = mask | (255u << shift);
            s_done = hist[d] == need;
        }
        __syncthreads();
        if (s_done) break;
    }
    const unsigned int prefix = s_prefix, mask = s_mask;
    if (tid == 0) s_n = 0;
    __syncthreads();
    for (int i = c0 + tid; i < c1; i += 256) {
        const unsigned int u = gb_bf16_key32(row[i], (unsigned int)i);
        if ((u & mask) >= prefix) {
            const int at = atomicAdd(&s_n, 1);
            if (at < k) o[at] = u;
        }
    }
    for (int i = c + tid; i < k; i += 256) o[i] = 0u;
}

// 0060: 32-bit bitonic merge packing (bf16_bits << 16 | local_col) into 272 B/row (k=64 -> 64*4 + 16 B stats).
extern "C" __global__ void __launch_bounds__(512)
dsv41_sampling_nuc_top_merge_bf16(const float* __restrict__ lg, long long ld, int C, int k, int parts,
                                  const unsigned int* __restrict__ part_keys, float* __restrict__ out,
                                  int row_stride) {
    __shared__ unsigned int key_sh[1024];
    const int tid = threadIdx.x;
    const int r = blockIdx.x;
    const float* row = lg + (long long)r * ld;
    unsigned int* o = reinterpret_cast<unsigned int*>(out + (long long)r * row_stride);
    const int total = parts * k;
    int m = 1;
    while (m < total) m <<= 1;
    const unsigned int* pk = part_keys + (long long)r * total;
    for (int i = tid; i < m; i += blockDim.x) key_sh[i] = (i < total) ? pk[i] : 0u;
    __syncthreads();
    for (int size = 2; size <= m; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < m; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned int a = key_sh[i], b = key_sh[j];
                    if (desc ? a < b : a > b) { key_sh[i] = b; key_sh[j] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < k; i += blockDim.x) {
        const unsigned int col = 0xFFFFu - (key_sh[i] & 0xFFFFu);
        const unsigned int b16 = __float_as_uint(row[col] + 0.0f) & 0xFFFF0000u;
        o[i] = b16 | (col & 0xFFFFu);
    }
}

extern "C" __global__ void __launch_bounds__(512)
dsv41_sampling_nuc_top_merge(const float* __restrict__ lg, long long ld, int C, int k, int id0, int parts,
                             const unsigned long long* __restrict__ part_keys, float* __restrict__ out,
                             int row_stride) {
    __shared__ unsigned long long key_sh[1024];
    const int tid = threadIdx.x;
    const int r = blockIdx.x;
    const float* row = lg + (long long)r * ld;
    float* o = out + (long long)r * row_stride;
    const int total = parts * k;
    int m = 1;
    while (m < total) m <<= 1;
    const unsigned long long* pk = part_keys + (long long)r * total;
    for (int i = tid; i < m; i += blockDim.x) key_sh[i] = (i < total) ? pk[i] : 0ull;
    __syncthreads();
    for (int size = 2; size <= m; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < m; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long a = key_sh[i], b = key_sh[j];
                    if (desc ? a < b : a > b) { key_sh[i] = b; key_sh[j] = a; }
                }
            }
            __syncthreads();
        }
    }
    const int c = C < k ? C : k;
    for (int i = tid; i < k; i += blockDim.x) {
        if (i < c) {
            const int col = (int)(0xFFFFFFFFull - (key_sh[i] & 0xFFFFFFFFull));
            o[i] = row[col];
            o[k + i] = __int_as_float(id0 + col);
        } else {
            o[i] = -__int_as_float(0x7F800000);
            o[k + i] = __int_as_float(-1);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
dsv41_sampling_stats_sum_fast(const float* __restrict__ lg, long long ld, int C, int chunk,
                              const float* __restrict__ packed, int row_stride,
                              const dsv41_sampling_gpu::NucleusRowParam* __restrict__ params,
                              double* __restrict__ psum, int compact) {
    using namespace dsv41_sampling_gpu;
    __shared__ double red[8];
    const int r = blockIdx.y;
    const int chunks = gridDim.x;
    const float* row = lg + (long long)r * ld;
    const float max_f = nuc_packed_max(packed + (long long)r * row_stride, compact);
    const double tt = params[r].temp > 1e-6 ? params[r].temp : 1e-6;
    const float inv_t = (float)(1.0 / tt);
    const int c0 = blockIdx.x * chunk;
    const int c1 = min(C, c0 + chunk);
    float s_f = 0.0f;
    if (isfinite(max_f)) {
        for (int c = c0 + threadIdx.x; c < c1; c += 256) {
            const float arg = (row[c] - max_f) * inv_t;
            if (arg >= -88.0f) s_f += expf(arg);
        }
    }
    double s = (double)s_f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double v = 0.0;
        for (int w = 0; w < 8; ++w) v += red[w];
        psum[(long long)r * chunks + blockIdx.x] = v;
    }
}

extern "C" __global__ void __launch_bounds__(32)
dsv41_sampling_stats_fin_pack(const double* __restrict__ psum, int chunks, float* __restrict__ packed,
                              int k, int row_stride, int compact) {
    using namespace dsv41_sampling_gpu;
    if (threadIdx.x != 0) return;
    const long long r = blockIdx.x;
    double s = 0.0;
    for (int j = 0; j < chunks; ++j) s += psum[r * chunks + j];
    float* row = packed + r * row_stride;
    double* st = reinterpret_cast<double*>(row + (compact ? k : 2 * k));
    st[0] = (double)nuc_packed_max(row, compact);
    st[1] = s;
}

extern "C" __global__ void __launch_bounds__(dsv41_sampling_gpu::NT)
dsv41_sampling_nucleus_choose_packed(const float* __restrict__ g, int W, int n, int k, int row_stride,
                                     const dsv41_sampling_gpu::NucleusRowParam* __restrict__ params,
                                     long long* __restrict__ out_dev,
                                     long long* __restrict__ out_status,
                                     int compact, int lo1) {
    using namespace dsv41_sampling_gpu;
    __shared__ unsigned long long keys[NUC_MAX];
    __shared__ double s_w[NUC_MAX];
    __shared__ double s_z, s_s0;
    __shared__ int s_keep, s_ok_init;
    __shared__ double s_sc[NT / 32];
    __shared__ int s_idx[NT / 32];

    const int r = blockIdx.x;
    const int t = threadIdx.x;
    const int C = W * k;
    if (C > NUC_MAX) {
        if (t == 0) { out_dev[r] = 0; out_status[r] = -1; }
        return;
    }

    for (int i = t; i < C; i += NT) {
        const int w = i / k;
        const int j = i - w * k;
        const float* row = g + ((long long)w * n + r) * row_stride;
        const unsigned long long kk = nuc_packed_key(row, w, j, k, compact, lo1);
        if (W == 2 && (k & (k - 1)) == 0) {
            keys[w == 0 ? j : (2 * k - 1 - j)] = kk;
        } else {
            keys[i] = kk;
        }
    }
    int m = 1;
    while (m < C) m <<= 1;
    for (int i = C + t; i < m; i += NT) keys[i] = 0ull;
    __syncthreads();

    if (W == 2 && (k & (k - 1)) == 0) {
        // Both rank-local top-k lists are already sorted descending; reversing rank 1 gives a 2k bitonic sequence (8 steps for k=128).
        for (int stride = k; stride > 0; stride >>= 1) {
            for (int i = t; i < 2 * k; i += NT) {
                const int j = i ^ stride;
                if (j > i) {
                    const unsigned long long a = keys[i], b = keys[j];
                    if (a < b) { keys[i] = b; keys[j] = a; }
                }
            }
            __syncthreads();
        }
    } else {
        for (int size = 2; size <= m; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int i = t; i < m; i += NT) {
                    const int j = i ^ stride;
                    if (j > i) {
                        const bool desc = (i & size) == 0;
                        const unsigned long long a = keys[i], b = keys[j];
                        if (desc ? a < b : a > b) { keys[i] = b; keys[j] = a; }
                    }
                }
                __syncthreads();
            }
        }
    }

    const NucleusRowParam pr = params[r];
    const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;
    __shared__ int s_cert;
    __shared__ unsigned long long s_cut;

    if (t == 0) {
        const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
        double max_m = neg_inf;
        unsigned long long cut = 0ull;
        for (int w = 0; w < W; ++w) {
            const float* wrow = g + ((long long)w * n + r) * row_stride;
            const double* st = nuc_packed_stats(wrow, k, compact);
            if (st[0] > max_m) max_m = st[0];
            const unsigned long long wk = nuc_packed_key(wrow, w, k - 1, k, compact, lo1);
            if (wk > cut) cut = wk;
        }
        double z = 0.0;
        for (int w = 0; w < W; ++w) {
            const double* st = nuc_packed_stats(g + ((long long)w * n + r) * row_stride, k, compact);
            if (st[0] != neg_inf) z += st[1] * exp(st[0] / tt - max_m / tt);
        }
        // Inclusive total-key certified prefix: every un-transmitted token in the vocab has key < cut.
        int lo = 0, hi = C;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (keys[mid] != 0ull && keys[mid] >= cut) lo = mid + 1;
            else hi = mid;
        }
        const int cert = lo;
        const double top = cert > 0 ? (double)gb_key_val(keys[0]) : neg_inf;
        s_cert = cert;
        s_cut = cut;
        if (cert >= 1 && isfinite(top) && isfinite(z) && z > 0.0 && top == max_m) {
            s_z = z;
            s_s0 = top / tt;
            s_ok_init = 1;
        } else {
            s_ok_init = 0;
            s_keep = -1;
        }
    }
    __syncthreads();

    if (s_ok_init) {
        const double s0 = s_s0;
        const int cert = s_cert;
        for (int j = t; j < cert; j += NT) {
            const double x = (double)gb_key_val(keys[j]) / tt;
            s_w[j] = exp(x - s0);
        }
        __syncthreads();
        if (t == 0) {
            const double z = s_z;
            double cum = 0.0;
            int below = 0;
            bool ok = true;
            bool crossed = false;
            for (int j = 0; j < cert; ++j) {
                cum += s_w[j] / z;
                // Wide 1e-4 guard absorbs FP32 SFU expf sum error (<2e-5 worst-case), falling back to Tier-2 FP64 or wholeRow.
                if (fabs(cum - pr.top_p) <= 1e-4) { ok = false; break; }
                if (cum < pr.top_p) {
                    below++;
                } else {
                    crossed = true;
                    break;
                }
            }
            int keep = -1;
            if (ok && (crossed || s_cut == 0ull)) {
                int kp = below + 1;
                if (kp > cert) kp = cert;
                if (pr.min_p > 0.0) {
                    const double floor_val = s0 + log(pr.min_p);
                    int okc = 0;
                    for (int j = 0; j < kp; ++j) {
                        if ((double)gb_key_val(keys[j]) / tt >= floor_val) okc++;
                    }
                    if (okc < kp) kp = okc;
                }
                keep = kp > 1 ? kp : 1;
            }
            s_keep = keep;
        }
    }
    __syncthreads();

    const int keep = s_keep;
    if (keep < 0) {
        if (t == 0) {
            out_dev[r] = (long long)(0xFFFFFFFFull - (keys[0] & 0xFFFFFFFFull));
            out_status[r] = -1;
        }
        return;
    }

    const unsigned long long base = gb_key_base(pr.seed, pr.pos);
    double best_sc = -__longlong_as_double(0x7FF0000000000000LL);
    int best_j = keep;
    for (int j = t; j < keep; j += NT) {
        const unsigned long long kk = keys[j];
        const unsigned long long id = 0xFFFFFFFFull - (kk & 0xFFFFFFFFull);
        const double sc = (double)gb_key_val(kk) / tt - log(-log(gb_uniform(base, id)));
        if (best_j == keep || sc > best_sc || (sc == best_sc && j < best_j)) {
            best_sc = sc;
            best_j = j;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const double osc = __shfl_xor_sync(0xFFFFFFFFu, best_sc, o);
        const int oj = __shfl_xor_sync(0xFFFFFFFFu, best_j, o);
        if (oj < keep && (best_j == keep || osc > best_sc || (osc == best_sc && oj < best_j))) {
            best_sc = osc;
            best_j = oj;
        }
    }
    const int lane = t & 31;
    const int warp = t >> 5;
    if (lane == 0) { s_sc[warp] = best_sc; s_idx[warp] = best_j; }
    __syncthreads();

    if (warp == 0) {
        double wsc = (lane < NT / 32) ? s_sc[lane] : -__longlong_as_double(0x7FF0000000000000LL);
        int wj = (lane < NT / 32) ? s_idx[lane] : keep;
        for (int o = 16; o > 0; o >>= 1) {
            const double osc = __shfl_xor_sync(0xFFFFFFFFu, wsc, o);
            const int oj = __shfl_xor_sync(0xFFFFFFFFu, wj, o);
            if (oj < keep && (wj == keep || osc > wsc || (osc == wsc && oj < wj))) {
                wsc = osc;
                wj = oj;
            }
        }
        if (lane == 0) {
            const long long tok = (long long)(0xFFFFFFFFull - (keys[wj] & 0xFFFFFFFFull));
            out_dev[r] = tok;
            out_status[r] = tok;
        }
    }
}

// Native CUDA DSpark chain (replaces Triton _chain + 4 cuMemcpy2DAsync layout copies):
// grid = (S, 1, 1), block = (128, 1, 1); supports C = W*k <= 128, n <= 16, R <= 512.
// Compiled with --fmad=false, matching draft/dspark.zig & lanes/sampling.zig.
extern "C" __global__ void __launch_bounds__(128)
dsv41_draft_chain(const float* __restrict__ gathered, int W, int k, int n, int group, int S,
                  const unsigned short* __restrict__ w1, const unsigned short* __restrict__ w2,
                  const unsigned short* __restrict__ hid, const float* __restrict__ cw,
                  int D, int R, int has_conf,
                  const dsv41_sampling_gpu::DraftChainSlot* __restrict__ slots,
                  int* __restrict__ out_draft, float* __restrict__ out_conf, float* __restrict__ out_margin,
                  float alpha, float beta,
                  dsv41_sampling_gpu::EmcProposal* __restrict__ out_emc) {
    using namespace dsv41_sampling_gpu;
    __shared__ float s_w1[512];
    __shared__ float s_hp[16];
    __shared__ float s_z[128];
    __shared__ int s_id[128];
    __shared__ unsigned long long s_keys[128];
    __shared__ double s_prob[128];
    __shared__ float s_redf[4];
    __shared__ double s_redd[4];
    __shared__ unsigned long long s_redu[4];
    __shared__ int s_redi[4];
    __shared__ int s_keep, s_prev;
    __shared__ double s_zkeep;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int C = W * k;
    const DraftChainSlot pr = slots[s];

    // Group offset in gathered: match dspark_rows.zig::groups() balanced split exactly across all S=1..16.
    const int ng = (S + group - 1) / group;
    const int g_base = S / ng;
    const int g_extra = S % ng;
    int grp = 0;
    while (grp + 1 < ng && s >= (grp + 1) * g_base + ((grp + 1) < g_extra ? (grp + 1) : g_extra)) ++grp;
    const int g_start = grp * g_base + (grp < g_extra ? grp : g_extra);
    const int g_slots = g_base + (grp < g_extra ? 1 : 0);
    const int s_local = s - g_start;
    const int g_rows = g_slots * n;
    const float* region = gathered + (long long)g_start * n * 2 * k * W;

    // 1. Precompute hidden confidence dot products for all n rows in parallel (independent of chain).
    if (has_conf) {
        for (int i = 0; i < n; ++i) {
            const unsigned short* hrow = hid + ((long long)s * n + i) * D;
            float sum = 0.f;
            for (int t = tid; t < D; t += 128) sum += gb_bf16_to_f32(hrow[t]) * cw[t];
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
            if (lane == 0) s_redf[warp] = sum;
            __syncthreads();
            if (tid == 0) s_hp[i] = s_redf[0] + s_redf[1] + s_redf[2] + s_redf[3];
            __syncthreads();
        }
    }

    int prev = pr.anchor;
    const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;
    const bool want_emc_slot = (out_emc != nullptr) && pr.sampled && (pr.top_k == 0) && (pr.min_p <= 0.0);

    // 2. Sequential chain over i = 0 .. n-1.
    for (int i = 0; i < n; ++i) {
        const unsigned short* w1row = w1 + (long long)prev * R;
        for (int r = tid; r < R; r += 128) s_w1[r] = gb_bf16_to_f32(w1row[r]);
        __syncthreads();

        if (has_conf) {
            if (want_emc_slot && i > 0) {
                // Under EMC, keep conf[i>=1] strictly independent of prior drawn tokens d_0..d_{i-1}
                // so adaptive depth / skipping cannot condition on the draft RNG!
                if (tid == 0) {
                    out_conf[(long long)s * n + i] = (float)(1.0 / (1.0 + exp(-(double)s_hp[i])));
                }
            } else {
                float msum = 0.f;
                for (int r = tid; r < R; r += 128) msum += s_w1[r] * cw[D + r];
                for (int o = 16; o > 0; o >>= 1) msum += __shfl_xor_sync(0xFFFFFFFFu, msum, o);
                if (lane == 0) s_redf[warp] = msum;
                __syncthreads();
                if (tid == 0) {
                    const float acc = s_hp[i] + (s_redf[0] + s_redf[1] + s_redf[2] + s_redf[3]);
                    out_conf[(long long)s * n + i] = (float)(1.0 / (1.0 + exp(-(double)acc)));
                }
            }
        }

        // Warp-coalesced Markov bias: 1 warp per candidate, 16-byte uint4 loads across R=256 (512 B = 1 warp transaction).
        const int local_r = s_local * n + i;
        for (int c_idx = warp; c_idx < C; c_idx += 4) {
            const int w_rank = c_idx / k;
            const int j = c_idx - w_rank * k;
            const float* row_ptr = region + ((long long)w_rank * g_rows + local_r) * 2 * k;
            const float base_val = row_ptr[j];
            const int cid = __float_as_int(row_ptr[k + j]);
            if (cid < 0) {
                if (lane == 0) {
                    s_id[c_idx] = -1;
                    s_z[c_idx] = -__int_as_float(0x7F800000);
                }
            } else {
                const unsigned short* w2row = w2 + (long long)cid * R;
                float acc = 0.f;
                if (R == 256) {
                    const uint4 v4 = *reinterpret_cast<const uint4*>(w2row + lane * 8);
                    const unsigned short* h8 = reinterpret_cast<const unsigned short*>(&v4);
                    const int br = lane * 8;
#pragma unroll
                    for (int q = 0; q < 8; ++q) acc += s_w1[br + q] * gb_bf16_to_f32(h8[q]);
                } else {
                    for (int r = lane; r < R; r += 32) acc += s_w1[r] * gb_bf16_to_f32(w2row[r]);
                }
                for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
                if (lane == 0) {
                    s_id[c_idx] = cid;
                    s_z[c_idx] = (alpha == 1.0f && beta == 1.0f) ? (base_val + acc) : (alpha * base_val + beta * acc);
                }
            }
        }
        __syncthreads();

        if (!pr.sampled) {
            // Greedy: max by (value desc, id asc).
            unsigned long long my_key = (tid < C && s_id[tid] >= 0) ? gb_logit_key(s_z[tid], (unsigned int)s_id[tid]) : 0ull;
            for (int o = 16; o > 0; o >>= 1) {
                const unsigned long long ok = __shfl_xor_sync(0xFFFFFFFFu, my_key, o);
                if (ok > my_key) my_key = ok;
            }
            if (lane == 0) s_redu[warp] = my_key;
            __syncthreads();
            if (tid == 0) {
                unsigned long long bk = s_redu[0];
                if (s_redu[1] > bk) bk = s_redu[1];
                if (s_redu[2] > bk) bk = s_redu[2];
                if (s_redu[3] > bk) bk = s_redu[3];
                const int tok = (bk != 0ull) ? (int)(0xFFFFFFFFull - (bk & 0xFFFFFFFFull)) : prev;
                out_draft[(long long)s * n + i] = tok;
                if (out_margin) out_margin[(long long)s * n + i] = -1.f;
                if (out_emc) { out_emc[(long long)s * n + i].draft_tok = -1; out_emc[(long long)s * n + i].keep = 0; out_emc[(long long)s * n + i].q_chosen = 0.0; }
                s_prev = tok;
            }
            __syncthreads();
            prev = s_prev;
            continue;
        }

        // Sampled: sort <= 128 keys descending in SMEM, apply exact top_k / top_p / min_p, then keyed Gumbel-Max.
        s_keys[tid] = (tid < C && s_id[tid] >= 0) ? gb_logit_key(s_z[tid], (unsigned int)s_id[tid]) : 0ull;
        __syncthreads();
        for (int size = 2; size <= 128; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                const int j = tid ^ stride;
                if (j > tid) {
                    const bool desc = (tid & size) == 0;
                    const unsigned long long a = s_keys[tid], b = s_keys[j];
                    if (desc ? a < b : a > b) { s_keys[tid] = b; s_keys[j] = a; }
                }
                __syncthreads();
            }
        }

        // Count live candidates (sorted descending, zeros at tail).
        const int is_live = (s_keys[tid] != 0ull) ? 1 : 0;
        int wlive = is_live;
        for (int o = 16; o > 0; o >>= 1) wlive += __shfl_xor_sync(0xFFFFFFFFu, wlive, o);
        if (lane == 0) s_redi[warp] = wlive;
        __syncthreads();
        const int live = s_redi[0] + s_redi[1] + s_redi[2] + s_redi[3];
        if (live == 0) {
            if (tid == 0) {
                out_draft[(long long)s * n + i] = prev;
                if (out_margin) out_margin[(long long)s * n + i] = -1.f;
                if (out_emc) { out_emc[(long long)s * n + i].draft_tok = -1; out_emc[(long long)s * n + i].keep = 0; out_emc[(long long)s * n + i].q_chosen = 0.0; }
                s_prev = prev;
            }
            __syncthreads();
            prev = s_prev;
            continue;
        }

        const int kk = (pr.top_k > 0 && pr.top_k < live) ? pr.top_k : live;
        const double s0 = (double)gb_key_val(s_keys[0]) / tt;
        const bool want_emc = (out_emc != nullptr) && pr.sampled && (pr.top_k == 0) && (pr.min_p <= 0.0);
        if ((pr.top_p > 0.0 && pr.top_p < 1.0) || want_emc) {
            s_prob[tid] = (tid < kk) ? exp((double)gb_key_val(s_keys[tid]) / tt - s0) : 0.0;
            __syncthreads();
            if (tid == 0) {
                // Match lanes/sampling.zig pairwiseSum for kk <= 128.
                double total = 0.0;
                if (kk < 8) {
                    total = -0.0;
                    for (int j = 0; j < kk; ++j) total += s_prob[j];
                } else {
                    double acc8[8];
                    for (int q = 0; q < 8; ++q) acc8[q] = s_prob[q];
                    int j = 8;
                    const int lim8 = kk - (kk % 8);
                    for (; j < lim8; j += 8) {
                        for (int q = 0; q < 8; ++q) acc8[q] += s_prob[j + q];
                    }
                    total = ((acc8[0] + acc8[1]) + (acc8[2] + acc8[3])) + ((acc8[4] + acc8[5]) + (acc8[6] + acc8[7]));
                    for (; j < kk; ++j) total += s_prob[j];
                }
                int keep = kk;
                if (pr.top_p > 0.0 && pr.top_p < 1.0) {
                    double cum = 0.0;
                    int below = 0;
                    for (int j = 0; j < kk; ++j) {
                        cum += s_prob[j] / total;
                        if (cum < pr.top_p) below++;
                        else break;
                    }
                    keep = below + 1;
                    if (keep > kk) keep = kk;
                }
                if (pr.min_p > 0.0) {
                    const double fl = s0 + log(pr.min_p);
                    int okc = 0;
                    for (int j = 0; j < keep; ++j) {
                        if ((double)gb_key_val(s_keys[j]) / tt >= fl) okc++;
                    }
                    keep = okc > 1 ? okc : 1;
                }
                s_keep = keep;
                // Compute exact normalized denominator over kept support for EMC proposal q.
                if (want_emc) {
                    double zkeep = 0.0;
                    for (int j = 0; j < keep; ++j) zkeep += s_prob[j];
                    s_zkeep = zkeep;
                }
            }
        } else {
            if (tid == 0) {
                int keep = kk;
                if (pr.min_p > 0.0) {
                    const double fl = s0 + log(pr.min_p);
                    int okc = 0;
                    for (int j = 0; j < keep; ++j) {
                        if ((double)gb_key_val(s_keys[j]) / tt >= fl) okc++;
                    }
                    keep = okc > 1 ? okc : 1;
                }
                s_keep = keep;
            }
        }
        __syncthreads();

        const int keep = s_keep;
        const double zkeep = want_emc ? s_zkeep : 1.0;
        // Save exact normalized proposal q_j before s_prob is overwritten by Gumbel scores.
        const double my_q = (want_emc && tid < keep && zkeep > 0.0) ? (s_prob[tid] / zkeep) : 0.0;
        const unsigned long long seed_use = want_emc ? (pr.seed ^ EMC_DRAFT_SALT) : pr.seed;
        const unsigned long long base = gb_key_base(seed_use, pr.pos0 + (unsigned long long)i);
        const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
        double my_sc = neg_inf;
        int my_j = keep;
        if (tid < keep) {
            const unsigned long long kk_key = s_keys[tid];
            const unsigned long long id = 0xFFFFFFFFull - (kk_key & 0xFFFFFFFFull);
            my_sc = (double)gb_key_val(kk_key) / tt - log(-log(gb_uniform(base, id)));
            my_j = tid;
        }
        s_prob[tid] = my_sc;
        for (int o = 16; o > 0; o >>= 1) {
            const double osc = __shfl_xor_sync(0xFFFFFFFFu, my_sc, o);
            const int oj = __shfl_xor_sync(0xFFFFFFFFu, my_j, o);
            if (oj < keep && (my_j == keep || osc > my_sc || (osc == my_sc && oj < my_j))) {
                my_sc = osc;
                my_j = oj;
            }
        }
        if (lane == 0) { s_redd[warp] = my_sc; s_redi[warp] = my_j; }
        __syncthreads();
        if (tid == 0) {
            double bsc = s_redd[0];
            int bj = s_redi[0];
            for (int w = 1; w < 4; ++w) {
                const int wj = s_redi[w];
                const double wsc = s_redd[w];
                if (wj < keep && (bj == keep || wsc > bsc || (wsc == bsc && wj < bj))) {
                    bsc = wsc;
                    bj = wj;
                }
            }
            const int tok = (bj < keep) ? (int)(0xFFFFFFFFull - (s_keys[bj] & 0xFFFFFFFFull)) : prev;
            out_draft[(long long)s * n + i] = tok;
            s_prev = tok;
            s_keep = bj;  // broadcast winning index for runner-up margin & EMC q_chosen
            s_redd[0] = bsc;
        }
        __syncthreads();
        if (out_margin) {
            if (want_emc) {
                // Under EMC, never expose realized Gumbel margin to depth/skip policy (keeps verification depth 100% independent of draft RNG).
                if (tid == 0) out_margin[(long long)s * n + i] = -1.f;
                __syncthreads();
            } else {
                const int bj = s_keep;
                double sec = (tid < keep && tid != bj) ? s_prob[tid] : neg_inf;
                for (int o = 16; o > 0; o >>= 1) {
                    const double osec = __shfl_xor_sync(0xFFFFFFFFu, sec, o);
                    if (osec > sec) sec = osec;
                }
                if (lane == 0) s_redd[warp] = sec;
                __syncthreads();
                if (tid == 0) {
                    float margin = -1.f;
                    if (keep <= 1) {
                        margin = 20.f;
                    } else {
                        double s2 = s_redd[0];
                        if (s_redd[1] > s2) s2 = s_redd[1];
                        if (s_redd[2] > s2) s2 = s_redd[2];
                        if (s_redd[3] > s2) s2 = s_redd[3];
                        const double m = s_prob[bj] - s2;
                        margin = (m > 20.0) ? 20.f : ((m < 0.0) ? 0.f : (float)m);
                    }
                    out_margin[(long long)s * n + i] = margin;
                }
                __syncthreads();
            }
        }
        if (out_emc != nullptr) {
            EmcProposal* ep = out_emc + (long long)s * n + i;
            if (want_emc && keep > 0 && zkeep > 0.0) {
                const int bj = s_keep;
                // Store exact q_j into s_prob[tid] and pack (id << 32 | orig_idx) into s_keys for ascending id sort!
                s_prob[tid] = my_q;
                const int cid = (tid < keep) ? (int)(0xFFFFFFFFull - (s_keys[tid] & 0xFFFFFFFFull)) : 0x7FFFFFFF;
                __syncthreads();
                if (tid == 0) {
                    ep->draft_tok = s_prev;
                    ep->keep = keep;
                    ep->q_chosen = (bj < keep) ? s_prob[bj] : 0.0;
                }
                // Pack (cid, orig_j) into s_keys and bitonic sort ascending by cid so target can binary-search ids[].
                s_keys[tid] = (((unsigned long long)(unsigned int)cid) << 32) | (unsigned long long)(unsigned int)tid;
                __syncthreads();
                for (int size = 2; size <= 128; size <<= 1) {
                    for (int stride = size >> 1; stride > 0; stride >>= 1) {
                        const int j = tid ^ stride;
                        if (j > tid) {
                            const bool asc = (tid & size) == 0;
                            const unsigned long long a = s_keys[tid], b = s_keys[j];
                            if (asc ? a > b : a < b) { s_keys[tid] = b; s_keys[j] = a; }
                        }
                        __syncthreads();
                    }
                }
                if (tid < keep) {
                    const unsigned long long pk = s_keys[tid];
                    const int id_sorted = (int)(pk >> 32);
                    const int orig_j = (int)(pk & 0xFFFFFFFFull);
                    ep->ids[tid] = id_sorted;
                    ep->probs[tid] = s_prob[orig_j];
                } else {
                    ep->ids[tid] = -1;
                    ep->probs[tid] = 0.0;
                }
                __syncthreads();
            } else {
                if (tid == 0) {
                    ep->draft_tok = -1;
                    ep->keep = 0;
                    ep->q_chosen = 0.0;
                }
                ep->ids[tid] = -1;
                ep->probs[tid] = 0.0;
            }
            __syncthreads();
        }
        prev = s_prev;
    }
}

// Tier-2 exact GPU nucleus certification (0046): Global Top-3 Keyed Gumbel + exact FP64 prefix mass (A_k / Z < top_p).
// Runs ONLY on failed Tier-1 rows (row_idx[0..n_fail-1]); resolves >=99.9875% of remaining rows with ~80 B/row/rank RoCE.
extern "C" __global__ void __launch_bounds__(dsv41_sampling_gpu::NT)
dsv41_sampling_top3_chunk(const float* __restrict__ lg, long long ld, int C, int chunk, int id0,
                          const dsv41_sampling_gpu::NucleusRowParam* __restrict__ params,
                          const float* __restrict__ gathered, int W, int n, int k, int row_stride,
                          const int* __restrict__ row_idx, int n_fail,
                          dsv41_sampling_gpu::GumbelTop3* __restrict__ part3, int compact) {
    using namespace dsv41_sampling_gpu;
    __shared__ double s_sc[NT / 32][3];
    __shared__ unsigned long long s_key[NT / 32][3];
    __shared__ int s_has[NT / 32][3];

    const int f = blockIdx.y;
    if (f >= n_fail) return;
    const int r = row_idx[f];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const NucleusRowParam pr = params[r];
    const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;
    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
    double max_m = neg_inf;
    for (int w = 0; w < W; ++w) {
        const double* st = nuc_packed_stats(gathered + ((long long)w * n + r) * row_stride, k, compact);
        if (st[0] > max_m) max_m = st[0];
    }
    const bool use_minp = (pr.min_p > 0.0 && isfinite(max_m));
    const double floor_val = use_minp ? (max_m / tt + log(pr.min_p)) : neg_inf;
    const unsigned long long base = gb_key_base(pr.seed, pr.pos);

    const float* row = lg + (long long)r * ld;
    const int c0 = blockIdx.x * chunk;
    const int c1 = min(C, c0 + chunk);

    double sc[3];
    unsigned long long key[3];
    bool has[3];
    gb_top3_init(sc, key, has);

    for (int c = c0 + tid; c < c1; c += NT) {
        const float v = row[c];
        if (!isfinite(v)) continue;
        const double x = (double)v / tt;
        if (use_minp && x < floor_val) continue;
        const unsigned int id = (unsigned int)(id0 + c);
        const double u = gb_uniform(base, (unsigned long long)id);
        if (has[2] && gb_beneath(sc[2] - x, u, x, sc[2])) continue;
        const double s = x - log(-log(u));
        const unsigned long long kk = gb_logit_key(v, id);
        gb_top3_insert(sc, key, has, s, kk, true);
    }

    // Warp reduction of top-3 via shuffle.
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const double osc = __shfl_xor_sync(0xFFFFFFFFu, sc[j], o);
            const unsigned long long okey = __shfl_xor_sync(0xFFFFFFFFu, key[j], o);
            const int ohas = __shfl_xor_sync(0xFFFFFFFFu, has[j] ? 1 : 0, o);
            gb_top3_insert(sc, key, has, osc, okey, ohas != 0);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            s_sc[warp][j] = sc[j];
            s_key[warp][j] = key[j];
            s_has[warp][j] = has[j] ? 1 : 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        double bsc[3];
        unsigned long long bkey[3];
        bool bhas[3];
        gb_top3_init(bsc, bkey, bhas);
        for (int w = 0; w < NT / 32; ++w) {
#pragma unroll
            for (int j = 0; j < 3; ++j)
                gb_top3_insert(bsc, bkey, bhas, s_sc[w][j], s_key[w][j], s_has[w][j] != 0);
        }
        GumbelTop3 out;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            out.p[j].score = bhas[j] ? bsc[j] : neg_inf;
            out.p[j].key = bhas[j] ? bkey[j] : 0ull;
        }
        part3[(long long)f * gridDim.x + blockIdx.x] = out;
    }
}

extern "C" __global__ void __launch_bounds__(32)
dsv41_sampling_top3_fin(const dsv41_sampling_gpu::GumbelTop3* __restrict__ part3, int chunks, int n_fail,
                        dsv41_sampling_gpu::GumbelTop3* __restrict__ out3) {
    using namespace dsv41_sampling_gpu;
    if (threadIdx.x != 0) return;
    const int f = blockIdx.x;
    if (f >= n_fail) return;
    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
    double bsc[3];
    unsigned long long bkey[3];
    bool bhas[3];
    gb_top3_init(bsc, bkey, bhas);
    for (int j = 0; j < chunks; ++j) {
        const GumbelTop3 t3 = part3[(long long)f * chunks + j];
#pragma unroll
        for (int q = 0; q < 3; ++q) {
            const bool h = (t3.p[q].key != 0ull) || (t3.p[q].score > neg_inf);
            gb_top3_insert(bsc, bkey, bhas, t3.p[q].score, t3.p[q].key, h);
        }
    }
    GumbelTop3 out;
#pragma unroll
    for (int q = 0; q < 3; ++q) {
        out.p[q].score = bhas[q] ? bsc[q] : neg_inf;
        out.p[q].key = bhas[q] ? bkey[q] : 0ull;
    }
    out3[f] = out;
}

extern "C" __global__ void __launch_bounds__(32)
dsv41_sampling_top3_merge(const dsv41_sampling_gpu::GumbelTop3* __restrict__ gathered3, int W, int n_fail,
                          dsv41_sampling_gpu::GumbelTop3* __restrict__ global_top3) {
    using namespace dsv41_sampling_gpu;
    if (threadIdx.x != 0) return;
    const int f = blockIdx.x;
    if (f >= n_fail) return;
    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
    double bsc[3];
    unsigned long long bkey[3];
    bool bhas[3];
    gb_top3_init(bsc, bkey, bhas);
    for (int w = 0; w < W; ++w) {
        const GumbelTop3 t3 = gathered3[(long long)w * n_fail + f];
#pragma unroll
        for (int q = 0; q < 3; ++q) {
            const bool h = (t3.p[q].key != 0ull) || (t3.p[q].score > neg_inf);
            gb_top3_insert(bsc, bkey, bhas, t3.p[q].score, t3.p[q].key, h);
        }
    }
    GumbelTop3 out;
#pragma unroll
    for (int q = 0; q < 3; ++q) {
        out.p[q].score = bhas[q] ? bsc[q] : neg_inf;
        out.p[q].key = bhas[q] ? bkey[q] : 0ull;
    }
    global_top3[f] = out;
}

extern "C" __global__ void __launch_bounds__(dsv41_sampling_gpu::NT)
dsv41_sampling_top3_mass_chunk(const float* __restrict__ lg, long long ld, int C, int chunk, int id0,
                               const dsv41_sampling_gpu::NucleusRowParam* __restrict__ params,
                               const float* __restrict__ gathered, int W, int n, int k, int row_stride,
                               const int* __restrict__ row_idx, int n_fail,
                               const dsv41_sampling_gpu::GumbelTop3* __restrict__ global_top3,
                               double* __restrict__ part4, int compact) {
    using namespace dsv41_sampling_gpu;
    __shared__ double red[4][NT / 32];
    const int f = blockIdx.y;
    if (f >= n_fail) return;
    const int r = row_idx[f];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const NucleusRowParam pr = params[r];
    const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;
    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
    double max_m = neg_inf;
    for (int w = 0; w < W; ++w) {
        const double* st = nuc_packed_stats(gathered + ((long long)w * n + r) * row_stride, k, compact);
        if (st[0] > max_m) max_m = st[0];
    }
    const GumbelTop3 t3 = global_top3[f];
    const unsigned long long k0 = t3.p[0].key, k1 = t3.p[1].key, k2 = t3.p[2].key;
    const float* row = lg + (long long)r * ld;
    const int c0 = blockIdx.x * chunk;
    const int c1 = min(C, c0 + chunk);

    double sz = 0.0, a0 = 0.0, a1 = 0.0, a2 = 0.0;
    if (isfinite(max_m)) {
        const double mt = max_m / tt;
        for (int c = c0 + tid; c < c1; c += NT) {
            const float v = row[c];
            const double arg = (double)v / tt - mt;
            if (arg >= -746.0) {
                const double wv = exp(arg);
                const unsigned long long kk = gb_logit_key(v, (unsigned int)(id0 + c));
                sz += wv;
                if (k0 != 0ull && kk > k0) a0 += wv;
                if (k1 != 0ull && kk > k1) a1 += wv;
                if (k2 != 0ull && kk > k2) a2 += wv;
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        sz += __shfl_xor_sync(0xFFFFFFFFu, sz, o);
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, o);
        a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, o);
        a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, o);
    }
    if (lane == 0) {
        red[0][warp] = sz;
        red[1][warp] = a0;
        red[2][warp] = a1;
        red[3][warp] = a2;
    }
    __syncthreads();
    if (tid < 4) {
        double s = 0.0;
        for (int w = 0; w < NT / 32; ++w) s += red[tid][w];
        part4[((long long)f * gridDim.x + blockIdx.x) * 4 + tid] = s;
    }
}

extern "C" __global__ void __launch_bounds__(32)
dsv41_sampling_top3_mass_fin(const double* __restrict__ part4, int chunks, int n_fail, double* __restrict__ local4) {
    const int f = blockIdx.x;
    if (f >= n_fail || threadIdx.x >= 4) return;
    const int q = threadIdx.x;
    double s = 0.0;
    for (int j = 0; j < chunks; ++j) s += part4[((long long)f * chunks + j) * 4 + q];
    local4[(long long)f * 4 + q] = s;
}

extern "C" __global__ void __launch_bounds__(32)
dsv41_sampling_top3_certify(const double* __restrict__ gathered4,
                            const dsv41_sampling_gpu::GumbelTop3* __restrict__ global_top3,
                            int W, int n_fail, const int* __restrict__ row_idx,
                            const dsv41_sampling_gpu::NucleusRowParam* __restrict__ params,
                            long long* __restrict__ out_dev, long long* __restrict__ out_status) {
    using namespace dsv41_sampling_gpu;
    if (threadIdx.x != 0) return;
    const int f = blockIdx.x;
    if (f >= n_fail) return;
    const int r = row_idx[f];
    const NucleusRowParam pr = params[r];
    double tot[4] = {0.0, 0.0, 0.0, 0.0};
    for (int w = 0; w < W; ++w) {
        const double* row = gathered4 + ((long long)w * n_fail + f) * 4;
        tot[0] += row[0];
        tot[1] += row[1];
        tot[2] += row[2];
        tot[3] += row[3];
    }
    const double z = tot[0];
    if (!isfinite(z) || z <= 0.0) return;
    const GumbelTop3 t3 = global_top3[f];
    for (int q = 0; q < 3; ++q) {
        if (t3.p[q].key == 0ull) break;
        const double mass = tot[1 + q] / z;
        if (!isfinite(mass)) break;
        if (fabs(mass - pr.top_p) <= 1e-9) break;  // boundary ambiguous: fall back to exact wholeRow
        if (mass < pr.top_p) {
            const long long tok = (long long)(0xFFFFFFFFull - (t3.p[q].key & 0xFFFFFFFFull));
            out_dev[r] = tok;
            out_status[r] = tok;
            return;
        }
    }
}

// ============================================================================================================
// Exact Maximal Coupling (Leviathan 2023) — 100% mathematically unbiased speculative verification on GPU.
// Uses 3 independent domain-separated RNG streams: EMC_DRAFT_SALT, EMC_ACC_SALT, EMC_RES_SALT.
// ============================================================================================================

// Full-vocab EMC Step 1: per-rank FP64 (local_max, local_Z, local_draft_logit) for all rows [0..n-1].
extern "C" __global__ void __launch_bounds__(dsv41_sampling_gpu::NT)
dsv41_sampling_emc_stats_max(const float* __restrict__ lg, long long ld, int C, int chunk, float* __restrict__ pmax) {
    using namespace dsv41_sampling_split;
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

extern "C" __global__ void __launch_bounds__(dsv41_sampling_gpu::NT)
dsv41_sampling_emc_stats_sum(const float* __restrict__ lg, long long ld, int C, int chunk,
                             const dsv41_sampling_gpu::GumbelRowParam* __restrict__ params,
                             const float* __restrict__ pmax, double* __restrict__ psum) {
    using namespace dsv41_sampling_gpu;
    __shared__ double red[NT / 32];
    const int r = blockIdx.y;
    const int chunks = gridDim.x;
    const float* row = lg + (long long)r * ld;
    const float max_f = dsv41_sampling_split::row_max(pmax + (long long)r * chunks, chunks);
    const double tt = params[r].temp > 1e-6 ? params[r].temp : 1e-6;
    const double mt = (double)max_f / tt;
    const int c0 = blockIdx.x * chunk, c1 = min(C, c0 + chunk);
    double s = 0.0;
    if (isfinite(max_f)) {
        for (int c = c0 + threadIdx.x; c < c1; c += NT) {
            const double arg = (double)row[c] / tt - mt;
            if (arg >= -746.0) s += exp(arg);
        }
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double v = 0.0;
        for (int w = 0; w < NT / 32; ++w) v += red[w];
        psum[(long long)r * chunks + blockIdx.x] = v;
    }
}

extern "C" __global__ void __launch_bounds__(32)
dsv41_sampling_emc_stats_fin(const float* __restrict__ lg, long long ld, int C, int id0,
                             const float* __restrict__ pmax, const double* __restrict__ psum, int chunks,
                             const dsv41_sampling_gpu::EmcProposal* __restrict__ emc,
                             double* __restrict__ local3) {
    using namespace dsv41_sampling_gpu;
    if (threadIdx.x != 0) return;
    const long long r = blockIdx.x;
    const float max_f = dsv41_sampling_split::row_max(pmax + r * chunks, chunks);
    double s = 0.0;
    for (int j = 0; j < chunks; ++j) s += psum[r * chunks + j];
    const int dtok = emc[r].draft_tok;
    double dlg = -__longlong_as_double(0x7FF0000000000000LL);
    if (dtok >= id0 && dtok < id0 + C) {
        dlg = (double)lg[r * ld + (dtok - id0)];
    }
    local3[3 * r + 0] = (double)max_f;
    local3[3 * r + 1] = s;
    local3[3 * r + 2] = dlg;
}

// Full-vocab EMC Step 2: check u_acc * q(d) <= p(d); if accepted emit immediately, else exact max(0, p - q) Gumbel residual.
extern "C" __global__ void __launch_bounds__(dsv41_sampling_gpu::NT)
dsv41_sampling_emc_gumbel_chunk(const float* __restrict__ lg, long long ld, int C, int chunk, int id0,
                                const dsv41_sampling_gpu::GumbelRowParam* __restrict__ params,
                                const double* __restrict__ gathered3, int W, int n,
                                const dsv41_sampling_gpu::EmcProposal* __restrict__ emc,
                                dsv41_sampling_gpu::GumbelPair* __restrict__ part) {
    using namespace dsv41_sampling_gpu;
    __shared__ double s_sc[NT / 32];
    __shared__ unsigned long long s_key[NT / 32];
    __shared__ int s_has[NT / 32];
    __shared__ int s_qids[128];
    __shared__ double s_qprobs[128];

    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const GumbelRowParam pr = params[r];
    const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;
    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
    const double pos_inf =  __longlong_as_double(0x7FF0000000000000LL);

    double max_m = neg_inf, dlg = neg_inf;
    for (int w = 0; w < W; ++w) {
        const double* st = gathered3 + ((long long)w * n + r) * 3;
        if (st[0] > max_m) max_m = st[0];
        if (st[2] > dlg) dlg = st[2];
    }
    double z = 0.0;
    for (int w = 0; w < W; ++w) {
        const double* st = gathered3 + ((long long)w * n + r) * 3;
        if (st[0] != neg_inf) z += st[1] * exp(st[0] / tt - max_m / tt);
    }

    const int dtok = emc[r].draft_tok;
    const int qkeep = emc[r].keep;
    const double qd = emc[r].q_chosen;
    const bool has_emc = (dtok >= 0 && qkeep > 0 && qkeep <= 128 && qd > 0.0 && pr.min_p <= 0.0 && isfinite(max_m) && isfinite(z) && z > 0.0);

    if (has_emc) {
        const double pd = isfinite(dlg) ? (exp(dlg / tt - max_m / tt) / z) : 0.0;
        const unsigned long long acc_base = gb_key_base(pr.seed ^ EMC_ACC_SALT, pr.pos);
        const double u_acc = gb_uniform(acc_base, 0ull);
        if (pd > 0.0 && (pd >= qd || u_acc <= pd / qd)) {
            // ACCEPTED! Zero full-vocab scan needed.
            if (tid == 0) {
                GumbelPair out;
                out.score = pos_inf;
                out.key = gb_logit_key((float)dlg, (unsigned int)dtok);
                part[(long long)r * gridDim.x + blockIdx.x] = out;
            }
            return;
        }
        // Rejected: load sparse proposal q (<= 128 sorted ids) into SMEM for exact residual max(0, p - q).
        if (tid < qkeep) {
            s_qids[tid] = emc[r].ids[tid];
            s_qprobs[tid] = emc[r].probs[tid];
        }
        __syncthreads();
    }

    const unsigned long long base = gb_key_base(has_emc ? (pr.seed ^ EMC_RES_SALT) : pr.seed, pr.pos);
    const double mt = max_m / tt;
    const float* row = lg + (long long)r * ld;
    const int c0 = blockIdx.x * chunk;
    const int c1 = min(C, c0 + chunk);

    double best_sc = neg_inf;
    unsigned long long best_key = 0ull;
    bool best_has = false;

    for (int c = c0 + tid; c < c1; c += NT) {
        const float v = row[c];
        if (!isfinite(v)) continue;
        const double x = (double)v / tt;
        const unsigned int id = (unsigned int)(id0 + c);
        if (has_emc) {
            const double qc = emc_lookup_q(s_qids, s_qprobs, qkeep, (int)id);
            if (qc > 0.0) {
                const double pc = exp(x - mt) / z;
                const double diff = pc - qc;
                if (!(diff > 0.0)) continue;
                const double u = gb_uniform(base, (unsigned long long)id);
                const double sc = mt + log(z * diff) - log(-log(u));
                const unsigned long long kk = gb_logit_key(v, id);
                if (gb_better(sc, kk, true, best_sc, best_key, best_has)) {
                    best_sc = sc; best_key = kk; best_has = true;
                }
                continue;
            }
        }
        const double u = gb_uniform(base, (unsigned long long)id);
        if (best_has && gb_beneath(best_sc - x, u, x, best_sc)) continue;
        const double sc = x - log(-log(u));
        const unsigned long long kk = gb_logit_key(v, id);
        if (gb_better(sc, kk, true, best_sc, best_key, best_has)) {
            best_sc = sc; best_key = kk; best_has = true;
        }
    }

    for (int o = 16; o > 0; o >>= 1) {
        const double osc = __shfl_xor_sync(0xFFFFFFFFu, best_sc, o);
        const unsigned long long okey = __shfl_xor_sync(0xFFFFFFFFu, best_key, o);
        const int ohas = __shfl_xor_sync(0xFFFFFFFFu, best_has ? 1 : 0, o);
        if (gb_better(osc, okey, ohas != 0, best_sc, best_key, best_has)) {
            best_sc = osc; best_key = okey; best_has = true;
        }
    }
    if (lane == 0) { s_sc[warp] = best_sc; s_key[warp] = best_key; s_has[warp] = best_has ? 1 : 0; }
    __syncthreads();
    if (tid == 0) {
        double bsc = neg_inf;
        unsigned long long bkey = 0ull;
        bool bhas = false;
        for (int w = 0; w < NT / 32; ++w) {
            if (gb_better(s_sc[w], s_key[w], s_has[w] != 0, bsc, bkey, bhas)) {
                bsc = s_sc[w]; bkey = s_key[w]; bhas = true;
            }
        }
        GumbelPair out;
        out.score = bhas ? bsc : neg_inf;
        out.key = bhas ? bkey : 0ull;
        part[(long long)r * gridDim.x + blockIdx.x] = out;
    }
}

// Nucleus EMC (0 < top_p < 1): Tier-1 certified prefix (up to 255) + exact EMC accept / residual in SMEM.
extern "C" __global__ void __launch_bounds__(dsv41_sampling_gpu::NT)
dsv41_sampling_emc_nucleus_choose_packed(const float* __restrict__ g, int W, int n, int k, int row_stride,
                                         const dsv41_sampling_gpu::NucleusRowParam* __restrict__ params,
                                         const dsv41_sampling_gpu::EmcProposal* __restrict__ emc,
                                         long long* __restrict__ out_dev,
                                         long long* __restrict__ out_status,
                                         int compact, int lo1) {
    using namespace dsv41_sampling_gpu;
    __shared__ unsigned long long keys[NUC_MAX];
    __shared__ double s_w[NUC_MAX];
    __shared__ double s_z, s_s0, s_znuc;
    __shared__ int s_keep, s_ok_init, s_cert;
    __shared__ unsigned long long s_cut;
    __shared__ double s_sc[NT / 32];
    __shared__ int s_idx[NT / 32];
    __shared__ int s_qids[128];
    __shared__ double s_qprobs[128];

    const int r = blockIdx.x;
    const int t = threadIdx.x;
    const int C = W * k;
    if (C > NUC_MAX) {
        if (t == 0) { out_dev[r] = 0; out_status[r] = -1; }
        return;
    }

    for (int i = t; i < C; i += NT) {
        const int w = i / k;
        const int j = i - w * k;
        const float* row = g + ((long long)w * n + r) * row_stride;
        const unsigned long long kk = nuc_packed_key(row, w, j, k, compact, lo1);
        if (W == 2 && (k & (k - 1)) == 0) keys[w == 0 ? j : (2 * k - 1 - j)] = kk;
        else keys[i] = kk;
    }
    int m = 1;
    while (m < C) m <<= 1;
    for (int i = C + t; i < m; i += NT) keys[i] = 0ull;
    __syncthreads();

    if (W == 2 && (k & (k - 1)) == 0) {
        for (int stride = k; stride > 0; stride >>= 1) {
            for (int i = t; i < 2 * k; i += NT) {
                const int j = i ^ stride;
                if (j > i) {
                    const unsigned long long a = keys[i], b = keys[j];
                    if (a < b) { keys[i] = b; keys[j] = a; }
                }
            }
            __syncthreads();
        }
    } else {
        for (int size = 2; size <= m; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int i = t; i < m; i += NT) {
                    const int j = i ^ stride;
                    if (j > i) {
                        const bool desc = (i & size) == 0;
                        const unsigned long long a = keys[i], b = keys[j];
                        if (desc ? a < b : a > b) { keys[i] = b; keys[j] = a; }
                    }
                }
                __syncthreads();
            }
        }
    }

    const NucleusRowParam pr = params[r];
    const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;
    if (t == 0) {
        const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
        double max_m = neg_inf;
        unsigned long long cut = 0ull;
        for (int w = 0; w < W; ++w) {
            const float* wrow = g + ((long long)w * n + r) * row_stride;
            const double* st = nuc_packed_stats(wrow, k, compact);
            if (st[0] > max_m) max_m = st[0];
            const unsigned long long wk = nuc_packed_key(wrow, w, k - 1, k, compact, lo1);
            if (wk > cut) cut = wk;
        }
        double z = 0.0;
        for (int w = 0; w < W; ++w) {
            const double* st = nuc_packed_stats(g + ((long long)w * n + r) * row_stride, k, compact);
            if (st[0] != neg_inf) z += st[1] * exp(st[0] / tt - max_m / tt);
        }
        int lo = 0, hi = C;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (keys[mid] != 0ull && keys[mid] >= cut) lo = mid + 1;
            else hi = mid;
        }
        const int cert = lo;
        const double top = cert > 0 ? (double)gb_key_val(keys[0]) : neg_inf;
        s_cert = cert;
        s_cut = cut;
        if (cert >= 1 && isfinite(top) && isfinite(z) && z > 0.0 && top == max_m) {
            s_z = z; s_s0 = top / tt; s_ok_init = 1;
        } else {
            s_ok_init = 0; s_keep = -1;
        }
    }
    __syncthreads();

    if (s_ok_init) {
        const double s0 = s_s0;
        const int cert = s_cert;
        for (int j = t; j < cert; j += NT) {
            const double x = (double)gb_key_val(keys[j]) / tt;
            s_w[j] = exp(x - s0);
        }
        __syncthreads();
        if (t == 0) {
            const double z = s_z;
            double cum = 0.0;
            int below = 0;
            bool ok = true, crossed = false;
            for (int j = 0; j < cert; ++j) {
                cum += s_w[j] / z;
                if (fabs(cum - pr.top_p) <= 1e-4) { ok = false; break; }
                if (cum < pr.top_p) below++;
                else { crossed = true; break; }
            }
            int keep = -1;
            if (ok && (crossed || s_cut == 0ull)) {
                int kp = below + 1;
                if (kp > cert) kp = cert;
                if (pr.min_p > 0.0) {
                    const double floor_val = s0 + log(pr.min_p);
                    int okc = 0;
                    for (int j = 0; j < kp; ++j) if ((double)gb_key_val(keys[j]) / tt >= floor_val) okc++;
                    if (okc < kp) kp = okc;
                }
                keep = kp > 1 ? kp : 1;
                double zn = 0.0;
                for (int j = 0; j < keep; ++j) zn += s_w[j];
                s_znuc = zn;
            }
            s_keep = keep;
        }
    }
    __syncthreads();

    const int keep = s_keep;
    if (keep < 0) {
        if (t == 0) {
            out_dev[r] = (long long)(0xFFFFFFFFull - (keys[0] & 0xFFFFFFFFull));
            out_status[r] = -1;
        }
        return;
    }

    const int dtok = emc[r].draft_tok;
    const int qkeep = emc[r].keep;
    const double qd = emc[r].q_chosen;
    const bool has_emc = (dtok >= 0 && qkeep > 0 && qkeep <= 128 && qd > 0.0 && pr.min_p <= 0.0 && s_znuc > 0.0);

    if (has_emc) {
        if (t < qkeep) {
            s_qids[t] = emc[r].ids[t];
            s_qprobs[t] = emc[r].probs[t];
        }
        // Find p(dtok) inside exact nucleus keys[0..keep-1].
        __shared__ double s_pd;
        if (t == 0) s_pd = 0.0;
        __syncthreads();
        for (int j = t; j < keep; j += NT) {
            const int cid = (int)(0xFFFFFFFFull - (keys[j] & 0xFFFFFFFFull));
            if (cid == dtok) s_pd = s_w[j] / s_znuc;
        }
        __syncthreads();
        const unsigned long long acc_base = gb_key_base(pr.seed ^ EMC_ACC_SALT, pr.pos);
        const double u_acc = gb_uniform(acc_base, 0ull);
        if (s_pd > 0.0 && (s_pd >= qd || u_acc <= s_pd / qd)) {
            if (t == 0) {
                out_dev[r] = (long long)dtok;
                out_status[r] = (long long)dtok;
            }
            return;
        }
    }

    const unsigned long long base = gb_key_base(has_emc ? (pr.seed ^ EMC_RES_SALT) : pr.seed, pr.pos);
    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
    const double znuc = s_znuc;
    double best_sc = neg_inf;
    int best_j = keep;
    for (int j = t; j < keep; j += NT) {
        const unsigned long long kk = keys[j];
        const unsigned long long id = 0xFFFFFFFFull - (kk & 0xFFFFFFFFull);
        double sc;
        if (has_emc) {
            const double pj = s_w[j] / znuc;
            const double qj = emc_lookup_q(s_qids, s_qprobs, qkeep, (int)id);
            const double diff = pj - qj;
            if (!(diff > 0.0)) continue;
            sc = log(diff) - log(-log(gb_uniform(base, id)));
        } else {
            sc = (double)gb_key_val(kk) / tt - log(-log(gb_uniform(base, id)));
        }
        if (best_j == keep || sc > best_sc || (sc == best_sc && j < best_j)) {
            best_sc = sc;
            best_j = j;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const double osc = __shfl_xor_sync(0xFFFFFFFFu, best_sc, o);
        const int oj = __shfl_xor_sync(0xFFFFFFFFu, best_j, o);
        if (oj < keep && (best_j == keep || osc > best_sc || (osc == best_sc && oj < best_j))) {
            best_sc = osc; best_j = oj;
        }
    }
    const int lane = t & 31, warp = t >> 5;
    if (lane == 0) { s_sc[warp] = best_sc; s_idx[warp] = best_j; }
    __syncthreads();
    if (warp == 0) {
        double wsc = (lane < NT / 32) ? s_sc[lane] : neg_inf;
        int wj = (lane < NT / 32) ? s_idx[lane] : keep;
        for (int o = 16; o > 0; o >>= 1) {
            const double osc = __shfl_xor_sync(0xFFFFFFFFu, wsc, o);
            const int oj = __shfl_xor_sync(0xFFFFFFFFu, wj, o);
            if (oj < keep && (wj == keep || osc > wsc || (osc == wsc && oj < wj))) {
                wsc = osc; wj = oj;
            }
        }
        if (lane == 0) {
            if (wj < keep) {
                const long long tok = (long long)(0xFFFFFFFFull - (keys[wj] & 0xFFFFFFFFull));
                out_dev[r] = tok;
                out_status[r] = tok;
            } else {
                out_dev[r] = (long long)(0xFFFFFFFFull - (keys[0] & 0xFFFFFFFFull));
                out_status[r] = -1;
            }
        }
    }
}

// Wide-search / narrow-sampling native CUDA DSpark chain (0044):
// grid = (S, 1, 1), block = (256, 1, 1) -> 8 warps/CTA.
// Position 0 scores exact Markov-selected C=W*k (<=128) from `gathered`;
// Positions 1..n-1 score C_tail=W*k_tail (<=1024) from `tail_gathered`, extract exact global top-128,
// and feed into the identical 128-candidate FP64 nucleus / keyed Gumbel-Max / runner-up margin sampler.
extern "C" __global__ void __launch_bounds__(256)
dsv41_draft_chain_search(const float* __restrict__ gathered, const float* __restrict__ tail_gathered,
                         int W, int k, int k_tail, int n, int group, int S,
                         const unsigned short* __restrict__ w1, const unsigned short* __restrict__ w2,
                         const unsigned short* __restrict__ hid, const float* __restrict__ cw,
                         int D, int R, int has_conf,
                         const dsv41_sampling_gpu::DraftChainSlot* __restrict__ slots,
                         int* __restrict__ out_draft, float* __restrict__ out_conf, float* __restrict__ out_margin,
                         float alpha, float beta) {
    using namespace dsv41_sampling_gpu;
    __shared__ float s_w1[512];
    __shared__ float s_hp[16];
    __shared__ unsigned long long s_tkeys[1024];
    __shared__ unsigned long long s_keys[128];
    __shared__ double s_prob[128];
    __shared__ float s_redf[8];
    __shared__ double s_redd[4];
    __shared__ int s_redi[4];
    __shared__ int s_keep, s_prev;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int C = W * k;
    const int C_tail = W * k_tail;
    const DraftChainSlot pr = slots[s];

    // Exact balanced group addressing matching dspark_rows.zig::groups().
    const int ng = (S + group - 1) / group;
    const int g_base = S / ng;
    const int g_extra = S % ng;
    int grp = 0;
    while (grp + 1 < ng && s >= (grp + 1) * g_base + ((grp + 1) < g_extra ? (grp + 1) : g_extra)) ++grp;
    const int g_start = grp * g_base + (grp < g_extra ? grp : g_extra);
    const int g_slots = g_base + (grp < g_extra ? 1 : 0);
    const int s_local = s - g_start;
    const int g_rows = g_slots * n;
    const float* region = gathered + (long long)g_start * n * 2 * k * W;
    const float* tail_region = (tail_gathered != nullptr && k_tail > 0) ? (tail_gathered + (long long)g_start * n * 2 * k_tail * W) : nullptr;

    // 1. Precompute hidden confidence dot products for all n rows in parallel (8 warps).
    if (has_conf) {
        for (int i = 0; i < n; ++i) {
            const unsigned short* hrow = hid + ((long long)s * n + i) * D;
            float sum = 0.f;
            for (int t = tid; t < D; t += 256) sum += gb_bf16_to_f32(hrow[t]) * cw[t];
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
            if (lane == 0) s_redf[warp] = sum;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.f;
                for (int w = 0; w < 8; ++w) tot += s_redf[w];
                s_hp[i] = tot;
            }
            __syncthreads();
        }
    }

    int prev = pr.anchor;
    const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;
    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);

    // 2. Sequential chain over i = 0 .. n-1.
    for (int i = 0; i < n; ++i) {
        const unsigned short* w1row = w1 + (long long)prev * R;
        for (int r = tid; r < R; r += 256) s_w1[r] = gb_bf16_to_f32(w1row[r]);
        __syncthreads();

        if (has_conf) {
            float msum = 0.f;
            for (int r = tid; r < R; r += 256) msum += s_w1[r] * cw[D + r];
            for (int o = 16; o > 0; o >>= 1) msum += __shfl_xor_sync(0xFFFFFFFFu, msum, o);
            if (lane == 0) s_redf[warp] = msum;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.f;
                for (int w = 0; w < 8; ++w) tot += s_redf[w];
                out_conf[(long long)s * n + i] = (float)(1.0 / (1.0 + exp(-(double)(s_hp[i] + tot))));
            }
        }

        const int local_r = s_local * n + i;
        const bool use_tail = (i > 0 && tail_region != nullptr && C_tail > 0 && C_tail <= 1024);

        if (use_tail) {
            int m_tail = 128;
            while (m_tail < C_tail) m_tail <<= 1;
            for (int idx = tid; idx < m_tail; idx += 256) s_tkeys[idx] = 0ull;
            __syncthreads();
            for (int c_idx = warp; c_idx < C_tail; c_idx += 8) {
                const int w_rank = c_idx / k_tail;
                const int j = c_idx - w_rank * k_tail;
                const float* row_ptr = tail_region + ((long long)w_rank * g_rows + local_r) * 2 * k_tail;
                const float base_val = row_ptr[j];
                const int cid = __float_as_int(row_ptr[k_tail + j]);
                if (cid >= 0) {
                    const unsigned short* w2row = w2 + (long long)cid * R;
                    float acc = 0.f;
                    if (R == 256) {
                        const uint4 v4 = *reinterpret_cast<const uint4*>(w2row + lane * 8);
                        const unsigned short* h8 = reinterpret_cast<const unsigned short*>(&v4);
                        const int br = lane * 8;
#pragma unroll
                        for (int q = 0; q < 8; ++q) acc += s_w1[br + q] * gb_bf16_to_f32(h8[q]);
                    } else {
                        for (int r = lane; r < R; r += 32) acc += s_w1[r] * gb_bf16_to_f32(w2row[r]);
                    }
                    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
                    if (lane == 0) {
                        const float z = (alpha == 1.0f && beta == 1.0f) ? (base_val + acc) : (alpha * base_val + beta * acc);
                        s_tkeys[c_idx] = gb_logit_key(z, (unsigned int)cid);
                    }
                }
            }
            __syncthreads();
            for (int size = 2; size <= m_tail; size <<= 1) {
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    for (int idx = tid; idx < m_tail; idx += 256) {
                        const int j = idx ^ stride;
                        if (j > idx) {
                            const bool desc = (idx & size) == 0;
                            const unsigned long long a = s_tkeys[idx], b = s_tkeys[j];
                            if (desc ? a < b : a > b) { s_tkeys[idx] = b; s_tkeys[j] = a; }
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid < 128) s_keys[tid] = s_tkeys[tid];
            __syncthreads();
        } else {
            if (tid < 128) s_keys[tid] = 0ull;
            __syncthreads();
            for (int c_idx = warp; c_idx < C; c_idx += 8) {
                const int w_rank = c_idx / k;
                const int j = c_idx - w_rank * k;
                const float* row_ptr = region + ((long long)w_rank * g_rows + local_r) * 2 * k;
                const float base_val = row_ptr[j];
                const int cid = __float_as_int(row_ptr[k + j]);
                if (cid >= 0) {
                    const unsigned short* w2row = w2 + (long long)cid * R;
                    float acc = 0.f;
                    if (R == 256) {
                        const uint4 v4 = *reinterpret_cast<const uint4*>(w2row + lane * 8);
                        const unsigned short* h8 = reinterpret_cast<const unsigned short*>(&v4);
                        const int br = lane * 8;
#pragma unroll
                        for (int q = 0; q < 8; ++q) acc += s_w1[br + q] * gb_bf16_to_f32(h8[q]);
                    } else {
                        for (int r = lane; r < R; r += 32) acc += s_w1[r] * gb_bf16_to_f32(w2row[r]);
                    }
                    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
                    if (lane == 0) {
                        const float z = (alpha == 1.0f && beta == 1.0f) ? (base_val + acc) : (alpha * base_val + beta * acc);
                        s_keys[c_idx] = gb_logit_key(z, (unsigned int)cid);
                    }
                }
            }
            __syncthreads();
            for (int size = 2; size <= 128; size <<= 1) {
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    if (tid < 128) {
                        const int j = tid ^ stride;
                        if (j > tid) {
                            const bool desc = (tid & size) == 0;
                            const unsigned long long a = s_keys[tid], b = s_keys[j];
                            if (desc ? a < b : a > b) { s_keys[tid] = b; s_keys[j] = a; }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // s_keys[0..127] is now sorted descending (zeros at tail).
        if (!pr.sampled) {
            if (tid == 0) {
                const unsigned long long bk = s_keys[0];
                const int tok = (bk != 0ull) ? (int)(0xFFFFFFFFull - (bk & 0xFFFFFFFFull)) : prev;
                out_draft[(long long)s * n + i] = tok;
                if (out_margin) out_margin[(long long)s * n + i] = -1.f;
                s_prev = tok;
            }
            __syncthreads();
            prev = s_prev;
            continue;
        }

        if (warp < 4) {
            int wlive = (s_keys[tid] != 0ull) ? 1 : 0;
            for (int o = 16; o > 0; o >>= 1) wlive += __shfl_xor_sync(0xFFFFFFFFu, wlive, o);
            if (lane == 0) s_redi[warp] = wlive;
        }
        __syncthreads();
        const int live = s_redi[0] + s_redi[1] + s_redi[2] + s_redi[3];
        if (live == 0) {
            if (tid == 0) {
                out_draft[(long long)s * n + i] = prev;
                if (out_margin) out_margin[(long long)s * n + i] = -1.f;
                s_prev = prev;
            }
            __syncthreads();
            prev = s_prev;
            continue;
        }

        const int kk = (pr.top_k > 0 && pr.top_k < live) ? pr.top_k : live;
        const double s0 = (double)gb_key_val(s_keys[0]) / tt;
        if (pr.top_p > 0.0 && pr.top_p < 1.0) {
            if (tid < 128) s_prob[tid] = (tid < kk) ? exp((double)gb_key_val(s_keys[tid]) / tt - s0) : 0.0;
            __syncthreads();
            if (tid == 0) {
                double total = 0.0;
                if (kk < 8) {
                    total = -0.0;
                    for (int j = 0; j < kk; ++j) total += s_prob[j];
                } else {
                    double acc8[8];
                    for (int q = 0; q < 8; ++q) acc8[q] = s_prob[q];
                    int j = 8;
                    const int lim8 = kk - (kk % 8);
                    for (; j < lim8; j += 8) {
                        for (int q = 0; q < 8; ++q) acc8[q] += s_prob[j + q];
                    }
                    total = ((acc8[0] + acc8[1]) + (acc8[2] + acc8[3])) + ((acc8[4] + acc8[5]) + (acc8[6] + acc8[7]));
                    for (; j < kk; ++j) total += s_prob[j];
                }
                double cum = 0.0;
                int below = 0;
                for (int j = 0; j < kk; ++j) {
                    cum += s_prob[j] / total;
                    if (cum < pr.top_p) below++;
                    else break;
                }
                int keep = below + 1;
                if (keep > kk) keep = kk;
                if (pr.min_p > 0.0) {
                    const double fl = s0 + log(pr.min_p);
                    int okc = 0;
                    for (int j = 0; j < keep; ++j) {
                        if ((double)gb_key_val(s_keys[j]) / tt >= fl) okc++;
                    }
                    keep = okc > 1 ? okc : 1;
                }
                s_keep = keep;
            }
        } else {
            if (tid == 0) {
                int keep = kk;
                if (pr.min_p > 0.0) {
                    const double fl = s0 + log(pr.min_p);
                    int okc = 0;
                    for (int j = 0; j < keep; ++j) {
                        if ((double)gb_key_val(s_keys[j]) / tt >= fl) okc++;
                    }
                    keep = okc > 1 ? okc : 1;
                }
                s_keep = keep;
            }
        }
        __syncthreads();

        const int keep = s_keep;
        if (warp < 4) {
            const unsigned long long base = gb_key_base(pr.seed, pr.pos0 + (unsigned long long)i);
            double my_sc = neg_inf;
            int my_j = keep;
            if (tid < keep) {
                const unsigned long long kk_key = s_keys[tid];
                const unsigned long long id = 0xFFFFFFFFull - (kk_key & 0xFFFFFFFFull);
                my_sc = (double)gb_key_val(kk_key) / tt - log(-log(gb_uniform(base, id)));
                my_j = tid;
            }
            s_prob[tid] = my_sc;
            for (int o = 16; o > 0; o >>= 1) {
                const double osc = __shfl_xor_sync(0xFFFFFFFFu, my_sc, o);
                const int oj = __shfl_xor_sync(0xFFFFFFFFu, my_j, o);
                if (oj < keep && (my_j == keep || osc > my_sc || (osc == my_sc && oj < my_j))) {
                    my_sc = osc;
                    my_j = oj;
                }
            }
            if (lane == 0) { s_redd[warp] = my_sc; s_redi[warp] = my_j; }
        }
        __syncthreads();
        if (tid == 0) {
            double bsc = s_redd[0];
            int bj = s_redi[0];
            for (int w = 1; w < 4; ++w) {
                const int wj = s_redi[w];
                const double wsc = s_redd[w];
                if (wj < keep && (bj == keep || wsc > bsc || (wsc == bsc && wj < bj))) {
                    bsc = wsc;
                    bj = wj;
                }
            }
            const int tok = (bj < keep) ? (int)(0xFFFFFFFFull - (s_keys[bj] & 0xFFFFFFFFull)) : prev;
            out_draft[(long long)s * n + i] = tok;
            s_prev = tok;
            s_keep = bj;
        }
        __syncthreads();
        if (out_margin) {
            if (warp < 4) {
                const int bj = s_keep;
                double sec = (tid < keep && tid != bj) ? s_prob[tid] : neg_inf;
                for (int o = 16; o > 0; o >>= 1) {
                    const double osec = __shfl_xor_sync(0xFFFFFFFFu, sec, o);
                    if (osec > sec) sec = osec;
                }
                if (lane == 0) s_redd[warp] = sec;
            }
            __syncthreads();
            if (tid == 0) {
                float margin = -1.f;
                if (keep <= 1) {
                    margin = 20.f;
                } else {
                    double s2 = s_redd[0];
                    if (s_redd[1] > s2) s2 = s_redd[1];
                    if (s_redd[2] > s2) s2 = s_redd[2];
                    if (s_redd[3] > s2) s2 = s_redd[3];
                    const double m = s_prob[s_keep] - s2;
                    margin = (m > 20.0) ? 20.f : ((m < 0.0) ? 0.f : (float)m);
                }
                out_margin[(long long)s * n + i] = margin;
            }
            __syncthreads();
        }
        prev = s_prev;
    }
}


// =================================================================================================
// Graphed Two-Rank Full-Vocab Keyed Markov-Gumbel Chain (FULL3 / FULL5, Variant A, 0048/0049)
// Runs inside captured DSpark pass on both TP ranks with exact one-first warp-Top2 gb_beneath pruning.
// =================================================================================================

namespace dsv41_sampling_gpu {

struct GumbelTop2 {
    GumbelPair p[2];
};

struct FullSlotParam {
    unsigned long long seed; // already masked to 63 bits matching draft/dspark.zig::Params.of()
    double temp;             // effective draft temperature (target_temp * draft_temp_scale)
    double top_p;            // effective draft top_p (<=0 or >=1 => unrestricted)
    int sampled;
    int _pad;
};
static_assert(sizeof(FullSlotParam) == 32, "FullSlotParam ABI");

static constexpr int DS_NUC_K = 64;

struct DsNucRecord {
    unsigned long long keys[DS_NUC_K]; // 512 B: descending total-order keys (0ull for invalid/pad)
    double max_m;                      // 8 B: exact raw-logit max (-inf if empty)
    double sum_exp;                    // 8 B: FP64 sum exp((v - max_m) / temp)
    GumbelTop2 top2;                   // 32 B: exact unrestricted GumbelTop2
};
static_assert(sizeof(DsNucRecord) == 560, "DsNucRecord ABI");

__device__ __forceinline__ void gb_top2_insert(double& s0, unsigned long long& k0, bool& h0,
                                               double& s1, unsigned long long& k1, bool& h1,
                                               double vsc, unsigned long long vkey, bool vhas) {
    if (!vhas) return;
    if ((h0 && vkey == k0) || (h1 && vkey == k1)) return;
    if (gb_better(vsc, vkey, true, s0, k0, h0)) {
        s1 = s0; k1 = k0; h1 = h0;
        s0 = vsc; k0 = vkey; h0 = true;
    } else if (gb_better(vsc, vkey, true, s1, k1, h1)) {
        s1 = vsc; k1 = vkey; h1 = true;
    }
}

}  // namespace dsv41_sampling_gpu

extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_gumbel_top2_chunk(const float* __restrict__ scores, int V, int chunk, int id0,
                           int width, int step_i,
                           const long long* __restrict__ row_pos,
                           const dsv41_sampling_gpu::FullSlotParam* __restrict__ sparams,
                           dsv41_sampling_gpu::GumbelTop2* __restrict__ part) {
    using namespace dsv41_sampling_gpu;
    __shared__ double s_s0[8], s_s1[8];
    __shared__ unsigned long long s_k0[8], s_k1[8];
    __shared__ int s_h0[8], s_h1[8];

    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const FullSlotParam pr = sparams[s];
    const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;
    const unsigned long long draw_pos = (unsigned long long)(row_pos[(long long)s * width + step_i] + 1LL);
    const unsigned long long base = gb_key_base(pr.seed, draw_pos);

    const float* row = scores + (long long)s * V;
    const int c0 = blockIdx.x * chunk;
    const int c1 = min(V, c0 + chunk);

    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
    double b0_sc = neg_inf, b1_sc = neg_inf;
    unsigned long long b0_k = 0ull, b1_k = 0ull;
    bool b0_h = false, b1_h = false;

    if (!pr.sampled) {
        for (int c = c0 + tid; c < c1; c += 256) {
            const float vf = row[c];
            const unsigned int id = (unsigned int)(id0 + c);
            const double sc = (double)vf;
            const unsigned long long k = gb_logit_key(vf, id);
            gb_top2_insert(b0_sc, b0_k, b0_h, b1_sc, b1_k, b1_h, sc, k, true);
        }
    } else if (chunk <= 8 * 256) {
        const int nslots = (chunk + 255) / 256;
        float vals[8];
        unsigned int mask = 0u;
        int topA = -1;
        double maxA = neg_inf;
        for (int sl = 0; sl < nslots; ++sl) {
            const int c = c0 + tid + sl * 256;
            if (c < c1) {
                const float vf = row[c];
                vals[sl] = vf;
                mask |= (1u << sl);
                const double x = (double)vf / tt;
                if (topA < 0 || x > maxA) {
                    maxA = x;
                    topA = sl;
                }
            }
        }
        if (topA >= 0) {
            const int c = c0 + tid + topA * 256;
            const float vf = vals[topA];
            const double x = (double)vf / tt;
            const unsigned int id = (unsigned int)(id0 + c);
            const double sc = x - log(-log(gb_uniform(base, (unsigned long long)id)));
            const unsigned long long k = gb_logit_key(vf, id);
            gb_top2_insert(b0_sc, b0_k, b0_h, b1_sc, b1_k, b1_h, sc, k, true);
        }
        // Warp-wide Top-2 over the 32 distinct-ID seeded candidates -> guaranteed <= true chunk 2nd-best.
        double w0_sc = b0_sc, w1_sc = b1_sc;
        unsigned long long w0_k = b0_k, w1_k = b1_k;
        bool w0_h = b0_h, w1_h = b1_h;
        for (int o = 16; o > 0; o >>= 1) {
            const double o0_sc = __shfl_xor_sync(0xFFFFFFFFu, w0_sc, o);
            const unsigned long long o0_k = __shfl_xor_sync(0xFFFFFFFFu, w0_k, o);
            const bool o0_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)w0_h, o) != 0);
            const double o1_sc = __shfl_xor_sync(0xFFFFFFFFu, w1_sc, o);
            const unsigned long long o1_k = __shfl_xor_sync(0xFFFFFFFFu, w1_k, o);
            const bool o1_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)w1_h, o) != 0);
            gb_top2_insert(w0_sc, w0_k, w0_h, w1_sc, w1_k, w1_h, o0_sc, o0_k, o0_h);
            gb_top2_insert(w0_sc, w0_k, w0_h, w1_sc, w1_k, w1_h, o1_sc, o1_k, o1_h);
        }
        const bool has_thresh2 = w1_h;
        const double thresh2 = w1_sc;

        for (int sl = 0; sl < nslots; ++sl) {
            if (!(mask & (1u << sl)) || sl == topA) continue;
            const int c = c0 + tid + sl * 256;
            const float vf = vals[sl];
            const double x = (double)vf / tt;
            const unsigned int id = (unsigned int)(id0 + c);
            const double u = gb_uniform(base, (unsigned long long)id);
            const bool have_b = has_thresh2 || b1_h;
            const double bound2 = (has_thresh2 && b1_h) ? (b1_sc > thresh2 ? b1_sc : thresh2) : (b1_h ? b1_sc : thresh2);
            if (have_b && gb_beneath(bound2 - x, u, x, bound2)) continue;
            const double sc = x - log(-log(u));
            const unsigned long long k = gb_logit_key(vf, id);
            gb_top2_insert(b0_sc, b0_k, b0_h, b1_sc, b1_k, b1_h, sc, k, true);
        }
    } else {
        for (int c = c0 + tid; c < c1; c += 256) {
            const float vf = row[c];
            const double x = (double)vf / tt;
            const unsigned int id = (unsigned int)(id0 + c);
            const double u = gb_uniform(base, (unsigned long long)id);
            if (b1_h && gb_beneath(b1_sc - x, u, x, b1_sc)) continue;
            const double sc = x - log(-log(u));
            const unsigned long long k = gb_logit_key(vf, id);
            gb_top2_insert(b0_sc, b0_k, b0_h, b1_sc, b1_k, b1_h, sc, k, true);
        }
    }

    for (int o = 16; o > 0; o >>= 1) {
        const double o0_sc = __shfl_xor_sync(0xFFFFFFFFu, b0_sc, o);
        const unsigned long long o0_k = __shfl_xor_sync(0xFFFFFFFFu, b0_k, o);
        const bool o0_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)b0_h, o) != 0);
        const double o1_sc = __shfl_xor_sync(0xFFFFFFFFu, b1_sc, o);
        const unsigned long long o1_k = __shfl_xor_sync(0xFFFFFFFFu, b1_k, o);
        const bool o1_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)b1_h, o) != 0);
        gb_top2_insert(b0_sc, b0_k, b0_h, b1_sc, b1_k, b1_h, o0_sc, o0_k, o0_h);
        gb_top2_insert(b0_sc, b0_k, b0_h, b1_sc, b1_k, b1_h, o1_sc, o1_k, o1_h);
    }
    if (lane == 0) {
        s_s0[warp] = b0_sc; s_k0[warp] = b0_k; s_h0[warp] = b0_h ? 1 : 0;
        s_s1[warp] = b1_sc; s_k1[warp] = b1_k; s_h1[warp] = b1_h ? 1 : 0;
    }
    __syncthreads();
    if (warp == 0) {
        double r0_sc = (lane < 8) ? s_s0[lane] : neg_inf;
        unsigned long long r0_k = (lane < 8) ? s_k0[lane] : 0ull;
        bool r0_h = (lane < 8) ? (s_h0[lane] != 0) : false;
        double r1_sc = (lane < 8) ? s_s1[lane] : neg_inf;
        unsigned long long r1_k = (lane < 8) ? s_k1[lane] : 0ull;
        bool r1_h = (lane < 8) ? (s_h1[lane] != 0) : false;
        for (int o = 16; o > 0; o >>= 1) {
            const double o0_sc = __shfl_xor_sync(0xFFFFFFFFu, r0_sc, o);
            const unsigned long long o0_k = __shfl_xor_sync(0xFFFFFFFFu, r0_k, o);
            const bool o0_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)r0_h, o) != 0);
            const double o1_sc = __shfl_xor_sync(0xFFFFFFFFu, r1_sc, o);
            const unsigned long long o1_k = __shfl_xor_sync(0xFFFFFFFFu, r1_k, o);
            const bool o1_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)r1_h, o) != 0);
            gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, o0_sc, o0_k, o0_h);
            gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, o1_sc, o1_k, o1_h);
        }
        if (lane == 0) {
            GumbelTop2 out;
            out.p[0].score = r0_h ? r0_sc : neg_inf;
            out.p[0].key   = r0_h ? r0_k : 0ull;
            out.p[1].score = r1_h ? r1_sc : neg_inf;
            out.p[1].key   = r1_h ? r1_k : 0ull;
            part[(long long)s * gridDim.x + blockIdx.x] = out;
        }
    }
}

extern "C" __global__ void __launch_bounds__(32)
dsv41_ds_gumbel_top2_fin(const dsv41_sampling_gpu::GumbelTop2* __restrict__ part, int chunks, int S,
                         dsv41_sampling_gpu::GumbelTop2* __restrict__ out) {
    using namespace dsv41_sampling_gpu;
    const int s = blockIdx.x;
    if (s >= S) return;
    const int lane = threadIdx.x & 31;
    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
    double r0_sc = neg_inf, r1_sc = neg_inf;
    unsigned long long r0_k = 0ull, r1_k = 0ull;
    bool r0_h = false, r1_h = false;
    for (int j = lane; j < chunks; j += 32) {
        const GumbelTop2 g = part[(long long)s * chunks + j];
        gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, g.p[0].score, g.p[0].key, g.p[0].key != 0ull);
        gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, g.p[1].score, g.p[1].key, g.p[1].key != 0ull);
    }
    for (int o = 16; o > 0; o >>= 1) {
        const double o0_sc = __shfl_xor_sync(0xFFFFFFFFu, r0_sc, o);
        const unsigned long long o0_k = __shfl_xor_sync(0xFFFFFFFFu, r0_k, o);
        const bool o0_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)r0_h, o) != 0);
        const double o1_sc = __shfl_xor_sync(0xFFFFFFFFu, r1_sc, o);
        const unsigned long long o1_k = __shfl_xor_sync(0xFFFFFFFFu, r1_k, o);
        const bool o1_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)r1_h, o) != 0);
        gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, o0_sc, o0_k, o0_h);
        gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, o1_sc, o1_k, o1_h);
    }
    if (lane == 0) {
        GumbelTop2 res;
        res.p[0].score = r0_h ? r0_sc : neg_inf; res.p[0].key = r0_h ? r0_k : 0ull;
        res.p[1].score = r1_h ? r1_sc : neg_inf; res.p[1].key = r1_h ? r1_k : 0ull;
        out[s] = res;
    }
}

extern "C" __global__ void __launch_bounds__(32)
dsv41_ds_gumbel_top2_merge(const dsv41_sampling_gpu::GumbelTop2* __restrict__ gathered, int W, int S, int width, int step_i,
                           const dsv41_sampling_gpu::FullSlotParam* __restrict__ sparams,
                           int* __restrict__ out_tok, float* __restrict__ out_margin) {
    using namespace dsv41_sampling_gpu;
    const int s = threadIdx.x;
    if (s >= S) return;
    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
    double r0_sc = neg_inf, r1_sc = neg_inf;
    unsigned long long r0_k = 0ull, r1_k = 0ull;
    bool r0_h = false, r1_h = false;
    for (int w = 0; w < W; ++w) {
        const GumbelTop2 g = gathered[(long long)w * S + s];
        gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, g.p[0].score, g.p[0].key, g.p[0].key != 0ull);
        gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, g.p[1].score, g.p[1].key, g.p[1].key != 0ull);
    }
    const int tok = r0_h ? (int)(0xFFFFFFFFull - (r0_k & 0xFFFFFFFFull)) : 0;
    out_tok[(long long)s * width + step_i] = tok;
    if (out_margin) {
        float mg = -1.f;
        if (sparams[s].sampled) {
            if (!r1_h) mg = 20.f;
            else {
                const double m = r0_sc - r1_sc;
                mg = (m > 20.0) ? 20.f : ((m < 0.0) ? 0.f : (float)m);
            }
        }
        out_margin[(long long)s * width + step_i] = mg;
    }
}

extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_conf_finalize(const unsigned short* __restrict__ hid, const float* __restrict__ cw,
                       const unsigned short* __restrict__ w1,
                       const long long* __restrict__ row_ids, const int* __restrict__ out_tok,
                       int D, int R_mk, int S, int width, int logit_width, int emit_j, int vocab,
                       float* __restrict__ out_conf) {
    using namespace dsv41_sampling_gpu;
    __shared__ float s_red[8];
    const int idx = blockIdx.x;
    const int ej = (emit_j > 0 && emit_j <= width) ? emit_j : width;
    const int s = idx / ej;
    const int i = idx - s * ej;
    const int logical_row = s * width + i;
    const int physical_row = s * logit_width + i;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (s >= S) return;
    const unsigned short* hrow = hid + (long long)physical_row * D;
    float sum = 0.f;
    for (int t = tid; t < D; t += 256) {
        sum += gb_bf16_to_f32(hrow[t]) * cw[t];
    }
    const long long prev = (i == 0) ? row_ids[(long long)s * width] : (long long)out_tok[(long long)s * width + (i - 1)];
    if (prev >= 0 && prev < (long long)vocab) {
        const unsigned short* w1row = w1 + prev * R_mk;
        for (int r = tid; r < R_mk; r += 256) {
            sum += gb_bf16_to_f32(w1row[r]) * cw[D + r];
        }
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    if (lane == 0) s_red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        out_conf[logical_row] = (float)(1.0 / (1.0 + exp(-(double)tot)));
    }
}

// =================================================================================================
// Analytic Short-Prefix Draft Nucleus (K=64, alg=2) inside Graphed FULL Passes (0055/0056)
// Single L2-resident pass over anc.ptr (32 x 2048 chunks = 8 vals/thread) -> local Top-64 raw keys,
// exact FP64 (max_m, sum_exp), exact unrestricted GumbelTop2 -> 1 allGather (560 B/slot, <=2240 B) ->
// exact total-key bitonic merge + certified nucleus cutoff + fast-path / filtered-support Gumbel.
// =================================================================================================

extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_nuc64_chunk(const float* __restrict__ scores, int V, int chunk, int id0,
                     int width, int step_i,
                     const long long* __restrict__ row_pos,
                     const dsv41_sampling_gpu::FullSlotParam* __restrict__ sparams,
                     dsv41_sampling_gpu::DsNucRecord* __restrict__ part) {
    using namespace dsv41_sampling_gpu;
    __shared__ double s_s0[8], s_s1[8];
    __shared__ unsigned long long s_k0[8], s_k1[8];
    __shared__ int s_h0[8], s_h1[8];
    __shared__ double s_wmax[8], s_wsum[8];
    __shared__ double s_cmax, s_csum;
    __shared__ int hist[256];
    __shared__ unsigned long long s_prefix, s_mask;
    __shared__ int s_need, s_done, s_n;

    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const FullSlotParam pr = sparams[s];
    const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;
    const unsigned long long draw_pos = (unsigned long long)(row_pos[(long long)s * width + step_i] + 1LL);
    const unsigned long long base = gb_key_base(pr.seed, draw_pos);

    const float* row = scores + (long long)s * V;
    const int c0 = blockIdx.x * chunk;
    const int c1 = min(V, c0 + chunk);
    const int n_part = c1 > c0 ? (c1 - c0) : 0;
    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
    DsNucRecord* dst = part + (long long)s * gridDim.x + blockIdx.x;

    if (n_part <= 0) {
        if (tid < DS_NUC_K) dst->keys[tid] = 0ull;
        if (tid == 0) {
            dst->max_m = neg_inf;
            dst->sum_exp = 0.0;
            dst->top2.p[0].score = neg_inf; dst->top2.p[0].key = 0ull;
            dst->top2.p[1].score = neg_inf; dst->top2.p[1].key = 0ull;
        }
        return;
    }

    // 1. Single register load (chunk <= 2048 => at most 8 floats/thread, exact V bounds).
    float vals[8];
    unsigned int mask = 0u;
    int topA = -1;
    float topA_val = 0.f;
    double maxA = neg_inf;
    double t_max_v = neg_inf;
    const int nslots = (chunk <= 8 * 256) ? ((chunk + 255) / 256) : 8;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
        vals[sl] = 0.f;
        if (sl < nslots) {
            const int c = c0 + tid + sl * 256;
            if (c < c1) {
                const float vf = row[c];
                vals[sl] = vf;
                mask |= (1u << sl);
                const double dv = (double)vf;
                if (dv > t_max_v) t_max_v = dv;
                const double x = dv / tt;
                if (topA < 0 || x > maxA) {
                    maxA = x;
                    topA = sl;
                    topA_val = vf;
                }
            }
        }
    }

    // 2. Exact chunk raw-logit max_m and FP64 sum_exp over valid lanes only.
    double wm = t_max_v;
    for (int o = 16; o > 0; o >>= 1) {
        const double om = __shfl_xor_sync(0xFFFFFFFFu, wm, o);
        if (om > wm) wm = om;
    }
    if (lane == 0) s_wmax[warp] = wm;
    __syncthreads();
    if (tid == 0) {
        double cm = neg_inf;
        for (int w = 0; w < 8; ++w) if (s_wmax[w] > cm) cm = s_wmax[w];
        s_cmax = cm;
    }
    __syncthreads();
    const double cmax = s_cmax;

    double t_sum = 0.0;
    if (isfinite(cmax)) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
            if (mask & (1u << sl)) {
                t_sum += exp(((double)vals[sl] - cmax) / tt);
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) t_sum += __shfl_xor_sync(0xFFFFFFFFu, t_sum, o);
    if (lane == 0) s_wsum[warp] = t_sum;
    __syncthreads();
    if (tid == 0) {
        double cs = 0.0;
        for (int w = 0; w < 8; ++w) cs += s_wsum[w];
        s_csum = cs;
    }

    // 3. Exact unrestricted GumbelTop2 over the same register values (1-first warp-Top2 gb_beneath pruning).
    double b0_sc = neg_inf, b1_sc = neg_inf;
    unsigned long long b0_k = 0ull, b1_k = 0ull;
    bool b0_h = false, b1_h = false;

    if (!pr.sampled) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
            if (mask & (1u << sl)) {
                const int c = c0 + tid + sl * 256;
                const float vf = vals[sl];
                const unsigned int id = (unsigned int)(id0 + c);
                gb_top2_insert(b0_sc, b0_k, b0_h, b1_sc, b1_k, b1_h, (double)vf, gb_logit_key(vf, id), true);
            }
        }
    } else {
        if (topA >= 0) {
            const int c = c0 + tid + topA * 256;
            const double x = (double)topA_val / tt;
            const unsigned int id = (unsigned int)(id0 + c);
            const double sc = x - log(-log(gb_uniform(base, (unsigned long long)id)));
            const unsigned long long k = gb_logit_key(topA_val, id);
            gb_top2_insert(b0_sc, b0_k, b0_h, b1_sc, b1_k, b1_h, sc, k, true);
        }
        double w0_sc = b0_sc, w1_sc = b1_sc;
        unsigned long long w0_k = b0_k, w1_k = b1_k;
        bool w0_h = b0_h, w1_h = b1_h;
        for (int o = 16; o > 0; o >>= 1) {
            const double o0_sc = __shfl_xor_sync(0xFFFFFFFFu, w0_sc, o);
            const unsigned long long o0_k = __shfl_xor_sync(0xFFFFFFFFu, w0_k, o);
            const bool o0_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)w0_h, o) != 0);
            const double o1_sc = __shfl_xor_sync(0xFFFFFFFFu, w1_sc, o);
            const unsigned long long o1_k = __shfl_xor_sync(0xFFFFFFFFu, w1_k, o);
            const bool o1_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)w1_h, o) != 0);
            gb_top2_insert(w0_sc, w0_k, w0_h, w1_sc, w1_k, w1_h, o0_sc, o0_k, o0_h);
            gb_top2_insert(w0_sc, w0_k, w0_h, w1_sc, w1_k, w1_h, o1_sc, o1_k, o1_h);
        }
        const bool has_thresh2 = w1_h;
        const double thresh2 = w1_sc;

#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
            if (!(mask & (1u << sl)) || sl == topA) continue;
            const int c = c0 + tid + sl * 256;
            const float vf = vals[sl];
            const double x = (double)vf / tt;
            const unsigned int id = (unsigned int)(id0 + c);
            const double u = gb_uniform(base, (unsigned long long)id);
            const bool have_b = has_thresh2 || b1_h;
            const double bound2 = (has_thresh2 && b1_h) ? (b1_sc > thresh2 ? b1_sc : thresh2) : (b1_h ? b1_sc : thresh2);
            if (have_b && gb_beneath(bound2 - x, u, x, bound2)) continue;
            const double sc = x - log(-log(u));
            const unsigned long long k = gb_logit_key(vf, id);
            gb_top2_insert(b0_sc, b0_k, b0_h, b1_sc, b1_k, b1_h, sc, k, true);
        }
    }

    for (int o = 16; o > 0; o >>= 1) {
        const double o0_sc = __shfl_xor_sync(0xFFFFFFFFu, b0_sc, o);
        const unsigned long long o0_k = __shfl_xor_sync(0xFFFFFFFFu, b0_k, o);
        const bool o0_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)b0_h, o) != 0);
        const double o1_sc = __shfl_xor_sync(0xFFFFFFFFu, b1_sc, o);
        const unsigned long long o1_k = __shfl_xor_sync(0xFFFFFFFFu, b1_k, o);
        const bool o1_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)b1_h, o) != 0);
        gb_top2_insert(b0_sc, b0_k, b0_h, b1_sc, b1_k, b1_h, o0_sc, o0_k, o0_h);
        gb_top2_insert(b0_sc, b0_k, b0_h, b1_sc, b1_k, b1_h, o1_sc, o1_k, o1_h);
    }
    if (lane == 0) {
        s_s0[warp] = b0_sc; s_k0[warp] = b0_k; s_h0[warp] = b0_h ? 1 : 0;
        s_s1[warp] = b1_sc; s_k1[warp] = b1_k; s_h1[warp] = b1_h ? 1 : 0;
    }
    __syncthreads();
    if (warp == 0) {
        double r0_sc = (lane < 8) ? s_s0[lane] : neg_inf;
        unsigned long long r0_k = (lane < 8) ? s_k0[lane] : 0ull;
        bool r0_h = (lane < 8) ? (s_h0[lane] != 0) : false;
        double r1_sc = (lane < 8) ? s_s1[lane] : neg_inf;
        unsigned long long r1_k = (lane < 8) ? s_k1[lane] : 0ull;
        bool r1_h = (lane < 8) ? (s_h1[lane] != 0) : false;
        for (int o = 16; o > 0; o >>= 1) {
            const double o0_sc = __shfl_xor_sync(0xFFFFFFFFu, r0_sc, o);
            const unsigned long long o0_k = __shfl_xor_sync(0xFFFFFFFFu, r0_k, o);
            const bool o0_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)r0_h, o) != 0);
            const double o1_sc = __shfl_xor_sync(0xFFFFFFFFu, r1_sc, o);
            const unsigned long long o1_k = __shfl_xor_sync(0xFFFFFFFFu, r1_k, o);
            const bool o1_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)r1_h, o) != 0);
            gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, o0_sc, o0_k, o0_h);
            gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, o1_sc, o1_k, o1_h);
        }
        if (lane == 0) {
            dst->max_m = cmax;
            dst->sum_exp = s_csum;
            dst->top2.p[0].score = r0_h ? r0_sc : neg_inf;
            dst->top2.p[0].key   = r0_h ? r0_k : 0ull;
            dst->top2.p[1].score = r1_h ? r1_sc : neg_inf;
            dst->top2.p[1].key   = r1_h ? r1_k : 0ull;
        }
    }

    // 4. Exact chunk Top-64 raw keys via 8-pass byte radix-select over register vals[] (unique 64-bit global keys).
    const int c_need = n_part < DS_NUC_K ? n_part : DS_NUC_K;
    if (n_part <= DS_NUC_K) {
        if (tid == 0) s_n = 0;
        __syncthreads();
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
            if (mask & (1u << sl)) {
                const int c = c0 + tid + sl * 256;
                const unsigned long long u = gb_logit_key(vals[sl], (unsigned int)(id0 + c));
                const int at = atomicAdd(&s_n, 1);
                if (at < DS_NUC_K) dst->keys[at] = u;
            }
        }
        if (tid >= c_need && tid < DS_NUC_K) dst->keys[tid] = 0ull;
        return;
    }

    if (tid == 0) { s_prefix = 0ull; s_mask = 0ull; s_need = c_need; s_done = 0; }
    __syncthreads();
    for (int shift = 56; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const unsigned long long rprefix = s_prefix, rmask = s_mask;
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
            if (mask & (1u << sl)) {
                const int c = c0 + tid + sl * 256;
                const unsigned long long u = gb_logit_key(vals[sl], (unsigned int)(id0 + c));
                if ((u & rmask) == rprefix) atomicAdd(&hist[(u >> shift) & 255], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int need = s_need, d = 255;
            for (; d > 0 && hist[d] < need; --d) need -= hist[d];
            s_need = need;
            s_prefix = rprefix | ((unsigned long long)d << shift);
            s_mask = rmask | (255ull << shift);
            s_done = (hist[d] == need);
        }
        __syncthreads();
        if (s_done) break;
    }
    const unsigned long long rprefix = s_prefix, rmask = s_mask;
    if (tid == 0) s_n = 0;
    __syncthreads();
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
        if (mask & (1u << sl)) {
            const int c = c0 + tid + sl * 256;
            const unsigned long long u = gb_logit_key(vals[sl], (unsigned int)(id0 + c));
            if ((u & rmask) >= rprefix) {
                const int at = atomicAdd(&s_n, 1);
                if (at < DS_NUC_K) dst->keys[at] = u;
            }
        }
    }
    if (tid >= c_need && tid < DS_NUC_K) dst->keys[tid] = 0ull;
}

extern "C" __global__ void __launch_bounds__(512)
dsv41_ds_nuc64_fin(const dsv41_sampling_gpu::DsNucRecord* __restrict__ part, int chunks, int S,
                   const dsv41_sampling_gpu::FullSlotParam* __restrict__ sparams,
                   dsv41_sampling_gpu::DsNucRecord* __restrict__ out) {
    using namespace dsv41_sampling_gpu;
    __shared__ unsigned long long s_keys[2048];
    const int s = blockIdx.x;
    if (s >= S) return;
    const int tid = threadIdx.x;
    const int total = chunks * DS_NUC_K;
    int m = 1;
    while (m < total) m <<= 1;
    if (m > 2048) m = 2048;

    const DsNucRecord* base_part = part + (long long)s * chunks;
    for (int i = tid; i < m; i += 512) {
        if (i < total) {
            const int ch = i / DS_NUC_K;
            const int ki = i - ch * DS_NUC_K;
            s_keys[i] = base_part[ch].keys[ki];
        } else {
            s_keys[i] = 0ull;
        }
    }
    __syncthreads();

    for (int size = 2; size <= m; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < m; i += 512) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long a = s_keys[i], b = s_keys[j];
                    if (desc ? a < b : a > b) { s_keys[i] = b; s_keys[j] = a; }
                }
            }
            __syncthreads();
        }
    }

    if (tid < DS_NUC_K) out[s].keys[tid] = s_keys[tid];

    // Warp 0 reduces FP64 (max_m, sum_exp) and exact unrestricted GumbelTop2 across all chunks.
    if (tid < 32) {
        const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);
        const double tt = sparams[s].temp > 1e-6 ? sparams[s].temp : 1e-6;
        double rmax = neg_inf;
        double r0_sc = neg_inf, r1_sc = neg_inf;
        unsigned long long r0_k = 0ull, r1_k = 0ull;
        bool r0_h = false, r1_h = false;
        for (int j = tid; j < chunks; j += 32) {
            const double cm = base_part[j].max_m;
            if (cm > rmax) rmax = cm;
            const GumbelTop2 g = base_part[j].top2;
            gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, g.p[0].score, g.p[0].key, g.p[0].key != 0ull);
            gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, g.p[1].score, g.p[1].key, g.p[1].key != 0ull);
        }
        for (int o = 16; o > 0; o >>= 1) {
            const double om = __shfl_xor_sync(0xFFFFFFFFu, rmax, o);
            if (om > rmax) rmax = om;
            const double o0_sc = __shfl_xor_sync(0xFFFFFFFFu, r0_sc, o);
            const unsigned long long o0_k = __shfl_xor_sync(0xFFFFFFFFu, r0_k, o);
            const bool o0_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)r0_h, o) != 0);
            const double o1_sc = __shfl_xor_sync(0xFFFFFFFFu, r1_sc, o);
            const unsigned long long o1_k = __shfl_xor_sync(0xFFFFFFFFu, r1_k, o);
            const bool o1_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)r1_h, o) != 0);
            gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, o0_sc, o0_k, o0_h);
            gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, o1_sc, o1_k, o1_h);
        }
        double rsum = 0.0;
        if (isfinite(rmax)) {
            for (int j = tid; j < chunks; j += 32) {
                const double cm = base_part[j].max_m;
                if (isfinite(cm)) rsum += base_part[j].sum_exp * exp((cm - rmax) / tt);
            }
        }
        for (int o = 16; o > 0; o >>= 1) rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, o);
        if (tid == 0) {
            out[s].max_m = rmax;
            out[s].sum_exp = rsum;
            out[s].top2.p[0].score = r0_h ? r0_sc : neg_inf;
            out[s].top2.p[0].key   = r0_h ? r0_k : 0ull;
            out[s].top2.p[1].score = r1_h ? r1_sc : neg_inf;
            out[s].top2.p[1].key   = r1_h ? r1_k : 0ull;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
dsv41_ds_nuc64_merge_v2(const dsv41_sampling_gpu::DsNucRecord* __restrict__ gathered, int W, int S, int width, int step_i,
                     const long long* __restrict__ row_pos,
                     const dsv41_sampling_gpu::FullSlotParam* __restrict__ sparams,
                     double gamma,
                     int* __restrict__ out_tok, float* __restrict__ out_margin) {
    using namespace dsv41_sampling_gpu;
    __shared__ unsigned long long s_keys[128];
    __shared__ double s_w[128];
    __shared__ double s_max_m, s_z, s_cum;
    __shared__ int s_cert, s_keep, s_ok_init;
    __shared__ unsigned long long s_cut;
    __shared__ double s_r0_sc, s_r1_sc;
    __shared__ unsigned long long s_r0_k, s_r1_k;
    __shared__ int s_r0_h, s_r1_h;
    __shared__ double s_w0_sc[4], s_w1_sc[4];
    __shared__ unsigned long long s_w0_k[4], s_w1_k[4];
    __shared__ int s_w0_h[4], s_w1_h[4];

    const int s = blockIdx.x;
    if (s >= S) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const FullSlotParam pr = sparams[s];
    const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;
    const double neg_inf = -__longlong_as_double(0x7FF0000000000000LL);

    // 1. Merge exact unrestricted GumbelTop2 across all W ranks (used for mixed p>=1 slots, fast-path, and uncertified fallback).
    if (tid == 0) {
        double r0_sc = neg_inf, r1_sc = neg_inf;
        unsigned long long r0_k = 0ull, r1_k = 0ull;
        bool r0_h = false, r1_h = false;
        for (int w = 0; w < W; ++w) {
            const GumbelTop2 g = gathered[(long long)w * S + s].top2;
            gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, g.p[0].score, g.p[0].key, g.p[0].key != 0ull);
            gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, g.p[1].score, g.p[1].key, g.p[1].key != 0ull);
        }
        s_r0_sc = r0_sc; s_r0_k = r0_k; s_r0_h = r0_h ? 1 : 0;
        s_r1_sc = r1_sc; s_r1_k = r1_k; s_r1_h = r1_h ? 1 : 0;
    }
    __syncthreads();

    const bool do_nuc = (pr.sampled != 0 && pr.top_p > 0.0 && pr.top_p < 1.0 && W * DS_NUC_K <= 128);
    if (!do_nuc) {
        if (tid == 0) {
            const int tok = s_r0_h ? (int)(0xFFFFFFFFull - (s_r0_k & 0xFFFFFFFFull)) : 0;
            out_tok[(long long)s * width + step_i] = tok;
            if (out_margin) {
                float mg = -1.f;
                if (pr.sampled) {
                    if (!s_r1_h) mg = 20.f;
                    else {
                        const double m = s_r0_sc - s_r1_sc;
                        mg = (m > 20.0) ? 20.f : ((m < 0.0) ? 0.f : (float)m);
                    }
                }
                out_margin[(long long)s * width + step_i] = mg;
            }
        }
        return;
    }

    // 2. Load sorted per-rank Top-64 keys (reverse rank 1 for W==2 bitonic merge) and compute exact cutoff + global FP64 Z.
    const int C = W * DS_NUC_K;
    if (tid < C) {
        const int w = tid / DS_NUC_K;
        const int j = tid - w * DS_NUC_K;
        const unsigned long long kk = gathered[(long long)w * S + s].keys[j];
        if (W == 2) {
            s_keys[w == 0 ? j : (2 * DS_NUC_K - 1 - j)] = kk;
        } else {
            s_keys[tid] = kk;
        }
    } else if (tid < 128) {
        s_keys[tid] = 0ull;
    }
    if (tid == 0) {
        double max_m = neg_inf;
        unsigned long long cut = 0ull;
        for (int w = 0; w < W; ++w) {
            const DsNucRecord& rec = gathered[(long long)w * S + s];
            if (rec.max_m > max_m) max_m = rec.max_m;
            const unsigned long long wk = rec.keys[DS_NUC_K - 1];
            if (wk > cut) cut = wk;
        }
        double z = 0.0;
        if (isfinite(max_m)) {
            for (int w = 0; w < W; ++w) {
                const DsNucRecord& rec = gathered[(long long)w * S + s];
                if (isfinite(rec.max_m)) z += rec.sum_exp * exp((rec.max_m - max_m) / tt);
            }
        }
        s_max_m = max_m;
        s_z = z;
        s_cut = cut;
    }
    __syncthreads();

    // 3. Bitonic merge of 128 keys (7 steps for W==2).
    if (W == 2) {
        for (int stride = DS_NUC_K; stride > 0; stride >>= 1) {
            const int j = tid ^ stride;
            if (j > tid) {
                const unsigned long long a = s_keys[tid], b = s_keys[j];
                if (a < b) { s_keys[tid] = b; s_keys[j] = a; }
            }
            __syncthreads();
        }
    } else {
        for (int size = 2; size <= 128; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                const int j = tid ^ stride;
                if (j > tid) {
                    const bool desc = (tid & size) == 0;
                    const unsigned long long a = s_keys[tid], b = s_keys[j];
                    if (desc ? a < b : a > b) { s_keys[tid] = b; s_keys[j] = a; }
                }
                __syncthreads();
            }
        }
    }

    // 4. Inclusive total-key certified prefix (key != 0ull && key >= cut).
    if (tid == 0) {
        int lo = 0, hi = C;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_keys[mid] != 0ull && s_keys[mid] >= s_cut) lo = mid + 1;
            else hi = mid;
        }
        const int cert = lo;
        const double top = cert > 0 ? (double)gb_key_val(s_keys[0]) : neg_inf;
        s_cert = cert;
        if (cert >= 1 && isfinite(s_max_m) && isfinite(s_z) && s_z > 0.0 && top == s_max_m) {
            s_ok_init = 1;
        } else {
            s_ok_init = 0;
            s_keep = -1;
        }
    }
    __syncthreads();

    if (s_ok_init) {
        const int cert = s_cert;
        const double max_m = s_max_m;
        s_w[tid] = (tid < cert) ? exp(((double)gb_key_val(s_keys[tid]) - max_m) / tt) : 0.0;
        __syncthreads();
        if (tid == 0) {
            const double z = s_z;
            double cum = 0.0;
            int below = 0;
            bool crossed = false;
            for (int j = 0; j < cert; ++j) {
                cum += s_w[j] / z;
                if (cum < pr.top_p) {
                    below++;
                } else {
                    crossed = true;
                    break;
                }
            }
            int keep = -1;
            if (crossed || s_cut == 0ull) {
                int kp = below + 1;
                if (kp > cert) kp = cert;
                keep = kp > 1 ? kp : 1;
            }
            s_cum = cum;
            s_keep = keep;
        }
    }
    __syncthreads();

    const int keep = s_keep;
    // Uncertified fallback: when gamma == 0 (or non-soft), exact unrestricted GumbelTop2;
    // when gamma > 0 (0066), exact soft survival penalty delta = gamma * log((top_p - cum) / (1 - cum)) on outside keys.
    if (keep < 0) {
        const bool do_soft = (gamma > 0.0 && s_ok_init && s_cut != 0ull && s_cert >= 1 &&
                              isfinite(s_cum) && s_cum >= 0.0 && s_cum < pr.top_p && pr.top_p < 1.0);
        // Fast-path: if soft fallback is off OR both unrestricted winners are already inside the certified prefix,
        // a nonpositive outside penalty cannot change Top-1, Top-2, or margin.
        if (!do_soft || (s_r0_h && s_r0_k >= s_cut && s_r1_h && s_r1_k >= s_cut)) {
            if (tid == 0) {
                const int tok = s_r0_h ? (int)(0xFFFFFFFFull - (s_r0_k & 0xFFFFFFFFull)) : 0;
                out_tok[(long long)s * width + step_i] = tok;
                if (out_margin) {
                    float mg = -1.f;
                    if (!s_r1_h) mg = 20.f;
                    else {
                        const double m = s_r0_sc - s_r1_sc;
                        mg = (m > 20.0) ? 20.f : ((m < 0.0) ? 0.f : (float)m);
                    }
                    out_margin[(long long)s * width + step_i] = mg;
                }
            }
            return;
        }
        const int cert = s_cert;
        const double rem = 1.0 - s_cum;
        const double rho = (rem > 1e-12) ? fmin(1.0, fmax(1e-6, (pr.top_p - s_cum) / rem)) : 1e-6;
        const double delta = gamma * log(rho);
        const unsigned long long draw_pos = (unsigned long long)(row_pos[(long long)s * width + step_i] + 1LL);
        const unsigned long long base = gb_key_base(pr.seed, draw_pos);
        double f0_sc = neg_inf, f1_sc = neg_inf;
        unsigned long long f0_k = 0ull, f1_k = 0ull;
        bool f0_h = false, f1_h = false;
        if (tid < cert) {
            const unsigned long long kk = s_keys[tid];
            const unsigned long long id = 0xFFFFFFFFull - (kk & 0xFFFFFFFFull);
            const double sc = (double)gb_key_val(kk) / tt - log(-log(gb_uniform(base, id)));
            gb_top2_insert(f0_sc, f0_k, f0_h, f1_sc, f1_k, f1_h, sc, kk, true);
        }
        for (int o = 16; o > 0; o >>= 1) {
            const double o0_sc = __shfl_xor_sync(0xFFFFFFFFu, f0_sc, o);
            const unsigned long long o0_k = __shfl_xor_sync(0xFFFFFFFFu, f0_k, o);
            const bool o0_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)f0_h, o) != 0);
            const double o1_sc = __shfl_xor_sync(0xFFFFFFFFu, f1_sc, o);
            const unsigned long long o1_k = __shfl_xor_sync(0xFFFFFFFFu, f1_k, o);
            const bool o1_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)f1_h, o) != 0);
            gb_top2_insert(f0_sc, f0_k, f0_h, f1_sc, f1_k, f1_h, o0_sc, o0_k, o0_h);
            gb_top2_insert(f0_sc, f0_k, f0_h, f1_sc, f1_k, f1_h, o1_sc, o1_k, o1_h);
        }
        if (lane == 0) {
            s_w0_sc[warp] = f0_sc; s_w0_k[warp] = f0_k; s_w0_h[warp] = f0_h ? 1 : 0;
            s_w1_sc[warp] = f1_sc; s_w1_k[warp] = f1_k; s_w1_h[warp] = f1_h ? 1 : 0;
        }
        __syncthreads();
        if (tid == 0) {
            double r0_sc = neg_inf, r1_sc = neg_inf;
            unsigned long long r0_k = 0ull, r1_k = 0ull;
            bool r0_h = false, r1_h = false;
            for (int w = 0; w < 4; ++w) {
                gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, s_w0_sc[w], s_w0_k[w], s_w0_h[w] != 0);
                gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, s_w1_sc[w], s_w1_k[w], s_w1_h[w] != 0);
            }
            if (s_r0_h && s_r0_k < s_cut) {
                gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, s_r0_sc + delta, s_r0_k, true);
            }
            if (s_r1_h && s_r1_k < s_cut) {
                gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, s_r1_sc + delta, s_r1_k, true);
            }
            const int tok = r0_h ? (int)(0xFFFFFFFFull - (r0_k & 0xFFFFFFFFull)) : 0;
            out_tok[(long long)s * width + step_i] = tok;
            if (out_margin) {
                float mg = -1.f;
                if (!r1_h) mg = 20.f;
                else {
                    const double m = r0_sc - r1_sc;
                    mg = (m > 20.0) ? 20.f : ((m < 0.0) ? 0.f : (float)m);
                }
                out_margin[(long long)s * width + step_i] = mg;
            }
        }
        return;
    }

    // Fast-path 1: singleton certified nucleus.
    if (keep == 1) {
        if (tid == 0) {
            const int tok = (int)(0xFFFFFFFFull - (s_keys[0] & 0xFFFFFFFFull));
            out_tok[(long long)s * width + step_i] = tok;
            if (out_margin) out_margin[(long long)s * width + step_i] = 20.f;
        }
        return;
    }

    // Fast-path 2: both unrestricted Top-2 winners lie inside the certified top-keep total-order prefix!
    const unsigned long long min_nuc_key = s_keys[keep - 1];
    if (s_r0_h && s_r0_k >= min_nuc_key && s_r1_h && s_r1_k >= min_nuc_key) {
        if (tid == 0) {
            const int tok = (int)(0xFFFFFFFFull - (s_r0_k & 0xFFFFFFFFull));
            out_tok[(long long)s * width + step_i] = tok;
            if (out_margin) {
                const double m = s_r0_sc - s_r1_sc;
                out_margin[(long long)s * width + step_i] = (m > 20.0) ? 20.f : ((m < 0.0) ? 0.f : (float)m);
            }
        }
        return;
    }

    // Filtered-support keyed Gumbel Top-2 over certified prefix 0..keep-1 (<= 128 tokens, 1/thread!).
    const unsigned long long draw_pos = (unsigned long long)(row_pos[(long long)s * width + step_i] + 1LL);
    const unsigned long long base = gb_key_base(pr.seed, draw_pos);
    double f0_sc = neg_inf, f1_sc = neg_inf;
    unsigned long long f0_k = 0ull, f1_k = 0ull;
    bool f0_h = false, f1_h = false;
    if (tid < keep) {
        const unsigned long long kk = s_keys[tid];
        const unsigned long long id = 0xFFFFFFFFull - (kk & 0xFFFFFFFFull);
        const double sc = (double)gb_key_val(kk) / tt - log(-log(gb_uniform(base, id)));
        gb_top2_insert(f0_sc, f0_k, f0_h, f1_sc, f1_k, f1_h, sc, kk, true);
    }
    for (int o = 16; o > 0; o >>= 1) {
        const double o0_sc = __shfl_xor_sync(0xFFFFFFFFu, f0_sc, o);
        const unsigned long long o0_k = __shfl_xor_sync(0xFFFFFFFFu, f0_k, o);
        const bool o0_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)f0_h, o) != 0);
        const double o1_sc = __shfl_xor_sync(0xFFFFFFFFu, f1_sc, o);
        const unsigned long long o1_k = __shfl_xor_sync(0xFFFFFFFFu, f1_k, o);
        const bool o1_h = (__shfl_xor_sync(0xFFFFFFFFu, (int)f1_h, o) != 0);
        gb_top2_insert(f0_sc, f0_k, f0_h, f1_sc, f1_k, f1_h, o0_sc, o0_k, o0_h);
        gb_top2_insert(f0_sc, f0_k, f0_h, f1_sc, f1_k, f1_h, o1_sc, o1_k, o1_h);
    }
    if (lane == 0) {
        s_w0_sc[warp] = f0_sc; s_w0_k[warp] = f0_k; s_w0_h[warp] = f0_h ? 1 : 0;
        s_w1_sc[warp] = f1_sc; s_w1_k[warp] = f1_k; s_w1_h[warp] = f1_h ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0) {
        double r0_sc = neg_inf, r1_sc = neg_inf;
        unsigned long long r0_k = 0ull, r1_k = 0ull;
        bool r0_h = false, r1_h = false;
        for (int w = 0; w < 4; ++w) {
            gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, s_w0_sc[w], s_w0_k[w], s_w0_h[w] != 0);
            gb_top2_insert(r0_sc, r0_k, r0_h, r1_sc, r1_k, r1_h, s_w1_sc[w], s_w1_k[w], s_w1_h[w] != 0);
        }
        const int tok = r0_h ? (int)(0xFFFFFFFFull - (r0_k & 0xFFFFFFFFull)) : 0;
        out_tok[(long long)s * width + step_i] = tok;
        if (out_margin) {
            float mg = -1.f;
            if (!r1_h) mg = 20.f;
            else {
                const double m = r0_sc - r1_sc;
                mg = (m > 20.0) ? 20.f : ((m < 0.0) ? 0.f : (float)m);
            }
            out_margin[(long long)s * width + step_i] = mg;
        }
    }
}
