// Warp-specialized last-only prompt GDN (4 producer + 8 chain warps): 0-ULP bit-exact with qwen4_gdn_chain.
namespace qwen4_gdn_fused_ns {
constexpr int STEPS = 16, TPR = 2, CH = 256, PR = 128, THREADS = CH + PR;
constexpr int ROW = (DK + DK + DV) * 4 + 16;
constexpr int STAGE = STEPS * ROW;
constexpr int SMEM = 2 * STAGE + 2 * STEPS * DV * 4 + STEPS * 2 * DK * 4 + STEPS * 4;
constexpr int XW = STEPS + TAPS - 1;

__device__ __forceinline__ void pbar() { asm volatile("bar.sync 1, 128;\n" ::: "memory"); }
__device__ __forceinline__ void cbar() { asm volatile("bar.sync 2, 256;\n" ::: "memory"); }

__device__ __forceinline__ float tree2(float (&x)[16]) {
#pragma unroll
    for (int h = 8; h >= 1; h >>= 1)
#pragma unroll
        for (int i = 0; i < h; ++i) x[i] = x[i] + x[i + h];
    return x[0] + __shfl_xor_sync(0xffffffffu, x[0], 1);
}

struct Rows {
    float xw[3][XW];
    float b, a;
};

__device__ __forceinline__ void load_rows(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                                          int C, int PW, int NV, int r0, int n, const int (&ch)[3], int hv, int p,
                                          Rows& in) {
#pragma unroll
    for (int c3 = 0; c3 < 3; ++c3) {
        const int c = ch[c3];
#pragma unroll
        for (int k = 0; k < XW; ++k) {
            const int at = r0 + k;
            in.xw[c3][k] = k < n + TAPS - 1
                               ? (at < TAPS - 1 ? __bfloat162float(cs[(size_t)at * C + c])
                                                : __bfloat162float(P[(size_t)(at - (TAPS - 1)) * PW + c]))
                               : 0.0f;
        }
    }
    if (p < n) {
        const int r = r0 + p;
        in.b = __bfloat162float(P[(size_t)r * PW + C + NV * DV + hv]);
        in.a = __bfloat162float(P[(size_t)r * PW + C + NV * DV + NV + hv]);
    }
}

__device__ __forceinline__ void front_rows(const Rows& in, const float (&w)[3][TAPS], float nea, float dtb, int n,
                                           int p, int weight_flags, unsigned char* base, float (*x)[2][DK]) {
#pragma unroll
    for (int c3 = 0; c3 < 3; ++c3) {
#pragma unroll
        for (int j = 0; j < STEPS; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (int tap = 0; tap < TAPS; ++tap) acc = acc + w[c3][tap] * in.xw[c3][j + tap];
            const float conv = (weight_flags & 8) ? bf(acc) : acc;
            const float o = bf(siluf_(conv));
            if (j < n) {
                if (c3 < 2) x[j][c3][p] = o;
                else reinterpret_cast<float*>(base + j * ROW + 2 * DK * 4)[p] = o;
            }
        }
    }
    if (p < n) {
        float* gbp = reinterpret_cast<float*>(base + p * ROW + (2 * DK + DV) * 4);
        gbp[0] = expf(nea * softplusf_(in.a + dtb));
        gbp[1] = bf(sigmoidf_(in.b));
    }
    pbar();
    const int warp = p >> 5, lane = p & 31;
    for (int task = warp; task < 2 * n; task += PR / 32) {
        const int j = task >> 1, which = task & 1;
        float v4[4], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4[i] = x[j][which][lane * 4 + i];
            ss = ss + v4[i] * v4[i];
        }
        ss = warp_sum(ss);
        float inv = 1.0f / sqrtf(ss + 1e-6f);
        if (which == 0) inv = inv * (1.0f / sqrtf((float)DK));
        float* dst = reinterpret_cast<float*>(base + j * ROW + (which == 0 ? DK * 4 : 0));
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v4[i] * inv;
    }
}

__device__ __forceinline__ void norm_rows(const float (*ys)[DV], const __nv_bfloat16* __restrict__ P,
                                          const void* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
                                          float* __restrict__ xs, int C, int PW, int NV, int r0, int n, int hv,
                                          int gate, int weight_flags, float* rinv) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    cbar();
    for (int j = warp; j < n; j += CH / 32) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = ys[j][lane * 4 + i];
            ss = ss + y * y;
        }
        ss = warp_sum(ss);
        if (lane == 0) rinv[j] = 1.0f / sqrtf(ss / (float)DV + eps);
    }
    cbar();
    constexpr int HALF = STEPS / 2;
    const int h = tid >> 7, p = tid & 127;
    float zs[HALF];
#pragma unroll
    for (int k = 0; k < HALF; ++k) {
        const int j = h * HALF + k;
        zs[k] = j < n ? __bfloat162float(P[(size_t)(r0 + j) * PW + C + hv * DV + p]) : 0.0f;
    }
    const float nw = (weight_flags & 2) ? static_cast<const float*>(norm_w)[p]
                                        : __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[p]);
#pragma unroll
    for (int k = 0; k < HALF; ++k) {
        const int j = h * HALF + k;
        if (j >= n) break;
        const int r = r0 + j;
        const float weighted = bf(ys[j][p] * rinv[j]) * nw;
        const float yn = (weight_flags & 4) ? weighted : bf(weighted);
        const float z = zs[k];
        const float o = bf(yn * (gate ? sigmoidf_(z) : siluf_(z)));
        out[(size_t)r * NV * DV + hv * DV + p] = __float2bfloat16_rn(o);
        const float gs = warp_sum(o);
        if (lane == 0) xs[(size_t)r * (NV * DV / 32) + hv * (DV / 32) + (p >> 5)] = gs;
    }
}
}  // namespace qwen4_gdn_fused_ns

extern "C" __global__ void __launch_bounds__(qwen4_gdn_fused_ns::THREADS) qwen4_gdn_fused(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ cw, const float* state_in, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const void* __restrict__ norm_w, float eps, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs, float* state_out,
        int NK, int NV, int gate, int weight_flags) {
    using namespace qwen4_gdn_fused_ns;
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* stage = smem;
    float (*ysb)[STEPS][DV] = reinterpret_cast<float (*)[STEPS][DV]>(smem + 2 * STAGE);
    float (*xb)[2][DK] = reinterpret_cast<float (*)[2][DK]>(smem + 2 * STAGE + 2 * STEPS * DV * 4);
    float* rinv = reinterpret_cast<float*>(smem + 2 * STAGE + 2 * STEPS * DV * 4 + STEPS * 2 * DK * 4);
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int hv = static_cast<int>(blockIdx.x), hk = hv / (NV / NK);
    const bool producer = threadIdx.x >= CH;
    const int p = threadIdx.x - CH;
    const int batches = (rows + STEPS - 1) / STEPS;
    const int ch[3] = {hk * DK + p, NK * DK + hk * DK + p, 2 * NK * DK + hv * DV + p};
    float w[3][TAPS];
    float nea = 0.0f, dtb = 0.0f;
    auto fill = [&](int bi) {
        const int r0 = bi * STEPS, n = min(STEPS, rows - r0);
        Rows in;
        load_rows(P, cs, C, PW, NV, r0, n, ch, hv, p, in);
        front_rows(in, w, nea, dtb, n, p, weight_flags, stage + (bi & 1) * STAGE, xb);
    };
    constexpr int L = 32 / TPR;
    const int row = threadIdx.x / TPR, t = threadIdx.x % TPR;
    const size_t sbase = (size_t)hv * DV * DK + (size_t)row * DK;
    float s[L][4];
    if (!producer) {
#pragma unroll
        for (int l = 0; l < L; ++l)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[l][i] = state_in[sbase + (l * TPR + t) * 4 + i];
    } else {
#pragma unroll
        for (int c3 = 0; c3 < 3; ++c3)
#pragma unroll
            for (int tap = 0; tap < TAPS; ++tap)
                w[c3][tap] = (weight_flags & 1)
                                 ? static_cast<const float*>(cw)[ch[c3] * TAPS + tap]
                                 : __bfloat162float(static_cast<const __nv_bfloat16*>(cw)[ch[c3] * TAPS + tap]);
        nea = -expf(a_log[hv]);
        dtb = dt_bias[hv];
        if (batches > 0) fill(0);
    }
    __syncthreads();
    for (int bi = 0; bi < batches; ++bi) {
        const int r0 = bi * STEPS, n = min(STEPS, rows - r0);
        if (producer) {
            if (bi + 1 < batches) fill(bi + 1);
        } else {
            const unsigned char* base = stage + (bi & 1) * STAGE;
            for (int rr = 0; rr < n; ++rr) {
                const unsigned char* d = base + rr * ROW;
                const float vv = reinterpret_cast<const float*>(d + 2 * DK * 4)[row];
                const float2 gbv = *reinterpret_cast<const float2*>(d + (2 * DK + DV) * 4);
                const float g = gbv.x, beta = gbv.y;
                float x[L];
#pragma unroll
                for (int l = 0; l < L; ++l) {
                    const float4 k4 = *reinterpret_cast<const float4*>(d + (l * TPR + t) * 16);
                    const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
                    float kv = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        s[l][i] = s[l][i] * g;
                        kv = kv + s[l][i] * kk[i];
                    }
                    x[l] = kv;
                }
                const float kv = tree2(x);
                const float delta = (vv - kv) * beta;
#pragma unroll
                for (int l = 0; l < L; ++l) {
                    const float4 k4 = *reinterpret_cast<const float4*>(d + (l * TPR + t) * 16);
                    const float4 q4 = *reinterpret_cast<const float4*>(d + DK * 4 + (l * TPR + t) * 16);
                    const float kk[4] = {k4.x, k4.y, k4.z, k4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
                    float o = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        s[l][i] = s[l][i] + kk[i] * delta;
                        o = o + s[l][i] * qq[i];
                    }
                    x[l] = o;
                }
                const float o = bf(tree2(x));
                if (t == 0) ysb[bi & 1][rr][row] = o;
            }
            norm_rows(ysb[bi & 1], P, norm_w, eps, out, xs, C, PW, NV, r0, n, hv, gate, weight_flags, rinv);
        }
        __syncthreads();
    }
    if (!producer && state_out != nullptr) {
#pragma unroll
        for (int l = 0; l < L; ++l)
#pragma unroll
            for (int i = 0; i < 4; ++i) state_out[sbase + (l * TPR + t) * 4 + i] = s[l][i];
    }
}
