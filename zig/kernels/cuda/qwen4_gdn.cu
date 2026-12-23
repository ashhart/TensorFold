// One value head per block: depthwise conv, the delta-rule step, then the gated RMSNorm, without FMA contraction.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "common/reduce.cuh"
#include "common/act.cuh"
#include "flashnext_shape.cuh"

constexpr int DK = FLASHNEXT_DK, DV = FLASHNEXT_DV, TAPS = FLASHNEXT_TAPS;

static __device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

using tf_common::warp_sum;

static __device__ __forceinline__ float sigmoidf_(float x) { const float e = expf(-fabsf(x)); return (x < 0 ? e : 1.0f) / (1.0f + e); }
static __device__ __forceinline__ float siluf_(float x) { const float e = expf(-fabsf(x)); return (x < 0 ? x * e : x) / (1.0f + e); }

using tf_common::softplusf_;

static __device__ __forceinline__ void update(float (&s)[4][4], const float (&kk)[4], const float* vrow, int warp, float g,
                                       float beta) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[j][i] = s[j][i] * g;
            kv = kv + s[j][i] * kk[i];
        }
        kv = warp_sum(kv);
        const float delta = (vrow[warp * 4 + j] - kv) * beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
    }
}

extern "C" __global__ void __launch_bounds__(1024) qwen4_gdn_chain(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ cw, const float* state_in, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const void* __restrict__ norm_w, float eps, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs, float* state_out, int NK, int NV, int gate, int weight_flags, unsigned long long STATE_STRIDE) {
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int hv = blockIdx.x, hk = hv / (NV / NK);
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float qs[DK], ks[DK], vs[DV], ys[DV];
    __shared__ float gates[2], rinv;
    int c = -1;
    if (t < DK) c = hk * DK + t;
    else if (t < 2 * DK) c = NK * DK + hk * DK + (t - DK);
    else if (t < 2 * DK + DV) c = 2 * NK * DK + hv * DV + (t - 2 * DK);
    float s[4][4];
    const size_t sbase = (size_t)hv * DV * DK;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = state_in[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i];
    const __nv_bfloat16* pz = P + C + hv * DV + (t < DV ? t : 0);
    const __nv_bfloat16* pb = P + C + NV * DV + hv;
    const __nv_bfloat16* pa = pb + NV;
    for (int r = 0; r < rows; ++r) {
        if (c >= 0) {
            float acc = 0.0f;
#pragma unroll
            for (int tap = 0; tap < TAPS; ++tap) {
                const int at = r + tap;
                const float x = at < TAPS - 1 ? __bfloat162float(cs[at * C + c])
                                              : __bfloat162float(P[(size_t)(at - (TAPS - 1)) * PW + c]);
                acc = acc + ((weight_flags & 1) ? static_cast<const float*>(cw)[c * TAPS + tap] : __bfloat162float(static_cast<const __nv_bfloat16*>(cw)[c * TAPS + tap])) * x;
            }
            const float conv = (weight_flags & 8) ? bf(acc) : acc;
            const float act = bf(siluf_(conv));
            if (t < DK) qs[t] = act;
            else if (t < 2 * DK) ks[t - DK] = act;
            else vs[t - 2 * DK] = act;
        }
        __syncthreads();
        if (warp < 2) {
            float* x = warp == 0 ? qs : ks;
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[lane * 4 + i];
                ss = ss + v4[i] * v4[i];
            }
            ss = warp_sum(ss);
            float inv = 1.0f / sqrtf(ss + 1e-6f);
            if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 4; ++i) x[lane * 4 + i] = v4[i] * inv;
        } else if (warp == 2 && lane == 0) {
            const float b = __bfloat162float(pb[(size_t)r * PW]);
            const float a = __bfloat162float(pa[(size_t)r * PW]);
            gates[0] = expf(-expf(a_log[hv]) * softplusf_(a + dt_bias[hv]));
            gates[1] = bf(sigmoidf_(b));
        }
        __syncthreads();
        const float g = gates[0], beta = gates[1];
        float kk[4], qq[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kk[i] = ks[lane * 4 + i];
            qq[i] = qs[lane * 4 + i];
        }
        update(s, kk, vs, warp, g, beta);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
            o = warp_sum(o);
            if (lane == 0) ys[warp * 4 + j] = bf(o);
        }
        __syncthreads();
        if (warp == 0) {
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float y = ys[lane * 4 + i];
                ss = ss + y * y;
            }
            ss = warp_sum(ss);
            if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
        }
        __syncthreads();
        if (t < DV) {
            const float weighted = bf(ys[t] * rinv) * ((weight_flags & 2) ? static_cast<const float*>(norm_w)[t] : __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[t]));
            const float yn = (weight_flags & 4) ? weighted : bf(weighted);
            const float z = __bfloat162float(pz[(size_t)r * PW]);
            const float o = bf(yn * (gate ? sigmoidf_(z) : siluf_(z)));
            out[(size_t)r * NV * DV + hv * DV + t] = __float2bfloat16_rn(o);
            const float gs = warp_sum(o);
            if (lane == 0) xs[(size_t)r * (NV * DV / 32) + hv * (DV / 32) + warp] = gs;
        }
        __syncthreads();
        if (state_out != nullptr) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    state_out[(size_t)r * STATE_STRIDE + sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];
        }
    }
}

namespace {
constexpr int WY_C = 32;
constexpr int WY_KDS = DK + 4;
constexpr int WY_CS = WY_C + 4;

__device__ __forceinline__ uint32_t to_tf32(float v) {
#if __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(v));
    return r;
#else
    return __float_as_uint(v);
#endif
}

__device__ __forceinline__ void mma_tf32(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

__device__ __forceinline__ float conv_act(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ cw, int r, int c, int C, int PW, int weight_flags) {
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        const float x = at < TAPS - 1 ? __bfloat162float(cs[(size_t)at * C + c])
                                      : __bfloat162float(P[(size_t)(at - (TAPS - 1)) * PW + c]);
        const float w = (weight_flags & 1)
            ? static_cast<const float*>(cw)[(size_t)c * TAPS + tap]
            : __bfloat162float(static_cast<const __nv_bfloat16*>(cw)[(size_t)c * TAPS + tap]);
        acc = acc + w * x;
    }
    const float conv = (weight_flags & 8) ? bf(acc) : acc;
    return bf(siluf_(conv));
}
}  // namespace

// Parallel prefill front: depthwise conv + SiLU + L2 norm for Q/K + V + (g, beta) gates across all rows.
extern "C" __global__ void __launch_bounds__(128) qwen4_gdn_wy_front(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        int rows, int NK, int NV, int weight_flags,
        float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ vu, float* __restrict__ gb) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = static_cast<int>(blockIdx.x) * 4 + warp;
    const int r = static_cast<int>(blockIdx.y);
    if (h >= 2 * NK + NV || r >= rows) return;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int c0 = h < NK ? h * DK + lane * 4
                          : (h < 2 * NK ? (NK + (h - NK)) * DK + lane * 4
                                        : 2 * NK * DK + (h - 2 * NK) * DV + lane * 4);
    float v4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v4[i] = conv_act(P, cs, cw, r, c0 + i, C, PW, weight_flags);
    if (h < 2 * NK) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) ss = ss + v4[i] * v4[i];
        ss = warp_sum(ss);
        float inv = 1.0f / sqrtf(ss + 1e-6f);
        if (h < NK) inv = inv * (1.0f / sqrtf((float)DK));
        float* dst = (h < NK ? qn : kn) + ((size_t)r * NK + (h < NK ? h : h - NK)) * DK + lane * 4;
        *reinterpret_cast<float4*>(dst) = make_float4(v4[0] * inv, v4[1] * inv, v4[2] * inv, v4[3] * inv);
    } else {
        const int hv = h - 2 * NK;
        *reinterpret_cast<float4*>(vu + ((size_t)r * NV + hv) * DV + lane * 4) =
            make_float4(v4[0], v4[1], v4[2], v4[3]);
        if (lane == 0) {
            const float b = __bfloat162float(P[(size_t)r * PW + C + NV * DV + hv]);
            const float a = __bfloat162float(P[(size_t)r * PW + C + NV * DV + NV + hv]);
            const float g = expf(-expf(a_log[hv]) * softplusf_(a + dt_bias[hv]));
            const float beta = bf(sigmoidf_(b));
            *reinterpret_cast<float2*>(gb + ((size_t)r * NV + hv) * 2) = make_float2(g, beta);
        }
    }
}

// Stage 1 of C=32 chunkwise WY GDN (8 warps): computes A=(I+M)^-1, W, U (in-place over vu), and gamma.
extern "C" __global__ void __launch_bounds__(256) qwen4_gdn_wy_prep(
        const float* __restrict__ kn, float* __restrict__ vu, const float* __restrict__ gb,
        int rows, int NK, int NV, float* __restrict__ W_out, float* __restrict__ G_out) {
    __shared__ float sk[WY_C][WY_KDS];
    __shared__ float sv[WY_C][WY_KDS];
    __shared__ float sm[WY_C][WY_CS];
    __shared__ float sg[WY_C];
    __shared__ float sbeta[WY_C];

    const int ch = static_cast<int>(blockIdx.x), hv = static_cast<int>(blockIdx.y), hk = hv / (NV / NK);
    const int r0 = ch * WY_C, n = min(WY_C, rows - r0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

    for (int idx = tid; idx < WY_C * (DK / 4); idx += 256) {
        const int rr = idx >> 5, c = idx & 31;
        if (rr < n) {
            *reinterpret_cast<float4*>(&sk[rr][c * 4]) =
                *reinterpret_cast<const float4*>(kn + ((size_t)(r0 + rr) * NK + hk) * DK + c * 4);
            *reinterpret_cast<float4*>(&sv[rr][c * 4]) =
                *reinterpret_cast<const float4*>(vu + ((size_t)(r0 + rr) * NV + hv) * DV + c * 4);
        } else {
            *reinterpret_cast<float4*>(&sk[rr][c * 4]) = make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(&sv[rr][c * 4]) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    if (tid < WY_C) {
        if (tid < n) {
            const float2 gbv = *reinterpret_cast<const float2*>(gb + ((size_t)(r0 + tid) * NV + hv) * 2);
            sg[tid] = logf(fmaxf(gbv.x, 1e-30f));
            sbeta[tid] = gbv.y;
        } else {
            sg[tid] = 0.f;
            sbeta[tid] = 0.f;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.f;
        for (int i = 0; i < WY_C; ++i) {
            acc = acc + sg[i];
            sg[i] = acc;
            if (i < n) G_out[(size_t)(r0 + i) * NV + hv] = acc;
        }
    }
    __syncthreads();

    const int m0 = (warp >> 2) * 16;
    const int n0 = (warp & 3) * 8;
    float accM[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < DK; k0 += 8) {
        uint32_t a[4] = {to_tf32(sk[m0 + g][k0 + t]), to_tf32(sk[m0 + g + 8][k0 + t]),
                         to_tf32(sk[m0 + g][k0 + t + 4]), to_tf32(sk[m0 + g + 8][k0 + t + 4])};
        uint32_t b[2] = {to_tf32(sk[n0 + g][k0 + t]), to_tf32(sk[n0 + g][k0 + t + 4])};
        mma_tf32(accM, a, b);
    }
    const int rA = m0 + g, rB = m0 + g + 8, c0 = n0 + 2 * t, c1 = c0 + 1;
    sm[rA][c0] = (rA > c0 && rA < n) ? sbeta[rA] * expf(sg[rA] - sg[c0]) * accM[0] : 0.f;
    sm[rA][c1] = (rA > c1 && rA < n) ? sbeta[rA] * expf(sg[rA] - sg[c1]) * accM[1] : 0.f;
    sm[rB][c0] = (rB > c0 && rB < n) ? sbeta[rB] * expf(sg[rB] - sg[c0]) * accM[2] : 0.f;
    sm[rB][c1] = (rB > c1 && rB < n) ? sbeta[rB] * expf(sg[rB] - sg[c1]) * accM[3] : 0.f;
    __syncthreads();

    if (warp == 0) {
        if (lane == 0) sm[0][0] = 1.f;
        __syncwarp();
        for (int i = 1; i < WY_C; ++i) {
            float val = (lane == i) ? 1.f : 0.f;
            if (lane < i) {
                float s = 0.f;
                for (int m = lane; m < i; ++m) s = fmaf(sm[i][m], sm[m][lane], s);
                val = -s;
            }
            __syncwarp();
            sm[i][lane] = val;
            __syncwarp();
        }
    } else {
        for (int idx = tid - 32; idx < WY_C * (DK / 4); idx += 224) {
            const int rr = idx >> 5, c = idx & 31;
            const float bk = rr < n ? sbeta[rr] * expf(sg[rr]) : 0.f;
            const float bv = rr < n ? sbeta[rr] : 0.f;
            float4 k4 = *reinterpret_cast<float4*>(&sk[rr][c * 4]);
            float4 v4 = *reinterpret_cast<float4*>(&sv[rr][c * 4]);
            *reinterpret_cast<float4*>(&sk[rr][c * 4]) = make_float4(k4.x * bk, k4.y * bk, k4.z * bk, k4.w * bk);
            *reinterpret_cast<float4*>(&sv[rr][c * 4]) = make_float4(v4.x * bv, v4.y * bv, v4.z * bv, v4.w * bv);
        }
    }
    __syncthreads();

    const bool do_u = warp >= 4;
    const float (*src)[WY_KDS] = do_u ? sv : sk;
    float* dst = do_u ? vu : W_out;
    const int col_base = (warp & 3) * 32;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int rm = mt * 16;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cn = col_base + nt * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k0 = 0; k0 < WY_C; k0 += 8) {
                uint32_t a[4] = {to_tf32(sm[rm + g][k0 + t]), to_tf32(sm[rm + g + 8][k0 + t]),
                                 to_tf32(sm[rm + g][k0 + t + 4]), to_tf32(sm[rm + g + 8][k0 + t + 4])};
                uint32_t b[2] = {to_tf32(src[k0 + t][cn + g]), to_tf32(src[k0 + t + 4][cn + g])};
                mma_tf32(acc, a, b);
            }
            const int oA = rm + g, oB = rm + g + 8, oc = cn + 2 * t;
            if (oA < n)
                *reinterpret_cast<float2*>(dst + ((size_t)(r0 + oA) * NV + hv) * DK + oc) = make_float2(acc[0], acc[1]);
            if (oB < n)
                *reinterpret_cast<float2*>(dst + ((size_t)(r0 + oB) * NV + hv) * DK + oc) = make_float2(acc[2], acc[3]);
        }
    }
}

// Stage 2 of C=32 chunkwise WY GDN (8 warps): NV x 4 blocks, TF32 MMA chunk recurrence, final state only.
extern "C" __global__ void __launch_bounds__(256) qwen4_gdn_wy_recur(
        const float* __restrict__ qn, const float* __restrict__ kn,
        const float* __restrict__ W_in, const float* __restrict__ U_in, const float* __restrict__ G_in,
        const float* state_in, float* state_out, int rows, int NK, int NV, float* __restrict__ ys_out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float (*ss)[WY_KDS] = reinterpret_cast<float (*)[WY_KDS]>(smem_raw);
    float (*sk)[WY_KDS] = reinterpret_cast<float (*)[WY_KDS]>(smem_raw + WY_C * WY_KDS * 4);
    float (*sq)[WY_KDS] = reinterpret_cast<float (*)[WY_KDS]>(smem_raw + 2 * WY_C * WY_KDS * 4);
    float (*su)[WY_CS] = reinterpret_cast<float (*)[WY_CS]>(smem_raw + 3 * WY_C * WY_KDS * 4);
    float (*sl)[WY_CS] = reinterpret_cast<float (*)[WY_CS]>(smem_raw + 3 * WY_C * WY_KDS * 4 + WY_C * WY_CS * 4);
    float* sg = reinterpret_cast<float*>(smem_raw + 3 * WY_C * WY_KDS * 4 + 2 * WY_C * WY_CS * 4);

    const int hv = static_cast<int>(blockIdx.x), vb = static_cast<int>(blockIdx.y), hk = hv / (NV / NK), v0 = vb * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const size_t sbase = (size_t)hv * DV * DK + (size_t)v0 * DK;

    for (int idx = tid; idx < 32 * (DK / 4); idx += 256) {
        const int rr = idx >> 5, c = idx & 31;
        *reinterpret_cast<float4*>(&ss[rr][c * 4]) =
            *reinterpret_cast<const float4*>(state_in + sbase + (size_t)rr * DK + c * 4);
    }
    __syncthreads();

    const int wm = (warp >> 2) * 16;
    const int wn = (warp & 3) * 8;
    const int rA = wm + g, rB = wm + g + 8, c0 = wn + 2 * t;

    for (int r0 = 0; r0 < rows; r0 += WY_C) {
        const int n = min(WY_C, rows - r0);
        for (int idx = tid; idx < WY_C * (DK / 4); idx += 256) {
            const int rr = idx >> 5, c = idx & 31;
            *reinterpret_cast<float4*>(&sk[rr][c * 4]) = rr < n
                ? *reinterpret_cast<const float4*>(W_in + ((size_t)(r0 + rr) * NV + hv) * DK + c * 4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (tid < WY_C * (32 / 4)) {
            const int rr = tid >> 3, c = tid & 7;
            *reinterpret_cast<float4*>(&su[rr][c * 4]) = rr < n
                ? *reinterpret_cast<const float4*>(U_in + ((size_t)(r0 + rr) * NV + hv) * DV + v0 + c * 4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (tid < WY_C) sg[tid] = tid < n ? G_in[(size_t)(r0 + tid) * NV + hv] : 0.f;
        __syncthreads();

        {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k0 = 0; k0 < DK; k0 += 8) {
                uint32_t a[4] = {to_tf32(sk[rA][k0 + t]), to_tf32(sk[rB][k0 + t]),
                                 to_tf32(sk[rA][k0 + t + 4]), to_tf32(sk[rB][k0 + t + 4])};
                uint32_t b[2] = {to_tf32(ss[wn + g][k0 + t]), to_tf32(ss[wn + g][k0 + t + 4])};
                mma_tf32(acc, a, b);
            }
            su[rA][c0] = rA < n ? su[rA][c0] - acc[0] : 0.f;
            su[rA][c0 + 1] = rA < n ? su[rA][c0 + 1] - acc[1] : 0.f;
            su[rB][c0] = rB < n ? su[rB][c0] - acc[2] : 0.f;
            su[rB][c0 + 1] = rB < n ? su[rB][c0 + 1] - acc[3] : 0.f;
        }
        __syncthreads();

        for (int idx = tid; idx < WY_C * (DK / 4); idx += 256) {
            const int rr = idx >> 5, c = idx & 31;
            if (rr < n) {
                *reinterpret_cast<float4*>(&sk[rr][c * 4]) =
                    *reinterpret_cast<const float4*>(qn + ((size_t)(r0 + rr) * NK + hk) * DK + c * 4);
                *reinterpret_cast<float4*>(&sq[rr][c * 4]) =
                    *reinterpret_cast<const float4*>(kn + ((size_t)(r0 + rr) * NK + hk) * DK + c * 4);
            } else {
                *reinterpret_cast<float4*>(&sk[rr][c * 4]) = make_float4(0.f, 0.f, 0.f, 0.f);
                *reinterpret_cast<float4*>(&sq[rr][c * 4]) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();

        {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k0 = 0; k0 < DK; k0 += 8) {
                uint32_t a[4] = {to_tf32(sk[rA][k0 + t]), to_tf32(sk[rB][k0 + t]),
                                 to_tf32(sk[rA][k0 + t + 4]), to_tf32(sk[rB][k0 + t + 4])};
                uint32_t b[2] = {to_tf32(sq[wn + g][k0 + t]), to_tf32(sq[wn + g][k0 + t + 4])};
                mma_tf32(acc, a, b);
            }
            const int c1 = c0 + 1;
            sl[rA][c0] = (rA >= c0 && rA < n) ? expf(sg[rA] - sg[c0]) * acc[0] : 0.f;
            sl[rA][c1] = (rA >= c1 && rA < n) ? expf(sg[rA] - sg[c1]) * acc[1] : 0.f;
            sl[rB][c0] = (rB >= c0 && rB < n) ? expf(sg[rB] - sg[c0]) * acc[2] : 0.f;
            sl[rB][c1] = (rB >= c1 && rB < n) ? expf(sg[rB] - sg[c1]) * acc[3] : 0.f;
        }
        __syncthreads();

        {
            const float egA = expf(sg[rA]), egB = expf(sg[rB]);
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k0 = 0; k0 < DK; k0 += 8) {
                uint32_t a[4] = {to_tf32(sk[rA][k0 + t]), to_tf32(sk[rB][k0 + t]),
                                 to_tf32(sk[rA][k0 + t + 4]), to_tf32(sk[rB][k0 + t + 4])};
                uint32_t b[2] = {to_tf32(ss[wn + g][k0 + t]), to_tf32(ss[wn + g][k0 + t + 4])};
                mma_tf32(acc, a, b);
            }
            acc[0] = acc[0] * egA; acc[1] = acc[1] * egA; acc[2] = acc[2] * egB; acc[3] = acc[3] * egB;
            for (int k0 = 0; k0 < WY_C; k0 += 8) {
                uint32_t a[4] = {to_tf32(sl[rA][k0 + t]), to_tf32(sl[rB][k0 + t]),
                                 to_tf32(sl[rA][k0 + t + 4]), to_tf32(sl[rB][k0 + t + 4])};
                uint32_t b[2] = {to_tf32(su[k0 + t][wn + g]), to_tf32(su[k0 + t + 4][wn + g])};
                mma_tf32(acc, a, b);
            }
            if (rA < n)
                *reinterpret_cast<float2*>(ys_out + ((size_t)(r0 + rA) * NV + hv) * DV + v0 + c0) =
                    make_float2(bf(acc[0]), bf(acc[1]));
            if (rB < n)
                *reinterpret_cast<float2*>(ys_out + ((size_t)(r0 + rB) * NV + hv) * DV + v0 + c0) =
                    make_float2(bf(acc[2]), bf(acc[3]));
        }

        const float g_end = sg[n - 1], decay_end = expf(g_end);
        __syncthreads();
        for (int idx = tid; idx < WY_C * (DK / 4); idx += 256) {
            const int rr = idx >> 5, c = idx & 31;
            const float sc = rr < n ? expf(g_end - sg[rr]) : 0.f;
            float4 k4 = *reinterpret_cast<float4*>(&sq[rr][c * 4]);
            *reinterpret_cast<float4*>(&sq[rr][c * 4]) = make_float4(k4.x * sc, k4.y * sc, k4.z * sc, k4.w * sc);
        }
        __syncthreads();
        const int col_base = (warp & 3) * 32;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cn = col_base + nt * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k0 = 0; k0 < WY_C; k0 += 8) {
                uint32_t a[4] = {to_tf32(su[k0 + t][rA]), to_tf32(su[k0 + t][rB]),
                                 to_tf32(su[k0 + t + 4][rA]), to_tf32(su[k0 + t + 4][rB])};
                uint32_t b[2] = {to_tf32(sq[k0 + t][cn + g]), to_tf32(sq[k0 + t + 4][cn + g])};
                mma_tf32(acc, a, b);
            }
            const int oc = cn + 2 * t;
            ss[rA][oc] = fmaf(ss[rA][oc], decay_end, acc[0]);
            ss[rA][oc + 1] = fmaf(ss[rA][oc + 1], decay_end, acc[1]);
            ss[rB][oc] = fmaf(ss[rB][oc], decay_end, acc[2]);
            ss[rB][oc + 1] = fmaf(ss[rB][oc + 1], decay_end, acc[3]);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 32 * (DK / 4); idx += 256) {
        const int rr = idx >> 5, c = idx & 31;
        *reinterpret_cast<float4*>(state_out + sbase + (size_t)rr * DK + c * 4) =
            *reinterpret_cast<const float4*>(&ss[rr][c * 4]);
    }
}

// Parallel prefill back: RMSNorm + gated output + warp group sums across all heads and rows.
extern "C" __global__ void __launch_bounds__(128) qwen4_gdn_wy_back(
        const float* __restrict__ ys, const __nv_bfloat16* __restrict__ P, const void* __restrict__ norm_w,
        float eps, int rows, int NK, int NV, int gate, int weight_flags,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs) {
    const int hv = static_cast<int>(blockIdx.x), r = static_cast<int>(blockIdx.y);
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const float y = ys[((size_t)r * NV + hv) * DV + t];
    __shared__ float wsum[4];
    const float ss = warp_sum(y * y);
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    const float rinv = 1.0f / sqrtf((wsum[0] + wsum[1] + wsum[2] + wsum[3]) / (float)DV + eps);
    const float nw = (weight_flags & 2) ? static_cast<const float*>(norm_w)[t]
                                        : __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[t]);
    const float weighted = bf(y * rinv) * nw;
    const float yn = (weight_flags & 4) ? weighted : bf(weighted);
    const float z = __bfloat162float(P[(size_t)r * PW + C + hv * DV + t]);
    const float o = bf(yn * (gate ? sigmoidf_(z) : siluf_(z)));
    out[((size_t)r * NV + hv) * DV + t] = __float2bfloat16_rn(o);
    const float gs = warp_sum(o);
    if (lane == 0) xs[(size_t)r * (NV * DV / 32) + hv * (DV / 32) + warp] = gs;
}

#include "qwen4_gdn_m1.cuh"
