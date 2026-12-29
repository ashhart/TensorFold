// TF_DSV41_FRONT_SPLIT: a boundary site that loads and sums only this rank's mixing outputs, inside namespace dsv41_mhc
#pragma once
// PART 1: kinds [8, 24), the 16 mixing weights; PART 2: kinds [0, 8), pre and post. Kinds 24 and 25 on both ranks.
template <int PART> __host__ __device__ constexpr int part_first() { return PART == 1 ? 8 : 0; }
template <int PART> __host__ __device__ constexpr int part_kinds() { return PART == 1 ? 16 : 8; }

// chains() over the owned kinds: chain c -> row c / K, its q-th kind; each sum keeps the order of a whole launch
template <int PART, int NS>
__device__ __forceinline__ void part_chains(const Args& a, const uint16_t* xs, const uint16_t* cs, const uint16_t* fns,
                                            int K, int nch, int b, int jp, int t) {
    constexpr int KN = part_kinds<PART>();
    const uint16_t* src[NS];
    const uint16_t* wr[NS];
    int row[NS], kind[NS];
    float acc[NS];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        const int cc = min(t + s * NT, nch - 1), q = cc % K;
        row[s] = cc / K;
        kind[s] = q < KN ? part_first<PART>() + q : NMIX + q - KN;
        src[s] = (kind[s] == 25 ? cs : xs) + row[s] * PB;
        wr[s] = q < KN ? fns + q * PB : src[s];
        acc[s] = 0.0f;
    }
#pragma unroll
    for (int k8 = 0; k8 < G8; ++k8) {
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            float v[8], w[8];
            widen8(*reinterpret_cast<const uint4*>(src[s] + k8 * 8), v);
            widen8(*reinterpret_cast<const uint4*>(wr[s] + k8 * 8), w);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[s] = __fmaf_rn(v[i], w[i], acc[s]);
        }
    }
#pragma unroll
    for (int s = 0; s < NS; ++s)
        if (t + s * NT < nch) a.part[((row[s] * 4 + jp) * NB + b) * PW + kind[s]] = acc[s];
}

// boundary_kernel<true, 2, true, false, false, true> with PART's fn rows alone; needs the deferred coefficient launch
template <int PART>
__global__ void __launch_bounds__(NT, 4) part_kernel(const Args a) {
    constexpr int KN = part_kinds<PART>(), FV = KN * G8 / NT;
    extern __shared__ float4 dyn[];
    __shared__ __align__(16) unsigned char sm[Smem<false>::BYTES];
    const int b = blockIdx.x, j = blockIdx.y, t = threadIdx.x, R = a.R;
    const bool lead = j == 0;
    uint16_t* xs = reinterpret_cast<uint16_t*>(sm);
    uint16_t* cs = xs + MAXR * PB;
    uint16_t* fns = cs + MAXR * PB;
    uint4 fr[FV];
#pragma unroll
    for (int i = 0; i < FV; ++i) {
        const int v = t + i * NT, m = part_first<PART>() + v / G8, q = v % G8;
        fr[i] = ld_stream(static_cast<const char*>(a.fn) + (static_cast<long long>(m) * 4 * D + j * D + b * CB) * 2 + q * 16);
    }
    // phase A: the post, the collapsed row, the taps
    for (int w = t; w < R * G8; w += NT) {
        const int r = w / G8, q = w % G8, col = b * CB + q * 8;
        const uint16_t* xr = a.x + static_cast<long long>(r) * a.xs + col;
        const uint16_t* gp = static_cast<const uint16_t*>(a.g) + static_cast<long long>(r) * D + col;
        float x[4][8], vj[8], br[8], gv[8];
#pragma unroll
        for (int s = 0; s < 4; ++s) widen8(ld_plain(xr + s * D), x[s]);
        load8f(gp, true, br);
        for (int rk = 1; rk < a.world; ++rk) {
            load8f(gp + rk * a.gr, true, gv);
#pragma unroll
            for (int k = 0; k < 8; ++k) br[k] = __fadd_rn(br[k], gv[k]);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) br[k] = bfr(br[k]);
        uint16_t* xo = a.xout + static_cast<long long>(r) * 4 * D + col;
        if (!lead) {
            post1(a, r, j, br, x, vj);
            const uint4 vp = pack8(vj);
            *reinterpret_cast<uint4*>(xo + j * D) = vp;
            *reinterpret_cast<uint4*>(xs + r * PB + q * 8) = vp;
            continue;
        }
        float y[4][8], cv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) post1(a, r, i, br, x, y[i]);
        const uint4 y0 = pack8(y[0]);
        *reinterpret_cast<uint4*>(xo) = y0;
        *reinterpret_cast<uint4*>(xs + r * PB + q * 8) = y0;
        const float q0 = __ldg(a.pre + r * 4), q1 = __ldg(a.pre + r * 4 + 1);
        const float q2 = __ldg(a.pre + r * 4 + 2), q3 = __ldg(a.pre + r * 4 + 3);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            cv[k] = bfr(__fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(q0, y[0][k]), __fmul_rn(q1, y[1][k])),
                                            __fmul_rn(q2, y[2][k])), __fmul_rn(q3, y[3][k])));
        const uint4 cp = pack8(cv);
        *reinterpret_cast<uint4*>(a.c + static_cast<long long>(r) * D + col) = cp;
        *reinterpret_cast<uint4*>(cs + r * PB + q * 8) = cp;
        if (a.tap != nullptr) {
#pragma unroll
            for (int k = 0; k < 8; ++k)
                cv[k] = bfr(__fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(y[0][k], y[1][k]), y[2][k]), y[3][k]), 0.25f));
            *reinterpret_cast<uint4*>(a.tap + static_cast<long long>(r) * a.ts + col) = pack8(cv);
        }
    }
#pragma unroll
    for (int i = 0; i < FV; ++i) {
        const int v = t + i * NT;
        reinterpret_cast<uint4*>(fns)[(v / G8) * (PB / 8) + v % G8] = fr[i];
    }
    __syncthreads();
    // phase B: the owned chains and the two square sums
    const int K = KN + 1 + (lead ? 1 : 0), nch = R * K;
    switch ((nch + NT - 1) / NT) {
    case 1: part_chains<PART, 1>(a, xs, cs, fns, K, nch, b, j, t); break;
    case 2: part_chains<PART, 2>(a, xs, cs, fns, K, nch, b, j, t); break;
    case 3: part_chains<PART, 3>(a, xs, cs, fns, K, nch, b, j, t); break;
    default: break;
    }
    __threadfence();
    __syncthreads();
    tail<true>(a, reinterpret_cast<float*>(dyn), reinterpret_cast<float4*>(sm), t);
}
template __global__ void part_kernel<1>(const Args);
template __global__ void part_kernel<2>(const Args);
