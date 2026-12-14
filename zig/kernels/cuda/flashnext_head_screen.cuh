// TF_FLASHNEXT_HEAD_SCREEN: certified-lossless 4-bit shadow LM-head screen with exact BF16 rescore.

static __device__ __forceinline__ unsigned long long fn_head_pack_best(float v, int col, bool nonfinite) {
    if (nonfinite || !isfinite(v) || col < 0) return 0xFFFFFFFFFFFFFFFFULL;
    if (v == 0.0f) v = 0.0f;
    const unsigned u = __float_as_uint(v);
    const unsigned ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (static_cast<unsigned long long>(ord) << 32) | static_cast<unsigned int>(~col);
}

// grid (rows), 256 threads: fused group-64 sums XS [rows, K/64] and row L2 norm XNORM [rows].
extern "C" __global__ void __launch_bounds__(256) fn_head_xs_norm(const __nv_bfloat16* X,
                                                                  float* XS,
                                                                  float* XNORM, int K) {
    flashnext_pdl::enter();
    const int r = blockIdx.x, tid = threadIdx.x, KG = K / 64;
    const int g_tid = tid >> 3, t = tid & 7;
    float row_sq = 0.0f;
    const __nv_bfloat16* xr = X + static_cast<size_t>(r) * K;
    for (int g = g_tid; g < KG; g += 32) {
        const uint4 v = *reinterpret_cast<const uint4*>(xr + g * 64 + t * 8);
        const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
        const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
        const __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
        const __nv_bfloat162 a3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
        const float f0 = __low2float(a0), f1 = __high2float(a0);
        const float f2 = __low2float(a1), f3 = __high2float(a1);
        const float f4 = __low2float(a2), f5 = __high2float(a2);
        const float f6 = __low2float(a3), f7 = __high2float(a3);
        float gs = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
        const float gsq = ((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3)) +
                          ((f4 * f4 + f5 * f5) + (f6 * f6 + f7 * f7));
        gs += __shfl_xor_sync(~0u, gs, 1);
        gs += __shfl_xor_sync(~0u, gs, 2);
        gs += __shfl_xor_sync(~0u, gs, 4);
        if (t == 0) XS[static_cast<size_t>(r) * KG + g] = gs;
        row_sq += gsq;
    }
    for (int o = 16; o; o >>= 1) row_sq += __shfl_xor_sync(~0u, row_sq, o);
    __shared__ float wsq[8];
    if ((tid & 31) == 0) wsq[tid >> 5] = row_sq;
    __syncthreads();
    if (tid < 8) {
        float tot = wsq[tid];
        tot += __shfl_xor_sync(0xffu, tot, 4);
        tot += __shfl_xor_sync(0xffu, tot, 2);
        tot += __shfl_xor_sync(0xffu, tot, 1);
        if (tid == 0) XNORM[r] = sqrtf(tot);
    }
}

// grid (rows), 1024 threads: mark row r top-1 seed block in MARK and record SEED_BLK[r].
extern "C" __global__ void __launch_bounds__(1024) fn_head_seed_mask64(const float* BMAX,
                                                                       unsigned long long* MARK,
                                                                       unsigned* SEED_BLK, int NB) {
    flashnext_pdl::enter();
    __shared__ float wv[32];
    __shared__ int wi[32];
    const int r = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float bv = -INFINITY;
    int bi = 0;
    for (int b = threadIdx.x; b < NB; b += 1024) {
        const float x = BMAX[static_cast<long long>(r) * NB + b];
        const float val = isnan(x) ? INFINITY : x;
        if (val > bv || (val == bv && b < bi)) { bv = val; bi = b; }
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(~0u, bv, o);
        const int oi = __shfl_xor_sync(~0u, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = wv[lane];
        bi = wi[lane];
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(~0u, bv, o);
            const int oi = __shfl_xor_sync(~0u, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            const unsigned pick = static_cast<unsigned>(bi < NB ? bi : 0);
            SEED_BLK[r] = pick;
            atomicOr(&MARK[pick], 1ULL << r);
        }
    }
}

// grid (rows), 1024 threads: mark non-seed blocks whose certified UBMAX[r, b] can reach BF16 BEST_U64[r].
extern "C" __global__ void __launch_bounds__(1024) fn_head_cert_mask64(const float* UBMAX,
                                                                       const unsigned* SEED_BLK,
                                                                       const unsigned long long* BEST_U64,
                                                                       const float* XNORM,
                                                                       unsigned long long* MARK, int NB) {
    flashnext_pdl::enter();
    const int r = blockIdx.x;
    const unsigned long long k = BEST_U64[r];
    const unsigned ord = static_cast<unsigned>(k >> 32);
    const unsigned u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    const float l_best = __uint_as_float(u);
    const bool fallback = (k == 0ULL || k == 0xFFFFFFFFFFFFFFFFULL || !isfinite(l_best) || !isfinite(XNORM[r]));
    // Subtract >= 1 full BF16 ULP so monotonic round-to-nearest-even can never drop a tie or winner.
    const float thresh = l_best - fmaxf(fabsf(l_best) * (1.0f / 128.0f), 1e-6f);
    const unsigned seed = SEED_BLK[r];
    const unsigned long long bit = 1ULL << r;
    const float* row_ub = UBMAX + static_cast<long long>(r) * NB;
    for (int b = threadIdx.x; b < NB; b += 1024) {
        if (static_cast<unsigned>(b) != seed) {
            const float ub = row_ub[b];
            if (fallback || !(ub < thresh)) atomicOr(&MARK[b], bit);
        }
    }
}

// one block of 1024: compact nonzero MARK[b] into UNI/UMASK, store count in *UCOUNT, clear MARK and BEST_U64.
extern "C" __global__ void __launch_bounds__(1024) fn_head_compact_mask64(unsigned long long* MARK,
                                                                          unsigned* UNI,
                                                                          unsigned long long* UMASK,
                                                                          unsigned* UCOUNT,
                                                                          unsigned long long* BEST_U64,
                                                                          int NB) {
    flashnext_pdl::enter();
    if (BEST_U64 != nullptr && threadIdx.x < 64) BEST_U64[threadIdx.x] = 0ULL;
    __shared__ unsigned warp_sums[32];
    const int per = (NB + 1023) / 1024, b = threadIdx.x * per, e = min(NB, b + per);
    unsigned count = 0;
    for (int i = b; i < e; ++i) count += (MARK[i] != 0ULL);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned inc = count;
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned t = __shfl_up_sync(~0u, inc, o);
        if (lane >= o) inc += t;
    }
    if (lane == 31) warp_sums[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        unsigned s = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned t = __shfl_up_sync(~0u, s, o);
            if (lane >= o) s += t;
        }
        warp_sums[lane] = s;
    }
    __syncthreads();
    unsigned at = inc - count + (warp ? warp_sums[warp - 1] : 0);
    for (int i = b; i < e; ++i) {
        const unsigned long long m = MARK[i];
        if (m) {
            UNI[at] = i;
            UMASK[at] = m;
            at++;
            MARK[i] = 0ULL;
        }
    }
    if (threadIdx.x == 0) *UCOUNT = warp_sums[31];
}

// Grid-stride exact BF16 rescore over compacted unique 64-column blocks for up to 64 rows.
template <int BM, int STAGES, bool WRITE_L, bool UPDATE_BEST>
__device__ __forceinline__ void fn_head_rescore_wide(const __nv_bfloat16* X,
                                                     const unsigned char* W,
                                                     const unsigned* UNI,
                                                     const unsigned long long* UMASK,
                                                     const unsigned* UCOUNT,
                                                     __nv_bfloat16* L,
                                                     unsigned long long* BEST_U64, int M, int V, int K) {
    const unsigned ucount = *UCOUNT;
    if (blockIdx.x >= ucount) return;
    constexpr int GS = 64, ROW = GS * 2, CHUNKS = ROW / 16, MT = BM / 16;
    constexpr int X_BYTES = BM * ROW, W_BYTES = 32 * GS * 2, STAGE = X_BYTES + W_BYTES;
    extern __shared__ __align__(128) unsigned char buf_w[];
    const int half = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wn = tid >> 5, KG = K / GS;
    for (unsigned idx = blockIdx.x; idx < ucount; idx += gridDim.x) {
        if (idx != blockIdx.x) __syncthreads();
        const unsigned blk = UNI[idx];
        const unsigned long long mask = UMASK[idx];
        auto load = [&](int s, int g) {
            unsigned char* p = buf_w + s * STAGE;
            for (int c = tid; c < BM * CHUNKS; c += 128) {
                const int r = c / CHUNKS, ch = c % CHUNKS;
                qmm_frag::cp16z(p + r * ROW + qmm_frag::swz<CHUNKS>(r, ch) * 16,
                                X + static_cast<size_t>(min(r, M - 1)) * K + g * GS + ch * 8, r < M);
            }
            unsigned char* pw = p + X_BYTES;
            const size_t base = (static_cast<size_t>(blk) * KG + g) * (2 * W_BYTES) + static_cast<size_t>(half) * W_BYTES;
            for (int c = tid; c < W_BYTES / 16; c += 128) qmm_frag::cp16(pw + c * 16, W + base + c * 16);
        };
        float acc[MT][4];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.0f;
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < KG) load(s, s);
            qmm_frag::commit();
        }
        for (int g = 0; g < KG; ++g) {
            qmm_frag::wait<STAGES - 2>();
            __syncthreads();
            if (g + STAGES - 1 < KG) load((g + STAGES - 1) % STAGES, g + STAGES - 1);
            qmm_frag::commit();
            const unsigned char* p = buf_w + (g % STAGES) * STAGE;
            const unsigned char* pw = p + X_BYTES;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const uint2 v = reinterpret_cast<const uint2*>(pw)[(wn * 4 + kt) * 32 + lane];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    uint32_t a[4];
                    const int r = m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    const int ch = kt * 2 + (lane >> 4);
                    qmm_frag::ldmatrix4(a, p + r * ROW + qmm_frag::swz<CHUNKS>(r, ch) * 16);
                    qmm_frag::mma(acc[m], a, v.x, v.y);
                }
            }
        }
        qmm_frag::wait<0>();
        const int col = static_cast<int>(blk) * 64 + half * 32 + wn * 8 + (lane & 3) * 2;
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m * 16 + (lane >> 2) + h * 8;
                const bool active = row < M && ((mask >> row) & 1ULL) != 0ULL;
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[m][2 * h], acc[m][2 * h + 1]);
                if constexpr (WRITE_L) {
                    if (active && col + 1 < V) {
                        *reinterpret_cast<__nv_bfloat162*>(L + static_cast<size_t>(row) * V + col) = b2;
                    }
                }
                if constexpr (UPDATE_BEST) {
                    const float v0 = (col < V) ? __low2float(b2) : -INFINITY;
                    const float v1 = (col + 1 < V) ? __high2float(b2) : -INFINITY;
                    bool nf = active && ((col < V && !isfinite(v0)) || (col + 1 < V && !isfinite(v1)));
                    float bv = v0;
                    int bc = col;
                    if (col + 1 < V && v1 > bv) {
                        bv = v1;
                        bc = col + 1;
                    }
#pragma unroll
                    for (int o = 1; o <= 2; o <<= 1) {
                        const float ov = __shfl_xor_sync(~0u, bv, o);
                        const int oc = __shfl_xor_sync(~0u, bc, o);
                        const bool onf = __shfl_xor_sync(~0u, nf ? 1 : 0, o) != 0;
                        nf = nf || onf;
                        if (ov > bv || (ov == bv && oc < bc)) {
                            bv = ov;
                            bc = oc;
                        }
                    }
                    if (active && (lane & 3) == 0 && col < V) atomicMax(BEST_U64 + row, fn_head_pack_best(bv, bc, nf));
                }
            }
    }
}

extern "C" __global__ void __launch_bounds__(128) fn_head_rescore16_best(const __nv_bfloat16* X,
                                                                         const unsigned char* W,
                                                                         const unsigned* UNI,
                                                                         const unsigned long long* UMASK,
                                                                         const unsigned* UCOUNT,
                                                                         unsigned long long* BEST_U64,
                                                                         int M, int V, int K) {
    flashnext_pdl::enter();
    fn_head_rescore_wide<16, 4, false, true>(X, W, UNI, UMASK, UCOUNT, nullptr, BEST_U64, M, V, K);
}

extern "C" __global__ void __launch_bounds__(128) fn_head_rescore32_best(const __nv_bfloat16* X,
                                                                         const unsigned char* W,
                                                                         const unsigned* UNI,
                                                                         const unsigned long long* UMASK,
                                                                         const unsigned* UCOUNT,
                                                                         unsigned long long* BEST_U64,
                                                                         int M, int V, int K) {
    flashnext_pdl::enter();
    fn_head_rescore_wide<32, 3, false, true>(X, W, UNI, UMASK, UCOUNT, nullptr, BEST_U64, M, V, K);
}

extern "C" __global__ void __launch_bounds__(128) fn_head_rescore64_best(const __nv_bfloat16* X,
                                                                         const unsigned char* W,
                                                                         const unsigned* UNI,
                                                                         const unsigned long long* UMASK,
                                                                         const unsigned* UCOUNT,
                                                                         unsigned long long* BEST_U64,
                                                                         int M, int V, int K) {
    flashnext_pdl::enter();
    fn_head_rescore_wide<64, 3, false, true>(X, W, UNI, UMASK, UCOUNT, nullptr, BEST_U64, M, V, K);
}

// one block of 64: unpack row BEST_U64[r] into fn_row_best's [M, 4] fp32 layout (max, max, col, 0).
extern "C" __global__ void __launch_bounds__(64) fn_head_unpack_best(const unsigned long long* BEST_U64,
                                                                     float* OUT, int M) {
    flashnext_pdl::enter();
    const int r = threadIdx.x;
    if (r >= M) return;
    const unsigned long long k = BEST_U64[r];
    if (k == 0ULL || k == 0xFFFFFFFFFFFFFFFFULL) {
        const float nan_v = __int_as_float(0x7fc00000);
        OUT[r * 4 + 0] = nan_v;
        OUT[r * 4 + 1] = nan_v;
        OUT[r * 4 + 2] = __int_as_float(-1);
        OUT[r * 4 + 3] = 0.0f;
        return;
    }
    const unsigned ord = static_cast<unsigned>(k >> 32);
    const unsigned u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    const float v = __uint_as_float(u);
    const int col = static_cast<int>(~static_cast<unsigned>(k));
    OUT[r * 4 + 0] = v;
    OUT[r * 4 + 1] = v;
    OUT[r * 4 + 2] = __int_as_float(col);
    OUT[r * 4 + 3] = 0.0f;
}
