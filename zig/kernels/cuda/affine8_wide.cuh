// 16-, 32-, 64- and 128-row 4-bit affine screen GEMV with fused 64-column block-max and certified upper-bound max.

template <int GS, int BM, int BN, int STAGES, int BITS = 4, int WM = 1>
struct WideTile {
    static constexpr int THREADS = WM * 128, MT = BM / WM / 16, NT = BN / 4 / 8;
    static constexpr int ROW = GS * 2, CHUNKS = ROW / 16;
    static constexpr int X = BM * ROW, W = BN * GS * BITS / 8, S = BN * 2, XS = BM * 4;
    static constexpr int STAGE = (X + W + 2 * S + XS + 127) / 128 * 128;
    static constexpr int BMAX = BM * 4 * 4 * 2;  // raw bmax + certified ubmax (4 warps x BM rows x 2)
    static constexpr int SMEM = STAGES * STAGE + BMAX;
};

template <int GS, int BM, int BN, int STAGES, int BITS, int WM = 1>
__device__ __forceinline__ void gemv_wide(const __nv_bfloat16* x, const float* xs,
                                          const Part& P, int M, int K, int ldx,
                                          const float* __restrict__ err_norm, const float* xnorm,
                                          float* __restrict__ bmax, float* __restrict__ ubmax) {
    using T = WideTile<GS, BM, BN, STAGES, BITS, WM>;
    static_assert(GS == 64 && BN == 64 && BITS == 4, "wide screen tile is 64x64, 4 bits");
    constexpr int MT = T::MT, NT = T::NT, TILE_BYTES = 64 * GS * BITS / 8;
    extern __shared__ __align__(128) unsigned char buf[];
    float* bmax_s = reinterpret_cast<float*>(buf + STAGES * T::STAGE);
    float* ubmax_s = bmax_s + BM * 4;
    const int tid = threadIdx.x, lane = tid & 31, wm = (WM > 1) ? (tid >> 7) : 0, wn = (tid >> 5) & 3;
    const int m_off = wm * (BM / WM);
    const int KG = K / GS, per = KG / P.sk;
    const int mine = P.tiles > (int)blockIdx.x ? (P.tiles - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
    const int count = mine * KG, rows = min(BM, M);
    auto stage = [&](int s) { return buf + s * T::STAGE; };
    auto tile_of_item = [&](int i) { return (int)blockIdx.x + (i / KG) * (int)gridDim.x; };
    constexpr int XC = (BM * T::CHUNKS + T::THREADS - 1) / T::THREADS;
    constexpr int WC = (T::W / 16 + T::THREADS - 1) / T::THREADS;
    constexpr int SC = (2 * T::S / 16 + T::THREADS - 1) / T::THREADS;
    const __nv_bfloat16* xsrc[XC];
    size_t woff[WC];
    int soff[SC], xdst[XC], wdst[WC], sdst[SC];
    bool xok[XC], wok[WC], sok[SC], sbias[SC];
#pragma unroll
    for (int j = 0; j < XC; ++j) {
        const int c = tid + j * T::THREADS, r = c / T::CHUNKS, ch = c % T::CHUNKS;
        xok[j] = c < BM * T::CHUNKS && r < rows;
        xsrc[j] = x + static_cast<size_t>(min(r, rows - 1)) * ldx + ch * 8;
        xdst[j] = r * T::ROW + swz<T::CHUNKS>(r, ch) * 16;
    }
#pragma unroll
    for (int j = 0; j < WC; ++j) {
        const int c = tid + j * T::THREADS, t = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
        wok[j] = c < T::W / 16;
        woff[j] = static_cast<size_t>(t) * KG * TILE_BYTES + off * 16;
        wdst[j] = T::X + c * 16;
    }
#pragma unroll
    for (int j = 0; j < SC; ++j) {
        const int c = tid + j * T::THREADS, which = c / (T::S / 16), off = c % (T::S / 16);
        sok[j] = c < 2 * (T::S / 16);
        sbias[j] = which;
        soff[j] = off * 8;
        sdst[j] = T::X + T::W + which * T::S + off * 16;
    }
    const bool xsok = tid < rows;
    const float* xssrc = xs + static_cast<size_t>(min(tid, rows - 1)) * KG;
    auto load_x = [&](int s, int i) {
        const int g = i % KG;
        unsigned char* p = stage(s);
#pragma unroll
        for (int j = 0; j < XC; ++j)
            if (xok[j]) cp16(p + xdst[j], xsrc[j] + g * GS);
        if (xsok) cp4(p + T::X + T::W + 2 * T::S + tid * 4, xssrc + g);
    };
    auto load_w = [&](int s, int i) {
        const int g = i % KG, n0 = tile_of_item(i) * BN;
        unsigned char* p = stage(s);
        const unsigned char* wb =
            reinterpret_cast<const unsigned char*>(P.w) + static_cast<size_t>(n0 / 64) * KG * TILE_BYTES;
#pragma unroll
        for (int j = 0; j < WC; ++j)
            if (wok[j]) cp16(p + wdst[j], wb + woff[j] + static_cast<size_t>(g) * TILE_BYTES);
#pragma unroll
        for (int j = 0; j < SC; ++j)
            if (sok[j])
                cp16(p + sdst[j], (sbias[j] ? P.biases : P.scales) + n0 + soff[j] + static_cast<size_t>(g) * P.npad);
    };
    for (int c = tid; c < BM * T::CHUNKS; c += T::THREADS)
        if (c / T::CHUNKS >= rows)
#pragma unroll
            for (int s = 0; s < STAGES; ++s)
                *reinterpret_cast<uint4*>(stage(s) + c / T::CHUNKS * T::ROW + c % T::CHUNKS * 16) = uint4{};
    float acc[MT][NT][4], tot[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[m][j][e] = tot[m][j][e] = 0.0f;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < count) load_w(s, s);
        commit();
    }
    grid_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < count) load_x(s, s);
        commit();
    }
    grid_launch();
    const bool write_out = P.out != nullptr;
    const bool write_bmax = bmax != nullptr;
    const bool write_ubmax = ubmax != nullptr && err_norm != nullptr && xnorm != nullptr;
    for (int it = 0; it < count; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < count) {
            load_x(next % STAGES, next);
            load_w(next % STAGES, next);
        }
        commit();
        const unsigned char* p = stage(it % STAGES);
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(p + T::X);
        const __nv_bfloat16* ps = reinterpret_cast<const __nv_bfloat16*>(p + T::X + T::W);
        const float* px = reinterpret_cast<const float*>(p + T::X + T::W + 2 * T::S);
        uint32_t lw[BITS];
        const uint4 four = *reinterpret_cast<const uint4*>(pw + (wn * 32 + lane) * 4);
        lw[0] = four.x;
        lw[1] = four.y;
        lw[2] = four.z;
        lw[3] = four.w;
        float d[MT][NT][4];
#pragma unroll
        for (int kt = 0; kt < GS / 16; ++kt) {
            uint32_t a[MT][4];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int r = m_off + m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a[m], p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint32_t b0 = pair_at<BITS>(lw, (j * 4 + kt) * 2);
                const uint32_t b1 = pair_at<BITS>(lw, (j * 4 + kt) * 2 + 1);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (kt == 0) mma0(d[m][j], a[m], b0, b1);
                    else mma(d[m][j], a[m], b0, b1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = wn * (BN / 4) + j * 8 + (lane & 3) * 2;
            const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(ps + col);
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(ps + BN + col);
            const float sv[2] = {__low2float(s2), __high2float(s2)};
            const float bv[2] = {__low2float(b2), __high2float(b2)};
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int r0 = m_off + m * 16 + (lane >> 2);
                const float xv[2] = {px[r0], px[r0 + 8]};
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[m][j][e] = __fmaf_rn(xv[e >> 1], bv[e & 1], __fmaf_rn(d[m][j][e], sv[e & 1], acc[m][j][e]));
            }
        }
        const int g = it % KG;
        if ((g + 1) % per == 0) {
            const bool first = g + 1 == per;
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int j = 0; j < NT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        tot[m][j][e] = first ? acc[m][j][e] : __fadd_rn(tot[m][j][e], acc[m][j][e]);
                        acc[m][j][e] = 0.0f;
                    }
            if (g == KG - 1) {
                const int tile = tile_of_item(it), n0 = tile * BN, N = P.n;
                float2 en[NT];
                if (write_ubmax) {
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const int col = n0 + wn * (BN / 4) + j * 8 + (lane & 3) * 2;
                        en[j] = (col + 1 < N) ? *reinterpret_cast<const float2*>(err_norm + col)
                                              : make_float2(col < N ? err_norm[col] : 0.0f, 0.0f);
                    }
                }
#pragma unroll
                for (int m = 0; m < MT; ++m)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int r = m_off + m * 16 + (lane >> 2) + h * 8;
                        float rmax = -INFINITY;
                        float umax = -INFINITY;
                        const float xn = (write_ubmax && r < M) ? xnorm[r] : 0.0f;
                        if (r < M) {
#pragma unroll
                            for (int j = 0; j < NT; ++j) {
                                const int col = n0 + wn * (BN / 4) + j * 8 + (lane & 3) * 2;
                                const float f0 = tot[m][j][2 * h];
                                const float f1 = tot[m][j][2 * h + 1];
                                if (write_out) {
                                    const __nv_bfloat162 v2 = __floats2bfloat162_rn(f0, f1);
                                    auto* dst = reinterpret_cast<__nv_bfloat16*>(P.out) + static_cast<size_t>(r) * N + col;
                                    if (col + 1 < N && (N & 1) == 0)
                                        *reinterpret_cast<__nv_bfloat162*>(dst) = v2;
                                    else {
                                        if (col < N) dst[0] = __low2bfloat16(v2);
                                        if (col + 1 < N) dst[1] = __high2bfloat16(v2);
                                    }
                                }
                                if (write_bmax && col < N) {
                                    rmax = fmaxf(rmax, f0);
                                    if (col + 1 < N) rmax = fmaxf(rmax, f1);
                                }
                                if (write_ubmax && col < N) {
                                    const float u0 = __fmaf_rn(en[j].x, xn, f0);
                                    umax = fmaxf(umax, u0);
                                    if (col + 1 < N) umax = fmaxf(umax, __fmaf_rn(en[j].y, xn, f1));
                                }
                            }
                        }
                        if (write_bmax) {
                            rmax = fmaxf(rmax, __shfl_xor_sync(~0u, rmax, 1));
                            rmax = fmaxf(rmax, __shfl_xor_sync(~0u, rmax, 2));
                            if ((lane & 3) == 0 && r < M) bmax_s[r * 4 + wn] = rmax;
                        }
                        if (write_ubmax) {
                            umax = fmaxf(umax, __shfl_xor_sync(~0u, umax, 1));
                            umax = fmaxf(umax, __shfl_xor_sync(~0u, umax, 2));
                            if ((lane & 3) == 0 && r < M) ubmax_s[r * 4 + wn] = umax;
                        }
                    }
                if (write_bmax || write_ubmax) {
                    __syncthreads();
                    for (int r = tid; r < M; r += T::THREADS) {
                        if (write_bmax) {
                            const float m0 = fmaxf(bmax_s[r * 4 + 0], bmax_s[r * 4 + 1]);
                            const float m1 = fmaxf(bmax_s[r * 4 + 2], bmax_s[r * 4 + 3]);
                            bmax[static_cast<size_t>(r) * P.tiles + tile] = fmaxf(m0, m1);
                        }
                        if (write_ubmax) {
                            const float u0 = fmaxf(ubmax_s[r * 4 + 0], ubmax_s[r * 4 + 1]);
                            const float u1 = fmaxf(ubmax_s[r * 4 + 2], ubmax_s[r * 4 + 3]);
                            ubmax[static_cast<size_t>(r) * P.tiles + tile] = fmaxf(u0, u1);
                        }
                    }
                }
            }
        }
    }
}
