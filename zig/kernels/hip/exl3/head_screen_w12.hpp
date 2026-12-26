// gfx12 FP16 WMMA scores the codes4 layout and bounds each 32-column wave with Cauchy–Schwarz.
__device__ __forceinline__ void screen4_w12_body(const HeadScreenArgs& a) {
    typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
    typedef float f32x8 __attribute__((ext_vector_type(8)));
    constexpr int MR = 16;
    constexpr int NT = 2;
    __shared__ float gsum[MR][kScreenMaxK / 128];
    __shared__ float gnorm2[MR][kScreenMaxK / 128];
    __shared__ float xnorm[MR];
    __shared__ float wmax[MR][4];
    __shared__ float wub[MR][4];
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int cl = lane & 15, rh = lane >> 4;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7;
    const int j0 = blockIdx.x * 128 + wave * 32;
    const bool save_stats = (blockIdx.x == 0 && a.xstats != nullptr);

    for (int i = tid; i < M * G; i += 128) {
        const int r = i / G, g = i % G;
        const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)r * K + g * 128;
        float s = 0.f, ss = 0.f;
        for (int k = 0; k < 128; ++k) {
            const float xv = static_cast<float>(xr[k]);
            s += xv;
            ss = screen_accum_xnorm2(ss, xv, __builtin_bit_cast(uint16_t, xr[k]));
        }
        gsum[r][g] = s;
        gnorm2[r][g] = ss;
    }
    if (save_stats) {
        const int n_q = 4 * G;
        for (int i = tid; i < M * n_q; i += 128) {
            const int r = i / n_q, gh = i - r * n_q;
            const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)r * K + gh * 32;
            float sh = 0.f;
            for (int k = 0; k < 32; ++k) sh += static_cast<float>(xr[k]);
            a.xstats[M + i] = sh;
        }
    }
    lds_barrier();
    if (tid < M) {
        float tot = 0.f;
        for (int g = 0; g < G; ++g) tot += gnorm2[tid][g];
        const float xn = screen_xnorm_ub(tot, G);
        xnorm[tid] = xn;
        if (save_stats) a.xstats[tid] = xn;
    }
    lds_barrier();

    const bool live_a = (cl < M);
    const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)(live_a ? cl : 0) * K + 8 * rh;
    const f16x8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const f32x8 zf = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 out[NT] = {zf, zf};
    const u32x4* col[NT] = {a.codes + j0 + cl, a.codes + j0 + 16 + cl};
    u32x4 nxt[NT] = {__builtin_nontemporal_load(gl(col[0])), __builtin_nontemporal_load(gl(col[1]))};
    const int n_chunks = 4 * G;

    for (int g = 0; g < G; ++g) {
        f32x8 d[NT] = {zf, zf};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const u32x4 cur[NT] = {nxt[0], nxt[1]};
            const int idx_n = 4 * g + h + 1;
            if (idx_n < n_chunks) {
                nxt[0] = __builtin_nontemporal_load(gl(col[0] + (long long)idx_n * N));
                nxt[1] = __builtin_nontemporal_load(gl(col[1] + (long long)idx_n * N));
            }
#pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
                const int k0 = g * 128 + h * 32 + k16 * 16;
                const f16x8 af = live_a ? *reinterpret_cast<const f16x8*>(xr + k0) : zero8;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint32_t w = rh ? cur[nt][2 * k16 + 1] : cur[nt][2 * k16];
                    u32x4 hb;
                    hb.x = ((w & 0x000F000Fu) << 6) | 0x4C004C00u;
                    hb.y = ((w & 0x00F000F0u) << 2) | 0x4C004C00u;
                    hb.z = ((w & 0x0F000F00u) >> 2) | 0x4C004C00u;
                    hb.w = ((w & 0xF000F000u) >> 6) | 0x4C004C00u;
                    d[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, __builtin_bit_cast(f16x8, hb), d[nt]);
                }
            }
        }
        const int r_base = rh * 8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float s = __half2float(a.scales[(long long)g * N + j0 + nt * 16 + cl]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = r_base + i;
                if (row < M) out[nt][i] += s * (d[nt][i] - 23.5f * gsum[row][g]);
            }
        }
    }

    const float e4[NT] = {a.enorm[j0 + cl], a.enorm[j0 + 16 + cl]};
    const int r_base = rh * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = r_base + i;
        float m = -INFINITY;
        float u = -INFINITY;
        if (row < M) {
            const float xn = xnorm[row];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float v = out[nt][i];
                const long long at = (long long)row * N + j0 + nt * 16 + cl;
                if (a.y_f32 != nullptr) __builtin_nontemporal_store(v, gl(a.y_f32 + at));
                const float kept = screen_store_y(a.y, a.y_kind, at, v);
                const float ub = screen_ub_safe(v, xn, e4[nt], a.y_kind);
                m = fmaxf(m, kept);
                u = fmaxf(u, ub);
            }
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor(m, o, 32));
            u = fmaxf(u, __shfl_xor(u, o, 32));
        }
        if (cl == 0 && row < M) {
            wmax[row][wave] = m;
            wub[row][wave] = u;
        }
    }
    lds_barrier();
    if (tid < M) {
        const long long at = (long long)tid * (N >> 7) + blockIdx.x;
        a.bmax[at] = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        const long long uat = at * 4;
        a.bub[uat + 0] = wub[tid][0];
        a.bub[uat + 1] = wub[tid][1];
        a.bub[uat + 2] = wub[tid][2];
        a.bub[uat + 3] = wub[tid][3];
    }
}


// Stage 1 (gfx12 FP16 WMMA, M=17..32): reads 4-bit codes4 once for two 16-row tiles (0..15 & 16..31).
__device__ __forceinline__ void screen4_w12_m32_body(const HeadScreenArgs& a) {
    typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
    typedef float f32x8 __attribute__((ext_vector_type(8)));
    constexpr int MR = 32;
    constexpr int NT = 2;
    __shared__ float gsum[MR][kScreenMaxK / 128];
    __shared__ float gnorm2[MR][kScreenMaxK / 128];
    __shared__ float xnorm[MR];
    __shared__ float wmax[MR][4];
    __shared__ float wub[MR][4];
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int cl = lane & 15, rh = lane >> 4;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7;
    const int j0 = blockIdx.x * 128 + wave * 32;
    const bool save_stats = (blockIdx.x == 0 && a.xstats != nullptr);

    for (int i = tid; i < M * G; i += 128) {
        const int r = i / G, g = i % G;
        const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)r * K + g * 128;
        float s = 0.f, ss = 0.f;
        for (int k = 0; k < 128; ++k) {
            const float xv = static_cast<float>(xr[k]);
            s += xv;
            ss = screen_accum_xnorm2(ss, xv, __builtin_bit_cast(uint16_t, xr[k]));
        }
        gsum[r][g] = s;
        gnorm2[r][g] = ss;
    }
    if (save_stats) {
        const int n_q = 4 * G;
        for (int i = tid; i < M * n_q; i += 128) {
            const int r = i / n_q, gh = i - r * n_q;
            const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)r * K + gh * 32;
            float sh = 0.f;
            for (int k = 0; k < 32; ++k) sh += static_cast<float>(xr[k]);
            a.xstats[M + i] = sh;
        }
    }
    lds_barrier();
    if (tid < M) {
        float tot = 0.f;
        for (int g = 0; g < G; ++g) tot += gnorm2[tid][g];
        const float xn = screen_xnorm_ub(tot, G);
        xnorm[tid] = xn;
        if (save_stats) a.xstats[tid] = xn;
    }
    lds_barrier();

    const bool live0 = (cl < M);
    const bool live1 = (16 + cl < M);
    const _Float16* xr0 = reinterpret_cast<const _Float16*>(a.xh) + (long long)(live0 ? cl : 0) * K + 8 * rh;
    const _Float16* xr1 = reinterpret_cast<const _Float16*>(a.xh) + (long long)(live1 ? (16 + cl) : 0) * K + 8 * rh;
    const f16x8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const f32x8 zf = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 out0[NT] = {zf, zf};
    f32x8 out1[NT] = {zf, zf};
    const u32x4* col[NT] = {a.codes + j0 + cl, a.codes + j0 + 16 + cl};
    u32x4 nxt[NT] = {__builtin_nontemporal_load(gl(col[0])), __builtin_nontemporal_load(gl(col[1]))};
    const int n_chunks = 4 * G;

    for (int g = 0; g < G; ++g) {
        f32x8 d0[NT] = {zf, zf};
        f32x8 d1[NT] = {zf, zf};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const u32x4 cur[NT] = {nxt[0], nxt[1]};
            const int idx_n = 4 * g + h + 1;
            if (idx_n < n_chunks) {
                nxt[0] = __builtin_nontemporal_load(gl(col[0] + (long long)idx_n * N));
                nxt[1] = __builtin_nontemporal_load(gl(col[1] + (long long)idx_n * N));
            }
#pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
                const int k0 = g * 128 + h * 32 + k16 * 16;
                const f16x8 af0 = live0 ? *reinterpret_cast<const f16x8*>(xr0 + k0) : zero8;
                const f16x8 af1 = live1 ? *reinterpret_cast<const f16x8*>(xr1 + k0) : zero8;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint32_t w = rh ? cur[nt][2 * k16 + 1] : cur[nt][2 * k16];
                    u32x4 hb;
                    hb.x = ((w & 0x000F000Fu) << 6) | 0x4C004C00u;
                    hb.y = ((w & 0x00F000F0u) << 2) | 0x4C004C00u;
                    hb.z = ((w & 0x0F000F00u) >> 2) | 0x4C004C00u;
                    hb.w = ((w & 0xF000F000u) >> 6) | 0x4C004C00u;
                    const f16x8 bf = __builtin_bit_cast(f16x8, hb);
                    d0[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af0, bf, d0[nt]);
                    d1[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af1, bf, d1[nt]);
                }
            }
        }
        const int r_base = rh * 8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float s = __half2float(a.scales[(long long)g * N + j0 + nt * 16 + cl]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r0 = r_base + i;
                if (r0 < M) out0[nt][i] += s * (d0[nt][i] - 23.5f * gsum[r0][g]);
                const int r1 = 16 + r_base + i;
                if (r1 < M) out1[nt][i] += s * (d1[nt][i] - 23.5f * gsum[r1][g]);
            }
        }
    }

    const float e4[NT] = {a.enorm[j0 + cl], a.enorm[j0 + 16 + cl]};
    const int r_base = rh * 8;
    auto emit_tile = [&](int base_row, const f32x8 (&out)[NT]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = base_row + r_base + i;
            float m = -INFINITY;
            float u = -INFINITY;
            if (row < M) {
                const float xn = xnorm[row];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const float v = out[nt][i];
                    const long long at = (long long)row * N + j0 + nt * 16 + cl;
                    if (a.y_f32 != nullptr) __builtin_nontemporal_store(v, gl(a.y_f32 + at));
                    const float kept = screen_store_y(a.y, a.y_kind, at, v);
                    const float ub = screen_ub_safe(v, xn, e4[nt], a.y_kind);
                    m = fmaxf(m, kept);
                    u = fmaxf(u, ub);
                }
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                m = fmaxf(m, __shfl_xor(m, o, 32));
                u = fmaxf(u, __shfl_xor(u, o, 32));
            }
            if (cl == 0 && row < M) {
                wmax[row][wave] = m;
                wub[row][wave] = u;
            }
        }
    };
    emit_tile(0, out0);
    emit_tile(16, out1);
    lds_barrier();
    if (tid < M) {
        const long long at = (long long)tid * (N >> 7) + blockIdx.x;
        a.bmax[at] = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        const long long uat = at * 4;
        a.bub[uat + 0] = wub[tid][0];
        a.bub[uat + 1] = wub[tid][1];
        a.bub[uat + 2] = wub[tid][2];
        a.bub[uat + 3] = wub[tid][3];
    }
}

__device__ __forceinline__ bool screen_argmax_better(float a, int ia, float b, int ib) {
    const bool na = (a != a), nb = (b != b);
    if (na || nb) return na && (!nb || ia < ib);
    return a > b || (a == b && ia < ib);
}

// 1-launch exact argmax over rescored blocks (row list0 + global surv_list >= 0). Grid (rows), block 256.
__device__ __forceinline__ void screen_argmax_body(const void* __restrict__ y, const int* __restrict__ list0,
                                                   const int* __restrict__ surv_list, int y_kind, int vocab, int nb,
                                                   int hot, int* __restrict__ out) {
    __shared__ int s_surv[kScreenMaxBlocks];
    __shared__ int s_cnt;
    __shared__ float sv[8];
    __shared__ int si[8];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const long long rbase = static_cast<long long>(row) * vocab;
    if (tid == 0) s_cnt = 0;
    lds_barrier();
    for (int b = tid; b < nb; b += 256) {
        const int sb = surv_list[b];
        if (sb >= 0) s_surv[atomicAdd(&s_cnt, 1)] = sb;
    }
    float best_v = 0.0f;
    int best_i = -1;
    const int total_hot = static_cast<int>(gridDim.x) * hot;
    for (int h = tid >> 7; h < total_hot; h += 2) {
        const int blk = list0[h];
        if (blk >= 0 && blk < nb) {
            const int col = blk * 128 + (tid & 127);
            const float v = screen_load_y(y, y_kind, rbase + col);
            if (best_i < 0 || screen_argmax_better(v, col, best_v, best_i)) {
                best_v = v;
                best_i = col;
            }
        }
    }
    lds_barrier();
    const int n_s = s_cnt;
    for (int s = tid >> 7; s < n_s; s += 2) {
        const int blk = s_surv[s];
        const int col = blk * 128 + (tid & 127);
        const float v = screen_load_y(y, y_kind, rbase + col);
        if (best_i < 0 || screen_argmax_better(v, col, best_v, best_i)) {
            best_v = v;
            best_i = col;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(best_v, o, 32);
        const int oi = __shfl_xor(best_i, o, 32);
        if (oi >= 0 && (best_i < 0 || screen_argmax_better(ov, oi, best_v, best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sv[wave] = best_v;
        si[wave] = best_i;
    }
    lds_barrier();
    if (tid == 0) {
        float tv = sv[0];
        int ti = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (si[w] >= 0 && (ti < 0 || screen_argmax_better(sv[w], si[w], tv, ti))) {
                tv = sv[w];
                ti = si[w];
            }
        }
        out[row] = ti;
    }
}
