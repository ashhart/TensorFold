#pragma once

// 32-WG (4 * nb_g, NT=1/WG) fused conv projection + dyn_conv(b0->xin, b1->dyn): 2x CU parallelism vs 16-WG NT=2.
template <int G>
__device__ __forceinline__ void affine_wmma12_dynconv32_tile(const Affine& a, const float* __restrict__ base,
                                                             void* __restrict__ xin, int conv_group, int block_rows,
                                                             unsigned int* flags) {
    using Dec = MlxDecoder<4>;
    __shared__ union { float red[kAw12Waves / 2][8][32]; float sh_d[2][16][16]; } sm;
    const int D = a.k, conv_groups = D / conv_group, nb_g = conv_groups >> 4;
    const int bx = static_cast<int>(blockIdx.x), q_blk = bx / nb_g, g_blk = bx - q_blk * nb_g;
    const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int cl = lane & 15, rh = lane >> 4, groups = D / G;
    constexpr int kSteps = G / 16;
    const int tile = q_blk * nb_g + g_blk, col = tile * 16 + cl;
    const int g0 = wave * groups / kAw12Waves, g1 = (wave + 1) * groups / kAw12Waves;
    const bool live = cl < a.m;
    const short* xr = static_cast<const short*>(a.x) + static_cast<long long>(live ? cl : 0) * D + rh * (G / 2);
    const aw12_bf16x8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const short one = 0x3F80;
    const aw12_bf16x8 ones = {one, one, one, one, one, one, one, one};
    const aw12_f32x8 zf = {0, 0, 0, 0, 0, 0, 0, 0};
    aw12_f32x8 acc = zf;
    auto run_dc = [&](auto is_pk) {
        constexpr bool PK = decltype(is_pk)::value;
        const uint32_t* wc = PK ? (a.words + (static_cast<long long>(tile) * groups * 32 + lane) * 4)
                                : (a.words + static_cast<long long>(col) * (D / 8) + rh * kSteps);
        const long long tc = PK ? (static_cast<long long>(tile) * groups * 16 + cl) : (static_cast<long long>(col) * groups);
        Aw12Words<G> cur;
        for (int g = g0; g < g1; ++g) {
            float fsc, fbi;
            if constexpr (PK) {
                cur.load(wc + (static_cast<long long>(g) << 7));
                const long long ti = tc + (static_cast<long long>(g) << 4);
                fsc = __uint_as_float(static_cast<uint32_t>(static_cast<const uint16_t*>(a.scale.p)[ti]) << 16);
                fbi = __uint_as_float(static_cast<uint32_t>(static_cast<const uint16_t*>(a.bias.p)[ti]) << 16);
            } else {
                cur.load(wc + static_cast<long long>(g) * (G / 8));
                fsc = Dec::table_float(a.scale, Dec::table_bits(a.scale, tc + g));
                fbi = Dec::table_float(a.bias, Dec::table_bits(a.bias, tc + g));
            }
            aw12_f32x8 d = zf, sx = zf;
#pragma unroll
            for (int s_ = 0; s_ < kSteps; ++s_) {
                const aw12_bf16x8 af = live ? *reinterpret_cast<const aw12_bf16x8*>(xr + static_cast<long long>(g) * G + s_ * 8) : zero8;
                d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, aw12_codes(cur.w[s_]), d);
                sx = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, ones, sx);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = Dec::fold_bias(Dec::fold_scale(acc[i], d[i], fsc), sx[i], fbi);
        }
    };
    if (G == 64 && a.scale.kind == 3) run_dc(std::true_type{});
    else run_dc(std::false_type{});
#pragma unroll
    for (int live_w = kAw12Waves / 2; live_w >= 1; live_w >>= 1) {
        if (wave >= live_w && wave < 2 * live_w)
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.red[wave - live_w][i][lane] = acc[i];
        aw12_lds_barrier();
        if (wave < live_w)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += sm.red[wave][i][lane];
        if (live_w > 1) aw12_lds_barrier();
    }
    __bf16* dyn_out = reinterpret_cast<__bf16*>(a.out16);
    if (q_blk != 1) {
        if (wave == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = 8 * rh + i;
                if (row < a.m) dyn_out[static_cast<long long>(row) * a.n + col] = narrow<DotBF16>(acc[i]);
            }
        }
        if (q_blk == 0) {
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (tid == 0) {
                __scoped_atomic_store_n(&flags[4 + g_blk], 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
        return;
    }
    auto wide = [](float v) { return __uint_as_float(static_cast<uint32_t>(__builtin_bit_cast(unsigned short, narrow<DotBF16>(v))) << 16); };
    aw12_lds_barrier();
    if (wave == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = 8 * rh + i;
            if (row < a.m) sm.sh_d[1][row][cl] = wide(acc[i]);
        }
    }
    if (tid == 0) {
        while (__scoped_atomic_load_n(&flags[4 + g_blk], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) == 0u) __builtin_amdgcn_s_sleep(1);
        __scoped_atomic_store_n(&flags[4 + g_blk], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    if (wave == 0) {
        const uint16_t* du = reinterpret_cast<const uint16_t*>(a.out16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = 8 * rh + i;
            if (row < a.m) sm.sh_d[0][row][cl] = __uint_as_float(static_cast<uint32_t>(du[static_cast<long long>(row) * a.n + g_blk * 16 + cl]) << 16);
        }
    }
    aw12_lds_barrier();
    const uint16_t* x_u16 = static_cast<const uint16_t*>(a.x);
    __bf16* xin_out = static_cast<__bf16*>(xin);
    const int span = 16 * conv_group, c_base = g_blk * span;
    for (int off = tid; off < span; off += 256) {
        const int g_loc = off / conv_group, c = c_base + off;
        const float b0 = base[c], b1 = base[D + c];
        for (int t = 0; t < a.m; ++t) {
            const float x0 = __uint_as_float(static_cast<uint32_t>(x_u16[static_cast<long long>(t) * D + c]) << 16);
            float total = wide(wide(b0 * x0) + wide(sm.sh_d[0][t][g_loc] * x0));
            if ((t % block_rows) >= 1) {
                const float x1 = __uint_as_float(static_cast<uint32_t>(x_u16[static_cast<long long>(t - 1) * D + c]) << 16);
                total = wide(wide(total + wide(b1 * x1)) + wide(sm.sh_d[1][t][g_loc] * x1));
            }
            xin_out[static_cast<long long>(t) * D + c] = narrow<DotBF16>(total);
        }
    }
}

// One row t of prev dyn_conv(branch=1)+res->h_out+RMSNorm->op (or plain RMSNorm of p.res when p.x==nullptr).
__device__ __forceinline__ void aw12_rms_row(const RmsDynConvPrev& p, void* out_ptr, int t, int D, int conv_group,
                                             int block_rows, int skip_first) {
    const int tid = threadIdx.x;
    const int local = (block_rows > 0) ? (t % block_rows) : 0;
    if (skip_first && local == 0) return;
    const uint16_t* xp = static_cast<const uint16_t*>(p.x);
    const uint16_t* dp = static_cast<const uint16_t*>(p.dyn);
    const uint16_t* rp = static_cast<const uint16_t*>(p.res);
    uint16_t* hp = static_cast<uint16_t*>(p.h_out);
    uint16_t* op = static_cast<uint16_t*>(out_ptr);
    const bool has_conv = (xp != nullptr);
    const bool has_l1 = has_conv && (local > 0);
    const bool has_res = (rp != nullptr), has_nw = (p.norm_w != nullptr);
    const int groups = has_conv ? (D / conv_group) : 1;
    const bool pow2_g = has_conv && ((conv_group & (conv_group - 1)) == 0);
    const int gshift = pow2_g ? (__ffs(conv_group) - 1) : 0;
    const long long xrow0 = static_cast<long long>(t) * D;
    const long long xrow1 = static_cast<long long>(t - 1) * D;
    const long long drow0 = static_cast<long long>(t) * (4 * groups) + static_cast<long long>(2) * groups;
    const long long drow1 = drow0 + groups;
    const float* b0 = has_conv ? (p.base + static_cast<long long>(2) * D) : nullptr;
    const float* b1 = has_conv ? (b0 + D) : nullptr;
    auto load_bf = [](uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); };
    auto store_bf = [](float v) { return __builtin_bit_cast(uint16_t, narrow<DotBF16>(v)); };
    auto round_bf = [&](float v) { return load_bf(store_bf(v)); };
    uint16_t lx0[8], lx1[8], lr0[8], ld0[8], ld1[8];
    float lb0[8], lb1[8], lnw[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c = tid + k * 256;
        if (c >= D) break;
        if (has_conv) {
            const int g = pow2_g ? (c >> gshift) : (c / conv_group);
            lx0[k] = xp[xrow0 + c]; ld0[k] = dp[drow0 + g]; lb0[k] = b0[c];
            if (has_l1) { lx1[k] = xp[xrow1 + c]; ld1[k] = dp[drow1 + g]; lb1[k] = b1[c]; }
        }
        if (has_res) lr0[k] = rp[xrow0 + c];
        if (has_nw) lnw[k] = p.norm_w[c];
    }
    alignas(16) __shared__ uint16_t row_h[2048];
    __shared__ float inv_s;
    float rv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c = tid + k * 256;
        if (c >= D) break;
        float total;
        if (has_conv) {
            const float x0 = load_bf(lx0[k]), d0 = load_bf(ld0[k]);
            total = round_bf(lb0[k] * x0);
            total = round_bf(total + round_bf(d0 * x0));
            if (has_l1) {
                const float x1 = load_bf(lx1[k]), d1 = load_bf(ld1[k]);
                total = round_bf(total + round_bf(lb1[k] * x1));
                total = round_bf(total + round_bf(d1 * x1));
            }
            if (has_res) total = round_bf(total + load_bf(lr0[k]));
            const uint16_t tb = store_bf(total);
            if (hp != nullptr) hp[xrow0 + c] = tb;
            row_h[c] = tb;
            rv[k] = load_bf(tb);
        } else {
            row_h[c] = lr0[k];
            rv[k] = load_bf(lr0[k]);
        }
    }
    aw12_lds_barrier();
    // Exact single-wave stride-32 FP32 sum of squares matching ops/act.hip:rms_kernel and draft/fused.hpp.
    if (tid < 32) {
        float sum = 0.f;
        for (int i = tid; i < D; i += 32) {
            const float v = load_bf(row_h[i]);
            sum += v * v;
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
        const float inv = rsqrtf(__shfl(sum, 0, 32) / static_cast<float>(D) + p.eps);
        if (tid == 0) inv_s = inv;
    }
    aw12_lds_barrier();
    const float inv = inv_s;
    const int out_row = skip_first ? ((t / block_rows) * (block_rows - 1) + local - 1) : t;
    const long long orow = static_cast<long long>(out_row) * D;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c = tid + k * 256;
        if (c >= D) break;
        float val = rv[k] * inv;
        if (has_nw) val *= lnw[k];
        op[orow + c] = store_bf(val);
    }
}

// Fused prev dyn_conv(b1)+res+RMSNorm->a.x + cooperative grid barrier + dynconv32 (M<=n_tail<=32, D<=2048).
template <int G>
__device__ __forceinline__ void affine_wmma12_rms_dynconv_tile(const Affine& a, const RmsDynConvPrev& p,
                                                               const float* __restrict__ base, void* __restrict__ xin,
                                                               int conv_group, int block_rows, int n_tail = 0) {
    const int bx = blockIdx.x, tid = threadIdx.x;
    const unsigned int nt = static_cast<unsigned int>(n_tail > 0 ? n_tail : static_cast<int>(gridDim.x));
    if (bx < a.m) {
        aw12_rms_row(p, const_cast<void*>(a.x), bx, a.k, conv_group, block_rows, 0);
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (tid == 0) {
            __scoped_atomic_fetch_add(&p.flags[0], 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
    if (tid == 0) {
        while (__scoped_atomic_load_n(&p.flags[0], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < static_cast<unsigned int>(a.m))
            __builtin_amdgcn_s_sleep(1);
        if (__scoped_atomic_fetch_add(&p.flags[1], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1u == nt) {
            __scoped_atomic_store_n(&p.flags[0], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&p.flags[1], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    affine_wmma12_dynconv32_tile<G>(a, base, xin, conv_group, block_rows, p.flags);
}

// Fused m1_n1 BF16 proj + cooperative grid barrier + rms_dynconv (conv.words != null) or rms/dyn_conv_rms tail.
template <int G>
__device__ __forceinline__ void affine_wmma12_n1_rms_dynconv_tile(const Affine& proj, const Affine& conv,
                                                                  const RmsDynConvPrev& p, const float* __restrict__ base,
                                                                  void* __restrict__ xin, int conv_group, int block_rows) {
    StreamSides no_sides{};
    affine_wmma12_tile<1, 1, G, StreamSides, false>(proj, no_sides);
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0) {
        __scoped_atomic_fetch_add(&p.flags[2], 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    const bool has_conv_proj = (conv.words != nullptr);
    const int tail_wgs = has_conv_proj ? (4 * ((conv.k / conv_group) >> 4)) : proj.m;
    if (static_cast<int>(blockIdx.x) >= tail_wgs) return;
    if (threadIdx.x == 0) {
        while (__scoped_atomic_load_n(&p.flags[2], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < gridDim.x)
            __builtin_amdgcn_s_sleep(1);
        if (__scoped_atomic_fetch_add(&p.flags[3], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1u ==
            static_cast<unsigned int>(tail_wgs)) {
            __scoped_atomic_store_n(&p.flags[2], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&p.flags[3], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    if (has_conv_proj) {
        affine_wmma12_rms_dynconv_tile<G>(conv, p, base, xin, conv_group, block_rows, tail_wgs);
    } else {
        aw12_rms_row(p, const_cast<void*>(conv.x), static_cast<int>(blockIdx.x), proj.n, conv_group, block_rows, p.pad);
    }
}
