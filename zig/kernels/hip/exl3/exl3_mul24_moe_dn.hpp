// Grouped MoE Down prefill for EXL3-INT8 (mul24): 256x256x64 wide int32-acc & non-acc BF16.

#pragma once

template <int K2>
__device__ __forceinline__ void m24_moe_dn_acc_i8_body(const Exl3W4A8MoeDownAccArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kW8MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, c = lane & 15;
    const float fast_lim = (a.top_k <= 8) ? kW8FastLim8
                                          : static_cast<float>((0x7fffffff / (a.top_k > 1 ? a.top_k : 1)) - 256);

    auto emit_acc = [&](int my_nb_rel, int tok, float ws, const float (&v)[4], const float (&sv0)[4]) {
        const long long row_id = static_cast<long long>(my_nb_rel) * a.M + tok;
        const long long off = row_id * 128 + 4 * lane;
        float sc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j] = bf16r(v[j] * sv0[j]) * ws;
        const float ssum = (fabsf(sc[0]) + fabsf(sc[1])) + (fabsf(sc[2]) + fabsf(sc[3]));
        int* dst = a.acc + off;
        if (__builtin_expect(__ballot(!(ssum <= fast_lim)) == 0u, 1)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                __hip_atomic_fetch_add(dst + j, __float2int_rn(sc[j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        } else {
            bool wrote_ovf = false;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (fabsf(sc[j]) <= fast_lim) {
                    __hip_atomic_fetch_add(dst + j, __float2int_rn(sc[j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                } else {
                    const float cl = fminf(fmaxf(sc[j], -kW8AccClamp), kW8AccClamp);
                    const long long q = static_cast<long long>(rintf(cl));
                    const uint32_t idx = __hip_atomic_fetch_add(&a.ovf_count[a.slice_idx], 1u, __ATOMIC_RELAXED,
                                                                __HIP_MEMORY_SCOPE_AGENT);
                    if (idx < kW8OvfCap) a.ovf_log[idx] = {q, static_cast<uint32_t>(off + j), 0u};
                    wrote_ovf = true;
                }
            }
            if (__ballot(wrote_ovf) != 0u && lane == 0) {
                __hip_atomic_store(&a.ovf_row[row_id], static_cast<uint8_t>(1u), __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    };

    const int nb_rel0 = static_cast<int>(blockIdx.x) * 2;
    if (nb_rel0 >= a.nb_slice) return;
    const bool has_nb1 = (nb_rel0 + 1) < a.nb_slice;
    const int nb_rel1 = has_nb1 ? (nb_rel0 + 1) : nb_rel0;
    const int nb0 = a.nb0 + nb_rel0;
    const int nb1 = a.nb0 + nb_rel1;

    union StageMem {
        struct { int8_t xs[2][2][256 * 32]; uint32_t ws[2][2][2][1024]; } k;
        struct { float epi[2][32][kW8LDE]; float sc[256]; float wt[256]; int tok[256]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const uint32_t* t_exp = uniform_ptr(a.td_ptrs ? reinterpret_cast<const uint32_t*>(a.td_ptrs[e])
                                                  : a.td_base + static_cast<long long>(e) * a.stride_e);
    const uint32_t* t_nb0 = t_exp + static_cast<long long>(nb0) * a.stride_nb;
    const uint32_t* t_nb1 = t_exp + static_cast<long long>(nb1) * a.stride_nb;

    i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i32x8{};

    m24_moe_256x256_bk64<K2, false>(sm.k, a.xd_q, t_nb0, t_nb1, a.stride_k, first, cnt, a.K, acc, tid, wave, lane);
    lds_barrier();

    if (tid < 256) {
        const bool rok = tid < cnt;
        sm.e.sc[tid] = rok ? (kW8Scale * a.xd_scale[first + tid]) : 0.f;
        if (rok) {
            const int pair = a.members[first + tid];
            const int tok = (a.top_k == 8) ? (pair >> 3) : (pair / a.top_k);
            const int slot = (a.top_k == 8) ? (pair & 7) : (pair - tok * a.top_k);
            sm.e.tok[tid] = tok;
            sm.e.wt[tid] = a.wts[static_cast<long long>(tok) * a.wts_stride + slot] * kW8AccScale;
        } else {
            sm.e.tok[tid] = 0;
            sm.e.wt[tid] = 0.f;
        }
    }
    lds_barrier();

    const int wm = wave >> 2, wn = wave & 3, b_nb_w = wn >> 1;
    const int e_nb_sel = wave >> 3, e_w8 = wave & 7;
    const int my_nb_rel = e_nb_sel ? nb_rel1 : nb_rel0;
    const int col_base = (e_nb_sel ? nb1 : nb0) * 128 + 4 * lane;
    const h4 sv_h = *gl(reinterpret_cast<const h4*>(a.svh_d + static_cast<long long>(e) * a.D + col_base));
    const float sv0[4] = {static_cast<float>(sv_h[0]) * kHadScale, static_cast<float>(sv_h[1]) * kHadScale,
                          static_cast<float>(sv_h[2]) * kHadScale, static_cast<float>(sv_h[3]) * kHadScale};

#pragma unroll
    for (int half_wm = 0; half_wm < 2; ++half_wm) {
        if (half_wm * 128 >= cnt) break;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (half_wm * 128 + 16 * ti >= cnt) break;
            if (half_wm > 0 || ti > 0) lds_barrier();
            if ((wm >> 1) == half_wm) {
                const int rbase = (wm & 1) * 16 + 8 * h;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = (wn & 1) * 64 + j * 16 + c;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rr = wm * 64 + 16 * ti + 8 * h + r;
                        sm.e.epi[b_nb_w][rbase + r][col] = sm.e.sc[rr] * static_cast<float>(acc[ti][j][r]);
                    }
                }
            }
            lds_barrier();
            if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
                for (int p = 0; p < 4; ++p) {
                    const int rloc = e_w8 + 8 * p;
                    const int row = (half_wm * 2 + (rloc >> 4)) * 64 + 16 * ti + (rloc & 15);
                    if (row < cnt) {
                        const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.e.epi[e_nb_sel][rloc][4 * lane]);
                        float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                        fwht128(v, lane);
                        emit_acc(my_nb_rel, sm.e.tok[row], sm.e.wt[row], v, sv0);
                    }
                }
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

template <int K2>
__device__ __forceinline__ void m24_moe_dn_i8_q_body(const Exl3W4A8MoeDownArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kW8MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, c = lane & 15;

    const int n_nb = a.D >> 7;
    const int nb0 = static_cast<int>(blockIdx.x) * 2;
    if (nb0 >= n_nb) return;
    const bool has_nb1 = (nb0 + 1) < n_nb;
    const int nb1 = has_nb1 ? (nb0 + 1) : nb0;

    union StageMem {
        struct { int8_t xs[2][2][256 * 32]; uint32_t ws[2][2][2][1024]; } k;
        struct { float epi[2][32][kW8LDE]; float sc[256]; int mem[256]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const uint32_t* t_exp = uniform_ptr(a.td_ptrs ? reinterpret_cast<const uint32_t*>(a.td_ptrs[e])
                                                  : a.td_base + static_cast<long long>(e) * a.stride_e);
    const uint32_t* t_nb0 = t_exp + static_cast<long long>(nb0) * a.stride_nb;
    const uint32_t* t_nb1 = t_exp + static_cast<long long>(nb1) * a.stride_nb;

    i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i32x8{};

    m24_moe_256x256_bk64<K2, false>(sm.k, a.xd_q, t_nb0, t_nb1, a.stride_k, first, cnt, a.K, acc, tid, wave, lane);
    lds_barrier();

    if (tid < 256) {
        const bool rok = tid < cnt;
        sm.e.sc[tid] = rok ? (a.xd_scale[first + tid] * kW8Scale) : 0.f;
        sm.e.mem[tid] = rok ? a.members[first + tid] : 0;
    }
    lds_barrier();

    const int wm = wave >> 2, wn = wave & 3, b_nb_w = wn >> 1;
    const int e_nb_sel = wave >> 3, e_w8 = wave & 7;
    const int col_base = (e_nb_sel ? nb1 : nb0) * 128 + 4 * lane;
    const h4 sv_h = *gl(reinterpret_cast<const h4*>(a.svh_d + static_cast<long long>(e) * a.D + col_base));
    const float sv0[4] = {static_cast<float>(sv_h[0]), static_cast<float>(sv_h[1]),
                          static_cast<float>(sv_h[2]), static_cast<float>(sv_h[3])};

#pragma unroll
    for (int half_wm = 0; half_wm < 2; ++half_wm) {
        if (half_wm * 128 >= cnt) break;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (half_wm * 128 + 16 * ti >= cnt) break;
            if (half_wm > 0 || ti > 0) lds_barrier();
            if ((wm >> 1) == half_wm) {
                const int rbase = (wm & 1) * 16 + 8 * h;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = (wn & 1) * 64 + j * 16 + c;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rr = wm * 64 + 16 * ti + 8 * h + r;
                        sm.e.epi[b_nb_w][rbase + r][col] = sm.e.sc[rr] * static_cast<float>(acc[ti][j][r]);
                    }
                }
            }
            lds_barrier();
            if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
                for (int p = 0; p < 4; ++p) {
                    const int rloc = e_w8 + 8 * p;
                    const int row = (half_wm * 2 + (rloc >> 4)) * 64 + 16 * ti + (rloc & 15);
                    if (row < cnt) {
                        const long long dst_r = static_cast<long long>(sm.e.mem[row]);
                        const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.e.epi[e_nb_sel][rloc][4 * lane]);
                        float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                        fwht128(v, lane);
                        float o4[4] = {v[0] * kHadScale * sv0[0], v[1] * kHadScale * sv0[1],
                                       v[2] * kHadScale * sv0[2], v[3] * kHadScale * sv0[3]};
                        if (a.y_kind == 2) {
                            const uint32_t lo = static_cast<uint32_t>(bf16_bits(o4[0])) |
                                                (static_cast<uint32_t>(bf16_bits(o4[1])) << 16);
                            const uint32_t hi = static_cast<uint32_t>(bf16_bits(o4[2])) |
                                                (static_cast<uint32_t>(bf16_bits(o4[3])) << 16);
                            __builtin_nontemporal_store(
                                u32x2{lo, hi},
                                reinterpret_cast<u32x2*>(static_cast<uint16_t*>(a.y) + dst_r * a.D + col_base));
                        } else {
                            store4_out(a.y, a.y_kind, dst_r * a.D + col_base, o4);
                        }
                    }
                }
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}
