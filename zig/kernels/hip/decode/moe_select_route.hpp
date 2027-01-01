#pragma once

// Fuse MoE top-k, BF16 softmax, shared gating and stable routing for up to 64 rows and 256 experts.

namespace {

constexpr int kSrMaxWords = 18;  // ceil(64 * 9 / 32)

struct MoeSelectRouteSm {
    uint32_t mask[257][kSrMaxWords];
    int counts[257];
    int starts[257];
    int ends[257];
    int w_c[16];
    int w_t[16];
};

__device__ __forceinline__ float sr_readlane(float v, int lane) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(v), lane));
#else
    return __shfl(v, lane, 32);
#endif
}

__device__ __forceinline__ void sr_wave_argmax(float& best, int& idx) {
#if defined(__GFX11__) || defined(__GFX12__)
    auto step = [&](auto xchg) {
        const float o = __uint_as_float(xchg(__float_as_uint(best)));
        const int at = static_cast<int>(xchg(static_cast<uint32_t>(idx)));
        if (o > best || (o == best && at < idx)) {
            best = o;
            idx = at;
        }
    };
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
#else
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float o = __shfl_xor(best, m, 32);
        const int at = __shfl_xor(idx, m, 32);
        if (o > best || (o == best && at < idx)) {
            best = o;
            idx = at;
        }
    }
#endif
}

__device__ __forceinline__ void sr_lds_barrier() {
#if defined(__GFX11__) || defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

}  // namespace

extern "C" __global__ void __launch_bounds__(512)
tf_moe_select_route(const float* __restrict__ logits, int* __restrict__ pick, float* __restrict__ wts,
                    int* __restrict__ members, int* __restrict__ items, int capacity, int rows, int experts,
                    int top_k, int tile, int shared_expert, int shared_tile) {
    __shared__ MoeSelectRouteSm sm;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int slots = top_k + 1;
    const int e_tot = experts + 1;
    const int pairs = rows * slots;
    const int nwords = (pairs + 31) >> 5;

    for (int e = tid; e < e_tot; e += 512) {
        for (int w = 0; w < nwords; ++w) sm.mask[e][w] = 0u;
    }
    sr_lds_barrier();

    for (int row = wave; row < rows; row += 16) {
        const float* row_l = logits + static_cast<long long>(row) * e_tot;
        float lv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int id = lane + j * 32;
            // Match tf_moe_select (act.hip): sanitize NaN logits to -inf so finite experts still win.
            const float v = (id < experts) ? row_l[id] : -INFINITY;
            lv[j] = (v != v) ? -INFINITY : v;
        }
        float my_top = 0.f;
        int my_idx = 0;
        for (int k = 0; k < top_k; ++k) {
            float best = lv[0];
            int idx = lane;
#pragma unroll
            for (int j = 1; j < 8; ++j) {
                if (lv[j] > best) {
                    best = lv[j];
                    idx = lane + j * 32;
                }
            }
            sr_wave_argmax(best, idx);
            if (lane == k) {
                my_top = best;
                my_idx = idx;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (lane + j * 32 == idx) lv[j] = -INFINITY;
            }
        }
        const float top0 = sr_readlane(my_top, 0);
        const float my_ev = (lane < top_k) ? expf(my_top - top0) : 0.f;
        float total = 0.f;
        for (int k = 0; k < top_k; ++k) total += sr_readlane(my_ev, k);
        if (lane < top_k) {
            const int q = row * slots + lane;
            pick[q] = my_idx;
            wts[q] = round_bf16_f(my_ev / total);
            atomicOr(&sm.mask[my_idx][q >> 5], 1u << (q & 31));
        } else if (lane == top_k) {
            const int q = row * slots + top_k;
            const float gate = round_bf16_f(row_l[experts]);
            pick[q] = experts;
            wts[q] = round_bf16_f(1.f / (1.f + expf(-gate)));
            atomicOr(&sm.mask[experts][q >> 5], 1u << (q & 31));
        }
    }
    sr_lds_barrier();

    int c_val = 0;
    int t_val = 0;
    if (tid < e_tot) {
        for (int w = 0; w < nwords; ++w) c_val += __popc(sm.mask[tid][w]);
        sm.counts[tid] = c_val;
        const int te = (tid == shared_expert) ? shared_tile : tile;
        t_val = (c_val + te - 1) / te;
    }
    // 2-level wave prefix scan across 16 waves (covers up to 512 >= e_tot).
    int inc_c = c_val;
    int inc_t = t_val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int pc = __shfl_up(inc_c, off, 32);
        const int pt = __shfl_up(inc_t, off, 32);
        if (lane >= off) {
            inc_c += pc;
            inc_t += pt;
        }
    }
    if (lane == 31) {
        sm.w_c[wave] = inc_c;
        sm.w_t[wave] = inc_t;
    }
    sr_lds_barrier();
    if (wave == 0) {
        int wc = lane < 16 ? sm.w_c[lane] : 0;
        int wt = lane < 16 ? sm.w_t[lane] : 0;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int pc = __shfl_up(wc, off, 32);
            const int pt = __shfl_up(wt, off, 32);
            if (lane >= off) {
                wc += pc;
                wt += pt;
            }
        }
        if (lane < 16) {
            sm.w_c[lane] = wc;
            sm.w_t[lane] = wt;
        }
    }
    sr_lds_barrier();
    if (tid < e_tot) {
        const int base_c = wave > 0 ? sm.w_c[wave - 1] : 0;
        const int base_t = wave > 0 ? sm.w_t[wave - 1] : 0;
        sm.starts[tid] = base_c + inc_c - c_val;
        sm.ends[tid] = base_t + inc_t;
    }
    sr_lds_barrier();

    if (tid < e_tot && c_val > 0) {
        int pos = sm.starts[tid];
        for (int w = 0; w < nwords; ++w) {
            uint32_t m = sm.mask[tid][w];
            while (m) {
                const int b = __ffs(m) - 1;
                members[pos++] = (w << 5) + b;
                m &= m - 1u;
            }
        }
    }
    for (int slot = tid; slot < capacity; slot += 512) {
        int lo = 0, hi = e_tot;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (sm.ends[mid] <= slot) lo = mid + 1;
            else hi = mid;
        }
        const int e = lo < e_tot - 1 ? lo : e_tot - 1;
        const int te = (e == shared_expert) ? shared_tile : tile;
        const int ce = sm.counts[e];
        const int reps = (ce + te - 1) / te;
        const int within = slot - (sm.ends[e] - reps);
        const int cnt = ce - within * te;
        items[slot * 3] = e;
        items[slot * 3 + 1] = sm.starts[e] + within * te;
        items[slot * 3 + 2] = cnt < 0 ? 0 : (cnt > te ? te : cnt);
    }
}
