#pragma once

// Certified-lossless LM-head screen: load-built 4-bit + 4-bit residual planes score every column with provable

#include "common/arch.hpp"
#include "ops/common.hpp"

namespace tf_exl3 {

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* gl(const T* p) {
    return (const __attribute__((address_space(1))) T*)p;
}

template <typename T>
__device__ __forceinline__ __attribute__((address_space(1))) T* gl(T* p) {
    return (__attribute__((address_space(1))) T*)p;
}

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Widest K the screen stages and the most rows a screen launch takes.
constexpr int kScreenMaxK = 4096;
constexpr int kScreenMaxRows = 32;
// Blocks a row a pick may hold, and the most column blocks it ranks.
constexpr int kScreenMaxHot = 64;
constexpr int kScreenMaxBlocks = 2048;

#if TF_DEVICE_WMMA_GFX12
typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t* cu32p;

// Order-preserving float-to-u32 key matching IEEE total order (-0 == +0, NaN mapped to -inf).
__device__ __forceinline__ uint32_t screen_ord(float v) {
    if (!(v == v)) return 0x007fffffu;
    const uint32_t u = (v == 0.f) ? 0u : __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float screen_unord(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    return __uint_as_float(u);
}
#endif

}  // namespace tf_exl3

#include "exl3/head_screen_exact.hpp"
#include "exl3/head_screen_draft2b.hpp"

namespace tf_exl3 {

#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ void screen_shfl_swap(uint32_t& k, int& i, int mask, bool desc) {
    const uint32_t ok = __shfl_xor(k, mask, 32);
    const int oi = __shfl_xor(i, mask, 32);
    const bool me_gt = (k > ok) || (k == ok && i < oi);
    const bool hi = (threadIdx.x & mask) != 0;
    if ((desc ? !hi : hi) ? !me_gt : me_gt) {
        k = ok;
        i = oi;
    }
}

__device__ __forceinline__ void screen_sort32(uint32_t& k, int& i, bool desc) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int sz = 2; sz <= 32; sz <<= 1) {
        const bool dir = ((lane & sz) == 0) ? desc : !desc;
#pragma unroll
        for (int st = sz >> 1; st > 0; st >>= 1) screen_shfl_swap(k, i, st, dir);
    }
}

__device__ __forceinline__ void screen_pair_swap(uint32_t& ka, int& ia, uint32_t& kb, int& ib, bool desc) {
    const bool a_gt = (ka > kb) || (ka == kb && ia < ib);
    if (desc ? !a_gt : a_gt) {
        const uint32_t tk = ka;
        ka = kb;
        kb = tk;
        const int ti = ia;
        ia = ib;
        ib = ti;
    }
}

__device__ __forceinline__ void screen_sort64(uint32_t& k0, int& i0, uint32_t& k1, int& i1, bool desc) {
    screen_sort32(k0, i0, desc);
    screen_sort32(k1, i1, !desc);
    screen_pair_swap(k0, i0, k1, i1, desc);
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) {
        screen_shfl_swap(k0, i0, st, desc);
        screen_shfl_swap(k1, i1, st, desc);
    }
}

__device__ __forceinline__ void screen_sort128(uint32_t (&k)[4], int (&i)[4]) {
    screen_sort64(k[0], i[0], k[1], i[1], true);
    screen_sort64(k[2], i[2], k[3], i[3], false);
    screen_pair_swap(k[0], i[0], k[2], i[2], true);
    screen_pair_swap(k[1], i[1], k[3], i[3], true);
    screen_pair_swap(k[0], i[0], k[1], i[1], true);
    screen_pair_swap(k[2], i[2], k[3], i[3], true);
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) {
        screen_shfl_swap(k[0], i[0], st, true);
        screen_shfl_swap(k[1], i[1], st, true);
        screen_shfl_swap(k[2], i[2], st, true);
        screen_shfl_swap(k[3], i[3], st, true);
    }
}

// Row blockIdx.x's `hot` best blocks of bmax [M, nb] into list [M, hot], lower index first (ballot cutoff + bitonic).
__device__ __forceinline__ void screen_pick_body(const float* bmax, int* list, int nb, int hot) {
    __shared__ uint32_t sm_lo[16];
    __shared__ uint32_t sm_hi[16];
    __shared__ uint16_t sm_cnt[16][16];
    __shared__ uint32_t cand_k[128];
    __shared__ int cand_i[128];
    __shared__ uint32_t sh_meta[8];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, row = blockIdx.x;
    const float* src = bmax + (long long)row * nb;
    const uint32_t ninf_k = 0x007fffffu;
    uint32_t kv[4];
    int iv[4];
    uint32_t lmax = 0u, lmin = 0xffffffffu;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = tid + j * 512;
        iv[j] = idx;
        if (idx < nb) {
            const uint32_t k = screen_ord(src[idx]);
            kv[j] = k;
            if (k > lmax) lmax = k;
            if (k < lmin) lmin = k;
        } else {
            kv[j] = ninf_k;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmax = max(lmax, __shfl_xor(lmax, o, 32));
        lmin = min(lmin, __shfl_xor(lmin, o, 32));
    }
    if (lane == 0) {
        sm_hi[wave] = lmax;
        sm_lo[wave] = lmin;
    }
    lds_barrier();
    if (wave == 0) {
        uint32_t gmax = (lane < 16) ? sm_hi[lane] : 0u;
        uint32_t gmin = (lane < 16) ? sm_lo[lane] : 0xffffffffu;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            gmax = max(gmax, __shfl_xor(gmax, o, 32));
            gmin = min(gmin, __shfl_xor(gmin, o, 32));
        }
        if (lane == 0) {
            sh_meta[0] = gmax;
            sh_meta[1] = gmin;
        }
    }
    lds_barrier();
    uint32_t hi = sh_meta[0], lo = sh_meta[1];
    int n_gt = 0;
    for (int iter = 0; iter < 8 && hi > lo; ++iter) {
        const uint32_t step = ((hi - lo) >> 4) + 1u;
        uint8_t my_b[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            my_b[j] = (iv[j] < nb && kv[j] >= lo && kv[j] <= hi) ? static_cast<uint8_t>((hi - kv[j]) / step) : 255u;
        }
        uint32_t b_cnt[16];
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            b_cnt[b] = __popc(__ballot(my_b[0] == b)) + __popc(__ballot(my_b[1] == b)) +
                       __popc(__ballot(my_b[2] == b)) + __popc(__ballot(my_b[3] == b));
        }
        if (lane < 16) sm_cnt[wave][lane] = static_cast<uint16_t>(b_cnt[lane]);
        lds_barrier();
        if (wave == 0) {
            int tot = 0;
            if (lane < 16) {
#pragma unroll
                for (int w = 0; w < 16; ++w) tot += sm_cnt[w][lane];
            }
            int inc = tot;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                const int p = __shfl_up(inc, o, 32);
                if (lane >= o) inc += p;
            }
            const int exc = inc - tot;
            const unsigned int ge = __ballot(lane < 16 && inc >= (hot - n_gt));
            const int cut_b = ge ? __ffs(ge) - 1 : 15;
            if (lane == cut_b) {
                sh_meta[2] = static_cast<uint32_t>(cut_b);
                sh_meta[3] = static_cast<uint32_t>(n_gt + exc);
                sh_meta[4] = static_cast<uint32_t>(n_gt + inc);
            }
        }
        lds_barrier();
        const uint32_t cut_b = sh_meta[2];
        const uint32_t new_hi = hi - cut_b * step;
        const uint32_t new_lo = (hi >= (cut_b + 1u) * step) ? (hi - (cut_b + 1u) * step + 1u) : 0u;
        const uint32_t clamped_lo = (new_lo > lo) ? new_lo : lo;
        if (static_cast<int>(sh_meta[4]) <= 128) {
            lo = clamped_lo;
            break;
        }
        n_gt = static_cast<int>(sh_meta[3]);
        hi = new_hi;
        lo = clamped_lo;
    }
    const uint32_t cut_k = lo;
    const uint32_t lmask = (1u << lane) - 1u;
    uint32_t gt_mask[4], eq_mask[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        gt_mask[j] = __ballot(iv[j] < nb && kv[j] > cut_k);
        eq_mask[j] = __ballot(iv[j] < nb && kv[j] == cut_k);
    }
    if (lane == 0) sm_hi[wave] = static_cast<uint32_t>(__popc(gt_mask[0]) + __popc(gt_mask[1]) + __popc(gt_mask[2]) + __popc(gt_mask[3]));
    lds_barrier();
    if (wave == 0) {
        const int c = (lane < 16) ? static_cast<int>(sm_hi[lane]) : 0;
        int inc = c;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int p = __shfl_up(inc, o, 32);
            if (lane >= o) inc += p;
        }
        if (lane < 16) sm_lo[lane] = static_cast<uint32_t>(inc - c);
        if (lane == 15) sh_meta[5] = static_cast<uint32_t>(inc);
    }
    lds_barrier();
    const int total_gt = static_cast<int>(sh_meta[5]);
    {
        int base = static_cast<int>(sm_lo[wave]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (iv[j] < nb && kv[j] > cut_k) {
                const int pos = base + __popc(gt_mask[j] & lmask);
                cand_k[pos] = kv[j];
                cand_i[pos] = iv[j];
            }
            base += __popc(gt_mask[j]);
        }
    }
    if (lane == 0) sm_hi[wave] = static_cast<uint32_t>(__popc(eq_mask[0]) + __popc(eq_mask[1]) + __popc(eq_mask[2]) + __popc(eq_mask[3]));
    lds_barrier();
    if (wave == 0) {
        const int c = (lane < 16) ? static_cast<int>(sm_hi[lane]) : 0;
        int inc = c;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int p = __shfl_up(inc, o, 32);
            if (lane >= o) inc += p;
        }
        if (lane < 16) sm_lo[lane] = static_cast<uint32_t>(inc - c);
        if (lane == 15) sh_meta[6] = static_cast<uint32_t>(inc);
    }
    lds_barrier();
    const int total = total_gt + static_cast<int>(sh_meta[6]);
    int n_cand = total;
    if (total <= 128) {
        int base = total_gt + static_cast<int>(sm_lo[wave]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (iv[j] < nb && kv[j] == cut_k) {
                const int pos = base + __popc(eq_mask[j] & lmask);
                cand_k[pos] = kv[j];
                cand_i[pos] = iv[j];
            }
            base += __popc(eq_mask[j]);
        }
    } else {
        n_cand = hot;
        const int need_eq = hot - total_gt;
        if (cut_k == ninf_k) {
            if (tid < need_eq) {
                cand_k[total_gt + tid] = ninf_k;
                cand_i[total_gt + tid] = 0;
            }
        } else {
            int written = 0;
            for (int j = 0; j < 4 && written < need_eq; ++j) {
                if (lane == 0) sm_hi[wave] = static_cast<uint32_t>(__popc(eq_mask[j]));
                lds_barrier();
                if (wave == 0) {
                    const int c = (lane < 16) ? static_cast<int>(sm_hi[lane]) : 0;
                    int inc = c;
#pragma unroll
                    for (int o = 1; o < 16; o <<= 1) {
                        const int p = __shfl_up(inc, o, 32);
                        if (lane >= o) inc += p;
                    }
                    if (lane < 16) sm_lo[lane] = static_cast<uint32_t>(inc - c);
                    if (lane == 15) sh_meta[7] = static_cast<uint32_t>(inc);
                }
                lds_barrier();
                if (iv[j] < nb && kv[j] == cut_k) {
                    const int pos = written + static_cast<int>(sm_lo[wave]) + __popc(eq_mask[j] & lmask);
                    if (pos < need_eq) {
                        cand_k[total_gt + pos] = cut_k;
                        cand_i[total_gt + pos] = iv[j];
                    }
                }
                written += static_cast<int>(sh_meta[7]);
                lds_barrier();
            }
        }
    }
    lds_barrier();
    if (wave == 0) {
        if (n_cand <= 32 && hot <= 32) {
            uint32_t k = (lane < n_cand) ? cand_k[lane] : 0u;
            int idx = (lane < n_cand) ? cand_i[lane] : 0x7fffffff;
            screen_sort32(k, idx, true);
            if (lane < hot) list[row * hot + lane] = (idx < nb && k != ninf_k) ? idx : 0;
        } else if (n_cand <= 64) {
            uint32_t k0 = (lane < n_cand) ? cand_k[lane] : 0u;
            int i0 = (lane < n_cand) ? cand_i[lane] : 0x7fffffff;
            uint32_t k1 = (lane + 32 < n_cand) ? cand_k[lane + 32] : 0u;
            int i1 = (lane + 32 < n_cand) ? cand_i[lane + 32] : 0x7fffffff;
            screen_sort64(k0, i0, k1, i1, true);
            if (lane < hot) list[row * hot + lane] = (i0 < nb && k0 != ninf_k) ? i0 : 0;
            if (lane + 32 < hot) list[row * hot + lane + 32] = (i1 < nb && k1 != ninf_k) ? i1 : 0;
        } else {
            uint32_t k[4];
            int idx[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = lane + j * 32;
                k[j] = (p < n_cand) ? cand_k[p] : 0u;
                idx[j] = (p < n_cand) ? cand_i[p] : 0x7fffffff;
            }
            screen_sort128(k, idx);
            if (lane < hot) list[row * hot + lane] = (idx[0] < nb && k[0] != ninf_k) ? idx[0] : 0;
            if (lane + 32 < hot) list[row * hot + lane + 32] = (idx[1] < nb && k[1] != ninf_k) ? idx[1] : 0;
        }
    }
}
#endif

}  // namespace tf_exl3

// The exact head screen (head_screen.hpp + head_screen_exact.hpp): load-time pack, Stage 1 4-bit screen, pick,
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_pack(const tf_exl3::HeadScreenPackArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::screen_pack_body(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_SCREEN4_BODY(MR_) tf_exl3::screen4_body<MR_>(a);
#define TF_EXL3_REFINE2_BODY(MR_) tf_exl3::screen_refine_body<MR_>(a);
#else
#define TF_EXL3_SCREEN4_BODY(MR_) (void)a, __builtin_trap();
#define TF_EXL3_REFINE2_BODY(MR_) (void)a, __builtin_trap();
#endif
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_m1(const tf_exl3::HeadScreenArgs a) {
    TF_EXL3_SCREEN4_BODY(1)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_m4(const tf_exl3::HeadScreenArgs a) {
    TF_EXL3_SCREEN4_BODY(4)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_m8(const tf_exl3::HeadScreenArgs a) {
    TF_EXL3_SCREEN4_BODY(8)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_w12(const tf_exl3::HeadScreenArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::screen4_w12_body(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_w12_m32(const tf_exl3::HeadScreenArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::screen4_w12_m32_body(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
extern "C" __global__ void __launch_bounds__(512)
    tf_exl3_head_screen_pick(const float* __restrict__ bmax, int* __restrict__ list, int nb, int hot) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::screen_pick_body(bmax, list, nb, hot);
#else
    (void)bmax, (void)list, (void)nb, (void)hot;
    __builtin_trap();
#endif
}
extern "C" __global__ void __launch_bounds__(512) tf_exl3_head_screen_mark(const tf_exl3::HeadScreenMarkArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::screen_mark_body(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_refine_m1(const tf_exl3::HeadScreenRefineArgs a) {
    TF_EXL3_REFINE2_BODY(1)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_refine_m4(const tf_exl3::HeadScreenRefineArgs a) {
    TF_EXL3_REFINE2_BODY(4)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_refine_m8(const tf_exl3::HeadScreenRefineArgs a) {
    TF_EXL3_REFINE2_BODY(8)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_refine_m16(const tf_exl3::HeadScreenRefineArgs a) {
    TF_EXL3_REFINE2_BODY(16)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_refine_m32(const tf_exl3::HeadScreenRefineArgs a) {
    TF_EXL3_REFINE2_BODY(32)
}
extern "C" __global__ void __launch_bounds__(256)
    tf_exl3_head_screen_argmax(const void* __restrict__ y, const int* __restrict__ list0,
                               const int* __restrict__ surv_list, int y_kind, int vocab, int nb, int hot,
                               int* __restrict__ out) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::screen_argmax_body(y, list0, surv_list, y_kind, vocab, nb, hot, out);
#else
    (void)y, (void)list0, (void)surv_list, (void)y_kind, (void)vocab, (void)nb, (void)hot, (void)out;
    __builtin_trap();
#endif
}
#undef TF_EXL3_SCREEN4_BODY
#undef TF_EXL3_REFINE2_BODY
