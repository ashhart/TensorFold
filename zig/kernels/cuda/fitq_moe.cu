// FITQ routed experts: table builder, SiLU, scatter, split, and uniform-code grouped kernels (8 codes).
#include "fitq_inputs.cuh"
#include "fitq_grouped.cuh"
#include "fitq_moe_u1.cuh"
#include "fitq_moe_w3.cuh"

namespace tf_fitq {
constexpr int MOE_TABLE_THREADS = 1024;
}  // namespace tf_fitq

using tf_fitq::MoePlan;
using tf_fitq::MoeSide;

// One block: builds gate_up and down segment tables plus tok and sidx rows from router plan items.
extern "C" __global__ void __launch_bounds__(tf_fitq::MOE_TABLE_THREADS) tf_fitq_moe_table(MoePlan p, MoeSide gu, MoeSide dn) {
    const int live = min(p.counts[0], p.nitems);
    int base_gu = 0, base_dn = 0;
    for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = p.items[3 * i];
            first = p.items[3 * i + 1];
            cnt = p.items[3 * i + 2];
        }
        const bool real = i < live && e >= 0 && e < p.experts && cnt > 0;
        int tot_gu, tot_dn;
        const int u_gu = base_gu + tf_fitq::moe_scan(real ? gu.n128 / 128 : 0, &tot_gu);
        const int u_dn = base_dn + tf_fitq::moe_scan(real ? dn.n128 / 128 : 0, &tot_dn);
        base_gu += tot_gu;
        base_dn += tot_dn;
        if (i >= p.nitems) continue;
        const int n = real ? cnt : 0;
        tf_fitq::moe_seg(gu.segs[i], gu, real ? gu.w + e : nullptr, n, p.tok + first, 0, first, u_gu);
        tf_fitq::moe_seg(dn.segs[i], dn, real ? dn.w + e : nullptr, n, nullptr, first, first, u_dn);
        for (int j = 0; j < cnt; ++j) {
            p.tok[first + j] = real ? p.members[first + j] / p.slots : 0;
            p.sidx[first + j] = real ? e : 0;
        }
    }
}

// bf16(silu(gate) * up) of sorted pair rows: gate = h[r][0, I), up = h[r][I, 2I).
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_act(const __nv_bfloat16* H, int ldh, int I, __nv_bfloat16* OUT, int ldo) {
    const __nv_bfloat16* g = H + size_t(blockIdx.x) * ldh;
    __nv_bfloat16* o = OUT + size_t(blockIdx.x) * ldo;
    for (int c = threadIdx.x * 4; c < I; c += blockDim.x * 4) *reinterpret_cast<uint2*>(o + c) = tf_q35::mlp_act4(g, g + I, c);
}

// Sorted pair bf16 row widened into its pair's fp32 row: y[members[r]] = h[r]; skipped experts untouched.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_out(const uint16_t* H, int ldh, int D, const int* members, const int* picks,
                                                                  int experts, float* Y, int ldy) {
    const int p = members[blockIdx.x];
    const int e = picks[p];
    if (e < 0 || e >= experts) return;
    const uint16_t* h = H + size_t(blockIdx.x) * ldh;
    float* y = Y + size_t(p) * ldy;
    for (int c = threadIdx.x * 4; c < D; c += blockDim.x * 4) {
        const uint2 v = *reinterpret_cast<const uint2*>(h + c);
        *reinterpret_cast<float4*>(y + c) = make_float4(tf_fitq::bf2f_bits(uint16_t(v.x)), tf_fitq::bf2f_bits(uint16_t(v.x >> 16)),
                                                        tf_fitq::bf2f_bits(uint16_t(v.y)), tf_fitq::bf2f_bits(uint16_t(v.y >> 16)));
    }
}

// Mixed-code layer plan split by per-side expert code group (up to MIX_MAX groups per side).
extern "C" __global__ void __launch_bounds__(1024) tf_fitq_moe_split(MoePlan p, const uint8_t* gu_of, int ngu, const uint8_t* dn_of,
                                                                     int ndn, int* out_items, int* out_counts, int stride) {
    const int live = min(p.counts[0], p.nitems);
    for (int sd = 0; sd < 2; ++sd) {
        const uint8_t* of = sd ? dn_of : gu_of;
        const int ng = sd ? ndn : ngu;
        for (int g = 0; g < ng; ++g) {
            int* oi = out_items + size_t(sd * MIX_MAX + g) * stride * 3;
            int base = 0;
            for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
                const int i = i0 + threadIdx.x;
                int e = -1, first = 0, cnt = 0;
                if (i < live) {
                    e = p.items[3 * i];
                    first = p.items[3 * i + 1];
                    cnt = p.items[3 * i + 2];
                }
                const bool take = i < live && e >= 0 && e < p.experts && cnt > 0 && of[e] == g;
                int tot;
                const int before = base + tf_fitq::moe_scan(take ? 1 : 0, &tot);
                base += tot;
                if (take) {
                    oi[3 * before] = e;
                    oi[3 * before + 1] = first;
                    oi[3 * before + 2] = cnt;
                }
            }
            if (threadIdx.x == 0) {
                out_counts[2 * (sd * MIX_MAX + g)] = base;
                out_counts[2 * (sd * MIX_MAX + g) + 1] = 0;
            }
        }
    }
}

#define TF_FITQ_GX_LB __launch_bounds__(32 * tf_fitq::GX_WARPS)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define TF_FITQ_GX_LB_NIB __launch_bounds__(32 * tf_fitq::GX_WARPS)
#else
#define TF_FITQ_GX_LB_NIB __launch_bounds__(32 * tf_fitq::GX_WARPS, tf_fitq::GX_NIB_CTAS)
#endif

#define TF_FITQ_MOE_GX_P(NAME, DEC, LB, PIPE)                                                                          \
    extern "C" __global__ void LB tf_fitq_moe_gu_##NAME(MoePlan p, MoeSide gu) {                                       \
        tf_fitq::gx_body<tf_fitq::DEC, false, 0, false, tf_fitq::GX_WARPS, tf_fitq::GF_ROWS, PIPE>(p, gu, nullptr, 0); \
    }                                                                                                                  \
    extern "C" __global__ void LB tf_fitq_moe_dn_##NAME(MoePlan p, MoeSide dn, float* y, int ldy) {                    \
        tf_fitq::gx_body<tf_fitq::DEC, true, 0, false, tf_fitq::GX_WARPS, tf_fitq::GF_ROWS, PIPE>(p, dn, y, ldy);      \
    }                                                                                                                  \
    extern "C" __global__ void TF_FITQ_GX_LB tf_fitq_moe_gu_##NAME##_f512(MoePlan p, MoeSide gu, tf_fitq::GxFeed f) {  \
        tf_fitq::gx_body<tf_fitq::DEC, false, 512, false>(p, gu, nullptr, 0, f);                                       \
    }                                                                                                                  \
    extern "C" __global__ void TF_FITQ_GX_LB tf_fitq_moe_dn_##NAME##_f128(MoePlan p, MoeSide dn, float* y, int ldy,    \
                                                                          tf_fitq::GxFeed f) {                         \
        tf_fitq::gx_body<tf_fitq::DEC, true, 128, false>(p, dn, y, ldy, f);                                            \
    }
#define TF_FITQ_MOE_GX(NAME, DEC, LB) TF_FITQ_MOE_GX_P(NAME, DEC, LB, false)
TF_FITQ_MOE_GX(t2, SyAv4f4, TF_FITQ_GX_LB)
TF_FITQ_MOE_GX(t2p5, SyAvT2p5, TF_FITQ_GX_LB)
TF_FITQ_MOE_GX(t3, SyAvT3, TF_FITQ_GX_LB)
TF_FITQ_MOE_GX(t3p5, Fq10T3p5Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GX(t4, Fq10T4Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GX(t5, Fq10T5Gx, TF_FITQ_GX_LB)
TF_FITQ_MOE_GX(t6, Fq10T6Gx, TF_FITQ_GX_LB)
TF_FITQ_MOE_GX(plain8, T8, TF_FITQ_GX_LB)
TF_FITQ_MOE_GX(fq2, Fq20Fq2Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GX(fq2p5, Fq20Fq2p5Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GX(fq3, Fq20Fq3Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GX(fq6, Fq20Fq6Gx, TF_FITQ_GX_LB)
TF_FITQ_MOE_GX(fq5p5, Fq20Fq5p5Gx, TF_FITQ_GX_LB)

#define TF_FITQ_MOE_GXV_P(NAME, DEC, LB, PIPE)                                                                         \
    extern "C" __global__ void LB tf_fitq_moe_guv_##NAME(MoePlan p, MoeSide gu) {                                      \
        tf_fitq::gx_vbody<tf_fitq::DEC, false, tf_fitq::GX_WARPS, PIPE>(p, gu, nullptr, 0);                            \
    }                                                                                                                  \
    extern "C" __global__ void LB tf_fitq_moe_dnv_##NAME(MoePlan p, MoeSide dn, float* y, int ldy) {                   \
        tf_fitq::gx_vbody<tf_fitq::DEC, true, tf_fitq::GX_WARPS, PIPE>(p, dn, y, ldy);                                 \
    }
#define TF_FITQ_MOE_GXV(NAME, DEC, LB) TF_FITQ_MOE_GXV_P(NAME, DEC, LB, false)
TF_FITQ_MOE_GXV(t2, SyAv4f4, TF_FITQ_GX_LB)
TF_FITQ_MOE_GXV(t2p5, SyAvT2p5, TF_FITQ_GX_LB)
TF_FITQ_MOE_GXV(t3, SyAvT3, TF_FITQ_GX_LB)
TF_FITQ_MOE_GXV(t3p5, Fq10T3p5Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GXV(t4, Fq10T4Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GXV_P(t5, Fq10T5Gx, __launch_bounds__(32 * tf_fitq::GX_WARPS, 2), true)
TF_FITQ_MOE_GXV_P(t6, Fq10T6Gx, __launch_bounds__(32 * tf_fitq::GX_WARPS, 2), true)
TF_FITQ_MOE_GXV(plain8, T8, TF_FITQ_GX_LB)
TF_FITQ_MOE_GXV(fq2, Fq20Fq2Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GXV(fq2p5, Fq20Fq2p5Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GXV(fq3, Fq20Fq3Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GXV_P(fq6, Fq20Fq6Gx, __launch_bounds__(32 * tf_fitq::GX_WARPS, 2), true)
TF_FITQ_MOE_GXV_P(fq5p5, Fq20Fq5p5Gx, __launch_bounds__(32 * tf_fitq::GX_WARPS, 2), true)

// Plain8 verify instances with two k-tiles in flight per warp.
extern "C" __global__ void TF_FITQ_GX_LB tf_fitq_moe_guvp_plain8(MoePlan p, MoeSide gu) {
    tf_fitq::gx_vbody<tf_fitq::T8, false, tf_fitq::GX_WARPS, true>(p, gu, nullptr, 0);
}
extern "C" __global__ void TF_FITQ_GX_LB tf_fitq_moe_dnvp_plain8(MoePlan p, MoeSide dn, float* y, int ldy) {
    tf_fitq::gx_vbody<tf_fitq::T8, true, tf_fitq::GX_WARPS, true>(p, dn, y, ldy);
}

// 8-warp 1-row fed gate_up for split-trellis codes (t3p5..t6) and 8-warp unfed gate_up for t3.
#define TF_FITQ_MOE_GX8(NAME, DEC)                                                                                     \
    extern "C" __global__ void __launch_bounds__(32 * tf_fitq::GX_WIDE_WARPS)                                          \
        tf_fitq_moe_gu8_##NAME##_f512(MoePlan p, MoeSide gu, tf_fitq::GxFeed f) {                                      \
        tf_fitq::gx_body<tf_fitq::DEC, false, 512, false, tf_fitq::GX_WIDE_WARPS, 1>(p, gu, nullptr, 0, f);            \
    }
TF_FITQ_MOE_GX8(t3p5, Fq10T3p5Gx)
TF_FITQ_MOE_GX8(t4, Fq10T4Gx)
TF_FITQ_MOE_GX8(t5, Fq10T5Gx)
TF_FITQ_MOE_GX8(t6, Fq10T6Gx)
TF_FITQ_MOE_GX8(fq2, Fq20Fq2Gx)
TF_FITQ_MOE_GX8(fq2p5, Fq20Fq2p5Gx)
TF_FITQ_MOE_GX8(fq3, Fq20Fq3Gx)
TF_FITQ_MOE_GX8(fq6, Fq20Fq6Gx)
TF_FITQ_MOE_GX8(fq5p5, Fq20Fq5p5Gx)

extern "C" __global__ void __launch_bounds__(32 * tf_fitq::GX_WIDE_WARPS, 2) tf_fitq_moe_gu8_t3(MoePlan p, MoeSide gu) {
    tf_fitq::gx_body<tf_fitq::SyAvT3, false, 0, false, tf_fitq::GX_WIDE_WARPS>(p, gu, nullptr, 0);
}

// Parallel multi-CTA uniform-code prefill table builder (grid=18, block=256): tok/sidx and gu/dn segs.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_pre_table_uni(MoePlan p, MoeSide gu, MoeSide dn, int* live_out) {
    using namespace tf_fitq;
    const int live = min(p.counts[0], p.nitems);
    const int b = blockIdx.x;
    if (b < 16) {
        const int wid = b * (blockDim.x >> 5) + (threadIdx.x >> 5);
        const int nwarps = 16 * (blockDim.x >> 5);
        const int lane = threadIdx.x & 31;
        for (int i = wid; i < live; i += nwarps) {
            const int e = p.items[3 * i], first = p.items[3 * i + 1], cnt = p.items[3 * i + 2];
            const bool real = e >= 0 && e < p.experts && cnt > 0;
            for (int j = lane; j < cnt; j += 32) {
                p.tok[first + j] = real ? p.members[first + j] / p.slots : 0;
                p.sidx[first + j] = real ? e : 0;
            }
        }
        return;
    }
    const bool is_dn = (b == 17);
    const MoeSide& sd = is_dn ? dn : gu;
    const int per_u = sd.n128 / 128;
    int base = 0;
    for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = p.items[3 * i];
            first = p.items[3 * i + 1];
            cnt = p.items[3 * i + 2];
        }
        const bool take = i < live && e >= 0 && e < p.experts && cnt > 0;
        int tot;
        const int before = base + moe_scan(take ? 1 : 0, &tot);
        base += tot;
        if (take) {
            moe_seg(sd.segs[before], sd, sd.w + e, cnt, is_dn ? nullptr : (p.tok + first), is_dn ? first : 0, first, before * per_u);
        }
    }
    if (threadIdx.x == 0) live_out[is_dn ? 1 : 0] = base;
}


#include "fitq_moe_u1_fused.cuh"
#include "fitq_moe_t16.cuh"
#include "fitq_moe_fast.cuh"
