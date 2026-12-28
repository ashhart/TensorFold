// Direct-from-sW FITQ prefill kernel entrypoints (dense and MoE).
#pragma once
#include "fitq_dense_w3.cuh"
#include "fitq_moe_w3.cuh"
#include "fitq_pre_w3_8w.cuh"
#include "fitq_pre_w3_4w.cuh"


// ===== Dense Prefill: Upgraded 8w 2x4 (1-pass st_cs4 BF16 epilogue + L2 CTA swizzle, 48 KiB, occ=2) =====
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre1c_w3(
    const tf_fitq::Seg* segs, int nseg, int rows, const uint4* tab, int nch2) {
    tf_fitq::gpre_dense_w3_2x4_body<tf_fitq::V_FULL, false>(segs, nseg, rows, tab, nch2);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre1c_w3_sums(
    const tf_fitq::Seg* segs, int nseg, int rows, const uint4* tab, int nch2) {
    tf_fitq::gpre_dense_w3_2x4_body<tf_fitq::V_ACC, false>(segs, nseg, rows, tab, nch2);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_plain8_direct_w3(
    const tf_fitq::Seg* segs, int nseg, int rows) {
    tf_fitq::gpre_dense_w3_2x4_body<tf_fitq::V_FULL, true>(segs, nseg, rows, nullptr, 0);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_plain8_direct_w3_sums(
    const tf_fitq::Seg* segs, int nseg, int rows) {
    tf_fitq::gpre_dense_w3_2x4_body<tf_fitq::V_ACC, true>(segs, nseg, rows, nullptr, 0);
}

// ===== Dense Narrow-N / Large-K Split-K (non-atomic int4 slices, 48 KiB, occ=2) =====
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre1c_sk_w3(
    const tf_fitq::Seg* segs, int nseg, int rows, const uint4* tab, int nch2,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_splitk_2x4_body<false>(segs, nseg, rows, tab, nch2, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_plain8_sk_w3(
    const tf_fitq::Seg* segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_splitk_2x4_body<true>(segs, nseg, rows, nullptr, 0, nsplits, sk_buf, sk_cnt);
}

// ===== MoE Prefill: 4-warp 4x1 direct-from-sW (30.75 KiB t2..t6 / 36.75 KiB all8, occ=4 sm_80 / occ=3 sm_86) =====
#define TF_W3_PRE4_CASE(ID, DEC, SC, WMAX) \
    case ID: tf_fitq::gpre4_w3_seg<tf_fitq::DEC, SC, WMAX>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;

#define TF_W3_PRE4_SW_L3(SC) \
    TF_W3_PRE4_CASE(0, SyAv4f4,  SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(1, SyAvT2p5, SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(2, SyAvT3,   SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(3, Fq10T3p5, SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(4, Fq10T4,   SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(5, Fq10T5,   SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(8, Fq20Fq2,  SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(9, Fq20Fq2p5, SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(10, Fq20Fq3, SC, tf_fitq::Pre4W3::W_MAX_T6)

#define TF_W3_PRE4_SW_T6(SC) \
    TF_W3_PRE4_SW_L3(SC) \
    TF_W3_PRE4_CASE(6, Fq10T6,   SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(11, Fq20Fq6, SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(12, Fq20Fq5p5, SC, tf_fitq::Pre4W3::W_MAX_T6)

#define TF_W3_PRE4_SW_ALL(SC) \
    TF_W3_PRE4_CASE(0, SyAv4f4,  SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(1, SyAvT2p5, SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(2, SyAvT3,   SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(3, Fq10T3p5, SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(4, Fq10T4,   SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(5, Fq10T5,   SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(6, Fq10T6,   SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(7, T8,       SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(8, Fq20Fq2,  SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(9, Fq20Fq2p5, SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(10, Fq20Fq3, SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(11, Fq20Fq6, SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(12, Fq20Fq5p5, SC, tf_fitq::Pre4W3::W_MAX_ALL)

#define TF_W3_PRE4_KERN(NAME, MB, SW) \
    extern "C" __global__ void __launch_bounds__(128, MB) NAME##_rf( \
        const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si = int(blockIdx.x) / per_u; \
        if (si >= nseg) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int nth = min(tf_fitq::Pre4W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        float* y_f32 = nullptr; int ldy = 0; const int* members = nullptr; const uint16_t* hdn_base = nullptr; \
        switch (codes[si]) { SW(false) default: break; } \
    } \
    extern "C" __global__ void __launch_bounds__(128, MB) NAME##_out( \
        const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u, \
        float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si = int(blockIdx.x) / per_u; \
        if (si >= nseg) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int nth = min(tf_fitq::Pre4W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        switch (codes[si]) { SW(true) default: break; } \
    }

TF_W3_PRE4_KERN(tf_fitq_pre4_mix_l3_w3, 4, TF_W3_PRE4_SW_L3)
TF_W3_PRE4_KERN(tf_fitq_pre4_mix_t6_w3, 4, TF_W3_PRE4_SW_T6)
TF_W3_PRE4_KERN(tf_fitq_pre4_mix_w3,    4, TF_W3_PRE4_SW_ALL)

// ===== MoE Prefill: 8-warp 4x2 balanced tok_split direct-from-sW (43.5 KiB t2..t6 / 49.5 KiB all8, occ=2) =====
#define TF_W3_PRE8_CASE(ID, DEC, SC, WMAX) \
    case ID: tf_fitq::gpre8_w3_seg<tf_fitq::DEC, SC, WMAX>(sp, blk, nth, y_f32, ldy, members, hdn_base); break;

#define TF_W3_PRE8_SW_T6(SC) \
    TF_W3_PRE8_CASE(0, SyAv4f4,  SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(1, SyAvT2p5, SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(2, SyAvT3,   SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(3, Fq10T3p5, SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(4, Fq10T4,   SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(5, Fq10T5,   SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(6, Fq10T6,   SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(8, Fq20Fq2,  SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(9, Fq20Fq2p5, SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(10, Fq20Fq3, SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(11, Fq20Fq6, SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(12, Fq20Fq5p5, SC, tf_fitq::Pre8W3::W_MAX_T6)

#define TF_W3_PRE8_SW_ALL(SC) \
    TF_W3_PRE8_CASE(0, SyAv4f4,  SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(1, SyAvT2p5, SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(2, SyAvT3,   SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(3, Fq10T3p5, SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(4, Fq10T4,   SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(5, Fq10T5,   SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(6, Fq10T6,   SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(7, T8,       SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(8, Fq20Fq2,  SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(9, Fq20Fq2p5, SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(10, Fq20Fq3, SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(11, Fq20Fq6, SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(12, Fq20Fq5p5, SC, tf_fitq::Pre8W3::W_MAX_ALL)

#define TF_W3_PRE8_KERN(NAME, SW) \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME##_rf( \
        const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, const int* off_p, int per_u) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si_l = int(blockIdx.x) / per_u; \
        if (si_l >= nseg) return; \
        const int si = (off_p ? *off_p : 0) + si_l; \
        const tf_fitq::Seg* sp = segs + si; \
        const int blk = int(blockIdx.x) - si_l * per_u, nth = min(tf_fitq::Pre8W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        float* y_f32 = nullptr; int ldy = 0; const int* members = nullptr; const uint16_t* hdn_base = nullptr; \
        switch (codes[si]) { SW(false) default: break; } \
    } \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME##_out( \
        const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, const int* off_p, int per_u, \
        float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si_l = int(blockIdx.x) / per_u; \
        if (si_l >= nseg) return; \
        const int si = (off_p ? *off_p : 0) + si_l; \
        const tf_fitq::Seg* sp = segs + si; \
        const int blk = int(blockIdx.x) - si_l * per_u, nth = min(tf_fitq::Pre8W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        switch (codes[si]) { SW(true) default: break; } \
    }

TF_W3_PRE8_KERN(tf_fitq_pre8_mix_t6_w3, TF_W3_PRE8_SW_T6)
TF_W3_PRE8_KERN(tf_fitq_pre8_mix_w3,    TF_W3_PRE8_SW_ALL)


#define TF_W3_DENSE_DIRECT(NAME, DEC) \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_w3_direct_##NAME( \
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gpre_dense_w3_direct_body<tf_fitq::DEC, tf_fitq::V_FULL>(segs, nseg, rows); \
    } \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_w3_direct_##NAME##_sums( \
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gpre_dense_w3_direct_body<tf_fitq::DEC, tf_fitq::V_ACC>(segs, nseg, rows); \
    } \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_w3_sk_##NAME( \
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows, \
        int nsplits, int* sk_buf, unsigned* sk_cnt) { \
        tf_fitq::gpre_dense_w3_direct_sk_body<tf_fitq::DEC>(segs, nseg, rows, nsplits, sk_buf, sk_cnt); \
    }

TF_W3_DENSE_DIRECT(t2, SyAv4f4)
TF_W3_DENSE_DIRECT(t2p5, SyAvT2p5)
TF_W3_DENSE_DIRECT(t3, SyAvT3)
TF_W3_DENSE_DIRECT(t3p5, Fq10T3p5)
TF_W3_DENSE_DIRECT(t4, Fq10T4)
TF_W3_DENSE_DIRECT(t5, Fq10T5)
TF_W3_DENSE_DIRECT(t6, Fq10T6)
TF_W3_DENSE_DIRECT(plain8, T8)
TF_W3_DENSE_DIRECT(fq2, Fq20Fq2)
TF_W3_DENSE_DIRECT(fq2p5, Fq20Fq2p5)
TF_W3_DENSE_DIRECT(fq3, Fq20Fq3)
TF_W3_DENSE_DIRECT(fq6, Fq20Fq6)
TF_W3_DENSE_DIRECT(fq5p5, Fq20Fq5p5)

// ===== Uniform-code MoE Prefill: 4-warp 4x1 direct-from-sW (30.5 KiB t2..t6 / 36.5 KiB all8, fused scatter) =====
#define TF_W3_PRE4_UNI_KERN(NAME, MB, SW) \
    extern "C" __global__ void __launch_bounds__(128, MB) NAME##_rf( \
        const tf_fitq::Seg* segs, int code_id, const int* live, int per_u) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si = int(blockIdx.x) / per_u; \
        if (si >= nseg) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int nth = min(tf_fitq::Pre4W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        float* y_f32 = nullptr; int ldy = 0; const int* members = nullptr; const uint16_t* hdn_base = nullptr; \
        switch (code_id) { SW(false) default: break; } \
    } \
    extern "C" __global__ void __launch_bounds__(128, MB) NAME##_out( \
        const tf_fitq::Seg* segs, int code_id, const int* live, int per_u, \
        float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si = int(blockIdx.x) / per_u; \
        if (si >= nseg) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int nth = min(tf_fitq::Pre4W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        switch (code_id) { SW(true) default: break; } \
    }

TF_W3_PRE4_UNI_KERN(tf_fitq_pre4_uni_t6_w3, 4, TF_W3_PRE4_SW_T6)
TF_W3_PRE4_UNI_KERN(tf_fitq_pre4_uni_w3,    4, TF_W3_PRE4_SW_ALL)


#define TF_W3_DENSE_4W64(NAME, DEC) \
    extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w64_##NAME( \
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows, \
        int nsplits, int* sk_buf, unsigned* sk_cnt) { \
        tf_fitq::gpre_dense_w3_4w64_body<tf_fitq::DEC>(segs, nseg, rows, nsplits, sk_buf, sk_cnt); \
    }

TF_W3_DENSE_4W64(t2, SyAv4f4)
TF_W3_DENSE_4W64(t2p5, SyAvT2p5)
TF_W3_DENSE_4W64(t3, SyAvT3)
TF_W3_DENSE_4W64(t3p5, Fq10T3p5)
TF_W3_DENSE_4W64(t4, Fq10T4)
TF_W3_DENSE_4W64(t5, Fq10T5)
TF_W3_DENSE_4W64(t6, Fq10T6)
TF_W3_DENSE_4W64(plain8, T8)
TF_W3_DENSE_4W64(fq2, Fq20Fq2)
TF_W3_DENSE_4W64(fq2p5, Fq20Fq2p5)
TF_W3_DENSE_4W64(fq3, Fq20Fq3)
TF_W3_DENSE_4W64(fq6, Fq20Fq6)
TF_W3_DENSE_4W64(fq5p5, Fq20Fq5p5)

extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w16_t5(
    const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_4w_dyn_body<tf_fitq::Fq10T5, 2>(segs, nseg, rows, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w16_t6(
    const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_4w_dyn_body<tf_fitq::Fq10T6, 2>(segs, nseg, rows, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w16_fq6(
    const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_4w_dyn_body<tf_fitq::Fq20Fq6, 2>(segs, nseg, rows, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w32_t5(
    const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_4w_dyn_body<tf_fitq::Fq10T5, 4>(segs, nseg, rows, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w32_t6(
    const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_4w_dyn_body<tf_fitq::Fq10T6, 4>(segs, nseg, rows, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w32_fq6(
    const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_4w_dyn_body<tf_fitq::Fq20Fq6, 4>(segs, nseg, rows, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w32_plain8(
    const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_4w_dyn_body<tf_fitq::T8, 4>(segs, nseg, rows, nsplits, sk_buf, sk_cnt);
}
