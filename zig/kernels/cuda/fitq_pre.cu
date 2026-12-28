// FITQ prompt-path instances (fitq_gpre.cuh): pre, predec1w, pre1, pre2, pre4, pre8, pre2_mix, and direct-sW tiles.
#include "fitq_rf_pre.cuh"

#define TF_FITQ_PRE(NAME, DEC, MB4)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_pre_##NAME(const tf_fitq::Seg* segs, int nseg, int rows) { \
        tf_fitq::gpre_body<tf_fitq::DEC, tf_fitq::V_FULL>(segs, nseg, rows);                                           \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_pre_##NAME##_sums(const tf_fitq::Seg* segs, int nseg, int rows) { \
        tf_fitq::gpre_body<tf_fitq::DEC, tf_fitq::V_ACC>(segs, nseg, rows);                                            \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128) tf_fitq_predec1w_##NAME(const tf_fitq::Seg* segs, int nseg, uint4* tab, int nch2) { \
        tf_fitq::predec_1w_body<tf_fitq::DEC>(segs, nseg, tab, nch2);                                                  \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_pre1_##NAME(const tf_fitq::Seg* segs, int nseg, int rows, const uint4* tab, int nch2) { \
        tf_fitq::gpre_once_body<tf_fitq::DEC, tf_fitq::V_FULL>(segs, nseg, rows, tab, nch2);                          \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_pre1_##NAME##_sums(const tf_fitq::Seg* segs, int nseg, int rows, const uint4* tab, int nch2) { \
        tf_fitq::gpre_once_body<tf_fitq::DEC, tf_fitq::V_ACC>(segs, nseg, rows, tab, nch2);                           \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_pre2_##NAME(const tf_fitq::Seg* segs, int nseg) {   \
        tf_fitq::gpre_item_body<tf_fitq::DEC>(segs, nseg);                                                             \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, MB4) tf_fitq_pre4_##NAME(const tf_fitq::Seg* segs, int nseg) {  \
        tf_fitq::gpre_body<tf_fitq::DEC, tf_fitq::V_FULL, 4, true>(segs, nseg, 0);                                     \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_pre8_##NAME(const tf_fitq::Seg* segs, int nseg, int rows) { \
        tf_fitq::gpre8_body<tf_fitq::DEC, tf_fitq::V_FULL>(segs, nseg, rows);                                          \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_pre8_##NAME##_sums(const tf_fitq::Seg* segs, int nseg, int rows) { \
        tf_fitq::gpre8_body<tf_fitq::DEC, tf_fitq::V_ACC>(segs, nseg, rows);                                           \
    }

TF_FITQ_PRE(t2, SyAv4f4, 3)
TF_FITQ_PRE(t2p5, SyAvT2p5, 3)
TF_FITQ_PRE(t3, SyAvT3, 3)
TF_FITQ_PRE(t3p5, Fq10T3p5, 3)
TF_FITQ_PRE(t4, Fq10T4, 3)
TF_FITQ_PRE(t5, Fq10T5, 3)
TF_FITQ_PRE(t6, Fq10T6, 2)
TF_FITQ_PRE(plain8, T8, 2)
TF_FITQ_PRE(fq2, Fq20Fq2, 3)
TF_FITQ_PRE(fq2p5, Fq20Fq2p5, 3)
TF_FITQ_PRE(fq3, Fq20Fq3, 3)
TF_FITQ_PRE(fq6, Fq20Fq6, 2)
TF_FITQ_PRE(fq5p5, Fq20Fq5p5, 2)

#define TF_FITQ_PRE2_CASE(ID, DEC) case ID: tf_fitq::gpre_item_seg<tf_fitq::DEC>(s, blk, nth); break;

// Unified mixed-code 256-row item MoE prefill (161 KiB SMEM, sm_80+).
extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_pre2_mix(const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u) {
    if (per_u <= 0) return;
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const tf_fitq::Seg s = segs[si];
    const int blk = int(blockIdx.x) - si * per_u, nth = min(tf_fitq::PreItem::TT, s.ntok);
    if (nth <= 0) return;
    switch (codes[si]) {
        TF_FITQ_PRE2_CASE(0, SyAv4f4)
        TF_FITQ_PRE2_CASE(1, SyAvT2p5)
        TF_FITQ_PRE2_CASE(2, SyAvT3)
        TF_FITQ_PRE2_CASE(3, Fq10T3p5)
        TF_FITQ_PRE2_CASE(4, Fq10T4)
        TF_FITQ_PRE2_CASE(5, Fq10T5)
        TF_FITQ_PRE2_CASE(6, Fq10T6)
        TF_FITQ_PRE2_CASE(7, T8)
        TF_FITQ_PRE2_CASE(8, Fq20Fq2)
        TF_FITQ_PRE2_CASE(9, Fq20Fq2p5)
        TF_FITQ_PRE2_CASE(10, Fq20Fq3)
        TF_FITQ_PRE2_CASE(11, Fq20Fq6)
        TF_FITQ_PRE2_CASE(12, Fq20Fq5p5)
        default: break;
    }
}

#include "fitq_pre_w3_wire.cuh"
