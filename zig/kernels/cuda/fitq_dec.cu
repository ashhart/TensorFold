// FITQ decode instances (t2, t2p5, t3, t3p5, t4, t5, t6, plain8): 1..128 rows, u4v, table, narrow, 8p, 16k.
#include "fitq_rot.cuh"
#include "fitq_narrow.cuh"
#include "fitq_dec64.cuh"
#include "fitq_sk.cuh"
#include "fitq_t8_u1.cuh"

#define TF_FITQ_DEC(NAME, DEC, NTX, MB)                                                                                \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_##NAME##_##NTX(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_FULL, NTX, 4, 1, NTX == 2 && MB == 4>(segs, nseg, rows);          \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_##NAME##_##NTX##_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_ACC, NTX, 4, 1, NTX == 2 && MB == 4>(segs, nseg, rows);           \
    }

TF_FITQ_DEC(t2, SyAv4f4, 1, 4) TF_FITQ_DEC(t2, SyAv4f4, 2, 4)
TF_FITQ_DEC(t2p5, SyAvT2p5, 1, 4) TF_FITQ_DEC(t2p5, SyAvT2p5, 2, 4)
TF_FITQ_DEC(t3, SyAvT3, 1, 4) TF_FITQ_DEC(t3, SyAvT3, 2, 3)
TF_FITQ_DEC(t3p5, Fq10T3p5, 1, 2) TF_FITQ_DEC(t3p5, Fq10T3p5, 2, 2)
TF_FITQ_DEC(t4, Fq10T4, 1, 2) TF_FITQ_DEC(t4, Fq10T4, 2, 2)
TF_FITQ_DEC(t5, Fq10T5, 1, 2) TF_FITQ_DEC(t5, Fq10T5, 2, 2)
TF_FITQ_DEC(t6, Fq10T6, 1, 2) TF_FITQ_DEC(t6, Fq10T6, 2, 2)
TF_FITQ_DEC(plain8, T8, 1, 2) TF_FITQ_DEC(plain8, T8, 2, 2)
TF_FITQ_DEC(fq2, Fq20Fq2, 1, 2) TF_FITQ_DEC(fq2, Fq20Fq2, 2, 2)
TF_FITQ_DEC(fq2p5, Fq20Fq2p5, 1, 2) TF_FITQ_DEC(fq2p5, Fq20Fq2p5, 2, 2)
TF_FITQ_DEC(fq3, Fq20Fq3, 1, 2) TF_FITQ_DEC(fq3, Fq20Fq3, 2, 2)
TF_FITQ_DEC(fq6, Fq20Fq6, 1, 2) TF_FITQ_DEC(fq6, Fq20Fq6, 2, 2)
TF_FITQ_DEC(fq5p5, Fq20Fq5p5, 1, 2) TF_FITQ_DEC(fq5p5, Fq20Fq5p5, 2, 2)

// Split-trellis 8-bit 2-stage PIPE1 instances (_p_1, _p_2).
TF_FITQ_DEC(t3p5_p, Fq10T3p5P, 1, 2) TF_FITQ_DEC(t3p5_p, Fq10T3p5P, 2, 2)
TF_FITQ_DEC(t4_p, Fq10T4P, 1, 2) TF_FITQ_DEC(t4_p, Fq10T4P, 2, 2)
TF_FITQ_DEC(t5_p, Fq10T5P, 1, 2) TF_FITQ_DEC(t5_p, Fq10T5P, 2, 2)
TF_FITQ_DEC(t6_p, Fq10T6P, 1, 2) TF_FITQ_DEC(t6_p, Fq10T6P, 2, 2)
TF_FITQ_DEC(fq2_p, Fq20Fq2P, 1, 2) TF_FITQ_DEC(fq2_p, Fq20Fq2P, 2, 2)
TF_FITQ_DEC(fq2p5_p, Fq20Fq2p5P, 1, 2) TF_FITQ_DEC(fq2p5_p, Fq20Fq2p5P, 2, 2)
TF_FITQ_DEC(fq3_p, Fq20Fq3P, 1, 2) TF_FITQ_DEC(fq3_p, Fq20Fq3P, 2, 2)
TF_FITQ_DEC(fq6_p, Fq20Fq6P, 1, 2) TF_FITQ_DEC(fq6_p, Fq20Fq6P, 2, 2)
TF_FITQ_DEC(fq5p5_p, Fq20Fq5p5P, 1, 2) TF_FITQ_DEC(fq5p5_p, Fq20Fq5p5P, 2, 2)

// High-occupancy (MB=3, zero spills) instances for 5..8 rows (t3p5/t4/t5) and 9..16 rows (plain8).
TF_FITQ_DEC(t3p5_p3, Fq10T3p5P, 1, 3)
TF_FITQ_DEC(t4_p3, Fq10T4P, 1, 3)
TF_FITQ_DEC(t5_p3, Fq10T5P, 1, 3)
TF_FITQ_DEC(plain8_p3, T8, 2, 3)

// Half-tile pipelined plain8 decode (zero extra regs, MB=3 for 1..8 rows).
TF_FITQ_DEC(plain8_hp, T8Pipe, 1, 3)

// Split-trellis zero-sum u4v instances: _4v (1..4 rows for t3p5..t6) and _8v (5..8 rows for t3p5/t4).
#define TF_FITQ_DEC_U4V(NAME, DEC, MB)                                                                                 \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_##NAME(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows, const __grid_constant__ tf_fitq::VsTab vs) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_FULL, 1, 4>(segs, nseg, rows, vs);                                \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_##NAME##_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows, const __grid_constant__ tf_fitq::VsTab vs) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_ACC, 1, 4>(segs, nseg, rows, vs);                                 \
    }
TF_FITQ_DEC_U4V(t3p5_4v, Fq10T3p5U4v, 2)
TF_FITQ_DEC_U4V(t3p5_8v, Fq10T3p5U8v, 3)
TF_FITQ_DEC_U4V(t4_4v, Fq10T4U4v, 2)
TF_FITQ_DEC_U4V(t4_8v, Fq10T4U8v, 2)
TF_FITQ_DEC_U4V(t5_4v, Fq10T5U4v, 2)
TF_FITQ_DEC_U4V(t6_4v, Fq10T6U4v, 2)
TF_FITQ_DEC_U4V(fq2_4v, Fq20Fq2U4v, 2)
TF_FITQ_DEC_U4V(fq2p5_4v, Fq20Fq2p5U4v, 2)
TF_FITQ_DEC_U4V(fq3_4v, Fq20Fq3U4v, 2)
TF_FITQ_DEC_U4V(fq6_4v, Fq20Fq6U4v, 2)
TF_FITQ_DEC_U4V(fq5p5_4v, Fq20Fq5p5U4v, 2)

// 17..32 rows (4 n8 tiles, opt-in shared memory).
TF_FITQ_DEC(t2, SyAv4f4, 4, 1) TF_FITQ_DEC(t2p5, SyAvT2p5, 4, 1) TF_FITQ_DEC(t3, SyAvT3, 4, 1)
TF_FITQ_DEC(t3p5, Fq10T3p5, 4, 1) TF_FITQ_DEC(t4, Fq10T4, 4, 1) TF_FITQ_DEC(t5, Fq10T5, 4, 1)
TF_FITQ_DEC(t6, Fq10T6, 4, 1) TF_FITQ_DEC(plain8, T8, 4, 1)
TF_FITQ_DEC(fq2, Fq20Fq2, 4, 1) TF_FITQ_DEC(fq2p5, Fq20Fq2p5, 4, 1)
TF_FITQ_DEC(fq3, Fq20Fq3, 4, 1) TF_FITQ_DEC(fq6, Fq20Fq6, 4, 1)
TF_FITQ_DEC(fq5p5, Fq20Fq5p5, 4, 1)

// Compact 32 KiB 2-half reduction plain8 for 17..32 rows (occ86=2 on 99 KiB GPUs, zero spills).
extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_dec_plain8_4c(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::gdec_plain8_4c_body<tf_fitq::V_FULL>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_dec_plain8_4c_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::gdec_plain8_4c_body<tf_fitq::V_ACC>(segs, nseg, rows);
}

// 33..64 rows (two 32-row halves on neighbouring CTAs).
#define TF_FITQ_DEC64(NAME, DEC)                                                                                       \
    extern "C" __global__ void __launch_bounds__(128, 1) tf_fitq_dec_##NAME##_8(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_FULL, 4, 4, 2>(segs, nseg, rows);                                 \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 1) tf_fitq_dec_##NAME##_8_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_ACC, 4, 4, 2>(segs, nseg, rows);                                  \
    }
TF_FITQ_DEC64(t2, SyAv4f4) TF_FITQ_DEC64(t2p5, SyAvT2p5) TF_FITQ_DEC64(t3, SyAvT3)
TF_FITQ_DEC64(t3p5, Fq10T3p5) TF_FITQ_DEC64(t4, Fq10T4) TF_FITQ_DEC64(t5, Fq10T5)
TF_FITQ_DEC64(t6, Fq10T6) TF_FITQ_DEC64(plain8, T8)
TF_FITQ_DEC64(fq2, Fq20Fq2) TF_FITQ_DEC64(fq2p5, Fq20Fq2p5)
TF_FITQ_DEC64(fq3, Fq20Fq3) TF_FITQ_DEC64(fq6, Fq20Fq6)
TF_FITQ_DEC64(fq5p5, Fq20Fq5p5)

// 33..64 rows with each weight tile read once (fitq_dec64.cuh).
#define TF_FITQ_DEC64P(NAME, DEC)                                                                                      \
    extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_dec_##NAME##_8p(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec64_body<tf_fitq::DEC, tf_fitq::V_FULL>(segs, nseg, rows);                                        \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_dec_##NAME##_8p_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec64_body<tf_fitq::DEC, tf_fitq::V_ACC>(segs, nseg, rows);                                         \
    }
TF_FITQ_DEC64P(t2, SyAv4f4) TF_FITQ_DEC64P(t2p5, SyAvT2p5) TF_FITQ_DEC64P(t3, SyAvT3)
TF_FITQ_DEC64P(t3p5, Fq10T3p5) TF_FITQ_DEC64P(t4, Fq10T4) TF_FITQ_DEC64P(t5, Fq10T5)
TF_FITQ_DEC64P(t6, Fq10T6) TF_FITQ_DEC64P(plain8, T8)
TF_FITQ_DEC64P(fq2, Fq20Fq2) TF_FITQ_DEC64P(fq2p5, Fq20Fq2p5)
TF_FITQ_DEC64P(fq3, Fq20Fq3) TF_FITQ_DEC64P(fq6, Fq20Fq6)
TF_FITQ_DEC64P(fq5p5, Fq20Fq5p5)

// 65..128 rows (four 32-row quarters on neighbouring CTAs).
#define TF_FITQ_DEC128(NAME, DEC)                                                                                      \
    extern "C" __global__ void __launch_bounds__(128, 1) tf_fitq_dec_##NAME##_16(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_FULL, 4, 4, 4>(segs, nseg, rows);                                 \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 1) tf_fitq_dec_##NAME##_16_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_ACC, 4, 4, 4>(segs, nseg, rows);                                  \
    }
TF_FITQ_DEC128(t2, SyAv4f4) TF_FITQ_DEC128(t2p5, SyAvT2p5) TF_FITQ_DEC128(t3, SyAvT3)
TF_FITQ_DEC128(t3p5, Fq10T3p5) TF_FITQ_DEC128(t4, Fq10T4) TF_FITQ_DEC128(t5, Fq10T5)
TF_FITQ_DEC128(t6, Fq10T6) TF_FITQ_DEC128(plain8, T8)
TF_FITQ_DEC128(fq2, Fq20Fq2) TF_FITQ_DEC128(fq2p5, Fq20Fq2p5)
TF_FITQ_DEC128(fq3, Fq20Fq3) TF_FITQ_DEC128(fq6, Fq20Fq6)
TF_FITQ_DEC128(fq5p5, Fq20Fq5p5)

// 65..128 rows as stream-K shares (fitq_sk.cuh).
#define TF_FITQ_DEC16K(NAME, DEC)                                                                                      \
    extern "C" __global__ void __launch_bounds__(128, 1) tf_fitq_dec_##NAME##_16k(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_sk_body<tf_fitq::DEC, tf_fitq::V_FULL>(segs, nseg, rows);                                        \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 1) tf_fitq_dec_##NAME##_16k_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_sk_body<tf_fitq::DEC, tf_fitq::V_ACC>(segs, nseg, rows);                                         \
    }
TF_FITQ_DEC16K(t2, SyAv4f4) TF_FITQ_DEC16K(t2p5, SyAvT2p5) TF_FITQ_DEC16K(t3, SyAvT3)
TF_FITQ_DEC16K(t3p5, Fq10T3p5) TF_FITQ_DEC16K(t4, Fq10T4) TF_FITQ_DEC16K(t5, Fq10T5)
TF_FITQ_DEC16K(t6, Fq10T6) TF_FITQ_DEC16K(plain8, T8)
TF_FITQ_DEC16K(fq2, Fq20Fq2) TF_FITQ_DEC16K(fq2p5, Fq20Fq2p5)
TF_FITQ_DEC16K(fq3, Fq20Fq3) TF_FITQ_DEC16K(fq6, Fq20Fq6)
TF_FITQ_DEC16K(fq5p5, Fq20Fq5p5)

// Device-built segment tables for routed experts (Kernels.decodeTable).
#define TF_FITQ_DEC_TABLE(NAME, DEC, MB)                                                                               \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_table_##NAME(const tf_fitq::Seg* __restrict__ segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_FULL, 2, 4, 1, MB == 4>(segs, nseg, rows);                        \
    }
TF_FITQ_DEC_TABLE(t2, SyAv4f4, 4) TF_FITQ_DEC_TABLE(t2p5, SyAvT2p5, 4) TF_FITQ_DEC_TABLE(t3, SyAvT3, 4)
TF_FITQ_DEC_TABLE(t3p5, Fq10T3p5, 2) TF_FITQ_DEC_TABLE(t4, Fq10T4, 2) TF_FITQ_DEC_TABLE(t5, Fq10T5, 2)
TF_FITQ_DEC_TABLE(t6, Fq10T6, 2) TF_FITQ_DEC_TABLE(plain8, T8, 2)
TF_FITQ_DEC_TABLE(fq2, Fq20Fq2, 2) TF_FITQ_DEC_TABLE(fq2p5, Fq20Fq2p5, 2)
TF_FITQ_DEC_TABLE(fq3, Fq20Fq3, 2) TF_FITQ_DEC_TABLE(fq6, Fq20Fq6, 2)
TF_FITQ_DEC_TABLE(fq5p5, Fq20Fq5p5, 2)

// Narrow one-segment launches of fewer 128-row blocks than SMs (fitq_narrow.cuh).
#define TF_FITQ_NARROW(NAME, DEC, NTX)                                                                                 \
    extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_dec_narrow_##NAME##_##NTX(const tf_fitq::Seg seg, int rows) { \
        tf_fitq::narrow_body<tf_fitq::DEC, tf_fitq::V_FULL, NTX>(seg, rows);                                           \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_dec_narrow_##NAME##_##NTX##_sums(const tf_fitq::Seg seg, int rows) { \
        tf_fitq::narrow_body<tf_fitq::DEC, tf_fitq::V_ACC, NTX>(seg, rows);                                            \
    }
TF_FITQ_NARROW(t2, SyAv4f4, 1) TF_FITQ_NARROW(t2, SyAv4f4, 2)
TF_FITQ_NARROW(t2p5, SyAvT2p5, 1) TF_FITQ_NARROW(t2p5, SyAvT2p5, 2)
TF_FITQ_NARROW(t3, SyAvT3, 1) TF_FITQ_NARROW(t3, SyAvT3, 2)
TF_FITQ_NARROW(t3p5, Fq10T3p5, 1) TF_FITQ_NARROW(t3p5, Fq10T3p5, 2)
TF_FITQ_NARROW(t4, Fq10T4, 1) TF_FITQ_NARROW(t4, Fq10T4, 2)
TF_FITQ_NARROW(t5, Fq10T5, 1) TF_FITQ_NARROW(t5, Fq10T5, 2)
TF_FITQ_NARROW(t6, Fq10T6, 1) TF_FITQ_NARROW(t6, Fq10T6, 2)
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_dec_narrow_plain8_1(const tf_fitq::Seg seg, int rows) {
    tf_fitq::narrow_body<tf_fitq::T8, tf_fitq::V_FULL, 1>(seg, rows);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_dec_narrow_plain8_1_sums(const tf_fitq::Seg seg, int rows) {
    tf_fitq::narrow_body<tf_fitq::T8, tf_fitq::V_ACC, 1>(seg, rows);
}
TF_FITQ_NARROW(plain8, T8, 2)
TF_FITQ_NARROW(fq2, Fq20Fq2, 1) TF_FITQ_NARROW(fq2, Fq20Fq2, 2)
TF_FITQ_NARROW(fq2p5, Fq20Fq2p5, 1) TF_FITQ_NARROW(fq2p5, Fq20Fq2p5, 2)
TF_FITQ_NARROW(fq3, Fq20Fq3, 1) TF_FITQ_NARROW(fq3, Fq20Fq3, 2)
TF_FITQ_NARROW(fq6, Fq20Fq6, 1) TF_FITQ_NARROW(fq6, Fq20Fq6, 2)
TF_FITQ_NARROW(fq5p5, Fq20Fq5p5, 1) TF_FITQ_NARROW(fq5p5, Fq20Fq5p5, 2)

// Small-row (1..16 rows) dense decode: t3p5_4v MB=3 and Stream-K (fitq_sk.cuh).
TF_FITQ_DEC_U4V(t3p5_4v_mb3, Fq10T3p5U4v, 3)

#define TF_FITQ_DEC_SK_U4V(NAME, DEC, MB)                                                                              \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_sk_##NAME(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows, const __grid_constant__ tf_fitq::VsTab vs) { \
        tf_fitq::gdec_sk_small_body<tf_fitq::DEC, tf_fitq::V_FULL, 1>(segs, nseg, rows, vs);                           \
    }
TF_FITQ_DEC_SK_U4V(t3p5_4v, Fq10T3p5U4v, 3)
TF_FITQ_DEC_SK_U4V(t4_4v, Fq10T4U4v, 3)
TF_FITQ_DEC_SK_U4V(t5_4v, Fq10T5U4v, 2)
TF_FITQ_DEC_SK_U4V(t6_4v, Fq10T6U4v, 2)
TF_FITQ_DEC_SK_U4V(fq2_4v, Fq20Fq2U4v, 2)
TF_FITQ_DEC_SK_U4V(fq2p5_4v, Fq20Fq2p5U4v, 2)
TF_FITQ_DEC_SK_U4V(fq3_4v, Fq20Fq3U4v, 2)
TF_FITQ_DEC_SK_U4V(fq6_4v, Fq20Fq6U4v, 2)
TF_FITQ_DEC_SK_U4V(fq5p5_4v, Fq20Fq5p5U4v, 2)

#define TF_FITQ_DEC_SK(NAME, DEC, NTX, MB)                                                                             \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_sk_##NAME(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_sk_small_body<tf_fitq::DEC, tf_fitq::V_FULL, NTX>(segs, nseg, rows);                             \
    }
TF_FITQ_DEC_SK(t3p5_p3_1, Fq10T3p5P, 1, 3)
TF_FITQ_DEC_SK(t4_p3_1, Fq10T4P, 1, 3)
TF_FITQ_DEC_SK(t5_p3_1, Fq10T5P, 1, 3)
TF_FITQ_DEC_SK(t6_p_1, Fq10T6P, 1, 2)
TF_FITQ_DEC_SK(fq2_p_1, Fq20Fq2P, 1, 2)
TF_FITQ_DEC_SK(fq2p5_p_1, Fq20Fq2p5P, 1, 2)
TF_FITQ_DEC_SK(fq3_p_1, Fq20Fq3P, 1, 2)
TF_FITQ_DEC_SK(fq6_p_1, Fq20Fq6P, 1, 2)
TF_FITQ_DEC_SK(fq5p5_p_1, Fq20Fq5p5P, 1, 2)
TF_FITQ_DEC_SK(t3p5_p_2, Fq10T3p5P, 2, 2)
TF_FITQ_DEC_SK(t4_p_2, Fq10T4P, 2, 2)
TF_FITQ_DEC_SK(t5_p_2, Fq10T5P, 2, 2)
TF_FITQ_DEC_SK(t6_p_2, Fq10T6P, 2, 2)
TF_FITQ_DEC_SK(plain8_p3_2, T8, 2, 3)
TF_FITQ_DEC_SK(fq2_p_2, Fq20Fq2P, 2, 2)
TF_FITQ_DEC_SK(fq2p5_p_2, Fq20Fq2p5P, 2, 2)
TF_FITQ_DEC_SK(fq3_p_2, Fq20Fq3P, 2, 2)
TF_FITQ_DEC_SK(fq6_p_2, Fq20Fq6P, 2, 2)
TF_FITQ_DEC_SK(fq5p5_p_2, Fq20Fq5p5P, 2, 2)

// Half-tile software-pipelined plain8 at 9..16 rows (T8Pipe, NT=2, MB=2, zero extra registers).
TF_FITQ_DEC(plain8_hp, T8Pipe, 2, 2)

// Compact 1-row (1u) plain8 (8 warps, 128 regs, 4 KiB SMEM, 0 spills, PDL 2-half prefetch, fitq_t8_u1.cuh).
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_dec_plain8_u1(const __grid_constant__ tf_fitq::SegTab segs, int nseg) {
    tf_fitq::t8_u1_body<8, tf_fitq::V_FULL>(segs, nseg);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_dec_plain8_u1_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg) {
    tf_fitq::t8_u1_body<8, tf_fitq::V_ACC>(segs, nseg);
}
// 32-row quarter-block 1-row plain8 (4 warps, 87 regs, 512 B SMEM, 0 spills, 0 atomics, 4x CTAs for SM wave-fill).
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_dec_plain8_u1_qtr(const __grid_constant__ tf_fitq::SegTab segs, int nseg) {
    tf_fitq::t8_u1_qtr_body<4>(segs, nseg);
}


#include "fitq_dec_rot.cuh"
#include "fitq_dec_wn.cuh"

extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_dec_rot_sk_plain8_u1(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_sk_t8_u1_body(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_rot_sk_t5_m1_2k(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_sk_fq10p_m1_body<tf_fitq::Fq10T5P, 2048>(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_rot_sk_t6_m1_2k(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_sk_fq10p_m1_body<tf_fitq::Fq10T6P, 2048>(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_rot_sk_t6_m1_4k(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_sk_fq10p_m1_body<tf_fitq::Fq10T6P, 4096>(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_rot_sk_fq6_m1_r128_512(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_sk_fq10p_m1_body<tf_fitq::Fq20Fq6P, 512, 128>(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_rot_sk_fq6_m1_r128_2k(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_sk_fq10p_m1_body<tf_fitq::Fq20Fq6P, 2048, 128>(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_rot_sk_fq6_m1_r128_4k(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_sk_fq10p_m1_body<tf_fitq::Fq20Fq6P, 4096, 128>(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_rot_u1_plain8_2k(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_u1_plain8_2k_body(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_narrow_wn_t4_1(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::narrow_wn_fq10_body<tf_fitq::Fq10T4, 1>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_narrow_wn_t5_1(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::narrow_wn_fq10_body<tf_fitq::Fq10T5, 1>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_narrow_wn_t5_2(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::narrow_wn_fq10_body<tf_fitq::Fq10T5, 2>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_narrow_wn_t6_1(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::narrow_wn_fq10_body<tf_fitq::Fq10T6, 1>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_narrow_wn_t6_2(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::narrow_wn_fq10_body<tf_fitq::Fq10T6, 2>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_narrow_wn_fq6_1(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::narrow_wn_fq10_body<tf_fitq::Fq20Fq6, 1>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_dec_rot_narrow_plain8_m1(
        const tf_fitq::Seg seg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::narrow_rot_plain8_m1_body(seg, in, isign);
}
