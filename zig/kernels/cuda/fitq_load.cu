// FITQ load-time kernel entry points: repack, int8row lookup, and q-plane decode checks (fitq.zig).
#include "fitq_load.cuh"

extern "C" __global__ void __launch_bounds__(256) tf_fitq_repack(const uint32_t* src, int n, int k, int words, uint4* dst) {
    tf_fitq::repack_body(src, n, k, words, dst);
}
extern "C" __global__ void __launch_bounds__(256) tf_fitq_repack_u8(const uint8_t* src, int n, int k, uint4* dst) {
    tf_fitq::repack_u8_body(src, n, k, dst);
}
extern "C" __global__ void __launch_bounds__(256) tf_fitq_rows(const uint8_t* u, const uint16_t* scale, const int* ids, uint16_t* out, int d) {
    tf_fitq::rows_body(u, scale, ids, out, d);
}
extern "C" __global__ void __launch_bounds__(256) tf_fitq_f32_to_bf16(const float* src, uint16_t* dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = tf_fitq::f2bf_bits(src[i]);
}

#define TF_FITQ_QPLANE(NAME, DEC)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) tf_fitq_qplane_##NAME(const uint4* w, int n, int k, uint8_t* q) { \
        tf_fitq::qplane_body<tf_fitq::DEC>(w, n, k, q);                                                                \
    }
TF_FITQ_QPLANE(t2, SyAv4f4)
TF_FITQ_QPLANE(t2p5, SyAvT2p5)
TF_FITQ_QPLANE(t3, SyAvT3)
TF_FITQ_QPLANE(t3p5, Fq10T3p5)
TF_FITQ_QPLANE(t4, Fq10T4)
TF_FITQ_QPLANE(t5, Fq10T5)
TF_FITQ_QPLANE(t6, Fq10T6)
TF_FITQ_QPLANE(plain8, T8)
TF_FITQ_QPLANE(fq2, Fq20Fq2)
TF_FITQ_QPLANE(fq2p5, Fq20Fq2p5)
TF_FITQ_QPLANE(fq3, Fq20Fq3)
TF_FITQ_QPLANE(fq6, Fq20Fq6)
TF_FITQ_QPLANE(fq5p5, Fq20Fq5p5)

// FITQ 2.0 load-time kernels: input-major repack, fp32 s_row validation/conversion, and 16-code q-plane checks.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_repack_v2(const uint32_t* src, int n, int k, int words, uint32_t* dst) {
    tf_fitq::repack_v2_body(src, n, k, words, dst);
}
extern "C" __global__ void __launch_bounds__(256) tf_fitq_rows_f32(const uint8_t* u, const float* scale, const int* ids, uint16_t* out, int d) {
    tf_fitq::rows_f32_body(u, scale, ids, out, d);
}
extern "C" __global__ void __launch_bounds__(256) tf_fitq_validate_srow_f32(const float* src, int count, unsigned* bad_count) {
    tf_fitq::validate_srow_f32_body(src, count, bad_count);
}
extern "C" __global__ void __launch_bounds__(256) tf_fitq_srow_f32_to_f16(const float* src, uint16_t* dst, int count, unsigned* bad_count) {
    tf_fitq::srow_f32_to_f16_body(src, dst, count, bad_count);
}

#define TF_FITQ_QPLANE_V2(NAME, DEC)                                                                                       \
    extern "C" __global__ void __launch_bounds__(256) tf_fitq_qplane_v2_##NAME(const uint32_t* w, int n, int k, uint8_t* q) { \
        tf_fitq::qplane_v2_body<tf_fitq::DEC>(w, n, k, q);                                                                 \
    }
TF_FITQ_QPLANE_V2(fq0p5, Fq20Fq0p5)
TF_FITQ_QPLANE_V2(fq0p75, Fq20Fq0p75)
TF_FITQ_QPLANE_V2(fq1, Fq20Fq1)
TF_FITQ_QPLANE_V2(fq1p25, Fq20Fq1p25)
TF_FITQ_QPLANE_V2(fq1p5, Fq20Fq1p5)
TF_FITQ_QPLANE_V2(fq1p75, Fq20Fq1p75)
TF_FITQ_QPLANE_V2(fq2, Fq20Fq2)
TF_FITQ_QPLANE_V2(fq2p5, Fq20Fq2p5)
TF_FITQ_QPLANE_V2(fq3, Fq20Fq3)
TF_FITQ_QPLANE_V2(fq3p5, Fq20Fq3p5)
TF_FITQ_QPLANE_V2(fq4, Fq20Fq4)
TF_FITQ_QPLANE_V2(fq4p5, Fq20Fq4p5)
TF_FITQ_QPLANE_V2(fq5, Fq20Fq5)
TF_FITQ_QPLANE_V2(fq5p5, Fq20Fq5p5)
TF_FITQ_QPLANE_V2(fq6, Fq20Fq6)
TF_FITQ_QPLANE_V2(plain8, Fq20Plain8)
