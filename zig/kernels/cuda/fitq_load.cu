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
