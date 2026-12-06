// Execute the production decoder against the old Inkling 2 LDS initializer on the host.
#include "../../kernels/hip/quant/e4m3_decode.hpp"

extern "C" uint32_t tf_e4m3_f32(uint32_t c) {
    return tf::rocm::e4m3_f32_to_u32(tf::rocm::e4m3_to_f32_branchless(c));
}

extern "C" uint16_t tf_e4m3_f16(uint32_t c) {
    return tf::rocm::e4m3_to_f16_bits_branchless(c);
}

extern "C" uint32_t tf_e4m3_pair(uint32_t c) {
    return tf::rocm::e4m3x2_to_f16x2_branchless(c);
}

// The replaced experts.hip initializer's operations, including canonical NaN and signed zero.
extern "C" uint32_t tf_e4m3_old_lds(uint32_t c) {
    const uint32_t s = (c & 0x80u) ? 0x80000000u : 0u;
    const uint32_t e = (c >> 3) & 15u, m = c & 7u;
    if (e == 15u && m == 7u) return 0x7fc00000u;
    if (e == 0u) {
        const float sub = static_cast<float>(m) * 0x1.0p-9f;
        uint32_t bits;
        std::memcpy(&bits, &sub, sizeof(bits));
        return s | bits;
    }
    return s | ((e + 120u) << 23) | (m << 20);
}
