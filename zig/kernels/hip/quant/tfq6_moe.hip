// TensorFold TFQ v6 wave32 HIP MoE kernels: A16 (BF16/FP32) and A8 (INT8 activation) paths (all RDNA2..RDNA4 targets).

#include "quant/tfq6_moe_impl.hpp"
#include "quant/tfq6_moe_wmma.hpp"
#include "quant/tfq6_moe_wmma_v2.hpp"

extern "C" __global__ __launch_bounds__(256) void tf_tfq6_moe_gu_a16(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ x,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ act_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t x_div, uint32_t x_stride, uint32_t act_mode, float param0, float param1,
    uint32_t flags) {
    tf::rocm::tfq6_moe_gu_impl<false, false>(words, scales, su_sv, metas, x, items, members, act_out, dims, inter,
                                             experts, x_div, x_stride, act_mode, param0, param1, flags);
}

extern "C" __global__ __launch_bounds__(256) void tf_tfq6_moe_down_a16(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ act_in,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ y_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t flags) {
    tf::rocm::tfq6_moe_down_impl<false, false>(words, scales, su_sv, metas, act_in, items, members, y_out, dims, inter,
                                               experts, flags);
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_gu_a8(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ x,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ act_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t x_div, uint32_t x_stride, uint32_t act_mode, float param0, float param1,
    uint32_t flags) {
    tf::rocm::tfq6_moe_gu_impl<true, false>(words, scales, su_sv, metas, x, items, members, act_out, dims, inter,
                                            experts, x_div, x_stride, act_mode, param0, param1, flags);
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_down_a8(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ act_in,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ y_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t flags) {
    tf::rocm::tfq6_moe_down_impl<true, false>(words, scales, su_sv, metas, act_in, items, members, y_out, dims, inter,
                                              experts, flags);
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_gu_a8_bm8(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ x,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ act_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t x_div, uint32_t x_stride, uint32_t act_mode, float param0, float param1,
    uint32_t flags) {
    tf::rocm::tfq6_moe_gu_impl<true, false, 8u>(words, scales, su_sv, metas, x, items, members, act_out, dims, inter,
                                                experts, x_div, x_stride, act_mode, param0, param1, flags);
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_down_a8_bm8(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ act_in,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ y_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t flags) {
    tf::rocm::tfq6_moe_down_impl<true, false, 8u>(words, scales, su_sv, metas, act_in, items, members, y_out, dims,
                                                  inter, experts, flags);
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_gu_a8_wmma(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ x,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ act_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t x_div, uint32_t x_stride, uint32_t act_mode, float param0, float param1,
    uint32_t flags) {
#if defined(__GFX11__) || defined(__GFX12__)
    tf::rocm::tfq6_moe_gu_a8_wmma_impl<32u>(words, scales, su_sv, metas, x, items, members, act_out, dims, inter,
                                            experts, x_div, x_stride, act_mode, param0, param1, flags);
#else
    (void)words; (void)scales; (void)su_sv; (void)metas; (void)x; (void)items; (void)members; (void)act_out;
    (void)dims; (void)inter; (void)experts; (void)x_div; (void)x_stride; (void)act_mode; (void)param0; (void)param1;
    (void)flags;
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_down_a8_wmma(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ act_in,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ y_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t flags) {
#if defined(__GFX11__) || defined(__GFX12__)
    tf::rocm::tfq6_moe_down_a8_wmma_impl<32u>(words, scales, su_sv, metas, act_in, items, members, y_out, dims, inter,
                                              experts, flags);
#else
    (void)words; (void)scales; (void)su_sv; (void)metas; (void)act_in; (void)items; (void)members; (void)y_out;
    (void)dims; (void)inter; (void)experts; (void)flags;
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_tfq6_moe_prep_gu_a8(
    const uint16_t* __restrict__ su_sv, const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ x,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, uint32_t* __restrict__ g_a8,
    float* __restrict__ g_xsc, uint32_t* __restrict__ u_a8, float* __restrict__ u_xsc, uint32_t dims, uint32_t experts,
    uint32_t x_div, uint32_t x_stride, uint32_t flags) {
#if defined(__GFX11__) || defined(__GFX12__)
    tf::rocm::tfq6_moe_prep_gu_a8_impl(su_sv, metas, x, items, members, g_a8, g_xsc, u_a8, u_xsc, dims, experts, x_div,
                                       x_stride, flags);
#else
    (void)su_sv; (void)metas; (void)x; (void)items; (void)members; (void)g_a8; (void)g_xsc; (void)u_a8; (void)u_xsc;
    (void)dims; (void)experts; (void)x_div; (void)x_stride; (void)flags;
    __builtin_trap();
#endif
}

// Keep the fused tiles in their existing VGPR allocation classes on gfx1151.
#if defined(__gfx1151__)
#define TFQ6_WMMA_WAVES(n) __attribute__((amdgpu_waves_per_eu(n)))
#else
#define TFQ6_WMMA_WAVES(n)
#endif

extern "C" __global__ __launch_bounds__(512) TFQ6_WMMA_WAVES(10) void tf_tfq6_moe_gu_a8_wmma_fused(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const uint32_t* __restrict__ g_a8,
    const float* __restrict__ g_xsc, const uint32_t* __restrict__ u_a8, const float* __restrict__ u_xsc,
    const int32_t* __restrict__ items, uint32_t* __restrict__ dn_a8, float* __restrict__ dn_xsc, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t act_mode, float param0, float param1, uint32_t flags) {
#if defined(__GFX11__) || defined(__GFX12__)
    tf::rocm::tfq6_moe_gu_a8_wmma_fused_impl(words, scales, su_sv, metas, g_a8, g_xsc, u_a8, u_xsc, items, dn_a8,
                                             dn_xsc, dims, inter, experts, act_mode, param0, param1, flags);
#else
    (void)words; (void)scales; (void)su_sv; (void)metas; (void)g_a8; (void)g_xsc; (void)u_a8; (void)u_xsc;
    (void)items; (void)dn_a8; (void)dn_xsc; (void)dims; (void)inter; (void)experts; (void)act_mode; (void)param0;
    (void)param1; (void)flags;
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(512) TFQ6_WMMA_WAVES(12) void tf_tfq6_moe_down_a8_wmma_fused(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const uint32_t* __restrict__ dn_a8,
    const float* __restrict__ dn_xsc, const int32_t* __restrict__ items, const int32_t* __restrict__ members,
    void* __restrict__ y_out, uint32_t dims, uint32_t inter, uint32_t experts, uint32_t flags) {
#if defined(__GFX11__) || defined(__GFX12__)
    tf::rocm::tfq6_moe_down_a8_wmma_fused_impl(words, scales, su_sv, metas, dn_a8, dn_xsc, items, members, y_out, dims,
                                               inter, experts, flags);
#else
    (void)words; (void)scales; (void)su_sv; (void)metas; (void)dn_a8; (void)dn_xsc; (void)items; (void)members;
    (void)y_out; (void)dims; (void)inter; (void)experts; (void)flags;
    __builtin_trap();
#endif
}

#undef TFQ6_WMMA_WAVES
