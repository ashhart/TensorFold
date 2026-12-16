// Copy of src/tensorfold/families/deepseek_v41/cuda/pfdense_k12.cu (blob 5905afbd762d): sass_check.sh



// pfdense (TF_DSV41_PF_DENSE=fused) at K2 = 12 (6 bits): strips and lanes, every config of pfdense_args.h
#include "pfdense.cuh"

#define DSV41_PFD_K2 12
#define DSV41_PFD_LN false
DSV41_PFD_CFGS(DSV41_PFD_INST)
template __global__ void dsv41_pfd::pfd_dequant_kernel<12, false>(const uint32_t* __restrict__, long long, long long,
    half* __restrict__, int);
#undef DSV41_PFD_LN
#define DSV41_PFD_LN true
DSV41_PFD_CFGS(DSV41_PFD_INST)
template __global__ void dsv41_pfd::pfd_dequant_kernel<12, true>(const uint32_t* __restrict__, long long, long long,
    half* __restrict__, int);

DSV41_PFD_WIDTH(12)

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_pfd_fp8_k12(
    const dsv41_pfd::Args a, const float* __restrict__ xsc) {
    dsv41_pfd::pfd_fp8_body<12, false>(a, xsc);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_pfd_fp8_lanes_k12(
    const dsv41_pfd::Args a, const float* __restrict__ xsc) {
    dsv41_pfd::pfd_fp8_body<12, true>(a, xsc);
}
