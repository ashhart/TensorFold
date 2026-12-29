// Copy of src/tensorfold/families/deepseek_v41/cuda/pfdense_k10.cu (blob e45d146864d6): sass_check.sh



// pfdense (TF_DSV41_PF_DENSE=fused) at K2 = 10 (5 bits): strips and lanes, every config of pfdense_args.h
#include "pfdense.cuh"

#define DSV41_PFD_K2 10
#define DSV41_PFD_LN false
DSV41_PFD_CFGS(DSV41_PFD_INST)
template __global__ void dsv41_pfd::pfd_dequant_kernel<10, false>(const uint32_t* __restrict__, long long, long long,
    half* __restrict__, int);
#undef DSV41_PFD_LN
#define DSV41_PFD_LN true
DSV41_PFD_CFGS(DSV41_PFD_INST)
template __global__ void dsv41_pfd::pfd_dequant_kernel<10, true>(const uint32_t* __restrict__, long long, long long,
    half* __restrict__, int);

DSV41_PFD_WIDTH(10)

extern "C" __global__ void __launch_bounds__(256, 1) tf_exl3_pfd_w2_k10(
    const dsv41_pfd::Args a, const float* routed, const float* weights) {
    dsv41_pfd::pfd_body<10, false, dsv41_pfd::Cfg<128, 2, 4, 2, 3>, true>(a, routed, weights);
}
