// Volta (sm_70) BF16 prefill attention kernels compiled only for sm_70 so prefill_attention.cu stays untouched.
#include "prefill_attention_volta.cuh"

namespace tf_prefill_attention {

template <int D, int WARPS, int HPC, int NS>
__global__ void __launch_bounds__(32 * WARPS, 1)
hpattn_whole_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                    const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W, int H,
                    int HK, int G, float scale, int CAP) {
    tf_prefill_volta::hpattn_volta<false, false, false>(q, kc, vc, out, p0, W, H, HK, G, scale, CAP, nullptr, 0, 1, 0);
}

template <int D, int WARPS, int HPC, int NS>
__global__ void __launch_bounds__(32 * WARPS, 1)
hpattn_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
              const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK,
              int G, float scale, int CAP, const int* __restrict__ PT, long long PS, int PTOK) {
    tf_prefill_volta::hpattn_volta<true, false, false>(q, kc, vc, out, p0, W, H, HK, G, scale, CAP, PT, PS, PTOK, 0);
}

template <int D, int WARPS, int HPC, int NS>
__global__ void __launch_bounds__(32 * WARPS, 1)
hpattn_p256_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                   const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK,
                   int G, float scale, int CAP, const int* __restrict__ PT, long long PS, int) {
    tf_prefill_volta::hpattn_volta<true, true, false>(q, kc, vc, out, p0, W, H, HK, G, scale, CAP, PT, PS, 256, 0);
}

template <int D, int WARPS, int HPC, int NS>
__global__ void __launch_bounds__(32 * WARPS, 1)
hpattn_p256_ids_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                       const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W, int H,
                       int HK, int G, float scale, int CAP, const int* __restrict__ PT, long long PS, int PN) {
    tf_prefill_volta::hpattn_volta<true, true, true>(q, kc, vc, out, p0, W, H, HK, G, scale, CAP, PT, PS, 256, PN);
}

}  // namespace tf_prefill_attention

template __global__ void tf_prefill_attention::hpattn_whole_kernel<256, 8, 2, 2>(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__, int, int, int, int, int, float, int);
template __global__ void tf_prefill_attention::hpattn_kernel<256, 8, 2, 2>(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__, int, int, int, int, int, float, int, const int* __restrict__, long long, int);
template __global__ void tf_prefill_attention::hpattn_p256_kernel<256, 8, 2, 2>(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__, int, int, int, int, int, float, int, const int* __restrict__, long long, int);
template __global__ void tf_prefill_attention::hpattn_p256_ids_kernel<256, 8, 2, 2>(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__, int, int, int, int, int, float, int, const int* __restrict__, long long, int);
