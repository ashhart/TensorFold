// Thor (sm_110a) routed NVFP4 experts on tcgen05 (W4A16 + expert-persistent W4A16 + native W4A4).
#include "thor_experts_ops.cuh"
#include "thor_experts_body.cuh"
#include "thor_experts_exp.cuh"
#include "thor_experts_w4a4.cuh"

using namespace tf_thor;

#define TF_THOR_ENTRY_V(NAME, GATED, NMAX, S, PARTS, VAR) \
  extern "C" __global__ void __launch_bounds__(THREADS, 1) \
      NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint8_t* __restrict__ W, \
           const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items, \
           const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N, \
           float limit, int skip, int n_items) { \
    body<GATED, NMAX, S, PARTS, VAR>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, \
                                     limit, skip, n_items); \
  }
#define TF_THOR_ENTRY(NAME, GATED, NMAX, S, PARTS) TF_THOR_ENTRY_V(NAME, GATED, NMAX, S, PARTS, 0)
#define TF_THOR_ENTRY_A(NAME, GATED, NMAX, S, PARTS, VAR) \
  extern "C" __global__ void __launch_bounds__(THREADS, 1) \
      NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint8_t* __restrict__ W, \
           const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items, \
           const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N, \
           float limit, int skip, int n_items, const __grid_constant__ CUtensorMap tmx) { \
    body<GATED, NMAX, S, PARTS, VAR>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, \
                                     limit, skip, n_items, &tmx); \
  }

// Base p1/p2 decode (16-pair) and prompt (64-pair) entries
TF_THOR_ENTRY(tf_thor_up16_p1, true, 16, 10, 1)
TF_THOR_ENTRY(tf_thor_down16_p1, false, 16, 10, 1)
TF_THOR_ENTRY(tf_thor_up64_p1, true, 64, 7, 1)
TF_THOR_ENTRY(tf_thor_down64_p1, false, 64, 7, 1)
TF_THOR_ENTRY(tf_thor_up16_p2, true, 16, 10, 2)
TF_THOR_ENTRY(tf_thor_down16_p2, false, 16, 10, 2)
TF_THOR_ENTRY(tf_thor_up64_p2, true, 64, 7, 2)
TF_THOR_ENTRY(tf_thor_down64_p2, false, 64, 7, 2)
// K6 hardware-cvt / early-epi / G8 / M2 / elect.sync decode & prompt variants
TF_THOR_ENTRY_V(tf_thor_up16_p1_x, true, 16, 10, 1, V_CVT | V_EPI)
TF_THOR_ENTRY_V(tf_thor_down16_p1_x, false, 16, 10, 1, V_CVT | V_EPI)
TF_THOR_ENTRY_V(tf_thor_up64_p1_x, true, 64, 7, 1, V_CVT | V_EPI)
TF_THOR_ENTRY_V(tf_thor_down64_p1_x, false, 64, 7, 1, V_CVT | V_EPI)
TF_THOR_ENTRY_V(tf_thor_up16_p1_g, true, 16, 8, 2, V_CVT | V_EPI | V_G8)
TF_THOR_ENTRY_V(tf_thor_down16_p1_g, false, 16, 8, 2, V_CVT | V_EPI | V_G8)
TF_THOR_ENTRY_V(tf_thor_up16_p1_m, true, 16, 10, 1, V_CVT | V_EPI | V_M2)
TF_THOR_ENTRY_V(tf_thor_down16_p1_m, false, 16, 10, 1, V_CVT | V_EPI | V_M2)
TF_THOR_ENTRY_V(tf_thor_up16_p1_gm, true, 16, 8, 2, V_CVT | V_EPI | V_G8 | V_M2)
TF_THOR_ENTRY_V(tf_thor_down16_p1_gm, false, 16, 8, 2, V_CVT | V_EPI | V_G8 | V_M2)
TF_THOR_ENTRY_V(tf_thor_up16_p1_e, true, 16, 10, 1, V_CVT | V_EPI | V_ELECT)
TF_THOR_ENTRY_V(tf_thor_down16_p1_e, false, 16, 10, 1, V_CVT | V_EPI | V_ELECT)
TF_THOR_ENTRY_V(tf_thor_up64_p1_e, true, 64, 7, 1, V_CVT | V_EPI | V_ELECT)
TF_THOR_ENTRY_V(tf_thor_down64_p1_e, false, 64, 7, 1, V_CVT | V_EPI | V_ELECT)
TF_THOR_ENTRY_V(tf_thor_up16_p1_ge, true, 16, 8, 2, V_CVT | V_EPI | V_G8 | V_ELECT)
TF_THOR_ENTRY_V(tf_thor_down16_p1_ge, false, 16, 8, 2, V_CVT | V_EPI | V_G8 | V_ELECT)
TF_THOR_ENTRY_V(tf_thor_up16_p1_me, true, 16, 10, 1, V_CVT | V_EPI | V_M2 | V_ELECT)
TF_THOR_ENTRY_V(tf_thor_down16_p1_me, false, 16, 10, 1, V_CVT | V_EPI | V_M2 | V_ELECT)
TF_THOR_ENTRY_V(tf_thor_up16_p1_gme, true, 16, 8, 2, V_CVT | V_EPI | V_G8 | V_M2 | V_ELECT)
TF_THOR_ENTRY_V(tf_thor_down16_p1_gme, false, 16, 8, 2, V_CVT | V_EPI | V_G8 | V_M2 | V_ELECT)
// TMA gather4 prompt variants (mea, meb, mek, Y16 bf16 slots, paired epilogue stores)
TF_THOR_ENTRY_A(tf_thor_up64_p1_ea, true, 64, 7, 1, V_CVT | V_EPI | V_ELECT | V_TMA)
TF_THOR_ENTRY_A(tf_thor_down64_p1_ea, false, 64, 7, 1, V_CVT | V_EPI | V_ELECT | V_TMA)
TF_THOR_ENTRY_A(tf_thor_up64_p1_eb, true, 64, 6, 1, V_CVT | V_EPI | V_ELECT | V_TMA | V_T2)
TF_THOR_ENTRY_A(tf_thor_down64_p1_eb, false, 64, 6, 1, V_CVT | V_EPI | V_ELECT | V_TMA | V_T2)
TF_THOR_ENTRY_A(tf_thor_up64_p1_ek, true, 64, 6, 1, V_CVT | V_EPI | V_ELECT | V_TMA | V_T2 | V_KA)
TF_THOR_ENTRY_A(tf_thor_down64_p1_ea16, false, 64, 7, 1, V_CVT | V_EPI | V_ELECT | V_TMA | V_Y16)
TF_THOR_ENTRY_A(tf_thor_down64_p1_eb16, false, 64, 6, 1, V_CVT | V_EPI | V_ELECT | V_TMA | V_T2 | V_Y16)
TF_THOR_ENTRY_A(tf_thor_down64_p1_ea16p, false, 64, 7, 1, V_CVT | V_EPI | V_ELECT | V_TMA | V_Y16 | V_P2)
TF_THOR_ENTRY_A(tf_thor_down64_p1_eb16p, false, 64, 6, 1, V_CVT | V_EPI | V_ELECT | V_TMA | V_T2 | V_Y16 | V_P2)
TF_THOR_ENTRY_A(tf_thor_up64_p1_ekp, true, 64, 6, 1, V_CVT | V_EPI | V_ELECT | V_TMA | V_T2 | V_KA | V_P2)

// Expert-persistent lossless W4A16 prompt entries (TPU=4 N=96 UP, TPU=8 N=128 DOWN, L2-cached W)
extern "C" __global__ void __launch_bounds__(tf_thor_exp::EXP_THREADS, 1)
tf_thor_up_exp(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint8_t* __restrict__ W,
               const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
               const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
               float limit, int skip, int n_items, const __grid_constant__ CUtensorMap tmx) {
  tf_thor_exp::body_up_exp(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit, skip, n_items,
                           &tmx);
}
extern "C" __global__ void __launch_bounds__(tf_thor_exp::EXP_THREADS, 1)
tf_thor_down_exp(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint8_t* __restrict__ W,
                 const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                 const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                 float limit, int skip, int n_items, const __grid_constant__ CUtensorMap tmx) {
  tf_thor_exp::body_down_exp<false>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit, skip,
                                    n_items, &tmx);
}
extern "C" __global__ void __launch_bounds__(tf_thor_exp::EXP_THREADS, 1)
tf_thor_down_exp16(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint8_t* __restrict__ W,
                   const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                   const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                   float limit, int skip, int n_items, const __grid_constant__ CUtensorMap tmx) {
  tf_thor_exp::body_down_exp<true>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit, skip,
                                   n_items, &tmx);
}

// Native sm_110a tcgen05 W4A4 (kind::mxf4nvf4.block_scale.block16, 1,030 TFLOPS) prompt entries
extern "C" __global__ void __launch_bounds__(128)
tf_thor_quant_nvfp4_rows(const __nv_bfloat16* __restrict__ X, int x_stride, int M, int K, uint8_t* __restrict__ XQ,
                         uint8_t* __restrict__ XSF, float* __restrict__ XINVGS) {
  tf_thor_w4a4::quant_rows_impl(X, x_stride, M, K, XQ, XSF, XINVGS);
}
extern "C" __global__ void __launch_bounds__(tf_thor_w4a4::W4_UP_THREADS, 1)
tf_thor_up_w4a4(const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS, int sf_stride, int slots,
                const uint8_t* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int N, float limit, int skip, int n_items,
                const __grid_constant__ CUtensorMap tmx_fp4) {
  tf_thor_w4a4::body_up_w4a4(XSF, XINVGS, sf_stride, slots, W, scale, KG, NB, items, counts, members, out_q, out_sf, N,
                             limit, skip, n_items, &tmx_fp4);
}
extern "C" __global__ void __launch_bounds__(tf_thor_w4a4::W4_THREADS, 1)
tf_thor_down_w4a4(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W,
                  const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                  const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                  int skip, int n_items, const __grid_constant__ CUtensorMap tmx_fp4) {
  tf_thor_w4a4::body_down_w4a4<false>(XSF, sf_stride, W, scale, KG, NB, items, counts, members, out, N, skip, n_items,
                                      &tmx_fp4);
}
extern "C" __global__ void __launch_bounds__(tf_thor_w4a4::W4_THREADS, 1)
tf_thor_down_w4a4_16(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W,
                     const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                     const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                     int skip, int n_items, const __grid_constant__ CUtensorMap tmx_fp4) {
  tf_thor_w4a4::body_down_w4a4<true>(XSF, sf_stride, W, scale, KG, NB, items, counts, members, out, N, skip, n_items,
                                     &tmx_fp4);
}

// High-batch W4A16 (G=8, PARTS=2, KPP=8 bit-exact, 36 KiB bulk + dynamic work-stealing) and dynamic W4A4 entries
#define TF_THOR_B36_UP(NAME, NMAX, SWQ, SB, NDU, EW_) \
  extern "C" __global__ void __launch_bounds__((16 + (EW_) + 3) * 32, 1) \
      NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint8_t* __restrict__ W, \
           const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items, \
           const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N, \
           float limit, int skip, int n_items, const __grid_constant__ CUtensorMap tmx, int* __restrict__ dyn_ctr) { \
    body_up_b36<NMAX, SWQ, SB, NDU, EW_>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit, \
                                         skip, n_items, &tmx, dyn_ctr); \
  }
#define TF_THOR_B36_DN(NAME, NMAX, SW, SB, NDD, EW_, Y16) \
  extern "C" __global__ void __launch_bounds__((16 + (EW_) + 3) * 32, 1) \
      NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint8_t* __restrict__ W, \
           const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items, \
           const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N, \
           float limit, int skip, int n_items, const __grid_constant__ CUtensorMap tmx, int* __restrict__ dyn_ctr) { \
    body_down_c36<NMAX, SW, SB, NDD, EW_, Y16>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, \
                                               limit, skip, n_items, &tmx, dyn_ctr); \
  }

TF_THOR_B36_UP(tf_thor_up32_b36, 32, 2, 3, 4, 4)
TF_THOR_B36_DN(tf_thor_down32_c36, 32, 5, 2, 4, 4, false)
TF_THOR_B36_DN(tf_thor_down32_c36_16, 32, 5, 2, 4, 4, true)
TF_THOR_B36_UP(tf_thor_up64_b36, 64, 2, 2, 2, 8)
TF_THOR_B36_DN(tf_thor_down64_c36, 64, 4, 2, 2, 8, false)
TF_THOR_B36_DN(tf_thor_down64_c36_16, 64, 4, 2, 2, 8, true)

extern "C" __global__ void __launch_bounds__(tf_thor_w4a4::W4_UP_THREADS, 1)
tf_thor_up_w4a4_dyn(const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS, int sf_stride, int slots,
                    const uint8_t* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int N, float limit, int skip,
                    int n_items, const __grid_constant__ CUtensorMap tmx_fp4, int* __restrict__ dyn_ctr) {
  tf_thor_w4a4::body_up_w4a4_impl<true>(XSF, XINVGS, sf_stride, slots, W, scale, KG, NB, items, counts, members, out_q,
                                        out_sf, N, limit, skip, n_items, &tmx_fp4, dyn_ctr);
}
extern "C" __global__ void __launch_bounds__(tf_thor_w4a4::W4_THREADS, 1)
tf_thor_down_w4a4_dyn(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W,
                      const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                      const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                      int skip, int n_items, const __grid_constant__ CUtensorMap tmx_fp4, int* __restrict__ dyn_ctr) {
  tf_thor_w4a4::body_down_w4a4_impl<tf_thor_w4a4::DN_F32, true>(XSF, sf_stride, W, scale, KG, NB, items, counts,
                                                                members, out, N, skip, n_items, &tmx_fp4, dyn_ctr);
}
extern "C" __global__ void __launch_bounds__(tf_thor_w4a4::W4_THREADS, 1)
tf_thor_down_w4a4_16_dyn(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W,
                         const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                         const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                         int N, int skip, int n_items, const __grid_constant__ CUtensorMap tmx_fp4,
                         int* __restrict__ dyn_ctr) {
  tf_thor_w4a4::body_down_w4a4_impl<tf_thor_w4a4::DN_Y16, true>(XSF, sf_stride, W, scale, KG, NB, items, counts,
                                                                members, out, N, skip, n_items, &tmx_fp4, dyn_ctr);
}
extern "C" __global__ void __launch_bounds__(tf_thor_w4a4::W4_THREADS, 1)
tf_thor_down_w4a4_sum_dyn(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W,
                          const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                          const int* __restrict__ counts, const int* __restrict__ members,
                          const float* __restrict__ wts, int slots, float* __restrict__ out_sum, int M, int N,
                          int skip, int n_items, const __grid_constant__ CUtensorMap tmx_fp4,
                          int* __restrict__ dyn_ctr, int tpu_override) {
  tf_thor_w4a4::body_down_w4a4_impl<tf_thor_w4a4::DN_SUM, true>(XSF, sf_stride, W, scale, KG, NB, items, counts,
                                                                members, out_sum, N, skip, n_items, &tmx_fp4, dyn_ctr,
                                                                wts, slots, M, tpu_override);
}

// v12 Track M2: Native Pre-Packed tcgen05 Weight Packing + Persistent UP-B8 + Band Bounds + Token-Banded DN_SUM
extern "C" __global__ void __launch_bounds__(128)
tf_thor_pack_w4_native_up(const uint8_t* __restrict__ W, uint8_t* __restrict__ W_fp4, uint8_t* __restrict__ W_sfa,
                          int E, int KG, int NB) {
  tf_thor_w4a4::pack_w4_native_impl<true>(W, W_fp4, W_sfa, E, KG, NB);
}

extern "C" __global__ void __launch_bounds__(128)
tf_thor_pack_w4_native_down(const uint8_t* __restrict__ W, uint8_t* __restrict__ W_fp4, uint8_t* __restrict__ W_sfa,
                            int E, int KG, int NB) {
  tf_thor_w4a4::pack_w4_native_impl<false>(W, W_fp4, W_sfa, E, KG, NB);
}

extern "C" __global__ void __launch_bounds__(512, 1)
tf_thor_moe_band_bounds(const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                        int n_items, int E, int M, int slots, int skip, int num_bands, int band_tile,
                        int max_band_items, int* __restrict__ band_items, int* __restrict__ band_offs) {
  tf_thor_w4a4::moe_band_bounds_impl(items, counts, members, n_items, E, M, slots, skip, num_bands, band_tile,
                                     max_band_items, band_items, band_offs);
}

extern "C" __global__ void __launch_bounds__(tf_thor_w4a4::W4_UP12_THREADS, 1)
tf_thor_up_w4a4_v12(const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS, int sf_stride, int slots,
                    const uint8_t* __restrict__ W_sfa, const float* __restrict__ scale, int KG, int NB,
                    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int N, float limit, int skip,
                    int n_items, const __grid_constant__ CUtensorMap tmx_fp4,
                    const __grid_constant__ CUtensorMap tmx_w_fp4, int* __restrict__ dyn_ctr) {
  tf_thor_w4a4::body_up_w4a4_v12_impl<true>(XSF, XINVGS, sf_stride, slots, W_sfa, scale, KG, NB, items, counts,
                                            members, out_q, out_sf, N, limit, skip, n_items, &tmx_fp4, &tmx_w_fp4,
                                            dyn_ctr);
}

extern "C" __global__ void __launch_bounds__(tf_thor_w4a4::W4_DN12_THREADS, 1)
tf_thor_down_w4a4_sum_v12(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
                          const float* __restrict__ scale, int KG, int NB, const int* __restrict__ band_items,
                          const int* __restrict__ band_offs, const int* __restrict__ members,
                          const float* __restrict__ wts, int slots, float* __restrict__ out_sum, int M, int N,
                          int num_bands, const __grid_constant__ CUtensorMap tmx_fp4,
                          const __grid_constant__ CUtensorMap tmx_w_fp4, int* __restrict__ dyn_ctr, int tpu_override,
                          int cg_only, int band_only) {
  tf_thor_w4a4::body_down_w4a4_sum_v12_impl<true>(XSF, sf_stride, W_sfa, scale, KG, NB, band_items, band_offs, members,
                                                  wts, slots, out_sum, M, N, num_bands, &tmx_fp4, &tmx_w_fp4, dyn_ctr,
                                                  tpu_override, cg_only, band_only);
}

extern "C" __global__ void __launch_bounds__(tf_thor_w4a4::W4_DN12_THREADS, 1)
tf_thor_down_w4a4_y16_v12(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
                          const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                          const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                          int N, int skip, int n_items, const __grid_constant__ CUtensorMap tmx_fp4,
                          const __grid_constant__ CUtensorMap tmx_w_fp4, int* __restrict__ dyn_ctr) {
  tf_thor_w4a4::body_down_w4a4_y16_v12_impl<true>(XSF, sf_stride, W_sfa, scale, KG, NB, items, counts, members, out, N,
                                                  skip, n_items, &tmx_fp4, &tmx_w_fp4, dyn_ctr);
}

// ==============================================================================================================
// v13 Track V13-F4: sm_110a 2-CTA Cluster TMA Multicast MoE (__cluster_dims__(2, 1, 1), 10 TPC pairs!)
// ==============================================================================================================
extern "C" __global__ __cluster_dims__(2, 1, 1) void __launch_bounds__(tf_thor_w4a4::W4_UP13_THREADS, 1)
tf_thor_up_w4a4_v13(const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS, int sf_stride, int slots,
                    const uint8_t* __restrict__ W_sfa, const float* __restrict__ scale, int KG, int NB,
                    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int N, float limit, int skip,
                    int n_items, const __grid_constant__ CUtensorMap tmx_fp4,
                    const __grid_constant__ CUtensorMap tmx_w_fp4, int* __restrict__ dyn_ctr) {
  tf_thor_w4a4::body_up_w4a4_v13_impl<true>(XSF, XINVGS, sf_stride, slots, W_sfa, scale, KG, NB, items, counts,
                                            members, out_q, out_sf, N, limit, skip, n_items, &tmx_fp4, &tmx_w_fp4,
                                            dyn_ctr);
}

extern "C" __global__ __cluster_dims__(2, 1, 1) void __launch_bounds__(tf_thor_w4a4::W4_DN13_THREADS, 1)
tf_thor_down_w4a4_y16_v13(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
                          const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                          const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                          int N, int skip, int n_items, const __grid_constant__ CUtensorMap tmx_fp4,
                          const __grid_constant__ CUtensorMap tmx_w_fp4, int* __restrict__ dyn_ctr) {
  tf_thor_w4a4::body_down_w4a4_y16_v13_impl<true>(XSF, sf_stride, W_sfa, scale, KG, NB, items, counts, members, out, N,
                                                  skip, n_items, &tmx_fp4, &tmx_w_fp4, dyn_ctr);
}

// ==============================================================================================================
// V16-P3c-MoE UP-v16 (100% lossless SMEM bank-fix + L2-pinned X_q/XSF/XINVGS)
// ==============================================================================================================
extern "C" __global__ __cluster_dims__(2, 1, 1) void __launch_bounds__(tf_thor_w4a4::W4_UP13_THREADS, 1)
tf_thor_up_w4a4_v16(const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS, int sf_stride, int slots,
                    const uint8_t* __restrict__ W_sfa, const float* __restrict__ scale, int KG, int NB,
                    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int N, float limit, int skip,
                    int n_items, const __grid_constant__ CUtensorMap tmx_fp4,
                    const __grid_constant__ CUtensorMap tmx_w_fp4, int* __restrict__ dyn_ctr) {
  tf_thor_w4a4::body_up_w4a4_v13_impl<true, true>(XSF, XINVGS, sf_stride, slots, W_sfa, scale, KG, NB, items, counts,
                                                  members, out_q, out_sf, N, limit, skip, n_items, &tmx_fp4, &tmx_w_fp4,
                                                  dyn_ctr);
}

// ==============================================================================================================
// V16.1 L2-Resident <= 16 MiB FP32 MoE Down Scratch (`TF_THOR_V161_MOE_DN_L2SUM=1`)
//   - Eliminates 85.9 GB Y16 DRAM bounce with exact FP32 accumulation in a single <= 16 MiB L2-pinned tile +
//     L2-hot flush-to-BF16 & simultaneous zero (< 24 regs, 0 spills).
// ==============================================================================================================
extern "C" __global__ __cluster_dims__(2, 1, 1) void __launch_bounds__(tf_thor_w4a4::W4_DN13_THREADS, 1)
tf_thor_down_w4a4_sum_l2tile_v161(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
                                  const float* __restrict__ scale, int KG, int NB, const int* __restrict__ band_items,
                                  const int* __restrict__ band_offs, const int* __restrict__ members,
                                  const float* __restrict__ wts, int slots, float* __restrict__ scratch_f32, int M,
                                  int N, int num_bands, const __grid_constant__ CUtensorMap tmx_fp4,
                                  const __grid_constant__ CUtensorMap tmx_w_fp4, int* __restrict__ dyn_ctr,
                                  int tpu_override, int cg_only, int band_only) {
  tf_thor_w4a4::body_down_w4a4_sum_v15_impl<true, false, true>(
      XSF, sf_stride, W_sfa, scale, KG, NB, band_items, band_offs, members, wts, slots, scratch_f32, M, N, num_bands,
      &tmx_fp4, &tmx_w_fp4, dyn_ctr, tpu_override, cg_only, band_only);
}

extern "C" __global__ void __launch_bounds__(256, 4)
tf_thor_f32_tile_zero_v161(float* __restrict__ scratch_f32, uint64_t n_float4) {
  tf_thor_w4a4::f32_tile_zero_v161_impl(scratch_f32, n_float4);
}

extern "C" __global__ void __launch_bounds__(256, 4)
tf_thor_f32_tile_to_bf16_zero_v161(float* __restrict__ scratch_f32, __nv_bfloat16* __restrict__ out_bf16, int row_lo,
                                   int band_rows, int col_lo, int tile_cols, int N, int do_zero) {
  tf_thor_w4a4::f32_tile_to_bf16_zero_v161_impl(scratch_f32, out_bf16, row_lo, band_rows, col_lo, tile_cols, N,
                                                do_zero);
}

// ==============================================================================================================
// V16.2 Strictly Deterministic Q23.40 int64 L2-Resident MoE Down Scratch (`TF_THOR_V162_L2SUM_DET=1`)
//   - 100% associative/commutative u64 2's-complement accumulation (0 ULP run-to-run variance), bounded uempty ring,
//     defensive row bounds check, GPU-release dyn_ctr reset, and 128B coalesced flush-to-BF16 + zero (< 24 regs, 0 spills).
// ==============================================================================================================
extern "C" __global__ __cluster_dims__(2, 1, 1) void __launch_bounds__(tf_thor_w4a4::W4_DN13_THREADS, 1)
tf_thor_down_w4a4_sum_l2det_v162(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
                                 const float* __restrict__ scale, int KG, int NB, const int* __restrict__ band_items,
                                 const int* __restrict__ band_offs, const int* __restrict__ members,
                                 const float* __restrict__ wts, int slots, uint64_t* __restrict__ scratch_u64, int M,
                                 int N, int num_bands, const __grid_constant__ CUtensorMap tmx_fp4,
                                 const __grid_constant__ CUtensorMap tmx_w_fp4, int* __restrict__ dyn_ctr,
                                 int tpu_override, int cg_only, int band_only) {
  tf_thor_w4a4::body_down_w4a4_sum_l2det_v162_impl(
      XSF, sf_stride, W_sfa, scale, KG, NB, band_items, band_offs, members, wts, slots, scratch_u64, M, N, num_bands,
      &tmx_fp4, &tmx_w_fp4, dyn_ctr, tpu_override, cg_only, band_only);
}

extern "C" __global__ void __launch_bounds__(256, 4)
tf_thor_i64_tile_to_bf16_zero_v162(uint64_t* __restrict__ scratch_u64, __nv_bfloat16* __restrict__ out_bf16, int row_lo,
                                   int band_rows, int col_lo, int tile_cols, int N, int do_zero) {
  tf_thor_w4a4::i64_tile_to_bf16_zero_v162_impl(scratch_u64, out_bf16, row_lo, band_rows, col_lo, tile_cols, N,
                                                do_zero);
}

// ==============================================================================================================
// V17 Beat-Spark MoE Suite (all opt-in, default OFF):
//   - tf_thor_up_w4a4_v17                (`TF_THOR_V17_MOE_UP_V2=1`): branchless 0-conflict SFPROD + L2-balanced X_q
//   - tf_thor_down_w4a4_l2{f16,pair4_f16,pair4_bf16,f32}_v17 (`TF_THOR_V17_L2_MOE_PAIR=1`): 128-bit REDG Zero-Y16 S2
//   - tf_thor_fold_l2{f16,pair4_f16,pair4_bf16,f32}_bf16_v17: coalesced 128B fold + post-STG discard.global.L2
//   - tf_thor_v17_l2_discard             (dead shared scratch 128B L2 discard)
// ==============================================================================================================
extern "C" __global__ __cluster_dims__(2, 1, 1) void __launch_bounds__(tf_thor_w4a4::W4_UP13_THREADS, 1)
tf_thor_up_w4a4_v17(const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS, int sf_stride, int slots,
                    const uint8_t* __restrict__ W_sfa, const float* __restrict__ scale, int KG, int NB,
                    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int N, float limit, int skip,
                    int n_items, const __grid_constant__ CUtensorMap tmx_fp4,
                    const __grid_constant__ CUtensorMap tmx_w_fp4, int* __restrict__ dyn_ctr, int xq_keep_rows) {
  tf_thor_w4a4::body_up_w4a4_v17_impl(XSF, XINVGS, sf_stride, slots, W_sfa, scale, KG, NB, items, counts, members,
                                      out_q, out_sf, N, limit, skip, n_items, &tmx_fp4, &tmx_w_fp4, dyn_ctr,
                                      xq_keep_rows);
}

#define TF_THOR_V17_L2VEC_DOWN(NAME, MODE) \
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(tf_thor_w4a4::W4_DN13_THREADS, 1) \
NAME(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa, \
     const float* __restrict__ scale, int KG, int NB, const int* __restrict__ band_items, \
     const int* __restrict__ band_offs, const int* __restrict__ members, const float* __restrict__ wts, \
     int slots, void* __restrict__ scratch_ptr, int M, int N, int num_bands, \
     const __grid_constant__ CUtensorMap tmx_fp4, const __grid_constant__ CUtensorMap tmx_w_fp4, \
     int* __restrict__ dyn_ctr, int tpu_override, int cg_only, int band_only, \
     const uint8_t* __restrict__ act_q_ptr, int act_q_stride, int discard_act) { \
  tf_thor_w4a4::body_down_w4a4_l2vec_v17_impl<MODE>( \
      XSF, sf_stride, W_sfa, scale, KG, NB, band_items, band_offs, members, wts, slots, scratch_ptr, M, N, \
      num_bands, &tmx_fp4, &tmx_w_fp4, dyn_ctr, tpu_override, cg_only, band_only, act_q_ptr, act_q_stride, \
      discard_act); \
}

#define TF_THOR_V17_L2VEC_FOLD(NAME, MODE) \
extern "C" __global__ void __launch_bounds__(256, 4) \
NAME(void* __restrict__ scratch_ptr, __nv_bfloat16* __restrict__ out_bf16, \
     const __nv_bfloat16* __restrict__ shared_bf16, const float* __restrict__ wts, int slots, \
     int row_lo, int band_rows, int col_lo, int tile_cols, int N, int do_zero, int do_discard) { \
  tf_thor_w4a4::fold_l2vec_bf16_v17_impl<MODE>(scratch_ptr, out_bf16, shared_bf16, wts, slots, row_lo, \
                                               band_rows, col_lo, tile_cols, N, do_zero, do_discard); \
}

TF_THOR_V17_L2VEC_DOWN(tf_thor_down_w4a4_l2f16_v17,        tf_thor_w4a4::V17_MODE_F16)
TF_THOR_V17_L2VEC_DOWN(tf_thor_down_w4a4_l2pair4_f16_v17,  tf_thor_w4a4::V17_MODE_PAIR4_F16)
TF_THOR_V17_L2VEC_DOWN(tf_thor_down_w4a4_l2pair4_bf16_v17, tf_thor_w4a4::V17_MODE_PAIR4_BF16)
TF_THOR_V17_L2VEC_DOWN(tf_thor_down_w4a4_l2f32_v17,        tf_thor_w4a4::V17_MODE_F32)

TF_THOR_V17_L2VEC_FOLD(tf_thor_fold_l2f16_bf16_v17,        tf_thor_w4a4::V17_MODE_F16)
TF_THOR_V17_L2VEC_FOLD(tf_thor_fold_l2pair4_f16_bf16_v17,  tf_thor_w4a4::V17_MODE_PAIR4_F16)
TF_THOR_V17_L2VEC_FOLD(tf_thor_fold_l2pair4_bf16_bf16_v17, tf_thor_w4a4::V17_MODE_PAIR4_BF16)
TF_THOR_V17_L2VEC_FOLD(tf_thor_fold_l2f32_bf16_v17,        tf_thor_w4a4::V17_MODE_F32)

// ==============================================================================================================
// V18 Track 1: 100% Deterministic W-Resident-SMEM 128-bit Vector L2-Folded MoE S2 (`TF_THOR_V18_MOE_S2_DET=1`):
//   - tf_thor_down_w4a4_v18_det_v4f32 + tf_thor_fold_v18_det_v4f32 (21-bit lossless exact integer REDG.F32x4)
//   - tf_thor_down_w4a4_v18_det_v4f16 + tf_thor_fold_v18_det_v4f16 (2 B/elem exact integer REDG.F16x8)
// ==============================================================================================================
#define TF_THOR_V18_DET_DOWN(NAME, MODE) \
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(tf_thor_w4a4::W4_DN13_THREADS, 1) \
NAME(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa, \
     const float* __restrict__ scale, int KG, int NB, const int* __restrict__ band_items, \
     const int* __restrict__ band_offs, const int* __restrict__ members, const float* __restrict__ wts, \
     int slots, void* __restrict__ scratch_ptr, int M, int N, int num_bands, \
     const __grid_constant__ CUtensorMap tmx_fp4, const __grid_constant__ CUtensorMap tmx_w_fp4, \
     int* __restrict__ dyn_ctr, int tpu_override, int cg_only, int band_only, \
     const uint8_t* __restrict__ act_q_ptr, int act_q_stride, int discard_act, float q_scale) { \
  tf_thor_w4a4::body_down_w4a4_v18_det_impl<MODE>( \
      XSF, sf_stride, W_sfa, scale, KG, NB, band_items, band_offs, members, wts, slots, scratch_ptr, M, N, \
      num_bands, &tmx_fp4, &tmx_w_fp4, dyn_ctr, tpu_override, cg_only, band_only, act_q_ptr, act_q_stride, \
      discard_act, q_scale); \
}

#define TF_THOR_V18_DET_FOLD(NAME, MODE) \
extern "C" __global__ void __launch_bounds__(256, 4) \
NAME(void* __restrict__ scratch_ptr, __nv_bfloat16* __restrict__ out_bf16, \
     const __nv_bfloat16* __restrict__ shared_bf16, const float* __restrict__ wts, int slots, \
     int row_lo, int band_rows, int col_lo, int tile_cols, int N, int do_zero, int do_discard, \
     int l2hot_out, float inv_q_scale) { \
  tf_thor_w4a4::fold_v18_det_bf16_impl<MODE>(scratch_ptr, out_bf16, shared_bf16, wts, slots, row_lo, \
                                             band_rows, col_lo, tile_cols, N, do_zero, do_discard, \
                                             l2hot_out, inv_q_scale); \
}

TF_THOR_V18_DET_DOWN(tf_thor_down_w4a4_v18_det_v4f32, tf_thor_w4a4::V18_DET_V4F32)
TF_THOR_V18_DET_DOWN(tf_thor_down_w4a4_v18_det_v4f16, tf_thor_w4a4::V18_DET_V4F16)
TF_THOR_V18_DET_FOLD(tf_thor_fold_v18_det_v4f32,      tf_thor_w4a4::V18_DET_V4F32)
TF_THOR_V18_DET_FOLD(tf_thor_fold_v18_det_v4f16,      tf_thor_w4a4::V18_DET_V4F16)

extern "C" __global__ void __launch_bounds__(256, 4)
tf_thor_v17_l2_discard(void* __restrict__ ptr, uint64_t n_lines_128) {
#if TF_THOR_TC
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  const uint8_t* const base = reinterpret_cast<const uint8_t*>(ptr);
  for (uint64_t i = idx; i < n_lines_128; i += stride) {
    tf_thor_w4a4::v17a_l2_discard_128(base + (i << 7));
  }
#else
  (void)ptr;
  (void)n_lines_128;
#endif
}

// ==============================================================================================================
// v13 Track V13-F4: Unified Native Pre-Packed W4A16 Decode & Medium-Batch Experts (-17.3 GiB duplicate BLK=576!)
// ==============================================================================================================
#define TF_THOR_NAT_CP16(NAME, GATED, NMAX, SW, SB, NDU, EW_, Y16) \
  extern "C" __global__ void __launch_bounds__((16 + (EW_) + 3) * 32, 1) \
      NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint8_t* __restrict__ W_sfa, \
           const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items, \
           const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N, \
           float limit, int skip, int n_items, const __grid_constant__ CUtensorMap tmx_w_fp4, \
           int* __restrict__ dyn_ctr) { \
    body_nat_w4a16<GATED, NMAX, SW, SB, NDU, EW_, Y16, false>(X, x_stride, slots, W_sfa, scale, KG, NB, items, counts, \
                                                              members, out, N, limit, skip, n_items, &tmx_w_fp4, \
                                                              nullptr, dyn_ctr); \
  }

#define TF_THOR_NAT_TMA(NAME, GATED, NMAX, SW, SB, NDU, EW_, Y16) \
  extern "C" __global__ void __launch_bounds__((16 + (EW_) + 3) * 32, 1) \
      NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint8_t* __restrict__ W_sfa, \
           const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items, \
           const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N, \
           float limit, int skip, int n_items, const __grid_constant__ CUtensorMap tmx_w_fp4, \
           const __grid_constant__ CUtensorMap tmx_x, int* __restrict__ dyn_ctr) { \
    body_nat_w4a16<GATED, NMAX, SW, SB, NDU, EW_, Y16, true>(X, x_stride, slots, W_sfa, scale, KG, NB, items, counts, \
                                                             members, out, N, limit, skip, n_items, &tmx_w_fp4, \
                                                             &tmx_x, dyn_ctr); \
  }

TF_THOR_NAT_CP16(tf_thor_up16_nat, true, 16, 8, 6, 4, 8, false)
TF_THOR_NAT_CP16(tf_thor_down16_nat, false, 16, 8, 6, 4, 8, false)
TF_THOR_NAT_CP16(tf_thor_down16_16_nat, false, 16, 8, 6, 4, 8, true)
TF_THOR_NAT_TMA(tf_thor_up32_nat, true, 32, 6, 4, 4, 4, false)
TF_THOR_NAT_TMA(tf_thor_down32_nat, false, 32, 8, 3, 4, 4, false)
TF_THOR_NAT_TMA(tf_thor_down32_16_nat, false, 32, 8, 3, 4, 4, true)
TF_THOR_NAT_TMA(tf_thor_up64_nat, true, 64, 5, 3, 2, 8, false)
TF_THOR_NAT_TMA(tf_thor_down64_nat, false, 64, 5, 3, 2, 8, false)
TF_THOR_NAT_TMA(tf_thor_down64_16_nat, false, 64, 5, 3, 2, 8, true)
