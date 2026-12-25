// Volta (sm_70) opt-in FP16 Tensor Core (mma.m8n8k4) FlashNext attention chunk kernels (TF_CUDA_VOLTA_FP16=1).
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "flashnext_pdl.cuh"

using namespace tf_glue;

namespace fn_attn {

constexpr int TK = 32;
constexpr int HD = 256;
constexpr int QR = 16;

#include "flashnext_pages.cuh"

}  // namespace fn_attn

#include "flashnext_attn_sm70_tc.cuh"

using namespace fn_attn;

extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks(
    const __nv_bfloat16* Q, const __nv_bfloat16* KC, const __nv_bfloat16* VC, const int* POS0,
    float* PO, float* PM, float* PL, const int* IDS, const int* NKR, const int* SPR,
    int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA) {
    flashnext_pdl::enter();
    attn_chunks_vtc<1, false, false, false>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA, Pg{});
}

extern "C" __global__ void __launch_bounds__(128) fn_attn_fused(
    const __nv_bfloat16* Q, const __nv_bfloat16* KC, const __nv_bfloat16* VC, const int* POS0,
    float* OUT, const int* IDS, const int* NKR, const int* SPR,
    int H, int HK, int G, int CH, float SCALE, int IDW, int QSA) {
    flashnext_pdl::enter();
    attn_chunks_vtc<1, true, true, false>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, IDW, QSA, Pg{});
}

extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks_one(
    const __nv_bfloat16* Q, const __nv_bfloat16* KC, const __nv_bfloat16* VC, const int* POS0,
    float* PO, float* PM, float* PL, const int* IDS, const int* NKR, const int* SPR,
    int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA) {
    flashnext_pdl::enter();
    attn_chunks_vtc<1, true, false, false>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA, Pg{});
}

extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks_ahead(
    const __nv_bfloat16* Q, const __nv_bfloat16* KC, const __nv_bfloat16* VC, const int* POS0,
    float* PO, float* PM, float* PL, const int* IDS, const int* NKR, const int* SPR,
    int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA) {
    flashnext_pdl::enter();
    attn_chunks_vtc<2, false, false, false>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA, Pg{});
}

extern "C" __global__ void __launch_bounds__(128) fn_attn_fused_paged(
    const __nv_bfloat16* Q, const __nv_bfloat16* KC, const __nv_bfloat16* VC, const int* POS0,
    float* OUT, const int* IDS, const int* NKR, const int* SPR,
    int H, int HK, int G, int CH, float SCALE, int IDW, int QSA, Pg pg) {
    flashnext_pdl::enter();
    attn_chunks_vtc<1, true, true, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, IDW, QSA, pg);
}

extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks_one_paged(
    const __nv_bfloat16* Q, const __nv_bfloat16* KC, const __nv_bfloat16* VC, const int* POS0,
    float* PO, float* PM, float* PL, const int* IDS, const int* NKR, const int* SPR,
    int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA, Pg pg) {
    flashnext_pdl::enter();
    attn_chunks_vtc<1, true, false, true>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA, pg);
}

extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks_ahead_paged(
    const __nv_bfloat16* Q, const __nv_bfloat16* KC, const __nv_bfloat16* VC, const int* POS0,
    float* PO, float* PM, float* PL, const int* IDS, const int* NKR, const int* SPR,
    int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA, Pg pg) {
    flashnext_pdl::enter();
    attn_chunks_vtc<2, false, false, true>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA, pg);
}
