// Clean-room 0-ULP two-pass INT8-g16 QSA block selector translation unit for Flash Next / Qwen4 CUDA.
#include "flashnext_qsa_int8_common.cuh"
#include "flashnext_qsa_int8_screen.cuh"

using namespace fn_qsa_i8;

extern "C" __global__ void __launch_bounds__(128)
fn_qsa_pool_int8(const __nv_bfloat16* IKC, void* POOLED, const int* POS0, const float* W,
                 const float* INV, float eps, int R, int HALF, int RATIO) {
    flashnext_pdl::enter();
    pool_int8_body<false>(IKC, POOLED, POS0, W, INV, eps, R, HALF, RATIO, nullptr, 0, 0, Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
fn_qsa_pool_int8_media(const __nv_bfloat16* IKC, void* POOLED, const int* POS0, const float* W,
                       const float* INV, float eps, int R, int HALF, int RATIO,
                       const int* rope3, int rope_n, int rope_delta) {
    flashnext_pdl::enter();
    pool_int8_body<false>(IKC, POOLED, POS0, W, INV, eps, R, HALF, RATIO, rope3, rope_n, rope_delta, Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
fn_qsa_pool_int8_paged(const __nv_bfloat16* IKC, void* POOLED, const int* POS0, const float* W,
                       const float* INV, float eps, int R, int HALF, int RATIO, Pg pg) {
    flashnext_pdl::enter();
    pool_int8_body<true>(IKC, POOLED, POS0, W, INV, eps, R, HALF, RATIO, nullptr, 0, 0, pg);
}

extern "C" __global__ void __launch_bounds__(256)
fn_qsa_int8_scores_r1(const __nv_bfloat16* IQ, const void* POOLED, const int* POS0,
                      uint32_t* PACKED, int* ROW_NF, int NB, int RATIO, int TOP, int rows) {
    flashnext_pdl::enter();
    scores_int8_body<1, 4, false, 0>(IQ, POOLED, POS0, PACKED, ROW_NF, NB, RATIO, TOP, rows, Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
fn_qsa_int8_scores_r8(const __nv_bfloat16* IQ, const void* POOLED, const int* POS0,
                      uint32_t* PACKED, int* ROW_NF, int NB, int RATIO, int TOP, int rows) {
    flashnext_pdl::enter();
    scores_int8_tile_body<8, 4, false>(IQ, POOLED, POS0, PACKED, ROW_NF, NB, RATIO, TOP, rows, Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
fn_qsa_int8_scores_r8_paged(const __nv_bfloat16* IQ, const void* POOLED, const int* POS0,
                            uint32_t* PACKED, int* ROW_NF, int NB, int RATIO, int TOP, int rows, Pg pg) {
    flashnext_pdl::enter();
    scores_int8_tile_body<8, 4, true>(IQ, POOLED, POS0, PACKED, ROW_NF, NB, RATIO, TOP, rows, pg);
}

extern "C" __global__ void __launch_bounds__(256)
fn_qsa_int8_scores_gen(const __nv_bfloat16* IQ, const void* POOLED, const int* POS0,
                       uint32_t* PACKED, int* ROW_NF, int NB, int HI, int RATIO, int TOP, int rows) {
    flashnext_pdl::enter();
    scores_int8_gen_body(IQ, POOLED, POS0, PACKED, ROW_NF, NB, HI, RATIO, TOP, rows);
}

extern "C" __global__ void __launch_bounds__(1024)
fn_qsa_int8_compact(const uint32_t* PACKED, const int* POS0, const int* ROW_NF,
                    int* CAND_IDS, int* CAND_N, int* NKR, int* SPR, int NB, int TOP, int RATIO, int r0) {
    flashnext_pdl::enter();
    compact_int8_body(PACKED, POS0, ROW_NF, CAND_IDS, CAND_N, NKR, SPR, NB, TOP, RATIO, r0);
}

extern "C" __global__ void __launch_bounds__(128)
fn_qsa_int8_rescore(const __nv_bfloat16* IQ, const __nv_bfloat16* IKC, const float* W, const float* INV,
                    float eps, const int* CAND_IDS, const int* CAND_N, float* CAND_SC,
                    int NB, int HI, int HALF, int RATIO, int r0) {
    flashnext_pdl::enter();
    rescore_int8_body<false>(IQ, IKC, W, INV, eps, CAND_IDS, CAND_N, CAND_SC, NB, HI, HALF, RATIO, r0, nullptr, 0, 0, Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
fn_qsa_int8_rescore_media(const __nv_bfloat16* IQ, const __nv_bfloat16* IKC, const float* W, const float* INV,
                          float eps, const int* CAND_IDS, const int* CAND_N, float* CAND_SC,
                          int NB, int HI, int HALF, int RATIO, int r0,
                          const int* rope3, int rope_n, int rope_delta) {
    flashnext_pdl::enter();
    rescore_int8_body<false>(IQ, IKC, W, INV, eps, CAND_IDS, CAND_N, CAND_SC, NB, HI, HALF, RATIO, r0, rope3, rope_n, rope_delta, Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
fn_qsa_int8_rescore_paged(const __nv_bfloat16* IQ, const __nv_bfloat16* IKC, const float* W, const float* INV,
                          float eps, const int* CAND_IDS, const int* CAND_N, float* CAND_SC,
                          int NB, int HI, int HALF, int RATIO, int r0, Pg pg) {
    flashnext_pdl::enter();
    rescore_int8_body<true>(IQ, IKC, W, INV, eps, CAND_IDS, CAND_N, CAND_SC, NB, HI, HALF, RATIO, r0, nullptr, 0, 0, pg);
}

extern "C" __global__ void __launch_bounds__(256)
fn_qsa_int8_finalize(const uint32_t* PACKED, const int* CAND_IDS, const float* CAND_SC, const int* CAND_N,
                     const int* POS0, int* ROW_NF, int* IDS, int* NKR, int* SPR,
                     int NB, int IDW, int TOP, int RATIO, int r0) {
    flashnext_pdl::enter();
    finalize_int8_body<0>(PACKED, CAND_IDS, CAND_SC, CAND_N, POS0, ROW_NF, IDS, NKR, SPR, NB, IDW, TOP, RATIO, r0);
}

// Planted fault controls (contract verification ONLY; never launched in production):
extern "C" __global__ void __launch_bounds__(256)
fn_qsa_int8_scores_ctl_zero(const __nv_bfloat16* IQ, const void* POOLED, const int* POS0,
                            uint32_t* PACKED, int* ROW_NF, int NB, int RATIO, int TOP, int rows) {
    flashnext_pdl::enter();
    scores_int8_body<1, 4, false, 1>(IQ, POOLED, POS0, PACKED, ROW_NF, NB, RATIO, TOP, rows, Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
fn_qsa_int8_finalize_ctl_skip(const uint32_t* PACKED, const int* CAND_IDS, const float* CAND_SC, const int* CAND_N,
                              const int* POS0, int* ROW_NF, int* IDS, int* NKR, int* SPR,
                              int NB, int IDW, int TOP, int RATIO, int r0) {
    flashnext_pdl::enter();
    finalize_int8_body<1>(PACKED, CAND_IDS, CAND_SC, CAND_N, POS0, ROW_NF, IDS, NKR, SPR, NB, IDW, TOP, RATIO, r0);
}
