// Planted contract controls for TF_FLASHNEXT_QSA_TC_INDEX's scores (built only into fatbin_contract_controls).
#pragma once

#include "flashnext_pages.cuh"
#include "flashnext_qsa_tc.cuh"

#define TF_CTL_QSA_TC(NAME, CONTROL)                                                                             \
    extern "C" __global__ void __launch_bounds__(256) NAME(const __nv_bfloat16* IQ,                              \
        const __nv_bfloat16* POOLED, const int* POS0, float* SC, int NB, int RATIO, int TOP, int rows,           \
        int repeat) {                                                                                          \
        qsa_tc::scores_tc_body<false, CONTROL>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{}, repeat);        \
    }

TF_CTL_QSA_TC(tf_ctl_qsa_scores_tc_bad_nan, 1)
TF_CTL_QSA_TC(tf_ctl_qsa_scores_tc_bad_repeat, 2)
TF_CTL_QSA_TC(tf_ctl_qsa_scores_tc_bad_tail, 3)
TF_CTL_QSA_TC(tf_ctl_qsa_scores_tc_bad_sums, 4)
#undef TF_CTL_QSA_TC

#define TF_CTL_QSA_TC_PAGED(NAME, CONTROL)                                                                       \
    extern "C" __global__ void __launch_bounds__(256) NAME(const __nv_bfloat16* IQ,                              \
        const __nv_bfloat16* POOLED, const int* POS0, float* SC, int NB, int RATIO, int TOP, int rows,           \
        Pg pg, int repeat) {                                                                                   \
        qsa_tc::scores_tc_body<true, CONTROL>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg, repeat);           \
    }

TF_CTL_QSA_TC_PAGED(tf_ctl_qsa_scores_tc_paged_bad_nan, 1)
TF_CTL_QSA_TC_PAGED(tf_ctl_qsa_scores_tc_paged_bad_repeat, 2)
TF_CTL_QSA_TC_PAGED(tf_ctl_qsa_scores_tc_paged_bad_tail, 3)
TF_CTL_QSA_TC_PAGED(tf_ctl_qsa_scores_tc_paged_bad_sums, 4)
#undef TF_CTL_QSA_TC_PAGED
