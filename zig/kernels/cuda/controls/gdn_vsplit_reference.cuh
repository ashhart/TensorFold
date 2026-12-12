#pragma once
#include "../flashnext_pdl.cuh"
#define FLASHNEXT_NK 16
#define FLASHNEXT_NV 32
#define fn_gdn_chain_tpr tf_ref_gdn_vsplit_chain
#include "../../../tests/cuda/baselines/flashnext_gdn_tpr_main.cuh.txt"
#undef fn_gdn_chain_tpr
#undef FLASHNEXT_NV
#undef FLASHNEXT_NK
#undef KREG
