// Decode-sized FP4 columns share input staging; every column keeps the parent's K16 operations.
#define TF_QMMF_FP4_WIDE(F32, CLUSTER) \
template __global__ void qmmf_kernel<FP4, 16, 128, 1, 4, 4, F32, CLUSTER, false>( \
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, \
    float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
TF_QMMF_FP4_WIDE(false, false)
TF_QMMF_FP4_WIDE(false, true)
TF_QMMF_FP4_WIDE(true, false)
TF_QMMF_FP4_WIDE(true, true)
#undef TF_QMMF_FP4_WIDE
static_assert(Tile<FP4, 16, 128, 1, 4, 4>::SMEM == tf_qmmf_wide_layout::shared_bytes, "FP4 wide scratch");
