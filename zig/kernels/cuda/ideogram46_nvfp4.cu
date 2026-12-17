// Blackwell sm_121a NVFP4 quantization, 1-pass fusions and pre-packed D=256 MXFP8 FA2 for Ideogram 4.6 dev.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include "common/reduce.cuh"
#include "common/qmm_frag.cuh"
#include "common/cp_async.cuh"
#include "common/block_scale_mma.cuh"
#include "ideogram46_nvfp4_quant.cuh"
#include "ideogram46_nvfp4_mxfp8.cuh"
#include "ideogram46_nvfp4_fused.cuh"
