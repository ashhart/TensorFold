// Blackwell sm_121a NVFP4 PTX quantization, 1-pass fusions, BF16 FA2 and pre-packed MXFP8 FA2 kernels.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include "common/reduce.cuh"
#include "common/qmm_frag.cuh"
#include "common/cp_async.cuh"
#include "common/block_scale_mma.cuh"
#include "qwen_image_nvfp4_quant.cuh"
#include "qwen_image_nvfp4_fa2.cuh"
#include "qwen_image_nvfp4_fused.cuh"
#include "qwen_image_nvfp4_mxfp8.cuh"
