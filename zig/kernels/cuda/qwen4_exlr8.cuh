#define Q4_EXLR8_COPY __device__ __forceinline__
#define Q4_EXLR8_CONST const
#define Q4_EXLR8_WRITE
#include "../../src/families/qwen4/exlr8_jobs.h"
extern "C" __global__ void __launch_bounds__(32) q4_exlr8_jobs(const Q4Exlr8Descriptor* descriptors,const int* picks,
    Q4Exlr8Job* gu,Q4Exlr8Job* down,unsigned* members,unsigned* suh,unsigned* sv,unsigned slots) {
    q4_exlr8_select(descriptors,picks,gu,down,members,suh,sv,blockIdx.x*blockDim.x+threadIdx.x,slots);
}
