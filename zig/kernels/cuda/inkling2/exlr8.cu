// Inkling 2 Mini's EXLR8 job selection: the family header's integer copies, one thread a slot (no float work).
#define INK2_EXLR8_FN __device__ __forceinline__
#define INK2_EXLR8_CONST const
#define INK2_EXLR8_WRITE
#include "../../metal/inkling2/exlr8_jobs.h"
extern "C" __global__ void __launch_bounds__(32) tf_ink2_exlr8_jobs(const Ink2Exlr8Descriptor* descriptors, const int* picks,
                                                                    unsigned experts, Ink2Exlr8Job* gu, Ink2Exlr8Job* down,
                                                                    unsigned* members, unsigned* suh, unsigned* sv, unsigned slots) {
  ink2_exlr8_select(descriptors, picks, experts, gu, down, members, suh, sv, blockIdx.x * blockDim.x + threadIdx.x, slots);
}
