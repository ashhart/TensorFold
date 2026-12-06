// exlr8_jobs.h on the host, one call a slot as the CUDA kernel runs one thread a slot; no CUDA SDK or device.
#define INK2_EXLR8_FN static inline
#define INK2_EXLR8_CONST const
#define INK2_EXLR8_WRITE
#include "../../kernels/metal/inkling2/exlr8_jobs.h"
static_assert(sizeof(Ink2Exlr8Job) == 48, "the core's Job is twelve u32");
static_assert(sizeof(Ink2Exlr8Descriptor) == 36 * 48 + 8, "exlr8_jobs.zig Descriptor");
extern "C" void ink2_exlr8_jobs_host(const Ink2Exlr8Descriptor* d, const int* picks, unsigned experts, Ink2Exlr8Job* gu,
                                     Ink2Exlr8Job* down, unsigned* members, unsigned* suh, unsigned* sv, unsigned slots) {
  for (unsigned i = 0; i < slots; ++i) ink2_exlr8_select(d, picks, experts, gu, down, members, suh, sv, i, slots);
}
