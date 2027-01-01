// Planted faults of the Inkling 2 prep contract: ink2_prep with one builtin swapped, the rest the served kernel's.
#ifdef FAULT_RSQRT
#define rsqrt(x) (rsqrt(x) * 1.0001f)
#endif
#ifdef FAULT_SQRT
#define sqrt(x) (sqrt(x) * 1.0001f)
#endif
#include "inkling2/attention.cl"
