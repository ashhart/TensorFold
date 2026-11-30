// Planted faults of the Inkling 2 prep contract: ink2_prep with one builtin swapped, the rest the served kernel's.
#ifdef FAULT_RSQRT
#define rsqrt(x) (1.0f / native_sqrt(x))
#endif
#ifdef FAULT_SQRT
#define sqrt(x) native_sqrt(x)
#endif
#include "inkling2/attention.cl"
