// Planted faults for the Inkling 2 DSpark contract: one -DFAULT_x builds the kernels with a single rule changed.
#ifdef FAULT_SUM
#define SG_AT(i, n) ((n) - 1 - (i))
#endif
#ifdef FAULT_ADD
#define ADD_OUT(x) ((ushort)(as_uint(x) >> 16))
#endif
#ifdef FAULT_SILU
#define SILU_R(v) (v)
#endif
#ifdef FAULT_GATE
#define ONE_MINUS(g) (1.0f - (g))
#endif
#ifdef FAULT_TIE
#define BETTER(v, i, bv, bi) ((v) > (bv) || ((v) == (bv) && (i) > (bi)))
#endif
#ifdef FAULT_MERGE
#define SPLIT_AT(s, n) ((n) - 1 - (s))
#endif
#ifdef FAULT_MATH
#define exp(x) (exp(x) * 1.0001f)
#define rsqrt(x) (rsqrt(x) * 1.0001f)
#define tanh(x) (tanh(x) * 1.0001f)
#define cos(x) (cos(x) * 1.0001f)
#define sin(x) (sin(x) * 1.0001f)
#endif
#include "inkling2/dspark.cl"
