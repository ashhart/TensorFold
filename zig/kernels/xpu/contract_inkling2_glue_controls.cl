// Planted faults for the Inkling 2 glue contract: one -DFAULT_x builds the product glue with a single rule changed.
#ifdef FAULT_SUM
#define SUM_AT(i, n) ((i) == (n) - 1 ? 0 : (i))
#endif
#ifdef FAULT_ROUND
#define OUT_BF(x) ((ushort)(as_uint(x) >> 16))
#define BFR_Y(y) (y)
#endif
#ifdef FAULT_RECIP
#define DIV_BY(v, d) ((v) * (1.0f / (d)))
#endif
#ifdef FAULT_TIE
#define BETTER(v, i, bv, bi) ((v) > (bv) || ((v) == (bv) && (i) > (bi)))
#endif
#ifdef FAULT_SLICE
#define SLICE_AT(i, n) ((i) == (n) - 1 ? 0 : (i))
#endif
#ifdef FAULT_FOLD
#define SLICE_AT(i, n) ((n) - (i))
#endif
#ifdef FAULT_MATH
#define exp(x) (exp(x) * 1.0000002f)
#define rsqrt(x) (1.0f / native_sqrt(x))
#define tanh(x) (tanh(x) * 1.0000003f)
#endif
#include "inkling2/glue.cl"
