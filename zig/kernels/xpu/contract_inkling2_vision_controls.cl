// Planted faults for the Inkling 2 tower contract: one -DFAULT_x builds the product tower with a single rule changed.
#ifdef FAULT_KBLOCK
#define K_AT(i, n) ((n) - 1 - (i))
#endif
#ifdef FAULT_ROUND
#define OUT_BF(x) ((ushort)(as_uint(x) >> 16))
#endif
#ifdef FAULT_SUM
#define SUM_AT(i, n) ((i) == (n) - 1 ? 0 : (i))
#endif
#ifdef FAULT_SCORE
#define D_AT(i, n) ((n) - 1 - (i))
#endif
#ifdef FAULT_SIGN
#define PAIR_SIGN(odd) 1.0f
#endif
#ifdef FAULT_MERGE
#define MERGE_BF(x) ((ushort)(as_uint(x) >> 16))
#endif
#ifdef FAULT_POS
#define POS_BF(x) (x)
#endif
#include "inkling2/vision.cl"
