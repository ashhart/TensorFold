// Planted faults for the Inkling 2 loop contract: one -DFAULT_x builds the product loop with a single rule changed.
#ifdef FAULT_SUM
#define SUM_AT(i, n) ((i) == (n) - 1 ? 0 : (i))
#endif
#ifdef FAULT_PART
#define PART_AT(p) ((p) == 0 ? 11 : (p) == 11 ? 0 : (p))
#endif
#ifdef FAULT_BLOCK
#define J_AT(j) (3 - (j))
#endif
#ifdef FAULT_ROUND
#define BF_OUT(x) ((ushort)(as_uint(x) >> 16))
#endif
#ifdef FAULT_RECIP
#define DIV_BY(v, d) ((v) * (1.0f / (d)))
#endif
#ifdef FAULT_SCORE
#define SCORE(dot, r, s) ((dot) * ((r) * (s)))
#endif
#ifdef FAULT_STATE
#define STATE_AT(j, n) ((n) - 1 - (j))
#endif
#ifdef FAULT_TERM
#define TERM(w, x, r) (((w) * (x)) * (r))
#endif
#ifdef FAULT_MATH
#define exp(x) (exp(x) * 1.0000002f)
#define rsqrt(x) (1.0f / native_sqrt(x))
#define TANH(x) (tanh(x) * 1.0000003f)
#endif
#ifdef FAULT_CR0
// the gate down as it was: the 1/rms of m by an integer divide of its stride, the inputs packed in software
#define RM_AT(g, ms, C, rows, row) ((long)(g) * ((ms) / (C)) + (row))
static inline int8 soft_pack16(float16 v, float r) {
  const uint16 u = as_uint16(v * r);
  const int16 nan = (u & 0x7fffffffu) > 0x7f800000u;
  const uint16 b = select((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u, (u | 0x400000u) & 0xffff0000u, nan);
  return as_int8((b.even >> 16) | b.odd);
}
#define PACK16(v, r) soft_pack16(v, r)
#endif
#include "inkling2/loop.cl"
