// The card's own log and rsqrt on fp32 arguments, in a separate image that includes the attention source.
#include "inkling2/attention.cl"
#define PROBE(NAME, EXPR)                                                                                                    \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16, 1, 1))) kernel void NAME(     \
      global const float *x, global float *y, int n) {                                                                       \
    const int i = get_global_id(0);                                                                                          \
    if (i < n) y[i] = EXPR;                                                                                                  \
  }
PROBE(probe_log, log(x[i]))
PROBE(probe_rsqrt, rsqrt(x[i]))
