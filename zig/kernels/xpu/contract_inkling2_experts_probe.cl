// The card's own native exp, divide and reciprocal as the experts' activation takes them
#include "experts_common.h"
#define PROBE(NAME, EXPR)                                                                                        \
  __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16, 1, 1))) kernel void NAME( \
      global const float *x, global float *y, int n) {                                                           \
    const int i = get_global_id(0);                                                                              \
    if (i < n) {                                                                                                 \
      const float a = x[i];                                                                                      \
      y[i] = EXPR;                                                                                               \
    }                                                                                                            \
  }
// tanh_fast: past |a| 0.25 its native_exp(2 a) and the native divide of (t - 1, t + 1)
PROBE(probe_tanh, tanh_fast(a))
PROBE(probe_sigmoid, sigmoid(a))
PROBE(probe_div4, a / 4.0f)
PROBE(probe_div25, a / 25.0f)
