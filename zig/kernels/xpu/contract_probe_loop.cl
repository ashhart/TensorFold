// The loop's exp, rsqrt and tanh on fp32 arguments, built in the loop's module so they compile as there.
#include "inkling2/loop.cl"

KERNEL(16) void probe_exp(global const float *x, global float *y, int n) {
  const int i = get_global_id(0);
  if (i < n) y[i] = exp(x[i]);
}

KERNEL(16) void probe_rsqrt(global const float *x, global float *y, int n) {
  const int i = get_global_id(0);
  if (i < n) y[i] = rsqrt(x[i]);
}

KERNEL(16) void probe_tanh(global const float *x, global float *y, int n) {
  const int i = get_global_id(0);
  if (i < n) y[i] = tanh(x[i]);
}

KERNEL(16) void probe_tanh4(global const float *x, global float *y, int n) {
  const int i = get_global_id(0);
  if (4 * i + 3 < n) vstore4(tanh(vload4(i, x)), i, y);
}
