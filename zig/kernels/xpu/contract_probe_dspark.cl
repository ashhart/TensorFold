// The DSpark kernels' exp, exp2, cos, sin, rsqrt and tanh on fp32 arguments, built in their module.
#include "inkling2/dspark.cl"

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

KERNEL(16) void probe_exp2(global const float *x, global float *y, int n) {
  const int i = get_global_id(0);
  if (i < n) y[i] = exp2(x[i]);
}

KERNEL(16) void probe_cos(global const float *x, global float *y, int n) {
  const int i = get_global_id(0);
  if (i < n) y[i] = cos(x[i]);
}

KERNEL(16) void probe_sin(global const float *x, global float *y, int n) {
  const int i = get_global_id(0);
  if (i < n) y[i] = sin(x[i]);
}
