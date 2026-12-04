// The tower's exp, erf and rsqrt on fp32 arguments, built in the tower's module so they compile as there.
#include "inkling2/vision.cl"

KERNEL(16) void probe_exp(global const float *x, global float *y, int n) {
  const int i = get_global_id(0);
  if (i < n) y[i] = exp(x[i]);
}

KERNEL(16) void probe_erf(global const float *x, global float *y, int n) {
  const int i = get_global_id(0);
  if (i < n) y[i] = erf(x[i]);
}

KERNEL(16) void probe_rsqrt(global const float *x, global float *y, int n) {
  const int i = get_global_id(0);
  if (i < n) y[i] = rsqrt(x[i]);
}
