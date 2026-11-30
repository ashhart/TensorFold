// The glue's exp, rsqrt and soft cap expression on fp32 arguments, built in the glue's module so they compile as there.
#include "inkling2/glue.cl"

KERNEL(16) void probe_exp(global const float *x, global float *y, int n) {
  const int i = get_global_id(0);
  if (i < n) y[i] = exp(x[i]);
}

KERNEL(16) void probe_rsqrt(global const float *x, global float *y, int n) {
  const int i = get_global_id(0);
  if (i < n) y[i] = rsqrt(x[i]);
}

KERNEL(16) void probe_softcap(global const float *x, global float *y, int n, float cap) {
  const int i = get_global_id(0);
  if (i < n) y[i] = tanh(x[i] / cap) * cap;
}
