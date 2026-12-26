// The production NaN-preserving clamps under a scalar host ABI.
#include <math.h>
#define __device__
#define __forceinline__ inline
#include "common/fclamp.cuh"

extern "C" float tf_clamp_hi_host(float v, float hi) { return tf_clamp_hi(v, hi); }
extern "C" float tf_clamp_lo_hi_host(float v, float lo, float hi) { return tf_clamp_lo_hi(v, lo, hi); }

// The fminf/fmaxf forms the clamps replace, kept as the finite-input control.
extern "C" float old_clamp_hi(float v, float hi) { return fminf(v, hi); }
extern "C" float old_clamp_lo_hi(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }
