// Host-only CUDA half conversion; no CUDA SDK is needed by the source instrument.
#pragma once
#include <string.h>
static inline _Float16 __ushort_as_half(unsigned short bits) { _Float16 h; memcpy(&h, &bits, 2); return h; }
static inline float __half2float(_Float16 h) { return float(h); }
