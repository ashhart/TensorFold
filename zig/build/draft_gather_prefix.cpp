#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define __global__
#define __restrict__
using __nv_bfloat16=uint16_t;
struct alignas(16) uint4 { unsigned x,y,z,w; };
struct Index { int x,y,z; };
static Index blockIdx,threadIdx,blockDim;
