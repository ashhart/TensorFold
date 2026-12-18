// Execute the same scalar arithmetic called by the CDNA production pair and attention tile.
#define __host__
#define __device__
#include "common/bf16_pair.hpp"
extern "C" float tf_cdna_bf16_pair(float x0, float x1, float w0, float w1, float acc) {
    return tf_bf16_pair(x0, x1, w0, w1, acc);
}
