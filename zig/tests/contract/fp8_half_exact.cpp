#include "fp8_half_exact.h"

extern "C" bool tf_test_fp8_half_exact(unsigned int bits) {
    return tf_fp8_half_exact(bits);
}
