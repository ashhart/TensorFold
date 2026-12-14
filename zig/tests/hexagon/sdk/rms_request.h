#ifndef TF_RMS_REQUEST_H
#define TF_RMS_REQUEST_H

#include <stdint.h>
#include <string.h>

static inline int valid_rms_request(int rows, int width, float eps, int variant, int repetitions) {
    uint32_t eps_bits;
    memcpy(&eps_bits, &eps, sizeof(eps_bits));
    return (rows == 1 || rows == 2) && width == 2560 && (variant == 0 || variant == 1) &&
           repetitions >= 1 && repetitions <= 2000 && eps_bits > 0 && eps_bits < UINT32_C(0x7f800000);
}

#endif
