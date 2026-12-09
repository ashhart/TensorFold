#ifndef TF_QPROJ_REQUEST_H
#define TF_QPROJ_REQUEST_H

#include "qproj_kernel.h"

static inline int valid_qproj_request(int rows, int variant, int repetitions) {
    return (rows == 1 || rows == 2) && (variant == 0 || variant == 1) &&
           repetitions >= 1 && repetitions <= 32;
}

static inline int qproj_columns_for_weight(int bytes) {
    switch (bytes) {
    case TF_QPROJ_WEIGHT_BYTES: return TF_QPROJ_COLUMNS;
    case TF_KVPROJ_WEIGHT_BYTES: return TF_KVPROJ_COLUMNS;
    default: return 0;
    }
}

#endif
