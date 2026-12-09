#ifndef TF_QPROJ_REQUEST_H
#define TF_QPROJ_REQUEST_H

static inline int valid_qproj_request(int rows, int variant, int repetitions) {
    return (rows == 1 || rows == 2) && (variant == 0 || variant == 1) &&
           repetitions >= 1 && repetitions <= 32;
}

#endif
