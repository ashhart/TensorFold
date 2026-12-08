#ifndef TF_HEXAGON_GUARDED_BUFFER_H
#define TF_HEXAGON_GUARDED_BUFFER_H

#include <stddef.h>
#include <string.h>

#define GUARD_BYTES 32
#define GUARD_BYTE 0xa7

static inline float *guarded_buffer(unsigned char *memory, size_t bytes) {
    unsigned char *data = memory + GUARD_BYTES;
    memset(memory, GUARD_BYTE, GUARD_BYTES);
    memset(data + bytes, GUARD_BYTE, GUARD_BYTES);
    return (float *)data;
}

static inline int guards_intact(const float *data, size_t bytes) {
    const unsigned char *begin = (const unsigned char *)data - GUARD_BYTES;
    const unsigned char *end = (const unsigned char *)data + bytes;
    for (int i = 0; i < GUARD_BYTES; ++i) {
        if (begin[i] != GUARD_BYTE || end[i] != GUARD_BYTE) {
            return 0;
        }
    }
    return 1;
}

#endif
