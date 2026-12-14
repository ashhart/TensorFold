#ifndef TF_HEXAGON_QK_ROPE_KERNEL_H
#define TF_HEXAGON_QK_ROPE_KERNEL_H

#define TF_QK_ROPE_WIDTH 256
#define TF_QK_ROPE_QUERY_HEADS 8
#define TF_QK_ROPE_KEY_HEADS 2

static inline int valid_qk_rope_request(int rows, int heads, int variant, int repetitions) {
    return (rows == 1 || rows == 2) &&
           (heads == TF_QK_ROPE_QUERY_HEADS || heads == TF_QK_ROPE_KEY_HEADS) &&
           (variant == 0 || variant == 1) && repetitions >= 1 && repetitions <= 32;
}

void tf_qk_rope_serial(float *dst, const float *src, const float *weight, const float *trig, int rows, int heads);
void tf_qk_rope_grouped(float *dst, const float *src, const float *weight, const float *trig, int rows, int heads);

#endif
