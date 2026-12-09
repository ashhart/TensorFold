#ifndef TF_QPROJ_KERNEL_H
#define TF_QPROJ_KERNEL_H

enum {
    TF_QPROJ_WIDTH = 2560,
    TF_QPROJ_COLUMNS = 2048,
    TF_KVPROJ_COLUMNS = 512,
    TF_QPROJ_BLOCK = 32,
    TF_QPROJ_BLOCK_BYTES = 18,
    TF_QPROJ_COLUMN_BYTES = (TF_QPROJ_WIDTH / TF_QPROJ_BLOCK) * TF_QPROJ_BLOCK_BYTES,
    TF_QPROJ_WEIGHT_BYTES = TF_QPROJ_COLUMNS * TF_QPROJ_COLUMN_BYTES,
    TF_KVPROJ_WEIGHT_BYTES = TF_KVPROJ_COLUMNS * TF_QPROJ_COLUMN_BYTES,
};

// Check the scales in a validated packed matrix of either supported width.
int tf_qproj_weights_finite(const unsigned char *weight, int bytes);

// Use disjoint buffers, one or two contiguous FP32 rows, and round-to-nearest, ties-to-even.
void tf_qproj_serial(float *dst, const float *src, const unsigned char *weight, int rows);
void tf_qproj_grouped(float *dst, const float *src, const unsigned char *weight, int rows);
void tf_kvproj_serial(float *dst, const float *src, const unsigned char *weight, int rows);
void tf_kvproj_grouped(float *dst, const float *src, const unsigned char *weight, int rows);

#endif
