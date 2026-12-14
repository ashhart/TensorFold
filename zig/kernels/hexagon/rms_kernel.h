#ifndef TF_RMS_KERNEL_H
#define TF_RMS_KERNEL_H

// Finite FP32 rows share one gain vector. The input and output can be disjoint or identical.
void tf_rms_serial(float *dst, const float *src, const float *weight, int rows, int width, float epsilon);
void tf_rms_grouped(float *dst, const float *src, const float *weight, int rows, int width, float epsilon);

#endif
