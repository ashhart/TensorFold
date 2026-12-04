// Geometry shared by the shape-specialised kernels; a second shape set overrides these at nvcc time with -D.

#ifndef FLASHNEXT_NK
#define FLASHNEXT_NK 16
#endif
#ifndef FLASHNEXT_NV
#define FLASHNEXT_NV 48
#endif
#ifndef FLASHNEXT_DK
#define FLASHNEXT_DK 128
#endif
#ifndef FLASHNEXT_DV
#define FLASHNEXT_DV 128
#endif
#ifndef FLASHNEXT_TAPS
#define FLASHNEXT_TAPS 4
#endif
// hidden_size
#ifndef FLASHNEXT_DIMS
#define FLASHNEXT_DIMS 2560
#endif
// hc_count
#ifndef FLASHNEXT_STREAMS
#define FLASHNEXT_STREAMS 4
#endif
// hidden_size / 256: the hyper-connection write-back's column slices (Flash Next's 10, Qwen4's 8)
#ifndef FLASHNEXT_HC_NC
#define FLASHNEXT_HC_NC (FLASHNEXT_DIMS / 256)
#endif
