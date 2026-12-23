// The macro bodies `core/weight_only.h` and `core/hc_activation.h` expect, as their own Metal kernels define them.
#define TF_INLINE inline
#define TF_DATA device
#define TF_INDEX ulong
#define TF_FROM_BITS as_type<float>
#define TF_TO_BITS as_type<uint>
#define TF_LDEXP ldexp
#define TF_FMA fma
#define TF_HALF(bits) float(as_type<half>(ushort(bits)))
static inline float utq_sigmoid(float x) {
    const float e = metal::precise::exp(-metal::abs(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}
static inline float utq_silu(float x) {
    const float e = metal::precise::exp(-metal::abs(x));
    return (x < 0.0f ? x * e : x) / (1.0f + e);
}
#define TF_HC_EXP metal::precise::exp
#define TF_HC_SIGMOID utq_sigmoid
#define TF_HC_SILU utq_silu
