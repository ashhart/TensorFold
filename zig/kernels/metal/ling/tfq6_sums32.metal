// Goes before the shared TFQ6 expert pieces: block sums in FP32, as in the dense decoders and on CUDA and HIP.
#include <metal_stdlib>
using namespace metal;

#define TFQ6_SUM4 float4

// Weights are small integers and inputs FP16, both exact in FP32.
inline float4 fma(half4 w, half4 x, float4 sum) {
    return metal::fma(float4(w), float4(x), sum);
}
