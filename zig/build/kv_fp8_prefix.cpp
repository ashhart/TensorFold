// Host stand-ins for the CUDA intrinsics kv_fp8.cuh's row quantizer calls, a thread at a time.
#include <cmath>
#include <cstdint>
#define __device__
#define __forceinline__ inline
using std::isinf;
using __nv_fp8_storage_t = unsigned char;
enum __nv_saturation_t { __NV_NOSAT, __NV_SATFINITE };
enum __nv_fp8_interpretation_t { __NV_E4M3, __NV_E5M2 };
// the calling thread's warp maximum, set by the instrument before each thread runs (the butterfly's result)
static float kv_fp8_warp_max = 0.0f;
static float __shfl_xor_sync(unsigned, float, int) { return kv_fp8_warp_max; }
static void __syncthreads() {}
static float __fdiv_rn(float x, float y) { return x / y; }
static float __fmul_rn(float x, float y) { return x * y; }
// E4M3 by nearest, ties to even, subnormals kept, magnitudes past 448 (and infinities) saturated, NaN as 0x7f
static __nv_fp8_storage_t __nv_cvt_float_to_fp8(float y, __nv_saturation_t, __nv_fp8_interpretation_t) {
    if (std::isnan(y)) return 0x7f;
    const unsigned char sign = std::signbit(y) ? 0x80 : 0x00;
    const double a = std::fabs(static_cast<double>(y));
    if (a >= 448.0) return sign | 0x7e;
    if (a < 0x1p-6) return sign | static_cast<unsigned char>(std::nearbyint(a * 512.0));
    int e = 0;
    std::frexp(a, &e);
    e -= 1;
    double q = std::nearbyint((std::ldexp(a, -e) - 1.0) * 8.0);
    if (q == 8.0) { e += 1; q = 0.0; }
    const int code = ((e + 7) << 3) | static_cast<int>(q);
    return sign | static_cast<unsigned char>(code > 0x7e ? 0x7e : code);
}
