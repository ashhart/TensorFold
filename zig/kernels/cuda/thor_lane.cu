// Thor (sm_110) prompt-row dense lane: the lane matmul's packed weights (qmmf.zig's MXFP8 and BF16 modes) back to
// row-major bf16 [n, k], exactly, so prompt passes multiply them on cuBLASLt's tcgen05 kernels (thor_lane.zig).
// MXFP8: an e4m3 code times its UE8M0 group-32 scale (a power of two) has at most four significant bits, so the bf16
// value is the exact product. BF16: the packed words are the checkpoint's own bits, only moved.

#include <cuda_bf16.h>
#include <stdint.h>

namespace thor_lane {

constexpr int G = 64;  // qmmf.group: inputs a packed k tile holds

// fp8.zig kin(): the k of byte `b` of `lane` inside a k32 half step.
__device__ __forceinline__ int kin(int lane, int b) {
    const int p = 16 * (b / 4) + 4 * (lane % 4) + b % 4;
    return 16 * (p / 16) + 2 * ((p % 16) / 4) + p % 2 + 8 * ((p % 4) / 2);
}

// e4m3fn (OCP) times 2^(e - 127), exact in fp32 and in bf16; e = 255 or the NaN code give NaN.
__device__ __forceinline__ float mx(uint32_t code, uint32_t e) {
    const uint32_t ex = (code >> 3) & 0xFu, man = code & 7u;
    float v;
    if (ex == 0) v = ldexpf(static_cast<float>(man), -9);
    else if (ex == 15 && man == 7) v = __int_as_float(0x7fc00000);
    else v = ldexpf(static_cast<float>(8 + man), static_cast<int>(ex) - 10);
    if (e == 255) v = __int_as_float(0x7fc00000);
    else v = ldexpf(v, static_cast<int>(e) - 127);
    return (code & 0x80u) ? -v : v;
}

}  // namespace thor_lane

// codes [npad/64][k/64][8][32][2][8] (fp8.packCodes), scales [npad/64][k/64][64][2] (mxfp8.packScales) -> out [n, k].
// One thread a packed 8-byte run (one row, eight k of one half step); rows past n are padding and skipped.
extern "C" __global__ void __launch_bounds__(256) tf_thor_lane_unpack_mxfp8(const uint8_t* __restrict__ codes,
                                                                          const uint8_t* __restrict__ scales,
                                                                          __nv_bfloat16* __restrict__ out, int n, int k,
                                                                          long long runs) {
    using namespace thor_lane;
    const int kg = k / G;
    for (long long r = blockIdx.x * (long long)blockDim.x + threadIdx.x; r < runs; r += (long long)gridDim.x * blockDim.x) {
        const int h = static_cast<int>(r % 2);
        const int lane = static_cast<int>((r / 2) % 32);
        const int a = static_cast<int>((r / 64) % 8);
        const long long tg = r / 512;  // t * kg + g
        const int g = static_cast<int>(tg % kg);
        const long long t = tg / kg;
        const long long row = t * 64 + a * 8 + lane / 4;
        if (row >= n) continue;
        const uint2 w = reinterpret_cast<const uint2*>(codes)[r];
        const uint32_t e = scales[((tg * 64) + (row % 64)) * 2 + h];
        __nv_bfloat16* o = out + row * k + g * G + h * 32;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t byte = ((b < 4 ? w.x : w.y) >> (8 * (b % 4))) & 0xFFu;
            o[kin(lane, b)] = __float2bfloat16_rn(mx(byte, e));
        }
    }
}

// packed [npad/64][k/64][8][4][32][4] (qmmf.packBf16) -> out [n, k]; one thread a packed 4-value run (one row).
extern "C" __global__ void __launch_bounds__(256) tf_thor_lane_unpack_bf16(const uint16_t* __restrict__ packed,
                                                                         uint16_t* __restrict__ out, int n, int k,
                                                                         long long runs) {
    using namespace thor_lane;
    const int kg = k / G;
    for (long long r = blockIdx.x * (long long)blockDim.x + threadIdx.x; r < runs; r += (long long)gridDim.x * blockDim.x) {
        const int lane = static_cast<int>(r % 32);
        const int kt = static_cast<int>((r / 32) % 4);
        const int jj = static_cast<int>((r / 128) % 8);
        const long long tg = r / 1024;
        const long long row = (tg / kg) * 64 + jj * 8 + lane / 4;
        if (row >= n) continue;
        const uint2 w = reinterpret_cast<const uint2*>(packed)[r];
        uint16_t* o = out + row * k + (tg % kg) * G + kt * 16 + 2 * (lane % 4);
        o[0] = static_cast<uint16_t>(w.x & 0xFFFFu);  // e = 0
        o[1] = static_cast<uint16_t>(w.x >> 16);      // e = 1
        o[8] = static_cast<uint16_t>(w.y & 0xFFFFu);  // e = 2
        o[9] = static_cast<uint16_t>(w.y >> 16);      // e = 3
    }
}
