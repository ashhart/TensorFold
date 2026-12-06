// Test-only old/new FP8 instruction comparison on the same register fragments; no serving kernel uses this image.
#include <cuda_runtime.h>
#include <stdint.h>
#include "mma4.cuh"
#include "common/tfq5_mma.cuh"

struct Fragment { uint32_t a[4], b[2], acc[4]; };
static_assert(sizeof(Fragment) == 40, "Zig/CUDA fragment ABI");

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
__device__ __forceinline__ void plain(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

extern "C" __global__ __launch_bounds__(128)
void tf_fp8_mma_exact(const Fragment* input, Fragment* echo, uint32_t* out, uint32_t* info, int count, int flip) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int item = thread / 32, lane = thread % 32;
    if (item >= count) return; // every lane of an inactive warp leaves before any MMA
    const Fragment f = input[thread];
    echo[thread] = f;
    float old[4], ck[4], tfq5[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) old[j] = ck[j] = tfq5[j] = __uint_as_float(f.acc[j]);
    int stage = 0;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        plain(old, f.a, f.b);
        mma4::mma_fp8(ck, f.a, f.b[0], f.b[1]);
        tf_tfq5_mma::mma_e4m3_v(tfq5, f.a, f.b);
        if (step == 2) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int at = (stage * count + item) * 128 + lane * 4 + j;
            out[at] = __float_as_uint(old[j]);
            out[3 * count * 128 + at] = __float_as_uint(ck[j]) ^ (flip && at == 0 ? 1u : 0u);
            out[6 * count * 128 + at] = __float_as_uint(tfq5[j]);
        }
        ++stage;
    }
    if (thread == 0) {
        info[0] = 0x59880000u | __CUDA_ARCH__;
        info[1] = count;
        info[2] = blockDim.x;
        info[3] = flip;
    }
#else
    if (blockIdx.x == 0 && threadIdx.x == 0) info[0] = 0;
#endif
}
