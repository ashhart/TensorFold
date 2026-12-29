// boundary_kernel's fn in 12 bits (TF_DSV41_PACK12): the same values laid in shared memory at the same places.
#pragma once
#include "pack12.cuh"

constexpr int PACKED = 4;                                    // added to COLL: fn is packed

// a CTA's tile (pack12.zig): `lines` lines of 128 bytes, then a thread's 3 x 8 values in 9 words (16 + 16 + 4 bytes)
struct PackedFn {
    uint4 v0, v1;
    uint32_t v2;
    uint32_t low;                                            // what kinds m, m + 8 and m + 16 count from, a byte each
    uint32_t odd;                                            // no code reaches it: BF16 << 16 | 128 kind + column

    __device__ __forceinline__ void ask(const Args& a, int j, int b, int t) {
        const char* at = static_cast<const char*>(a.fn) + static_cast<size_t>(j * NB + b) * (128 * a.lines + 36 * NT);
        low = tf_common::ld_nc32(at + (t >> 4) * 4);
        odd = t < 32 * a.lines - 8 ? tf_common::ld_nc32(at + 32 + t * 4) : 0xffffu;
        at += 128 * a.lines;
        v0 = ld_stream(at + t * 16);
        v1 = ld_stream(at + (NT + t) * 16);
        v2 = tf_common::ld_nc32(at + 2 * NT * 16 + t * 4);
    }
    __device__ __forceinline__ void lay(uint16_t* fns, int t) const {
        const uint32_t w[9] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2};
#pragma unroll
        for (int i = 0; i < 3; ++i)
            reinterpret_cast<uint4*>(fns)[((t >> 4) + 8 * i) * (PB / 8) + (t & 15)] =
                dsv41_p12::bf16x8(w[3 * i], w[3 * i + 1], w[3 * i + 2], ((low >> (8 * i)) & 255u) * 0x00800080u);
        __syncthreads();                                     // the odd values go over what their codes gave
        const uint32_t at = odd & 0xffffu;
        if (at < NMIX * CB) fns[(at >> 7) * PB + (at & 127)] = static_cast<uint16_t>(odd >> 16);
    }
};

// how many of a packed mixer's values, laid down as boundary_kernel lays them, are not the BF16 mixer's bit for bit
extern "C" __global__ void __launch_bounds__(NT)
tf_dsv41_mhc_pack12_check(const uint16_t* fn16, const void* packed, int* bad, int lines) {
    __shared__ __align__(16) uint16_t fns[NMIX * PB];
    const int b = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    Args a{};
    a.fn = packed;
    a.lines = lines;
    PackedFn fn;
    fn.ask(a, j, b, t);
    fn.lay(fns, t);
    __syncthreads();
    int lost = 0;
    for (int i = t; i < NMIX * CB; i += NT) {
        const long long at = static_cast<long long>(i >> 7) * 4 * D + j * D + b * CB + (i & 127);
        lost += fns[(i >> 7) * PB + (i & 127)] != fn16[at];
    }
    if (lost) atomicAdd(bad, lost);
}
