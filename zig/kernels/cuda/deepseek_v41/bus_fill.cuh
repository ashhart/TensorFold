// TF_DSV41_BUS_PIECES: weight spans read into L2 with few pieces on their way; writes nothing.

#pragma once
#include <cstdint>

namespace dsv41_bus {

__device__ __forceinline__ uint64_t now_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void wait_until(uint64_t due) {
    while (true) {
        const uint64_t t = now_ns();
        if (t >= due) return;
        const uint64_t left = due - t;
        __nanosleep(static_cast<unsigned>(left > 2000u ? 1000u : (left > 64u ? left / 2u : 32u)));
    }
}

__device__ __forceinline__ void ask(const uint8_t* p, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
#else
    for (uint32_t o = 0; o < bytes; o += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
#endif
}

__device__ __forceinline__ uint32_t word(const uint8_t* p) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
#else
    r = *reinterpret_cast<const volatile uint32_t*>(p);
#endif
    return r;
}

}  // namespace dsv41_bus

// table: n rows of int64 (address, bytes): 16-byte aligned addresses, byte counts multiples of 16, in the order of use
extern "C" __global__ void __launch_bounds__(32)
dsv41_bus_fill(const int64_t* __restrict__ table, int n, uint32_t chunk, uint64_t lead_ns, uint64_t ns_per_piece) {
    if (threadIdx.x != 0) return;
    const uint32_t c = blockIdx.x, g = gridDim.x;
    const uint64_t t0 = dsv41_bus::now_ns();
    const uint8_t* last = nullptr;                        // the last word of this block's piece before
    uint32_t k0 = 0;                                      // the row's first piece, counted over the table
    for (int s = 0; s < n; ++s) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(table[2 * s]));
        const uint32_t bytes = static_cast<uint32_t>(table[2 * s + 1]), pieces = (bytes + chunk - 1) / chunk;
        if (!p || bytes < 4) {
            k0 += pieces;
            continue;
        }
        for (uint32_t i = (c + g - k0 % g) % g; i < pieces; i += g) {
            const uint64_t due = (uint64_t)(k0 + i) * ns_per_piece;
            // one nanosecond of the word read: the request cannot leave before that word is in
            const uint64_t got = last ? dsv41_bus::word(last) & 1u : 0u;
            dsv41_bus::wait_until(t0 + (due < lead_ns ? due : lead_ns) + got);
            const uint32_t off = i * chunk, len = bytes - off < chunk ? bytes - off : chunk;
            if (len < 4) continue;
            dsv41_bus::ask(p + off, len);
            last = p + off + len - 4;
        }
        k0 += pieces;
    }
}
