// Copyright 2026 Maharajahu. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace tf_bytehinge {
constexpr unsigned width = 5120;
constexpr unsigned groups = width / 8;
struct Descriptor { uint32_t offset16, info; };
struct alignas(16) Words { uint16_t x[8]; };
struct alignas(8) Bytes { uint8_t x[8]; };
constexpr unsigned tag_shift = 30;
constexpr unsigned count_mask = (1u << tag_shift) - 1;

__device__ __forceinline__ unsigned bits(unsigned tag) { return tag == 1 ? 3 : 4; }
__device__ __forceinline__ unsigned base(unsigned tag) { return tag == 1 ? 115 : 108; }

// A raw row is copied directly. A packed row holds sign/mantissas, exponent planes and (column, BF16 bits) exceptions.
extern "C" __global__ void __launch_bounds__(256) bh_embed_pack(
    const Words* raw, uint8_t* heap, const Descriptor* desc, uint32_t first, unsigned* errors) {
    const Descriptor d = desc[first + blockIdx.x];
    const unsigned tag = d.info >> tag_shift, patches = d.info & count_mask;
    uint8_t* row = heap + size_t(d.offset16) * 16;
    const Words* src = raw + blockIdx.x * groups;
    if (tag == 0) {
        for (unsigned g = threadIdx.x; g < groups; g += blockDim.x) reinterpret_cast<Words*>(row)[g] = src[g];
        return;
    }
    const unsigned n = bits(tag), mask = (1u << n) - 1;
    unsigned* exceptions = reinterpret_cast<unsigned*>(row + width + groups * n);
    __shared__ unsigned next;
    if (threadIdx.x == 0) next = 0;
    __syncthreads();
    for (unsigned g = threadIdx.x; g < groups; g += blockDim.x) {
        const Words vals = src[g];
        Bytes sm;
        unsigned packed = 0;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned w = vals.x[i];
            sm.x[i] = (w & 127u) | ((w >> 8) & 128u);
            const unsigned code = ((w >> 7) & 255u) - base(tag);
            if (code > mask) {
                const unsigned at = atomicAdd(&next, 1u);
                if (at < patches) exceptions[at] = ((8 * g + i) << 16) | w;
            }
            packed |= (code & mask) << (n * i);
        }
        reinterpret_cast<Bytes*>(row)[g] = sm;
        for (unsigned j = 0; j < n; ++j) row[width + j * groups + g] = packed >> (j * 8);
    }
    __syncthreads();
    if (threadIdx.x == 0 && next != patches) atomicAdd(errors, 1u);
}

template<unsigned Tiles>
__device__ __forceinline__ void unpack(const uint8_t* heap, const Descriptor* desc, unsigned index, Words* out) {
    static_assert(groups % Tiles == 0);
    const Descriptor d = desc[index];
    const uint8_t* row = heap + size_t(d.offset16) * 16;
    Words* dst = out + blockIdx.x * groups;
    const unsigned tag = d.info >> tag_shift, patches = d.info & count_mask;
    const unsigned begin = blockIdx.y * (groups / Tiles), end = begin + groups / Tiles;
    if (tag == 0) {
        for (unsigned g = begin + threadIdx.x; g < end; g += blockDim.x) dst[g] = reinterpret_cast<const Words*>(row)[g];
        return;
    }
    const unsigned n = bits(tag), mask = (1u << n) - 1;
    for (unsigned g = begin + threadIdx.x; g < end; g += blockDim.x) {
        const Bytes sm = reinterpret_cast<const Bytes*>(row)[g];
        unsigned codes = 0;
        for (unsigned j = 0; j < n; ++j) codes |= unsigned(row[width + j * groups + g]) << (8 * j);
        Words values;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned exp = base(tag) + ((codes >> (i * n)) & mask);
            values.x[i] = ((sm.x[i] & 128u) << 8) | (exp << 7) | (sm.x[i] & 127u);
        }
        dst[g] = values;
    }
    if (patches) {
        // Only the block owning the destination word patches it, after its base values are visible.
        __syncthreads();
        const unsigned* patch = reinterpret_cast<const unsigned*>(row + width + groups * n);
        for (unsigned i = threadIdx.x; i < patches; i += blockDim.x) {
            const unsigned p = patch[i], g = p >> 19;
            if (Tiles == 1 || (g >= begin && g < end)) reinterpret_cast<uint16_t*>(dst)[p >> 16] = uint16_t(p);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) bh_embed_lookup(
    const uint8_t* heap, const Descriptor* desc, const int* ids, Words* out) {
    unpack<1>(heap, desc, ids[blockIdx.x], out);
}
extern "C" __global__ void __launch_bounds__(128) bh_embed_lookup_short(
    const uint8_t* heap, const Descriptor* desc, const int* ids, Words* out) {
    unpack<5>(heap, desc, ids[blockIdx.x], out);
}
extern "C" __global__ void __launch_bounds__(128) bh_embed_restore(
    const uint8_t* heap, const Descriptor* desc, unsigned first, Words* out) {
    unpack<5>(heap, desc, first + blockIdx.x, out);
}
extern "C" __global__ void __launch_bounds__(256) bh_embed_equal(
    const uint4* a, const uint4* b, unsigned vectors, unsigned* errors) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vectors) return;
    const uint4 x = a[i], y = b[i];
    if ((x.x ^ y.x) | (x.y ^ y.y) | (x.z ^ y.z) | (x.w ^ y.w)) atomicAdd(errors, 1u);
}
}  // namespace tf_bytehinge
