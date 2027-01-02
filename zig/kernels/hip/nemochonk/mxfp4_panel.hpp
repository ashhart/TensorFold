#pragma once

#include "mxfp4_tiles.hpp"

namespace tf::nc {

#if TF_DEVICE_WMMA_GFX11 && TF_MATRIX && TF_WAVE == 32
template <bool First>
struct MxPanel {
    using Word = rocm::u32x4;
    static constexpr unsigned K = First ? 768 : 4096;
    static constexpr unsigned N = First ? 4096 : 768;
    static constexpr unsigned Rows = First ? 4 : 3;

    struct Stripe {
        Codes32 codes[128][4];
        Word x[32][16];

        __device__ rocm::bf16x16 fragment(unsigned r, unsigned i) const {
            const unsigned col = ((r >> 1) & 3) ^ i;
            const Word lo = x[r][col];
            const Word hi = x[r][col ^ 1];
            return __builtin_bit_cast(rocm::bf16x16, __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
        }
    };

    union Shared {
        Stripe stripe;
        Pack8 words[Rows * K / 8];
    };

    // Eight waves cover 32 x 128. Four adjacent lanes read each 64-byte stripe of packed codes.
    // The second row tile, when present, shares both the unpack and the weights with the first.
    __device__ __forceinline__ static void full(Stripe& s, const Bf16* x, MxMatrix w, Bf16* y, bool pair, float scale) {
        const unsigned tid = threadIdx.x;
        const unsigned lane = tid & 15;
        const unsigned col = (tid >> 5) * 16 + lane;
        const unsigned row = tid >> 2;
        const unsigned stripe = tid & 3;
        const unsigned offset = blockIdx.x * 128;
        const auto w0 = w.row(offset + row, K);
        const auto w1 = w.row(offset + row + 64, K);
        const auto scales = w.row(offset + col, K).scales;
        Codes32 q0, q1;
        uint32_t exponents;
        Word a[2];
        auto fetch = [&](unsigned g) {
            q0 = load<Codes32>(w0.packed + (g + stripe) * 16);
            q1 = load<Codes32>(w1.packed + (g + stripe) * 16);
            exponents = load<uint32_t>(scales + g);
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned r = tid / 16 + j * 16;
                if (j == 0 || pair) a[j] = load<Word>(x + r * K + g * 32 + (tid & 15) * 8);
            }
        };
        fetch(0);
        rocm::f32x8 acc0{}, acc1{};
#pragma unroll 1
        for (unsigned g = 0; g < K / 32; g += 4) {
            const unsigned current = exponents;
            if (g) panel_sync();
            const unsigned bank = stripe ^ ((row >> 1) & 3);
            s.codes[row][bank] = q0;
            s.codes[row + 64][bank] = q1;
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned r = tid / 16 + j * 16;
                if (j == 0 || pair) s.x[r][(tid & 15) ^ ((r >> 1) & 3)] = a[j];
            }
            panel_sync();
            // The current stripe is in LDS. Fetch the following one while the waves accumulate this stripe.
            if (g + 4 < K / 32) fetch(g + 4);
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned idx = j ^ ((col >> 1) & 3);
                const auto codes = s.codes[col][idx];
                const auto levels = mx_levels(uint8_t(current >> (j * 8)));
#pragma unroll
                for (unsigned i = 0; i < 2; ++i) {
                    if (i) __builtin_amdgcn_sched_barrier(0);
                    const auto lo = __builtin_bit_cast(Word, level_pairs(codes.v[2 * i], levels));
                    const auto hi = __builtin_bit_cast(Word, level_pairs(codes.v[2 * i + 1], levels));
                    const auto b = __builtin_bit_cast(rocm::bf16x16,
                        __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
                    const unsigned z = j * 4 + 2 * i;
                    acc0 = rocm::WmmaBF16::mma(s.fragment(lane, z), b, acc0);
                    if (pair) acc1 = rocm::WmmaBF16::mma(s.fragment(lane + 16, z), b, acc1);
                }
            }
        }
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned p = (2 * i + ((tid >> 4) & 1)) * N + offset + col;
            store(y + p, acc0[i], scale);
            if (pair) store(y + 16 * N + p, acc1[i], scale);
        }
    }

    // A partial expert bucket must not be padded into a WMMA tile. Reuse its inputs across 128 columns
    // and each packed weight across Rows, retaining the decode tree and its one scale fold per K32.
    __device__ __forceinline__ static void tail(Shared& s, const Bf16* x, MxMatrix w, Bf16* y,
                                                 unsigned count, float scale) {
        constexpr unsigned width = First ? 8 : 32;
        constexpr unsigned step = 256 / width;
        const unsigned tid = threadIdx.x;
        const unsigned lane = tid % width;
        for (unsigned base = 0; base < count; base += Rows) {
            if (base) panel_sync();
#pragma unroll 1
            for (unsigned i = tid; i < Rows * K / 8; i += 256) {
                const unsigned r = i / (K / 8);
                const unsigned j = i % (K / 8);
                const auto v = load<Pack8>(x + (base + r < count ? base + r : base) * K + j * 8);
                s.words[i ^ ((i >> 3) & 3)] = v;
            }
            panel_sync();
#pragma unroll 1
            for (unsigned c = tid / width; c < 128; c += 2 * step) {
                const unsigned col = blockIdx.x * 128 + c;
                float acc[2][Rows]{};
#pragma unroll 1
                for (unsigned g = lane; g < K / 32; g += width) {
                    Codes32 codes[2];
                    float exp[2];
#pragma unroll
                    for (unsigned h = 0; h < 2; ++h) {
                        const auto weight = w.row(col + h * step, K);
                        codes[h] = load<Codes32>(weight.packed + g * 16);
                        exp[h] = e8m0(weight.scales[g]);
                    }
                    float dot[2][Rows]{};
#pragma unroll
                    for (unsigned j = 0; j < 4; ++j) {
                        if (j) __builtin_amdgcn_sched_barrier(0);
                        Pack8 a[Rows];
#pragma unroll
                        for (unsigned r = 0; r < Rows; ++r)
                            a[r] = s.words[r * (K / 8) + ((g * 4 + j) ^ ((g >> 1) & 3))];
#pragma unroll
                        for (unsigned h = 0; h < 2; ++h) {
                            if (h) __builtin_amdgcn_sched_barrier(0);
                            const auto b = __builtin_bit_cast(Pack8, level_pairs(codes[h].v[j]));
#pragma unroll
                            for (unsigned r = 0; r < Rows; ++r) {
#pragma unroll
                                for (unsigned i = 0; i < 8; i += 2)
                                    dot[h][r] = tf_bf16_pair(fp32(a[r].v[i]), fp32(a[r].v[i + 1]),
                                                             fp32(b.v[i]), fp32(b.v[i + 1]), dot[h][r]);
                            }
                        }
                    }
#pragma unroll
                    for (unsigned h = 0; h < 2; ++h)
#pragma unroll
                        for (unsigned r = 0; r < Rows; ++r)
                            acc[h][r] = __builtin_fmaf(dot[h][r], exp[h], acc[h][r]);
                }
#pragma unroll
                for (unsigned h = 0; h < 2; ++h) {
#pragma unroll
                    for (unsigned r = 0; r < Rows; ++r) {
                        const float v = wave_sum<width>(acc[h][r]);
                        if (!lane && base + r < count) store(y + (base + r) * N + col + h * step, v, scale);
                    }
                }
            }
        }
    }
};
#endif

}  // namespace tf::nc
