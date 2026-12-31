#pragma once

// ModelOpt NVFP4 W4A16 on gfx12 WMMA over the checkpoint's bytes repacked once at load into fragment records.
// Each 16-K WMMA step sums one contiguous NVFP4 group of unscaled e2m1 levels and folds the group's E4M3 scale into
// the running fp32 accumulator (fmaf(q, scale, acc)), preserving nvfp4_tiles.hpp's scale placement and row invariance.
//
// Record (tile t of 16 columns, block b of 256 K) at (t * k / 256 + b) * 2304 bytes: four 512-byte code pieces q
// (each 64 K = four contiguous 16-K groups g = 4q + j), lane l (c16 = l % 16, h = l / 16) holding column 16t + c16's
// four de-interleaved words at K 256b + 64q + 16j + 8h .. +8 (low nibbles k0..k3, high nibbles k4..k7), then 256 bytes
// of E4M3 scales, lane l's 8 for groups 16b + 8h .. +8.

#include <hip/hip_runtime.h>

#include <cstdint>

#include "common/arch.hpp"

namespace tf {
namespace rocm {

constexpr int kNv4Block = 256;    // K a record covers
constexpr int kNv4Record = 2304;  // bytes a record: 2048 of codes, 256 of scales
constexpr int kNv4Members = 4;    // projections one launch may group

// One projection of a grouped launch: its codes, scales, global scale, outputs and their row stride.
struct Nv4Member {
    const uint8_t* pack;    // (n / 16, k / 256) records of tf_nv4_pack
    void* out;              // (m, ldo) f32 or bf16 by epi
    float global;           // weight_scale_2
    int n;                  // columns, a multiple of 32
    int ldo;                // out's row stride in elements
    int tiles;              // first tile past this member: cumulative 16-column tiles (32 with pairs)
};

// out = x . W^T for BF16 x (m, k); epi 0 stores f32, 1 BF16, 2 BF16 silu(member 0) * member 1 into member 0's out.
struct Nv4Wmma {
    const void* x;  // (m, ldx) bf16
    int ldx;
    int m;
    int k;          // a multiple of kNv4Block
    int members;
    int epi;
    int tiles;      // the launch's tiles: the last member's cumulative count
    int pad;
    Nv4Member mem[kNv4Members];
};

typedef __bf16 nv4_bf16x8 __attribute__((ext_vector_type(8)));
typedef float nv4_f32x8 __attribute__((ext_vector_type(8)));
typedef unsigned nv4_u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned nv4_u32x2 __attribute__((ext_vector_type(2)));

// Member `i`'s field by constant index, so the launch argument never moves to scratch.
template <class F>
__device__ __forceinline__ auto nv4_pick(const Nv4Wmma& a, int i, F f) {
    return i == 0 ? f(a.mem[0]) : i == 1 ? f(a.mem[1]) : i == 2 ? f(a.mem[2]) : f(a.mem[3]);
}

// Unscaled e2m1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} as BF16 low/high byte tables for v_perm lookups.
constexpr unsigned kNv4LoL = 0xc0800000u;
constexpr unsigned kNv4LoH = 0xc0804000u;
constexpr unsigned kNv4HiL = 0x3f3f3f00u;
constexpr unsigned kNv4HiH = 0x40404040u;

// Four codes (one a byte, low three bits the magnitude, bit 3 the sign) as two words of unscaled BF16 pairs.
__device__ __forceinline__ void nv4_four_unscaled(unsigned s, unsigned& d0, unsigned& d1) {
    const unsigned i = s & 0x07070707u;
    const unsigned lo = __builtin_amdgcn_perm(kNv4LoH, kNv4LoL, i);
    const unsigned hi = __builtin_amdgcn_perm(kNv4HiH, kNv4HiL, i) ^ ((s << 4) & 0x80808080u);
    d0 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
    d1 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
}

// Eight codes of one de-interleaved word (low nibbles k0..k3, high nibbles k4..k7) as eight unscaled BF16 levels.
__device__ __forceinline__ nv4_bf16x8 nv4_dequant_unscaled(unsigned w) {
    unsigned d0, d1, d2, d3;
    nv4_four_unscaled(w & 0x0f0f0f0fu, d0, d1);
    nv4_four_unscaled((w >> 4) & 0x0f0f0f0fu, d2, d3);
    return __builtin_bit_cast(nv4_bf16x8, nv4_u32x4{d0, d1, d2, d3});
}

template <int BYTE>
__device__ __forceinline__ float nv4_e4m3_scale(unsigned scale_word) {
#if TF_DEVICE_WMMA_GFX12
    return __builtin_amdgcn_cvt_f32_fp8(static_cast<int>(scale_word), BYTE);
#else
    (void)scale_word;
    return 0.f;
#endif
}

__device__ __forceinline__ nv4_f32x8 nv4_mma(nv4_bf16x8 a, nv4_bf16x8 b, nv4_f32x8 c) {
#if TF_DEVICE_WMMA_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    return c;
#endif
}

// The served step: unscaled fp32 group dot on the WMMA unit, then fmaf(q, scale, acc) and BF16 SwiGLU rounding points.
struct Nv4Exact {
    static constexpr bool post_scale = true;
    static constexpr bool round_swiglu = true;
    __device__ static nv4_bf16x8 dequant(unsigned w, float) { return nv4_dequant_unscaled(w); }
    __device__ static nv4_f32x8 mma(nv4_bf16x8 a, nv4_bf16x8 b, nv4_f32x8 c) { return nv4_mma(a, b, c); }
    __device__ static nv4_f32x8 fold(nv4_f32x8 acc, nv4_f32x8 q, float scale) {
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = fmaf(q[e], scale, acc[e]);
        return acc;
    }
};

__device__ __forceinline__ unsigned short nv4_bf16_bits(float f) {
    const unsigned u = __float_as_uint(f);
    return f != f ? 0x7fc0 : static_cast<unsigned short>((u + ((u >> 16) & 1u) + 0x7fffu) >> 16);
}

__device__ __forceinline__ float nv4_bf16_round(float f) {
    return __uint_as_float(static_cast<unsigned>(nv4_bf16_bits(f)) << 16);
}

// SwiGLU epilogue matching separate BF16 projections followed by ops/elementwise.hpp's tf_silu_mul.
template <bool ROUND_GU = true>
__device__ __forceinline__ unsigned short nv4_swiglu_bf16(float gate_f32, float up_f32) {
    const float gt = ROUND_GU ? nv4_bf16_round(gate_f32) : gate_f32;
    const float up = ROUND_GU ? nv4_bf16_round(up_f32) : up_f32;
    const float s = ROUND_GU ? nv4_bf16_round(gt / (1.0f + expf(-gt))) : (gt / (1.0f + expf(-gt)));
    return nv4_bf16_bits(s * up);
}

// The tile's columns: member, its first column and its pointers. Pairs (epi 2) take member 1's matching tile too.
struct Nv4Tile {
    const uint8_t* rec[2];
    int col;
    int mi;
};

template <int NT>
__device__ __forceinline__ Nv4Tile nv4_tile(const Nv4Wmma& a, int t) {
    int mi = 0;
#pragma unroll
    for (int i = 0; i < kNv4Members - 1; ++i) mi += (i + 1 < a.members && t >= nv4_pick(a, i, [](const Nv4Member& m) { return m.tiles; })) ? 1 : 0;
    const int first = mi == 0 ? 0 : nv4_pick(a, mi - 1, [](const Nv4Member& m) { return m.tiles; });
    Nv4Tile r;
    r.mi = mi;
    const int cols_per = a.epi == 2 ? 16 : 16 * NT;
    r.col = (t - first) * cols_per;
    const long long tile_bytes = static_cast<long long>(a.k / kNv4Block) * kNv4Record;
    const uint8_t* p0 = nv4_pick(a, mi, [](const Nv4Member& m) { return m.pack; });
    r.rec[0] = p0 + (r.col / 16) * tile_bytes;
    r.rec[1] = a.epi == 2 ? a.mem[1].pack + (r.col / 16) * tile_bytes : r.rec[0] + tile_bytes;
    return r;
}

// The epilogue: x global, then f32, BF16, or BF16 silu(gate) * up; D lane l, element i is row 8 (l / 16) + i.
template <int MT, int NT, bool ROUND_GU = true>
__device__ __forceinline__ void nv4_store(const Nv4Wmma& a, const Nv4Tile& tile, const nv4_f32x8 (&acc)[NT][MT], int c16, int h, int row0 = 0) {
    const int mi = tile.mi;
    const float g0 = nv4_pick(a, mi, [](const Nv4Member& m) { return m.global; });
    void* out0 = nv4_pick(a, mi, [](const Nv4Member& m) { return m.out; });
    const int ldo = nv4_pick(a, mi, [](const Nv4Member& m) { return m.ldo; });
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = row0 + mt * 16 + h * 8 + i;
            if (r >= a.m) continue;
            if (a.epi == 2) {
                const float gt = acc[0][mt][i] * g0;
                const float up = acc[NT - 1][mt][i] * a.mem[1].global;
                static_cast<unsigned short*>(out0)[static_cast<long long>(r) * ldo + tile.col + c16] = nv4_swiglu_bf16<ROUND_GU>(gt, up);
                continue;
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float v = acc[nt][mt][i] * g0;
                const long long at = static_cast<long long>(r) * ldo + tile.col + nt * 16 + c16;
                if (a.epi == 1) static_cast<unsigned short*>(out0)[at] = nv4_bf16_bits(v);
                else static_cast<float*>(out0)[at] = v;
            }
        }
    }
}

// The workgroup stages each block's activations in LDS once for its W waves, then every wave runs the same WMMA
// sequence on its own tile and its MT / MS row pieces, each output one chain over all of K in order. Slot
// h * 16 + (c16 ^ (((2g) | h) & 15)) keeps both the row stores and the fragment reads free of bank conflicts. SwiGLU
// with NT = 1 puts gate and up tiles on different waves and hands the up sums over in LDS.
constexpr int kNv4LdsWaves = 8;
constexpr int kNv4R16Waves = 4;  // tf_nv4_r16's

// Work a workgroup runs after its stores (`on`), with all its threads; the served entries have none.
struct Nv4NoTail {
    static constexpr bool on = false;
    struct Args {};
    __device__ static void run(const Nv4Wmma&, const Args&) {}
};

template <int MT, int NT, int MS = 1, int W = kNv4LdsWaves, class Step = Nv4Exact, int DEPTH = 2, class Tail = Nv4NoTail>
__device__ __forceinline__ void nv4_wmma_lds(const Nv4Wmma& a, const typename Tail::Args& ta = {}) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int kUnits = MT * 16 * 32;                 // 16-byte pieces of a block's activations
    constexpr int kPer = kUnits / (W * 32);   // pieces a thread stages
    constexpr int MW = MT / MS;                          // row pieces a wave
    __shared__ nv4_u32x4 xs[kUnits];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c16 = lane & 15, h = lane >> 4;
    const int parts = NT == 1 && a.epi == 2 ? 2 : 1;
    const int roles = parts * MS, groups = W / roles;
    const int g = wave / roles, part = wave % roles / MS, mh = wave % MS;
    const int t = blockIdx.x * groups + g;
    const bool active = t < a.tiles;
    Nv4Tile tile = nv4_tile<NT>(a, active ? t : 0);
    if (parts == 2) {
        const long long tile_bytes = static_cast<long long>(a.k / kNv4Block) * kNv4Record;
        tile.rec[0] = (part == 0 ? a.mem[0].pack : a.mem[1].pack) + (active ? t : 0) * tile_bytes;
    }
    const int blocks = a.k / kNv4Block;
    const __bf16* x = static_cast<const __bf16*>(a.x);

    const nv4_u32x4* src[kPer];
    int dst[kPer];
    bool live[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int u = tid + i * W * 32;
        const int row = u >> 5, c = u & 31;
        const int mt = row >> 4, r16 = row & 15, q = c >> 3, j = (c >> 1) & 3, hh = c & 1;
        live[i] = row < a.m;
        src[i] = reinterpret_cast<const nv4_u32x4*>(x + static_cast<long long>(live[i] ? row : 0) * a.ldx) + c;
        dst[i] = ((mt * 4 + q) * 4 + j) * 32 + hh * 16 + (r16 ^ (c & 15));
    }
    nv4_u32x4 stage[kPer];
    auto load_x = [&](int b) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) stage[i] = live[i] ? src[i][b * 32] : nv4_u32x4{0, 0, 0, 0};
    };
    auto store_x = [&]() {
#pragma unroll
        for (int i = 0; i < kPer; ++i) xs[dst[i]] = stage[i];
    };

    const nv4_u32x4* wp[NT];
    const nv4_u32x2* sp[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        wp[nt] = reinterpret_cast<const nv4_u32x4*>(tile.rec[nt]) + lane;
        sp[nt] = reinterpret_cast<const nv4_u32x2*>(tile.rec[nt] + 2048) + lane;
    }
    nv4_f32x8 acc[NT][MW];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int mt = 0; mt < MW; ++mt) acc[nt][mt] = nv4_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    nv4_u32x4 wn[DEPTH][NT][4];
    nv4_u32x2 sn[DEPTH][NT];
    auto fetch = [&](int d, int b) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) wn[d][nt][q] = __builtin_nontemporal_load(wp[nt] + b * (kNv4Record / 16) + q * 32);
            sn[d][nt] = __builtin_nontemporal_load(sp[nt] + b * (kNv4Record / 8));
        }
    };

    load_x(0);
    store_x();
    if (active) {
#pragma unroll
        for (int d = 0; d < DEPTH; ++d) {
            if (d < blocks) fetch(d, d);
        }
    }
    __syncthreads();
    for (int b = 0; b < blocks; ++b) {
        if (b + 1 < blocks) load_x(b + 1);
        if (active) {
            nv4_u32x4 wc[NT][4];
            nv4_u32x2 sc[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int q = 0; q < 4; ++q) wc[nt][q] = wn[0][nt][q];
                sc[nt] = sn[0][nt];
            }
#pragma unroll
            for (int d = 0; d + 1 < DEPTH; ++d) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) wn[d][nt][q] = wn[d + 1][nt][q];
                    sn[d][nt] = sn[d + 1][nt];
                }
            }
            if (b + DEPTH < blocks) fetch(DEPTH - 1, b + DEPTH);
            unsigned sc_w[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const unsigned p0 = __shfl_xor(sc[nt][0], 16, 32);
                const unsigned p1 = __shfl_xor(sc[nt][1], 16, 32);
                sc_w[nt][0] = h == 0 ? sc[nt][0] : p0;
                sc_w[nt][1] = h == 0 ? sc[nt][1] : p1;
                sc_w[nt][2] = h == 1 ? sc[nt][0] : p0;
                sc_w[nt][3] = h == 1 ? sc[nt][1] : p1;
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float sf[NT];
                    nv4_bf16x8 bf[NT];
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const unsigned sw = sc_w[nt][q];
                        sf[nt] = j == 0 ? nv4_e4m3_scale<0>(sw)
                               : j == 1 ? nv4_e4m3_scale<1>(sw)
                               : j == 2 ? nv4_e4m3_scale<2>(sw)
                                        : nv4_e4m3_scale<3>(sw);
                        bf[nt] = Step::dequant(wc[nt][q][j], sf[nt]);
                    }
                    const int grp = q * 4 + j;
                    const int slot = h * 16 + (c16 ^ (((grp << 1) | h) & 15));
#pragma unroll
                    for (int mt = 0; mt < MW; ++mt) {
                        const nv4_u32x4 xa = xs[(((mh * MW + mt) * 4 + q) * 4 + j) * 32 + slot];
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            if constexpr (Step::post_scale) {
                                const nv4_f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
                                const nv4_f32x8 p = Step::mma(__builtin_bit_cast(nv4_bf16x8, xa), bf[nt], zero);
                                acc[nt][mt] = Step::fold(acc[nt][mt], p, sf[nt]);
                                __builtin_amdgcn_sched_barrier(0);
                            } else {
                                acc[nt][mt] = Step::mma(__builtin_bit_cast(nv4_bf16x8, xa), bf[nt], acc[nt][mt]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (b + 1 < blocks) {
            store_x();
            __syncthreads();
        }
    }
    if (parts == 2) {
        nv4_f32x8* ups = reinterpret_cast<nv4_f32x8*>(xs);
        if (part == 1) {
#pragma unroll
            for (int mt = 0; mt < MW; ++mt) ups[((g * MS + mh) * MW + mt) * 32 + lane] = acc[0][mt];
        }
        __syncthreads();
        if (part == 1 || !active) return;
        const long long base = static_cast<long long>(t) * 16 + c16;
        unsigned short* out = static_cast<unsigned short*>(a.mem[0].out);
#pragma unroll
        for (int mt = 0; mt < MW; ++mt) {
            const nv4_f32x8 u = ups[((g * MS + mh) * MW + mt) * 32 + lane];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = (mh * MW + mt) * 16 + h * 8 + i;
                if (r >= a.m) continue;
                const float gt = acc[0][mt][i] * a.mem[0].global;
                const float up = u[i] * a.mem[1].global;
                out[static_cast<long long>(r) * a.mem[0].ldo + base] = nv4_swiglu_bf16<Step::round_swiglu>(gt, up);
            }
        }
        return;
    }
    if constexpr (Tail::on) {
        if (active) nv4_store<MW, NT, Step::round_swiglu>(a, tile, acc, c16, h, mh * MW * 16);
        Tail::run(a, ta);
        return;
    }
    if (!active) return;
    nv4_store<MW, NT, Step::round_swiglu>(a, tile, acc, c16, h, mh * MW * 16);
#else
    __builtin_trap();
#endif
}

// De-interleaves one checkpoint word [k1:k0, k3:k2, k5:k4, k7:k6] to [k4:k0, k5:k1, k6:k2, k7:k3].
__device__ __forceinline__ unsigned nv4_deinterleave_word(unsigned w) {
    const unsigned t1 = ((w >> 8) ^ w) & 0x0000ff00u;
    w ^= t1 | (t1 << 8);
    const unsigned t2 = ((w >> 4) ^ w) & 0x00f000f0u;
    return w ^ t2 ^ (t2 << 4);
}

// The load-time repack: one thread a (tile, block, lane) moves its 64 code bytes and 8 scale bytes into the record.
__device__ __forceinline__ void nv4_pack(const uint8_t* codes, const uint8_t* scales, uint8_t* pack, int n, int k) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int blocks = k / kNv4Block;
    if (i >= static_cast<long long>(n / 16) * blocks * 32) return;
    const int lane = static_cast<int>(i & 31);
    const long long rec = i >> 5;
    const int b = static_cast<int>(rec % blocks);
    const long long col = (rec / blocks) * 16 + (lane & 15);
    const int h = lane >> 4;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(codes + col * (k / 2) + b * 128);
    nv4_u32x4* dst = reinterpret_cast<nv4_u32x4*>(pack + rec * kNv4Record) + lane;
#pragma nounroll
    for (int q = 0; q < 4; ++q) {
        nv4_u32x4 v;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = nv4_deinterleave_word(src[8 * q + 2 * j + h]);
        dst[q * 32] = v;
    }
    const nv4_u32x2* ss = reinterpret_cast<const nv4_u32x2*>(scales + col * (k / 16) + b * 16 + h * 8);
    reinterpret_cast<nv4_u32x2*>(pack + rec * kNv4Record + 2048)[lane] = *ss;
}

}  // namespace rocm
}  // namespace tf

#include "quant/nvfp4_wmma_dtvb.hpp"

#ifndef TF_NV4_NO_ENTRIES
// One tile a wave; SwiGLU's 17 to 32 rows keep gate and up on one wave (pair), elsewhere they meet in LDS. Up to 16
// rows a workgroup has four waves, spreading the tiles finer over the CUs.
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4R16Waves * 32) tf_nv4_r16(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<1, 1, 1, tf::rocm::kNv4R16Waves>(a);
}
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4LdsWaves * 32) tf_nv4_r32(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<2, 1>(a);
}
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4R16Waves * 32) tf_nv4_r32_w4(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<2, 1, 1, tf::rocm::kNv4R16Waves>(a);
}
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4LdsWaves * 32) tf_nv4_r32_pair(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<2, 2, 1, tf::rocm::kNv4LdsWaves, tf::rocm::Nv4Exact, 1>(a);
}
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4LdsWaves * 32) tf_nv4_r48(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<3, 1>(a);
}
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4LdsWaves * 32) tf_nv4_r64(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<4, 1, 1, tf::rocm::kNv4LdsWaves, tf::rocm::Nv4Exact, 1>(a);
}

extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4DtvbWaves * 32, 2) tf_nv4_d128(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_dtvb<2, false>(a);
}
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4DtvbWaves * 32, 2) tf_nv4_d128_pair(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_dtvb<2, true>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_nv4_pack(const uint8_t* codes, const uint8_t* scales, uint8_t* pack, int n, int k) {
    tf::rocm::nv4_pack(codes, scales, pack, n, k);
}
#endif
