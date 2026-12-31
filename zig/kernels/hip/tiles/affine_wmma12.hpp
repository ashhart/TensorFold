#pragma once

// gfx12 WMMA 4-bit MLX affine tile (<=64 rows): 8 waves split K by groups over 16 cols/tile and fold through LDS.

#include "common/vec.hpp"
#include "quant/mlx_decoder.hpp"
#include "tiles/epilogue.hpp"

namespace tf {
namespace rocm {

constexpr int kAw12Waves = 8;
constexpr int kAw12Tiles = 4;  // 16-row tiles: 64 rows at most

struct RmsDynConvPrev {
    const void* x;
    const void* dyn;
    const float* base;
    const void* res;
    const float* norm_w;
    void* h_out;
    unsigned int* flags;
    float eps;
    int pad;
};

#if TF_DEVICE_WMMA_GFX12

typedef short aw12_bf16x8 __attribute__((ext_vector_type(8)));
typedef float aw12_f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t aw12_u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t aw12_u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void aw12_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// A word's 8 codes in order as BF16: a byte's float is exact and its top half is the BF16.
__device__ __forceinline__ aw12_bf16x8 aw12_codes(uint32_t w) {
    auto f = [](uint32_t v, int b) {
        uint32_t r;
        switch (b) {
            case 0: asm("v_cvt_f32_ubyte0 %0, %1" : "=v"(r) : "v"(v)); break;
            case 1: asm("v_cvt_f32_ubyte1 %0, %1" : "=v"(r) : "v"(v)); break;
            case 2: asm("v_cvt_f32_ubyte2 %0, %1" : "=v"(r) : "v"(v)); break;
            default: asm("v_cvt_f32_ubyte3 %0, %1" : "=v"(r) : "v"(v)); break;
        }
        return r;
    };
    const uint32_t e = w & 0x0F0F0F0Fu;         // codes 0, 2, 4, 6
    const uint32_t o = (w >> 4) & 0x0F0F0F0Fu;  // codes 1, 3, 5, 7
    u32x4 r;
    r.x = __builtin_amdgcn_perm(f(o, 0), f(e, 0), 0x07060302u);
    r.y = __builtin_amdgcn_perm(f(o, 1), f(e, 1), 0x07060302u);
    r.z = __builtin_amdgcn_perm(f(o, 2), f(e, 2), 0x07060302u);
    r.w = __builtin_amdgcn_perm(f(o, 3), f(e, 3), 0x07060302u);
    return __builtin_bit_cast(aw12_bf16x8, r);
}

// A lane half's words of one group: G / 16 of them (cached so tiny drafter weights stay hot in L2/MALL).
template <int G>
struct Aw12Words {
    static constexpr int kN = G / 16;
    uint32_t w[kN];
    __device__ __forceinline__ void load(const uint32_t* p) {
        if constexpr (kN == 2) {
            const uint2 v = *reinterpret_cast<const uint2*>(p);
            w[0] = v.x;
            w[1] = v.y;
        } else {
#pragma unroll
            for (int i = 0; i < kN / 4; ++i) {
                const u32x4 v = reinterpret_cast<const u32x4*>(p)[i];
                w[4 * i] = v.x;
                w[4 * i + 1] = v.y;
                w[4 * i + 2] = v.z;
                w[4 * i + 3] = v.w;
            }
        }
    }
};

// Group/single tile (16*NT cols, MT row tiles); PAIR fuses silu(gate)*up across sides 0 and 1 matching tf_silu_mul.
template <int MT, int NT, int G, class Sides, bool PAIR = false>
__device__ __forceinline__ void affine_wmma12_tile(const Affine& a, const Sides& sides) {
    static_assert(!PAIR || NT == 2);
    using Dec = MlxDecoder<4>;
    constexpr int T = MT * NT;  // 16 x 16 tiles a wave sums
    __shared__ float red[kAw12Waves / 2][T * 8][32];
    int bx = blockIdx.x;
    const uint32_t* words = a.words;
    GroupTable st = a.scale, bt = a.bias;
    void* out = a.out16 != nullptr ? static_cast<void*>(a.out16) : static_cast<void*>(a.out);
    int n = a.n;
    bool half = a.out16 != nullptr;
    const uint32_t* wside[NT];
    GroupTable sside[NT], bside[NT];
    if constexpr (PAIR) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            wside[nt] = static_cast<const uint32_t*>(sides.words[nt]);
            sside[nt] = st;
            sside[nt].p = sides.scale[nt];
            bside[nt] = bt;
            bside[nt].p = sides.bias[nt];
        }
        out = sides.out[0];
        n = sides.n[0];
        half = true;
    } else if (sides.count > 0) {
        int s = 0;
        while (s + 1 < sides.count && bx >= sides.first[s + 1]) ++s;
        bx -= sides.first[s];
        words = sides.words[s];
        st.p = sides.scale[s];
        bt.p = sides.bias[s];
        out = sides.out[s];
        n = sides.n[s];
        half = sides.out_half != 0;
    }
    if constexpr (!PAIR) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            wside[nt] = words;
            sside[nt] = st;
            bside[nt] = bt;
        }
    }
    constexpr int kTileStep = PAIR ? 0 : 16;
    const int n0 = bx * 16 * (PAIR ? 1 : NT);
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int cl = lane & 15, rh = lane >> 4;
    const int K = a.k, groups = K / G;
    constexpr int kSteps = G / 16;
    const int g0 = wave * groups / kAw12Waves, g1 = (wave + 1) * groups / kAw12Waves;
    const short* xr[MT];
    bool live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r = mt * 16 + cl;
        live[mt] = r < a.m;
        xr[mt] = static_cast<const short*>(a.x) + static_cast<long long>(live[mt] ? r : 0) * K + rh * (G / 2);
    }
    const aw12_bf16x8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const short one = 0x3F80;
    const aw12_bf16x8 ones = {one, one, one, one, one, one, one, one};
    const aw12_f32x8 zf = {0, 0, 0, 0, 0, 0, 0, 0};
    aw12_f32x8 acc[MT][NT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[mt][nt] = zf;

    auto run_loop = [&](auto is_pk) {
        constexpr bool PK = decltype(is_pk)::value;
        const uint32_t* wcol[NT];
        long long tcol[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if constexpr (PK) {
                const int col0 = n0 + nt * kTileStep;
                const int last_tile = (n - 1) >> 4;
                const int tile = col0 < n ? (col0 >> 4) : last_tile;
                wcol[nt] = wside[nt] + (static_cast<long long>(tile) * groups * 32 + lane) * 4;
                tcol[nt] = static_cast<long long>(tile) * groups * 16 + cl;
            } else {
                const int c = n0 + nt * kTileStep + cl < n ? n0 + nt * kTileStep + cl : n - 1;
                wcol[nt] = wside[nt] + static_cast<long long>(c) * (K / 8) + rh * kSteps;
                tcol[nt] = static_cast<long long>(c) * groups;
            }
        }
            Aw12Words<G> cur[NT];
            aw12_bf16x8 cx[MT][kSteps];
            for (int g = g0; g < g1; ++g) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int st_ = 0; st_ < kSteps; ++st_)
                        cx[mt][st_] = live[mt] ? *reinterpret_cast<const aw12_bf16x8*>(xr[mt] + static_cast<long long>(g) * G + st_ * 8) : zero8;
                float fsc[NT], fbi[NT];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if constexpr (PK) {
                        cur[nt].load(wcol[nt] + (static_cast<long long>(g) << 7));
                        const long long ti = tcol[nt] + (static_cast<long long>(g) << 4);
                        fsc[nt] = __uint_as_float(static_cast<uint32_t>(static_cast<const uint16_t*>(sside[nt].p)[ti]) << 16);
                        fbi[nt] = __uint_as_float(static_cast<uint32_t>(static_cast<const uint16_t*>(bside[nt].p)[ti]) << 16);
                    } else {
                        cur[nt].load(wcol[nt] + static_cast<long long>(g) * (G / 8));
                        fsc[nt] = Dec::table_float(sside[nt], Dec::table_bits(sside[nt], tcol[nt] + g));
                        fbi[nt] = Dec::table_float(bside[nt], Dec::table_bits(bside[nt], tcol[nt] + g));
                    }
                }
                aw12_f32x8 d[MT][NT], sx[MT];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    sx[mt] = zf;
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) d[mt][nt] = zf;
                }
#pragma unroll
                for (int s_ = 0; s_ < kSteps; ++s_) {
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const aw12_bf16x8 bw = aw12_codes(cur[nt].w[s_]);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) d[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(cx[mt][s_], bw, d[mt][nt]);
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) sx[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(cx[mt][s_], ones, sx[mt]);
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            acc[mt][nt][i] = Dec::fold_bias(Dec::fold_scale(acc[mt][nt][i], d[mt][nt][i], fsc[nt]), sx[mt][i], fbi[nt]);
            }
    };
    if (G == 64 && sside[0].kind == 3) run_loop(std::true_type{});
    else run_loop(std::false_type{});

#pragma unroll
    for (int live_w = kAw12Waves / 2; live_w >= 1; live_w >>= 1) {
        if (wave >= live_w && wave < 2 * live_w) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) red[wave - live_w][(mt * NT + nt) * 8 + i][lane] = acc[mt][nt][i];
        }
        aw12_lds_barrier();
        if (wave < live_w) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mt][nt][i] += red[wave][(mt * NT + nt) * 8 + i][lane];
        }
        if (live_w > 1) aw12_lds_barrier();
    }
    if (wave != 0) return;

    if constexpr (PAIR) {
        // g and u rounded as the group launch writes them, silu(g) rounded, then that times u rounded
        auto wide = [](float v) { return __uint_as_float(static_cast<uint32_t>(__builtin_bit_cast(unsigned short, narrow<DotBF16>(v))) << 16); };
        const int c = n0 + cl;
        if (c >= n) return;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = mt * 16 + 8 * rh + i;
                if (row >= a.m) continue;
                const float g = wide(acc[mt][0][i]), u = wide(acc[mt][1][i]);
                static_cast<__bf16*>(out)[static_cast<long long>(row) * n + c] = narrow<DotBF16>(wide(g / (1.0f + expf(-g))) * u);
            }
        return;
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = n0 + nt * 16 + cl;
            if (c >= n) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = mt * 16 + 8 * rh + i;
                if (row >= a.m) continue;
                const long long at = static_cast<long long>(row) * n + c;
                if (half) {
                    static_cast<__bf16*>(out)[at] = narrow<DotBF16>(acc[mt][nt][i]);
                } else {
                    static_cast<float*>(out)[at] = acc[mt][nt][i];
                }
            }
        }
    }
}

// Fused 4-bit conv proj + dyn_conv(b0->xin, b1->dyn): grid (2*(groups/16)) x 256T, M<=16, BF16, groups%16==0.
template <int G>
__device__ __forceinline__ void affine_wmma12_dynconv_tile(const Affine& a, const float* __restrict__ base,
                                                           void* __restrict__ xin, int conv_group, int block_rows) {
    using Dec = MlxDecoder<4>;
    __shared__ union {
        float red[kAw12Waves / 2][16][32];
        float sh_d[2][16][16];
    } sm;
    const int D = a.k;
    const int conv_groups = D / conv_group;
    const int nb_g = conv_groups >> 4;
    const int bx = blockIdx.x;
    const bool is_b1 = (bx >= nb_g);
    const int g_blk = is_b1 ? (bx - nb_g) : bx;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int cl = lane & 15, rh = lane >> 4;
    const int groups = D / G;
    constexpr int kSteps = G / 16;

    const int col[2] = {
        (is_b1 ? 2 * conv_groups : 0) + g_blk * 16 + cl,
        (is_b1 ? 3 * conv_groups : conv_groups) + g_blk * 16 + cl,
    };
    const bool packed = (G == 64) && (a.scale.kind == 3);
    GroupTable st = a.scale, bt = a.bias;
    if (packed) { st.kind = kScaleBF16; bt.kind = kScaleBF16; }
    const long long wstep = packed ? 128 : (G / 8), tstep = packed ? 16 : 1;
    const uint32_t* wcol[2];
    long long tcol[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        if (packed) {
            const int tile = ((is_b1 ? (2 + nt) : nt) * nb_g) + g_blk;
            wcol[nt] = a.words + (static_cast<long long>(tile) * groups * 32 + lane) * 4;
            tcol[nt] = static_cast<long long>(tile) * groups * 16 + cl;
        } else {
            wcol[nt] = a.words + static_cast<long long>(col[nt]) * (D / 8) + rh * kSteps;
            tcol[nt] = static_cast<long long>(col[nt]) * groups;
        }
    }
    const int g0 = wave * groups / kAw12Waves, g1 = (wave + 1) * groups / kAw12Waves;
    const bool live = cl < a.m;
    const short* xr = static_cast<const short*>(a.x) + static_cast<long long>(live ? cl : 0) * D + rh * (G / 2);
    const aw12_bf16x8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const short one = 0x3F80;
    const aw12_bf16x8 ones = {one, one, one, one, one, one, one, one};
    const aw12_f32x8 zf = {0, 0, 0, 0, 0, 0, 0, 0};
    aw12_f32x8 acc[2] = {zf, zf};

    Aw12Words<G> cur[2];
    TableBits cs[2], cb[2];
    for (int g = g0; g < g1; ++g) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            cur[nt].load(wcol[nt] + static_cast<long long>(g) * wstep);
            cs[nt] = Dec::table_bits(st, tcol[nt] + static_cast<long long>(g) * tstep);
            cb[nt] = Dec::table_bits(bt, tcol[nt] + static_cast<long long>(g) * tstep);
        }
        aw12_f32x8 d[2] = {zf, zf};
        aw12_f32x8 sx = zf;
#pragma unroll
        for (int s_ = 0; s_ < kSteps; ++s_) {
            const aw12_bf16x8 af = live ? *reinterpret_cast<const aw12_bf16x8*>(xr + static_cast<long long>(g) * G + s_ * 8) : zero8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const aw12_bf16x8 bw = aw12_codes(cur[nt].w[s_]);
                d[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bw, d[nt]);
            }
            sx = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, ones, sx);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const float sc = Dec::table_float(st, cs[nt]), bi = Dec::table_float(bt, cb[nt]);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[nt][i] = Dec::fold_bias(Dec::fold_scale(acc[nt][i], d[nt][i], sc), sx[i], bi);
        }
    }

#pragma unroll
    for (int live_w = kAw12Waves / 2; live_w >= 1; live_w >>= 1) {
        if (wave >= live_w && wave < 2 * live_w) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.red[wave - live_w][nt * 8 + i][lane] = acc[nt][i];
        }
        aw12_lds_barrier();
        if (wave < live_w) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[nt][i] += sm.red[wave][nt * 8 + i][lane];
        }
        if (live_w > 1) aw12_lds_barrier();
    }
    auto wide = [](float v) {
        return __uint_as_float(static_cast<uint32_t>(__builtin_bit_cast(unsigned short, narrow<DotBF16>(v))) << 16);
    };
    if (wave == 0) {
        if (is_b1) {
            __bf16* dyn_out = reinterpret_cast<__bf16*>(a.out16);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = 8 * rh + i;
                    if (row < a.m) dyn_out[static_cast<long long>(row) * a.n + col[nt]] = narrow<DotBF16>(acc[nt][i]);
                }
            return;
        }
    }
    if (is_b1) return;
    aw12_lds_barrier();
    if (wave == 0) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = 8 * rh + i;
                if (row < a.m) sm.sh_d[nt][row][cl] = wide(acc[nt][i]);
            }
    }
    aw12_lds_barrier();

    const uint16_t* x_u16 = static_cast<const uint16_t*>(a.x);
    __bf16* xin_out = static_cast<__bf16*>(xin);
    const int span = 16 * conv_group;
    const int c_base = g_blk * span;
    for (int off = tid; off < span; off += 256) {
        const int g_loc = off / conv_group;
        const int c = c_base + off;
        const float b0 = base[c];
        const float b1 = base[D + c];
        for (int t = 0; t < a.m; ++t) {
            const float x0 = __uint_as_float(static_cast<uint32_t>(x_u16[static_cast<long long>(t) * D + c]) << 16);
            float total = wide(b0 * x0);
            total = wide(total + wide(sm.sh_d[0][t][g_loc] * x0));
            if ((t % block_rows) >= 1) {
                const float x1 = __uint_as_float(static_cast<uint32_t>(x_u16[static_cast<long long>(t - 1) * D + c]) << 16);
                total = wide(total + wide(b1 * x1));
                total = wide(total + wide(sm.sh_d[1][t][g_loc] * x1));
            }
            xin_out[static_cast<long long>(t) * D + c] = narrow<DotBF16>(total);
        }
    }
}

#include "tiles/affine_wmma12_dynconv.hpp"

#endif

}  // namespace rocm
}  // namespace tf
