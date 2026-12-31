#pragma once

// Exact 8-wave DTVB1 wide-row NVFP4 W4A16 WMMA for gfx12: activations stream from L1/L2 into double-buffered VGPRs
// while eight waves cooperatively dequantize 8 weight tiles (128 cols, or 64 paired gate|up cols) into 32 KiB
// double-buffered LDS, preserving r16 K order at 2 WGs/CU (16 waves/CU) with zero spills.

namespace tf {
namespace rocm {

constexpr int kNv4DtvbWaves = 8;

template <int TM, bool PAIR, class Step = Nv4Exact>
__device__ __forceinline__ void nv4_wmma_dtvb(const Nv4Wmma& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int BM = 4 * TM * 16;
    constexpr int TILES_PER_WG = PAIR ? 4 : 8;
    __shared__ nv4_u32x4 bs[2][8][4][32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 1, wn = wave & 1;
    const int c16 = lane & 15, h = lane >> 4;

    const unsigned m_slices = static_cast<unsigned>(a.m - 1) / BM + 1u;
    const int by = static_cast<int>(blockIdx.x % m_slices);
    const int bx = static_cast<int>(blockIdx.x / m_slices);
    const int row0 = by * BM;

    const int t_load = bx * TILES_PER_WG + (PAIR ? (wave & 3) : wave);
    const bool load_active = t_load < a.tiles;
    const Nv4Tile ltile = nv4_tile<1>(a, load_active ? t_load : 0);
    const uint8_t* rec = (PAIR && wave >= 4) ? ltile.rec[1] : ltile.rec[0];

    const uint8_t* rec_out[4];
    if constexpr (PAIR) {
        const int t0 = bx * 4 + wn * 2;
        const int t1 = t0 + 1;
        const Nv4Tile ot0 = nv4_tile<1>(a, t0 < a.tiles ? t0 : 0);
        const Nv4Tile ot1 = nv4_tile<1>(a, t1 < a.tiles ? t1 : 0);
        rec_out[0] = ot0.rec[0];
        rec_out[1] = ot1.rec[0];
        rec_out[2] = ot0.rec[1];
        rec_out[3] = ot1.rec[1];
    } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int tu = bx * 8 + wn * 4 + u;
            rec_out[u] = nv4_tile<1>(a, tu < a.tiles ? tu : 0).rec[0];
        }
    }

    const int ldx4 = a.ldx >> 3;
    const nv4_u32x4* x_base = reinterpret_cast<const nv4_u32x4*>(a.x) + h;
    long long x_off[TM];
#pragma unroll
    for (int mt = 0; mt < TM; ++mt) {
        const int r = row0 + (wm * TM + mt) * 16 + c16;
        const int rs = r < a.m ? r : a.m - 1;
        x_off[mt] = static_cast<long long>(rs) * ldx4;
    }

    nv4_f32x8 acc[4][TM];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
#pragma unroll
        for (int mt = 0; mt < TM; ++mt) acc[u][mt] = nv4_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    auto fetch_w = [&](int b, int q, nv4_u32x4& dst) {
        if (!load_active) return;
        const long long off = static_cast<long long>(b) * kNv4Record + q * 512 + lane * 16;
        dst = *reinterpret_cast<const nv4_u32x4*>(rec + off);
    };
    auto dequant_q = [&](int buf, const nv4_u32x4& wc) {
        if (!load_active) return;
#pragma unroll
        for (int j = 0; j < 4; ++j) bs[buf][wave][j][lane] = __builtin_bit_cast(nv4_u32x4, nv4_dequant_unscaled(wc[j]));
    };
    auto load_a = [&](int k_off, nv4_bf16x8 (&xa)[TM]) {
#pragma unroll
        for (int mt = 0; mt < TM; ++mt) xa[mt] = __builtin_bit_cast(nv4_bf16x8, x_base[x_off[mt] + k_off]);
    };
    auto lds_sync = [&]() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    };

    const int slot0 = PAIR ? (wn * 2) : (wn * 4);
    const int slot1 = PAIR ? (4 + wn * 2) : (wn * 4 + 2);
    auto scale_of = [&](unsigned sw, int j) {
        return j == 0 ? nv4_e4m3_scale<0>(sw)
             : j == 1 ? nv4_e4m3_scale<1>(sw)
             : j == 2 ? nv4_e4m3_scale<2>(sw)
                      : nv4_e4m3_scale<3>(sw);
    };
    auto mma_step = [&](int cur, int j, const nv4_bf16x8 (&xa)[TM], const unsigned (&sw_q)[4]) {
        const nv4_f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
        auto do_one = [&](int u, int slot) {
            nv4_bf16x8 bf = __builtin_bit_cast(nv4_bf16x8, bs[cur][slot][j][lane]);
            const float sc = scale_of(sw_q[u], j);
#pragma unroll
            for (int mt = 0; mt < TM; ++mt) {
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(bf) : "v"(sc));
#endif
                const nv4_f32x8 p = Step::mma(xa[mt], bf, zero);
                acc[u][mt] = Step::fold(acc[u][mt], p, sc);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(acc[u][mt]));
#endif
            }
        };
        do_one(0, slot0 + 0);
        do_one(1, slot0 + 1);
        do_one(2, slot1 + 0);
        do_one(3, slot1 + 1);
    };

    const int blocks = a.k / kNv4Block;
    nv4_u32x4 wc_cur, wc_nxt;
    fetch_w(0, 0, wc_cur);
    fetch_w(0, 1, wc_nxt);
    dequant_q(0, wc_cur);
    lds_sync();

    for (int b = 0; b < blocks; ++b) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int cur = q & 1, nxt = cur ^ 1;
            const int k_off = b * 32 + q * 8;
            if (q == 0) {
                fetch_w(b, 2, wc_cur);
            } else if (q == 1) {
                fetch_w(b, 3, wc_cur);
            } else if (q == 2) {
                if (b + 1 < blocks) fetch_w(b + 1, 0, wc_cur);
            } else {
                if (b + 1 < blocks) fetch_w(b + 1, 1, wc_cur);
            }

            unsigned sw_q[4];
            const long long soff = static_cast<long long>(b) * kNv4Record + 2048 + ((q >= 2 ? 16 : 0) + c16) * 8 + (q & 1) * 4;
#pragma unroll
            for (int u = 0; u < 4; ++u) sw_q[u] = *reinterpret_cast<const unsigned*>(rec_out[u] + soff);

            nv4_bf16x8 xa0[TM], xa1[TM];
            load_a(k_off + 0, xa0);
            load_a(k_off + 2, xa1);
            mma_step(cur, 0, xa0, sw_q);
            load_a(k_off + 4, xa0);
            mma_step(cur, 1, xa1, sw_q);

            if (q < 3 || b + 1 < blocks) dequant_q(nxt, wc_nxt);

            load_a(k_off + 6, xa1);
            mma_step(cur, 2, xa0, sw_q);
            mma_step(cur, 3, xa1, sw_q);

            wc_nxt = wc_cur;
            if (q < 3 || b + 1 < blocks) lds_sync();
        }
    }

    if constexpr (PAIR) {
        const float g0 = a.mem[0].global, g1 = a.mem[1].global;
        unsigned short* out0 = static_cast<unsigned short*>(a.mem[0].out);
        const int ldo = a.mem[0].ldo;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int t_out = bx * 4 + wn * 2 + u;
            if (t_out >= a.tiles) continue;
            const Nv4Tile otile = nv4_tile<1>(a, t_out);
#pragma unroll
            for (int mt = 0; mt < TM; ++mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + (wm * TM + mt) * 16 + h * 8 + i;
                    if (r >= a.m) continue;
                    const float gt = acc[u][mt][i] * g0;
                    const float up = acc[u + 2][mt][i] * g1;
                    out0[static_cast<long long>(r) * ldo + otile.col + c16] = nv4_swiglu_bf16<Step::round_swiglu>(gt, up);
                }
            }
        }
    } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t_out = bx * 8 + wn * 4 + u;
            if (t_out >= a.tiles) continue;
            const Nv4Tile otile = nv4_tile<1>(a, t_out);
            const int mi = otile.mi;
            const float g0 = nv4_pick(a, mi, [](const Nv4Member& m) { return m.global; });
            void* out0 = nv4_pick(a, mi, [](const Nv4Member& m) { return m.out; });
            const int ldo = nv4_pick(a, mi, [](const Nv4Member& m) { return m.ldo; });
#pragma unroll
            for (int mt = 0; mt < TM; ++mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + (wm * TM + mt) * 16 + h * 8 + i;
                    if (r >= a.m) continue;
                    const float v = acc[u][mt][i] * g0;
                    const long long at = static_cast<long long>(r) * ldo + otile.col + c16;
                    if (a.epi == 1) static_cast<unsigned short*>(out0)[at] = nv4_bf16_bits(v);
                    else static_cast<float*>(out0)[at] = v;
                }
            }
        }
    }
#else
    __builtin_trap();
#endif
}

}  // namespace rocm
}  // namespace tf
