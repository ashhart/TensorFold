// Shared FITQ prefill helpers: streaming 16B stores, 1-warp predec, and fused FP32 MoE epilogue.
#pragma once
#include <type_traits>
#include "fitq_gpre.cuh"

namespace tf_fitq {

FQ_DEV void st_cs4(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// 1-warp-per-64-col-tile predec (128 threads, 4 warps = 256 cols): eliminates 2x duplicate HBM reads + streaming store.
template <class Dec>
FQ_DEV void predec_1w_body(const Seg* __restrict__ segs, int nseg, uint4* __restrict__ tab, int nch2) {
    using P = PreCfg;
    const int nm = nch2 >> 1, gb = int(blockIdx.x) / nm, c = int(blockIdx.x) % nm;
    if (nseg <= 0 || gb >= segs[nseg - 1].b0 + segs[nseg - 1].n128 / 128) return;
    const Seg s = segs[seg_at(segs, nseg, gb)];
    const int Kw = s.kt * KSPAN, nch = (Kw + P::CK - 1) / P::CK;
    if (c >= nch) return;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int cw = min(P::CK, Kw - P::CK * c);
    if (w * 64 >= cw) return;
    constexpr int WCH = Dec::WORDS / 4;
    const size_t tile = size_t(gb - s.b0) * s.kt + 4 * c + w;
    const uint4* p = reinterpret_cast<const uint4*>(s.w) + tile * WCH * 32 + lane;
    uint32_t wd[Dec::WORDS];
#pragma unroll
    for (int i = 0; i < WCH; ++i) {
        const uint4 v = ldg_stream16(p + i * 32);
        wd[4 * i] = v.x;
        wd[4 * i + 1] = v.y;
        wd[4 * i + 2] = v.z;
        wd[4 * i + 3] = v.w;
    }
    const int tc = w & 1;
    uint4* dst = tab + (size_t(gb) * nch2 + 2 * c + (w >> 1)) * (PreOnce::A_BYTES / 16);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            uint32_t a[4];
            tile_regs<Dec>(wd, j, f, a);
            st_cs4(dst + (j * PreOnce::KC + 2 * tc + f) * 32 + lane, make_uint4(a[0], a[1], a[2], a[3]));
        }
    }
}

template <bool SCATTER>
FQ_DEV void epi_a8_rf_out(const Seg& s, int n, int row0, uint2 sv, uint32_t sb, float cx, float mg, int lane, int4 v,
                          bool bo1, float* __restrict__ y_f32, int ldy, int dst_p) {
    float z[4] = {epi_z(v.x, cx, mg, uint16_t(sv.x)), epi_z(v.y, cx, mg, uint16_t(sv.x >> 16)),
                  epi_z(v.z, cx, mg, uint16_t(sv.y)), epi_z(v.w, cx, mg, uint16_t(sv.y >> 16))};
    if (!bo1) fwht_out(z, lane, s.bo);
    if constexpr (SCATTER) {
        if (row0 >= s.N) return;
#pragma unroll
        for (int q = 0; q < 4; ++q) z[q] = bf2f_bits(f2bf_bits(fneg_if(z[q], (sb >> q) & 1u)));
        st_cs4(reinterpret_cast<uint4*>(y_f32 + size_t(dst_p) * ldy + row0),
               make_uint4(f2u(z[0]), f2u(z[1]), f2u(z[2]), f2u(z[3])));
    } else {
        epi_store_sb(s, n, row0, sb, z);
    }
}

}  // namespace tf_fitq
