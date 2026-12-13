#pragma once

// Opt-in gfx1201 INT8 WMMA HC kernels: per-128-block symmetric INT8 quant + high-occ BK=128 tiles.

#include "exl3/exl3_hc_helpers.hpp"
#include "exl3/exl3_hc_w12.hpp"

namespace {

typedef int i32x2 __attribute__((ext_vector_type(2)));
typedef int i32x8 __attribute__((ext_vector_type(8)));

constexpr int kHcI8BK = 128;
constexpr int kHcI8BM = 64;
constexpr int kHcI8BN = 128;
constexpr int kHcI8HLd = kHcI8BN + 8;  // 136 halves (16B-aligned)
constexpr int kHcI8MaxInj = 8;

struct Exl3HcQuantArgs {
    const void* src;
    int8_t* dst_q;
    float* dst_sc;
    int kind;
    int rows;
    int K;
};

struct Exl3HcDownI8Args {
    const void* h;
    const float* part_sq;
    const float* scale;
    float* rinv_out;
    const int8_t* w_q;
    const float* w_sc;
    const uint16_t* w_raw;
    void* act;
    int8_t* act_q;
    float* act_sc;
    void* inject;
    float* z_out;
    int kind;
    int w_kind;
    int M;
    int streams;
    int hidden;
    int low;
    int nb_h;
    float eps;
    int m0;
    int m_count;
    int h_row_stride;
    int h_stream_stride;
};

struct Exl3HcUpI8Args {
    const void* act;
    const int8_t* act_q;
    const float* act_sc;
    const int8_t* w_up_q;
    const float* w_up_sc;
    const void* h;
    const float* rinv;
    const float* scale;
    void* mixed_out;
    float* g_out;
    const __half* suh[kHcMaxGroup];
    __half* xh[kHcMaxGroup];
    int rot_count;
    int kind;
    int M;
    int streams;
    int hidden;
    int low;
    int m0;
    int m_count;
    int h_row_stride;
    int h_stream_stride;
};

// 1-instruction hardware v_rcp_f32 sigmoid/silu (~1 ULP fp32 >> bf16 7-bit; avoids 15-inst IEEE fp32 divide).
__device__ __forceinline__ float i8_fast_sigmoid(float x) { return __builtin_amdgcn_rcpf(1.f + __expf(-x)); }
__device__ __forceinline__ float i8_fast_silu(float x) { return x * i8_fast_sigmoid(x); }

// Conflict-free XOR swizzle for BK=128 (16 x 8B units/row) int8 LDS tiles.
__device__ __forceinline__ int hc_i8_off128(int r, int u) { return r * 128 + 8 * (u ^ (r & 15)); }

__device__ __forceinline__ u32x4 hc_swap_halves(u32x4 v, bool swap) {
    return swap ? u32x4{v[2], v[3], v[0], v[1]} : v;
}

__device__ __forceinline__ void store_i8_128_swiz(int8_t* dst, int r, int c16, u32x4 v) {
    const int dst_c = c16 ^ ((r >> 1) & 7);
    *reinterpret_cast<u32x4*>(dst + r * 128 + 16 * dst_c) = hc_swap_halves(v, (r & 1) != 0);
}

// Guaranteed in [-127, 127] whenever |v| <= am and inv = 127.f / am (1 ULP at 127 is 7.6e-6 << 0.5).
__device__ __forceinline__ uint32_t hc_quant4_i8(float v0, float v1, float v2, float v3, float inv) {
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v0 * inv))));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v1 * inv))));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v2 * inv))));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v3 * inv))));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Fast 16-lane XOR max reduction: 2x 1-cycle DPP (xor 1, 2) + 2x ds_swizzle (xor 4, 8), zero address VGPRs.
__device__ __forceinline__ float hc_max_xor16(float am) {
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0xb1, 0xf, 0xf, true)));
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0x4e, 0xf, 0xf, true)));
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(am), 0x101f)));
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(am), 0x201f)));
    return am;
}

template <int Kind>
__device__ __forceinline__ void unpack_raw8_scaled(u32x4 raw, f32x4 s0, f32x4 s1, bool do_norm, float (&v)[8]) {
    const float sc[8] = {s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]};
    if constexpr (Kind == 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = raw[k];
            float a = __uint_as_float(w << 16);
            float b = __uint_as_float(w & 0xFFFF0000u);
            if (do_norm) {
                a *= sc[2 * k];
                b *= sc[2 * k + 1];
            }
            v[2 * k] = a;
            v[2 * k + 1] = b;
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = raw[k];
            const __half2 h2 = *reinterpret_cast<const __half2*>(&w);
            float a = __low2float(h2);
            float b = __high2float(h2);
            if (do_norm) {
                a *= sc[2 * k];
                b *= sc[2 * k + 1];
            }
            v[2 * k] = a;
            v[2 * k + 1] = b;
        }
    }
}

template <int Kind>
__device__ __forceinline__ u32x4 cvt_raw8_norm_t(u32x4 raw, float rv, f32x4 s0, f32x4 s1, bool do_norm) {
    if (!do_norm) return raw;
    u32x4 out;
    const float sc[8] = {s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]};
    if constexpr (Kind == 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = raw[k];
            const float a = (__uint_as_float(w << 16) * rv) * sc[2 * k];
            const float b = (__uint_as_float(w & 0xFFFF0000u) * rv) * sc[2 * k + 1];
            out[k] = pack2_bf16(a, b);
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = raw[k];
            const __half2 h2 = *reinterpret_cast<const __half2*>(&w);
            const float a = (__low2float(h2) * rv) * sc[2 * k];
            const float b = (__high2float(h2) * rv) * sc[2 * k + 1];
            out[k] = pack2_f16(a, b);
        }
    }
    return out;
}

__device__ __forceinline__ uint2 quant8_row128(const float (&v)[8], float& out_scale) {
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    am = hc_max_xor16(am);
    out_scale = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
    const float inv = am > 0.f ? (127.f / am) : 0.f;
    return uint2{hc_quant4_i8(v[0], v[1], v[2], v[3], inv), hc_quant4_i8(v[4], v[5], v[6], v[7], inv)};
}

__device__ __forceinline__ void deq_i32_fma(f32x4 sa, f32x4 sb, float wsc, i32x8 dv, f32x8& dst) {
    const float sc[8] = {sa[0] * wsc, sa[1] * wsc, sa[2] * wsc, sa[3] * wsc,
                         sb[0] * wsc, sb[1] * wsc, sb[2] * wsc, sb[3] * wsc};
    float o[8] = {dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6], dst[7]};
    const int iv[8] = {dv[0], dv[1], dv[2], dv[3], dv[4], dv[5], dv[6], dv[7]};
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = __builtin_fmaf(sc[e], static_cast<float>(iv[e]), o[e]);
    dst = f32x8{o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]};
}

__device__ __forceinline__ void mma_i8_128_1x1(const int8_t* xs, const int8_t* ws, const float* x_sc, float w_sc_col,
                                               int arow, int bcol, int rbase, int kh, f32x8& acc) {
#if TF_DEVICE_WMMA_GFX12
    i32x8 d0 = i32x8{};
#pragma clang loop unroll(disable)
    for (int kk = 0; kk < 8; ++kk) {
        const int u = 2 * kk + kh;
        const i32x2 a0 = *reinterpret_cast<const i32x2*>(xs + hc_i8_off128(arow, u));
        const i32x2 b0 = *reinterpret_cast<const i32x2*>(ws + hc_i8_off128(bcol, u));
        d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, d0, false);
    }
    deq_i32_fma(*reinterpret_cast<const f32x4*>(x_sc + rbase), *reinterpret_cast<const f32x4*>(x_sc + rbase + 4),
                w_sc_col, d0, acc);
#else
    (void)xs; (void)ws; (void)x_sc; (void)w_sc_col; (void)arow; (void)bcol; (void)rbase; (void)kh; (void)acc;
#endif
}

__device__ __forceinline__ void mma_i8_128_2x1(const int8_t* xs, const int8_t* ws, const float* x_sc, float w_sc_col,
                                               int arow, int bcol, int rbase0, int kh, f32x8& acc0, f32x8& acc1) {
#if TF_DEVICE_WMMA_GFX12
    i32x8 d0 = i32x8{}, d1 = i32x8{};
#pragma clang loop unroll(disable)
    for (int kk = 0; kk < 8; ++kk) {
        const int u = 2 * kk + kh;
        const i32x2 a0 = *reinterpret_cast<const i32x2*>(xs + hc_i8_off128(arow, u));
        const i32x2 a1 = *reinterpret_cast<const i32x2*>(xs + hc_i8_off128(arow + 16, u));
        const i32x2 b0 = *reinterpret_cast<const i32x2*>(ws + hc_i8_off128(bcol, u));
        d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, d0, false);
        d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, d1, false);
    }
    deq_i32_fma(*reinterpret_cast<const f32x4*>(x_sc + rbase0), *reinterpret_cast<const f32x4*>(x_sc + rbase0 + 4),
                w_sc_col, d0, acc0);
    deq_i32_fma(*reinterpret_cast<const f32x4*>(x_sc + rbase0 + 16), *reinterpret_cast<const f32x4*>(x_sc + rbase0 + 20),
                w_sc_col, d1, acc1);
#else
    (void)xs; (void)ws; (void)x_sc; (void)w_sc_col; (void)arow; (void)bcol; (void)rbase0; (void)kh; (void)acc0; (void)acc1;
#endif
}

__device__ __forceinline__ void mma_i8_128_1x2(const int8_t* xs, const int8_t* ws, const float* x_sc, const float* w_sc,
                                               int wr, int wc, int lane, f32x8 (&acc)[2]) {
#if TF_DEVICE_WMMA_GFX12
    const int c = lane & 15, h = lane >> 4;
    const int arow = wr * 16 + c;
    const int bcol0 = wc * 32 + c, bcol1 = bcol0 + 16;
    i32x8 d0 = i32x8{}, d1 = i32x8{};
#pragma clang loop unroll(disable)
    for (int kk = 0; kk < 8; ++kk) {
        const int u = 2 * kk + h;
        const i32x2 a0 = *reinterpret_cast<const i32x2*>(xs + hc_i8_off128(arow, u));
        const i32x2 b0 = *reinterpret_cast<const i32x2*>(ws + hc_i8_off128(bcol0, u));
        const i32x2 b1 = *reinterpret_cast<const i32x2*>(ws + hc_i8_off128(bcol1, u));
        d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, d0, false);
        d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, d1, false);
    }
    const int rbase = wr * 16 + 8 * h;
    const f32x4 sa = *reinterpret_cast<const f32x4*>(x_sc + rbase);
    const f32x4 sb = *reinterpret_cast<const f32x4*>(x_sc + rbase + 4);
    deq_i32_fma(sa, sb, w_sc[bcol0], d0, acc[0]);
    deq_i32_fma(sa, sb, w_sc[bcol1], d1, acc[1]);
#else
    (void)xs; (void)ws; (void)x_sc; (void)w_sc; (void)wr; (void)wc; (void)lane; (void)acc;
#endif
}

__device__ __forceinline__ void mma_i8_128_2x2(const int8_t* xs, const int8_t* ws, const float* x_sc, const float* w_sc,
                                               int wr, int wc, int lane, f32x8 (&acc)[2][2]) {
#if TF_DEVICE_WMMA_GFX12
    const int c = lane & 15, h = lane >> 4;
    const int arow0 = wr * 32 + c, arow1 = arow0 + 16;
    const int bcol0 = wc * 32 + c, bcol1 = bcol0 + 16;
    i32x8 d00 = i32x8{}, d01 = i32x8{}, d10 = i32x8{}, d11 = i32x8{};
#pragma clang loop unroll(disable)
    for (int kk = 0; kk < 8; ++kk) {
        const int u = 2 * kk + h;
        const i32x2 a0 = *reinterpret_cast<const i32x2*>(xs + hc_i8_off128(arow0, u));
        const i32x2 a1 = *reinterpret_cast<const i32x2*>(xs + hc_i8_off128(arow1, u));
        const i32x2 b0 = *reinterpret_cast<const i32x2*>(ws + hc_i8_off128(bcol0, u));
        const i32x2 b1 = *reinterpret_cast<const i32x2*>(ws + hc_i8_off128(bcol1, u));
        d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, d00, false);
        d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, d01, false);
        d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, d10, false);
        d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, d11, false);
    }
    const int rbase0 = wr * 32 + 8 * h;
    const float ws0 = w_sc[bcol0], ws1 = w_sc[bcol1];
    {
        const f32x4 sa = *reinterpret_cast<const f32x4*>(x_sc + rbase0);
        const f32x4 sb = *reinterpret_cast<const f32x4*>(x_sc + rbase0 + 4);
        deq_i32_fma(sa, sb, ws0, d00, acc[0][0]);
        deq_i32_fma(sa, sb, ws1, d01, acc[0][1]);
    }
    {
        const f32x4 sa = *reinterpret_cast<const f32x4*>(x_sc + rbase0 + 16);
        const f32x4 sb = *reinterpret_cast<const f32x4*>(x_sc + rbase0 + 20);
        deq_i32_fma(sa, sb, ws0, d10, acc[1][0]);
        deq_i32_fma(sa, sb, ws1, d11, acc[1][1]);
    }
#else
    (void)xs; (void)ws; (void)x_sc; (void)w_sc; (void)wr; (void)wc; (void)lane; (void)acc;
#endif
}

template <int BN, int Rows>
__device__ __forceinline__ void hc_down_i8_emit_q(float (&epi)[Rows][BN + 4], const Exl3HcDownI8Args& a,
                                                  int m0, int n0, int cnt, int rp) {
    const int tid = threadIdx.x;
    const int r0 = tid >> 4, c8 = tid & 15;
    if (r0 >= Rows || rp + r0 >= cnt) return;
    const long long grow = m0 + rp + r0;
    const int n_kb_low = a.low >> 7;
    const int kb0 = n0 >> 7;
    constexpr int kHalves = BN / 128;
#pragma unroll
    for (int hh = 0; hh < kHalves; ++hh) {
        const int col_blk = kb0 + hh;
        if (col_blk < n_kb_low) {
            const f32x4 a4 = *reinterpret_cast<const f32x4*>(&epi[r0][hh * 128 + c8 * 8]);
            const f32x4 b4 = *reinterpret_cast<const f32x4*>(&epi[r0][hh * 128 + c8 * 8 + 4]);
            const float v[8] = {a4[0], a4[1], a4[2], a4[3], b4[0], b4[1], b4[2], b4[3]};
            float sc_v = 0.f;
            const uint2 q2 = quant8_row128(v, sc_v);
            const long long dst_off = grow * a.low + col_blk * 128 + c8 * 8;
            *reinterpret_cast<uint2*>(a.act_q + dst_off) = q2;
            if (c8 == 0) a.act_sc[grow * n_kb_low + col_blk] = sc_v;
        }
    }
}
#include "exl3/exl3_hc_i8_down.hpp"
#include "exl3/exl3_hc_i8_up.hpp"
}  // namespace

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_quant_rows_i8(const Exl3HcQuantArgs a) {
    const int tid = threadIdx.x;
    const int r_loc = tid >> 4, c8 = tid & 15;
    const int kb = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y) * 16 + r_loc;
    if (row >= a.rows) return;
    const int n_kb = a.K >> 7;
    if (kb >= n_kb) return;
    const long long off = static_cast<long long>(row) * a.K + kb * 128 + c8 * 8;
    const u32x4 raw = *gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(a.src) + off));
    const f32x4 one4 = f32x4{1.f, 1.f, 1.f, 1.f};
    float v[8];
    if (a.kind == 2) {
        unpack_raw8_scaled<2>(raw, one4, one4, false, v);
    } else {
        unpack_raw8_scaled<1>(raw, one4, one4, false, v);
    }
    float sc = 0.f;
    *reinterpret_cast<uint2*>(a.dst_q + off) = quant8_row128(v, sc);
    if (c8 == 0) a.dst_sc[static_cast<long long>(row) * n_kb + kb] = sc;
}

#if TF_DEVICE_WMMA_GFX12
#define TF_HC_I8_2WG_LB __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define TF_HC_I8_2WG_LB __launch_bounds__(256)
#endif

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_down_i8_n128_bf16(const Exl3HcDownI8Args a) { hc_down_i8_n128_body<2, false>(a); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_down_i8_n128_f16(const Exl3HcDownI8Args a) { hc_down_i8_n128_body<1, false>(a); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_down_i8_n128_diag(const Exl3HcDownI8Args a) { hc_down_i8_n128_body<2, true>(a); }

extern "C" __global__ void TF_HC_I8_2WG_LB
tf_exl3_hc_down_i8_n256_bf16(const Exl3HcDownI8Args a) { hc_down_i8_m32n256_body<2, false>(a); }
extern "C" __global__ void TF_HC_I8_2WG_LB
tf_exl3_hc_down_i8_n256_f16(const Exl3HcDownI8Args a) { hc_down_i8_m32n256_body<1, false>(a); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_down_i8_n256_diag(const Exl3HcDownI8Args a) { hc_down_i8_m32n256_body<2, true>(a); }

extern "C" __global__ void __launch_bounds__(512)
tf_exl3_hc_down_i8_m64_bf16(const Exl3HcDownI8Args a) { hc_down_i8_m64ws32_body<2, false>(a); }
extern "C" __global__ void __launch_bounds__(512)
tf_exl3_hc_down_i8_m64_f16(const Exl3HcDownI8Args a) { hc_down_i8_m64ws32_body<1, false>(a); }
extern "C" __global__ void __launch_bounds__(512)
tf_exl3_hc_down_i8_m64_diag(const Exl3HcDownI8Args a) { hc_down_i8_m64ws32_body<2, true>(a); }

extern "C" __global__ void TF_HC_I8_2WG_LB
tf_exl3_hc_up_i8_qact_bf16(const Exl3HcUpI8Args a) { hc_up_i8_qact_body<2, false>(a); }
extern "C" __global__ void TF_HC_I8_2WG_LB
tf_exl3_hc_up_i8_qact_f16(const Exl3HcUpI8Args a) { hc_up_i8_qact_body<1, false>(a); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_up_i8_qact_diag(const Exl3HcUpI8Args a) { hc_up_i8_qact_body<2, true>(a); }

#undef TF_HC_I8_2WG_LB
