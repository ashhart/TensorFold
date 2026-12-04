// Frozen: ink-xpu-baseline's inkling_experts.cl (decode path) as it was, the planted-fault kernels removed
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_bfloat16_conversions : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

#define SG 16
#define TOK 8
#define HID 2304
#define MID 1152
#define NPAIR 1152 // row pairs a group: w13 rows (gate 2j, up 2j+1) for gate_up, output rows (2r, 2r+1) for down

inline float bf(ushort v) { return as_float((uint)v << 16); }
inline ushort to_bf(float f) {
    if (isnan(f)) return (ushort)0xffc0; // the nGEN prompt GEMMs emit this NaN
    uint u = as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}

// Two bytes of an e4m3 word (bytes b and b + 2) as one half2 of value * 2^-8: exponent and mantissa move up 7 bits.
inline float2 fp8_pair(uint w, uint b) {
    const uint t = (w >> (8 * b)) & 0x00FF00FFu;
    return convert_float2(as_half2(((t & 0x007F007Fu) << 7) | ((t & 0x00800080u) << 8)));
}

// e8m0 byte e as 2^(e - 127) * 2^8 (undoes the codes' 2^-8); the extremes go through ldexp, 255 is NaN.
inline float scale_e8m0(uchar e) {
    if (e == 255) return NAN;
    if (e >= 1 && e <= 246) return as_float((uint)(e + 8) << 23);
    return ldexp(1.0f, (int)e - 119);
}

// Planted faults of the controls (NVFP4 gate_up): 1 drops NaN x, 2 writes an input, 3 loses a group, 4 half sums.

// tanh by series near zero and by exp elsewhere, saturated beyond 9; NaN stays NaN.
inline float tanh_fast(float a) {
    const float m = fabs(a);
    if (!(m < 9.0f)) return isnan(a) ? a : copysign(1.0f, a);
    if (m < 0.25f) {
        const float a2 = a * a;
        return a * fma(a2, fma(a2, fma(a2, -17.0f / 315.0f, 2.0f / 15.0f), -1.0f / 3.0f), 1.0f);
    }
    const float t = native_exp(2.0f * a);
    return native_divide(t - 1.0f, t + 1.0f);
}

inline float softcap(float v, float cap) { return tanh_fast(v / cap) * cap; }
inline float sigmoid(float v) { return native_recip(1.0f + native_exp(-v)); }

// SwiGLU of Inkling's experts on the bf16-rounded gate and up: bf16(softcap(g, 4) * sigmoid(g) * softcap(u, 25)).
inline ushort swiglu(float gate, float up) {
    const float g = bf(to_bf(gate)), u = bf(to_bf(up));
    return to_bf(softcap(g, 4.0f) * sigmoid(g) * softcap(u, 25.0f));
}

// MXFP8 as pack8's tiles: 16 stored rows x 16 k, a lane's words 16 apart
#define UNR 8 // k groups of 16 whose loads are in flight
inline uint pack2(float lo, float hi) { return (as_uint(hi) & 0xffff0000u) | (as_uint(lo) >> 16); }

inline float8 mx_tile_acc(global const uint *wt, global const uint *sc, ulong tile0, ulong sc0, uint NIN, global const ushort *x, uint nt) {
    float8 acc = (float8)(0.0f);
    for (uint g0 = 0; g0 < NIN / 16; g0 += UNR) {
        uint w[UNR][4];
#pragma unroll
        for (uint u = 0; u < UNR; u++)
#pragma unroll
            for (uint i = 0; i < 4; i++) w[u][i] = intel_sub_group_block_read(wt + (tile0 + g0 + u) * 64 + i * 16);
        const uint s4 = intel_sub_group_block_read(sc + sc0 + (g0 / 8) * 16);
        ushort8 a[UNR];
#pragma unroll
        for (uint u = 0; u < UNR; u++)
            intel_sub_group_2d_block_read_16b_8r16x1c((global void *)x, NIN * 2, nt, NIN * 2, (int2)((g0 + u) * 16, 0), (private ushort *)&a[u]);
#pragma unroll
        for (uint u = 0; u < UNR; u++) {
            const float s = scale_e8m0((uchar)(s4 >> (8 * (u / 2))));
            uint d[8];
#pragma unroll
            for (uint k = 0; k < 4; k++) {
                const float2 lo = fp8_pair(w[u][k], 0) * s, hi = fp8_pair(w[u][k], 1) * s;
                d[2 * k] = pack2(lo.x, lo.y);
                d[2 * k + 1] = pack2(hi.x, hi.y);
            }
            const int8 b = as_int8((uint8)(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]));
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(a[u]), b, acc);
        }
    }
    return acc;
}

// One sub-group a row tile (16 stored rows) over all k; extra args: nt (rows, at most 8), ng (groups
#define MX_KERNEL(NAME, NIN_, NOUT_, SWI)                                                                                  \
    __attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(64, 1, 1))) __kernel void NAME(     \
        __global const uint *wt, __global const uint *sc, __global const float *fac, __global const uint *grp,             \
        __global const ushort *xin, __global void *out, uint epi, uint nt, uint ng) {                                      \
        const uint lane = get_sub_group_local_id();                                                                        \
        if (ng >> 31) ng = grp[128];                                                                                       \
        const uint tiles = ng * (NOUT_ / 16), nthr = get_num_groups(0) * 4, tid = get_group_id(0) * 4 + get_sub_group_id(); \
        for (uint tt = tid; tt < tiles; tt += nthr) {                                                                      \
            const uint gi = tt / (NOUT_ / 16), nb = tt % (NOUT_ / 16);                                                     \
            const ulong e = grp[2 * gi];                                                                                   \
            const uint mask = grp[2 * gi + 1];                                                                             \
            if (mask == 0u) continue;                                                                                      \
            const ulong tile0 = (e * (NOUT_ / 16) + nb) * (NIN_ / 16), sc0 = (e * (NOUT_ / 16) + nb) * (NIN_ / 128) * 16; \
            __global const ushort *x = SWI ? xin : xin + (ulong)gi * nt * NIN_;                                            \
            const float8 acc = mx_tile_acc(wt, sc, tile0, sc0, NIN_, x, nt);                                               \
            float o8[8];                                                                                                   \
            *(float8 *)o8 = acc;                                                                                           \
            for (uint t = 0; t < 8; t++) {                                                                                 \
                if (t >= nt || !((mask >> t) & 1u)) continue;                                                              \
                const float v = o8[t];                                                                                     \
                const ulong o = ((ulong)gi * nt + t) * (SWI ? 2 * MID : NOUT_) + 16 * nb + lane;                           \
                if (SWI && epi != 0) {                                                                                     \
                    const float u2 = intel_sub_group_shuffle_down(v, v, 1u);                                               \
                    if ((lane & 1) == 0) ((__global ushort *)out)[o / 2] = swiglu(v, u2);                                  \
                } else if (epi == 0) ((__global float *)out)[o] = v;                                                       \
                else ((__global ushort *)out)[o] = to_bf(v);                                                               \
            }                                                                                                              \
        }                                                                                                                  \
    }
MX_KERNEL(ink_mxfp8_gate_up, HID, 2 * MID, 1)
MX_KERNEL(ink_mxfp8_down, MID, HID, 0)

// NVFP4, moved at load into tiles (inkling_pack.zig): DPAS B tiles of 16 stored rows x 16 k built in registers.

// bf16((code * scale) * f) is the pattern W1 + m (W3 - W1) + 128 e, W1 = bf16((0.5 |s|) |f|), W3 = bf16((1.5 |s|) |f|).

// The sign is folded into the code at load; x rows are the A operand, the sums the DPAS's FP32.

// Dword d of a lane's tile (weights 2d, 2d + 1) is rotr(word, R) masked: per half m at bit 0, e at 7-8, sign at 15.

// v = wb + m q + f on the integer pipe, q = W3 - W1 - 1 taking back the m that f adds.

// Zero, slot (e, m) = (3, 1), alone reaches th = W3 + 384 (th = 0 for a zero scale): times 0 as fp16 it is +-0.

// The identity check at load keeps every such pattern below fp16's infinity, so the float pipe can do that part.
#define FP4_DW(OUT, W, ROT, WB, Q, TH)                                                                                  \
    __asm__("{\n.decl F v_type=G type=ud num_elts=16\n.decl M v_type=G type=ud num_elts=16\n"                          \
            ".decl P1 v_type=P num_elts=32\n"                                                                           \
            ".decl VH v_type=G type=hf num_elts=32 alias=<%0, 0>\n"                                                     \
            ".decl QW v_type=G type=uw num_elts=32 alias=<%3, 0>\n.decl TH v_type=G type=hf num_elts=32 alias=<%4, 0>\n" \
            ROT "and (M1_NM, 16) M(0,0)<1> F(0,0)<1;1,0> 0x10001:ud\n"                                                   \
            "mul (M1_NM, 16) M(0,0)<1> M(0,0)<1;1,0> QW(0,0)<2;1,0>\n"                                                  \
            "add3 (M1_NM, 16) %0(0,0)<1> %2(0,0)<1;1,0> M(0,0)<1;1,0> F(0,0)<1;1,0>\n"                                  \
            "cmp.ge (M1_NM, 32) P1 (abs)VH(0,0)<1;1,0> TH(0,0)<1;1,0>\n"                                                \
            "(P1) mul (M1_NM, 32) VH(0,0)<1> VH(0,0)<1;1,0> 0x0:hf\n}\n"                                                \
            : "=rw"(OUT) : "rw"(W), "rw"(WB), "rw"(Q), "rw"(TH))
#define ROT0 "and (M1_NM, 16) F(0,0)<1> %1(0,0)<1;1,0> 0x81818181:ud\n"
#define ROTR(R) "ror (M1_NM, 16) F(0,0)<1> %1(0,0)<1;1,0> " #R ":ud\nand (M1_NM, 16) F(0,0)<1> F(0,0)<1;1,0> 0x81818181:ud\n"

inline int8 fp4_tile(uint w0, uint w1, uint sb, float fa) {
    const float h = convert_float(as_half((ushort)((sb & 0x7fu) << 7))); // |s| * 2^-8, exact
    const float v1 = (h * 0x1p7f) * fa, v3 = (h * 0x1.8p8f) * fa;
    const uint b1 = intel_convert_bfloat16_as_ushort(v1), b3 = intel_convert_bfloat16_as_ushort(v3);
    const uint wb = b1 * 0x10001u, q = b3 - b1 - 1u, th = v1 == 0.0f ? 0u : (b3 + 384u) * 0x10001u;
    uint d0, d1, d2, d3, d4, d5, d6, d7;
    FP4_DW(d0, w0, ROT0, wb, q, th); FP4_DW(d1, w0, ROTR(2), wb, q, th);
    FP4_DW(d2, w0, ROTR(4), wb, q, th); FP4_DW(d3, w0, ROTR(6), wb, q, th);
    FP4_DW(d4, w1, ROT0, wb, q, th); FP4_DW(d5, w1, ROTR(2), wb, q, th);
    FP4_DW(d6, w1, ROTR(4), wb, q, th); FP4_DW(d7, w1, ROTR(6), wb, q, th);
    return as_int8((uint8)(d0, d1, d2, d3, d4, d5, d6, d7));
}

#define LA 2 // steps of 4 tiles whose loads are in flight

// One step of 4 tiles for M token rows, M the DPAS repeat count (1, 2, 4 or 8, the smallest holding nt).

// A row's sums do not depend on M; A comes by 2D reads (rows past nt read as zero) or, for one row, a block read.
#define NV_STEP(M, c, s, i, NIN)                                                                                        \
    {                                                                                                                   \
        const int k0 = 64 * (i);                                                                                        \
        AT(M) a[4];                                                                                                     \
        NV_A##M(a, k0, NIN)                                                                                             \
        __attribute__((opencl_unroll_hint)) for (uint t = 0; t < 4; t++) {                                              \
            if (fault == 3 && k0 == NIN - 64 && t == 3) continue;                                                       \
            const int8 b = fp4_tile(c[2 * t], c[2 * t + 1], (s >> (8 * t)) & 0xffu, fa);                                \
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short##M(a_fix##M(a[t], fault)), b, acc);              \
            if (fault == 4) acc = CVTF(M)(CVTH(M)(acc));                                                                \
        }                                                                                                               \
    }
#define AT(M) AT_##M
#define AT_1 ushort
#define AT_2 ushort2
#define AT_4 ushort4
#define AT_8 ushort8
#define as_short1 as_short
#define CVTF(M) CVTF_##M
#define CVTF_1 convert_float
#define CVTF_2 convert_float2
#define CVTF_4 convert_float4
#define CVTF_8 convert_float8
#define CVTH(M) CVTH_##M
#define CVTH_1 convert_half
#define CVTH_2 convert_half2
#define CVTH_4 convert_half4
#define CVTH_8 convert_half8
#define NV_A1(a, k0, NIN)                                                                                               \
    intel_sub_group_2d_block_read_16b_1r16x2c((global void *)x, NIN * 2, 1, NIN * 2, (int2)(k0, 0), &a[0]);           \
    intel_sub_group_2d_block_read_16b_1r16x2c((global void *)x, NIN * 2, 1, NIN * 2, (int2)(k0 + 32, 0), &a[2]);
#define NV_A2D(a, k0, NIN, R)                                                                                           \
    intel_sub_group_2d_block_read_16b_##R##r16x2c((global void *)x, NIN * 2, nt, NIN * 2, (int2)(k0, 0),               \
                                                 (private ushort *)&a[0]);                                              \
    intel_sub_group_2d_block_read_16b_##R##r16x2c((global void *)x, NIN * 2, nt, NIN * 2, (int2)(k0 + 32, 0),          \
                                                 (private ushort *)&a[2]);
#define NV_A2(a, k0, NIN) NV_A2D(a, k0, NIN, 2)
#define NV_A4(a, k0, NIN) NV_A2D(a, k0, NIN, 4)
#define NV_A8(a, k0, NIN) NV_A2D(a, k0, NIN, 8)

inline ushort a_fix1(ushort a, uint fault) { return fault == 1 && (a & 0x7fff) > 0x7f80 ? 0 : a; }
inline ushort2 a_fix2(ushort2 a, uint fault) { return fault == 1 ? select(a, (ushort2)0, (a & (ushort2)0x7fff) > (ushort2)0x7f80) : a; }
inline ushort4 a_fix4(ushort4 a, uint fault) { return fault == 1 ? select(a, (ushort4)0, (a & (ushort4)0x7fff) > (ushort4)0x7f80) : a; }
inline ushort8 a_fix8(ushort8 a, uint fault) { return fault == 1 ? select(a, (ushort8)0, (a & (ushort8)0x7fff) > (ushort8)0x7f80) : a; }

// Where row tile t's codes and scales start.
#define NV_PTRS(t, CW, SW, NIN, NOUT)                                                                                   \
    {                                                                                                                   \
        const ulong tile0 = ((ulong)grp[2 * ((t) / (NOUT / 16))] * (NOUT / 16) + (t) % (NOUT / 16)) * (NIN / 16);      \
        CW = wt + tile0 * 32;                                                                                           \
        SW = sc + tile0 * 4;                                                                                            \
    }

// A sub-group's row tiles for M rows as one stream of steps: the next tile's first loads leave in the current's last.

// After each tile its M rows' outputs; gate_up pairs adjacent lanes into SwiGLU.
#define NV_LOOP(M, NIN, NOUT, SWI)                                                                                      \
    {                                                                                                                   \
        __global const uint *cw, *sw;                                                                                   \
        NV_PTRS(tt0, cw, sw, NIN, NOUT)                                                                                 \
        uint8 cb[LA];                                                                                                   \
        uint sbuf[LA];                                                                                                  \
        __attribute__((opencl_unroll_hint)) for (uint j = 0; j < LA; j++) {                                             \
            cb[j] = intel_sub_group_block_read8(cw + j * 128);                                                          \
            sbuf[j] = intel_sub_group_block_read(sw + j * 16);                                                          \
        }                                                                                                               \
        for (uint tt = tt0; tt < tiles; tt += used) {                                                                   \
            const uint gi = tt / (NOUT / 16), nb = tt % (NOUT / 16), mask = grp[2 * gi + 1];                            \
            const bool more = tt + used < tiles;                                                                        \
            __global const uint *cw2 = cw, *sw2 = sw;                                                                   \
            if (more) NV_PTRS(tt + used, cw2, sw2, NIN, NOUT)                                                           \
            __global const ushort *x = SWI ? xin : xin + (ulong)gi * nt * NIN;                                         \
            const float fa = fabs(fac[grp[2 * gi]]);                                                                    \
            CVTF_T(M) acc = 0.0f;                                                                                       \
            for (uint i = 0; i < STEPS; i += LA) {                                                                      \
                __attribute__((opencl_unroll_hint)) for (uint j = 0; j < LA; j++) {                                     \
                    uint8 n = cb[j];                                                                                    \
                    uint m = sbuf[j];                                                                                   \
                    const uint ahead = i + j + LA;                                                                      \
                    if (ahead < STEPS) {                                                                                \
                        n = intel_sub_group_block_read8(cw + ahead * 128);                                              \
                        m = intel_sub_group_block_read(sw + ahead * 16);                                                \
                    } else if (more) {                                                                                  \
                        n = intel_sub_group_block_read8(cw2 + (ahead - STEPS) * 128);                                   \
                        m = intel_sub_group_block_read(sw2 + (ahead - STEPS) * 16);                                     \
                    }                                                                                                   \
                    NV_STEP(M, cb[j], sbuf[j], i + j, NIN)                                                              \
                    cb[j] = n;                                                                                          \
                    sbuf[j] = m;                                                                                        \
                }                                                                                                       \
            }                                                                                                           \
            cw = cw2;                                                                                                   \
            sw = sw2;                                                                                                   \
            if (fault == 2 && lane == 0 && tt == 0) ((__global uchar *)sc)[0] ^= 1;                                     \
            float o8[M];                                                                                                \
            *(CVTF_T(M) *)o8 = acc;                                                                                     \
            for (uint t = 0; t < M; t++) {                                                                              \
                if (!((mask >> t) & 1u)) continue;                                                                      \
                const float v = o8[t];                                                                                  \
                const ulong o = ((ulong)gi * nt + t) * (SWI ? 2 * MID : NOUT) + 16 * nb + lane;                        \
                if (SWI && epi != 0) {                                                                                  \
                    const float u = intel_sub_group_shuffle_down(v, v, 1u);                                             \
                    if ((lane & 1) == 0) ((__global ushort *)out)[o / 2] = swiglu(v, u);                               \
                } else if (epi == 0) ((__global float *)out)[o] = v;                                                    \
                else ((__global ushort *)out)[o] = to_bf(v);                                                            \
            }                                                                                                           \
        }                                                                                                               \
    }
#define CVTF_T(M) CVTF_T_##M
#define CVTF_T_1 float
#define CVTF_T_2 float2
#define CVTF_T_4 float4
#define CVTF_T_8 float8

// One wave of 2048 sub-groups; the `used` ones with work spread evenly over it, sub-group u taking tiles u, u + used.

// Each row tile is one sub-group's over all k, so no row's sum depends on the batch; extra args: nt, ng (groups).
#define NV_KERNEL(NAME, NIN, NOUT, SWI, FAULT)                                                                          \
    __attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(64, 1, 1))) __kernel void NAME(  \
        __global const uint *wt, __global const uint *sc, __global const float *fac, __global const uint *grp,         \
        __global const ushort *xin, __global void *out, uint epi, uint nt, uint ng) {                                  \
        const uint STEPS = NIN / 64, fault = FAULT, lane = get_sub_group_local_id();                                   \
        if (ng >> 31) ng = grp[128];                  \
        const uint tiles = ng * (NOUT / 16), nthr = get_num_groups(0) * 4, tid = get_group_id(0) * 4 + get_sub_group_id(); \
        const uint per = (tiles + nthr - 1) / nthr, used = (tiles + per - 1) / per;                                     \
        if ((ulong)tid * used % nthr >= used) return;                                                                   \
        const uint tt0 = (uint)((ulong)tid * used / nthr);                                                              \
        if (nt == 1) NV_LOOP(1, NIN, NOUT, SWI)                                                                         \
        else if (nt == 2) NV_LOOP(2, NIN, NOUT, SWI)                                                                    \
        else if (nt <= 4) NV_LOOP(4, NIN, NOUT, SWI)                                                                    \
        else NV_LOOP(8, NIN, NOUT, SWI)                                                                                 \
    }

NV_KERNEL(ink_nvfp4_gate_up, HID, 2 * MID, 1, 0)
NV_KERNEL(ink_nvfp4_down, MID, HID, 0, 0)
