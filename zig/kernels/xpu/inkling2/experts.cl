// Inkling 2 routed experts, decode path
#include "experts_common.h"

#ifndef COMBINE_FAULT
#define COMBINE_FAULT 0
#endif
#ifndef SCATTER_FAULT
#define SCATTER_FAULT 0
#endif
#define UNR 8  // MXFP8: k groups of 16 whose loads are in flight
#define LA 2   // NVFP4: steps of 4 tiles whose loads are in flight

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(N, 1, 1))) __kernel

// One row's expert groups for the grouped GEMVs: group g is expert pick[g] with token mask 1.
KERNEL(16) void ink2_grp(global const int *pick, global uint *grp, int K) {
  const int g = get_local_id(0);
  if (g < K) {
    grp[2 * g] = (uint)pick[g];
    grp[2 * g + 1] = 1u;
  }
}

// The expert groups of n = K R picks (row g / K, slot g % K), one group a distinct expert in order of first pick
KERNEL(64) void ink2_grp_rows(global const int *pick, global uint *grp, int n, int K) {
  local int le[64], rank[64];
  local uchar first[64];
  const int g = get_local_id(0);
  const int e = g < n ? pick[g] : -1;
  le[g] = e;
  if (g < n) {
    grp[2 * g] = 0u;
    grp[2 * g + 1] = 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  uint mask = 0u;
  bool f = g < n;
  for (int j = 0; j < n && g < n; j++)
    if (le[j] == e) {
      mask |= 1u << (j / K);
      if (j < g) f = false;
    }
  first[g] = f;
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  int r = 0;
  for (int j = 0; j < g; j++) r += first[j];
  rank[g] = r;
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  if (f) {
    grp[2 * r] = (uint)e;
    grp[2 * r + 1] = mask;
  }
  if (g < n) {
    int j = 0;
    while (le[j] != e) j++;
    grp[GRP_MAP + g] = (uint)rank[j];
  }
  if (g == n - 1) grp[GRP_N] = (uint)(r + (f ? 1 : 0));
}

// Pick g's expert output from the grouped layout [group][R][C] to [row][k][C]
KERNEL(64) void ink2_eo_scatter(global const ushort *src, global ushort *dst, global const uint *grp, int R, int C, int K) {
  const int c = get_group_id(0) * 64 + get_local_id(0), g = get_group_id(1);
  if (c < C) dst[(long)g * C + c] = src[((long)grp[GRP_MAP + g] * R + (SCATTER_FAULT ? (g / K + 1) % R : g / K)) * C + c];
}

// A window's rows regathered: dst row g is src row idx[g], 8 bf16 an item; grid {cdiv(C / 8, 64), rows}.
KERNEL(64) void ink2_exp_rows(global const ushort8 *src, global const uint *idx, global ushort8 *dst, int C8) {
  const int c = get_group_id(0) * 64 + get_local_id(0), g = get_group_id(1);
  if (c < C8) dst[(long)g * C8 + c] = src[(long)idx[g] * C8 + c];
}

// The experts' sum of a row
KERNEL(64) void ink2_exp_combine(global const ushort *eo, global const float *ew, global ushort *out, int K, int C) {
  const int c = get_group_id(0) * 64 + get_local_id(0), t = get_group_id(1);
  if (c >= C) return;
  float acc = 0.0f;
#if COMBINE_FAULT == 1
  for (int k = K - 1; k >= 0; k--) acc += ew[(long)t * K + k] * bf(eo[((long)t * K + k) * C + c]);
#else
  for (int k = 0; k < K; k++) acc += ew[(long)t * K + k] * bf(eo[((long)t * K + k) * C + c]);
#endif
  uint u = as_uint(acc);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    out[(long)t * C + c] = (ushort)((u >> 16) | 0x40u);
    return;
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  out[(long)t * C + c] = (ushort)(u >> 16);
}

// MXFP8 as pack8's tiles: 16 stored rows x 16 k, a lane's words 16 apart
inline float8 mx_tile_acc(global const uint *wt, global const uint *sc, ulong tile0, ulong sc0, uint nin, global const ushort *x, uint nt, uint fault) {
  float8 acc = (float8)(0.0f);
  for (uint h = 0; h < nin / 16; h += UNR) {
    const uint g0 = fault == 1 ? nin / 16 - UNR - h : h;  // a planted fault walks the blocks of 8 groups last to first
    uint w[UNR][4];
#pragma unroll
    for (uint u = 0; u < UNR; u++)
#pragma unroll
      for (uint i = 0; i < 4; i++) w[u][i] = intel_sub_group_block_read(wt + (tile0 + g0 + u) * 64 + i * 16);
    const uint s4 = intel_sub_group_block_read(sc + sc0 + (g0 / 8) * 16);
    ushort8 a[UNR];
#pragma unroll
    for (uint u = 0; u < UNR; u++)
      intel_sub_group_2d_block_read_16b_8r16x1c((global void *)x, nin * 2, nt, nin * 2, (int2)((g0 + u) * 16, 0), (private ushort *)&a[u]);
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
#define MX_KERNEL(NAME, SWI, FAULT)                                                                                       \
  KERNEL(64) void NAME(__global const uint *wt, __global const uint *sc, __global const float *fac, __global const uint *grp, \
                       __global const ushort *xin, __global void *out, uint epi, uint nt, uint ng, uint nin, uint nout) {    \
    const uint lane = get_sub_group_local_id();                                                                              \
    if (ng >> 31) ng = grp[GRP_N];                                                                                           \
    const uint tiles = ng * (nout / 16), nthr = get_num_groups(0) * 4, tid = get_group_id(0) * 4 + get_sub_group_id();      \
    for (uint tt = tid; tt < tiles; tt += nthr) {                                                                            \
      const uint gi = tt / (nout / 16), nb = tt % (nout / 16);                                                               \
      const ulong e = grp[2 * gi];                                                                                           \
      const uint mask = grp[2 * gi + 1];                                                                                     \
      if (mask == 0u) continue;                                                                                              \
      const ulong tile0 = (e * (nout / 16) + nb) * (nin / 16), sc0 = (e * (nout / 16) + nb) * (nin / 128) * 16;             \
      __global const ushort *x = (SWI) ? xin : xin + (ulong)gi * nt * nin;                                                   \
      const float8 acc = mx_tile_acc(wt, sc, tile0, sc0, nin, x, nt, FAULT);                                                        \
      float o8[8];                                                                                                           \
      *(float8 *)o8 = acc;                                                                                                   \
      for (uint t = 0; t < 8; t++) {                                                                                         \
        if (t >= nt || !((mask >> t) & 1u)) continue;                                                                        \
        const float v = o8[t];                                                                                               \
        const ulong o = ((ulong)gi * nt + t) * nout + 16 * nb + lane;                                                        \
        EXP_STORE(SWI, out, o, epi, v, lane)                                                                                 \
      }                                                                                                                      \
    }                                                                                                                        \
  }
#ifndef EXPERTS_NO_KERNELS
MX_KERNEL(ink2_mxfp8_gate_up, 1, 0)
MX_KERNEL(ink2_mxfp8_down, 0, 0)
#endif

// NVFP4, moved at load into tiles (xpu_experts_pack.zig): DPAS B tiles of 16 stored rows x 16 k built in registers.
#define FP4_DW(OUT, W, ROT, WB, Q, TH)                                                                     \
  __asm__("{\n.decl F v_type=G type=ud num_elts=16\n.decl M v_type=G type=ud num_elts=16\n"              \
          ".decl P1 v_type=P num_elts=32\n"                                                                \
          ".decl VH v_type=G type=hf num_elts=32 alias=<%0, 0>\n"                                          \
          ".decl QW v_type=G type=uw num_elts=32 alias=<%3, 0>\n.decl TH v_type=G type=hf num_elts=32 alias=<%4, 0>\n" \
          ROT "and (M1_NM, 16) M(0,0)<1> F(0,0)<1;1,0> 0x10001:ud\n"                                      \
          "mul (M1_NM, 16) M(0,0)<1> M(0,0)<1;1,0> QW(0,0)<2;1,0>\n"                                       \
          "add3 (M1_NM, 16) %0(0,0)<1> %2(0,0)<1;1,0> M(0,0)<1;1,0> F(0,0)<1;1,0>\n"                       \
          "cmp.ge (M1_NM, 32) P1 (abs)VH(0,0)<1;1,0> TH(0,0)<1;1,0>\n"                                     \
          "(P1) mul (M1_NM, 32) VH(0,0)<1> VH(0,0)<1;1,0> 0x0:hf\n}\n"                                     \
          : "=rw"(OUT) : "rw"(W), "rw"(WB), "rw"(Q), "rw"(TH))
#define ROT0 "and (M1_NM, 16) F(0,0)<1> %1(0,0)<1;1,0> 0x81818181:ud\n"
#define ROTR(R) "ror (M1_NM, 16) F(0,0)<1> %1(0,0)<1;1,0> " #R ":ud\nand (M1_NM, 16) F(0,0)<1> F(0,0)<1;1,0> 0x81818181:ud\n"

// bf16 of a finite fp32 v, as the planted fault 6 takes it (the low half dropped) or as the converter rounds it.
inline uint to_bf_w(float v, uint fault) { return fault == 6 ? as_uint(v) >> 16 : intel_convert_bfloat16_as_ushort(v); }

inline int8 fp4_tile(uint w0, uint w1, uint sb, float fa, uint fault) {
  const float h = convert_float(as_half((ushort)((sb & 0x7fu) << 7)));  // |s| * 2^-8, exact
  const float v1 = (h * 0x1p7f) * fa, v3 = (h * 0x1.8p8f) * fa;
  const uint b1 = to_bf_w(v1, fault), b3 = to_bf_w(v3, fault);
  const uint wb = b1 * 0x10001u, q = b3 - b1 - 1u, th = v1 == 0.0f ? 0u : (b3 + 384u) * 0x10001u;
  uint d0, d1, d2, d3, d4, d5, d6, d7;
  FP4_DW(d0, w0, ROT0, wb, q, th);
  FP4_DW(d1, w0, ROTR(2), wb, q, th);
  FP4_DW(d2, w0, ROTR(4), wb, q, th);
  FP4_DW(d3, w0, ROTR(6), wb, q, th);
  FP4_DW(d4, w1, ROT0, wb, q, th);
  FP4_DW(d5, w1, ROTR(2), wb, q, th);
  FP4_DW(d6, w1, ROTR(4), wb, q, th);
  FP4_DW(d7, w1, ROTR(6), wb, q, th);
  return as_int8((uint8)(d0, d1, d2, d3, d4, d5, d6, d7));
}

// One step of 4 tiles for M token rows, M the DPAS repeat count (1, 2, 4 or 8, the smallest holding nt).
#define NV_STEP(M, c, s, i, nin)                                                                          \
  {                                                                                                       \
    const int k0 = 64 * (i);                                                                              \
    AT(M) a[4];                                                                                           \
    NV_A##M(a, k0, nin)                                                                                   \
    __attribute__((opencl_unroll_hint)) for (uint u = 0; u < 4; u++) {                                    \
      const uint t = fault == 5 ? 3 - u : u;                                                              \
      if (fault == 3 && k0 == (int)nin - 64 && t == 3) continue;                                          \
      const int8 b = fp4_tile(c[2 * t], c[2 * t + 1], (s >> (8 * t)) & 0xffu, fa, fault);                 \
      acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short##M(a_fix##M(a[t], fault)), b, acc);         \
      if (fault == 4) acc = CVTF(M)(CVTH(M)(acc));                                                        \
    }                                                                                                     \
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
#define NV_A1(a, k0, nin)                                                                                     \
  intel_sub_group_2d_block_read_16b_1r16x2c((global void *)x, nin * 2, 1, nin * 2, (int2)(k0, 0), &a[0]);   \
  intel_sub_group_2d_block_read_16b_1r16x2c((global void *)x, nin * 2, 1, nin * 2, (int2)(k0 + 32, 0), &a[2]);
#define NV_A2D(a, k0, nin, R)                                                                                          \
  intel_sub_group_2d_block_read_16b_##R##r16x2c((global void *)x, nin * 2, nt, nin * 2, (int2)(k0, 0), (private ushort *)&a[0]); \
  intel_sub_group_2d_block_read_16b_##R##r16x2c((global void *)x, nin * 2, nt, nin * 2, (int2)(k0 + 32, 0), (private ushort *)&a[2]);
#define NV_A2(a, k0, nin) NV_A2D(a, k0, nin, 2)
#define NV_A4(a, k0, nin) NV_A2D(a, k0, nin, 4)
#define NV_A8(a, k0, nin) NV_A2D(a, k0, nin, 8)

inline ushort a_fix1(ushort a, uint fault) { return fault == 1 && (a & 0x7fff) > 0x7f80 ? 0 : a; }
inline ushort2 a_fix2(ushort2 a, uint fault) { return fault == 1 ? select(a, (ushort2)0, (a & (ushort2)0x7fff) > (ushort2)0x7f80) : a; }
inline ushort4 a_fix4(ushort4 a, uint fault) { return fault == 1 ? select(a, (ushort4)0, (a & (ushort4)0x7fff) > (ushort4)0x7f80) : a; }
inline ushort8 a_fix8(ushort8 a, uint fault) { return fault == 1 ? select(a, (ushort8)0, (a & (ushort8)0x7fff) > (ushort8)0x7f80) : a; }

// Where row tile t's codes and scales start.
#define NV_PTRS(t, CW, SW, nin, nout)                                                                          \
  {                                                                                                            \
    const ulong tile0 = ((ulong)grp[2 * ((t) / (nout / 16))] * (nout / 16) + (t) % (nout / 16)) * (nin / 16); \
    CW = wt + tile0 * 32;                                                                                      \
    SW = sc + tile0 * 4;                                                                                       \
  }

// A sub-group's row tiles for M rows as one stream of steps: the next tile's first loads leave in the current's last.
#define NV_LOOP(M, nin, nout, SWI)                                                                                    \
  {                                                                                                                   \
    __global const uint *cw, *sw;                                                                                     \
    NV_PTRS(tt0, cw, sw, nin, nout)                                                                                   \
    uint8 cb[LA];                                                                                                     \
    uint sbuf[LA];                                                                                                    \
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < LA; j++) {                                               \
      cb[j] = intel_sub_group_block_read8(cw + j * 128);                                                              \
      sbuf[j] = intel_sub_group_block_read(sw + j * 16);                                                              \
    }                                                                                                                 \
    for (uint tt = tt0; tt < tiles; tt += used) {                                                                     \
      const uint gi = tt / (nout / 16), nb = tt % (nout / 16), mask = grp[2 * gi + 1];                                \
      const bool more = tt + used < tiles;                                                                            \
      __global const uint *cw2 = cw, *sw2 = sw;                                                                       \
      if (more) NV_PTRS(tt + used, cw2, sw2, nin, nout)                                                               \
      __global const ushort *x = (SWI) ? xin : xin + (ulong)gi * nt * nin;                                            \
      const float fa = fabs(fac[grp[2 * gi]]);                                                                        \
      CVTF_T(M) acc = 0.0f;                                                                                           \
      for (uint i = 0; i < STEPS; i += LA) {                                                                          \
        __attribute__((opencl_unroll_hint)) for (uint j = 0; j < LA; j++) {                                           \
          uint8 n = cb[j];                                                                                            \
          uint m = sbuf[j];                                                                                           \
          const uint ahead = i + j + LA;                                                                              \
          if (ahead < STEPS) {                                                                                        \
            n = intel_sub_group_block_read8(cw + ahead * 128);                                                        \
            m = intel_sub_group_block_read(sw + ahead * 16);                                                          \
          } else if (more) {                                                                                          \
            n = intel_sub_group_block_read8(cw2 + (ahead - STEPS) * 128);                                             \
            m = intel_sub_group_block_read(sw2 + (ahead - STEPS) * 16);                                               \
          }                                                                                                           \
          NV_STEP(M, cb[j], sbuf[j], i + j, nin)                                                                      \
          cb[j] = n;                                                                                                  \
          sbuf[j] = m;                                                                                                \
        }                                                                                                             \
      }                                                                                                               \
      cw = cw2;                                                                                                       \
      sw = sw2;                                                                                                       \
      if (fault == 2 && lane == 0 && tt == 0) ((__global uchar *)sc)[0] ^= 1;                                         \
      float o8[M];                                                                                                    \
      *(CVTF_T(M) *)o8 = acc;                                                                                         \
      for (uint t = 0; t < M; t++) {                                                                                  \
        if (!((mask >> t) & 1u)) continue;                                                                            \
        const float v = o8[t];                                                                                        \
        const ulong o = ((ulong)gi * nt + t) * nout + 16 * nb + lane;                                                 \
        EXP_STORE(SWI, out, o, epi, v, lane)                                                                          \
      }                                                                                                               \
    }                                                                                                                 \
  }
#define CVTF_T(M) CVTF_T_##M
#define CVTF_T_1 float
#define CVTF_T_2 float2
#define CVTF_T_4 float4
#define CVTF_T_8 float8

// One wave of 2048 sub-groups; the `used` ones with work spread evenly over it, sub-group u taking tiles u, u + used.
#define NV_KERNEL(NAME, SWI, FAULT)                                                                                     \
  KERNEL(64) void NAME(__global const uint *wt, __global const uint *sc, __global const float *fac, __global const uint *grp, \
                       __global const ushort *xin, __global void *out, uint epi, uint nt, uint ng, uint nin, uint nout) { \
    const uint STEPS = nin / 64, fault = FAULT, lane = get_sub_group_local_id();                                        \
    if (ng >> 31) ng = grp[GRP_N];                     \
    const uint tiles = ng * (nout / 16), nthr = get_num_groups(0) * 4, tid = get_group_id(0) * 4 + get_sub_group_id();  \
    const uint per = (tiles + nthr - 1) / nthr, used = (tiles + per - 1) / per;                                         \
    if ((ulong)tid * used % nthr >= used) return;                                                                       \
    const uint tt0 = (uint)((ulong)tid * used / nthr);                                                                  \
    if (nt == 1) NV_LOOP(1, nin, nout, SWI)                                                                             \
    else if (nt == 2) NV_LOOP(2, nin, nout, SWI)                                                                        \
    else if (nt <= 4) NV_LOOP(4, nin, nout, SWI)                                                                        \
    else NV_LOOP(8, nin, nout, SWI)                                                                                     \
  }

#ifndef EXPERTS_NO_KERNELS
NV_KERNEL(ink2_nvfp4_gate_up, 1, 0)
NV_KERNEL(ink2_nvfp4_down, 0, 0)
#endif
