// Shared ABI structs, FWHT128, and EXL3 mcg (6/4/3 bpw) + mul1 (3.5/2.5 bpw) unpack helpers for Metal 4 NAX.
#pragma once
#include "nc_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include "../nax.h"
#endif

using namespace metal;

inline float nc_exl3_clamped_relu2(float x, float clamp_scale) {
  if (isnan(x)) return x;
  return nc_clamped_relu2(x, clamp_scale);
}

struct NcExl3RotInArgs {
  uint rows, k, x_stride, pad;
};

struct NcExl3RotOutArgs {
  uint rows, n, y_stride, splits;
};

struct NcExl3Relu2RotArgs {
  uint rows, n, splits, pad;
  float clamp_scale;
};

struct NcExl3DenseArgs {
  uint rows, n, k, pad;
  ulong ks, ns;
};

struct NcExl3Fp16GemmArgs {
  uint rows, n, k, swz;
  uint tn, tm, y_stride, pad1;
  float clamp_scale;
  uint pad2;
};

struct NcExl3Expert {
  const device uchar* w1_trellis;
  const device uchar* w2_trellis;
  const device half* w1_svh;
  const device half* w2_suh;
  const device half* w2_svh;
  uint active_i;
  uint padded_i;
  ulong w1_n_stride;
  ulong w2_n_stride;
};

struct NcExl3Bucket {
  uint expert;
  uint offset;
  uint count;
  uint pad;
};

struct NcExl3MoeArgs {
  uint rows;
  uint latent;
  uint max_inter;
  uint experts;
  uint topk;
  uint bucketed;
  float clamp_scale;
  uint pad;
};

inline half nc_exl3_mcg(uint state) {
  const uint x = ((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}

inline half2 nc_exl3_mul1_h2(uint s0, uint s1) {
  const uint x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
  const ushort2 t0 = as_type<ushort2>((x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu));
  const ushort2 t1 = as_type<ushort2>((x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu));
  return fma(as_type<half2>(ushort2(0x6400u | (t0.x + t0.y), 0x6400u | (t1.x + t1.y))),
             half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}

// 128-point normalized Sylvester FWHT butterfly.
inline void nc_exl3_fwht128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b;
  v[1] = a - b;
  v[2] = c + d;
  v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g;
  v[1] = f + h;
  v[2] = e - g;
  v[3] = f - h;
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

struct NcExl3Raw2 {
  uint a0, b0;
  uint2 a12, b12;
};

struct NcExl3Raw1 {
  uint a0;
  uint2 a12;
};

struct NcExl3Raw2K3 {
  uint a0, a1, a2;
  uint b0, b1, b2;
};

struct NcExl3Raw1K3 {
  uint a0, a1, a2;
};

struct NcExl3Raw2K6 {
  uint a0, a1, a2, a3;
  uint b0, b1, b2, b3;
};

inline void nc_exl3_k3_idx(uint hx, uint hy, thread uint& s0, thread uint& s1, thread uint& s2, thread uint& rs) {
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * 6u + 755u) % 768u;
  s0 = start0 >> 5;
  rs = 32u - (start0 & 31u);
  s1 = (s0 + 1u == 24u) ? 0u : (s0 + 1u);
  s2 = (s1 + 1u == 24u) ? 0u : (s1 + 1u);
}

inline void nc_exl3_k6_idx(uint hx, uint hy, thread uint& s0, thread uint& s1, thread uint& s2,
                           thread uint& s3, thread uint& rs) {
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = (p0 * 6u + 1526u) % 1536u;
  s0 = start0 >> 5;
  rs = 32u - (start0 & 31u);
  s1 = (s0 + 1u == 48u) ? 0u : (s0 + 1u);
  s2 = (s1 + 1u == 48u) ? 0u : (s1 + 1u);
  s3 = (s2 + 1u == 48u) ? 0u : (s2 + 1u);
}

inline void nc_exl3_k3p5_idx(uint hx, uint hy, thread uint& s0, thread uint& s1, thread uint& s2,
                             thread uint& rs) {
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * 7u + 883u) % 896u;
  s0 = start0 >> 5;
  rs = 32u - (start0 & 31u);
  s1 = (s0 + 1u == 28u) ? 0u : (s0 + 1u);
  s2 = (s1 + 1u == 28u) ? 0u : (s1 + 1u);
}

inline void nc_exl3_k2p5_idx(uint hx, uint hy, thread uint& s0, thread uint& s1, thread uint& s2,
                             thread uint& rs) {
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * 5u + 626u) % 640u;
  s0 = start0 >> 5;
  rs = 32u - (start0 & 31u);
  s1 = (s0 + 1u == 20u) ? 0u : (s0 + 1u);
  s2 = (s1 + 1u == 20u) ? 0u : (s1 + 1u);
}

inline void nc_exl3_pref2_k3(const device uint* t0, uint s0, uint s1, uint s2, thread NcExl3Raw2K3& r) {
  const device uint* t1 = t0 + 24u;
  r.a0 = t0[s0]; r.a1 = t0[s1]; r.a2 = t0[s2];
  r.b0 = t1[s0]; r.b1 = t1[s1]; r.b2 = t1[s2];
}

inline void nc_exl3_pref2_k6(const device uint* t0, uint s0, uint s1, uint s2, uint s3, thread NcExl3Raw2K6& r) {
  const device uint* t1 = t0 + 48u;
  r.a0 = t0[s0]; r.a1 = t0[s1]; r.a2 = t0[s2]; r.a3 = t0[s3];
  r.b0 = t1[s0]; r.b1 = t1[s1]; r.b2 = t1[s2]; r.b3 = t1[s3];
}

inline void nc_exl3_pref2_k3p5(const device uint* t0, uint s0, uint s1, uint s2, thread NcExl3Raw2K3& r) {
  const device uint* t1 = t0 + 28u;
  r.a0 = t0[s0]; r.a1 = t0[s1]; r.a2 = t0[s2];
  r.b0 = t1[s0]; r.b1 = t1[s1]; r.b2 = t1[s2];
}

inline void nc_exl3_pref2_k2p5(const device uint* t0, uint s0, uint s1, uint s2, thread NcExl3Raw2K3& r) {
  const device uint* t1 = t0 + 20u;
  r.a0 = t0[s0]; r.a1 = t0[s1]; r.a2 = t0[s2];
  r.b0 = t1[s0]; r.b1 = t1[s1]; r.b2 = t1[s2];
}

inline void nc_exl3_pref1_k3(const device uint* t0, uint s0, uint s1, uint s2, thread NcExl3Raw1K3& r) {
  r.a0 = t0[s0]; r.a1 = t0[s1]; r.a2 = t0[s2];
}

template <typename R>
inline void nc_exl3_unpack2_k3(NcExl3Raw2K3 r, uint rs, thread R& right) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint ua  = uint(as_type<ulong>(uint2(w1a, w0a)) >> 21u);
  const uint w0b = uint(as_type<ulong>(uint2(r.b1, r.b0)) >> rs);
  const uint w1b = uint(as_type<ulong>(uint2(r.b2, r.b1)) >> rs);
  const uint ub  = uint(as_type<ulong>(uint2(w1b, w0b)) >> 21u);
  right[0]  = nc_exl3_mcg(ushort(w0a >> 16u)); right[1]  = nc_exl3_mcg(ushort(w0a >> 13u));
  right[2]  = nc_exl3_mcg(ushort(ua >> 3u));   right[3]  = nc_exl3_mcg(ushort(ua));
  right[4]  = nc_exl3_mcg(ushort(w0a >> 4u));  right[5]  = nc_exl3_mcg(ushort(w0a >> 1u));
  right[6]  = nc_exl3_mcg(ushort(w1a >> 12u)); right[7]  = nc_exl3_mcg(ushort(w1a >> 9u));
  right[8]  = nc_exl3_mcg(ushort(w0b >> 16u)); right[9]  = nc_exl3_mcg(ushort(w0b >> 13u));
  right[10] = nc_exl3_mcg(ushort(ub >> 3u));   right[11] = nc_exl3_mcg(ushort(ub));
  right[12] = nc_exl3_mcg(ushort(w0b >> 4u));  right[13] = nc_exl3_mcg(ushort(w0b >> 1u));
  right[14] = nc_exl3_mcg(ushort(w1b >> 12u)); right[15] = nc_exl3_mcg(ushort(w1b >> 9u));
}

inline void nc_exl3_unpack1_k3(NcExl3Raw1K3 r, uint rs, thread half (&w)[8]) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint ua  = uint(as_type<ulong>(uint2(w1a, w0a)) >> 21u);
  w[0] = nc_exl3_mcg(ushort(w0a >> 16u)); w[1] = nc_exl3_mcg(ushort(w0a >> 13u));
  w[2] = nc_exl3_mcg(ushort(ua >> 3u));   w[3] = nc_exl3_mcg(ushort(ua));
  w[4] = nc_exl3_mcg(ushort(w0a >> 4u));  w[5] = nc_exl3_mcg(ushort(w0a >> 1u));
  w[6] = nc_exl3_mcg(ushort(w1a >> 12u)); w[7] = nc_exl3_mcg(ushort(w1a >> 9u));
}

template <typename R>
inline void nc_exl3_unpack2_k6(NcExl3Raw2K6 r, uint rs, thread R& right) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint w2a = uint(as_type<ulong>(uint2(r.a3, r.a2)) >> rs);
  const uint u01a = uint(as_type<ulong>(uint2(w1a, w0a)) >> 18u);
  const uint u12a = uint(as_type<ulong>(uint2(w2a, w1a)) >> 26u);
  const uint w0b = uint(as_type<ulong>(uint2(r.b1, r.b0)) >> rs);
  const uint w1b = uint(as_type<ulong>(uint2(r.b2, r.b1)) >> rs);
  const uint w2b = uint(as_type<ulong>(uint2(r.b3, r.b2)) >> rs);
  const uint u01b = uint(as_type<ulong>(uint2(w1b, w0b)) >> 18u);
  const uint u12b = uint(as_type<ulong>(uint2(w2b, w1b)) >> 26u);
  right[0]  = nc_exl3_mcg(ushort(w0a >> 16u)); right[1]  = nc_exl3_mcg(ushort(w0a >> 10u));
  right[2]  = nc_exl3_mcg(ushort(w1a));        right[3]  = nc_exl3_mcg(ushort(u12a));
  right[4]  = nc_exl3_mcg(ushort(u01a >> 6u)); right[5]  = nc_exl3_mcg(ushort(u01a));
  right[6]  = nc_exl3_mcg(ushort(w2a >> 8u));  right[7]  = nc_exl3_mcg(ushort(w2a >> 2u));
  right[8]  = nc_exl3_mcg(ushort(w0b >> 16u)); right[9]  = nc_exl3_mcg(ushort(w0b >> 10u));
  right[10] = nc_exl3_mcg(ushort(w1b));        right[11] = nc_exl3_mcg(ushort(u12b));
  right[12] = nc_exl3_mcg(ushort(u01b >> 6u)); right[13] = nc_exl3_mcg(ushort(u01b));
  right[14] = nc_exl3_mcg(ushort(w2b >> 8u));  right[15] = nc_exl3_mcg(ushort(w2b >> 2u));
}

template <typename R>
inline void nc_exl3_unpack2_k3p5(NcExl3Raw2K3 r, uint rs, thread R& right) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint uaa = uint(as_type<ulong>(uint2(w1a, w0a)) >> 20u);
  const uint uab = uint(as_type<ulong>(uint2(w1a, w0a)) >> 30u);
  const uint w0b = uint(as_type<ulong>(uint2(r.b1, r.b0)) >> rs);
  const uint w1b = uint(as_type<ulong>(uint2(r.b2, r.b1)) >> rs);
  const uint uba = uint(as_type<ulong>(uint2(w1b, w0b)) >> 20u);
  const uint ubb = uint(as_type<ulong>(uint2(w1b, w0b)) >> 30u);
  half2 h;
  h = nc_exl3_mul1_h2(uint(ushort(w0a >> 16u)), uint(ushort(w0a >> 12u))); right[0]  = h.x; right[1]  = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(uaa)),        uint(ushort(w1a >> 16u))); right[2]  = h.x; right[3]  = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(w0a >> 2u)),  uint(ushort(uab)));        right[4]  = h.x; right[5]  = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(w1a >> 6u)),  uint(ushort(w1a >> 2u)));  right[6]  = h.x; right[7]  = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(w0b >> 16u)), uint(ushort(w0b >> 12u))); right[8]  = h.x; right[9]  = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(uba)),        uint(ushort(w1b >> 16u))); right[10] = h.x; right[11] = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(w0b >> 2u)),  uint(ushort(ubb)));        right[12] = h.x; right[13] = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(w1b >> 6u)),  uint(ushort(w1b >> 2u)));  right[14] = h.x; right[15] = h.y;
}

inline void nc_exl3_unpack1_k3p5(NcExl3Raw1K3 r, uint rs, thread half (&w)[8]) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint uaa = uint(as_type<ulong>(uint2(w1a, w0a)) >> 20u);
  const uint uab = uint(as_type<ulong>(uint2(w1a, w0a)) >> 30u);
  half2 h;
  h = nc_exl3_mul1_h2(uint(ushort(w0a >> 16u)), uint(ushort(w0a >> 12u))); w[0] = h.x; w[1] = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(uaa)),        uint(ushort(w1a >> 16u))); w[2] = h.x; w[3] = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(w0a >> 2u)),  uint(ushort(uab)));        w[4] = h.x; w[5] = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(w1a >> 6u)),  uint(ushort(w1a >> 2u)));  w[6] = h.x; w[7] = h.y;
}

template <typename R>
inline void nc_exl3_unpack2_k2p5(NcExl3Raw2K3 r, uint rs, thread R& right) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint ua  = uint(as_type<ulong>(uint2(w1a, w0a)) >> 18u);
  const uint w0b = uint(as_type<ulong>(uint2(r.b1, r.b0)) >> rs);
  const uint w1b = uint(as_type<ulong>(uint2(r.b2, r.b1)) >> rs);
  const uint ub  = uint(as_type<ulong>(uint2(w1b, w0b)) >> 18u);
  half2 h;
  h = nc_exl3_mul1_h2(uint(ushort(w0a >> 16u)), uint(ushort(w0a >> 13u))); right[0]  = h.x; right[1]  = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(ua >> 10u)),  uint(ushort(ua >> 7u)));   right[2]  = h.x; right[3]  = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(w0a >> 6u)),  uint(ushort(w0a >> 3u)));  right[4]  = h.x; right[5]  = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(ua)),         uint(ushort(w1a >> 15u))); right[6]  = h.x; right[7]  = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(w0b >> 16u)), uint(ushort(w0b >> 13u))); right[8]  = h.x; right[9]  = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(ub >> 10u)),  uint(ushort(ub >> 7u)));   right[10] = h.x; right[11] = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(w0b >> 6u)),  uint(ushort(w0b >> 3u)));  right[12] = h.x; right[13] = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(ub)),         uint(ushort(w1b >> 15u))); right[14] = h.x; right[15] = h.y;
}

inline void nc_exl3_unpack1_k2p5(NcExl3Raw1K3 r, uint rs, thread half (&w)[8]) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint ua  = uint(as_type<ulong>(uint2(w1a, w0a)) >> 18u);
  half2 h;
  h = nc_exl3_mul1_h2(uint(ushort(w0a >> 16u)), uint(ushort(w0a >> 13u))); w[0] = h.x; w[1] = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(ua >> 10u)),  uint(ushort(ua >> 7u)));   w[2] = h.x; w[3] = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(w0a >> 6u)),  uint(ushort(w0a >> 3u)));  w[4] = h.x; w[5] = h.y;
  h = nc_exl3_mul1_h2(uint(ushort(ua)),         uint(ushort(w1a >> 15u))); w[6] = h.x; w[7] = h.y;
}

inline void nc_exl3_pref2(const device uint* t0, uint s0, uint s1, thread NcExl3Raw2& r) {
  const device uint* t1 = t0 + 32u;
  r.a0 = t0[s0];
  r.a12 = *(const device uint2*)(t0 + s1);
  r.b0 = t1[s0];
  r.b12 = *(const device uint2*)(t1 + s1);
}

inline void nc_exl3_pref1(const device uint* t0, uint s0, uint s1, thread NcExl3Raw1& r) {
  r.a0 = t0[s0];
  r.a12 = *(const device uint2*)(t0 + s1);
}

template <typename R>
inline void nc_exl3_unpack2(NcExl3Raw2 r, uint sl, thread R& right) {
  const uint a0 = r.a0, a1 = r.a12.x, a2 = r.a12.y;
  const uint b0 = r.b0, b1 = r.b12.x, b2 = r.b12.y;
  const uint sh_d = 24u - sl, sh_dl = 8u + sl, sh_e = 12u - sl, sh_f = 8u - sl;
  const uint u0 = (a0 << sh_dl) | (a1 >> sh_d);
  const uint u1 = (a1 << sh_dl) | (a2 >> sh_d);
  const uint v0 = (b0 << sh_dl) | (b1 >> sh_d);
  const uint v1 = (b1 << sh_dl) | (b2 >> sh_d);
  right[0]  = nc_exl3_mcg(ushort(u0 >> 4u)); right[1]  = nc_exl3_mcg(ushort(u0));
  right[4]  = nc_exl3_mcg(ushort(a1 >> sh_e)); right[5]  = nc_exl3_mcg(ushort(a1 >> sh_f));
  right[2]  = nc_exl3_mcg(ushort(u1 >> 4u)); right[3]  = nc_exl3_mcg(ushort(u1));
  right[6]  = nc_exl3_mcg(ushort(a2 >> sh_e)); right[7]  = nc_exl3_mcg(ushort(a2 >> sh_f));
  right[8]  = nc_exl3_mcg(ushort(v0 >> 4u)); right[9]  = nc_exl3_mcg(ushort(v0));
  right[12] = nc_exl3_mcg(ushort(b1 >> sh_e)); right[13] = nc_exl3_mcg(ushort(b1 >> sh_f));
  right[10] = nc_exl3_mcg(ushort(v1 >> 4u)); right[11] = nc_exl3_mcg(ushort(v1));
  right[14] = nc_exl3_mcg(ushort(b2 >> sh_e)); right[15] = nc_exl3_mcg(ushort(b2 >> sh_f));
}

inline void nc_exl3_unpack1(NcExl3Raw1 r, uint sl, thread half (&w)[8]) {
  const uint a0 = r.a0, a1 = r.a12.x, a2 = r.a12.y;
  const uint sh_d = 24u - sl, sh_dl = 8u + sl, sh_e = 12u - sl, sh_f = 8u - sl;
  const uint u0 = (a0 << sh_dl) | (a1 >> sh_d);
  const uint u1 = (a1 << sh_dl) | (a2 >> sh_d);
  w[0] = nc_exl3_mcg(ushort(u0 >> 4u)); w[1] = nc_exl3_mcg(ushort(u0));
  w[4] = nc_exl3_mcg(ushort(a1 >> sh_e)); w[5] = nc_exl3_mcg(ushort(a1 >> sh_f));
  w[2] = nc_exl3_mcg(ushort(u1 >> 4u)); w[3] = nc_exl3_mcg(ushort(u1));
  w[6] = nc_exl3_mcg(ushort(a2 >> sh_e)); w[7] = nc_exl3_mcg(ushort(a2 >> sh_f));
}

#endif
