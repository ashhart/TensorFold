// Exact-rounded FITQ 2.0 Metal 3.2 decode + Metal 4.0 INT8 NAX prefill (0B seam).
#ifndef TF_FITQ2_EXACT_NAX_METAL
#define TF_FITQ2_EXACT_NAX_METAL
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// Shared ABI structs (must match zig/src/metal/fitq2_exact_nax_metal.zig byte-for-byte).
struct TfFq2ExactArgs {
  uint m, n, k, code, slices, split_k, top_k, flags;
};

struct TfFq2ExactRowMeta {
  int e_cut;
  uint s4_flag;
  long sum_x;
  uint fb;
  uint pad;
};

inline float tf_fq2e_unit(uint code) {
  return (code == 15u) ? 1.0f : tf_fq2_unit(code);
}
inline int tf_fq2e_cfloor(uint code) {
  return (code == 15u) ? 128 : (TF_FQ2_SPECS[code].centre256 >> 8);
}
inline uint tf_fq2e_half_corr(uint code) {
  return (code == 15u) ? 0u : uint((TF_FQ2_SPECS[code].centre256 >> 7) & 1);
}
inline uint tf_fq2e_ksub(uint code) {
  return uint(128 - tf_fq2e_cfloor(code)) * 0x01010101u;
}
inline uint tf_fq2e_swar_sub(uint q, uint ksub) {
  return ((q & 0x7F7F7F7Fu) + ksub) ^ ((~q) & 0x80808080u);
}

inline void tf_fq2e_fq5_even(uint w0, uint w1, thread uint& f0, thread uint& f1,
                             thread uint& f2, thread uint& f3) {
  f0 = w0 & 0x07070707u; f1 = (w0 >> 3u) & 0x07070707u;
  f2 = w1 & 0x07070707u; f3 = (w1 >> 3u) & 0x07070707u;
}
inline void tf_fq2e_fq5_odd(uint w0, uint w1, uint w2, thread uint& f0,
                            thread uint& f1, thread uint& f2, thread uint& f3) {
  f0 = w2 & 0x07070707u; f1 = (w2 >> 3u) & 0x07070707u;
  f2 = ((w0 >> 6u) & 0x03030303u) | ((w1 >> 4u) & 0x04040404u);
  f3 = ((w1 >> 7u) & 0x01010101u) | ((w2 >> 5u) & 0x06060606u);
}

// Fast zero-branch unpack of 16 unsigned bytes for code 9 (fq3p5), 12 (fq5), 14 (fq6).
template <uint CODE>
inline void tf_fq2e_ns_load(const device uint* t, uint r, uint prev_r, uint w3, uint p3,
                            uint pp3, uint sh3, uint gf5, bool odd5, uint f4_idx,
                            thread uint& hi, thread uint& lo, thread uint& pp,
                            thread uint& fa, thread uint& fb, thread uint& fc) {
  pp = 0u; fa = 0u; fb = 0u; fc = 0u;
  if (CODE == 9u) {
    hi = t[w3]; lo = t[p3]; pp = (sh3 == 24u) ? t[pp3] : 0u; fa = t[12u + r];
  } else if (CODE == 12u) {
    hi = t[r]; lo = t[prev_r];
    fa = t[16u + gf5]; fb = t[17u + gf5]; fc = odd5 ? t[18u + gf5] : 0u;
  } else {
    hi = t[r]; lo = t[prev_r];
    fa = t[f4_idx]; fb = t[f4_idx + 1u];
  }
}

template <uint CODE>
inline void tf_fq2e_ns_dec_u(uint hi, uint lo, uint pp, uint fa, uint fb, uint fc,
                             uint sh3, bool odd5, thread uint& u0, thread uint& u1,
                             thread uint& u2, thread uint& u3) {
  if (CODE == 9u) {
    const ulong comb = (ulong(lo) << 32u) | ulong(hi);
    const uint s0h = (sh3 == 24u) ? (pp << 22u) : 0u;
    const uint s0 = (uint(comb >> (sh3 + 18u)) | s0h) & 0xFFFFFFu;
    const uint s1 = uint(comb >> (sh3 + 12u)) & 0xFFFFFFu;
    const uint s2 = uint(comb >> (sh3 + 6u)) & 0xFFFFFFu;
    const uint s3 = uint(comb >> sh3) & 0xFFFFFFu;
    u0 = tf_fq2_nib(s0 * TF_FQ2_K0[0]) + ((fa << 2u) & 0x0C0C0C0Cu);
    u1 = tf_fq2_nib(s1 * TF_FQ2_K0[1]) + (fa & 0x0C0C0C0Cu);
    u2 = tf_fq2_nib(s2 * TF_FQ2_K0[2]) + ((fa >> 2u) & 0x0C0C0C0Cu);
    u3 = tf_fq2_nib(s3 * TF_FQ2_K0[3]) + ((fa >> 4u) & 0x0C0C0C0Cu);
  } else if (CODE == 12u) {
    const uint s0 = (hi >> 24u) | (lo << 8u), s1 = (hi >> 16u) | (lo << 16u);
    const uint s2 = (hi >> 8u) | (lo << 24u), s3 = hi;
    uint f0, f1, f2, f3;
    if (odd5) tf_fq2e_fq5_odd(fa, fb, fc, f0, f1, f2, f3);
    else tf_fq2e_fq5_even(fa, fb, f0, f1, f2, f3);
    u0 = (tf_fq2_nib(s0 * TF_FQ2_K0[0]) + ((s0 * TF_FQ2_K1[0]) & 0x0F0F0F0Fu)) * 4u + 7u * f0;
    u1 = (tf_fq2_nib(s1 * TF_FQ2_K0[1]) + ((s1 * TF_FQ2_K1[1]) & 0x0F0F0F0Fu)) * 4u + 7u * f1;
    u2 = (tf_fq2_nib(s2 * TF_FQ2_K0[2]) + ((s2 * TF_FQ2_K1[2]) & 0x0F0F0F0Fu)) * 4u + 7u * f2;
    u3 = (tf_fq2_nib(s3 * TF_FQ2_K0[3]) + ((s3 * TF_FQ2_K1[3]) & 0x0F0F0F0Fu)) * 4u + 7u * f3;
  } else {
    const uint s0 = (hi >> 24u) | (lo << 8u), s1 = (hi >> 16u) | (lo << 16u);
    const uint s2 = (hi >> 8u) | (lo << 24u), s3 = hi;
    u0 = (tf_fq2_nib(s0 * TF_FQ2_K0[0]) + tf_fq2_nib(s0 * TF_FQ2_K1[0])) * 3u + (fa & 0x0F0F0F0Fu) * 4u;
    u1 = (tf_fq2_nib(s1 * TF_FQ2_K0[1]) + tf_fq2_nib(s1 * TF_FQ2_K1[1])) * 3u + ((fa >> 4u) & 0x0F0F0F0Fu) * 4u;
    u2 = (tf_fq2_nib(s2 * TF_FQ2_K0[2]) + tf_fq2_nib(s2 * TF_FQ2_K1[2])) * 3u + (fb & 0x0F0F0F0Fu) * 4u;
    u3 = (tf_fq2_nib(s3 * TF_FQ2_K0[3]) + tf_fq2_nib(s3 * TF_FQ2_K1[3])) * 3u + ((fb >> 4u) & 0x0F0F0F0Fu) * 4u;
  }
}

// Generic 16-element row unpack for any code 0..14 (supports unaligned base pointer).
inline void tf_fq2e_row_u_gen(const device uchar* W, uint n_tiles, uint nt, uint kt, uint r,
                              uint code, thread uint& u0, thread uint& u1,
                              thread uint& u2, thread uint& u3) {
  const TfFitq2Spec s = TF_FQ2_SPECS[code];
  const ulong off = (ulong(kt) * n_tiles + nt) * s.W * 4ul;
  const device uint* tile = reinterpret_cast<const device uint*>(W + off);
  const uint v_per = s.V;
  const uint t0 = (r * 16u) / v_per;
  const uint steps_r = 16u / v_per;
  uint out[4] = {0u, 0u, 0u, 0u};
  for (uint st = 0u; st < steps_r; ++st) {
    const uint t = t0 + st;
    const uint xv = tf_fq2_state_dyn(tile, s, t);
    const uint a = xv * TF_FQ2_K0[t & 3u];
    const uint b = xv * TF_FQ2_K1[t & 3u];
    if (s.fam == TF_FQ2_Q2 || s.fam == TF_FQ2_Q3 || s.fam == TF_FQ2_Q4) {
      uint cv = tf_fq2_nib(a);
      if (s.fam == TF_FQ2_Q3) cv += (b & 0x0F0F0F0Fu);
      else if (s.fam == TF_FQ2_Q4) cv += tf_fq2_nib(b);
      const uint f = (s.f_bits != 0u) ? tf_fq2_fine_dyn(tile + s.w_c, s.f_bits, t) : 0u;
      out[st] = s.sc * cv + s.delta * f;
    } else if (s.fam == TF_FQ2_U4_V8 || s.fam == TF_FQ2_Q2_V8) {
      const uint w0 = (s.fam == TF_FQ2_U4_V8) ? (a & 0x0F0F0F0Fu) : tf_fq2_nib(a);
      const uint w1 = (s.fam == TF_FQ2_U4_V8) ? ((a >> 4u) & 0x0F0F0F0Fu) : tf_fq2_nib(b);
      out[st * 2u] = s.sc * w0;
      out[st * 2u + 1u] = s.sc * w1;
    } else {
      const uint src = (s.fam == TF_FQ2_V16_TERN) ? (a - ((a >> 1u) & 0x55555555u)) : a;
      const uint m = 0x03030303u;
      out[0] = s.sc * (src & m);
      out[1] = s.sc * ((src >> 2u) & m);
      out[2] = s.sc * ((src >> 4u) & m);
      out[3] = s.sc * ((src >> 6u) & m);
    }
  }
  u0 = out[0]; u1 = out[1]; u2 = out[2]; u3 = out[3];
}

// Encode FP32 rows to radix-256 int8, int32, short2 limbs, and row meta.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fq2_exact_encode_rows(
    const device float* X [[buffer(0)]],
    device int8_t* Xs [[buffer(1)]],
    device int* Xi [[buffer(2)]],
    device short* Xlo [[buffer(3)]],
    device short* Xhi [[buffer(4)]],
    device TfFq2ExactRowMeta* meta [[buffer(5)]],
    constant TfFq2ExactArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  const uint row = tg * 4u + sg;
  if (row >= a.m) return;
  const ulong k = a.k;
  const device float* xr = X + ulong(row) * k;
#ifdef TF_FQ2_EXACT_CTL_MUTATE_IN
  if (row == 0u && lane == 0u) {
    ((device float*)X)[0] = X[0] + 1.0f;
  }
#endif
  int l_max = -100000, l_min = 100000;
  uint nf = 0u, any_nz = 0u;
  for (ulong i = lane; i < k; i += 32ul) {
    const uint ub = as_type<uint>(xr[i]);
    const uint eb = (ub >> 23u) & 0xFFu;
    const uint mt = ub & 0x7FFFFFu;
    if (eb == 0xFFu) { nf = 1u; continue; }
    if (eb == 0u && mt == 0u) continue;
    any_nz = 1u;
    const uint m24 = (eb == 0u) ? mt : (mt | 0x800000u);
    const int e_lsb = ((eb == 0u) ? -149 : (int(eb) - 150)) + int(ctz(m24));
    const int e_msb = ((eb == 0u) ? -149 : (int(eb) - 150)) + (31 - int(clz(m24)));
    l_max = max(l_max, e_msb);
    l_min = min(l_min, e_lsb);
  }
  const int r_max = simd_max(l_max);
  const int r_min = simd_min(l_min);
  const uint r_nf = simd_or(nf);
  const uint r_nz = simd_or(any_nz);
  const int span = r_nz ? (r_max - r_min) : 0;
  const int max_span = (a.slices >= 4u) ? 29 : 21;
  uint fb = (r_nf != 0u || (r_nz != 0u && span > max_span)) ? 1u : 0u;
  const uint s4 = (fb == 0u && r_nz != 0u && span > 21) ? 1u : 0u;
  const int ec = (fb == 0u && r_nz != 0u) ? r_min : 0;
  const ulong ss = ulong(a.m) * k;
  const ulong rbase = ulong(row) * k;
  long lsum = 0l;
  uint l_oob = 0u;
  for (ulong i = lane; i < k; i += 32ul) {
    int xi = 0;
    if (fb == 0u && r_nz != 0u) {
      const uint ub = as_type<uint>(xr[i]);
      const uint eb = (ub >> 23u) & 0xFFu;
      const uint mt = ub & 0x7FFFFFu;
      if (eb != 0u || mt != 0u) {
        const uint m24 = (eb == 0u) ? mt : (mt | 0x800000u);
        const int e_base = (eb == 0u) ? -149 : (int(eb) - 150);
        const int sh = e_base - ec;
        const int mag = (sh >= 0) ? int(m24 << uint(sh)) : int(m24 >> uint(-sh));
        xi = ((ub >> 31u) != 0u) ? -mag : mag;
      }
    }
    lsum += long(xi);
    Xi[rbase + i] = xi;
    const int xlo = ((xi + 2048) & 4095) - 2048;
    Xlo[rbase + i] = short(xlo);
    Xhi[rbase + i] = short((xi - xlo) >> 12);
    long v = long(xi);
    const long b0 = ((v + 128l) & 255l) - 128l; v = (v - b0) >> 8;
    const long b1 = ((v + 128l) & 255l) - 128l; v = (v - b1) >> 8;
    const long b2 = ((v + 128l) & 255l) - 128l; v = (v - b2) >> 8;
    Xs[0ul * ss + rbase + i] = int8_t(b0);
    Xs[1ul * ss + rbase + i] = int8_t(b1);
    Xs[2ul * ss + rbase + i] = int8_t(b2);
    if (a.slices >= 4u) {
      if (v < -128l || v > 127l) l_oob = 1u;
      Xs[3ul * ss + rbase + i] = int8_t(v);
    } else if (v != 0l) {
      l_oob = 1u;
    }
  }
  if (simd_or(l_oob) != 0u) fb = 1u;
  uint slo = uint(ulong(lsum)), shi = uint(ulong(lsum) >> 32u);
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const uint olo = simd_shuffle_xor(slo, off);
    const uint ohi = simd_shuffle_xor(shi, off);
    const uint nlo = slo + olo;
    shi = shi + ohi + (nlo < slo ? 1u : 0u);
    slo = nlo;
  }
  const long rsum = long(ulong(slo) | (ulong(shi) << 32u));
  if (lane == 0u) {
    meta[row].e_cut = ec;
    meta[row].s4_flag = s4;
    meta[row].sum_x = rsum;
    meta[row].fb = fb;
    meta[row].pad = 0u;
  }
}

inline void tf_fq2e_store_y(device float* Y, ulong idx, float val, uint flags) {
  float out = val;
#ifdef TF_FQ2_EXACT_CTL_FLUSH_NF
  if (!isfinite(out)) out = 0.0f;
#endif
#ifdef TF_FQ2_EXACT_CTL_BAD_REPEAT
  if (idx == 0ul && (flags & 1u) != 0u) out = as_type<float>(as_type<uint>(out) ^ 1u);
#else
  (void)flags;
#endif
  Y[idx] = out;
}

inline float tf_fq2e_finish_i64(long acc_raw, long sum_x, int ec, uint code, float s_row) {
  const long acc = acc_raw - long(tf_fq2e_cfloor(code)) * sum_x;
  const long tx2 = 2l * acc - (tf_fq2e_half_corr(code) != 0u ? sum_x : 0l);
#ifdef TF_FQ2_EXACT_CTL_BAD_ACC
  return fq2_exact_round_i64_to_f32(tx2 + 1l, ec - 1, tf_fq2e_unit(code), s_row);
#else
  return fq2_exact_round_i64_to_f32(tx2, ec - 1, tf_fq2e_unit(code), s_row);
#endif
}

inline void tf_fq2e_acc_s2(uint u, short4 lo, short4 hi, thread int& alo, thread int& ahi) {
  const uchar4 b = as_type<uchar4>(u);
  alo += int(b.x) * int(lo.x) + int(b.y) * int(lo.y) + int(b.z) * int(lo.z) + int(b.w) * int(lo.w);
  ahi += int(b.x) * int(hi.x) + int(b.y) * int(hi.y) + int(b.z) * int(hi.z) + int(b.w) * int(hi.w);
}

inline void tf_fq2e_acc_i64(uint u, int4 x, thread long& a) {
  const uchar4 b = as_type<uchar4>(u);
  a += long(b.x) * long(x.x) + long(b.y) * long(x.y) + long(b.z) * long(x.z) + long(b.w) * long(x.w);
}

// Decode seam: pure int32 2-limb (S<=3) and exact int64 (S==4) matching NAX.
template <uint CODE, bool FAST_CODE>
inline void tf_fq2e_dec_impl(
    const device uchar* W, const device float* S, const device int* Xi,
    const device short* Xlo, const device short* Xhi, const device TfFq2ExactRowMeta* meta,
    device float* Y, device long* P, constant TfFq2ExactArgs& a,
    uint lane, uint2 tg) {
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint n_tile = tg.x * 2u + (lane >> 4u);
  if (n_tile >= n_tiles || a.m == 0u) return;
  const uint r = lane & 15u, prev_r = (r - 1u) & 15u;
  const uint col = (n_tile << 4u) + r;
  const uint split_k = max(1u, a.split_k), sk = tg.y;
  const uint tk_per = (k_tiles + split_k - 1u) / split_k;
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = min(k_tiles, tk0 + tk_per);
  const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
  const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u), sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
  const uint gf5 = 3u * (r >> 1u), f4_idx = 16u + (r << 1u);
  const bool odd5 = (r & 1u) != 0u;
  const uint w_words = FAST_CODE ? TF_FQ2_SPECS[CODE].W : ((a.code == 15u) ? 0u : TF_FQ2_SPECS[a.code].W);
  const uint k_stride = n_tiles * w_words;
  const uint k_vec = a.k >> 2u;
  const device uint* base_w = reinterpret_cast<const device uint*>(W) + ulong(n_tile) * w_words;
  for (uint m = 0u; m < a.m; ++m) {
    const TfFq2ExactRowMeta rm = meta[m];
    if (rm.fb != 0u) continue;
    long acc_all = 0l;
    if (tk0 < tk1) {
      if (rm.s4_flag == 0u) {
        const device short4* gl = reinterpret_cast<const device short4*>(Xlo) + ulong(m) * k_vec;
        const device short4* gh = reinterpret_cast<const device short4*>(Xhi) + ulong(m) * k_vec;
        long ilo = 0l, ihi = 0l;
        int alo = 0, ahi = 0;
        uint cnt = 0u;
        uint hi = 0u, lo = 0u, pp = 0u, fa = 0u, fbv = 0u, fc = 0u;
        if (FAST_CODE) tf_fq2e_ns_load<CODE>(base_w + ulong(tk0) * k_stride, r, prev_r, w3, p3, pp3, sh3, gf5, odd5, f4_idx, hi, lo, pp, fa, fbv, fc);
        for (uint tk = tk0; tk < tk1; ++tk) {
          uint u0, u1, u2, u3;
          if (FAST_CODE) {
            uint nhi = 0u, nlo = 0u, npp = 0u, nfa = 0u, nfb = 0u, nfc = 0u;
            if (tk + 1u < tk1) tf_fq2e_ns_load<CODE>(base_w + ulong(tk + 1u) * k_stride, r, prev_r, w3, p3, pp3, sh3, gf5, odd5, f4_idx, nhi, nlo, npp, nfa, nfb, nfc);
            tf_fq2e_ns_dec_u<CODE>(hi, lo, pp, fa, fbv, fc, sh3, odd5, u0, u1, u2, u3);
            hi = nhi; lo = nlo; pp = npp; fa = nfa; fbv = nfb; fc = nfc;
          } else if (a.code == 15u) {
            const device uchar* wr = W + ulong(col) * a.k + (tk << 4u);
            u0 = uint(wr[0]) | (uint(wr[1]) << 8u) | (uint(wr[2]) << 16u) | (uint(wr[3]) << 24u);
            u1 = uint(wr[4]) | (uint(wr[5]) << 8u) | (uint(wr[6]) << 16u) | (uint(wr[7]) << 24u);
            u2 = uint(wr[8]) | (uint(wr[9]) << 8u) | (uint(wr[10]) << 16u) | (uint(wr[11]) << 24u);
            u3 = uint(wr[12]) | (uint(wr[13]) << 8u) | (uint(wr[14]) << 16u) | (uint(wr[15]) << 24u);
          } else { tf_fq2e_row_u_gen(W, n_tiles, n_tile, tk, r, a.code, u0, u1, u2, u3); }
          const uint xb = tk << 2u;
          tf_fq2e_acc_s2(u0, gl[xb], gh[xb], alo, ahi);
          tf_fq2e_acc_s2(u1, gl[xb + 1u], gh[xb + 1u], alo, ahi);
          tf_fq2e_acc_s2(u2, gl[xb + 2u], gh[xb + 2u], alo, ahi);
          tf_fq2e_acc_s2(u3, gl[xb + 3u], gh[xb + 3u], alo, ahi);
          if (++cnt == 128u) { ilo += long(alo); ihi += long(ahi); alo = 0; ahi = 0; cnt = 0u; }
        }
        ilo += long(alo); ihi += long(ahi);
        acc_all = ilo + (ihi << 12);
      } else {
        const device int4* xi = reinterpret_cast<const device int4*>(Xi) + ulong(m) * k_vec;
        uint hi = 0u, lo = 0u, pp = 0u, fa = 0u, fbv = 0u, fc = 0u;
        if (FAST_CODE) tf_fq2e_ns_load<CODE>(base_w + ulong(tk0) * k_stride, r, prev_r, w3, p3, pp3, sh3, gf5, odd5, f4_idx, hi, lo, pp, fa, fbv, fc);
        for (uint tk = tk0; tk < tk1; ++tk) {
          uint u0, u1, u2, u3;
          if (FAST_CODE) {
            uint nhi = 0u, nlo = 0u, npp = 0u, nfa = 0u, nfb = 0u, nfc = 0u;
            if (tk + 1u < tk1) tf_fq2e_ns_load<CODE>(base_w + ulong(tk + 1u) * k_stride, r, prev_r, w3, p3, pp3, sh3, gf5, odd5, f4_idx, nhi, nlo, npp, nfa, nfb, nfc);
            tf_fq2e_ns_dec_u<CODE>(hi, lo, pp, fa, fbv, fc, sh3, odd5, u0, u1, u2, u3);
            hi = nhi; lo = nlo; pp = npp; fa = nfa; fbv = nfb; fc = nfc;
          } else if (a.code == 15u) {
            const device uchar* wr = W + ulong(col) * a.k + (tk << 4u);
            u0 = uint(wr[0]) | (uint(wr[1]) << 8u) | (uint(wr[2]) << 16u) | (uint(wr[3]) << 24u);
            u1 = uint(wr[4]) | (uint(wr[5]) << 8u) | (uint(wr[6]) << 16u) | (uint(wr[7]) << 24u);
            u2 = uint(wr[8]) | (uint(wr[9]) << 8u) | (uint(wr[10]) << 16u) | (uint(wr[11]) << 24u);
            u3 = uint(wr[12]) | (uint(wr[13]) << 8u) | (uint(wr[14]) << 16u) | (uint(wr[15]) << 24u);
          } else { tf_fq2e_row_u_gen(W, n_tiles, n_tile, tk, r, a.code, u0, u1, u2, u3); }
          const uint xb = tk << 2u;
          tf_fq2e_acc_i64(u0, xi[xb], acc_all);
          tf_fq2e_acc_i64(u1, xi[xb + 1u], acc_all);
          tf_fq2e_acc_i64(u2, xi[xb + 2u], acc_all);
          tf_fq2e_acc_i64(u3, xi[xb + 3u], acc_all);
        }
      }
    }
    if (split_k == 1u) {
      tf_fq2e_store_y(Y, ulong(m) * a.n + col, tf_fq2e_finish_i64(acc_all, rm.sum_x, rm.e_cut, a.code, S[col]), a.flags);
    } else {
      P[(ulong(m) * split_k + sk) * a.n + col] = acc_all;
    }
  }
}

#define TF_FQ2E_DEC_KERN(NAME, CODE, FAST) \
[[kernel, max_total_threads_per_threadgroup(32)]] \
void NAME(const device uchar* W [[buffer(0)]], const device float* S [[buffer(1)]], \
          const device int* Xi [[buffer(2)]], const device short* Xlo [[buffer(3)]], \
          const device short* Xhi [[buffer(4)]], const device TfFq2ExactRowMeta* meta [[buffer(5)]], \
          device float* Y [[buffer(6)]], device long* P [[buffer(7)]], \
          constant TfFq2ExactArgs& a [[buffer(8)]], \
          uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
  tf_fq2e_dec_impl<CODE, FAST>(W, S, Xi, Xlo, Xhi, meta, Y, P, a, lane, tg); \
}

TF_FQ2E_DEC_KERN(tf_fq2_exact_dec_fq5, 12u, true)
TF_FQ2E_DEC_KERN(tf_fq2_exact_dec_fq6, 14u, true)
TF_FQ2E_DEC_KERN(tf_fq2_exact_dec_gen, 0u, false)

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fq2_exact_reduce_sk(
    const device long* P [[buffer(0)]], const device float* S [[buffer(1)]],
    const device TfFq2ExactRowMeta* meta [[buffer(2)]], device float* Y [[buffer(3)]],
    constant TfFq2ExactArgs& a [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
  const uint total = a.m * a.n;
  if (tid >= total) return;
  const uint m = tid / a.n, col = tid % a.n;
  const TfFq2ExactRowMeta rm = meta[m];
  if (rm.fb != 0u) return;
  long acc = 0l;
  for (uint s = 0u; s < a.split_k; ++s) acc += P[(ulong(m) * a.split_k + s) * a.n + col];
  tf_fq2e_store_y(Y, ulong(m) * a.n + col, tf_fq2e_finish_i64(acc, rm.sum_x, rm.e_cut, a.code, S[col]), a.flags);
}

// Exact 384-bit Kulisch fallback for fb==1 rows (also M1-M4 exact fallback when flags&2).
[[kernel, max_total_threads_per_threadgroup(64)]]
void tf_fq2_exact_kulisch_fb(
    const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device float* S [[buffer(2)]], const device TfFq2ExactRowMeta* meta [[buffer(3)]],
    device float* Y [[buffer(4)]], constant TfFq2ExactArgs& a [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint col = tid.x, m = tid.y;
  if (col >= a.n || m >= a.m) return;
  const bool force_all = (a.flags & 2u) != 0u;
  if (!force_all && meta[m].fb == 0u) return;
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint nt = col >> 4u, r = col & 15u;
  const int cfloor = tf_fq2e_cfloor(a.code);
  const int hc = int(tf_fq2e_half_corr(a.code));
  const device float* xr = X + ulong(m) * a.k;
  Fq2Kulisch kul;
  fq2_kulisch_zero(kul);
  uint nf = 0u;
  for (uint kt = 0u; kt < k_tiles; ++kt) {
    uint us[4];
    if (a.code == 15u) {
      const device uchar* wr = W + ulong(col) * a.k + (kt << 4u);
      us[0] = uint(wr[0]) | (uint(wr[1]) << 8u) | (uint(wr[2]) << 16u) | (uint(wr[3]) << 24u);
      us[1] = uint(wr[4]) | (uint(wr[5]) << 8u) | (uint(wr[6]) << 16u) | (uint(wr[7]) << 24u);
      us[2] = uint(wr[8]) | (uint(wr[9]) << 8u) | (uint(wr[10]) << 16u) | (uint(wr[11]) << 24u);
      us[3] = uint(wr[12]) | (uint(wr[13]) << 8u) | (uint(wr[14]) << 16u) | (uint(wr[15]) << 24u);
    } else {
      tf_fq2e_row_u_gen(W, n_tiles, nt, kt, r, a.code, us[0], us[1], us[2], us[3]);
    }
    for (uint w = 0u; w < 4u; ++w) {
      const uchar4 b = as_type<uchar4>(us[w]);
      const uint xb = (kt << 4u) + (w << 2u);
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb + 0u]), 2 * (int(b.x) - cfloor) - hc);
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb + 1u]), 2 * (int(b.y) - cfloor) - hc);
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb + 2u]), 2 * (int(b.z) - cfloor) - hc);
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb + 3u]), 2 * (int(b.w) - cfloor) - hc);
    }
  }
  const float u_half = ldexp(tf_fq2e_unit(a.code), -1);
  tf_fq2e_store_y(Y, ulong(m) * a.n + col, fq2_kulisch_round_to_f32(kul, nf, u_half, S[col]), a.flags);
}

#if __METAL_VERSION__ >= 400
// Fused threadgroup smW unpack: zero global W_i8 scratch, zero reconstruct launch!
template <uint CODE, uint NSG, uint BM, uint BN, uint BK, uint SLICES>
inline void tf_fq2e_nax_unpack_smW(
    const device uchar* W, uint n_tiles, uint nt0, uint kt0, uint tid, uint code_dyn,
    threadgroup int8_t* smW) {
  const uint n_rows = BN;
  const uint k_tiles_blk = BK >> 4u;
  const uint total_chunks = n_rows * k_tiles_blk;
  const uint ksub = tf_fq2e_ksub(CODE == 0xFFu ? code_dyn : CODE);
  for (uint idx = tid; idx < total_chunks; idx += NSG * 32u) {
    const uint nr = idx >> 3u;
    const uint kt_l = idx & 7u;
    const uint nt = nt0 + (nr >> 4u);
    const uint r = nr & 15u;
    const uint kt = kt0 + kt_l;
    threadgroup uint* dst = reinterpret_cast<threadgroup uint*>(smW) + nr * (BK >> 2u) + kt_l * 4u;
    if (nt >= n_tiles) { dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u; continue; }
    uint u0, u1, u2, u3;
    if (CODE == 12u || CODE == 14u) {
      const uint w_words = TF_FQ2_SPECS[CODE].W;
      const uint prev_r = (r - 1u) & 15u;
      const uint gf5 = 3u * (r >> 1u), f4_idx = 16u + (r << 1u);
      const bool odd5 = (r & 1u) != 0u;
      const device uint* tile = reinterpret_cast<const device uint*>(W) + (ulong(kt) * n_tiles + nt) * w_words;
      uint hi, lo, pp, fa, fbv, fc;
      tf_fq2e_ns_load<CODE>(tile, r, prev_r, 0u, 0u, 0u, 0u, gf5, odd5, f4_idx, hi, lo, pp, fa, fbv, fc);
      tf_fq2e_ns_dec_u<CODE>(hi, lo, pp, fa, fbv, fc, 0u, odd5, u0, u1, u2, u3);
    } else {
      tf_fq2e_row_u_gen(W, n_tiles, nt, kt, r, code_dyn, u0, u1, u2, u3);
    }
    dst[0] = tf_fq2e_swar_sub(u0, ksub);
    dst[1] = tf_fq2e_swar_sub(u1, ksub);
    dst[2] = tf_fq2e_swar_sub(u2, ksub);
    dst[3] = tf_fq2e_swar_sub(u3, ksub);
  }
}

template <uint CODE, uint NSG, uint BM, uint BN, uint BK, uint SLICES>
inline void tf_fq2e_nax_impl(
    const device int8_t* Xs, const device uchar* W, const device float* S,
    const device TfFq2ExactRowMeta* meta, device float* Y, constant TfFq2ExactArgs& a,
    uint tid, uint2 tg, threadgroup int8_t* smW) {
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  if (m0 >= a.m || n0 >= a.n) return;
  const uint n_tiles = a.n >> 4u, nt0 = n0 >> 4u, k_tiles_blk = BK >> 4u;
  const uint code = (CODE == 0xFFu) ? a.code : CODE;
  const uint ksub = tf_fq2e_ksub(code);
  const ulong ss = ulong(a.m) * a.k;
  constexpr matmul2d_descriptor desc(BM, BN, BK, false, true, false,
                                     matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto tB = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(smW, dextents<int32_t, 2>(BK, BN));
  auto c0 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), int32_t(BM)))), decltype(tB), int32_t>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), int32_t(BM)))), decltype(tB), int32_t>();
  auto c2 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), int32_t(BM)))), decltype(tB), int32_t>();
  auto c3 = op.template get_destination_cooperative_tensor<decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)Xs, dextents<int32_t, 2>(int32_t(a.k), int32_t(BM)))), decltype(tB), int32_t>();
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c0.get_capacity(); ++e) {
    c0[e] = 0; c1[e] = 0; c2[e] = 0;
    if (SLICES >= 4u) c3[e] = 0;
  }
  const uint n_blk = a.k / BK;
  for (uint kb = 0u; kb < n_blk; ++kb) {
    const uint kt0 = kb * k_tiles_blk;
    if (CODE != 0xFFu || code != 15u) {
      tf_fq2e_nax_unpack_smW<CODE, NSG, BM, BN, BK, SLICES>(W, n_tiles, nt0, kt0, tid, code, smW);
    } else {
      for (uint idx = tid; idx < BN * (BK >> 2u); idx += NSG * 32u) {
        const uint nr = idx % BN, kw = idx / BN;
        threadgroup uint* dst = reinterpret_cast<threadgroup uint*>(smW) + nr * (BK >> 2u) + kw;
        if (n0 + nr < a.n) {
          const device uchar* wr = W + ulong(n0 + nr) * a.k + kb * BK + kw * 4u;
          const uint u = uint(wr[0]) | (uint(wr[1]) << 8u) | (uint(wr[2]) << 16u) | (uint(wr[3]) << 24u);
          dst[0] = tf_fq2e_swar_sub(u, ksub);
        } else {
          dst[0] = 0u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong x_off = ulong(m0) * a.k + kb * BK;
  const int32_t m_rem = int32_t(min(BM, a.m - m0));
    auto a0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 0ul * ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    op.run(a0, tB, c0);
    auto a1 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 1ul * ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    op.run(a1, tB, c1);
    auto a2 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 2ul * ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
    op.run(a2, tB, c2);
    if (SLICES >= 4u) {
      auto a3 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)(Xs + 3ul * ss + x_off), dextents<int32_t, 2>(int32_t(a.k), m_rem));
      op.run(a3, tB, c3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float unit = tf_fq2e_unit(code);
  const long hc = long(tf_fq2e_half_corr(code));
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c0.get_capacity(); ++e) {
    if (!c0.is_valid_element(e)) continue;
    const auto mc = c0.get_multidimensional_index(e);
    const uint col = n0 + uint(mc[0]), row = m0 + uint(mc[1]);
    if (row >= a.m || col >= a.n) continue;
    const TfFq2ExactRowMeta rm = meta[row];
    if (rm.fb != 0u) continue;
    if (SLICES < 4u && rm.s4_flag != 0u) continue;
    long acc = long(c0[e]) + (long(c1[e]) << 8) + (long(c2[e]) << 16);
    if (SLICES >= 4u) acc += (long(c3[e]) << 24);
    const long tx2 = 2l * acc - (hc != 0l ? rm.sum_x : 0l);
#ifdef TF_FQ2_EXACT_CTL_BAD_ACC
    tf_fq2e_store_y(Y, ulong(row) * a.n + col, fq2_exact_round_i64_to_f32(tx2 + 1l, rm.e_cut - 1, unit, S[col]), a.flags);
#else
    tf_fq2e_store_y(Y, ulong(row) * a.n + col, fq2_exact_round_i64_to_f32(tx2, rm.e_cut - 1, unit, S[col]), a.flags);
#endif
  }
}

#define TF_FQ2E_NAX_KERN(NAME, CODE, NSG, BM, BN, BK, SL) \
[[kernel, max_total_threads_per_threadgroup(NSG * 32u)]] \
void NAME(const device int8_t* Xs [[buffer(0)]], const device uchar* W [[buffer(1)]], \
          const device float* S [[buffer(2)]], const device TfFq2ExactRowMeta* meta [[buffer(3)]], \
          device float* Y [[buffer(4)]], constant TfFq2ExactArgs& a [[buffer(5)]], \
          uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
  threadgroup int8_t smW[BK * BN]; \
  tf_fq2e_nax_impl<CODE, NSG, BM, BN, BK, SL>(Xs, W, S, meta, Y, a, tid, tg, smW); \
}

TF_FQ2E_NAX_KERN(tf_fq2_nax_fq5_s3_8sg, 12u, 8u, 128u, 64u, 128u, 3u)
TF_FQ2E_NAX_KERN(tf_fq2_nax_fq5_s4_8sg, 12u, 8u, 128u, 64u, 128u, 4u)
TF_FQ2E_NAX_KERN(tf_fq2_nax_fq6_s3_8sg, 14u, 8u, 128u, 64u, 128u, 3u)
TF_FQ2E_NAX_KERN(tf_fq2_nax_fq6_s4_8sg, 14u, 8u, 128u, 64u, 128u, 4u)
TF_FQ2E_NAX_KERN(tf_fq2_nax_gen_s3_4sg, 0xFFu, 4u, 64u, 64u, 128u, 3u)
TF_FQ2E_NAX_KERN(tf_fq2_nax_gen_s4_4sg, 0xFFu, 4u, 64u, 64u, 128u, 4u)
#endif
#endif
