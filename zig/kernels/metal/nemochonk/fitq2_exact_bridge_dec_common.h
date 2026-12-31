// Shared inline helpers for fast M<=4 exact-rounded FITQ 2.0 decode kernels.
#ifndef FITQ2_EXACT_BRIDGE_DEC_COMMON_H
#define FITQ2_EXACT_BRIDGE_DEC_COMMON_H
#include "fitq2_exact_bridge_common.h"

inline long nc_fq2e_sum_sk_i64(const device long* P, ulong base, uint stride, uint split_k) {
  long acc = 0l;
  uint s = 0u;
  for (; s + 4u <= split_k; s += 4u) {
    const long v0 = P[base + ulong(s + 0u) * stride];
    const long v1 = P[base + ulong(s + 1u) * stride];
    const long v2 = P[base + ulong(s + 2u) * stride];
    const long v3 = P[base + ulong(s + 3u) * stride];
    acc += (v0 + v1) + (v2 + v3);
  }
  for (; s < split_k; ++s) acc += P[base + ulong(s) * stride];
  return acc;
}

inline void nc_fq2e_upd_mm(
    float val, thread int& l_max, thread int& l_min, thread uint& nf, thread uint& any_nz) {
  const uint ub = as_type<uint>(val);
  const uint eb = (ub >> 23u) & 0xFFu, mt = ub & 0x7FFFFFu;
  if (eb == 0xFFu) { nf = 1u; return; }
  if (eb == 0u && mt == 0u) return;
  any_nz = 1u;
  const uint m24 = (eb == 0u) ? mt : (mt | 0x800000u);
  const int e_b = (eb == 0u) ? -149 : (int(eb) - 150);
  l_max = max(l_max, e_b + (31 - int(clz(m24))));
  l_min = min(l_min, e_b + int(ctz(m24)));
}

inline float nc_fq2e_dense_kulisch_one(
    const device float* X, const device uint* W, float s_row, uint m, uint col, NcFq2eArgs a) {
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u, nt = col >> 4u, r = col & 15u;
  const uint prev_r = (r - 1u) & 15u, gf5 = 3u * (r >> 1u), f4_idx = 16u + (r << 1u);
  const bool odd5 = (r & 1u) != 0u;
  const int cfloor = TF_FQ2_SPECS[a.code].centre256 >> 8;
  const int hc = int((TF_FQ2_SPECS[a.code].centre256 >> 7) & 1);
  const device float* xr = X + ulong(m) * a.k;
  Fq2Kulisch kul; fq2_kulisch_zero(kul);
  uint nf = 0u;
  for (uint kt = 0u; kt < k_tiles; ++kt) {
    uint hi, lo, pp, fa, fbv, fc, us[4];
    const device uint* tile = W + (ulong(kt) * n_tiles + nt) * TF_FQ2_SPECS[a.code].W;
    if (a.code == 12u) {
      nc_fq2e_ns_load<12u>(tile, r, prev_r, 0u, 0u, 0u, 0u, gf5, odd5, f4_idx, hi, lo, pp, fa, fbv, fc);
      nc_fq2e_ns_dec_u<12u>(hi, lo, pp, fa, fbv, fc, 0u, odd5, us[0], us[1], us[2], us[3]);
    } else {
      nc_fq2e_ns_load<14u>(tile, r, prev_r, 0u, 0u, 0u, 0u, gf5, odd5, f4_idx, hi, lo, pp, fa, fbv, fc);
      nc_fq2e_ns_dec_u<14u>(hi, lo, pp, fa, fbv, fc, 0u, odd5, us[0], us[1], us[2], us[3]);
    }
    for (uint w = 0u; w < 4u; ++w) {
      const uchar4 b = as_type<uchar4>(us[w]);
      const uint xb = (kt << 4u) + (w << 2u);
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb+0u]), 2*(int(b.x)-cfloor)-hc);
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb+1u]), 2*(int(b.y)-cfloor)-hc);
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb+2u]), 2*(int(b.z)-cfloor)-hc);
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb+3u]), 2*(int(b.w)-cfloor)-hc);
    }
  }
  const float uh = ldexp(as_type<float>(TF_FQ2_SPECS[a.code].unit_bits), -1);
  return fq2_kulisch_round_to_f32(kul, nf, uh, s_row);
}

inline float nc_fq2e_dense_peel_one(
    const device uint* W, float s_row, long tx2, NcFq2eMeta rm, uint2 pm,
    const device NcFq2ePeel* plist, uint col, NcFq2eArgs a) {
  const uint n_tiles = a.n >> 4u, nt = col >> 4u, r = col & 15u;
  const int cfloor = TF_FQ2_SPECS[a.code].centre256 >> 8;
  const int hc = int((TF_FQ2_SPECS[a.code].centre256 >> 7) & 1);
  Fq2Kulisch kul; fq2_kulisch_zero(kul);
  fq2_kulisch_add_i64_at(kul, tx2, rm.e_cut + 150);
  uint nf = 0u;
  for (uint j = 0u; j < pm.y; ++j) {
    const NcFq2ePeel pe = plist[pm.x + j];
    const uint bv = nc_fq2e_unpack_one(W, n_tiles, nt, r, pe.col, a.code);
    nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(pe.val), 2 * (int(bv) - cfloor) - hc);
  }
  const float uh = ldexp(as_type<float>(TF_FQ2_SPECS[a.code].unit_bits), -1);
  return fq2_kulisch_round_to_f32(kul, nf, uh, s_row);
}

inline float nc_fq2e_moe_kulisch_one(
    const device float* X_fb, const device uint* W, float s_row, uint x_row, uint col, NcFq2eArgs a) {
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u, nt = col >> 4u, r = col & 15u;
  const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
  const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u), sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
  const device float* xr = X_fb + ulong(x_row) * a.k;
  Fq2Kulisch kul; fq2_kulisch_zero(kul);
  uint nf = 0u;
  for (uint kt = 0u; kt < k_tiles; ++kt) {
    uint hi, lo, pp, fa, fbv, fc, us[4];
    const device uint* tile = W + (ulong(kt) * n_tiles + nt) * 28u;
    nc_fq2e_ns_load<9u>(tile, r, 0u, w3, p3, pp3, sh3, 0u, false, 0u, hi, lo, pp, fa, fbv, fc);
    nc_fq2e_ns_dec_u<9u>(hi, lo, pp, fa, 0u, 0u, sh3, false, us[0], us[1], us[2], us[3]);
    for (uint w = 0u; w < 4u; ++w) {
      const uchar4 b = as_type<uchar4>(us[w]);
      const uint xb = (kt << 4u) + (w << 2u);
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb+0u]), 2*(int(b.x)-21));
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb+1u]), 2*(int(b.y)-21));
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb+2u]), 2*(int(b.z)-21));
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb+3u]), 2*(int(b.w)-21));
    }
  }
  const float uh = ldexp(as_type<float>(TF_FQ2_SPECS[9u].unit_bits), -1);
  return fq2_kulisch_round_to_f32(kul, nf, uh, s_row);
}

inline float nc_fq2e_moe_peel_one(
    const device uint* W, float s_row, long tx2, NcFq2eMeta rm, uint2 pm,
    const device NcFq2ePeel* plist, uint col, NcFq2eArgs a) {
  const uint n_tiles = a.n >> 4u, nt = col >> 4u, r = col & 15u;
  Fq2Kulisch kul; fq2_kulisch_zero(kul);
  fq2_kulisch_add_i64_at(kul, tx2, rm.e_cut + 150);
  uint nf = 0u;
  for (uint j = 0u; j < pm.y; ++j) {
    const NcFq2ePeel pe = plist[pm.x + j];
    const uint bv = nc_fq2e_unpack_one(W, n_tiles, nt, r, pe.col, 9u);
    nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(pe.val), 2 * (int(bv) - 21));
  }
  const float uh = ldexp(as_type<float>(TF_FQ2_SPECS[9u].unit_bits), -1);
  return fq2_kulisch_round_to_f32(kul, nf, uh, s_row);
}

inline void nc_fq2e_encode_row_pass2(
    threadgroup float* sm, uint row, uint k, uint ltid, uint sg, uint lane,
    uint n_threads, uint n_sg, int r_max, int r_min, uint r_nf, uint r_nz,
    int max_sp3, uint sh3,
    threadgroup long* tg_sum, threadgroup atomic_uint* tg_pcnt,
    device float* X_fb, device short* Xlo, device short* Xmid, device short* Xhi,
    device NcFq2eMeta* meta, device NcFq2ePeel* plist, device uint2* pmeta) {
  const ulong rbase = ulong(row) * k;
  const uint rvec = uint(rbase >> 2ul), k_vec = k >> 2u;
  const uint fb_init = (r_nf != 0u) ? 1u : 0u;
  const int span = r_nz ? (r_max - r_min) : 0;
  const bool use3 = (fb_init == 0u && r_nz != 0u && span > 30);
  const bool need_peel = (fb_init == 0u && r_nz != 0u && span > max_sp3);
  const int ec = (fb_init == 0u && r_nz != 0u) ? (need_peel ? (r_max - max_sp3) : r_min) : 0;
  const long h3 = 1l << (sh3 - 1u);
  const long m3 = (1l << sh3) - 1l;
  const uint s4 = use3 ? 2u : 0u;
  device short4* Xlo4 = reinterpret_cast<device short4*>(Xlo);
  device short4* Xmid4 = reinterpret_cast<device short4*>(Xmid);
  device short4* Xhi4 = reinterpret_cast<device short4*>(Xhi);
  long lsum = 0l;
  const ulong pbase = ulong(row) * 512ul;
  if (fb_init == 0u) {
    for (uint v = ltid; v < k_vec; v += n_threads) {
      const uint base = v << 2u;
      short4 lo4, mid4, hi4;
      #pragma clang loop unroll(full)
      for (uint q = 0u; q < 4u; ++q) {
        const float fv = sm[base + q];
        long xi = 0l;
        if (r_nz != 0u) {
          const uint ub = as_type<uint>(fv);
          const uint eb = (ub >> 23u) & 0xFFu, mt = ub & 0x7FFFFFu;
          if (eb != 0u || mt != 0u) {
            const uint m24 = (eb == 0u) ? mt : (mt | 0x800000u);
            const int e_b = (eb == 0u) ? -149 : (int(eb) - 150);
            const int sh = e_b - ec;
            long mag = 0l;
            if (sh >= 0) {
              mag = long(m24) << uint(sh);
            } else {
              const uint cut = uint(-sh);
              if (cut < 24u) {
                mag = long(m24 >> cut);
                const uint rem = m24 & ((1u << cut) - 1u);
                if (rem != 0u) {
                  const uint slot = atomic_fetch_add_explicit(tg_pcnt, 1u, memory_order_relaxed);
                  if (slot < 512u) {
                    float pv = ldexp(float(rem), e_b);
                    if ((ub >> 31u) != 0u) pv = -pv;
                    NcFq2ePeel pe; pe.col = base + q; pe.val = pv;
                    plist[pbase + slot] = pe;
                  }
                }
              } else {
                const uint slot = atomic_fetch_add_explicit(tg_pcnt, 1u, memory_order_relaxed);
                if (slot < 512u) {
                  NcFq2ePeel pe; pe.col = base + q; pe.val = fv;
                  plist[pbase + slot] = pe;
                }
              }
            }
            xi = ((ub >> 31u) != 0u) ? -mag : mag;
          }
        }
        lsum += xi;
        if (!use3) {
          lo4[q] = short(xi & 0xFFFFl);
          hi4[q] = short(xi >> 16);
        } else {
          const long x0 = ((xi + h3) & m3) - h3;
          const long t1 = (xi - x0) >> sh3;
          const long x1 = ((t1 + h3) & m3) - h3;
          lo4[q] = short(x0);
          mid4[q] = short(x1);
          hi4[q] = short((t1 - x1) >> sh3);
        }
      }
      Xlo4[rvec + v] = lo4;
      if (use3) Xmid4[rvec + v] = mid4;
      Xhi4[rvec + v] = hi4;
    }
  } else {
    for (uint i = ltid; i < k; i += n_threads) X_fb[rbase + i] = sm[i];
  }
  const long ssum = nc_fq2e_simd_sum_i64(lsum);
  if (lane == 0u) tg_sum[sg] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint pcnt = atomic_load_explicit(tg_pcnt, memory_order_relaxed);
  const uint fb = (fb_init != 0u || pcnt > 512u) ? 1u : 0u;
  if (fb_init == 0u && fb != 0u) {
    for (uint i = ltid; i < k; i += n_threads) X_fb[rbase + i] = sm[i];
  }
  if (ltid == 0u) {
    long rsum = 0l;
    for (uint s = 0u; s < n_sg; ++s) rsum += tg_sum[s];
    const uint fin_peel = (fb == 0u) ? pcnt : 0u;
    meta[row].e_cut = ec;
    meta[row].s4_flag = s4;
    meta[row].sum_x = rsum;
    meta[row].fb = fb;
    meta[row].pad = fin_peel;
    pmeta[row] = uint2(uint(pbase), fin_peel);
  }
}


inline uint2 nc_fq2e_wf_pack_bf4(float4 v) {
  return uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))),
               as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
}

inline float4 nc_fq2e_wf_round_bf4(float4 v) {
  return float4(float(bfloat(v.x)), float(bfloat(v.y)), float(bfloat(v.z)), float(bfloat(v.w)));
}

struct NcFq2eWideFastArgs {
  uint D, rows;
  float eps;
  uint flags;
  float ww[3], rt[3], f1[3], f2[3];
};

#endif
