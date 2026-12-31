// Dense exact-rounded FITQ 2.0 decode, encoder, and output-rotation bridge kernels.
#include "fitq2_exact_bridge_common.h"

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_rot128_f32(
    const device bfloat* src [[buffer(0)]], const device uint* sign_in [[buffer(1)]],
    device float* dst [[buffer(2)]], device uint* ind [[buffer(4)]], constant NcFq2eArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint kb = tg.x * 4u + sg, r = tg.y, k = a.k;
  if (kb == 0u && r == 0u && lane == 0u) {
    ind[0]=0u; ind[1]=1u; ind[2]=1u; ind[3]=0u;
    ind[4]=0u; ind[5]=1u; ind[6]=1u; ind[7]=0u; ind[8]=0u; ind[16]=0u; ind[17]=1u; ind[18]=1u;
  }
  if (kb >= (k >> 7u) || r >= a.m) return;
  const uint base = kb << 7u;
  const ulong srow = ulong(r) * a.src_stride + a.col_off;
  const bool do_cr2 = (a.clamp_scale > 0.0f), do_si = (a.has_si != 0u);
  float v[4];
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    float val = float(src[srow + c]);
    if (do_cr2) val = float(bfloat(nc_clamped_relu2(val, a.clamp_scale)));
    if (do_si && ((sign_in[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
    v[q] = val;
  }
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d));
      v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const ulong drow = ulong(r) * k + base + lane;
  dst[drow + 0u] = a0 + a2; dst[drow + 32u] = a1 + a3;
  dst[drow + 64u] = a0 - a2; dst[drow + 96u] = a1 - a3;
}

// Encode exact FP32 rotated row -> radix-256 Xs[S][M,K] + Xi + Xlo/Xhi (when flags&1) + meta.
[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_encode_rows(
    const device float* X [[buffer(0)]], device int8_t* Xs [[buffer(1)]],
    device int* Xi [[buffer(2)]], device short* Xlo [[buffer(3)]],
    device short* Xhi [[buffer(4)]], device short* Xmid [[buffer(11)]], device NcFq2eMeta* meta [[buffer(5)]],
    device NcFq2ePeel* plist [[buffer(7)]], device uint* prows [[buffer(8)]],
    device uint2* pmeta [[buffer(9)]], device atomic_uint* ind [[buffer(10)]],
    constant NcFq2eArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  const uint row = tg * 4u + sg;
  if (row >= a.m) return;
  const ulong k = a.k, ss = ulong(a.m) * k, rbase = ulong(row) * k;
  const device float* xr = X + rbase;
  int l_max = -100000, l_min = 100000;
  uint nf = 0u, any_nz = 0u;
  for (ulong i = lane; i < k; i += 32ul) {
    const uint ub = as_type<uint>(xr[i]);
    const uint eb = (ub >> 23u) & 0xFFu, mt = ub & 0x7FFFFFu;
    if (eb == 0xFFu) { nf = 1u; continue; }
    if (eb == 0u && mt == 0u) continue;
    any_nz = 1u;
    const uint m24 = (eb == 0u) ? mt : (mt | 0x800000u);
    const int e_b = (eb == 0u) ? -149 : (int(eb) - 150);
    l_max = max(l_max, e_b + (31 - int(clz(m24))));
    l_min = min(l_min, e_b + int(ctz(m24)));
  }
  const int r_max = simd_max(l_max), r_min = simd_min(l_min);
  const uint r_nf = simd_or(nf), r_nz = simd_or(any_nz);
  const int span = r_nz ? (r_max - r_min) : 0;
  const bool write_dec = (a.flags & 1u) != 0u;
  const int max_span = write_dec ? 37 : ((a.slices >= 5u) ? 37 : (a.slices >= 4u) ? 29 : 21);
  uint fb = (r_nf != 0u) ? 1u : 0u;
  const bool need_peel = (fb == 0u && r_nz != 0u && span > max_span);
  const int ec = (fb == 0u && r_nz != 0u) ? (need_peel ? (r_max - max_span) : r_min) : 0;
  const int eff_span = need_peel ? max_span : span;
  const uint s4 = (fb == 0u && r_nz != 0u) ? ((eff_span > 29) ? 2u : (eff_span > 21) ? 1u : 0u) : 0u;
  uint lp_cnt = 0u;
  if (need_peel) {
    for (ulong i = lane; i < k; i += 32ul) {
      const uint ub = as_type<uint>(xr[i]);
      const uint eb = (ub >> 23u) & 0xFFu, mt = ub & 0x7FFFFFu;
      if (eb == 0u && mt == 0u) continue;
      const uint m24 = (eb == 0u) ? mt : (mt | 0x800000u);
      const int e_b = (eb == 0u) ? -149 : (int(eb) - 150);
      if (e_b + int(ctz(m24)) < ec) lp_cnt++;
    }
  }
  const uint row_peel = simd_sum(lp_cnt);
  uint base_p = 0u;
  if (lane == 0u && row_peel > 0u) {
    base_p = atomic_fetch_add_explicit(&ind[7], row_peel, memory_order_relaxed);
    if (base_p + row_peel > 16777216u) { fb = 1u; atomic_fetch_add_explicit(&ind[12], 1u, memory_order_relaxed); }
  }
  fb = simd_or(fb);
  base_p = simd_broadcast_first(base_p);
  const uint active_peel = (fb == 0u && row_peel > 0u) ? row_peel : 0u;
  uint p_cur = 0u;
  long lsum = 0l;
  uint l_oob = 0u, l_need4 = 0u, l_need5 = 0u;
  for (ulong i = lane; i < k; i += 32ul) {
    long xi = 0l;
    uint is_peel = 0u;
    float p_val = 0.0f;
    if (fb == 0u && r_nz != 0u) {
      const uint ub = as_type<uint>(xr[i]);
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
            if (rem != 0u) { is_peel = 1u; p_val = ldexp(float(rem), e_b); if ((ub >> 31u) != 0u) p_val = -p_val; }
          } else {
            is_peel = 1u; p_val = xr[i];
          }
        }
        xi = ((ub >> 31u) != 0u) ? -mag : mag;
      }
    }
    const uint pf = simd_prefix_exclusive_sum(is_peel);
    const uint tot = simd_sum(is_peel);
    if (is_peel != 0u && active_peel != 0u) {
      plist[base_p + p_cur + pf] = {uint(i), p_val};
    }
    p_cur += tot;
    lsum += xi;
    if (write_dec) {
      Xi[rbase + i] = int(xi);
      if (s4 <= 1u) {
        Xlo[rbase + i] = short(xi & 0xFFFFl);
        Xhi[rbase + i] = short(xi >> 16);
      } else {
        const long x0 = ((xi + 4096l) & 8191l) - 4096l;
        const long t1 = (xi - x0) >> 13;
        const long x1 = ((t1 + 4096l) & 8191l) - 4096l;
        Xlo[rbase + i] = short(x0);
        Xmid[rbase + i] = short(x1);
        Xhi[rbase + i] = short((t1 - x1) >> 13);
      }
    } else {
      long v = xi;
      const long b0 = ((v + 128l) & 255l) - 128l; v = (v - b0) >> 8;
      const long b1 = ((v + 128l) & 255l) - 128l; v = (v - b1) >> 8;
      const long b2 = ((v + 128l) & 255l) - 128l; v = (v - b2) >> 8;
      if (a.slices >= 5u) {
        const long b3 = ((v + 128l) & 255l) - 128l;
        const long b4 = (v - b3) >> 8;
        if (b4 < -128l || b4 > 127l) l_oob = 1u;
        if (v != 0l) l_need4 = 1u;
        if (b4 != 0l) l_need5 = 1u;
        Xs[3ul * ss + rbase + i] = int8_t(b3);
        Xs[4ul * ss + rbase + i] = int8_t(b4);
      } else if (a.slices >= 4u) {
        if (v < -128l || v > 127l) l_oob = 1u;
        if (v != 0l) l_need4 = 1u;
        Xs[3ul * ss + rbase + i] = int8_t(v);
      } else {
        if (v != 0l) l_oob = 1u;
      }
      Xs[0ul * ss + rbase + i] = int8_t(b0);
      Xs[1ul * ss + rbase + i] = int8_t(b1);
      Xs[2ul * ss + rbase + i] = int8_t(b2);
    }
  }
  if (!write_dec && simd_or(l_oob) != 0u) { fb = 1u; if (lane == 0u) atomic_fetch_add_explicit(&ind[10], 1u, memory_order_relaxed); }
  const uint fin_peel = (fb == 0u) ? active_peel : 0u;
  const uint need4 = simd_or(l_need4), need5 = simd_or(l_need5);
  const uint s4m = write_dec ? s4 : ((fb != 0u) ? 0u : (need5 != 0u) ? 2u : (need4 != 0u) ? 1u : 0u);
  const long rsum = nc_fq2e_simd_sum_i64(lsum);
  if (lane == 0u) {
    meta[row].e_cut = ec; meta[row].s4_flag = s4m; meta[row].sum_x = rsum; meta[row].fb = fb; meta[row].pad = fin_peel;
    if (fb != 0u) {
      atomic_fetch_add_explicit(&ind[9], 1u, memory_order_relaxed);
      atomic_store_explicit(&ind[0], 64u, memory_order_relaxed);
      atomic_store_explicit(&ind[1], a.m, memory_order_relaxed);
      atomic_store_explicit(&ind[2], 1u, memory_order_relaxed);
    }
    if (fin_peel > 0u) {
      const uint pr_i = atomic_fetch_add_explicit(&ind[8], 1u, memory_order_relaxed);
      prows[pr_i] = row;
      pmeta[row] = uint2(base_p, fin_peel);
      atomic_store_explicit(&ind[4], (a.n != 0u) ? ((a.n + 127u) >> 7u) : 44u, memory_order_relaxed);
      atomic_fetch_max_explicit(&ind[5], pr_i + 1u, memory_order_relaxed);
      atomic_store_explicit(&ind[6], 1u, memory_order_relaxed);
    }
    if (fb != 0u || fin_peel > 0u) {
      atomic_store_explicit(&ind[16], (a.n != 0u) ? (((a.n >> 7u) + 3u) >> 2u) : 64u, memory_order_relaxed);
      atomic_store_explicit(&ind[17], a.m, memory_order_relaxed);
      atomic_store_explicit(&ind[18], 1u, memory_order_relaxed);
    }
  }
}

// Flat row-global 2-limb int32 M<=4 dense decode with one-tile prefetch across kt.
template <uint CODE>
inline void nc_fq2e_dense_dec_impl(
    const device uint* W, const device float* S, const device uint* so,
    const device int* Xi, const device short* Xlo, const device short* Xmid, const device short* Xhi,
    const device NcFq2eMeta* meta, device uchar* Y, device long* P, device long* Yi64,
    constant NcFq2eArgs& a, uint lane, uint2 tg) {
  (void)Xi;
  constexpr uint WW = TF_FQ2_SPECS[CODE].W;
  constexpr int CF = TF_FQ2_SPECS[CODE].centre256 >> 8;
  constexpr uint HC = uint((TF_FQ2_SPECS[CODE].centre256 >> 7) & 1);
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint n_tile = tg.x * 2u + (lane >> 4u);
  if (n_tile >= n_tiles || a.m == 0u || k_tiles == 0u) return;
  const uint r = lane & 15u, prev_r = (r - 1u) & 15u, col = (n_tile << 4u) + r;
  const uint split_k = min(max(1u, a.split_k), max(1u, a.k >> 7u)), sk = tg.y, k_stride = n_tiles * WW;
  const uint kt_per = ((k_tiles + split_k - 1u) / split_k);
  const uint kt0 = min(k_tiles, sk * kt_per), kt1 = min(k_tiles, kt0 + kt_per);
  const uint gf5 = 3u * (r >> 1u), f4_idx = 16u + (r << 1u);
  const bool odd5 = (r & 1u) != 0u;
  const device uint* base_w = W + ulong(n_tile) * WW;
  const uint k_vec = a.k >> 2u;
  for (uint m = 0u; m < a.m; ++m) {
    const NcFq2eMeta rm = meta[m];
    if (rm.fb != 0u) continue;
    long acc = 0l;
    if (kt0 < kt1) {
      const device short4* gl = reinterpret_cast<const device short4*>(Xlo) + ulong(m) * k_vec;
      const device short4* gh = reinterpret_cast<const device short4*>(Xhi) + ulong(m) * k_vec;
      uint hi = 0u, lo = 0u, pp = 0u, fa = 0u, fbv = 0u, fc = 0u;
      nc_fq2e_ns_load<CODE>(base_w + ulong(kt0) * k_stride, r, prev_r, 0u, 0u, 0u, 0u, gf5, odd5, f4_idx, hi, lo, pp, fa, fbv, fc);
      if (rm.s4_flag != 2u) {
        uint alo = 0u; int ahi = 0; uint cnt = 0u;
        for (uint kt = kt0; kt < kt1; ++kt) {
          uint nhi = 0u, nlo = 0u, npp = 0u, nfa = 0u, nfb = 0u, nfc = 0u, u0, u1, u2, u3;
          if (kt + 1u < kt1) nc_fq2e_ns_load<CODE>(base_w + ulong(kt + 1u) * k_stride, r, prev_r, 0u, 0u, 0u, 0u, gf5, odd5, f4_idx, nhi, nlo, npp, nfa, nfb, nfc);
          nc_fq2e_ns_dec_u<CODE>(hi, lo, pp, fa, fbv, fc, 0u, odd5, u0, u1, u2, u3);
          const uint xb = kt << 2u;
          const uchar4 b0=as_type<uchar4>(u0), b1=as_type<uchar4>(u1), b2=as_type<uchar4>(u2), b3=as_type<uchar4>(u3);
          const short4 h0=gh[xb],h1=gh[xb+1u],h2=gh[xb+2u],h3=gh[xb+3u];
          const device ushort4* glu = reinterpret_cast<const device ushort4*>(gl);
          const ushort4 l0=glu[xb],l1=glu[xb+1u],l2=glu[xb+2u],l3=glu[xb+3u];
          alo += uint(b0.x)*uint(l0.x)+uint(b0.y)*uint(l0.y)+uint(b0.z)*uint(l0.z)+uint(b0.w)*uint(l0.w);
          ahi += int(b0.x)*int(h0.x)+int(b0.y)*int(h0.y)+int(b0.z)*int(h0.z)+int(b0.w)*int(h0.w);
          alo += uint(b1.x)*uint(l1.x)+uint(b1.y)*uint(l1.y)+uint(b1.z)*uint(l1.z)+uint(b1.w)*uint(l1.w);
          ahi += int(b1.x)*int(h1.x)+int(b1.y)*int(h1.y)+int(b1.z)*int(h1.z)+int(b1.w)*int(h1.w);
          alo += uint(b2.x)*uint(l2.x)+uint(b2.y)*uint(l2.y)+uint(b2.z)*uint(l2.z)+uint(b2.w)*uint(l2.w);
          ahi += int(b2.x)*int(h2.x)+int(b2.y)*int(h2.y)+int(b2.z)*int(h2.z)+int(b2.w)*int(h2.w);
          alo += uint(b3.x)*uint(l3.x)+uint(b3.y)*uint(l3.y)+uint(b3.z)*uint(l3.z)+uint(b3.w)*uint(l3.w);
          ahi += int(b3.x)*int(h3.x)+int(b3.y)*int(h3.y)+int(b3.z)*int(h3.z)+int(b3.w)*int(h3.w);
          if (++cnt == 16u) { acc += long(alo) + (long(ahi) << 16); alo = 0; ahi = 0; cnt = 0u; }
          hi=nhi; lo=nlo; pp=npp; fa=nfa; fbv=nfb; fc=nfc;
        }
        if (cnt != 0u) acc += long(alo) + (long(ahi) << 16);
      } else {
        const device short4* gm = reinterpret_cast<const device short4*>(Xmid) + ulong(m) * k_vec;
        const uint sh3 = (a.k <= 7168u) ? 14u : 13u;
        int a0 = 0, a1 = 0, a2 = 0; uint cnt = 0u;
        for (uint kt = kt0; kt < kt1; ++kt) {
          uint nhi = 0u, nlo = 0u, npp = 0u, nfa = 0u, nfb = 0u, nfc = 0u, u0, u1, u2, u3;
          if (kt + 1u < kt1) nc_fq2e_ns_load<CODE>(base_w + ulong(kt + 1u) * k_stride, r, prev_r, 0u, 0u, 0u, 0u, gf5, odd5, f4_idx, nhi, nlo, npp, nfa, nfb, nfc);
          nc_fq2e_ns_dec_u<CODE>(hi, lo, pp, fa, fbv, fc, 0u, odd5, u0, u1, u2, u3);
          const uint xb = kt << 2u;
          const uchar4 b0=as_type<uchar4>(u0), b1=as_type<uchar4>(u1), b2=as_type<uchar4>(u2), b3=as_type<uchar4>(u3);
          const short4 l0=gl[xb],m0=gm[xb],h0=gh[xb],l1=gl[xb+1u],m1=gm[xb+1u],h1=gh[xb+1u];
          const short4 l2=gl[xb+2u],m2=gm[xb+2u],h2=gh[xb+2u],l3=gl[xb+3u],m3=gm[xb+3u],h3=gh[xb+3u];
          a0 += int(b0.x)*int(l0.x)+int(b0.y)*int(l0.y)+int(b0.z)*int(l0.z)+int(b0.w)*int(l0.w);
          a1 += int(b0.x)*int(m0.x)+int(b0.y)*int(m0.y)+int(b0.z)*int(m0.z)+int(b0.w)*int(m0.w);
          a2 += int(b0.x)*int(h0.x)+int(b0.y)*int(h0.y)+int(b0.z)*int(h0.z)+int(b0.w)*int(h0.w);
          a0 += int(b1.x)*int(l1.x)+int(b1.y)*int(l1.y)+int(b1.z)*int(l1.z)+int(b1.w)*int(l1.w);
          a1 += int(b1.x)*int(m1.x)+int(b1.y)*int(m1.y)+int(b1.z)*int(m1.z)+int(b1.w)*int(m1.w);
          a2 += int(b1.x)*int(h1.x)+int(b1.y)*int(h1.y)+int(b1.z)*int(h1.z)+int(b1.w)*int(h1.w);
          a0 += int(b2.x)*int(l2.x)+int(b2.y)*int(l2.y)+int(b2.z)*int(l2.z)+int(b2.w)*int(l2.w);
          a1 += int(b2.x)*int(m2.x)+int(b2.y)*int(m2.y)+int(b2.z)*int(m2.z)+int(b2.w)*int(m2.w);
          a2 += int(b2.x)*int(h2.x)+int(b2.y)*int(h2.y)+int(b2.z)*int(h2.z)+int(b2.w)*int(h2.w);
          a0 += int(b3.x)*int(l3.x)+int(b3.y)*int(l3.y)+int(b3.z)*int(l3.z)+int(b3.w)*int(l3.w);
          a1 += int(b3.x)*int(m3.x)+int(b3.y)*int(m3.y)+int(b3.z)*int(m3.z)+int(b3.w)*int(m3.w);
          a2 += int(b3.x)*int(h3.x)+int(b3.y)*int(h3.y)+int(b3.z)*int(h3.z)+int(b3.w)*int(h3.w);
          if (++cnt == 16u) { acc += long(a0) + (long(a1) << sh3) + (long(a2) << (sh3 * 2u)); a0 = 0; a1 = 0; a2 = 0; cnt = 0u; }
          hi=nhi; lo=nlo; pp=npp; fa=nfa; fbv=nfb; fc=nfc;
        }
        if (cnt != 0u) acc += long(a0) + (long(a1) << sh3) + (long(a2) << (sh3 * 2u));
      }
    }
    if (split_k == 1u) {
      if (rm.pad != 0u) Yi64[ulong(m) * a.n + col] = 2l * (acc - long(CF) * rm.sum_x) - (HC != 0u ? rm.sum_x : 0l);
      else nc_fq2e_store_out(Y, ulong(m) * a.dst_stride + a.col_off + col, nc_fq2e_round_i64(acc, rm.sum_x, rm.e_cut, CODE, S[col]), so, col, a.has_so, a.out_f32, a.flags);
    } else {
      P[(ulong(m) * split_k + sk) * a.n + col] = acc;
    }
  }
}

#define NC_FQ2E_DEC(NAME, CODE) \
[[kernel, max_total_threads_per_threadgroup(32)]] \
void NAME(const device uint* W [[buffer(0)]], const device float* S [[buffer(1)]], \
          const device uint* so [[buffer(2)]], const device int* Xi [[buffer(3)]], \
          const device short* Xlo [[buffer(4)]], const device short* Xhi [[buffer(5)]], const device short* Xmid [[buffer(11)]], \
          const device NcFq2eMeta* meta [[buffer(6)]], device uchar* Y [[buffer(7)]], \
          device long* P [[buffer(8)]], device long* Yi64 [[buffer(10)]], constant NcFq2eArgs& a [[buffer(9)]], \
          uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
  nc_fq2e_dense_dec_impl<CODE>(W, S, so, Xi, Xlo, Xmid, Xhi, meta, Y, P, Yi64, a, lane, tg); \
}
NC_FQ2E_DEC(nc_fq2e_dense_dec_fq5, 12u)
NC_FQ2E_DEC(nc_fq2e_dense_dec_fq6, 14u)

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_dense_reduce_sk(
    const device long* P [[buffer(0)]], const device float* S [[buffer(1)]],
    const device uint* so [[buffer(2)]], const device NcFq2eMeta* meta [[buffer(3)]],
    device uchar* Y [[buffer(4)]], device long* Yi64 [[buffer(6)]], constant NcFq2eArgs& a [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  const uint total = a.m * a.n;
  if (tid >= total) return;
  const uint m = tid / a.n, col = tid % a.n;
  const NcFq2eMeta rm = meta[m];
  if (rm.fb != 0u) return;
  long acc = 0l;
  for (uint s = 0u; s < a.split_k; ++s) acc += P[(ulong(m) * a.split_k + s) * a.n + col];
  if (rm.pad != 0u) {
    const int cf = TF_FQ2_SPECS[a.code].centre256 >> 8; const long hc = long((TF_FQ2_SPECS[a.code].centre256 >> 7) & 1);
    Yi64[ulong(m) * a.n + col] = 2l * (acc - long(cf) * rm.sum_x) - (hc != 0l ? rm.sum_x : 0l);
  } else nc_fq2e_store_out(Y, ulong(m) * a.dst_stride + a.col_off + col, nc_fq2e_round_i64(acc, rm.sum_x, rm.e_cut, a.code, S[col]), so, col, a.has_so, a.out_f32, a.flags);
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void nc_fq2e_dense_kulisch_fb(
    const device float* X [[buffer(0)]], const device uint* W [[buffer(1)]],
    const device float* S [[buffer(2)]], const device uint* so [[buffer(3)]],
    const device NcFq2eMeta* meta [[buffer(4)]], device uchar* Y [[buffer(5)]],
    constant NcFq2eArgs& a [[buffer(6)]], uint2 tid [[thread_position_in_grid]],
    uint2 gsz [[threads_per_grid]]) {
  const uint m = tid.y;
  if (m >= a.m || meta[m].fb == 0u) return;
  for (uint col = tid.x; col < a.n; col += gsz.x) {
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
  nc_fq2e_store_out(Y, ulong(m)*a.dst_stride+a.col_off+col, fq2_kulisch_round_to_f32(kul, nf, uh, S[col]), so, col, a.has_so, a.out_f32, a.flags);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_rot128_out(
    const device float* src [[buffer(0)]], const device uint* so [[buffer(1)]],
    device uchar* dst [[buffer(2)]], constant NcFq2eArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint kb = tg.x * 4u + sg, r = tg.y, n = a.n;
  if (kb >= (n >> 7u) || r >= a.m) return;
  const uint base = kb << 7u;
  const ulong srow = ulong(r) * n + base + lane;
  float v[4] = {src[srow + 0u], src[srow + 32u], src[srow + 64u], src[srow + 96u]};
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d));
      v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float out[4] = {(a0 + a2) * 0.0078125f, (a1 + a3) * 0.0078125f,
                        (a0 - a2) * 0.0078125f, (a1 - a3) * 0.0078125f};
  const ulong drow = ulong(r) * a.dst_stride + a.col_off;
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    float val = out[q];
    if (a.has_so != 0u && ((so[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
    if (a.out_f32 != 0u) reinterpret_cast<device float*>(dst)[drow + c] = val;
    else reinterpret_cast<device bfloat*>(dst)[drow + c] = bfloat(val);
  }
}

[[kernel, max_total_threads_per_threadgroup(1)]]
void nc_fq2e_reset_ind(device uint* ind [[buffer(0)]]) {
  ind[0]=0u; ind[1]=1u; ind[2]=1u; ind[3]=0u;
  ind[4]=0u; ind[5]=1u; ind[6]=1u; ind[7]=0u; ind[8]=0u; ind[16]=0u; ind[17]=1u; ind[18]=1u;
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_dense_reduce_sk_rot128(
    const device long* P [[buffer(0)]], const device float* S [[buffer(1)]],
    const device uint* so [[buffer(2)]], const device NcFq2eMeta* meta [[buffer(3)]],
    device uchar* dst [[buffer(4)]], device long* Yi64 [[buffer(6)]],
    constant NcFq2eArgs& a [[buffer(5)]],
    uint ltid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float sm[128];
  const uint blk = tg.x, m = tg.y;
  if (blk >= (a.n >> 7u) || m >= a.m) return;
  const NcFq2eMeta rm = meta[m];
  if (rm.fb != 0u) return;
  const uint col = (blk << 7u) + ltid;
  long acc = 0l;
  for (uint s = 0u; s < a.split_k; ++s) acc += P[(ulong(m) * a.split_k + s) * a.n + col];
  if (rm.pad != 0u) {
    const int cf = TF_FQ2_SPECS[a.code].centre256 >> 8;
    const long hc = long((TF_FQ2_SPECS[a.code].centre256 >> 7) & 1);
    Yi64[ulong(m) * a.n + col] = 2l * (acc - long(cf) * rm.sum_x) - (hc != 0l ? rm.sum_x : 0l);
    return;
  }
  sm[ltid] = nc_fq2e_round_i64(acc, rm.sum_x, rm.e_cut, a.code, S[col]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Exact 128-point FWHT across 4 simdgroups.
  const uint base = sg << 5u;
  float v[4] = {sm[lane], sm[lane + 32u], sm[lane + 64u], sm[lane + 96u]};
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d));
      v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float fw = (sg == 0u) ? (a0 + a2) : (sg == 1u) ? (a1 + a3) : (sg == 2u) ? (a0 - a2) : (a1 - a3);
  float val = fw * 0.0078125f;
  const uint oc = (blk << 7u) + base + lane;
  if (a.has_so != 0u && ((so[oc >> 5u] >> (oc & 31u)) & 1u) != 0u) val = -val;
  const ulong di = ulong(m) * a.dst_stride + a.col_off + oc;
  if (a.out_f32 != 0u) reinterpret_cast<device float*>(dst)[di] = val;
  else reinterpret_cast<device bfloat*>(dst)[di] = bfloat(val);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_rot128_out_dirty(
    const device float* src [[buffer(0)]], const device uint* so [[buffer(1)]],
    const device NcFq2eMeta* meta [[buffer(4)]], device uchar* dst [[buffer(2)]],
    constant NcFq2eArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint kb = tg.x * 4u + sg, r = tg.y, n = a.n;
  if (kb >= (n >> 7u) || r >= a.m) return;
  const NcFq2eMeta rm = meta[r];
  if (rm.fb == 0u && rm.pad == 0u) return;
  const uint base = kb << 7u;
  const ulong srow = ulong(r) * n + base + lane;
  float v[4] = {src[srow + 0u], src[srow + 32u], src[srow + 64u], src[srow + 96u]};
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d));
      v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float out[4] = {(a0 + a2) * 0.0078125f, (a1 + a3) * 0.0078125f,
                        (a0 - a2) * 0.0078125f, (a1 - a3) * 0.0078125f};
  const ulong drow = ulong(r) * a.dst_stride + a.col_off;
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    float val = out[q];
    if (a.has_so != 0u && ((so[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
    if (a.out_f32 != 0u) reinterpret_cast<device float*>(dst)[drow + c] = val;
    else reinterpret_cast<device bfloat*>(dst)[drow + c] = bfloat(val);
  }
}


// Row-invariant exact FP32-accumulated BF16 dense GEMV/GEMM (0-ULP across rows=1..2048).
template <typename OutT, uint NC, uint RB>
inline void nc_fq2e_bf16_dense_exact_impl(
    const device bfloat* X, const device bfloat* W, device OutT* Y,
    constant NcFq2eArgs& a, uint2 tg, uint sg, uint lane) {
  const uint n0 = (tg.x * 4u + sg) * NC;
  const uint r0 = tg.y * RB;
  if (n0 >= a.n || r0 >= a.m) return;
  const uint blocks = a.k >> 3u;
  const uint r_cnt = min(RB, a.m - r0);
  const device uint4* wr[NC];
  const device uint4* xp[RB];
  float acc[NC][RB];
  for (uint c = 0u; c < NC; ++c) {
    wr[c] = reinterpret_cast<const device uint4*>(W + ulong(min(n0 + c, a.n - 1u)) * a.k);
    for (uint r = 0u; r < RB; ++r) acc[c][r] = 0.0f;
  }
  for (uint r = 0u; r < RB; ++r) {
    xp[r] = reinterpret_cast<const device uint4*>(X + ulong(min(r0 + r, a.m - 1u)) * a.src_stride);
  }
  for (uint b = lane; b < blocks; b += 32u) {
    float4 w0[NC], w1[NC];
    for (uint c = 0u; c < NC; ++c) {
      const uint4 wv = wr[c][b];
      w0[c] = nc_bf16x4(wv.xy);
      w1[c] = nc_bf16x4(wv.zw);
    }
    for (uint r = 0u; r < r_cnt; ++r) {
      const uint4 xv = xp[r][b];
      const float4 x0 = nc_bf16x4(xv.xy), x1 = nc_bf16x4(xv.zw);
      for (uint c = 0u; c < NC; ++c) {
        const float d0 = fma(x0.w, w0[c].w, fma(x0.z, w0[c].z, fma(x0.y, w0[c].y, x0.x * w0[c].x)));
        const float d1 = fma(x1.w, w1[c].w, fma(x1.z, w1[c].z, fma(x1.y, w1[c].y, x1.x * w1[c].x)));
        acc[c][r] += (d0 + d1);
      }
    }
  }
  for (uint c = 0u; c < NC; ++c) {
    for (uint r = 0u; r < r_cnt; ++r) {
      const float v = simd_sum(acc[c][r]);
      if (lane == 0u && n0 + c < a.n) {
        Y[ulong(r0 + r) * a.dst_stride + a.col_off + n0 + c] = OutT(v);
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_bf16_dense_exact_bf16(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant NcFq2eArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nc_fq2e_bf16_dense_exact_impl<bfloat, 2u, 8u>(X, W, Y, a, tg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_bf16_dense_exact_f32(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant NcFq2eArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nc_fq2e_bf16_dense_exact_impl<float, 2u, 8u>(X, W, Y, a, tg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_bf16_dense_exact_f32_nc8(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant NcFq2eArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nc_fq2e_bf16_dense_exact_impl<float, 8u, 8u>(X, W, Y, a, tg, sg, lane);
}

