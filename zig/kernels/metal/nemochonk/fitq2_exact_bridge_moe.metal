// Grouped MoE exact-rounded FITQ 2.0 decode and activation-prep bridge kernels.
#include "fitq2_exact_bridge_common.h"

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2e_moe_bucket_build(
    const device uint* tids [[buffer(0)]], device uint* boff [[buffer(1)]],
    device uint* bcnt [[buffer(2)]], device uint* rids [[buffer(3)]],
    device uint* cur [[buffer(4)]], device uint* ind [[buffer(6)]],
    device uint2* tiles [[buffer(7)]], constant NcFq2eArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint tg_cnt[512];
  threadgroup uint tg_off[512];
  const uint E = a.num_experts, P = a.m;
  for (uint e = tid; e < E; e += 256u) atomic_store_explicit(&tg_cnt[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < P; i += 256u) atomic_fetch_add_explicit(&tg_cnt[tids[i]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    ind[0]=0u; ind[1]=1u; ind[2]=1u; ind[3]=0u;
    ind[4]=0u; ind[5]=1u; ind[6]=1u; ind[7]=0u; ind[8]=0u; ind[16]=0u; ind[17]=1u; ind[18]=1u;
    uint sum = 0u, nt = 0u;
    const uint bm = (a.pad0 != 0u) ? a.pad0 : 64u;
    for (uint e = 0u; e < E; ++e) {
      const uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
      tg_off[e] = sum; boff[e] = sum; bcnt[e] = c; cur[e] = sum; sum += c;
      if (a.n != 0u) {
        for (uint ml = 0u; ml < c; ml += bm) tiles[nt++] = uint2(e, ml);
      }
    }
    if (a.n != 0u) {
      ind[20] = (a.n + 63u) >> 6u; ind[21] = nt; ind[22] = 1u;
      ind[24] = (a.k + 63u) >> 6u; ind[25] = nt; ind[26] = 1u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < E; e += 256u) atomic_store_explicit(&tg_cnt[e], tg_off[e], memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < P; i += 256u) {
    const uint dst = atomic_fetch_add_explicit(&tg_cnt[tids[i]], 1u, memory_order_relaxed);
    rids[dst] = i;
  }
}

// Fused MoE gather + [cr2->bf] + sign_in + unscaled FWHT128 -> bucket-ordered Xs & meta (and X_f32 for fb).
[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_moe_gather_encode(
    const device bfloat* src [[buffer(0)]], const device uint* shared_si [[buffer(1)]],
    const device uchar* s_slab [[buffer(2)]], const device NcFq2eDesc* descs [[buffer(3)]],
    const device uint* tids [[buffer(4)]], const device uint* rids [[buffer(5)]],
    device int8_t* Xs [[buffer(6)]], device float* X_fb [[buffer(7)]],
    device NcFq2eMeta* meta [[buffer(8)]], device NcFq2ePeel* plist [[buffer(10)]],
    device uint* prows [[buffer(11)]], device uint2* pmeta [[buffer(12)]],
    device atomic_uint* ind [[buffer(13)]], constant NcFq2eArgs& a [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  const uint b_row = tg * 4u + sg;
  if (b_row >= a.m) return;
  const uint pair = rids[b_row];
  const uint s_idx = (a.flags & 2u) != 0u ? pair : (pair / a.top_k);
  const uint eid = tids[pair];
  const device uint* si = (a.flags & 2u) != 0u ? reinterpret_cast<const device uint*>(s_slab + descs[eid].sin_off) : shared_si;
  const bool do_cr2 = (a.clamp_scale > 0.0f);
  const ulong k = a.k, ss = ulong(a.m) * k, rbase = ulong(b_row) * k;
  const ulong srow = ulong(s_idx) * k;
  const uint nblk = uint(k >> 7u);
  int l_max = -100000, l_min = 100000; uint nf = 0u, any_nz = 0u;
  for (uint kb = 0u; kb < nblk; ++kb) {
    const uint base = kb << 7u;
    float v[4];
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + 32u * q;
      float val = float(src[srow + c]);
      if (do_cr2) val = float(bfloat(nc_clamped_relu2(val, a.clamp_scale)));
      if (a.has_si != 0u && ((si[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
      v[q] = val;
    }
    for (uint d = 1u; d < 32u; d <<= 1u) {
      for (uint q = 0u; q < 4u; ++q) {
        const float peer = simd_shuffle_xor(v[q], ushort(d));
        v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
      }
    }
    const float a0=v[0]+v[1], a1=v[0]-v[1], a2=v[2]+v[3], a3=v[2]-v[3];
    const float out[4] = {a0+a2, a1+a3, a0-a2, a1-a3};
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + 32u * q;
      X_fb[rbase + c] = out[q];
      const uint ub = as_type<uint>(out[q]);
      const uint eb = (ub >> 23u) & 0xFFu, mt = ub & 0x7FFFFFu;
      if (eb == 0xFFu) { nf = 1u; continue; }
      if (eb == 0u && mt == 0u) continue;
      any_nz = 1u;
      const uint m24 = (eb == 0u) ? mt : (mt | 0x800000u);
      const int e_b = (eb == 0u) ? -149 : (int(eb) - 150);
      l_max = max(l_max, e_b + (31 - int(clz(m24))));
      l_min = min(l_min, e_b + int(ctz(m24)));
    }
  }
  const int r_max = simd_max(l_max), r_min = simd_min(l_min);
  const uint r_nf = simd_or(nf), r_nz = simd_or(any_nz);
  const int max_span = (a.slices >= 5u) ? 37 : (a.slices >= 4u) ? 29 : 21;
  uint fb = (r_nf != 0u) ? 1u : 0u;
  const bool need_peel = (fb == 0u && r_nz != 0u && (r_max - r_min) > max_span);
  const int ec = (fb == 0u && r_nz != 0u) ? (need_peel ? (r_max - max_span) : r_min) : 0;
  uint lp_cnt = 0u;
  if (need_peel) {
    for (ulong i = lane; i < k; i += 32ul) {
      const uint ub = as_type<uint>(X_fb[rbase + i]);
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
  uint l_oob = 0u, l_need4 = 0u, l_need5 = 0u;
  for (ulong i = lane; i < k; i += 32ul) {
    long xi = 0l;
    uint is_peel = 0u;
    float p_val = 0.0f;
    if (fb == 0u && r_nz != 0u) {
      const float xv = X_fb[rbase + i];
      const uint ub = as_type<uint>(xv);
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
            is_peel = 1u; p_val = xv;
          }
        }
        xi = ((ub >> 31u) != 0u) ? -mag : mag;
      }
    }
    const uint pf = simd_prefix_exclusive_sum(is_peel);
    const uint tot = simd_sum(is_peel);
    if (is_peel != 0u && active_peel != 0u) plist[base_p + p_cur + pf] = {uint(i), p_val};
    p_cur += tot;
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
  if (simd_or(l_oob) != 0u) { fb = 1u; if (lane == 0u) atomic_fetch_add_explicit(&ind[10], 1u, memory_order_relaxed); }
  const uint fin_peel = (fb == 0u) ? active_peel : 0u;
  const uint need4 = simd_or(l_need4), need5 = simd_or(l_need5);
  const uint s4m = (fb != 0u) ? 0u : (need5 != 0u) ? 2u : (need4 != 0u) ? 1u : 0u;
  if (lane == 0u) {
    meta[b_row].e_cut = ec; meta[b_row].s4_flag = s4m; meta[b_row].sum_x = 0l; meta[b_row].fb = fb; meta[b_row].pad = fin_peel;
    if (fb != 0u) {
      atomic_fetch_add_explicit(&ind[9], 1u, memory_order_relaxed);
      atomic_store_explicit(&ind[0], 64u, memory_order_relaxed);
      atomic_store_explicit(&ind[1], a.m, memory_order_relaxed);
      atomic_store_explicit(&ind[2], 1u, memory_order_relaxed);
    }
    if (fin_peel > 0u) {
      const uint pr_i = atomic_fetch_add_explicit(&ind[8], 1u, memory_order_relaxed);
      prows[pr_i] = b_row;
      pmeta[b_row] = uint2(base_p, fin_peel);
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

// M=1..4 MoE decode fq3p5 directly over w_slab0/w_slab1, s_slab, and descs.
[[kernel, max_total_threads_per_threadgroup(64)]]
void nc_fq2e_moe_dec_fq3p5(
    const device uchar* w0 [[buffer(0)]], const device uchar* w1 [[buffer(1)]],
    const device uchar* s_slab [[buffer(2)]], const device NcFq2eDesc* descs [[buffer(3)]],
    const device uint* tids [[buffer(4)]], const device int* Xi [[buffer(5)]],
    const device short* Xlo [[buffer(6)]], const device short* Xhi [[buffer(7)]],
    const device NcFq2eMeta* meta [[buffer(8)]], device bfloat* Y [[buffer(9)]],
    device long* P [[buffer(10)]], device long* Yi64 [[buffer(12)]],
    const device short* Xmid [[buffer(13)]], constant NcFq2eArgs& a [[buffer(11)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)Xi;
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint n_tile = tg.x * 4u + sg * 2u + (lane >> 4u), pair = tg.z;
  if (n_tile >= n_tiles || pair >= a.m || k_tiles == 0u) return;
  const uint x_row = ((a.flags & 8u) != 0u) ? (pair / a.top_k) : pair;
  const NcFq2eMeta rm = meta[x_row];
  if (rm.fb != 0u) return;
  const uint r = lane & 15u, col = (n_tile << 4u) + r;
  const uint split_k = min(max(1u, a.split_k), max(1u, a.k >> 7u)), sk = tg.y, k_stride = n_tiles * 28u;
  const uint kt_per = (k_tiles + split_k - 1u) / split_k;
  const uint kt0 = min(k_tiles, sk * kt_per), kt1 = min(k_tiles, kt0 + kt_per);
  const NcFq2eDesc d = descs[tids[pair]];
  const device uint* W = reinterpret_cast<const device uint*>((d.slab_idx == 0u ? w0 : w1) + d.w_off);
  const device float* S = reinterpret_cast<const device float*>(s_slab + d.s_off);
  const device uint* so = reinterpret_cast<const device uint*>(s_slab + d.sout_off);
  const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
  const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u), sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
  const device uint* base_w = W + ulong(n_tile) * 28u;
  const uint k_vec = a.k >> 2u;
  long acc = 0l;
  if (kt0 < kt1) {
    const device short4* gl = reinterpret_cast<const device short4*>(Xlo) + ulong(x_row) * k_vec;
    const device short4* gh = reinterpret_cast<const device short4*>(Xhi) + ulong(x_row) * k_vec;
    uint hi = 0u, lo = 0u, pp = 0u, fa = 0u, fbv = 0u, fc = 0u;
    nc_fq2e_ns_load<9u>(base_w + ulong(kt0) * k_stride, r, 0u, w3, p3, pp3, sh3, 0u, false, 0u, hi, lo, pp, fa, fbv, fc);
    if (rm.s4_flag != 2u) {
      uint alo = 0u; int ahi = 0; uint cnt = 0u;
      for (uint kt = kt0; kt < kt1; ++kt) {
        uint nhi = 0u, nlo = 0u, npp = 0u, nfa = 0u, nfb = 0u, nfc = 0u, u0, u1, u2, u3;
        if (kt + 1u < kt1) nc_fq2e_ns_load<9u>(base_w + ulong(kt + 1u) * k_stride, r, 0u, w3, p3, pp3, sh3, 0u, false, 0u, nhi, nlo, npp, nfa, nfb, nfc);
        nc_fq2e_ns_dec_u<9u>(hi, lo, pp, fa, 0u, 0u, sh3, false, u0, u1, u2, u3);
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
        hi=nhi; lo=nlo; pp=npp; fa=nfa;
      }
      if (cnt != 0u) acc += long(alo) + (long(ahi) << 16);
    } else {
      const device short4* gm = reinterpret_cast<const device short4*>(Xmid) + ulong(x_row) * k_vec;
      int a0 = 0, a1 = 0, a2 = 0; uint cnt = 0u;
      for (uint kt = kt0; kt < kt1; ++kt) {
        uint nhi = 0u, nlo = 0u, npp = 0u, nfa = 0u, nfb = 0u, nfc = 0u, u0, u1, u2, u3;
        if (kt + 1u < kt1) nc_fq2e_ns_load<9u>(base_w + ulong(kt + 1u) * k_stride, r, 0u, w3, p3, pp3, sh3, 0u, false, 0u, nhi, nlo, npp, nfa, nfb, nfc);
        nc_fq2e_ns_dec_u<9u>(hi, lo, pp, fa, 0u, 0u, sh3, false, u0, u1, u2, u3);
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
        if (++cnt == 16u) { acc += long(a0) + (long(a1) << 15) + (long(a2) << 30); a0 = 0; a1 = 0; a2 = 0; cnt = 0u; }
        hi=nhi; lo=nlo; pp=npp; fa=nfa;
      }
      if (cnt != 0u) acc += long(a0) + (long(a1) << 15) + (long(a2) << 30);
    }
  }
  if (split_k == 1u) {
    if (rm.pad != 0u) Yi64[ulong(pair) * a.n + col] = 2l * (acc - 21l * rm.sum_x);
    else nc_fq2e_store_out(reinterpret_cast<device uchar*>(Y), ulong(pair) * a.n + col, nc_fq2e_round_i64(acc, rm.sum_x, rm.e_cut, 9u, S[col]), so, col, a.has_so, a.out_f32, a.flags);
  } else {
    P[(ulong(pair) * split_k + sk) * a.n + col] = acc;
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_moe_reduce_sk(
    const device long* P [[buffer(0)]], const device uchar* s_slab [[buffer(1)]],
    const device NcFq2eDesc* descs [[buffer(2)]], const device uint* tids [[buffer(3)]],
    const device NcFq2eMeta* meta [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    device long* Yi64 [[buffer(7)]], constant NcFq2eArgs& a [[buffer(6)]], uint tid [[thread_position_in_grid]]) {
  const uint total = a.m * a.n;
  if (tid >= total) return;
  const uint pair = tid / a.n, col = tid % a.n;
  const uint x_row = ((a.flags & 8u) != 0u) ? (pair / a.top_k) : pair;
  const NcFq2eMeta rm = meta[x_row];
  if (rm.fb != 0u) return;
  const NcFq2eDesc d = descs[tids[pair]];
  const device float* S = reinterpret_cast<const device float*>(s_slab + d.s_off);
  const device uint* so = reinterpret_cast<const device uint*>(s_slab + d.sout_off);
  long acc = 0l;
  for (uint s = 0u; s < a.split_k; ++s) acc += P[(ulong(pair) * a.split_k + s) * a.n + col];
  if (rm.pad != 0u) Yi64[tid] = 2l * (acc - 21l * rm.sum_x);
  else nc_fq2e_store_out(reinterpret_cast<device uchar*>(Y), tid, nc_fq2e_round_i64(acc, rm.sum_x, rm.e_cut, 9u, S[col]), so, col, a.has_so, a.out_f32, a.flags);
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void nc_fq2e_moe_kulisch_fb(
    const device float* X_fb [[buffer(0)]], const device uchar* w0 [[buffer(1)]],
    const device uchar* w1 [[buffer(2)]], const device uchar* s_slab [[buffer(3)]],
    const device NcFq2eDesc* descs [[buffer(4)]], const device uint* tids [[buffer(5)]],
    const device uint* rids [[buffer(6)]], const device NcFq2eMeta* meta [[buffer(7)]],
    device bfloat* Y [[buffer(8)]], constant NcFq2eArgs& a [[buffer(9)]],
    uint2 tid [[thread_position_in_grid]], uint2 gsz [[threads_per_grid]]) {
  const uint b_row = tid.y;
  const bool gu_rep = (a.flags & 8u) != 0u;
  const uint x_lim = gu_rep ? (a.m / a.top_k) : a.m;
  if (b_row >= x_lim || meta[b_row].fb == 0u) return;
  const uint p_cnt = gu_rep ? a.top_k : 1u;
  for (uint sl = 0u; sl < p_cnt; ++sl) {
  const uint pair = gu_rep ? (b_row * a.top_k + sl) : ((a.flags & 4u) != 0u ? rids[b_row] : b_row);
  for (uint col = tid.x; col < a.n; col += gsz.x) {
  const NcFq2eDesc d = descs[tids[pair]];
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u, nt = col >> 4u, r = col & 15u;
  const device uint* W = reinterpret_cast<const device uint*>((d.slab_idx == 0u ? w0 : w1) + d.w_off);
  const device float* S = reinterpret_cast<const device float*>(s_slab + d.s_off);
  const device uint* so = reinterpret_cast<const device uint*>(s_slab + d.sout_off);
  const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
  const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u), sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
  const device float* xr = X_fb + ulong(b_row) * a.k;
  Fq2Kulisch kul; fq2_kulisch_zero(kul);
  uint nf = 0u;
  for (uint kt = 0u; kt < k_tiles; ++kt) {
    uint hi, lo, pp, fa, fbv, fc, us[4];
    nc_fq2e_ns_load<9u>(W + (ulong(kt) * n_tiles + nt) * 28u, r, 0u, w3, p3, pp3, sh3, 0u, false, 0u, hi, lo, pp, fa, fbv, fc);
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
  nc_fq2e_store_out(reinterpret_cast<device uchar*>(Y), ulong(pair)*a.n+col, fq2_kulisch_round_to_f32(kul, nf, uh, S[col]), so, col, a.has_so, a.out_f32, a.flags);
  }
  }
}

