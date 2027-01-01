// Grouped MoE output-rotation and fused GU-to-DN prep kernels.
#include "fitq2_exact_bridge_common.h"

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_moe_rot128_f32_dn(
    const device bfloat* src [[buffer(0)]], const device uchar* s_slab [[buffer(1)]],
    const device NcFq2eDesc* descs [[buffer(2)]], const device uint* tids [[buffer(3)]],
    device float* dst [[buffer(4)]], device uint* ind [[buffer(6)]], constant NcFq2eArgs& a [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint kb = tg.x * 4u + sg, pair = tg.y, k = a.k;
  if (kb == 0u && pair == 0u && lane == 0u) {
    ind[0]=0u; ind[1]=1u; ind[2]=1u; ind[3]=0u;
    ind[4]=0u; ind[5]=1u; ind[6]=1u; ind[7]=0u; ind[8]=0u; ind[16]=0u; ind[17]=1u; ind[18]=1u;
  }
  if (kb >= (k >> 7u) || pair >= a.m) return;
  const uint base = kb << 7u;
  const device uint* si = reinterpret_cast<const device uint*>(s_slab + descs[tids[pair]].sin_off);
  const ulong srow = ulong(pair) * k;
  float v[4];
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    float val = float(bfloat(nc_clamped_relu2(float(src[srow + c]), a.clamp_scale)));
    if (((si[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
    v[q] = val;
  }
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d));
      v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const ulong drow = ulong(pair) * k + base + lane;
  dst[drow + 0u] = a0 + a2; dst[drow + 32u] = a1 + a3;
  dst[drow + 64u] = a0 - a2; dst[drow + 96u] = a1 - a3;
}

// Exact output FWHT128 * (1/128 = 2^-7, exact power-of-2) + out_signs -> BF16/FP32.

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_moe_rot128_out(
    const device float* src [[buffer(0)]], const device uchar* s_slab [[buffer(1)]],
    const device NcFq2eDesc* descs [[buffer(2)]], const device uint* tids [[buffer(3)]],
    device bfloat* dst [[buffer(4)]], constant NcFq2eArgs& a [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint kb = tg.x * 4u + sg, pair = tg.y, n = a.n;
  if (kb >= (n >> 7u) || pair >= a.m) return;
  const uint base = kb << 7u;
  const device uint* so = reinterpret_cast<const device uint*>(s_slab + descs[tids[pair]].sout_off);
  const ulong srow = ulong(pair) * n + base + lane;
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
  const ulong drow = ulong(pair) * a.dst_stride + a.col_off;
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    float val = out[q];
    if (((so[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
    dst[drow + c] = bfloat(val);
  }
}


[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_moe_gu_to_dn_encode(
    const device float* gu_y_raw [[buffer(0)]], const device uchar* s_slab [[buffer(1)]],
    const device NcFq2eDesc* gu_descs [[buffer(2)]], const device NcFq2eDesc* dn_descs [[buffer(3)]],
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
  const uint eid = tids[pair];
  const device uint* gu_so = reinterpret_cast<const device uint*>(s_slab + gu_descs[eid].sout_off);
  const device uint* dn_si = reinterpret_cast<const device uint*>(s_slab + dn_descs[eid].sin_off);
  const ulong k = a.k, ss = ulong(a.m) * k, rbase = ulong(b_row) * k, srow = ulong(pair) * k;
  const uint nblk = uint(k >> 7u);
  int l_max = -100000, l_min = 100000; uint nf = 0u, any_nz = 0u;
  for (uint kb = 0u; kb < nblk; ++kb) {
    const uint base = kb << 7u;
    float v[4] = {gu_y_raw[srow+base+lane], gu_y_raw[srow+base+lane+32u], gu_y_raw[srow+base+lane+64u], gu_y_raw[srow+base+lane+96u]};
    for (uint d = 1u; d < 32u; d <<= 1u) {
      for (uint q = 0u; q < 4u; ++q) {
        const float peer = simd_shuffle_xor(v[q], ushort(d));
        v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
      }
    }
    const float g0 = v[0]+v[1], g1 = v[0]-v[1], g2 = v[2]+v[3], g3 = v[2]-v[3];
    const float gout[4] = {(g0+g2)*0.0078125f, (g1+g3)*0.0078125f, (g0-g2)*0.0078125f, (g1-g3)*0.0078125f};
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + 32u * q;
      float val = gout[q];
      if (((gu_so[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
      val = float(bfloat(val));
      val = float(bfloat(nc_clamped_relu2(val, a.clamp_scale)));
      if (((dn_si[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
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
  uint p_cur = 0u, l_oob = 0u, l_need4 = 0u, l_need5 = 0u;
  for (ulong i = lane; i < k; i += 32ul) {
    long xi = 0l; uint is_peel = 0u; float p_val = 0.0f;
    if (fb == 0u && r_nz != 0u) {
      const float xv = X_fb[rbase + i];
      const uint ub = as_type<uint>(xv);
      const uint eb = (ub >> 23u) & 0xFFu, mt = ub & 0x7FFFFFu;
      if (eb != 0u || mt != 0u) {
        const uint m24 = (eb == 0u) ? mt : (mt | 0x800000u);
        const int e_b = (eb == 0u) ? -149 : (int(eb) - 150);
        const int sh = e_b - ec;
        long mag = 0l;
        if (sh >= 0) mag = long(m24) << uint(sh);
        else {
          const uint cut = uint(-sh);
          if (cut < 24u) {
            mag = long(m24 >> cut);
            const uint rem = m24 & ((1u << cut) - 1u);
            if (rem != 0u) { is_peel = 1u; p_val = ldexp(float(rem), e_b); if ((ub >> 31u) != 0u) p_val = -p_val; }
          } else { is_peel = 1u; p_val = xv; }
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
    } else if (v != 0l) l_oob = 1u;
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

// Fused MoE split_k reduce + exact FWHT128 * (1/128) + out_signs for clean (fb==0, pad==0) rows!

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_moe_reduce_sk_rot128(
    const device long* P [[buffer(0)]], const device uchar* s_slab [[buffer(1)]],
    const device NcFq2eDesc* descs [[buffer(2)]], const device uint* tids [[buffer(3)]],
    const device NcFq2eMeta* meta [[buffer(4)]], device bfloat* dst [[buffer(5)]],
    device long* Yi64 [[buffer(7)]], constant NcFq2eArgs& a [[buffer(6)]],
    uint ltid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float sm[128];
  const uint blk = tg.x, pair = tg.y;
  if (blk >= (a.n >> 7u) || pair >= a.m) return;
  const uint x_row = ((a.flags & 8u) != 0u) ? (pair / a.top_k) : pair;
  const NcFq2eMeta rm = meta[x_row];
  if (rm.fb != 0u) return;
  const uint col = (blk << 7u) + ltid;
  const NcFq2eDesc d = descs[tids[pair]];
  const device float* S = reinterpret_cast<const device float*>(s_slab + d.s_off);
  const device uint* so = reinterpret_cast<const device uint*>(s_slab + d.sout_off);
  long acc = 0l;
  for (uint s = 0u; s < a.split_k; ++s) acc += P[(ulong(pair) * a.split_k + s) * a.n + col];
  if (rm.pad != 0u) {
    Yi64[ulong(pair) * a.n + col] = 2l * (acc - 21l * rm.sum_x);
    return;
  }
  sm[ltid] = nc_fq2e_round_i64(acc, rm.sum_x, rm.e_cut, 9u, S[col]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint base = sg << 5u;
  float v[4] = {sm[lane], sm[lane + 32u], sm[lane + 64u], sm[lane + 96u]};
  for (uint d0 = 1u; d0 < 32u; d0 <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d0));
      v[q] = (lane & d0) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float fw = (sg == 0u) ? (a0 + a2) : (sg == 1u) ? (a1 + a3) : (sg == 2u) ? (a0 - a2) : (a1 - a3);
  float val = fw * 0.0078125f;
  const uint oc = (blk << 7u) + base + lane;
  if (((so[oc >> 5u] >> (oc & 31u)) & 1u) != 0u) val = -val;
  dst[ulong(pair) * a.dst_stride + a.col_off + oc] = bfloat(val);
}

// Conditional rot128_out for dirty (fb!=0 || pad!=0) rows only.

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_moe_rot128_out_dirty(
    const device float* src [[buffer(0)]], const device uchar* s_slab [[buffer(1)]],
    const device NcFq2eDesc* descs [[buffer(2)]], const device uint* tids [[buffer(3)]],
    const device NcFq2eMeta* meta [[buffer(6)]], device bfloat* dst [[buffer(4)]],
    constant NcFq2eArgs& a [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint kb = tg.x * 4u + sg, pair = tg.y, n = a.n;
  if (kb >= (n >> 7u) || pair >= a.m) return;
  const uint x_row = ((a.flags & 8u) != 0u) ? (pair / a.top_k) : pair;
  const NcFq2eMeta rm = meta[x_row];
  if (rm.fb == 0u && rm.pad == 0u) return;
  const uint base = kb << 7u;
  const device uint* so = reinterpret_cast<const device uint*>(s_slab + descs[tids[pair]].sout_off);
  const ulong srow = ulong(pair) * n + base + lane;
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
  const ulong drow = ulong(pair) * a.dst_stride + a.col_off;
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    float val = out[q];
    if (((so[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
    dst[drow + c] = bfloat(val);
  }
}
