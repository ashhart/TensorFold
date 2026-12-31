// Zero-parity 1-pass FP16 NAX for FITQ 2.0 dense projections and the BF16 router gate.
#include "fitq2_exact_bridge_common.h"

struct NcFq2Fp16XArgs { uint m, k, src_stride, src_f32; float clamp_scale; uint pad; };
struct NcFq2Fp16WArgs { uint n, k, has_si, pad; };
struct NcFq2Fp16NaxArgs { uint m, n, k, code, mode, y_stride, col_off, has_so, out_f32, pad; };
struct NcFq2Fp16GateWArgs { uint n, k; };

// ---------------- activation: BF16/FP32 -> per-row power-of-two scaled FP16 ----------------
inline bool nc_fq2_fp16_exp_of(float v, thread int& e) {
  const uint u = as_type<uint>(v) & 0x7FFFFFFFu;
  if (u >= 0x7F800000u) return false;
  if (u == 0u) return true;
  e = int((u >> 23u) & 0xFFu) - 127;
  return true;
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2_bf16_to_fp16_scaled(const device uchar* src [[buffer(0)]], device half* xout [[buffer(1)]],
                                device float* invs [[buffer(2)]], constant NcFq2Fp16XArgs& a [[buffer(3)]],
                                uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg;
  if (row >= a.m) return;
  threadgroup int emax_sg[8];
  threadgroup uint nf_sg[8];
  threadgroup int s_shared = 0;
  int le = -1000000;
  uint lnf = 0u;
  const uint k4 = a.k & ~3u;
  device bfloat* xbf = reinterpret_cast<device bfloat*>(xout + ulong(row) * a.k);
  if (a.src_f32 == 0u) {
    // Pass 1: one bf16 read, at most one clamp, store the bf16 intermediate in xout.
    for (uint c = tid * 4u; c < k4; c += 1024u) {
      const bfloat4 bv = reinterpret_cast<const device bfloat4*>(
          src + (ulong(row) * a.src_stride + ulong(c)) * 2ul)[0];
      float4 v = float4(float(bv.x), float(bv.y), float(bv.z), float(bv.w));
      if (a.clamp_scale > 0.0f) {
        v = float4(float(bfloat(nc_clamped_relu2(v.x, a.clamp_scale))),
                   float(bfloat(nc_clamped_relu2(v.y, a.clamp_scale))),
                   float(bfloat(nc_clamped_relu2(v.z, a.clamp_scale))),
                   float(bfloat(nc_clamped_relu2(v.w, a.clamp_scale))));
      }
      const bfloat4 bq = bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
      reinterpret_cast<device bfloat4*>(xbf + c)[0] = bq;
      int e;
      if (!nc_fq2_fp16_exp_of(float(bq.x), e)) lnf = 1u; else if (e > le) le = e;
      if (!nc_fq2_fp16_exp_of(float(bq.y), e)) lnf = 1u; else if (e > le) le = e;
      if (!nc_fq2_fp16_exp_of(float(bq.z), e)) lnf = 1u; else if (e > le) le = e;
      if (!nc_fq2_fp16_exp_of(float(bq.w), e)) lnf = 1u; else if (e > le) le = e;
    }
    for (uint c = k4 + tid; c < a.k; c += 256u) {
      float v = float(reinterpret_cast<const device bfloat*>(src)[ulong(row) * a.src_stride + c]);
      if (a.clamp_scale > 0.0f) v = float(bfloat(nc_clamped_relu2(v, a.clamp_scale)));
      const bfloat bq = bfloat(v);
      xbf[c] = bq;
      int e;
      if (!nc_fq2_fp16_exp_of(float(bq), e)) lnf = 1u; else if (e > le) le = e;
    }
  } else {
    for (uint c = tid; c < a.k; c += 256u) {
      float v = reinterpret_cast<const device float*>(src)[ulong(row) * a.src_stride + c];
      if (a.clamp_scale > 0.0f) v = float(bfloat(nc_clamped_relu2(v, a.clamp_scale)));
      int e;
      if (!nc_fq2_fp16_exp_of(v, e)) { lnf = 1u; continue; }
      if (e > le) le = e;
    }
  }
  const int sgmax = simd_max(le);
  const uint sgnf = simd_or(lnf);
  if (lane == 0u) { emax_sg[sg] = sgmax; nf_sg[sg] = sgnf; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    int mx = -1000000;
    uint nf = 0u;
    for (uint i = 0u; i < 8u; ++i) { mx = max(mx, emax_sg[i]); nf |= nf_sg[i]; }
    int s = (nf != 0u || mx <= -1000000) ? 0 : (14 - mx);
    s = clamp(s, -120, 120);
    s_shared = s;
    invs[row] = ldexp(1.0f, -s);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int s = s_shared;
  const float sc = ldexp(1.0f, s);
  if (a.src_f32 == 0u) {
    // Pass 2: read this thread's own bf16 intermediate back (L1/L2 hot), scale to half.
    for (uint c = tid * 4u; c < k4; c += 1024u) {
      const bfloat4 bv = reinterpret_cast<const device bfloat4*>(xbf + c)[0];
      const half4 h = half4(half(float(bv.x) * sc), half(float(bv.y) * sc),
                            half(float(bv.z) * sc), half(float(bv.w) * sc));
      reinterpret_cast<device uint2*>(xout + ulong(row) * a.k + c)[0] = as_type<uint2>(h);
    }
    for (uint c = k4 + tid; c < a.k; c += 256u) {
      const bfloat bv = xbf[c];
      xout[ulong(row) * a.k + c] = half(float(bv) * sc);
    }
  } else {
    for (uint c = tid * 4u; c < k4; c += 1024u) {
      float4 v = reinterpret_cast<const device float4*>(
          src + (ulong(row) * a.src_stride + ulong(c)) * 4ul)[0];
      if (a.clamp_scale > 0.0f) {
        v = float4(float(bfloat(nc_clamped_relu2(v.x, a.clamp_scale))),
                   float(bfloat(nc_clamped_relu2(v.y, a.clamp_scale))),
                   float(bfloat(nc_clamped_relu2(v.z, a.clamp_scale))),
                   float(bfloat(nc_clamped_relu2(v.w, a.clamp_scale))));
      }
      const half4 h = half4(half(v.x * sc), half(v.y * sc), half(v.z * sc), half(v.w * sc));
      reinterpret_cast<device uint2*>(xout + ulong(row) * a.k + c)[0] = as_type<uint2>(h);
    }
    for (uint c = k4 + tid; c < a.k; c += 256u) {
      float v = reinterpret_cast<const device float*>(src)[ulong(row) * a.src_stride + c];
      if (a.clamp_scale > 0.0f) v = float(bfloat(nc_clamped_relu2(v, a.clamp_scale)));
      xout[ulong(row) * a.k + c] = half(v * sc);
    }
  }
}

// ---------------- weight: packed FITQ2 -> FP16 W_hat_bridge (zero parity) ----------------
template <uint CODE, bool ROT>
inline void nc_fq2_fp16_prep_impl(threadgroup int8_t* smW, const device uint* W, const device uint* sgn,
                                  device half* Wh, constant NcFq2Fp16WArgs& a, uint2 tg, uint tid, uint sg,
                                  uint lane) {
  const uint nt = tg.y, kb = tg.x;
  const uint n_tiles = a.n >> 4u, nblocks = a.k >> 7u;
  if (kb >= nblocks || nt >= n_tiles) return;
  if (tid < 128u) {
    const uint row_in = tid >> 3u, ktl = tid & 7u, kt = kb * 8u + ktl, r = row_in;
    const uint prev_r = (r - 1u) & 15u, gf5 = 3u * (r >> 1u), f4_idx = 16u + (r << 1u);
    const bool odd5 = (r & 1u) != 0u;
    const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
    const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u);
    const uint sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
    uint hi, lo, pp, fa, fbv, fc, u0, u1, u2, u3;
    nc_fq2e_ns_load<CODE>(W + (ulong(kt) * n_tiles + nt) * TF_FQ2_SPECS[CODE].W,
                          r, prev_r, w3, p3, pp3, sh3, gf5, odd5, f4_idx,
                          hi, lo, pp, fa, fbv, fc);
    nc_fq2e_ns_dec_u<CODE>(hi, lo, pp, fa, fbv, fc, sh3, odd5, u0, u1, u2, u3);
    const uint ksub = nc_fq2e_ksub(CODE);
    threadgroup uint4* smW4 = reinterpret_cast<threadgroup uint4*>(smW);
    smW4[row_in * 8u + ktl] = uint4(nc_fq2e_swar_sub(u0, ksub), nc_fq2e_swar_sub(u1, ksub),
                                    nc_fq2e_swar_sub(u2, ksub), nc_fq2e_swar_sub(u3, ksub));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 16u) {
    const uint row_in = sg, nr = nt * 16u + row_in;
    const threadgroup int8_t* src = smW + row_in * 128u;
    int v0 = src[lane], v1 = src[lane + 32u], v2 = src[lane + 64u], v3 = src[lane + 96u];
    const uint hc = uint((TF_FQ2_SPECS[CODE].centre256 >> 7) & 1);
    const uint kb0 = kb * 128u, k0 = kb0 + lane;
    const int si0 = (a.has_si != 0u && ((sgn[k0 >> 5u] >> (k0 & 31u)) & 1u) != 0u) ? -1 : 1;
    const int si1 = (a.has_si != 0u && ((sgn[(k0 + 32u) >> 5u] >> ((k0 + 32u) & 31u)) & 1u) != 0u) ? -1 : 1;
    const int si2 = (a.has_si != 0u && ((sgn[(k0 + 64u) >> 5u] >> ((k0 + 64u) & 31u)) & 1u) != 0u) ? -1 : 1;
    const int si3 = (a.has_si != 0u && ((sgn[(k0 + 96u) >> 5u] >> ((k0 + 96u) & 31u)) & 1u) != 0u) ? -1 : 1;
    const ulong base = ulong(nr) * a.k + kb0;
    if (ROT) {
      for (uint d = 1u; d < 32u; d <<= 1u) {
        const int p0 = simd_shuffle_xor(v0, ushort(d)), p1 = simd_shuffle_xor(v1, ushort(d));
        const int p2 = simd_shuffle_xor(v2, ushort(d)), p3 = simd_shuffle_xor(v3, ushort(d));
        v0 = (lane & d) ? (p0 - v0) : (v0 + p0);
        v1 = (lane & d) ? (p1 - v1) : (v1 + p1);
        v2 = (lane & d) ? (p2 - v2) : (v2 + p2);
        v3 = (lane & d) ? (p3 - v3) : (v3 + p3);
      }
      const int a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
      int o0 = a0 + a2, o1 = a1 + a3, o2 = a0 - a2, o3 = a1 - a3;
      if (hc != 0u && lane == 0u) o0 -= 64;
      Wh[base + lane] = half((o0 * si0) * 0.5f);
      Wh[base + lane + 32ul] = half((o1 * si1) * 0.5f);
      Wh[base + lane + 64ul] = half((o2 * si2) * 0.5f);
      Wh[base + lane + 96ul] = half((o3 * si3) * 0.5f);
    } else {
      const int hc_i = int(hc);
      Wh[base + lane] = half((2 * v0 - hc_i) * si0);
      Wh[base + lane + 32ul] = half((2 * v1 - hc_i) * si1);
      Wh[base + lane + 64ul] = half((2 * v2 - hc_i) * si2);
      Wh[base + lane + 96ul] = half((2 * v3 - hc_i) * si3);
    }
  }
}

#define NC_FQ2_FP16_WKERNEL(NAME, CODE, ROT) \
[[kernel, max_total_threads_per_threadgroup(512)]] \
void NAME(const device uint* W [[buffer(0)]], const device uint* sgn [[buffer(1)]], \
          device half* Wh [[buffer(2)]], constant NcFq2Fp16WArgs& a [[buffer(3)]], \
          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup int8_t smW[16u * 128u]; \
  nc_fq2_fp16_prep_impl<CODE, ROT>(smW, W, sgn, Wh, a, tg, tid, sg, lane); \
}
NC_FQ2_FP16_WKERNEL(nc_fq2_fp16_unpack_w12_rot, 12u, true)
NC_FQ2_FP16_WKERNEL(nc_fq2_fp16_unpack_w14_rot, 14u, true)
NC_FQ2_FP16_WKERNEL(nc_fq2_fp16_unpack_w12_raw, 12u, false)
NC_FQ2_FP16_WKERNEL(nc_fq2_fp16_unpack_w14_raw, 14u, false)
#undef NC_FQ2_FP16_WKERNEL

// ---------------- 128x128x64 FP16 NAX with scaled epilogue ----------------
#if __METAL_VERSION__ >= 400
[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2_dense_fp16_nax_128x128(const device half* X [[buffer(0)]], const device half* W [[buffer(1)]],
                                   const device float* S [[buffer(2)]], const device float* invs [[buffer(3)]],
                                   const device uint* so [[buffer(4)]], device uchar* Y [[buffer(5)]],
                                   constant NcFq2Fp16NaxArgs& a [[buffer(6)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint2 tgs [[threadgroups_per_grid]]) {
  const uint sw = (a.pad != 0u) ? a.pad : ((a.k >= 16384u) ? 4u : 16u);
  const uint2 st = nc_fq2e_swizzle_2d(tg, tgs, sw);
  const uint m0 = st.y * 128u, n0 = st.x * 128u;
  if (m0 >= a.m || n0 >= a.n) return;
  const uint m_rem = min(128u, a.m - m0), n_rem = min(128u, a.n - n0);
  constexpr auto desc = matmul2d_descriptor(128, 128, 64, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device half*>(X + ulong(m0) * a.k), dextents<int32_t, 2>(int32_t(a.k), int32_t(m_rem)));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tw(
      const_cast<device half*>(W + ulong(n0) * a.k), dextents<int32_t, 2>(int32_t(a.k), int32_t(n_rem)));
  auto c = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
  for (uint k0 = 0u; k0 < a.k; k0 += 64u) {
    auto as = tx.slice(int(k0), 0), bs = tw.slice(int(k0), 0);
    op.run(as, bs, c);
  }
  const float unit = (a.code == 0u) ? 1.0f : as_type<float>(TF_FQ2_SPECS[a.code].unit_bits);
  const float scale_mul = (a.mode == 0u) ? 2.0f : ((a.mode == 1u || a.mode == 3u) ? 0.5f : 1.0f);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < c.get_capacity(); ++i) {
    if (!c.is_valid_element(i)) continue;
    const auto idx = c.get_multidimensional_index(i);
    const uint r = uint(idx[1]), col = uint(idx[0]);
    if (r >= m_rem || col >= n_rem) continue;
    const uint gr = m0 + r, gc = n0 + col;
    float val = c[i] * S[gc] * unit * invs[gr] * scale_mul;
    if (a.mode == 0u || a.mode == 3u) {
      reinterpret_cast<device float*>(Y)[ulong(gr) * a.n + gc] = val;
    } else {
      if (a.has_so != 0u && ((so[gc >> 5u] >> (gc & 31u)) & 1u) != 0u) val = -val;
      const ulong di = ulong(gr) * a.y_stride + a.col_off + gc;
      if (a.out_f32 != 0u) reinterpret_cast<device float*>(Y)[di] = val;
      else reinterpret_cast<device bfloat*>(Y)[di] = bfloat(val);
    }
  }
}
#endif

// ---------------- 128-pt FWHT output for rotated dense projections ----------------
[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2_fp16_rot128_out(const device float* src [[buffer(0)]], const device uint* so [[buffer(1)]],
                            device uchar* dst [[buffer(2)]], constant NcFq2Fp16NaxArgs& a [[buffer(3)]],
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
  const ulong drow = ulong(r) * a.y_stride + a.col_off;
  for (uint q = 0u; q < 4u; ++q) {
    const uint c = base + lane + 32u * q;
    float val = out[q];
    if (a.has_so != 0u && ((so[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
    if (a.out_f32 != 0u) reinterpret_cast<device float*>(dst)[drow + c] = val;
    else reinterpret_cast<device bfloat*>(dst)[drow + c] = bfloat(val);
  }
}

// ---------------- BF16 router gate -> per-column power-of-two scaled FP16 ----------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2_bf16_gate_to_fp16_scaled(const device bfloat* W [[buffer(0)]], device half* Wh [[buffer(1)]],
                                     device float* col_scale [[buffer(2)]], constant NcFq2Fp16GateWArgs& a [[buffer(3)]],
                                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint col = tg;
  if (col >= a.n) return;
  threadgroup int emax_sg[8];
  threadgroup uint nf_sg[8];
  threadgroup int s_shared = 0;
  int le = -1000000;
  uint lnf = 0u;
  for (uint kk = tid; kk < a.k; kk += 256u) {
    const float v = float(W[ulong(col) * a.k + kk]);
    int e;
    if (!nc_fq2_fp16_exp_of(v, e)) { lnf = 1u; continue; }
    if (e > le) le = e;
  }
  const int sgmax = simd_max(le);
  const uint sgnf = simd_or(lnf);
  if (lane == 0u) { emax_sg[sg] = sgmax; nf_sg[sg] = sgnf; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    int mx = -1000000;
    uint nf = 0u;
    for (uint i = 0u; i < 8u; ++i) { mx = max(mx, emax_sg[i]); nf |= nf_sg[i]; }
    int s = (nf != 0u || mx <= -1000000) ? 0 : (14 - mx);
    s = clamp(s, -120, 120);
    s_shared = s;
    col_scale[col] = ldexp(1.0f, -s);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int s = s_shared;
  for (uint kk = tid; kk < a.k; kk += 256u)
    Wh[ulong(col) * a.k + kk] = half(ldexp(float(W[ulong(col) * a.k + kk]), s));
}
