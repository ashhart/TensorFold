// Exact-rounded FITQ 2.0 fq3p5 grouped MoE decode + Metal 4.0 NAX prefill.
#ifndef TF_FITQ2_EXACT_NAX_MOE_METAL
#define TF_FITQ2_EXACT_NAX_MOE_METAL
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

struct TfFq2MoeExactArgs {
  uint m, n, k, top_k, num_experts, slices, split_k, flags;
};

struct TfFq2MoeRowMeta {
  int e_cut;
  uint s4_flag;
  long sum_x;
  uint fb;
  uint pad;
};

inline void tf_fq2em_load_fq3p5(const device uint* t, uint r, uint w3, uint p3, uint pp3,
                                uint sh3, thread uint& hi, thread uint& lo,
                                thread uint& pp, thread uint& fa) {
  hi = t[w3]; lo = t[p3]; pp = (sh3 == 24u) ? t[pp3] : 0u; fa = t[12u + r];
}

inline void tf_fq2em_dec_fq3p5_u(uint hi, uint lo, uint pp, uint fa, uint sh3,
                                 thread uint& u0, thread uint& u1,
                                 thread uint& u2, thread uint& u3) {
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
}

inline uint tf_fq2em_swar_sub21(uint q) {
  return ((q & 0x7F7F7F7Fu) + 0x6B6B6B6Bu) ^ ((~q) & 0x80808080u);
}

inline float tf_fq2em_finish_i64(long acc_raw, long sum_x, int ec, float s_row) {
  const long acc = acc_raw - 21l * sum_x;
  const long tx2 = 2l * acc;
  return fq2_exact_round_i64_to_f32(tx2, ec - 1, as_type<float>(TF_FQ2_SPECS[9u].unit_bits), s_row);
}

// Grouped MoE M=1..4 exact decode with 0 inner flush for fq3p5.
[[kernel, max_total_threads_per_threadgroup(64)]]
void tf_fq2_exact_moe_dec_fq3p5(
    const device uint* W_all [[buffer(0)]], const device float* S_all [[buffer(1)]],
    const device uint* tids [[buffer(2)]], const device int* Xi [[buffer(3)]],
    const device short* Xlo [[buffer(4)]], const device short* Xhi [[buffer(5)]],
    const device TfFq2MoeRowMeta* meta [[buffer(6)]], device float* Y [[buffer(7)]],
    device long* P [[buffer(8)]], constant TfFq2MoeExactArgs& a [[buffer(9)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint W_WORDS = 28u;
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint n_tile = tg.x * 4u + sg * 2u + (lane >> 4u);
  const uint slot = tg.z;
  if (n_tile >= n_tiles || slot >= a.top_k) return;
  const TfFq2MoeRowMeta rm = meta[slot];
  if (rm.fb != 0u) return;
  const uint eid = tids[slot];
  const device uint* W = W_all + ulong(eid) * n_tiles * k_tiles * W_WORDS;
  const device float* S = S_all + ulong(eid) * a.n;
  const uint r = lane & 15u;
  const uint col = (n_tile << 4u) + r;
  const uint split_k = max(1u, a.split_k), sk = tg.y;
  const uint k_stride = n_tiles * W_WORDS;
  const uint tk_per = (k_tiles + split_k - 1u) / split_k;
  const uint tk0 = min(k_tiles, sk * tk_per), tk1 = min(k_tiles, tk0 + tk_per);
  const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
  const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u), sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
  const device uint* base_w = W + ulong(n_tile) * W_WORDS;
  const uint k_vec = a.k >> 2u;
  long acc_all = 0l;
  if (tk0 < tk1) {
    if (rm.s4_flag == 0u) {
      const device short4* gl = reinterpret_cast<const device short4*>(Xlo) + ulong(slot) * k_vec;
      const device short4* gh = reinterpret_cast<const device short4*>(Xhi) + ulong(slot) * k_vec;
      int alo = 0, ahi = 0;
      long ilo = 0l, ihi = 0l;
      uint cnt = 0u;
      uint hi, lo, pp, fa;
      tf_fq2em_load_fq3p5(base_w + ulong(tk0) * k_stride, r, w3, p3, pp3, sh3, hi, lo, pp, fa);
      for (uint tk = tk0; tk < tk1; ++tk) {
        uint nhi = 0u, nlo = 0u, npp = 0u, nfa = 0u, u0, u1, u2, u3;
        if (tk + 1u < tk1) tf_fq2em_load_fq3p5(base_w + ulong(tk + 1u) * k_stride, r, w3, p3, pp3, sh3, nhi, nlo, npp, nfa);
        tf_fq2em_dec_fq3p5_u(hi, lo, pp, fa, sh3, u0, u1, u2, u3);
        hi = nhi; lo = nlo; pp = npp; fa = nfa;
        const uint xb = tk << 2u;
        const uchar4 b0 = as_type<uchar4>(u0), b1 = as_type<uchar4>(u1);
        const uchar4 b2 = as_type<uchar4>(u2), b3 = as_type<uchar4>(u3);
        const short4 l0 = gl[xb], h0 = gh[xb], l1 = gl[xb + 1u], h1 = gh[xb + 1u];
        const short4 l2 = gl[xb + 2u], h2 = gh[xb + 2u], l3 = gl[xb + 3u], h3 = gh[xb + 3u];
        alo += int(b0.x) * int(l0.x) + int(b0.y) * int(l0.y) + int(b0.z) * int(l0.z) + int(b0.w) * int(l0.w);
        ahi += int(b0.x) * int(h0.x) + int(b0.y) * int(h0.y) + int(b0.z) * int(h0.z) + int(b0.w) * int(h0.w);
        alo += int(b1.x) * int(l1.x) + int(b1.y) * int(l1.y) + int(b1.z) * int(l1.z) + int(b1.w) * int(l1.w);
        ahi += int(b1.x) * int(h1.x) + int(b1.y) * int(h1.y) + int(b1.z) * int(h1.z) + int(b1.w) * int(h1.w);
        alo += int(b2.x) * int(l2.x) + int(b2.y) * int(l2.y) + int(b2.z) * int(l2.z) + int(b2.w) * int(l2.w);
        ahi += int(b2.x) * int(h2.x) + int(b2.y) * int(h2.y) + int(b2.z) * int(h2.z) + int(b2.w) * int(h2.w);
        alo += int(b3.x) * int(l3.x) + int(b3.y) * int(l3.y) + int(b3.z) * int(l3.z) + int(b3.w) * int(l3.w);
        ahi += int(b3.x) * int(h3.x) + int(b3.y) * int(h3.y) + int(b3.z) * int(h3.z) + int(b3.w) * int(h3.w);
        if (++cnt == 512u) { ilo += long(alo); ihi += long(ahi); alo = 0; ahi = 0; cnt = 0u; }
      }
      ilo += long(alo); ihi += long(ahi);
      acc_all = ilo + (ihi << 12);
    } else {
      const device int4* xi = reinterpret_cast<const device int4*>(Xi) + ulong(slot) * k_vec;
      uint hi, lo, pp, fa;
      tf_fq2em_load_fq3p5(base_w + ulong(tk0) * k_stride, r, w3, p3, pp3, sh3, hi, lo, pp, fa);
      for (uint tk = tk0; tk < tk1; ++tk) {
        uint nhi = 0u, nlo = 0u, npp = 0u, nfa = 0u, u0, u1, u2, u3;
        if (tk + 1u < tk1) tf_fq2em_load_fq3p5(base_w + ulong(tk + 1u) * k_stride, r, w3, p3, pp3, sh3, nhi, nlo, npp, nfa);
        tf_fq2em_dec_fq3p5_u(hi, lo, pp, fa, sh3, u0, u1, u2, u3);
        hi = nhi; lo = nlo; pp = npp; fa = nfa;
        const uint xb = tk << 2u;
        const uchar4 b0 = as_type<uchar4>(u0), b1 = as_type<uchar4>(u1);
        const uchar4 b2 = as_type<uchar4>(u2), b3 = as_type<uchar4>(u3);
        const int4 x0 = xi[xb], x1 = xi[xb + 1u], x2 = xi[xb + 2u], x3 = xi[xb + 3u];
        acc_all += long(b0.x) * long(x0.x) + long(b0.y) * long(x0.y) + long(b0.z) * long(x0.z) + long(b0.w) * long(x0.w);
        acc_all += long(b1.x) * long(x1.x) + long(b1.y) * long(x1.y) + long(b1.z) * long(x1.z) + long(b1.w) * long(x1.w);
        acc_all += long(b2.x) * long(x2.x) + long(b2.y) * long(x2.y) + long(b2.z) * long(x2.z) + long(b2.w) * long(x2.w);
        acc_all += long(b3.x) * long(x3.x) + long(b3.y) * long(x3.y) + long(b3.z) * long(x3.z) + long(b3.w) * long(x3.w);
      }
    }
  }
  if (split_k == 1u) {
    Y[ulong(slot) * a.n + col] = tf_fq2em_finish_i64(acc_all, rm.sum_x, rm.e_cut, S[col]);
  } else {
    P[(ulong(slot) * split_k + sk) * a.n + col] = acc_all;
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_fq2_exact_moe_reduce_sk(
    const device long* P [[buffer(0)]], const device float* S_all [[buffer(1)]],
    const device uint* tids [[buffer(2)]], const device TfFq2MoeRowMeta* meta [[buffer(3)]],
    device float* Y [[buffer(4)]], constant TfFq2MoeExactArgs& a [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  const uint total = a.top_k * a.n;
  if (tid >= total) return;
  const uint slot = tid / a.n, col = tid % a.n;
  const TfFq2MoeRowMeta rm = meta[slot];
  if (rm.fb != 0u) return;
  long acc = 0l;
  for (uint s = 0u; s < a.split_k; ++s) acc += P[(ulong(slot) * a.split_k + s) * a.n + col];
  Y[tid] = tf_fq2em_finish_i64(acc, rm.sum_x, rm.e_cut, S_all[ulong(tids[slot]) * a.n + col]);
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void tf_fq2_exact_moe_kulisch_fb(
    const device float* X [[buffer(0)]], const device uint* W_all [[buffer(1)]],
    const device float* S_all [[buffer(2)]], const device uint* tids [[buffer(3)]],
    const device TfFq2MoeRowMeta* meta [[buffer(4)]], device float* Y [[buffer(5)]],
    constant TfFq2MoeExactArgs& a [[buffer(6)]], uint2 tid [[thread_position_in_grid]]) {
  const uint col = tid.x, slot = tid.y;
  if (col >= a.n || slot >= a.top_k) return;
  const bool force_all = (a.flags & 2u) != 0u;
  if (!force_all && meta[slot].fb == 0u) return;
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u;
  const uint eid = tids[slot];
  const device uint* W = W_all + ulong(eid) * n_tiles * k_tiles * 28u;
  const device float* S = S_all + ulong(eid) * a.n;
  const uint nt = col >> 4u, r = col & 15u;
  const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
  const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u), sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
  const device float* xr = X + ulong(slot) * a.k;
  Fq2Kulisch kul;
  fq2_kulisch_zero(kul);
  uint nf = 0u;
  for (uint kt = 0u; kt < k_tiles; ++kt) {
    uint hi, lo, pp, fa, us[4];
    tf_fq2em_load_fq3p5(W + (ulong(kt) * n_tiles + nt) * 28u, r, w3, p3, pp3, sh3, hi, lo, pp, fa);
    tf_fq2em_dec_fq3p5_u(hi, lo, pp, fa, sh3, us[0], us[1], us[2], us[3]);
    for (uint w = 0u; w < 4u; ++w) {
      const uchar4 b = as_type<uchar4>(us[w]);
      const uint xb = (kt << 4u) + (w << 2u);
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb + 0u]), 2 * (int(b.x) - 21));
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb + 1u]), 2 * (int(b.y) - 21));
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb + 2u]), 2 * (int(b.z) - 21));
      nf |= fq2_kulisch_add_f32_mul_i32(kul, as_type<uint>(xr[xb + 3u]), 2 * (int(b.w) - 21));
    }
  }
  const float u_half = ldexp(as_type<float>(TF_FQ2_SPECS[9u].unit_bits), -1);
  Y[ulong(slot) * a.n + col] = fq2_kulisch_round_to_f32(kul, nf, u_half, S[col]);
}

#if __METAL_VERSION__ >= 400
// Coalesced 4-SG single-buf fused smW grouped MoE fq3p5 NAX prefill.
template <uint BM, uint BN, uint BK, uint SLICES>
inline void tf_fq2em_nax_impl(
    const device int8_t* Xs, const device uint* W_all, const device float* S_all,
    const device uint* bucket_off, const device uint* bucket_cnt,
    const device uint* bucket_eid, const device uint* row_ids,
    const device TfFq2MoeRowMeta* meta, device float* Y,
    constant TfFq2MoeExactArgs& a, uint tid, uint3 tg, threadgroup int8_t* smW) {
  const uint bi = tg.z;
  const uint cnt = bucket_cnt[bi];
  const uint m_loc = tg.y * BM, n0 = tg.x * BN;
  if (m_loc >= cnt || n0 >= a.n) return;
  const uint eid = bucket_eid[bi];
  const uint base_row = bucket_off[bi] + m_loc;
  const uint n_tiles = a.n >> 4u, k_tiles = a.k >> 4u, nt0 = n0 >> 4u;
  const device uint* W = W_all + ulong(eid) * n_tiles * k_tiles * 28u;
  const device float* S = S_all + ulong(eid) * a.n;
  const ulong ss = ulong(a.m) * a.k;
  const uint k_tiles_blk = BK >> 4u;
  constexpr matmul2d_descriptor desc(BM, BN, BK, false, true, false,
                                     matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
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
    for (uint idx = tid; idx < BN * k_tiles_blk; idx += 128u) {
      const uint nr = idx % BN, kt_l = idx / BN;
      const uint nt = nt0 + (nr >> 4u), r = nr & 15u;
      const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
      const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u), sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
      threadgroup uint* dst = reinterpret_cast<threadgroup uint*>(smW) + nr * (BK >> 2u) + kt_l * 4u;
      if (nt >= n_tiles) { dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u; continue; }
      uint hi, lo, pp, fa, u0, u1, u2, u3;
      tf_fq2em_load_fq3p5(W + (ulong(kt0 + kt_l) * n_tiles + nt) * 28u, r, w3, p3, pp3, sh3, hi, lo, pp, fa);
      tf_fq2em_dec_fq3p5_u(hi, lo, pp, fa, sh3, u0, u1, u2, u3);
      dst[0] = tf_fq2em_swar_sub21(u0);
      dst[1] = tf_fq2em_swar_sub21(u1);
      dst[2] = tf_fq2em_swar_sub21(u2);
      dst[3] = tf_fq2em_swar_sub21(u3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong x_off = ulong(base_row) * a.k + kb * BK;
  const int32_t m_rem = int32_t(min(BM, cnt - m_loc));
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
  const float unit = as_type<float>(TF_FQ2_SPECS[9u].unit_bits);
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c0.get_capacity(); ++e) {
    if (!c0.is_valid_element(e)) continue;
    const auto mc = c0.get_multidimensional_index(e);
    const uint col = n0 + uint(mc[0]), mr = m_loc + uint(mc[1]);
    if (mr >= cnt || col >= a.n) continue;
    const uint rid = row_ids[bucket_off[bi] + mr];
    const TfFq2MoeRowMeta rm = meta[rid];
    if (rm.fb != 0u) continue;
    if (SLICES < 4u && rm.s4_flag != 0u) continue;
    long acc = long(c0[e]) + (long(c1[e]) << 8) + (long(c2[e]) << 16);
    if (SLICES >= 4u) acc += (long(c3[e]) << 24);
    Y[ulong(rid) * a.n + col] = fq2_exact_round_i64_to_f32(2l * acc, rm.e_cut - 1, unit, S[col]);
  }
}

#define TF_FQ2EM_NAX_KERN(NAME, BM, BN, BK, SL) \
[[kernel, max_total_threads_per_threadgroup(128)]] \
void NAME(const device int8_t* Xs [[buffer(0)]], const device uint* W_all [[buffer(1)]], \
          const device float* S_all [[buffer(2)]], const device uint* bucket_off [[buffer(3)]], \
          const device uint* bucket_cnt [[buffer(4)]], const device uint* bucket_eid [[buffer(5)]], \
          const device uint* row_ids [[buffer(6)]], const device TfFq2MoeRowMeta* meta [[buffer(7)]], \
          device float* Y [[buffer(8)]], constant TfFq2MoeExactArgs& a [[buffer(9)]], \
          uint tid [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) { \
  threadgroup int8_t smW[BK * BN]; \
  tf_fq2em_nax_impl<BM, BN, BK, SL>(Xs, W_all, S_all, bucket_off, bucket_cnt, bucket_eid, row_ids, meta, Y, a, tid, tg, smW); \
}

TF_FQ2EM_NAX_KERN(tf_fq2_nax_moe_32x64_s3, 32u, 64u, 128u, 3u)
TF_FQ2EM_NAX_KERN(tf_fq2_nax_moe_32x64_s4, 32u, 64u, 128u, 4u)
TF_FQ2EM_NAX_KERN(tf_fq2_nax_moe_64x64_s3, 64u, 64u, 128u, 3u)
TF_FQ2EM_NAX_KERN(tf_fq2_nax_moe_64x64_s4, 64u, 64u, 128u, 4u)
#endif
#endif
