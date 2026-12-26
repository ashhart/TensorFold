// Metal 3.2 exact small-row/decode MoE epilogues: inline int96 fixup, SwiGLU+rot_enc, combine+hc_post.

struct TfOzMoeSwigluArgs {
  uint k_in, n_mid, slots, experts;
  float limit;
  uint pad;
};
static_assert(sizeof(TfOzMoeSwigluArgs) == 24, "TfOzMoeSwigluArgs ABI mismatch");

struct TfOzMoeCombineArgs {
  uint k_mid, n_out, rows, topk, experts, per_group, write_bf16, has_shared;
  ulong y_stride, shared_stride;
};
static_assert(sizeof(TfOzMoeCombineArgs) == 48, "TfOzMoeCombineArgs ABI mismatch");

inline float tf_ozms_silu(float x) { return x / (1.0f + precise::exp(-x)); }
inline float tf_ozms_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }
inline float tf_ozms_pow2(int e) { return as_type<float>(uint(e + 127) << 23u); }

inline int tf_ozms_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23u) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline uint tf_ozms_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20u) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23u) - 120u) << 3u) | ((b >> 20u) & 7u);
  return neg ? (c | 0x80u) : c;
}

inline float tf_ozms_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7u) | ((c & 0x80u) << 8u)))) * 256.0f;
}

// Inline exact int96 (finite) or ascending-k FP32 (non-finite) dot for 128 cols (4 cols/lane) of a flagged slot.
__attribute__((noinline)) static void tf_ozms_fixup_128(const device half* xr, TfOzMoeExpert d,
                              const device int* mul1_w_int, uint k, uint base, uint lane,
                              thread float (&h)[4]) {
  float local = 0.0f;
  for (uint kk = lane; kk < k; kk += 32u) {
    const float av = fabs(float(xr[kk]));
    local = (av != av || av > local) ? av : local;
  }
  const bool lane_bad = !isfinite(local);
  const bool bad = simd_any(lane_bad);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const uint nc = col & 15u;
    const device uchar* col_tiles = d.trellis + ulong(col >> 4u) * d.tile_n_stride;
    if (!bad) {
      uint lo = 0u, mid = 0u;
      int hi = 0;
      for (uint kk = 0u; kk < k; ++kk) {
        const device uchar* tile = col_tiles + ulong(kk >> 4u) * d.tile_k_stride;
        const ushort st = tf_ozaki_state_at(tile, d.halves, kk & 15u, nc);
        const long xq = long(ldexp(float(xr[kk]), 24));
        tf_ozaki_int96_add(lo, mid, hi, xq * long(mul1_w_int[tf_ozaki_mul1_sum(st)]));
      }
      h[j] = tf_ozaki_int96_to_f32_rne(lo, mid, hi);
    } else {
      float acc = 0.0f;
      for (uint kk = 0u; kk < k; ++kk) {
        const device uchar* tile = col_tiles + ulong(kk >> 4u) * d.tile_k_stride;
        const ushort st = tf_ozaki_state_at(tile, d.halves, kk & 15u, nc);
        acc = fma(float(xr[kk]), float(tf_ozaki_mul1_f16(st)), acc);
      }
      h[j] = acc;
    }
  }
}

inline void tf_ozms_swiglu_blk(const device float* gu_sums, const device half* gx_h, const device half* ux_h,
                               bool g_fix, bool u_fix, TfOzMoeExpert dg, TfOzMoeExpert du, TfOzMoeExpert dd,
                               const device int* mul1_w_int, constant TfOzMoeSwigluArgs& a, uint slot, uint base,
                               float wt, uint lane, thread half (&out_h)[4], thread float& local) {
  float yv[2][4];
  for (uint v = 0u; v < 2u; ++v) {
    const TfOzMoeExpert d = (v == 0u) ? dg : du;
    const bool do_fix = (v == 0u) ? g_fix : u_fix;
    float h[4];
    if (do_fix) {
      tf_ozms_fixup_128((v == 0u) ? gx_h : ux_h, d, mul1_w_int, a.k_in, base, lane, h);
    } else {
      const ulong off = (ulong(v) * ulong(a.slots) + ulong(slot)) * ulong(a.n_mid);
      for (uint j = 0u; j < 4u; ++j) h[j] = gu_sums[off + base + lane + 32u * j];
    }
    tf_ozaki_hadamard(h, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint ncol = base + lane + 32u * j;
      float out = (h[j] * kTfOzMsRotate) * tf_ozaki_scale(d.sv, ncol, d.sv_signs);
      if (d.has_bias) out += float(d.bias[ncol]);
      yv[v][j] = float(bfloat(out));
    }
  }
  float dv[4];
  for (uint j = 0u; j < 4u; ++j) {
    const float g = tf_ozms_clip(yv[0][j], -INFINITY, a.limit);
    const float u = tf_ozms_clip(yv[1][j], -a.limit, a.limit);
    const float val = float(bfloat(tf_ozms_silu(g) * u * wt));
    const float amax = simd_max(isfinite(val) ? fabs(val) : 0.0f);
    const float bad = simd_max(isfinite(val) ? 0.0f : 1.0f);
    const int s = tf_ozms_exp(amax);
    const float q = tf_ozms_val(tf_ozms_code(min(fabs(val) * tf_ozms_pow2(-s), 448.0f), signbit(val))) * tf_ozms_pow2(s);
    const bfloat av = bfloat(bad != 0.0f ? NAN : q);
    const uint xb = uint(as_type<ushort>(av)) << 16u;
    const uint ncol = base + lane + 32u * j;
    dv[j] = as_type<float>(xb) * tf_ozaki_scale(dd.su, ncol, dd.su_signs);
  }
  tf_ozaki_hadamard(dv, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const half hv = half(dv[j] * kTfOzMsRotate);
    out_h[j] = hv;
    const float av = fabs(float(hv));
    local = (av != av || av > local) ? av : local;
  }
}

// Register-only 576-thread (18 SG) fused gate/up rot_out + SwiGLU + act_quant + down rot_in + int32/xr encode.
[[kernel, max_total_threads_per_threadgroup(576)]] void tf_oz_moe_s_swiglu_enc(
    const device float* gu_sums [[buffer(0)]], const device uchar* gu_slot_buf [[buffer(1)]],
    const device int* gu_ex [[buffer(2)]], const device uint* picks [[buffer(3)]],
    const device float* wts [[buffer(4)]], const device TfOzMoeExpert* gate [[buffer(5)]],
    const device TfOzMoeExpert* up [[buffer(6)]], const device TfOzMoeExpert* down [[buffer(7)]],
    const device int* mul1_w_int [[buffer(8)]], device uchar* dn_slot_buf [[buffer(9)]],
    device int* dn_ex [[buffer(10)]], device atomic_uint* cum_fixup [[buffer(11)]],
    constant TfOzMoeSwigluArgs& a [[buffer(12)]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red[18];
  threadgroup uint bad_sg[18];
  const uint slot = tg.x;
  if (slot >= a.slots) return;
  const uint e = picks[slot];
  if (e >= a.experts) {
    if (tid == 0u) dn_ex[slot] = 0;
    return;
  }
  const TfOzMoeExpert dg = gate[e], du = up[e], dd = down[e];
  const bool g_fix = (gu_ex[slot] == kTfOzMsNoEx);
  const bool u_fix = (gu_ex[a.slots + slot] == kTfOzMsNoEx);
  const device half* gx_h = reinterpret_cast<const device half*>(gu_slot_buf + ulong(slot) * ulong(a.k_in) * 4ul);
  const device half* ux_h = reinterpret_cast<const device half*>(gu_slot_buf + ulong(a.slots + slot) * ulong(a.k_in) * 4ul);
  const float wt = wts[slot];
  const uint niters = (a.n_mid <= 2304u) ? 1u : 3u;
  half hreg[3][4];
  float local = 0.0f;
  for (uint it = 0u; it < niters; ++it) {
    const uint base = (sg + it * 18u) * 128u;
    if (base < a.n_mid) {
      tf_ozms_swiglu_blk(gu_sums, gx_h, ux_h, g_fix, u_fix, dg, du, dd, mul1_w_int, a, slot, base, wt, lane,
                         hreg[it], local);
    }
  }
  const bool lane_bad = !isfinite(local);
  local = simd_max(local);
  const bool sg_bad = simd_any(lane_bad);
  if (sg_bad) local = NAN;
  if (lane == 0u) red[sg] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = 0.0f;
  bool nf = false;
  for (uint w = 0u; w < 18u; ++w) {
    const float rv = red[w];
    if (!isfinite(rv)) nf = true;
    else if (rv > amax) amax = rv;
  }
  device uchar* dst_base = dn_slot_buf + ulong(slot) * ulong(a.n_mid) * 4ul;
  if (nf) {
    device half* dst_h = reinterpret_cast<device half*>(dst_base);
    for (uint it = 0u; it < niters; ++it) {
      const uint base = (sg + it * 18u) * 128u;
      if (base < a.n_mid) for (uint q = 0u; q < 4u; ++q) dst_h[base + lane + 32u * q] = hreg[it][q];
    }
    if (tid == 0u) {
      dn_ex[slot] = kTfOzMsNoEx;
      atomic_fetch_add_explicit(&cum_fixup[0], 1u, memory_order_relaxed);
    }
    return;
  }
  const int exr = tf_ozaki_ceil_log2_pos(amax);
  const float sv = exp2(float(30 - exr));
  device int* dst_i = reinterpret_cast<device int*>(dst_base);
  bool lane_lossy = false;
  for (uint it = 0u; it < niters; ++it) {
    const uint base = (sg + it * 18u) * 128u;
    if (base < a.n_mid) {
      for (uint q = 0u; q < 4u; ++q) {
        const float sc = float(hreg[it][q]) * sv;
        const bool lc = trunc(sc) != sc;
        lane_lossy = lane_lossy || lc;
        dst_i[base + lane + 32u * q] = int(round(sc));
      }
    }
  }
  const uint any_l = simd_any(lane_lossy) ? 1u : 0u;
  if (lane == 0u) bad_sg[sg] = any_l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint rb = 0u;
  for (uint w = 0u; w < 18u; ++w) rb |= bad_sg[w];
  if (rb != 0u) {
    device half* dst_h = reinterpret_cast<device half*>(dst_base);
    for (uint it = 0u; it < niters; ++it) {
      const uint base = (sg + it * 18u) * 128u;
      if (base < a.n_mid) for (uint q = 0u; q < 4u; ++q) dst_h[base + lane + 32u * q] = hreg[it][q];
    }
    if (tid == 0u) {
      dn_ex[slot] = kTfOzMsNoEx;
      atomic_fetch_add_explicit(&cum_fixup[0], 1u, memory_order_relaxed);
    }
  } else if (tid == 0u) {
    dn_ex[slot] = exr;
  }
}

// Uncontracted hc_post matching glue.metal / exl3_fast_epilogue.metal (#11441) bit for bit.
inline void tf_ozms_hc_post_col(float b, const device bfloat* res, const device float* c,
                                const device float* post, device bfloat* y, uint dim) {
#pragma clang fp contract(off)
  for (uint k = 0u; k < 4u; ++k) {
    const float mm = ((c[k] * float(res[0]) + c[4u + k] * float(res[dim])) +
                      c[8u + k] * float(res[2u * dim])) + c[12u + k] * float(res[3u * dim]);
    y[k * dim] = bfloat(post[k] * b + mm);
  }
}

// 8-warp parallel down rotate_out into TG (4128 B) + 4-warp exact 8-group binary-tree combine.
inline bool tf_ozms_combine_mw(const device float* dn_sums, const device uchar* dn_slot_buf,
                               const device int* dn_ex, const device uint* picks,
                               const device TfOzMoeExpert* down, const device int* mul1_w_int,
                               constant TfOzMoeCombineArgs& a, threadgroup float (&tgb)[8][128],
                               threadgroup uint (&tgg)[8], uint row, uint base, uint sg, uint lane,
                               thread uint& out_ncol, thread float& out_routed) {
  if (sg < a.topk) {
    const uint slot = row * a.topk + sg;
    const uint id = picks[slot];
    if (id < a.experts) {
      const TfOzMoeExpert d = down[id];
      float v[4];
      if (dn_ex[slot] == kTfOzMsNoEx) {
        const device half* xr_h =
            reinterpret_cast<const device half*>(dn_slot_buf + ulong(slot) * ulong(a.k_mid) * 4ul);
        tf_ozms_fixup_128(xr_h, d, mul1_w_int, a.k_mid, base, lane, v);
      } else {
        const ulong off = ulong(slot) * ulong(a.n_out) + base;
        for (uint j = 0u; j < 4u; ++j) v[j] = dn_sums[off + lane + 32u * j];
      }
      tf_ozaki_hadamard(v, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint ncol = base + lane + 32u * j;
        float out = (v[j] * kTfOzMsRotate) * tf_ozaki_scale(d.sv, ncol, d.sv_signs);
        if (d.has_bias) out += float(d.bias[ncol]);
        tgb[sg][lane + 32u * j] = float(bfloat(out));
      }
      if (lane == 0u) tgg[sg] = id / a.per_group;
    } else if (lane == 0u) {
      tgg[sg] = 8u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= 4u) return false;
  const uint off = sg * 32u + lane;
  out_ncol = base + off;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
  for (uint k = 0u; k < a.topk; ++k) {
    const uint grp = tgg[k];
    if (grp >= 8u) continue;
    const float bv = tgb[k][off];
    if (grp == 0u) g0 += bv;
    else if (grp == 1u) g1 += bv;
    else if (grp == 2u) g2 += bv;
    else if (grp == 3u) g3 += bv;
    else if (grp == 4u) g4 += bv;
    else if (grp == 5u) g5 += bv;
    else if (grp == 6u) g6 += bv;
    else g7 += bv;
  }
  out_routed = ((g0 + g1) + (g2 + g3)) + ((g4 + g5) + (g6 + g7));
  return true;
}

// Parallel 8-warp down rotate_out (+ inline rare int96 fixup) + exact 8-group binary-tree combine.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_oz_moe_s_combine(
    const device float* dn_sums [[buffer(0)]], const device uchar* dn_slot_buf [[buffer(1)]],
    const device int* dn_ex [[buffer(2)]], const device ushort* shared_down [[buffer(3)]],
    const device uint* picks [[buffer(4)]], const device TfOzMoeExpert* down [[buffer(5)]],
    const device int* mul1_w_int [[buffer(6)]], device uchar* y [[buffer(7)]],
    constant TfOzMoeCombineArgs& a [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float tgb[8][128];
  threadgroup uint tgg[8];
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows || base >= a.n_out) return;
  uint ncol = 0u;
  float acc = 0.0f;
  if (!tf_ozms_combine_mw(dn_sums, dn_slot_buf, dn_ex, picks, down, mul1_w_int, a, tgb, tgg, row, base, sg, lane,
                          ncol, acc)) return;
  if (a.has_shared != 0u) acc += float(as_type<bfloat>(shared_down[ulong(row) * a.shared_stride + ncol]));
  const ulong at = ulong(row) * a.y_stride + ncol;
  if (a.write_bf16 != 0u) reinterpret_cast<device bfloat*>(y)[at] = bfloat(acc);
  else reinterpret_cast<device float*>(y)[at] = acc;
}

// Parallel 8-warp combine + shared_down + fused uncontracted #11441 hc_post.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_oz_moe_s_combpost(
    const device float* dn_sums [[buffer(0)]], const device uchar* dn_slot_buf [[buffer(1)]],
    const device int* dn_ex [[buffer(2)]], const device ushort* shared_down [[buffer(3)]],
    const device uint* picks [[buffer(4)]], const device TfOzMoeExpert* down [[buffer(5)]],
    const device int* mul1_w_int [[buffer(6)]], device bfloat* y [[buffer(7)]],
    constant TfOzMoeCombineArgs& a [[buffer(8)]], const device bfloat* hc_res [[buffer(9)]],
    const device float* hc_post [[buffer(10)]], const device float* hc_comb [[buffer(11)]],
    device bfloat* hc_out [[buffer(12)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float tgb[8][128];
  threadgroup uint tgg[8];
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows || base >= a.n_out) return;
  uint ncol = 0u;
  float acc = 0.0f;
  if (!tf_ozms_combine_mw(dn_sums, dn_slot_buf, dn_ex, picks, down, mul1_w_int, a, tgb, tgg, row, base, sg, lane,
                          ncol, acc)) return;
  if (a.has_shared != 0u) acc += float(as_type<bfloat>(shared_down[ulong(row) * a.shared_stride + ncol]));
  const bfloat bv = bfloat(acc);
  y[ulong(row) * a.y_stride + ncol] = bv;
  const ulong hc_row = ulong(row) * 4u * a.n_out;
  tf_ozms_hc_post_col(float(bv), hc_res + hc_row + ncol, hc_comb + row * 16u, hc_post + row * 4u,
                      hc_out + hc_row + ncol, a.n_out);
}
