// TensorFold TFQ5 (1.5..5.0 bpw Gaussian Trellis) fused Metal MoE kernels with per-projection mixed rates.
#include <metal_stdlib>
using namespace metal;

#define TF5_UNROLL _Pragma("clang loop unroll(full)")

struct TfTfq5ExpertMeta {
  ulong gate_word_off, up_word_off, down_word_off;
  uint gate_sc_off, up_sc_off, down_sc_off;
  uint gate_su_off, gate_sv_off, up_su_off, up_sv_off, down_su_off, down_sv_off;
  uint gate_rate_x2, up_rate_x2, down_rate_x2, flags;
  uint pad0;
};

struct TfTfq5MoeParams {
  uint rows, dims, inter, experts;
  uint top_k, pick_stride, out_slot_stride, act_mode;
  float param0, param1;
  uint x_stride, flags;
};

inline void tfq5m_fwht128_simd4(thread float4& v, uint lane) {
  TF5_UNROLL
  for (ushort d = 1; d <= 16; d <<= 1) {
    const float ox = simd_shuffle_xor(v.x, d);
    const float oy = simd_shuffle_xor(v.y, d);
    const float oz = simd_shuffle_xor(v.z, d);
    const float ow = simd_shuffle_xor(v.w, d);
    const bool lo = (lane & d) == 0u;
    v.x = lo ? (v.x + ox) : (ox - v.x);
    v.y = lo ? (v.y + oy) : (oy - v.y);
    v.z = lo ? (v.z + oz) : (oz - v.z);
    v.w = lo ? (v.w + ow) : (ow - v.w);
  }
  const float a0 = v.x + v.y, b0 = v.x - v.y;
  const float a1 = v.z + v.w, b1 = v.z - v.w;
  constexpr float inv = 0.08838834764831845f;
  v = float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

inline float4 tfq5m_load4(const device uchar* x, ulong off, uint is_f32) {
  if (is_f32) return *reinterpret_cast<const device float4*>(reinterpret_cast<const device float*>(x) + off);
  const device bfloat* p = reinterpret_cast<const device bfloat*>(x) + off;
  return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}

inline float4 tfq5m_mul_su(float4 v, const device half* su_sv, uint base_off, uint col, bool enabled) {
  if (!enabled) return v;
  const half4 h = *reinterpret_cast<const device half4*>(su_sv + base_off + col);
  return v * float4(h);
}

inline void tfq5m_store4(device uchar* y, ulong off, float4 v, uint is_f32) {
  if (is_f32) {
    *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(y) + off) = v;
    return;
  }
  device bfloat* p = reinterpret_cast<device bfloat*>(y) + off;
  p[0] = bfloat(v.x);
  p[1] = bfloat(v.y);
  p[2] = bfloat(v.z);
  p[3] = bfloat(v.w);
}

template <uint RATE_X2>
inline uint tfq5m_vw(const device uint* tw, uint idx) {
  constexpr uint nwords = 4u * RATE_X2;
  if (idx == 0u) return 0x5A5Au;
  return (idx <= nwords) ? tw[idx - 1u] : 0u;
}

template <uint RATE_X2>
inline void tfq5m_block_accum(
    const device uint* blk_w, float fsc, constant half* lut2048,
    const threadgroup float* s_xrot, uint sg, uint lane,
    thread float& acc_lo, thread float& acc_hi) {
  constexpr uint tw = 4u * RATE_X2;
  constexpr uint k_even = RATE_X2 >> 1;
  constexpr uint k_odd = (RATE_X2 + 1u) >> 1;
  const uint t = lane & 3u;
  const uint b0 = 16u + 4u * lane * RATE_X2 + k_even;
  const uint widx = b0 >> 5;
  const uint off = b0 & 31u;

  float blo = 0.0f, bhi = 0.0f;
  TF5_UNROLL
  for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
    const device uint* tw_ptr = blk_w + (8u * tc8 + sg) * tw;
    const uint t0 = tfq5m_vw<RATE_X2>(tw_ptr, widx);
    const uint t1 = tfq5m_vw<RATE_X2>(tw_ptr, widx + 1u);
    const uint t2 = tfq5m_vw<RATE_X2>(tw_ptr, widx + 2u);
    const ulong hi = (ulong(t0) << 32) | ulong(t1);
    const ulong bits = off ? ((hi << off) | (ulong(t2) >> (32u - off))) : hi;
    half w[8];
    TF5_UNROLL
    for (uint pair = 0u; pair < 4u; ++pair) {
      const uint s_e = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
      const uint s_o = uint((bits >> (48u - pair * RATE_X2 - k_odd)) & 0xFFFFul);
      w[2u * pair] = lut2048[(s_e * 0x61C88647u) >> 21];
      w[2u * pair + 1u] = lut2048[(s_o * 0x61C88647u) >> 21];
    }
    const threadgroup float* xp = s_xrot + tc8 * 16u + 2u * t;
    const float2 x01 = *reinterpret_cast<const threadgroup float2*>(xp);
    const float2 x89 = *reinterpret_cast<const threadgroup float2*>(xp + 8u);
    blo = fma(float(w[3]), x89.y, fma(float(w[2]), x89.x, fma(float(w[1]), x01.y, fma(float(w[0]), x01.x, blo))));
    bhi = fma(float(w[7]), x89.y, fma(float(w[6]), x89.x, fma(float(w[5]), x01.y, fma(float(w[4]), x01.x, bhi))));
  }
  acc_lo = fma(blo, fsc, acc_lo);
  acc_hi = fma(bhi, fsc, acc_hi);
}

inline void tfq5m_block_dispatch(
    uint rate_x2, const device uint* row_w, uint bc, float fsc, constant half* lut2048,
    const threadgroup float* s_xrot, uint sg, uint lane,
    thread float& acc_lo, thread float& acc_hi) {
  const device uint* blk_w = row_w + ulong(bc) * (256ul * rate_x2);
  switch (rate_x2) {
    case 3u:  tfq5m_block_accum<3>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 4u:  tfq5m_block_accum<4>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 5u:  tfq5m_block_accum<5>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 6u:  tfq5m_block_accum<6>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 7u:  tfq5m_block_accum<7>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 8u:  tfq5m_block_accum<8>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 9u:  tfq5m_block_accum<9>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 10u: tfq5m_block_accum<10>(blk_w, fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    default: break;
  }
}

inline float tfq5m_activate(float g, float u, uint mode, float p0, float p1) {
  if (mode == 2u) {
    const float raw = float(bfloat(g));
    const float up = float(bfloat(u));
    const float gc = p0 * metal::precise::tanh(metal::precise::divide(raw, p0));
    const float uc = p1 * metal::precise::tanh(metal::precise::divide(up, p1));
    const float sig = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-raw));
    return (gc * sig) * uc;
  }
  float gv = g, uv = u;
  if (mode == 0u && p0 > 0.0f) {
    gv = min(gv, p0);
    uv = clamp(uv, -p0, p0);
  }
  return metal::precise::divide(gv, 1.0f + metal::precise::exp(-gv)) * uv;
}

// Fused MoE gate+up (independent gate_rate_x2, up_rate_x2) -> inv-FWHT -> sv -> SwiGLU -> act_out.
kernel void tf_tfq5_moe_gu_swiglu(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device half* su_sv [[buffer(2)]], const device TfTfq5ExpertMeta* metas [[buffer(3)]],
    constant half* lut2048 [[buffer(4)]], const device uchar* X [[buffer(5)]],
    const device int* picks [[buffer(6)]], device uchar* act_out [[buffer(7)]],
    constant TfTfq5MoeParams& p [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint br = tg.x, slot_flat = tg.y;
  const uint row = slot_flat / p.top_k, s = slot_flat - row * p.top_k;
  const int eid = picks[ulong(row) * p.pick_stride + s];
  if (eid < 0 || uint(eid) >= p.experts) return;

  const TfTfq5ExpertMeta em = metas[eid];
  const uint nbc = p.dims >> 7;
  const uint in_f32 = p.flags & 1u, act_f32 = (p.flags >> 2) & 1u;
  const bool g_has_su = (em.flags & 1u) != 0u, g_has_sv = (em.flags & 2u) != 0u;
  const bool u_has_su = (em.flags & 4u) != 0u, u_has_sv = (em.flags & 8u) != 0u;
  const bool same_su = (!g_has_su && !u_has_su) || (g_has_su && u_has_su && em.gate_su_off == em.up_su_off);

  threadgroup float s_xg[128], s_xu[128], s_yg[128], s_yu[128];
  const device uint* g_row_w = words + em.gate_word_off + ulong(br) * nbc * (256ul * em.gate_rate_x2);
  const device uint* u_row_w = words + em.up_word_off + ulong(br) * nbc * (256ul * em.up_rate_x2);
  const device half* g_row_sc = scales + em.gate_sc_off + ulong(br) * nbc;
  const device half* u_row_sc = scales + em.up_sc_off + ulong(br) * nbc;

  float glo = 0.0f, ghi = 0.0f, ulo = 0.0f, uhi = 0.0f;
  for (uint bc = 0u; bc < nbc; ++bc) {
    if (sg == 0u) {
      const uint col = bc * 128u + lane * 4u;
      float4 vx = tfq5m_load4(X, ulong(row) * p.x_stride + col, in_f32);
      vx = tfq5m_mul_su(vx, su_sv, em.gate_su_off, col, g_has_su);
      tfq5m_fwht128_simd4(vx, lane);
      *reinterpret_cast<threadgroup float4*>(s_xg + lane * 4u) = vx;
    } else if (!same_su && sg == 1u) {
      const uint col = bc * 128u + lane * 4u;
      float4 vx = tfq5m_load4(X, ulong(row) * p.x_stride + col, in_f32);
      vx = tfq5m_mul_su(vx, su_sv, em.up_su_off, col, u_has_su);
      tfq5m_fwht128_simd4(vx, lane);
      *reinterpret_cast<threadgroup float4*>(s_xu + lane * 4u) = vx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq5m_block_dispatch(em.gate_rate_x2, g_row_w, bc, float(g_row_sc[bc]), lut2048, s_xg, sg, lane, glo, ghi);
    const threadgroup float* xu_ptr = same_su ? s_xg : s_xu;
    tfq5m_block_dispatch(em.up_rate_x2, u_row_w, bc, float(u_row_sc[bc]), lut2048, xu_ptr, sg, lane, ulo, uhi);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  glo += simd_shuffle_xor(glo, ushort(1)); glo += simd_shuffle_xor(glo, ushort(2));
  ghi += simd_shuffle_xor(ghi, ushort(1)); ghi += simd_shuffle_xor(ghi, ushort(2));
  ulo += simd_shuffle_xor(ulo, ushort(1)); ulo += simd_shuffle_xor(ulo, ushort(2));
  uhi += simd_shuffle_xor(uhi, ushort(1)); uhi += simd_shuffle_xor(uhi, ushort(2));

  const uint g = lane >> 2, t = lane & 3u;
  if (t == 0u) {
    s_yg[sg * 16u + g] = glo; s_yg[sg * 16u + g + 8u] = ghi;
    s_yu[sg * 16u + g] = ulo; s_yu[sg * 16u + g + 8u] = uhi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float4 vg = *reinterpret_cast<const threadgroup float4*>(s_yg + lane * 4u);
    float4 vu = *reinterpret_cast<const threadgroup float4*>(s_yu + lane * 4u);
    tfq5m_fwht128_simd4(vg, lane);
    tfq5m_fwht128_simd4(vu, lane);
    const uint col = br * 128u + lane * 4u;
    vg = tfq5m_mul_su(vg, su_sv, em.gate_sv_off, col, g_has_sv);
    vu = tfq5m_mul_su(vu, su_sv, em.up_sv_off, col, u_has_sv);
    float4 va = float4(
        tfq5m_activate(vg.x, vu.x, p.act_mode, p.param0, p.param1),
        tfq5m_activate(vg.y, vu.y, p.act_mode, p.param0, p.param1),
        tfq5m_activate(vg.z, vu.z, p.act_mode, p.param0, p.param1),
        tfq5m_activate(vg.w, vu.w, p.act_mode, p.param0, p.param1));
    tfq5m_store4(act_out, ulong(slot_flat) * p.inter + col, va, act_f32);
  }
}

// Fused MoE down (independent down_rate_x2) -> inv-FWHT -> sv -> ey[row, slot, dims].
kernel void tf_tfq5_moe_down(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device half* su_sv [[buffer(2)]], const device TfTfq5ExpertMeta* metas [[buffer(3)]],
    constant half* lut2048 [[buffer(4)]], const device uchar* act_in [[buffer(5)]],
    const device int* picks [[buffer(6)]], device uchar* ey [[buffer(7)]],
    constant TfTfq5MoeParams& p [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint br = tg.x, slot_flat = tg.y;
  const uint row = slot_flat / p.top_k, s = slot_flat - row * p.top_k;
  const int eid = picks[ulong(row) * p.pick_stride + s];
  if (eid < 0 || uint(eid) >= p.experts) {
    if (sg == 0u) {
      const uint out_f32 = (p.flags >> 1) & 1u;
      const uint col = br * 128u + lane * 4u;
      tfq5m_store4(ey, (ulong(row) * p.out_slot_stride + s) * p.dims + col, float4(0.0f), out_f32);
    }
    return;
  }

  const TfTfq5ExpertMeta em = metas[eid];
  const uint nbc = p.inter >> 7;
  const uint out_f32 = (p.flags >> 1) & 1u, act_f32 = (p.flags >> 2) & 1u;
  const bool d_has_su = (em.flags & 16u) != 0u, d_has_sv = (em.flags & 32u) != 0u;

  threadgroup float s_xrot[128], s_yrot[128];
  const device uint* d_row_w = words + em.down_word_off + ulong(br) * nbc * (256ul * em.down_rate_x2);
  const device half* d_row_sc = scales + em.down_sc_off + ulong(br) * nbc;

  float acc_lo = 0.0f, acc_hi = 0.0f;
  for (uint bc = 0u; bc < nbc; ++bc) {
    if (sg == 0u) {
      const uint col = bc * 128u + lane * 4u;
      float4 vx = tfq5m_load4(act_in, ulong(slot_flat) * p.inter + col, act_f32);
      vx = tfq5m_mul_su(vx, su_sv, em.down_su_off, col, d_has_su);
      tfq5m_fwht128_simd4(vx, lane);
      *reinterpret_cast<threadgroup float4*>(s_xrot + lane * 4u) = vx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tfq5m_block_dispatch(em.down_rate_x2, d_row_w, bc, float(d_row_sc[bc]), lut2048, s_xrot, sg, lane, acc_lo, acc_hi);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  acc_lo += simd_shuffle_xor(acc_lo, ushort(1)); acc_lo += simd_shuffle_xor(acc_lo, ushort(2));
  acc_hi += simd_shuffle_xor(acc_hi, ushort(1)); acc_hi += simd_shuffle_xor(acc_hi, ushort(2));

  const uint g = lane >> 2, t = lane & 3u;
  if (t == 0u) {
    s_yrot[sg * 16u + g] = acc_lo;
    s_yrot[sg * 16u + g + 8u] = acc_hi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float4 vy = *reinterpret_cast<const threadgroup float4*>(s_yrot + lane * 4u);
    tfq5m_fwht128_simd4(vy, lane);
    const uint col = br * 128u + lane * 4u;
    vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, d_has_sv);
    tfq5m_store4(ey, (ulong(row) * p.out_slot_stride + s) * p.dims + col, vy, out_f32);
  }
}

// Remaps global routed expert ids into [0, count) for EP-in-TP ranks, setting non-owned ids to -1.
kernel void tf_tfq5_moe_own_picks(
    const device int* picks_in [[buffer(0)]], device int* picks_out [[buffer(1)]],
    constant uint4& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.x) return;
  const int id = picks_in[i];
  picks_out[i] = (id >= int(p.y) && id < int(p.y + p.z)) ? (id - int(p.y)) : -1;
}
