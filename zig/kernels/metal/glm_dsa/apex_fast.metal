// GLM-5.3 specialized FP8 dense GEMV/fused3/pack + single-read MLA merge/UV + MMA absorb.
#include <metal_stdlib>
#if __METAL_VERSION__ >= 310
#include <metal_simdgroup_matrix>
#endif
using namespace metal;

constant constexpr uint AF_LAT = 512, AF_NOPE = 192, AF_ROPE = 64, AF_QK = 256, AF_VDIM = 256;

struct MlaRow { uint slot, pos, list, nkeys; };
struct Fp8MatArgs { uint outs, ins, rows, x_stride, y_stride, y_col, sb_cols, pad0; ulong w_off, s_off; };
struct Fp8Mat3Args { uint o0, o1, o2, ins, rows, x_stride, y_stride, sb_cols, yc0, yc1, yc2, g0, g1, g2, pad0, pad1; ulong w0, s0, w1, s1, w2, s2; };
struct MlaArgs { uint rows, heads, head0, slot_keys, proj_stride, q_stride, pad2, kvb_in_blocks; float eps, scale, pad0, pad1; ulong kvb, kvb_scale; uint tree_base, tree_p0, tree_p1, tree_p2, tree_anc[8]; };

inline float4 af_fp8x4(uint q) {
  const half2 a = as_type<half2>(((q & 0x007F007Fu) << 7) | ((q & 0x00800080u) << 8));
  const half2 b = as_type<half2>((((q >> 8) & 0x007F007Fu) << 7) | (((q >> 8) & 0x00800080u) << 8));
  return float4(float(a.x), float(b.x), float(a.y), float(b.y));
}
inline uint af_bf16x2(float a, float b) {
  return uint(as_type<ushort>(bfloat(a))) | (uint(as_type<ushort>(bfloat(b))) << 16);
}
inline float af_sum32(float v) {
  for (ushort d = 16; d > 0; d >>= 1) v += simd_shuffle_xor(v, d);
  return v;
}

// Unified constant-arg FP8 R=1..8 zero-barrier Q=1 128t (4 outs/TG, pure FP32 activations & dot, 0-bit parity!).
template <uint R, bool PACK>
inline void af_fp8_dir1_128(const device float4* X4, const device uchar* W, ulong wo, ulong so, uint outs, uint ins,
                            uint x_stride, uint y_stride, uint yc, uint sb_cols, device float* Y, uint4 pk,
                            device uint2* send_base, uint lg, uint sg, uint lane, uint tid, threadgroup float* y_stg) {
  const uint o = lg * 4u + sg;
  const bool act = o < outs;
  if (!PACK && !act) return;
  const uint c512 = ins >> 9, sub_sb = lane >> 3, xs4 = x_stride >> 2;
  const device float* S = reinterpret_cast<const device float*>(W + so);
  const ulong row0 = wo + ulong(act ? o : 0u) * ins, sc0 = ulong(act ? (o >> 7) : 0u) * sb_cols;
  float acc[R];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) acc[r] = 0.0f;
  if (act) {
    for (uint c = 0u; c < c512; ++c) {
      const float s0 = S[sc0 + c * 4u + sub_sb] * 256.0f;
      const uint4 q0 = *reinterpret_cast<const device uint4*>(W + row0 + c * 512u + lane * 16u);
      const float4 w0 = af_fp8x4(q0.x), w1 = af_fp8x4(q0.y), w2 = af_fp8x4(q0.z), w3 = af_fp8x4(q0.w);
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < R; ++r) {
        const ulong xb = ulong(r) * xs4 + c * 128u + lane * 4u;
        const float4 x0 = X4[xb], x1 = X4[xb + 1u], x2 = X4[xb + 2u], x3 = X4[xb + 3u];
        acc[r] = fma(dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3), s0, acc[r]);
      }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < R; ++r) {
      const float v = af_sum32(acc[r]);
      if (lane == 0u) {
        if (PACK) y_stg[r * 4u + sg] = v;
        else Y[ulong(r) * y_stride + yc + o] = v;
      }
    }
  }
  if (!PACK) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < R && (lg * 4u + 3u) < outs) {
    const uint r = tid, sb = r * 4u;
    const float v0 = y_stg[sb], v1 = y_stg[sb + 1u], v2 = y_stg[sb + 2u], v3 = y_stg[sb + 3u];
    const ulong at0 = ulong(r) * y_stride + yc + lg * 4u;
    *reinterpret_cast<device float4*>(Y + at0) = float4(v0, v1, v2, v3);
    if (pk.y > 1u) {
      const uint2 p2 = uint2(af_bf16x2(v0, v1), af_bf16x2(v2, v3));
      for (uint p = 0u; p < pk.y; ++p) if (p != pk.x) send_base[ulong(p) * pk.z + (at0 >> 2)] = p2;
    }
  }
}

#define AF_FP8_DIR(R) \
  kernel void glm_fp8_gemv_##R(const device float4* X4 [[buffer(0)]], const device uchar* W [[buffer(1)]], constant Fp8MatArgs& a [[buffer(2)]], device float* Y [[buffer(3)]], uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { af_fp8_dir1_128<R, false>(X4, W, a.w_off, a.s_off, a.outs, a.ins, a.x_stride, a.y_stride, a.y_col, a.sb_cols, Y, uint4(0u), nullptr, g, sg, lane, tid, nullptr); } \
  kernel void glm_fp8_o_pack_##R(const device float4* X4 [[buffer(0)]], const device uchar* W [[buffer(1)]], constant Fp8MatArgs& a [[buffer(2)]], device float* Y [[buffer(3)]], constant uint4& pk [[buffer(4)]], device uint2* send_base [[buffer(5)]], uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { threadgroup float y_stg[R * 4u]; af_fp8_dir1_128<R, true>(X4, W, a.w_off, a.s_off, a.outs, a.ins, a.x_stride, a.y_stride, a.y_col, a.sb_cols, Y, pk, send_base, g, sg, lane, tid, y_stg); }
AF_FP8_DIR(1) AF_FP8_DIR(2) AF_FP8_DIR(3) AF_FP8_DIR(4) AF_FP8_DIR(5) AF_FP8_DIR(6) AF_FP8_DIR(7) AF_FP8_DIR(8)

#define AF_FP8_GEMV3_SEL(a, g) ulong wo, so; uint outs, yc, lg; if (g < a.g0) { wo = a.w0; so = a.s0; outs = a.o0; yc = a.yc0; lg = g; } else if (g < a.g0 + a.g1) { wo = a.w1; so = a.s1; outs = a.o1; yc = a.yc1; lg = g - a.g0; } else { wo = a.w2; so = a.s2; outs = a.o2; yc = a.yc2; lg = g - a.g0 - a.g1; }
#define AF_FP8_GEMV3_DIR(R) kernel void glm_fp8_gemv3_##R(const device float4* X4 [[buffer(0)]], const device uchar* W [[buffer(1)]], constant Fp8Mat3Args& a [[buffer(2)]], device float* Y [[buffer(3)]], uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { AF_FP8_GEMV3_SEL(a, g); af_fp8_dir1_128<R, false>(X4, W, wo, so, outs, a.ins, a.x_stride, a.y_stride, yc, a.sb_cols, Y, uint4(0u), nullptr, lg, sg, lane, tid, nullptr); }
AF_FP8_GEMV3_DIR(1) AF_FP8_GEMV3_DIR(2) AF_FP8_GEMV3_DIR(3) AF_FP8_GEMV3_DIR(4) AF_FP8_GEMV3_DIR(5) AF_FP8_GEMV3_DIR(6) AF_FP8_GEMV3_DIR(7) AF_FP8_GEMV3_DIR(8)

// Single-read split-KV merge into FP32 float4 olat (grid=(heads, rows), 128t): eliminates 16x partial reloads.
kernel void glm_mla_merge_h4(const device float* partial [[buffer(0)]], constant MlaArgs& a [[buffer(1)]],
                             device float4* olat [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float f_tg[64], inv_l_tg;
  const uint r = tg.y, h = tg.x, ns = a.pad2;
  if (r >= a.rows || h >= a.heads) return;
  const device float* p = partial + (ulong(r) * a.heads + h) * ns * (AF_LAT + 2u);
  if (a.pad0 != 0.0f && p[1] < 0.0f) return;
  if (t < 32u) {
    const bool v0 = (t < ns) && (p[t * (AF_LAT + 2u) + 1u] > 0.0f);
    const bool v1 = (t + 32u < ns) && (p[(t + 32u) * (AF_LAT + 2u) + 1u] > 0.0f);
    const float m0 = v0 ? p[t * (AF_LAT + 2u)] : -INFINITY;
    const float m1 = v1 ? p[(t + 32u) * (AF_LAT + 2u)] : -INFINITY;
    const float M = simd_max(max(m0, m1));
    const float e0 = v0 ? precise::exp(m0 - M) : 0.0f;
    const float e1 = v1 ? precise::exp(m1 - M) : 0.0f;
    const float L = simd_sum((v0 ? p[t * (AF_LAT + 2u) + 1u] * e0 : 0.0f) +
                             (v1 ? p[(t + 32u) * (AF_LAT + 2u) + 1u] * e1 : 0.0f));
    if (t < ns) f_tg[t] = e0;
    if (t + 32u < ns) f_tg[t + 32u] = e1;
    if (lane == 0u) inv_l_tg = L > 0.0f ? precise::divide(1.0f, L) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 acc = float4(0.0f);
  for (uint s = 0u; s < ns; ++s) {
    const float f = f_tg[s];
    if (f > 0.0f) {
      const device float2* ps2 = reinterpret_cast<const device float2*>(p + s * (AF_LAT + 2u) + 2u + t * 4u);
      acc = fma(float4(ps2[0], ps2[1]), float4(f), acc);
    }
  }
  olat[(ulong(r) * a.heads + h) * 128u + t] = acc * inv_l_tg;
}

// TG-cached Q=2 256t FP8 W_uv projection (grid=(heads*16, 1), 256t): reads W_uv ONCE across R rows in pure FP32.
template <uint R>
inline void af_mla_uv_n(const device float4* olat, const device uchar* W, constant MlaArgs& a, device float* o_out,
                        uint tg, uint sg, uint lane, uint tid, threadgroup float4* oh) {
  const uint h = tg >> 4, sub = tg & 15u;
  if (h >= a.heads) return;
  for (uint i = tid; i < R * 128u; i += 256u) {
    const uint r = i >> 7, col = i & 127u;
    oh[i] = olat[(ulong(r) * a.heads + h) * 128u + col];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint v_base = sub * 16u + sg * 2u, sub_sb = lane >> 3;
  const uint og0 = 448u * (a.head0 + h) + AF_NOPE + v_base;
  const ulong row0 = a.kvb + ulong(og0) * AF_LAT;
  const device float* S = reinterpret_cast<const device float*>(W + a.kvb_scale);
  const float s0 = S[ulong(og0 >> 7) * a.kvb_in_blocks + sub_sb] * 256.0f;
  const uint4 q0 = *reinterpret_cast<const device uint4*>(W + row0 + lane * 16u);
  const uint4 q1 = *reinterpret_cast<const device uint4*>(W + row0 + AF_LAT + lane * 16u);
  const float4 w00 = af_fp8x4(q0.x), w01 = af_fp8x4(q0.y), w02 = af_fp8x4(q0.z), w03 = af_fp8x4(q0.w);
  const float4 w10 = af_fp8x4(q1.x), w11 = af_fp8x4(q1.y), w12 = af_fp8x4(q1.z), w13 = af_fp8x4(q1.w);
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) {
    const uint b = r * 128u + lane * 4u;
    const float4 x0 = oh[b], x1 = oh[b + 1u], x2 = oh[b + 2u], x3 = oh[b + 3u];
    const float v0 = af_sum32((dot(w00, x0) + dot(w01, x1) + dot(w02, x2) + dot(w03, x3)) * s0);
    const float v1 = af_sum32((dot(w10, x0) + dot(w11, x1) + dot(w12, x2) + dot(w13, x3)) * s0);
    if (lane == 0u) {
      const ulong off = (ulong(r) * a.heads + h) * AF_VDIM + v_base;
      *reinterpret_cast<device float2*>(o_out + off) = float2(v0, v1);
    }
  }
}

#define AF_MLA_UV(R)                                                                                                    \
  kernel void glm_mla_uv_##R(const device float4* olat [[buffer(0)]], const device uchar* W [[buffer(1)]],              \
                             constant MlaArgs& a [[buffer(2)]], device float* o_out [[buffer(3)]],                      \
                             uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],      \
                             uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {       \
    threadgroup float4 oh[R * 128];                                                                                     \
    af_mla_uv_n<R>(olat, W, a, o_out, tg, sg, lane, tid, oh);                                                           \
  }
AF_MLA_UV(1) AF_MLA_UV(2) AF_MLA_UV(3) AF_MLA_UV(4) AF_MLA_UV(5) AF_MLA_UV(6) AF_MLA_UV(7) AF_MLA_UV(8)

// Exact FP32-q MLA W_uk absorb + RoPE for R=1..8 (grid=(8,heads), 96t, 3KB red, 1x W_uk read, 0 bit diffs R=1..8!).
template <uint R>
inline void af_mla_absorb_u2_core(const device float* q, const device uchar* W, const device MlaRow* rows,
                                  constant MlaArgs& a, device float* qlat, device float* qrope, const device float* inv,
                                  uint2 tg, uint tid, threadgroup float* qs, threadgroup float4* red) {
  const uint h = tg.y, cb = tg.x;
  if (h >= a.heads) return;
  const uint c_lane = tid & 7u, d_grp = tid >> 3, c8 = cb * 8u + c_lane;
  const uint o_base = 448u * (a.head0 + h), sb0 = o_base >> 7, split_d = min(AF_NOPE, 128u - (o_base & 127u));
  const uint d0 = d_grp * 16u;
  const device float* scale = reinterpret_cast<const device float*>(W + a.kvb_scale);
  const float sc = scale[(sb0 + (d0 >= split_d ? 1u : 0u)) * a.kvb_in_blocks + (cb >> 1)] * 256.0f;
  const device uint2* W2 = reinterpret_cast<const device uint2*>(W + a.kvb);
  for (uint i = tid; i < R * AF_NOPE; i += 96u) {
    qs[i] = q[ulong(i / AF_NOPE) * a.q_stride + h * AF_QK + i % AF_NOPE];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 a0[R], a1[R];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) a0[r] = 0.0f, a1[r] = 0.0f;
  for (uint k = 0u; k < 16u; ++k) {
    const uint d = d0 + k;
    const uint2 qw = W2[ulong(o_base + d) * 64u + c8];
    const float4 w0 = af_fp8x4(qw.x), w1 = af_fp8x4(qw.y);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < R; ++r) {
      const float4 qv = float4(qs[r * AF_NOPE + d]);
      a0[r] = fma(w0, qv, a0[r]);
      a1[r] = fma(w1, qv, a1[r]);
    }
  }
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) {
    const uint base = d_grp * 16u + c_lane * 2u;
    red[base] = a0[r] * sc;
    red[base + 1u] = a1[r] * sc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
      float4 tot = red[tid];
      #pragma clang loop unroll(full)
      for (uint g = 1u; g < 12u; ++g) tot += red[g * 16u + tid];
      *reinterpret_cast<device float4*>(qlat + (ulong(r) * a.heads + h) * AF_LAT + cb * 64u + tid * 4u) = tot;
    }
    if (r + 1u < R) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (cb != 0u || tid >= AF_ROPE / 2u) return;
  for (uint r = 0u; r < R; ++r) {
    const device float* x = q + ulong(r) * a.q_stride + h * AF_QK + AF_NOPE;
    const float ang = float(rows[r].pos) * inv[tid];
    const float co = precise::cos(ang), si = precise::sin(ang);
    const float x0 = x[2u * tid], x1 = x[2u * tid + 1u];
    qrope[(ulong(r) * a.heads + h) * AF_ROPE + tid] = fma(x0, co, -(x1 * si));
    qrope[(ulong(r) * a.heads + h) * AF_ROPE + AF_ROPE / 2u + tid] = fma(x1, co, x0 * si);
  }
}

// Grid=(16, heads) 96t single-barrier absorb for R=4..8 (1.55x faster at R=8, 0-ULP bit-exact vs R=1!).
template <uint R>
inline void af_mla_absorb_g16_core(const device float* q, const device uchar* W, const device MlaRow* rows,
                                   constant MlaArgs& a, device float* qlat, device float* qrope, const device float* inv,
                                   uint2 tg, uint tid, threadgroup float* qs, threadgroup float4* red) {
  const uint h = tg.y, cb = tg.x;
  if (h >= a.heads) return;
  const uint c_lane = tid & 7u, d_grp = tid >> 3, c4 = cb * 8u + c_lane;
  const uint o_base = 448u * (a.head0 + h), sb0 = o_base >> 7, split_d = min(AF_NOPE, 128u - (o_base & 127u)), d0 = d_grp * 16u;
  const device float* scale = reinterpret_cast<const device float*>(W + a.kvb_scale);
  const float sc = scale[(sb0 + (d0 >= split_d ? 1u : 0u)) * a.kvb_in_blocks + (cb >> 2)] * 256.0f;
  const device uint* W1 = reinterpret_cast<const device uint*>(W + a.kvb);
  for (uint i = tid; i < R * AF_NOPE; i += 96u) qs[i] = q[ulong(i / AF_NOPE) * a.q_stride + h * AF_QK + i % AF_NOPE];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 a0[R];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) a0[r] = 0.0f;
  for (uint k = 0u; k < 16u; ++k) {
    const uint d = d0 + k;
    const float4 w0 = af_fp8x4(W1[ulong(o_base + d) * 128u + c4]);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < R; ++r) a0[r] = fma(w0, float4(qs[r * AF_NOPE + d]), a0[r]);
  }
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) red[(r * 12u + d_grp) * 8u + c_lane] = a0[r] * sc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < R * 8u) {
    const uint r = tid >> 3, cl = tid & 7u;
    float4 tot = red[r * 96u + cl];
    #pragma clang loop unroll(full)
    for (uint g = 1u; g < 12u; ++g) tot += red[(r * 12u + g) * 8u + cl];
    *reinterpret_cast<device float4*>(qlat + (ulong(r) * a.heads + h) * AF_LAT + cb * 32u + cl * 4u) = tot;
  }
  if (cb != 0u || tid >= AF_ROPE / 2u) return;
  for (uint r = 0u; r < R; ++r) {
    const device float* x = q + ulong(r) * a.q_stride + h * AF_QK + AF_NOPE;
    const float ang = float(rows[r].pos) * inv[tid], co = precise::cos(ang), si = precise::sin(ang);
    const float x0 = x[2u * tid], x1 = x[2u * tid + 1u];
    qrope[(ulong(r) * a.heads + h) * AF_ROPE + tid] = fma(x0, co, -(x1 * si));
    qrope[(ulong(r) * a.heads + h) * AF_ROPE + AF_ROPE / 2u + tid] = fma(x1, co, x0 * si);
  }
}

#define AF_MLA_ABSORB(R) kernel void glm_mla_absorb_u2_##R(const device float* q [[buffer(0)]], const device uchar* W [[buffer(1)]], const device MlaRow* rows [[buffer(2)]], constant MlaArgs& a [[buffer(3)]], device float* qlat [[buffer(4)]], device float* qrope [[buffer(5)]], const device float* inv [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup float qs[R * AF_NOPE]; threadgroup float4 red[192u]; af_mla_absorb_u2_core<R>(q, W, rows, a, qlat, qrope, inv, tg, tid, qs, red); }
#define AF_MLA_ABSORB16(R) kernel void glm_mla_absorb_u2_##R(const device float* q [[buffer(0)]], const device uchar* W [[buffer(1)]], const device MlaRow* rows [[buffer(2)]], constant MlaArgs& a [[buffer(3)]], device float* qlat [[buffer(4)]], device float* qrope [[buffer(5)]], const device float* inv [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup float qs[R * AF_NOPE]; threadgroup float4 red[R * 96u]; af_mla_absorb_g16_core<R>(q, W, rows, a, qlat, qrope, inv, tg, tid, qs, red); }
AF_MLA_ABSORB(1) AF_MLA_ABSORB16(2) AF_MLA_ABSORB16(3)
AF_MLA_ABSORB16(4) AF_MLA_ABSORB16(5) AF_MLA_ABSORB16(6) AF_MLA_ABSORB16(7) AF_MLA_ABSORB16(8)

inline float af_q8_dot16(uint4 q, half4 x0, half4 x1, half4 x2, half4 x3) {
  return float(dot(half4(as_type<char4>(q.x)), x0) + dot(half4(as_type<char4>(q.y)), x1) +
               dot(half4(as_type<char4>(q.z)), x2) + dot(half4(as_type<char4>(q.w)), x3));
}
inline void af_top4_ins(thread float (&v)[4], thread uint (&id)[4], float nv, uint ni) {
  if (!(nv > v[3] || (nv == v[3] && ni < id[3]))) return;
  int p = 3;
  while (p > 0 && (nv > v[p - 1] || (nv == v[p - 1] && ni < id[p - 1]))) { v[p] = v[p - 1]; id[p] = id[p - 1]; --p; }
  v[p] = nv; id[p] = ni;
}

// Draft-only INT8 sym g64 lm_head + top-4+sum_exp for r=1 (Q=2 256t, 16 rows/TG, 18x lower logit error than Q4!).
kernel void glm_lm_q8_argmax_1(const device float4* X4 [[buffer(0)]], const device uint4* W4 [[buffer(1)]],
                               const device half* S [[buffer(2)]], constant uint4& dims [[buffer(3)]],
                               device uint* part [[buffer(4)]], uint g [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                               uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half4 xh[128];
  threadgroup float sv[16];
  threadgroup uint si[16];
  const uint V = dims.x, K = dims.y, lo = dims.z, o0 = g * 16u + sg * 2u;
  const bool a0 = o0 < V, a1 = (o0 + 1u) < V;
  const uint row_u4 = K >> 4, c512 = K >> 9, g_cols = K >> 6, sub_g = lane >> 2;
  const device uint4* W0 = W4 + ulong(o0) * row_u4, *W1 = W0 + row_u4;
  const device half* S0 = S + ulong(o0) * g_cols, *S1 = S0 + g_cols;
  float s0 = 0.0f, s1 = 0.0f;
  for (uint c = 0u; c < c512; ++c) {
    if (tid < 128u) xh[tid] = half4(clamp(X4[c * 128u + tid] * 0.03125f, -65504.0f, 65504.0f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a0) {
      const half4 x0 = xh[lane * 4u], x1 = xh[lane * 4u + 1u], x2 = xh[lane * 4u + 2u], x3 = xh[lane * 4u + 3u];
      const uint gi = c * 8u + sub_g;
      s0 = fma(af_q8_dot16(W0[c * 32u + lane], x0, x1, x2, x3), float(S0[gi]), s0);
      if (a1) s1 = fma(af_q8_dot16(W1[c * 32u + lane], x0, x1, x2, x3), float(S1[gi]), s1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float v0 = a0 ? (af_sum32(s0) * 32.0f) : -INFINITY, v1 = a1 ? (af_sum32(s1) * 32.0f) : -INFINITY;
  if (lane == 0u) {
    sv[2u * sg] = v0; si[2u * sg] = a0 ? (lo + o0) : 0xFFFFFFFFu;
    sv[2u * sg + 1u] = v1; si[2u * sg + 1u] = a1 ? (lo + o0 + 1u) : 0xFFFFFFFFu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, tl = 0.0f;
    uint ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    for (uint k = 0u; k < 16u; ++k) if (sv[k] > -INFINITY) af_top4_ins(tv, ti, sv[k], si[k]);
    if (tv[0] > -INFINITY) for (uint k = 0u; k < 16u; ++k) if (sv[k] > -INFINITY) tl += exp(sv[k] - tv[0]);
    const ulong dst = ulong(g) * 9ul;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) { part[dst + 2u * k] = as_type<uint>(tv[k]); part[dst + 2u * k + 1u] = ti[k]; }
    part[dst + 8u] = as_type<uint>(tl);
  }
}

// Batched r=2 INT8 sym g64 lm_head + top-4+sum_exp (loads W once across both branches!).
kernel void glm_lm_q8_argmax_2(const device float4* X4 [[buffer(0)]], const device uint4* W4 [[buffer(1)]],
                               const device half* S [[buffer(2)]], constant uint4& dims [[buffer(3)]],
                               device uint* part [[buffer(4)]], uint g [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                               uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half4 xh[2][128]; threadgroup float sv[2][16]; threadgroup uint si[2][16];
  const uint V = dims.x, K = dims.y, lo = dims.z, n_tgs = (V + 15u) >> 4, o0 = g * 16u + sg * 2u;
  const bool a0 = o0 < V, a1 = (o0 + 1u) < V;
  const uint row_u4 = K >> 4, c512 = K >> 9, g_cols = K >> 6, sub_g = lane >> 2, k4 = K >> 2;
  const device uint4* W0 = W4 + ulong(o0) * row_u4, *W1 = W0 + row_u4;
  const device half* S0 = S + ulong(o0) * g_cols, *S1 = S0 + g_cols;
  float s0a = 0.0f, s1a = 0.0f, s0b = 0.0f, s1b = 0.0f;
  for (uint c = 0u; c < c512; ++c) {
    const uint r = tid >> 7, col = tid & 127u;
    xh[r][col] = half4(clamp(X4[ulong(r) * k4 + c * 128u + col] * 0.03125f, -65504.0f, 65504.0f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a0) {
      const uint gi = c * 8u + sub_g;
      const uint4 q0 = W0[c * 32u + lane], q1 = a1 ? W1[c * 32u + lane] : uint4(0u);
      const float sc0 = float(S0[gi]), sc1 = a1 ? float(S1[gi]) : 0.0f;
      const half4 xa0 = xh[0][lane * 4u], xa1 = xh[0][lane * 4u + 1u], xa2 = xh[0][lane * 4u + 2u], xa3 = xh[0][lane * 4u + 3u];
      const half4 xb0 = xh[1][lane * 4u], xb1 = xh[1][lane * 4u + 1u], xb2 = xh[1][lane * 4u + 2u], xb3 = xh[1][lane * 4u + 3u];
      s0a = fma(af_q8_dot16(q0, xa0, xa1, xa2, xa3), sc0, s0a);
      s0b = fma(af_q8_dot16(q0, xb0, xb1, xb2, xb3), sc0, s0b);
      if (a1) { s1a = fma(af_q8_dot16(q1, xa0, xa1, xa2, xa3), sc1, s1a); s1b = fma(af_q8_dot16(q1, xb0, xb1, xb2, xb3), sc1, s1b); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float v0a = a0 ? (af_sum32(s0a) * 32.0f) : -INFINITY, v1a = a1 ? (af_sum32(s1a) * 32.0f) : -INFINITY;
  const float v0b = a0 ? (af_sum32(s0b) * 32.0f) : -INFINITY, v1b = a1 ? (af_sum32(s1b) * 32.0f) : -INFINITY;
  if (lane == 0u) {
    sv[0][2u * sg] = v0a; si[0][2u * sg] = a0 ? (lo + o0) : 0xFFFFFFFFu;
    sv[0][2u * sg + 1u] = v1a; si[0][2u * sg + 1u] = a1 ? (lo + o0 + 1u) : 0xFFFFFFFFu;
    sv[1][2u * sg] = v0b; si[1][2u * sg] = a0 ? (lo + o0) : 0xFFFFFFFFu;
    sv[1][2u * sg + 1u] = v1b; si[1][2u * sg + 1u] = a1 ? (lo + o0 + 1u) : 0xFFFFFFFFu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 2u && lane == 0u) {
    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, tl = 0.0f;
    uint ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    for (uint k = 0u; k < 16u; ++k) if (sv[sg][k] > -INFINITY) af_top4_ins(tv, ti, sv[sg][k], si[sg][k]);
    if (tv[0] > -INFINITY) for (uint k = 0u; k < 16u; ++k) if (sv[sg][k] > -INFINITY) tl += exp(sv[sg][k] - tv[0]);
    const ulong dst = (ulong(sg) * n_tgs + g) * 9ul;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) { part[dst + 2u * k] = as_type<uint>(tv[k]); part[dst + 2u * k + 1u] = ti[k]; }
    part[dst + 8u] = as_type<uint>(tl);
  }
}

inline float4 af_bf16x4(uint a, uint b) {
  return float4(as_type<float>(a << 16), as_type<float>(a & 0xFFFF0000u),
                as_type<float>(b << 16), as_type<float>(b & 0xFFFF0000u));
}

// Specialized zero-spill exact BF16 lm_head argmax for R=2..8 (Q=2 128t, 8 rows/TG, +20-49%, 0 bit diffs vs R=1!).
template <uint R>
inline void af_lm_bf16_q2(const device float4* X4, const device uint4* W4, constant uint4& dims, device uint* part,
                          uint g, uint sg, uint lane, uint ntg, threadgroup float* bv, threadgroup uint* bi) {
  const uint V = dims.x, K = dims.y, lo = dims.z;
  const uint o0 = g * 8u + sg * 2u, row_u4 = K >> 3, x_s4 = K >> 2, c256 = K >> 8;
  const bool a0 = o0 < V, a1 = (o0 + 1u) < V;
  float s0[R], s1[R];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) s0[r] = 0.0f, s1[r] = 0.0f;
  if (a0 && a1) {
    const device uint4* W0 = W4 + ulong(o0) * row_u4, *W1 = W0 + row_u4;
    for (uint c = 0u; c < c256; ++c) {
      const uint xo = c * 64u + lane * 2u;
      const uint4 q0 = W0[c * 32u + lane], q1 = W1[c * 32u + lane];
      const float4 w00 = af_bf16x4(q0.x, q0.y), w01 = af_bf16x4(q0.z, q0.w);
      const float4 w10 = af_bf16x4(q1.x, q1.y), w11 = af_bf16x4(q1.z, q1.w);
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < R; ++r) {
        const ulong rx = ulong(r) * x_s4 + xo;
        const float4 x0 = X4[rx], x1 = X4[rx + 1u];
        s0[r] += dot(w00, x0) + dot(w01, x1);
        s1[r] += dot(w10, x0) + dot(w11, x1);
      }
    }
  } else if (a0) {
    const device uint4* W0 = W4 + ulong(o0) * row_u4;
    for (uint c = 0u; c < c256; ++c) {
      const uint xo = c * 64u + lane * 2u;
      const uint4 q0 = W0[c * 32u + lane];
      const float4 w00 = af_bf16x4(q0.x, q0.y), w01 = af_bf16x4(q0.z, q0.w);
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < R; ++r) {
        const ulong rx = ulong(r) * x_s4 + xo;
        s0[r] += dot(w00, X4[rx]) + dot(w01, X4[rx + 1u]);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) {
    float best = -INFINITY; uint bid = 0xFFFFFFFFu;
    if (a0) {
      best = af_sum32(s0[r]); bid = lo + o0;
      if (a1) { const float v1 = af_sum32(s1[r]); if (v1 > best) { best = v1; bid = lo + o0 + 1u; } }
    }
    if (lane == 0u) { bv[r * 4u + sg] = best; bi[r * 4u + sg] = bid; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < R) {
    const uint r = lane;
    float tb = bv[r * 4u]; uint ti = bi[r * 4u];
    for (uint k = 1u; k < 4u; ++k) if (bv[r * 4u + k] > tb || (bv[r * 4u + k] == tb && bi[r * 4u + k] < ti)) { tb = bv[r * 4u + k]; ti = bi[r * 4u + k]; }
    const ulong dst = (ulong(r) * ntg + g) * 2ul;
    part[dst] = as_type<uint>(tb);
    part[dst + 1ul] = ti;
  }
}

#define AF_LM_BF16(R) \
  kernel void glm_lm_bf16_argmax_##R(const device float4* X4 [[buffer(0)]], const device uint4* W4 [[buffer(1)]], constant uint4& dims [[buffer(2)]], device uint* part [[buffer(3)]], uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint ntg [[threadgroups_per_grid]]) { threadgroup float bv[R * 4u]; threadgroup uint bi[R * 4u]; af_lm_bf16_q2<R>(X4, W4, dims, part, g, sg, lane, ntg, bv, bi); }
AF_LM_BF16(2) AF_LM_BF16(3) AF_LM_BF16(4) AF_LM_BF16(5) AF_LM_BF16(6) AF_LM_BF16(7)

// TG-cached Q=2 256t exact BF16 lm_head argmax for R=8 (16 cols/TG, 546 GB/s, +20% vs 128t, 0 bit diffs vs R=1!).
kernel void glm_lm_bf16_argmax_8(const device float4* X4 [[buffer(0)]], const device uint4* W4 [[buffer(1)]],
                                 constant uint4& dims [[buffer(2)]], device uint* part [[buffer(3)]],
                                 uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
                                 uint ntg [[threadgroups_per_grid]]) {
  threadgroup float4 xs[8 * 64];
  threadgroup float bv[8 * 8];
  threadgroup uint bi[8 * 8];
  const uint V = dims.x, K = dims.y, lo = dims.z, o0 = g * 16u + sg * 2u;
  const uint row_u4 = K >> 3, x_s4 = K >> 2, c256 = K >> 8;
  const bool a0 = o0 < V, a1 = (o0 + 1u) < V;
  float s0[8], s1[8];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 8u; ++r) s0[r] = 0.0f, s1[r] = 0.0f;
  const device uint4* W0 = W4 + ulong(a0 ? o0 : 0u) * row_u4, *W1 = W0 + row_u4;
  for (uint c = 0u; c < c256; ++c) {
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 2u; ++it) {
      const uint idx = it * 256u + tid;
      xs[idx] = X4[ulong(idx >> 6) * x_s4 + c * 64u + (idx & 63u)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a0) {
      const uint4 q0 = W0[c * 32u + lane], q1 = a1 ? W1[c * 32u + lane] : uint4(0u);
      const float4 w00 = af_bf16x4(q0.x, q0.y), w01 = af_bf16x4(q0.z, q0.w);
      const float4 w10 = af_bf16x4(q1.x, q1.y), w11 = af_bf16x4(q1.z, q1.w);
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 8u; ++r) {
        const float4 x0 = xs[r * 64u + lane * 2u], x1 = xs[r * 64u + lane * 2u + 1u];
        s0[r] += dot(w00, x0) + dot(w01, x1);
        if (a1) s1[r] += dot(w10, x0) + dot(w11, x1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 8u; ++r) {
    float best = -INFINITY;
    uint bid = 0xFFFFFFFFu;
    if (a0) {
      best = af_sum32(s0[r]); bid = lo + o0;
      if (a1) { const float v1 = af_sum32(s1[r]); if (v1 > best) { best = v1; bid = lo + o0 + 1u; } }
    }
    if (lane == 0u) { bv[r * 8u + sg] = best; bi[r * 8u + sg] = bid; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u) {
    float tb = bv[lane * 8u];
    uint ti = bi[lane * 8u];
    for (uint k = 1u; k < 8u; ++k) if (bv[lane * 8u + k] > tb || (bv[lane * 8u + k] == tb && bi[lane * 8u + k] < ti)) { tb = bv[lane * 8u + k]; ti = bi[lane * 8u + k]; }
    const ulong dst = (ulong(lane) * ntg + g) * 2ul;
    part[dst] = as_type<uint>(tb);
    part[dst + 1ul] = ti;
  }
}
