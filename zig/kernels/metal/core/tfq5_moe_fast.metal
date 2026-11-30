// TensorFold TFQ5 zero-barrier Metal MoE kernels: half pre-FWHT + R=1/2/4/8 decode + 4-bucket Metal 4 prefill.
#include "../nax.h"
using namespace metal;

struct TfTfq5ExpertMeta {
  ulong gate_word_off, up_word_off, down_word_off;
  uint gate_sc_off, up_sc_off, down_sc_off;
  uint gate_su_off, gate_sv_off, up_su_off, up_sv_off, down_su_off, down_sv_off;
  uint gate_rate_x2, up_rate_x2, down_rate_x2, flags;
  uint pad0;
};

struct TfTfq5Tile {
  uint eid;
  uint count;
  uint rows[8];
  uint slots[8];
};

struct TfTfq5FastParams {
  uint rows, dims, inter, experts;
  uint top_k, pick_stride, out_slot_stride, act_mode;
  float param0, param1;
  uint x_stride, flags;
  uint split_k_gu, split_k_dn, add_to_out, tile_base;
};

inline void tfq5mf_fwht128_simd4(thread float4& v, uint lane) {
  TF_UNROLL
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

inline float4 tfq5mf_load4(const device uchar* x, ulong off, uint is_f32) {
  if (is_f32) return *reinterpret_cast<const device float4*>(reinterpret_cast<const device float*>(x) + off);
  const device bfloat* p = reinterpret_cast<const device bfloat*>(x) + off;
  return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}

inline float4 tfq5mf_mul_h4(float4 v, const device half* su_sv, uint base_off, uint col, bool enabled) {
  if (!enabled) return v;
  const half4 h = *reinterpret_cast<const device half4*>(su_sv + base_off + col);
  return v * float4(h);
}

inline void tfq5mf_store4(device uchar* y, ulong off, float4 v, uint is_f32) {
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
inline uint3 tfq5mf_load_words(const device uint* tw, uint widx, bool fast) {
  if (fast) return uint3(tw[widx - 1u], tw[widx], tw[widx + 1u]);
  constexpr uint nwords = 4u * RATE_X2;
  const uint w0 = (widx == 0u) ? 0x5A5Au : ((widx <= nwords) ? tw[widx - 1u] : 0u);
  const uint w1 = (widx + 1u <= nwords) ? tw[widx] : 0u;
  const uint w2 = (widx + 2u <= nwords) ? tw[widx + 1u] : 0u;
  return uint3(w0, w1, w2);
}

template <uint RATE_X2, typename T, typename LUT_T>
inline void tfq5mf_unpack_lut(uint3 t, uint off, LUT_T lut2048, thread T (&w)[8]) {
  if (RATE_X2 == 9u) {
    // Pure 32-bit unpack for 4.5 bpw (zero 64-bit ulong arithmetic -> faster on Apple GPU 32-bit ALU).
    const uint bhi = off ? ((t.x << off) | (t.y >> (32u - off))) : t.x;
    const uint blo = off ? ((t.y << off) | (t.z >> (32u - off))) : t.y;
    w[0] = lut2048[((bhi >> 16) * 0x61C88647u) >> 21];
    w[1] = lut2048[(((bhi >> 11) & 0xFFFFu) * 0x61C88647u) >> 21];
    w[2] = lut2048[(((bhi >> 7) & 0xFFFFu) * 0x61C88647u) >> 21];
    w[3] = lut2048[(((bhi >> 2) & 0xFFFFu) * 0x61C88647u) >> 21];
    w[4] = lut2048[((((bhi << 2) | (blo >> 30)) & 0xFFFFu) * 0x61C88647u) >> 21];
    w[5] = lut2048[((((bhi << 7) | (blo >> 25)) & 0xFFFFu) * 0x61C88647u) >> 21];
    w[6] = lut2048[((((bhi << 11) | (blo >> 21)) & 0xFFFFu) * 0x61C88647u) >> 21];
    w[7] = lut2048[((blo >> 16) * 0x61C88647u) >> 21];
    return;
  }
  constexpr uint k_odd = (RATE_X2 + 1u) >> 1;
  const ulong hi = (ulong(t.x) << 32) | ulong(t.y);
  const ulong bits = off ? ((hi << off) | (ulong(t.z) >> (32u - off))) : hi;
  TF_UNROLL
  for (uint pair = 0u; pair < 4u; ++pair) {
    const uint s_e = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
    const uint s_o = uint((bits >> (48u - pair * RATE_X2 - k_odd)) & 0xFFFFul);
    w[2u * pair] = lut2048[(s_e * 0x61C88647u) >> 21];
    w[2u * pair + 1u] = lut2048[(s_o * 0x61C88647u) >> 21];
  }
}

inline float tfq5mf_activate(float g, float u, uint mode, float p0, float p1) {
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

// Pre-computes half x_rot = FWHT128(X[row] * su) for both gate and up in one fused pass (reads X once).
kernel void tf_tfq5_moe_prep_x(
    const device uchar* X [[buffer(0)]], const device half* su_sv [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], const device int* picks [[buffer(3)]],
    device half* x_rot [[buffer(4)]], constant TfTfq5FastParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint bc = tg.x, sf = tg.y;
  const uint row = sf / p.top_k, s = sf - row * p.top_k;
  const int eid = picks[ulong(row) * p.pick_stride + s];
  if (eid < 0 || uint(eid) >= p.experts) return;
  const TfTfq5ExpertMeta em = metas[eid];
  const uint col = bc * 128u + lane * 4u;
  const float4 vx = tfq5mf_load4(X, ulong(row) * p.x_stride + col, p.flags & 1u);
  float4 vg = tfq5mf_mul_h4(vx, su_sv, em.gate_su_off, col, (em.flags & 1u) != 0u);
  tfq5mf_fwht128_simd4(vg, lane);
  *reinterpret_cast<device half4*>(x_rot + (ulong(sf) * 2ul) * p.dims + col) = half4(vg);
  float4 vu = tfq5mf_mul_h4(vx, su_sv, em.up_su_off, col, (em.flags & 4u) != 0u);
  tfq5mf_fwht128_simd4(vu, lane);
  *reinterpret_cast<device half4*>(x_rot + (ulong(sf) * 2ul + 1ul) * p.dims + col) = half4(vu);
}

// Groups decode picks into 4 tile buckets: 0 (cnt=1), 1 (cnt=2), 2 (cnt=3..4), 3 (cnt=5..8).
kernel void tf_tfq5_moe_group_decode(
    const device int* picks [[buffer(0)]], device TfTfq5Tile* tiles [[buffer(1)]],
    device uint* dispatch_buf [[buffer(2)]], constant TfTfq5FastParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup int s_picks[256];
  threadgroup atomic_uint tg_n[4];
  const uint n_slots = p.rows * p.top_k;
  if (tid < 4u) atomic_store_explicit(&tg_n[tid], 0u, memory_order_relaxed);
  if (tid < n_slots) {
    const uint r = tid / p.top_k;
    const uint s = tid - r * p.top_k;
    s_picks[tid] = picks[ulong(r) * p.pick_stride + s];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < p.experts; e += 256u) {
    uint cnt = 0u;
    uint cur_r[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint cur_s[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    for (uint sf = 0u; sf < n_slots; ++sf) {
      if (s_picks[sf] != int(e)) continue;
      cur_r[cnt] = sf / p.top_k;
      cur_s[cnt] = sf;
      cnt += 1u;
      if (cnt == 8u) {
        const uint idx = 768u + atomic_fetch_add_explicit(&tg_n[3], 1u, memory_order_relaxed);
        tiles[idx].eid = e;
        tiles[idx].count = 8u;
        TF_UNROLL
        for (uint k = 0u; k < 8u; ++k) {
          tiles[idx].rows[k] = cur_r[k];
          tiles[idx].slots[k] = cur_s[k];
        }
        cnt = 0u;
      }
    }
    if (cnt > 0u) {
      const uint b = (cnt == 1u) ? 0u : ((cnt == 2u) ? 1u : ((cnt <= 4u) ? 2u : 3u));
      const uint idx = b * 256u + atomic_fetch_add_explicit(&tg_n[b], 1u, memory_order_relaxed);
      tiles[idx].eid = e;
      tiles[idx].count = cnt;
      TF_UNROLL
      for (uint k = 0u; k < 8u; ++k) {
        tiles[idx].rows[k] = cur_r[k];
        tiles[idx].slots[k] = cur_s[k];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    TF_UNROLL
    for (uint b = 0u; b < 4u; ++b) {
      const uint nt = atomic_load_explicit(&tg_n[b], memory_order_relaxed);
      dispatch_buf[b * 8u + 0u] = (p.inter >> 7) * p.split_k_gu;
      dispatch_buf[b * 8u + 1u] = nt;
      dispatch_buf[b * 8u + 2u] = 2u;
      dispatch_buf[b * 8u + 3u] = nt;
      dispatch_buf[b * 8u + 4u] = (p.dims >> 7) * p.split_k_dn;
      dispatch_buf[b * 8u + 5u] = nt;
      dispatch_buf[b * 8u + 6u] = 1u;
      dispatch_buf[b * 8u + 7u] = nt;
    }
  }
}

// TG-LUT (4 KB), rate-specialized, half2-FMA R in {1, 2, 4, 8} Split-K MoE projection.
template <uint RATE_X2, uint R, bool IS_DOWN, bool DIRECT_R1>
inline void tfq5mf_proj_nobar_impl(
    const device uint* words, const device half* scales,
    const device TfTfq5ExpertMeta* metas, threadgroup const half* s_lut,
    const device half* x_rot, const device void* route_arg, device float* partials,
    constant TfTfq5FastParams& p, uint sg, uint lane, uint3 tg) {
  constexpr uint tw = 4u * RATE_X2;
  constexpr uint bw = 64u * tw;
  constexpr uint k_even = RATE_X2 >> 1;

  const uint sk_n = IS_DOWN ? p.split_k_dn : p.split_k_gu;
  const uint br = tg.x / sk_n;
  const uint sk = tg.x - br * sk_n;
  const uint proj = IS_DOWN ? 0u : tg.z;

  uint eid = 0u;
  uint cnt = 1u;
  uint slots[R];
  if (DIRECT_R1) {
    const int e = reinterpret_cast<const device int*>(route_arg)[tg.y];
    if (e < 0 || uint(e) >= p.experts) return;
    eid = uint(e);
    slots[0] = tg.y;
  } else {
    const TfTfq5Tile tile = reinterpret_cast<const device TfTfq5Tile*>(route_arg)[p.tile_base + tg.y];
    eid = tile.eid;
    cnt = tile.count;
    TF_UNROLL
    for (uint i = 0u; i < R; ++i) slots[i] = tile.slots[i];
  }

  const TfTfq5ExpertMeta em = metas[eid];
  const uint N = IS_DOWN ? p.dims : p.inter;
  const uint C = IS_DOWN ? p.inter : p.dims;
  const uint nbr = N >> 7;
  const uint nbc = C >> 7;
  const uint bc_per = (nbc + sk_n - 1u) / sk_n;
  const uint bc0 = min(sk * bc_per, nbc);
  const uint bc1 = min(bc0 + bc_per, nbc);

  const ulong w_off = IS_DOWN ? em.down_word_off : (proj ? em.up_word_off : em.gate_word_off);
  const uint sc_off = IS_DOWN ? em.down_sc_off : (proj ? em.up_sc_off : em.gate_sc_off);
  const device uint* row_w = words + w_off + ulong(br) * nbc * bw;
  const device half* row_sc = scales + sc_off + ulong(br) * nbc;

  const uint b0 = 16u + 4u * lane * RATE_X2 + k_even;
  const uint widx = b0 >> 5;
  const uint off = b0 & 31u;
  const bool fast_w = (widx > 0u && widx + 2u <= tw);
  const uint g = lane >> 2, t = lane & 3u;

  const device half* x_base[R];
  TF_UNROLL
  for (uint i = 0u; i < R; ++i) {
    const uint si = (i < cnt) ? slots[i] : slots[0];
    x_base[i] = x_rot + (IS_DOWN ? (ulong(si) * C) : ((ulong(si) * 2ul + proj) * C)) + 2u * t;
  }

  float acc_lo[R], acc_hi[R];
  TF_UNROLL
  for (uint i = 0u; i < R; ++i) {
    acc_lo[i] = 0.0f;
    acc_hi[i] = 0.0f;
  }

  for (uint bc = bc0; bc < bc1; ++bc) {
    const device uint* blk_w = row_w + ulong(bc) * bw;
    const float fsc = float(row_sc[bc]);
    half2 blo[R], bhi[R];
    TF_UNROLL
    for (uint i = 0u; i < R; ++i) {
      blo[i] = half2(0.0h);
      bhi[i] = half2(0.0h);
    }
    uint3 next_w = tfq5mf_load_words<RATE_X2>(blk_w + sg * tw, widx, fast_w);
    TF_UNROLL
    for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
      const uint3 cur_w = next_w;
      if (tc8 < 7u) next_w = tfq5mf_load_words<RATE_X2>(blk_w + (8u * (tc8 + 1u) + sg) * tw, widx, fast_w);
      half w[8];
      tfq5mf_unpack_lut<RATE_X2>(cur_w, off, s_lut, w);
      const half2 w01 = half2(w[0], w[1]), w23 = half2(w[2], w[3]);
      const half2 w45 = half2(w[4], w[5]), w67 = half2(w[6], w[7]);
      const uint xoff = bc * 128u + tc8 * 16u;
      TF_UNROLL
      for (uint i = 0u; i < R; ++i) {
        const device half* xp = x_base[i] + xoff;
        const half2 x01 = *reinterpret_cast<const device half2*>(xp);
        const half2 x89 = *reinterpret_cast<const device half2*>(xp + 8u);
        blo[i] = fma(w23, x89, fma(w01, x01, blo[i]));
        bhi[i] = fma(w67, x89, fma(w45, x01, bhi[i]));
      }
    }
    TF_UNROLL
    for (uint i = 0u; i < R; ++i) {
      acc_lo[i] = fma(float(blo[i].x) + float(blo[i].y), fsc, acc_lo[i]);
      acc_hi[i] = fma(float(bhi[i].x) + float(bhi[i].y), fsc, acc_hi[i]);
    }
  }

  TF_UNROLL
  for (uint i = 0u; i < R; ++i) {
    acc_lo[i] += simd_shuffle_xor(acc_lo[i], ushort(1));
    acc_lo[i] += simd_shuffle_xor(acc_lo[i], ushort(2));
    acc_hi[i] += simd_shuffle_xor(acc_hi[i], ushort(1));
    acc_hi[i] += simd_shuffle_xor(acc_hi[i], ushort(2));
  }
  if (t == 0u) {
    TF_UNROLL
    for (uint i = 0u; i < R; ++i) {
      if (DIRECT_R1 || i < cnt) {
        const ulong base_slot = IS_DOWN ? ulong(slots[i]) : (ulong(slots[i]) * 2ul + proj);
        const ulong pbase = ((base_slot * nbr + br) * sk_n + sk) * 128ul;
        partials[pbase + sg * 16u + g] = acc_lo[i];
        partials[pbase + sg * 16u + g + 8u] = acc_hi[i];
      }
    }
  }
}

#define TF5_MOE_K(NAME, RATE, R, IS_DN, DIR1) \
[[max_total_threads_per_threadgroup(256)]] \
kernel void NAME( \
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]], \
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], constant half* lut2048 [[buffer(3)]], \
    const device half* x_rot [[buffer(4)]], const device void* route_arg [[buffer(5)]], \
    device float* partials [[buffer(6)]], constant TfTfq5FastParams& p [[buffer(7)]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
  threadgroup half s_lut[2048]; \
  const uint tid = sg * 32u + lane; \
  TF_UNROLL \
  for (uint i = 0u; i < 8u; ++i) s_lut[i * 256u + tid] = lut2048[i * 256u + tid]; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  tfq5mf_proj_nobar_impl<RATE, R, IS_DN, DIR1>(words, scales, metas, s_lut, x_rot, route_arg, partials, p, sg, lane, tg); \
}

#define TF5_DEFINE_RATE_FAMILY(RATE) \
  TF5_MOE_K(tf_tfq5_moe_gu_d1_r##RATE, RATE, 1, false, true)  \
  TF5_MOE_K(tf_tfq5_moe_dn_d1_r##RATE, RATE, 1, true,  true)  \
  TF5_MOE_K(tf_tfq5_moe_gu_t1_r##RATE, RATE, 1, false, false) \
  TF5_MOE_K(tf_tfq5_moe_dn_t1_r##RATE, RATE, 1, true,  false) \
  TF5_MOE_K(tf_tfq5_moe_gu_t2_r##RATE, RATE, 2, false, false) \
  TF5_MOE_K(tf_tfq5_moe_dn_t2_r##RATE, RATE, 2, true,  false) \
  TF5_MOE_K(tf_tfq5_moe_gu_t4_r##RATE, RATE, 4, false, false) \
  TF5_MOE_K(tf_tfq5_moe_dn_t4_r##RATE, RATE, 4, true,  false) \
  TF5_MOE_K(tf_tfq5_moe_gu_t8_r##RATE, RATE, 8, false, false) \
  TF5_MOE_K(tf_tfq5_moe_dn_t8_r##RATE, RATE, 8, true,  false)

TF5_DEFINE_RATE_FAMILY(3)
TF5_DEFINE_RATE_FAMILY(4)
TF5_DEFINE_RATE_FAMILY(5)
TF5_DEFINE_RATE_FAMILY(6)
TF5_DEFINE_RATE_FAMILY(7)
TF5_DEFINE_RATE_FAMILY(8)
TF5_DEFINE_RATE_FAMILY(9)
TF5_DEFINE_RATE_FAMILY(10)

template <uint R, bool IS_DOWN, bool DIRECT_R1>
inline void tfq5mf_proj_mixed_nobar(
    const device uint* words, const device half* scales,
    const device TfTfq5ExpertMeta* metas, threadgroup const half* s_lut,
    const device half* x_rot, const device void* route_arg, device float* partials,
    constant TfTfq5FastParams& p, uint sg, uint lane, uint3 tg) {
  uint eid = 0u;
  if (DIRECT_R1) {
    const int e = reinterpret_cast<const device int*>(route_arg)[tg.y];
    if (e < 0 || uint(e) >= p.experts) return;
    eid = uint(e);
  } else {
    eid = reinterpret_cast<const device TfTfq5Tile*>(route_arg)[p.tile_base + tg.y].eid;
  }
  const TfTfq5ExpertMeta em = metas[eid];
  const uint rate_x2 = IS_DOWN ? em.down_rate_x2 : (tg.z ? em.up_rate_x2 : em.gate_rate_x2);
  switch (rate_x2) {
    case 3u:  tfq5mf_proj_nobar_impl<3,  R, IS_DOWN, DIRECT_R1>(words, scales, metas, s_lut, x_rot, route_arg, partials, p, sg, lane, tg); break;
    case 4u:  tfq5mf_proj_nobar_impl<4,  R, IS_DOWN, DIRECT_R1>(words, scales, metas, s_lut, x_rot, route_arg, partials, p, sg, lane, tg); break;
    case 5u:  tfq5mf_proj_nobar_impl<5,  R, IS_DOWN, DIRECT_R1>(words, scales, metas, s_lut, x_rot, route_arg, partials, p, sg, lane, tg); break;
    case 6u:  tfq5mf_proj_nobar_impl<6,  R, IS_DOWN, DIRECT_R1>(words, scales, metas, s_lut, x_rot, route_arg, partials, p, sg, lane, tg); break;
    case 7u:  tfq5mf_proj_nobar_impl<7,  R, IS_DOWN, DIRECT_R1>(words, scales, metas, s_lut, x_rot, route_arg, partials, p, sg, lane, tg); break;
    case 8u:  tfq5mf_proj_nobar_impl<8,  R, IS_DOWN, DIRECT_R1>(words, scales, metas, s_lut, x_rot, route_arg, partials, p, sg, lane, tg); break;
    case 9u:  tfq5mf_proj_nobar_impl<9,  R, IS_DOWN, DIRECT_R1>(words, scales, metas, s_lut, x_rot, route_arg, partials, p, sg, lane, tg); break;
    case 10u: tfq5mf_proj_nobar_impl<10, R, IS_DOWN, DIRECT_R1>(words, scales, metas, s_lut, x_rot, route_arg, partials, p, sg, lane, tg); break;
    default: break;
  }
}

#define TF5_MOE_MIXED(NAME, R, IS_DN, DIR1) \
[[max_total_threads_per_threadgroup(256)]] \
kernel void NAME( \
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]], \
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], constant half* lut2048 [[buffer(3)]], \
    const device half* x_rot [[buffer(4)]], const device void* route_arg [[buffer(5)]], \
    device float* partials [[buffer(6)]], constant TfTfq5FastParams& p [[buffer(7)]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
  threadgroup half s_lut[2048]; \
  const uint tid = sg * 32u + lane; \
  TF_UNROLL \
  for (uint i = 0u; i < 8u; ++i) s_lut[i * 256u + tid] = lut2048[i * 256u + tid]; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  tfq5mf_proj_mixed_nobar<R, IS_DN, DIR1>(words, scales, metas, s_lut, x_rot, route_arg, partials, p, sg, lane, tg); \
}

TF5_MOE_MIXED(tf_tfq5_moe_gu_d1_mixed, 1, false, true)
TF5_MOE_MIXED(tf_tfq5_moe_dn_d1_mixed, 1, true,  true)
TF5_MOE_MIXED(tf_tfq5_moe_gu_t1_mixed, 1, false, false)
TF5_MOE_MIXED(tf_tfq5_moe_dn_t1_mixed, 1, true,  false)
TF5_MOE_MIXED(tf_tfq5_moe_gu_t2_mixed, 2, false, false)
TF5_MOE_MIXED(tf_tfq5_moe_dn_t2_mixed, 2, true,  false)
TF5_MOE_MIXED(tf_tfq5_moe_gu_t4_mixed, 4, false, false)
TF5_MOE_MIXED(tf_tfq5_moe_dn_t4_mixed, 4, true,  false)
TF5_MOE_MIXED(tf_tfq5_moe_gu_t8_mixed, 8, false, false)
TF5_MOE_MIXED(tf_tfq5_moe_dn_t8_mixed, 8, true,  false)

// Fused Split-K gate+up reducer -> inv-FWHT-128 -> sv -> SwiGLU -> down_su -> down_FWHT-128 -> half act_rot.
kernel void tf_tfq5_moe_gu_reduce_swiglu(
    const device float* partials [[buffer(0)]], const device half* su_sv [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], const device int* picks [[buffer(3)]],
    device half* act_rot [[buffer(4)]], constant TfTfq5FastParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint br = tg.x, sf = tg.y;
  const uint row = sf / p.top_k, s = sf - row * p.top_k;
  const int eid = picks[ulong(row) * p.pick_stride + s];
  if (eid < 0 || uint(eid) >= p.experts) return;

  const TfTfq5ExpertMeta em = metas[eid];
  const uint nbr = p.inter >> 7, sk_n = p.split_k_gu;
  const ulong base_g = ((ulong(sf) * 2ul) * nbr + br) * sk_n * 128ul + lane * 4u;
  const ulong base_u = ((ulong(sf) * 2ul + 1ul) * nbr + br) * sk_n * 128ul + lane * 4u;
  float4 vg = float4(0.0f), vu = float4(0.0f);
  for (uint k = 0u; k < sk_n; ++k) {
    vg += *reinterpret_cast<const device float4*>(partials + base_g + ulong(k) * 128ul);
    vu += *reinterpret_cast<const device float4*>(partials + base_u + ulong(k) * 128ul);
  }
  tfq5mf_fwht128_simd4(vg, lane);
  tfq5mf_fwht128_simd4(vu, lane);
  const uint col = br * 128u + lane * 4u;
  vg = tfq5mf_mul_h4(vg, su_sv, em.gate_sv_off, col, (em.flags & 2u) != 0u);
  vu = tfq5mf_mul_h4(vu, su_sv, em.up_sv_off, col, (em.flags & 8u) != 0u);
  float4 va = float4(
      tfq5mf_activate(vg.x, vu.x, p.act_mode, p.param0, p.param1),
      tfq5mf_activate(vg.y, vu.y, p.act_mode, p.param0, p.param1),
      tfq5mf_activate(vg.z, vu.z, p.act_mode, p.param0, p.param1),
      tfq5mf_activate(vg.w, vu.w, p.act_mode, p.param0, p.param1));
  va = tfq5mf_mul_h4(va, su_sv, em.down_su_off, col, (em.flags & 16u) != 0u);
  tfq5mf_fwht128_simd4(va, lane);
  *reinterpret_cast<device half4*>(act_rot + ulong(sf) * p.inter + col) = half4(va);
}

// Fixed-order Split-K reducer for down -> inv-FWHT-128 -> sv -> weighted sum across top_k directly onto out.
kernel void tf_tfq5_moe_dn_reduce_combine(
    const device float* partials [[buffer(0)]], const device half* su_sv [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], const device int* picks [[buffer(3)]],
    const device float* wts [[buffer(4)]], device uchar* out [[buffer(5)]],
    constant TfTfq5FastParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint br = tg.x, row = tg.y;
  const uint nbr = p.dims >> 7, sk_n = p.split_k_dn;
  const uint out_f32 = (p.flags >> 1) & 1u;
  const uint col = br * 128u + lane * 4u;
  float4 total = p.add_to_out ? tfq5mf_load4(out, ulong(row) * p.dims + col, out_f32) : float4(0.0f);
  for (uint s = 0u; s < p.top_k; ++s) {
    const int eid = picks[ulong(row) * p.pick_stride + s];
    if (eid < 0 || uint(eid) >= p.experts) continue;
    const TfTfq5ExpertMeta em = metas[eid];
    const ulong sf = ulong(row) * p.top_k + s;
    const ulong base = (sf * nbr + br) * sk_n * 128ul + lane * 4u;
    float4 vy = float4(0.0f);
    for (uint k = 0u; k < sk_n; ++k) {
      vy += *reinterpret_cast<const device float4*>(partials + base + ulong(k) * 128ul);
    }
    tfq5mf_fwht128_simd4(vy, lane);
    vy = tfq5mf_mul_h4(vy, su_sv, em.down_sv_off, col, (em.flags & 32u) != 0u);
    total = fma(vy, float4(wts[ulong(row) * p.top_k + s]), total);
  }
  tfq5mf_store4(out, ulong(row) * p.dims + col, total, out_f32);
}
