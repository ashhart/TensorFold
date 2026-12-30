// Hy4-flash FITQ 2.0 Metal 3.2 + Metal 4 NAX grouped MoE decoders, input rotation, and job packer.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Hy4Fitq2RotArgs {
  uint rows, K, rot_in, x_stride;
};

struct Hy4Fitq2PackArgs {
  uint rows, topk, experts, max_active;
};

struct Hy4Fitq2MoeJob {
  uint pair_offset;
  uint count;
  uint slabs_g_u_d; // byte0=slab_g, byte1=slab_u, byte2=slab_d
  uint codes_g_u_d; // byte0=code_g, byte1=code_u, byte2=code_d
  float unit_g;
  float unit_u;
  float unit_d;
  uint rot_in_out; // low16=rot_in (down), high16=rot_out (gate/up/down)
  ulong gate_w_off;
  ulong gate_s_off;
  ulong gate_os_off;
  ulong up_w_off;
  ulong up_s_off;
  ulong up_os_off;
  ulong down_w_off;
  ulong down_s_off;
  ulong down_os_off;
};
static_assert(sizeof(Hy4Fitq2MoeJob) == 104, "Hy4Fitq2MoeJob ABI size mismatch");

struct Hy4Fitq2MoeArgs {
  uint num_jobs, width, inner, topk;
  float limit;
  uint pad0, pad1, pad2;
};

// Exact FITQ 2.0 code tables for enum indices 0..14 (trellis) and 15 (plain8).
constant uint fq2_words[15] = {4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 24u, 28u, 32u, 36u, 40u, 44u, 48u};
constant uint fq2_wc[15] = {4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 16u, 12u, 16u, 20u, 16u, 12u, 16u};
constant uint fq2_ks[15] = {8u, 12u, 8u, 10u, 12u, 7u, 8u, 10u, 8u, 6u, 8u, 10u, 8u, 6u, 8u};
constant uint fq2_fbits[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 2u, 2u, 2u, 3u, 4u, 4u};
constant uint fq2_sc[15] = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 4u, 3u, 3u};
constant uint fq2_delta[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 8u, 4u, 4u, 4u, 7u, 4u, 4u};
constant float fq2_centre[16] = {
    1.5f, 1.0f, 7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
    19.0f, 21.0f, 28.5f, 28.5f, 114.5f, 97.5f, 120.0f, 128.0f
};
constant uint fq2_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint fq2_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

inline uint fq2_sign(const device uint* signs, uint i) { return (signs[i >> 5] >> (i & 31u)) & 1u; }
inline float fq2_neg(float x, uint s) { return as_type<float>(as_type<uint>(x) ^ (s << 31)); }
inline half fq2_to_half(float v) { return isfinite(v) ? half(clamp(v, -65504.0f, 65504.0f)) : half(v); }
inline uint fq2_nib(uint u) { return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu); }
inline float fq2_scale(float acc, uint code, float unit, float s_row) {
  return (code == 15u) ? (acc * s_row) : ((acc * unit) * s_row);
}
inline float fq2_root(uint b) {
  return (b == 128u) ? as_type<float>(0x413504F3u)
                     : ((b == 256u) ? 16.0f : ((b == 512u) ? as_type<float>(0x41B504F3u) : 1.0f));
}
inline uint4 fq2_load_u32x4(const device uchar* p) {
  return *reinterpret_cast<const device packed_uint4*>(p);
}
inline device const uchar* fq2_slab(
    uint s, device const uchar* s0, device const uchar* s1, device const uchar* s2, device const uchar* s3,
    device const uchar* s4, device const uchar* s5, device const uchar* s6, device const uchar* s7) {
  switch (s) {
    case 0u: return s0; case 1u: return s1; case 2u: return s2; case 3u: return s3;
    case 4u: return s4; case 5u: return s5; case 6u: return s6; default: return s7;
  }
}

// Fast 128-point Sylvester FWHT across 128 threads (5 simd-shuffle stages + 3 TG barriers).
inline float fq2_fwht128(float v, threadgroup float* sm, uint tid) {
  _Pragma("clang loop unroll(full)") for (uint h = 1u; h < 32u; h <<= 1) {
    const float mate = simd_shuffle_xor(v, ushort(h));
    v = ((tid & h) == 0u) ? (v + mate) : (mate - v);
  }
  sm[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m32 = sm[tid ^ 32u];
  v = ((tid & 32u) == 0u) ? (v + m32) : (m32 - v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sm[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m64 = sm[tid ^ 64u];
  return ((tid & 64u) == 0u) ? (v + m64) : (m64 - v);
}

inline void fq2_fwht_gen(threadgroup float* x, uint b, uint tid) {
  for (uint h = 1u; h < b; h <<= 1) {
    for (uint p = tid; p < (b >> 1); p += 128u) {
      const uint j = 2u * h * (p / h) + (p % h);
      const float a = x[j], c = x[j + h];
      x[j] = a + c; x[j + h] = a - c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline uint fq2_win_dev(const device uint* tile, uint wc, uint end) {
  const uint nbits = wc << 5;
  const uint b = (end >= 32u) ? (end - 32u) : (end + nbits - 32u);
  const uint j = b >> 5;
  const uint r = b & 31u;
  const uint a = tile[j];
  if (r == 0u) return a;
  const uint j1 = (j + 1u == wc) ? 0u : (j + 1u);
  return (a << r) | (tile[j1] >> (32u - r));
}

inline uint fq2_fine_dev(const device uint* fine, uint t, uint fbits) {
  if (fbits == 1u) return (fine[t >> 3] >> (t & 7u)) & 0x01010101u;
  if (fbits == 2u) return (fine[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
  if (fbits == 4u) return (fine[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
  const uint g = 3u * (t >> 3);
  const uint u0 = fine[g], u1 = fine[g + 1u], u2 = fine[g + 2u];
  switch (t & 7u) {
    case 0u: return u0 & 0x07070707u;
    case 1u: return (u0 >> 3) & 0x07070707u;
    case 2u: return u1 & 0x07070707u;
    case 3u: return (u1 >> 3) & 0x07070707u;
    case 4u: return u2 & 0x07070707u;
    case 5u: return (u2 >> 3) & 0x07070707u;
    case 6u: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
  }
}

// Generic fallback decoder supporting all 15 trellis codes (0..14).
inline uint4 fq2_decode_rare(const device uint* tile, uint code, uint rn) {
  const uint wc = fq2_wc[code];
  const uint ks = fq2_ks[code];
  if (code >= 5u) {
    const uint fbits = fq2_fbits[code];
    const uint sc = fq2_sc[code];
    const uint delta = fq2_delta[code];
    const bool mask24 = (code == 9u || code == 13u);
    const bool is_q2 = (code == 5u || code == 8u || code == 9u);
    const bool is_q4 = (code == 14u);
    const device uint* fine = tile + wc;
    uint o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    _Pragma("clang loop unroll(full)") for (uint s = 0u; s < 4u; ++s) {
      const uint t = 4u * rn + s;
      uint x = fq2_win_dev(tile, wc, (t + 1u) * ks);
      if (mask24) x &= 0x00FFFFFFu;
      uint c = fq2_nib(x * fq2_k0[t & 3u]);
      if (!is_q2) {
        const uint b = x * fq2_k1[t & 3u];
        c += is_q4 ? fq2_nib(b) : (b & 0x0F0F0F0Fu);
      }
      const uint v = (fbits != 0u) ? (sc * c + delta * fq2_fine_dev(fine, t, fbits)) : c;
      if (s == 0u) o0 = v; else if (s == 1u) o1 = v; else if (s == 2u) o2 = v; else o3 = v;
    }
    return uint4(o0, o1, o2, o3);
  }
  if (code <= 1u) {
    const uint t = rn;
    const uint a = fq2_win_dev(tile, wc, (t + 1u) * ks) * fq2_k0[t & 3u];
    const uint u = (code == 0u) ? a : (a - ((a >> 1) & 0x55555555u));
    return uint4(u & 0x03030303u, (u >> 2) & 0x03030303u, (u >> 4) & 0x03030303u, (u >> 6) & 0x03030303u);
  }
  const uint t0 = 2u * rn, t1 = t0 + 1u;
  const uint x0 = fq2_win_dev(tile, wc, (t0 + 1u) * ks);
  const uint a0 = x0 * fq2_k0[t0 & 3u];
  const uint x1 = fq2_win_dev(tile, wc, (t1 + 1u) * ks);
  const uint a1 = x1 * fq2_k0[t1 & 3u];
  return uint4(
      (code == 2u) ? (a0 & 0x0F0F0F0Fu) : fq2_nib(a0),
      (code == 2u) ? ((a0 >> 4) & 0x0F0F0F0Fu) : fq2_nib(x0 * fq2_k1[t0 & 3u]),
      (code == 2u) ? (a1 & 0x0F0F0F0Fu) : fq2_nib(a1),
      (code == 2u) ? ((a1 >> 4) & 0x0F0F0F0Fu) : fq2_nib(x1 * fq2_k1[t1 & 3u]));
}

// Specialized zero-branch coalesced fq3 (code 8: wc=16, fine=8, ks=8, fam=q2, f_bits=1, delta=8).
inline uint4 fq2_decode_c8_words(uint w_c, uint f_raw, uint rn, uint half_base) {
  const uint w0 = simd_shuffle(w_c, ushort(half_base | ((rn + 15u) & 15u)));
  const uint f = simd_shuffle(f_raw, ushort(half_base | (rn >> 1)));
  const uint fv = ((rn & 1u) != 0u) ? (f >> 4) : f;
  const uint x0 = (w0 << 8) | (w_c >> 24);
  const uint x1 = (w0 << 16) | (w_c >> 16);
  const uint x2 = (w0 << 24) | (w_c >> 8);
  const uint x3 = w_c;
  return uint4(
      fq2_nib(x0 * fq2_k0[0]) + ((fv & 0x01010101u) << 3),
      fq2_nib(x1 * fq2_k0[1]) + ((fv & 0x02020202u) << 2),
      fq2_nib(x2 * fq2_k0[2]) + ((fv & 0x04040404u) << 1),
      fq2_nib(x3 * fq2_k0[3]) + (fv & 0x08080808u));
}

inline uint4 fq2_load_c8(const device uchar* w_base, uint n_dim, uint tk, uint tile_n, uint tid) {
  const uint rn = tid & 15u;
  const uint half_base = tid & 16u;
  const device uint* gt = reinterpret_cast<const device uint*>(w_base) + (ulong(tk) * (n_dim >> 4) + tile_n) * 24u;
  const uint w_c = gt[rn];
  const uint f_raw = (rn < 8u) ? gt[16u + rn] : 0u;
  return fq2_decode_c8_words(w_c, f_raw, rn, half_base);
}

// Specialized zero-branch coalesced fq2p5 (code 7: wc=20, ks=10, L=32, fam=q3, f_bits=0).
inline uint fq2_pick_c7(uint w_lo, uint w_hi, ushort sh_lo, ushort sh_hi, bool is_lo) {
  const uint a = simd_shuffle(w_lo, sh_lo);
  const uint b = simd_shuffle(w_hi, sh_hi);
  return is_lo ? a : b;
}

inline uint4 fq2_decode_c7_words(
    uint w_lo, uint w_hi,
    ushort sh0_lo, ushort sh0_hi, bool lo0,
    ushort sh1_lo, ushort sh1_hi, bool lo1,
    ushort sh2_lo, ushort sh2_hi, bool lo2,
    uint r0, uint r0_inv) {
  const uint w0 = fq2_pick_c7(w_lo, w_hi, sh0_lo, sh0_hi, lo0);
  const uint w1 = fq2_pick_c7(w_lo, w_hi, sh1_lo, sh1_hi, lo1);
  const uint w2 = fq2_pick_c7(w_lo, w_hi, sh2_lo, sh2_hi, lo2);
  const uint v0 = (w0 << r0) | (w1 >> r0_inv);
  const uint v1 = (w1 << r0) | (w2 >> r0_inv);
  const uint x1 = (v0 << 10) | (v1 >> 22);
  const uint x2 = (v0 << 20) | (v1 >> 12);
  const uint x3 = (v0 << 30) | (v1 >> 2);
  return uint4(
      fq2_nib(v0 * fq2_k0[0]) + ((v0 * fq2_k1[0]) & 0x0F0F0F0Fu),
      fq2_nib(x1 * fq2_k0[1]) + ((x1 * fq2_k1[1]) & 0x0F0F0F0Fu),
      fq2_nib(x2 * fq2_k0[2]) + ((x2 * fq2_k1[2]) & 0x0F0F0F0Fu),
      fq2_nib(x3 * fq2_k0[3]) + ((x3 * fq2_k1[3]) & 0x0F0F0F0Fu));
}

inline uint4 fq2_load_c7(const device uchar* w_base, uint n_dim, uint tk, uint tile_n, uint tid) {
  const uint rn = tid & 15u;
  const uint half_base = tid & 16u;
  const device uint* gt = reinterpret_cast<const device uint*>(w_base) + (ulong(tk) * (n_dim >> 4) + tile_n) * 20u;
  const uint w_lo = gt[rn];
  const uint w_hi = (rn < 4u) ? gt[16u + rn] : 0u;
  const uint b0 = (rn == 0u) ? 618u : (40u * rn - 22u);
  const uint j0 = b0 >> 5, r0 = b0 & 31u, r0_inv = 32u - r0;
  const uint j1 = (j0 == 19u) ? 0u : (j0 + 1u);
  const uint j2 = (j1 == 19u) ? 0u : (j1 + 1u);
  return fq2_decode_c7_words(
      w_lo, w_hi,
      ushort(half_base | (j0 & 15u)), ushort(half_base | (j0 & 3u)), j0 < 16u,
      ushort(half_base | (j1 & 15u)), ushort(half_base | (j1 & 3u)), j1 < 16u,
      ushort(half_base | (j2 & 15u)), ushort(half_base | (j2 & 3u)), j2 < 16u,
      r0, r0_inv);
}

inline uint4 fq2_load_row16_any(
    const device uchar* w_base, uint code, uint n_dim, uint k_dim, uint tk, uint tile_n, uint tid) {
  const uint rn = tid & 15u;
  if (code == 15u) return fq2_load_u32x4(w_base + ulong((tile_n << 4) + rn) * k_dim + ulong(tk) * 16u);
  if (code == 8u) return fq2_load_c8(w_base, n_dim, tk, tile_n, tid);
  if (code == 7u) return fq2_load_c7(w_base, n_dim, tk, tile_n, tid);
  const device uint* gt = reinterpret_cast<const device uint*>(w_base) +
                          (ulong(tk) * (n_dim >> 4) + tile_n) * fq2_words[code];
  return fq2_decode_rare(gt, code, rn);
}

inline float fq2_dot16_h(half4 q0, half4 q1, half4 q2, half4 q3, device const half* xp, float acc) {
  const device half4* x4 = reinterpret_cast<const device half4*>(xp);
  const float4 s = fma(float4(q3), float4(x4[3]),
                       fma(float4(q2), float4(x4[2]),
                           fma(float4(q1), float4(x4[1]), float4(q0) * float4(x4[0]))));
  return acc + ((s.x + s.y) + (s.z + s.w));
}

// Hy4 pre-SiLU clamped SwiGLU matching tf_hy4_clipped_swiglu / hy4_bf16_swiglu.
inline float hy4_fq2_swiglu(float vg, float vu, float limit) {
  float gate = float(bfloat(vg));
  float val = float(bfloat(vu));
  if (limit > 0.0f) {
    gate = (gate != gate) ? gate : min(gate, limit);
    val = (val != val) ? val : clamp(val, -limit, limit);
  }
  const float act = float(bfloat(precise::divide(gate, 1.0f + precise::exp(-gate))));
  return float(bfloat(act * val));
}

// 1. Input rotation: BF16 -> FP16 (sign_in + FWHT / sqrt(rot_in)); grid (K / blk, rows, 1), tg 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_fitq2_rot_in_bf16(
    device const bfloat* x [[buffer(0)]], device const uint* sign_in [[buffer(1)]],
    device half* y [[buffer(2)]], constant Hy4Fitq2RotArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (tg.y >= a.rows || a.K == 0u || a.rot_in == 0u) return;
  if (a.rot_in == 1u) {
    const uint col = tg.x * 128u + tid;
    if (col < a.K) y[ulong(tg.y) * a.K + col] = fq2_to_half(float(x[ulong(tg.y) * a.x_stride + col]));
    return;
  }
  if ((a.K % a.rot_in) != 0u) return;
  const uint col = tg.x * a.rot_in;
  if (col >= a.K) return;
  const ulong x_off = ulong(tg.y) * a.x_stride + col;
  const ulong y_off = ulong(tg.y) * a.K + col;
  if (a.rot_in == 128u) {
    threadgroup float sm[128];
    const float v = fq2_neg(float(x[x_off + tid]), fq2_sign(sign_in, col + tid));
    const float r = fq2_fwht128(v, sm, tid) * (1.0f / fq2_root(128u));
    y[y_off + tid] = fq2_to_half(r);
    return;
  }
  threadgroup float sm[512];
  const float root = fq2_root(a.rot_in);
  for (uint j = tid; j < a.rot_in; j += 128u) {
    sm[j] = fq2_neg(float(x[x_off + j]), fq2_sign(sign_in, col + j));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  fq2_fwht_gen(sm, a.rot_in, tid);
  for (uint j = tid; j < a.rot_in; j += 128u) y[y_off + j] = fq2_to_half(sm[j] / root);
}

// 2. GPU-side 512-expert FITQ 2.0 MoE job packer with chunked TG staging (1 tg of 256 thr, total <= 65535).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_hy4_fitq2_moe_pack(
    device const uint* pick [[buffer(0)]], device const Hy4Fitq2MoeJob* pinned_jobs [[buffer(1)]],
    device Hy4Fitq2MoeJob* out_jobs [[buffer(2)]], device uint* out_pairs [[buffer(3)]],
    constant Hy4Fitq2PackArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint total = a.rows * a.topk;
  const uint e0 = t;
  const uint e1 = t + 256u;
  const bool h0 = (e0 < a.experts);
  const bool h1 = (e1 < a.experts);
  threadgroup uint sh_pick[1024];
  uint c0 = 0u, c1 = 0u;
  for (uint base = 0u; base < total; base += 1024u) {
    const uint n = min(1024u, total - base);
    for (uint i = t; i < n; i += 256u) sh_pick[i] = pick[base + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (h0 || h1) {
      for (uint i = 0u; i < n; ++i) {
        const uint ep = sh_pick[i];
        if (h0 && ep == e0) c0 += 1u;
        if (h1 && ep == e1) c1 += 1u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint a0 = (c0 > 0u) ? 1u : 0u;
  const uint a1 = (c1 > 0u) ? 1u : 0u;
  const uint sg_c0 = simd_prefix_exclusive_sum(c0);
  const uint sg_a0 = simd_prefix_exclusive_sum(a0);
  const uint sg_c1 = simd_prefix_exclusive_sum(c1);
  const uint sg_a1 = simd_prefix_exclusive_sum(a1);
  threadgroup uint sg_cnt0[8], sg_act0[8], sg_cnt1[8], sg_act1[8];
  if (lane == 31u) {
    sg_cnt0[sg] = sg_c0 + c0;
    sg_act0[sg] = sg_a0 + a0;
    sg_cnt1[sg] = sg_c1 + c1;
    sg_act1[sg] = sg_a1 + a1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint base_c0 = 0u, base_a0 = 0u, tot_c0 = 0u, tot_a0 = 0u;
  for (uint i = 0u; i < 8u; ++i) {
    if (i < sg) { base_c0 += sg_cnt0[i]; base_a0 += sg_act0[i]; }
    tot_c0 += sg_cnt0[i];
    tot_a0 += sg_act0[i];
  }
  uint base_c1 = tot_c0, base_a1 = tot_a0, tot_a = tot_a0;
  for (uint i = 0u; i < 8u; ++i) {
    if (i < sg) { base_c1 += sg_cnt1[i]; base_a1 += sg_act1[i]; }
    tot_a += sg_act1[i];
  }
  const uint pair_off0 = base_c0 + sg_c0;
  const uint job_idx0 = base_a0 + sg_a0;
  const uint pair_off1 = base_c1 + sg_c1;
  const uint job_idx1 = base_a1 + sg_a1;

  if (c0 > 0u && job_idx0 < a.max_active) {
    Hy4Fitq2MoeJob jb = pinned_jobs[e0];
    jb.pair_offset = pair_off0;
    jb.count = c0;
    out_jobs[job_idx0] = jb;
  }
  if (c1 > 0u && job_idx1 < a.max_active) {
    Hy4Fitq2MoeJob jb = pinned_jobs[e1];
    jb.pair_offset = pair_off1;
    jb.count = c1;
    out_jobs[job_idx1] = jb;
  }
  uint k0 = 0u, k1 = 0u;
  for (uint base = 0u; base < total; base += 1024u) {
    const uint n = min(1024u, total - base);
    for (uint i = t; i < n; i += 256u) sh_pick[i] = pick[base + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c0 > 0u || c1 > 0u) {
      for (uint i = 0u; i < n; ++i) {
        const uint ep = sh_pick[i];
        const uint p = base + i;
        if (c0 > 0u && ep == e0) {
          out_pairs[pair_off0 + k0] = ((p / a.topk) << 16) | (p & 0xFFFFu);
          k0 += 1u;
        } else if (c1 > 0u && ep == e1) {
          out_pairs[pair_off1 + k1] = ((p / a.topk) << 16) | (p & 0xFFFFu);
          k1 += 1u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint j = tot_a + t; j < a.max_active; j += 256u) out_jobs[j].count = 0u;
}
