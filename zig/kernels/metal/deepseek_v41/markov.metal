// DeepSeek-V4.1 DSpark GPU Markov chain (vectorized bfloat4/float4 full-vocab multi-ask mode + shared helpers).

#define TF_MK_NONE 0xffffffffu
#define TF_MK_SLICES 16u
#define TF_MK_UCUT16 9007197577625600ul
#define TF_MK_UCUT8  9002221647691776ul

struct TfMarkovArgs {
  uint vocab;
  uint rows;
  uint step;
  uint parts;
  uint dim;
  uint asks;
  uint topk;
};

// An ask's draws: pos0 stays at byte offset 8 so early_accept can patch it directly.
struct TfMarkovAsk {
  ulong seed;
  ulong pos0;
  float t;
  uint sampled;
  uint top_k;
  float top_p;
  float min_p;
  uint pad;
};

inline float tf_mk_bf16(uint b) {
  return as_type<float>(b << 16);
}

// Order-preserving uint key for IEEE-754 float: NaN -> 0, -inf -> 0x007FFFFF, +/-0 -> 0x80000000.
inline uint tf_mk_fkey(float v) {
  uint u = as_type<uint>(v);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  if (u == 0x80000000u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Matches host.dspark.rankedBefore: higher value wins, ties go to lower id, TF_MK_NONE always loses.
inline bool tf_mk_better(float va, uint ia, float vb, uint ib) {
  if (ia == TF_MK_NONE) return false;
  if (ib == TF_MK_NONE) return true;
  const uint ka = tf_mk_fkey(va);
  const uint kb = tf_mk_fkey(vb);
  return (ka > kb) || (ka == kb && ia < ib);
}

template <uint PER>
inline void tf_mk_row(device const ushort* t, ulong row, uint lane, thread float* out) {
  device const ushort* p = t + row * (32u * PER) + lane * PER;
  if (PER == 8u) {
    const uint4 q = *(device const uint4*)p;
    const float4 a = float4(as_type<bfloat4>(q.xy));
    const float4 b = float4(as_type<bfloat4>(q.zw));
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
  } else {
    for (uint i = 0; i < PER; ++i) out[i] = tf_mk_bf16(p[i]);
  }
}

inline uint tf_mk_prev(constant TfMarkovArgs& a, device const uint* ids, device const uint* drafts, uint j) {
  return a.step == 0u ? ids[j * a.rows] : drafts[j * a.rows + a.step - 1u];
}

template <uint N4>
inline void tf_mk_vals4_c(device const ushort* t, ulong row, uint rank, uint sub, thread float4* out) {
  if constexpr (N4 >= 2u) {
    device const uint4* p8 = (device const uint4*)(t + row * rank);
    for (uint i = 0u; i < N4 / 2u; ++i) {
      const uint4 v = p8[i * 8u + sub];
      out[2u * i] = float4(as_type<bfloat4>(v.xy));
      out[2u * i + 1u] = float4(as_type<bfloat4>(v.zw));
    }
  } else {
    device const bfloat4* p4 = (device const bfloat4*)(t + row * rank);
    out[0] = float4(p4[sub]);
  }
}

inline void tf_mk_eval_cand(float z, uint v, uint sampled, float t, ulong base,
                            thread float& bs, thread float& bz, thread uint& bi) {
  if (sampled == 0u) {
    tf_key_beats(bs, bz, bi, z, z, v);
    return;
  }
  const float xv = z / t;
  const float d = bs - xv;
  if (fabs(xv) <= 1e5f && fabs(bs) <= 1e5f) {
    if (d >= 38.0f) return;
    const ulong bits = tf_key_mix(base ^ ulong(v));
    const ulong top53 = bits >> 11;
    if (d >= 16.0f && top53 < TF_MK_UCUT16) return;
    if (d >= 8.0f && top53 < TF_MK_UCUT8) return;
    tf_key_beats(bs, bz, bi, xv + tf_key_gumbel(bits), z, v);
    return;
  }
  tf_key_beats(bs, bz, bi, xv + tf_key_gumbel(tf_key_mix(base ^ ulong(v))), z, v);
}

// Full-vocab GPU Markov mode (topk == 0): shares each w2[v] load across up to 4 asks with bfloat4/float4 FMAs.
template <uint PER>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_markov_z(
    constant TfMarkovArgs& a [[buffer(0)]], device const float* logits [[buffer(1)]],
    device const ushort* w1 [[buffer(2)]], device const ushort* w2 [[buffer(3)]], device const uint* ids [[buffer(4)]],
    device const uint* drafts [[buffer(5)]], device float* part_s [[buffer(6)]], device float* part_z [[buffer(7)]],
    device uint* part_id [[buffer(8)]], device const TfMarkovAsk* asks [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr uint N = 4u * PER;
  constexpr uint N4 = PER;
  constexpr uint RANK = 32u * PER;
  threadgroup float ts[32];
  threadgroup float tz[32];
  threadgroup uint ti[32];
  threadgroup float4 te4[4][RANK / 4u];

  const uint j0 = tg.y * 4u;
  const uint nj = min(4u, a.asks - j0);
  const uint sub = lane % 8u, quad = lane / 8u;
  const uint stride = 4u * a.parts * nsg;

  if (nj == 1u) {
    const uint j = j0;
    const TfMarkovAsk k = asks[j];
    const ulong base = tf_key_base(k.seed, k.pos0 + a.step);
    const uint prev = tf_mk_prev(a, ids, drafts, j);
    float4 e4[N4];
    tf_mk_vals4_c<N4>(w1, prev, RANK, sub, e4);
    device const float* row = logits + ulong(j * a.rows + a.step) * a.vocab;
    float bs = -INFINITY, bz = -INFINITY;
    uint bi = TF_MK_NONE;
    for (uint v0 = 4u * (tg.x * nsg + sg); v0 < a.vocab; v0 += stride) {
      const uint v = v0 + quad;
      const bool live = v < a.vocab;
      float4 h4[N4];
      tf_mk_vals4_c<N4>(w2, live ? v : v0, RANK, sub, h4);
      float4 s4 = float4(0.0f);
      for (uint i = 0u; i < N4; ++i) s4 = fma(e4[i], h4[i], s4);
      float s = (s4.x + s4.y) + (s4.z + s4.w);
      for (ushort m = 1; m < 8; m <<= 1) s += simd_shuffle_xor(s, m);
      if (sub == 0u && live) tf_mk_eval_cand(row[v] + s, v, k.sampled, k.t, base, bs, bz, bi);
    }
    for (ushort off = 16; off > 0; off >>= 1)
      tf_key_beats(bs, bz, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bz, off), simd_shuffle_down(bi, off));
    if (lane == 0u) { ts[sg] = bs; tz[sg] = bz; ti[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    bs = lane < nsg ? ts[lane] : -INFINITY;
    bz = lane < nsg ? tz[lane] : -INFINITY;
    bi = lane < nsg ? ti[lane] : TF_MK_NONE;
    for (ushort off = 16; off > 0; off >>= 1)
      tf_key_beats(bs, bz, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bz, off), simd_shuffle_down(bi, off));
    if (lane == 0u) {
      part_s[j * a.parts + tg.x] = bs;
      part_z[j * a.parts + tg.x] = bz;
      part_id[j * a.parts + tg.x] = bi;
    }
    return;
  }

  TfMarkovAsk ks[4];
  ulong bases[4];
  for (uint q = 0; q < nj; ++q) {
    const uint j = j0 + q;
    ks[q] = asks[j];
    bases[q] = tf_key_base(ks[q].seed, ks[q].pos0 + a.step);
    const uint prev = tf_mk_prev(a, ids, drafts, j);
    if (tid < RANK / 4u) te4[q][tid] = float4(((device const bfloat4*)(w1 + ulong(prev) * RANK))[tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float bs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float bz[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint bi[4] = {TF_MK_NONE, TF_MK_NONE, TF_MK_NONE, TF_MK_NONE};
  for (uint v0 = 4u * (tg.x * nsg + sg); v0 < a.vocab; v0 += stride) {
    const uint v = v0 + quad;
    const bool live = v < a.vocab;
    float4 h4[N4];
    tf_mk_vals4_c<N4>(w2, live ? v : v0, RANK, sub, h4);
    for (uint q = 0; q < nj; ++q) {
      float4 s4 = float4(0.0f);
      if constexpr (N4 >= 2u) {
        for (uint k = 0u; k < N4 / 2u; ++k) {
          const uint b4 = 2u * (k * 8u + sub);
          s4 = fma(te4[q][b4], h4[2u * k], s4);
          s4 = fma(te4[q][b4 + 1u], h4[2u * k + 1u], s4);
        }
      } else {
        s4 = te4[q][sub] * h4[0];
      }
      float s = (s4.x + s4.y) + (s4.z + s4.w);
      for (ushort m = 1; m < 8; m <<= 1) s += simd_shuffle_xor(s, m);
      if (sub == 0u && live) {
        const float z = logits[ulong((j0 + q) * a.rows + a.step) * a.vocab + v] + s;
        tf_mk_eval_cand(z, v, ks[q].sampled, ks[q].t, bases[q], bs[q], bz[q], bi[q]);
      }
    }
  }
  for (uint q = 0; q < nj; ++q) {
    float s0 = bs[q], z0 = bz[q];
    uint i0 = bi[q];
    for (ushort off = 16; off > 0; off >>= 1)
      tf_key_beats(s0, z0, i0, simd_shuffle_down(s0, off), simd_shuffle_down(z0, off), simd_shuffle_down(i0, off));
    if (lane == 0u) { ts[sg] = s0; tz[sg] = z0; ti[sg] = i0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      s0 = lane < nsg ? ts[lane] : -INFINITY;
      z0 = lane < nsg ? tz[lane] : -INFINITY;
      i0 = lane < nsg ? ti[lane] : TF_MK_NONE;
      for (ushort off = 16; off > 0; off >>= 1)
        tf_key_beats(s0, z0, i0, simd_shuffle_down(s0, off), simd_shuffle_down(z0, off), simd_shuffle_down(i0, off));
      if (lane == 0u) {
        const uint j = j0 + q;
        part_s[j * a.parts + tg.x] = s0;
        part_z[j * a.parts + tg.x] = z0;
        part_id[j * a.parts + tg.x] = i0;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <uint PER>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_markov_pick(
    constant TfMarkovArgs& a [[buffer(0)]], device const float* part_s [[buffer(1)]], device const float* part_z [[buffer(2)]],
    device const uint* part_id [[buffer(3)]], device const ushort* w1 [[buffer(4)]], device const float* cw [[buffer(5)]],
    device const float* hid [[buffer(6)]], device const uint* ids [[buffer(7)]], device uint* drafts [[buffer(8)]],
    device float* conf [[buffer(9)]], uint j [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float bs = -INFINITY, bz = -INFINITY;
  uint bi = TF_MK_NONE;
  for (uint p = lane; p < a.parts; p += 32u) {
    const uint at = j * a.parts + p;
    tf_key_beats(bs, bz, bi, part_s[at], part_z[at], part_id[at]);
  }
  for (ushort off = 16; off > 0; off >>= 1)
    tf_key_beats(bs, bz, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bz, off), simd_shuffle_down(bi, off));
  const uint prev = tf_mk_prev(a, ids, drafts, j);
  float e[PER];
  tf_mk_row<PER>(w1, prev, lane, e);
  float s = 0.0f;
  for (uint i = 0; i < PER; ++i) s = fma(e[i], cw[a.dim + PER * lane + i], s);
  s = simd_sum(s);
  if (lane == 0u) {
    drafts[j * a.rows + a.step] = bi == TF_MK_NONE ? prev : bi;
    conf[j * a.rows + a.step] = 1.0f / (1.0f + precise::exp(-(hid[j * a.rows + a.step] + s)));
  }
}

[[max_total_threads_per_threadgroup(1024)]] kernel void tf_dsv41_markov_hid(
    constant TfMarkovArgs& a [[buffer(0)]], device const ushort* hf [[buffer(1)]], device const float* cw [[buffer(2)]],
    device float* hid [[buffer(3)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float ts[32];
  const uint d4 = a.dim >> 2;
  device const bfloat4* h4 = (device const bfloat4*)(hf + ulong(r) * a.dim);
  device const float4* c4 = (device const float4*)cw;
  float4 s4 = float4(0.0f);
  for (uint t = tid; t < d4; t += nt) s4 = fma(c4[t], float4(h4[t]), s4);
  float s = (s4.x + s4.y) + (s4.z + s4.w);
  for (uint t = (d4 << 2) + tid; t < a.dim; t += nt) s = fma(cw[t], tf_mk_bf16(hf[ulong(r) * a.dim + t]), s);
  s = simd_sum(s);
  if (lane == 0u) ts[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  s = simd_sum(lane < nsg ? ts[lane] : 0.0f);
  if (lane == 0u) hid[r] = s;
}

#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Metal 4 NAX full-vocab GPU Markov mode: shares each w2[v] load across up to 16 asks via matmul2d(16, 64, RANK).
template <uint PER>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_markov_z_nax(
    constant TfMarkovArgs& a [[buffer(0)]], device const float* logits [[buffer(1)]],
    device const ushort* w1 [[buffer(2)]], device const ushort* w2 [[buffer(3)]], device const uint* ids [[buffer(4)]],
    device const uint* drafts [[buffer(5)]], device float* part_s [[buffer(6)]], device float* part_z [[buffer(7)]],
    device uint* part_id [[buffer(8)]], device const TfMarkovAsk* asks [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr uint RANK = 32u * PER;
  threadgroup bfloat e_mat[16 * RANK];
  threadgroup float sc[16 * 64];
  threadgroup uint sh_sampled[16];
  threadgroup float sh_t[16];
  threadgroup ulong sh_base[16];

  const uint j0 = tg.y * 16u;
  const uint nj = min(16u, a.asks - j0);
  if (tid < nj) {
    const TfMarkovAsk k = asks[j0 + tid];
    sh_sampled[tid] = k.sampled;
    sh_t[tid] = k.t;
    sh_base[tid] = tf_key_base(k.seed, k.pos0 + a.step);
  }
  for (uint idx = tid; idx < 16u * (RANK / 4u); idx += 128u) {
    const uint q = idx / (RANK / 4u);
    const uint c4 = idx % (RANK / 4u);
    bfloat4 val = bfloat4(0);
    if (q < nj) {
      const uint prev = tf_mk_prev(a, ids, drafts, j0 + q);
      val = ((device const bfloat4*)(w1 + ulong(prev) * RANK))[c4];
    }
    ((threadgroup bfloat4*)e_mat)[idx] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint q = tid >> 3u;
  const uint sub = tid & 7u;
  const bool active = q < nj;
  const uint sampled = active ? sh_sampled[q] : 0u;
  const float t = active ? sh_t[q] : 1.0f;
  const ulong base = active ? sh_base[q] : 0ul;
  device const float* row = active ? (logits + ulong((j0 + q) * a.rows + a.step) * a.vocab) : logits;
  float bs = -INFINITY, bz = -INFINITY;
  uint bi = TF_MK_NONE;

  constexpr auto desc =
      matmul2d_descriptor(16, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, extents<int, RANK, 16>, tensor_inline> tE(e_mat, extents<int, RANK, 16>{});
  tensor<threadgroup float, extents<int, 64, 16>, tensor_inline> tS(sc, extents<int, 64, 16>{});

  const uint step_v = 64u * a.parts;
  for (uint v0 = tg.x * 64u; v0 < a.vocab; v0 += step_v) {
    const uint nv = min(64u, a.vocab - v0);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW((device bfloat*)(w2 + ulong(v0) * RANK),
                                                                  dextents<int32_t, 2>(int(RANK), int(nv)));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tE), decltype(tW), float>();
    op.run(tE, tW, acc);
    if (nv == 64u) {
      acc.store(tS);
    } else {
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint cc = uint(idx[0]), rr = uint(idx[1]);
        if (cc < nv && rr < nj) sc[rr * 64u + cc] = acc[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
      const uint base_sc = q * 64u;
      if (nv == 64u && (a.vocab & 3u) == 0u) {
        device const float4* r4 = (device const float4*)(row + v0);
        threadgroup const float4* s4 = (threadgroup const float4*)(sc + base_sc);
        _Pragma("clang loop unroll(full)") for (uint k = 0u; k < 2u; ++k) {
          const uint g4 = k * 8u + sub;
          const float4 z4 = r4[g4] + s4[g4];
          const uint vb = v0 + g4 * 4u;
          tf_mk_eval_cand(z4.x, vb, sampled, t, base, bs, bz, bi);
          tf_mk_eval_cand(z4.y, vb + 1u, sampled, t, base, bs, bz, bi);
          tf_mk_eval_cand(z4.z, vb + 2u, sampled, t, base, bs, bz, bi);
          tf_mk_eval_cand(z4.w, vb + 3u, sampled, t, base, bs, bz, bi);
        }
      } else {
        for (uint c = sub; c < nv; c += 8u) {
          const uint v = v0 + c;
          tf_mk_eval_cand(row[v] + sc[base_sc + c], v, sampled, t, base, bs, bz, bi);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (ushort off = 4; off > 0; off >>= 1)
    tf_key_beats(bs, bz, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bz, off), simd_shuffle_down(bi, off));
  if (active && sub == 0u) {
    const uint at = (j0 + q) * a.parts + tg.x;
    part_s[at] = bs;
    part_z[at] = bz;
    part_id[at] = bi;
  }
}
#endif
#if __METAL_VERSION__ >= 400
#define TF_MK_NAX(PER) \
  template [[host_name("tf_dsv41_markov_z_nax_" #PER)]] [[kernel]] decltype(tf_dsv41_markov_z_nax<PER>) tf_dsv41_markov_z_nax<PER>;
TF_MK_NAX(1)
TF_MK_NAX(2)
TF_MK_NAX(4)
TF_MK_NAX(8)
#endif
