// Fused Ozaki-II MoE epilogues: gate/up rot_out + SwiGLU + act_quant + down rot_enc, and down rot_combine.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
using namespace metal;

struct TfOzakiMoeFuseArgs {
  uint pairs, n, experts;
  float limit;
};

struct TfOzakiMoeRotCombineArgs {
  uint n, pairs, topk, experts, per_group;
};

inline float tf_ozaki_moe_silu(float x) { return x / (1.0f + precise::exp(-x)); }
inline float tf_ozaki_moe_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }
inline float tf_ozaki_moe_pow2(int e) { return as_type<float>(uint(e + 127) << 23u); }

inline int tf_ozaki_moe_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23u) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline uint tf_ozaki_moe_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20u) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23u) - 120u) << 3u) | ((b >> 20u) & 7u);
  return neg ? (c | 0x80u) : c;
}

inline float tf_ozaki_moe_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7u) | ((c & 0x80u) << 8u)))) * 256.0f;
}

template <uint KMAX>
inline void tf_ozaki_moe_act_rot_enc_impl(const device float* sums,
                                          const device TfExl3Expert* gate,
                                          const device TfExl3Expert* up,
                                          const device uint* ids,
                                          const device float* wts,
                                          const device TfOzakiMoePlan* plan,
                                          const device TfExl3Expert* desc,
                                          device int* ex, device uchar* need, device half* A_b2,
                                          device long* row_sum, device atomic_uint* lossy,
                                          constant TfOzakiMoeRotArgs& r, constant TfOzakiEncodeArgs& a,
                                          constant TfOzakiMoeFuseArgs& f, uint row, uint tid, uint sg,
                                          uint lane, threadgroup half* xr, threadgroup float* red,
                                          threadgroup float* red_lsb, threadgroup float* red_bad,
                                          threadgroup int* red_sum) {
  if (row >= plan->total_rows) return;
  const uint tile_idx = plan->tile_of_block[row >> 4u];
  const TfOzakiMoeTile tile = plan->flat[tile_idx];
  const uint rr = row - tile.x_rot_tile_idx;
  if (rr >= tile.tile_rows) return;
  const uint slot = plan->order[tile.slot_start + rr];
  if (slot >= f.pairs) return;
  const uint e = ids[slot];
  if (e >= f.experts) return;
  const TfExl3Expert dg = gate[e], du = up[e], dd = desc[tile.expert_id];
  const uint k = r.k;
  for (uint base = sg * 128u; base < k; base += 4u * 128u) {
    float yv[2][4];
    for (uint v = 0u; v < 2u; ++v) {
      const thread TfExl3Expert& d = (v == 0u) ? dg : du;
      const ulong off = (ulong(v) * ulong(f.pairs) + ulong(slot)) * ulong(f.n);
      float h[4];
      for (uint j = 0u; j < 4u; ++j) h[j] = sums[off + base + lane + 32u * j];
      tf_exl3_to_hadamard(h, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint ncol = base + lane + 32u * j;
        float out = (h[j] * 0.08838834764831845f) * tf_exl3_scale(d.sv, ncol, d.sv_signs);
        if (d.has_bias) out += float(d.bias[ncol]);
        yv[v][j] = float(bfloat(out));
      }
    }
    float dv[4];
    for (uint j = 0u; j < 4u; ++j) {
      const float g = tf_ozaki_moe_clip(yv[0][j], -INFINITY, f.limit);
      const float u = tf_ozaki_moe_clip(yv[1][j], -f.limit, f.limit);
      const float v = float(bfloat(tf_ozaki_moe_silu(g) * u * wts[slot]));
      const float amax = simd_max(isfinite(v) ? fabs(v) : 0.0f);
      const float bad = simd_max(isfinite(v) ? 0.0f : 1.0f);
      const int s = tf_ozaki_moe_exp(amax);
      const float q = tf_ozaki_moe_val(tf_ozaki_moe_code(min(fabs(v) * tf_ozaki_moe_pow2(-s), 448.0f), signbit(v))) * tf_ozaki_moe_pow2(s);
      const bfloat av = bfloat(bad != 0.0f ? NAN : q);
      const uint xb = uint(as_type<ushort>(av)) << 16u;
      const uint ncol = base + lane + 32u * j;
      dv[j] = as_type<float>(xb) * tf_exl3_to_scale(dd.su, ncol, dd.su_signs);
    }
    tf_exl3_to_hadamard(dv, lane);
    for (uint j = 0u; j < 4u; ++j) xr[base + lane + 32u * j] = half(dv[j] * 0.08838834764831845f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_ozaki_moe_finish_row(plan, ex, need, A_b2, row_sum, lossy, r, a, row, tid, sg, lane, xr, red, red_lsb, red_bad, red_sum);
}

#define TF_OZAKI_MOE_ACT_ROT_ENC(NAME, KMAX)                                                                       \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device float* sums [[buffer(0)]], const device TfExl3Expert* gate [[buffer(1)]],                       \
      const device TfExl3Expert* up [[buffer(2)]], const device uint* ids [[buffer(3)]],                           \
      const device float* wts [[buffer(4)]], const device TfOzakiMoePlan* plan [[buffer(5)]],                      \
      const device TfExl3Expert* desc [[buffer(6)]], device int* ex [[buffer(7)]],                                 \
      device uchar* need [[buffer(8)]], device half* A_b2 [[buffer(9)]], device long* row_sum [[buffer(10)]],      \
      constant TfOzakiMoeRotArgs& r [[buffer(11)]], constant TfOzakiEncodeArgs& a [[buffer(12)]],                  \
      constant TfOzakiMoeFuseArgs& f [[buffer(13)]], device atomic_uint* lossy [[buffer(14)]],                     \
      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                         \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                       \
    threadgroup half xr[KMAX];                                                                                     \
    threadgroup float red[4];                                                                                      \
    threadgroup float red_lsb[4];                                                                                  \
    threadgroup float red_bad[4];                                                                                  \
    threadgroup int red_sum[12];                                                                                   \
    tf_ozaki_moe_act_rot_enc_impl<KMAX>(sums, gate, up, ids, wts, plan, desc, ex, need, A_b2, row_sum, lossy,      \
                                        r, a, f, tg.x, tid, sg, lane, xr, red, red_lsb, red_bad, red_sum);         \
  }
TF_OZAKI_MOE_ACT_ROT_ENC(tf_ozaki_moe_act_rot_enc_2304, 2304u)
#undef TF_OZAKI_MOE_ACT_ROT_ENC

// Down rotate_out into 8-group binary-tree combine, matched bit for bit with ex.combine and small-row MoE.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ozaki_moe_rot_combine(
    const device float* sums [[buffer(0)]], const device TfExl3Expert* desc [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* wts [[buffer(3)]],
    const device uint* where [[buffer(4)]], device float* y [[buffer(5)]],
    constant TfOzakiMoeRotCombineArgs& a [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)where;
  const uint row = tg.y, base = tg.x * 128u;
  float part[4][8];
#pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j)
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) part[j][i] = 0.0f;
  for (uint k = 0u; k < a.topk; ++k) {
    const uint slot = row * a.topk + k;
    if (slot >= a.pairs) continue;
    const uint id = ids[slot];
    if (id >= a.experts) continue;
    const TfExl3Expert d = desc[id];
    const uint grp = id / a.per_group;
    float v[4];
    const ulong off = ulong(slot) * ulong(a.n);
    for (uint j = 0u; j < 4u; ++j) v[j] = sums[off + base + lane + 32u * j];
    tf_exl3_to_hadamard(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint ncol = base + lane + 32u * j;
      float out = (v[j] * 0.08838834764831845f) * tf_exl3_scale(d.sv, ncol, d.sv_signs);
      if (d.has_bias) out += float(d.bias[ncol]);
      part[j][grp] = fma(wts[slot], float(bfloat(out)), part[j][grp]);
    }
  }
  for (uint j = 0u; j < 4u; ++j) {
    for (uint w = 8u; w > 1u; w /= 2u)
      for (uint i = 0u; i < w / 2u; ++i) part[j][i] = part[j][2u * i] + part[j][2u * i + 1u];
    const uint ncol = base + lane + 32u * j;
    y[ulong(row) * ulong(a.n) + ncol] = part[j][0];
  }
}

#endif
