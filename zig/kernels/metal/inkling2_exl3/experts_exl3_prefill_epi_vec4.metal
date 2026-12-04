// Zero-TG coalesced vec4 128-pt Hadamard EXL3 prefill epilogues (expert-hoisted SwiGLU, prefetched combine, 0-ULP).
#if TF_INK_EXL3_PREFILL_EPI_VEC4

constant constexpr uint EXL3_EPI_OFFSETS_SHIFT = 1024u - 8u;

inline float4 exl3_vec4_hadamard4(float4 v, uint lane) {
  v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
  v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
  for (uint step = 1u; step <= 16u; step <<= 1) {
    const float4 p = float4(simd_shuffle_xor(v.x, ushort(step)), simd_shuffle_xor(v.y, ushort(step)),
                            simd_shuffle_xor(v.z, ushort(step)), simd_shuffle_xor(v.w, ushort(step)));
    v = (lane & step) ? (p - v) : (v + p);
  }
  return v;
}

#pragma METAL fp contract(fast)
inline float exl3_vec4_term_hoist(float v, float scale, float bias_val, uint has_bias) {
  float out = (v * 0.08838834764831845f) * scale;
  if (has_bias != 0u) out += bias_val;
  return out;
}

inline void exl3_vec4_rot_in4_hoist(const thread ushort (&act_bf)[4], float4 scales,
                                    device half* rotated, ulong col_off, uint lane) {
  float4 v;
  TF_UNROLL for (uint j = 0u; j < 4u; ++j)
    v[j] = as_type<float>(uint(act_bf[j]) << 16) * scales[j];
  v = exl3_vec4_hadamard4(v, lane);
  *(device half4*)(rotated + col_off) = half4(v.x * 0.08838834764831845f, v.y * 0.08838834764831845f,
                                              v.z * 0.08838834764831845f, v.w * 0.08838834764831845f);
}
#pragma METAL fp contract(off)

// Expert-tiled M=128 SwiGLU + rotate_in(down): hoists g_sv, u_sv, d_su, and biases once per 128-pair tile.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_units_swiglu_rot_vec4_f32(
    device const float* sums_g [[buffer(0)]], device const float* sums_u [[buffer(1)]],
    const device TfExl3Expert* desc_g [[buffer(2)]], const device TfExl3Expert* desc_u [[buffer(3)]],
    const device TfExl3Expert* desc_d [[buffer(4)]], device const uint* counts [[buffer(5)]],
    device const uint* work [[buffer(6)]], device half* down_x [[buffer(7)]],
    constant Exl3EpiSwigluArgs& a [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint entry = work[tg.y], expert = entry & 0xffu, g0 = (entry >> 8) * 128u;
  const uint count = counts[expert];
  if (g0 >= count) return;
  const uint exp_off = work[EXL3_EPI_OFFSETS_SHIFT + expert];
  const uint n0 = tg.x * 128u + 4u * lane;
  const device TfExl3Expert* dg = desc_g + expert;
  const device TfExl3Expert* du = desc_u + expert;
  const device TfExl3Expert* dd = desc_d + expert;
  const device ushort* g_sv = dg->sv;
  const uint g_signs = dg->sv_signs, g_hb = dg->has_bias;
  const device half* g_bias = dg->bias;
  const device ushort* u_sv = du->sv;
  const uint u_signs = du->sv_signs, u_hb = du->has_bias;
  const device half* u_bias = du->bias;
  const device ushort* d_su = dd->su;
  const uint d_signs = dd->su_signs;
  float4 sg_v, su_v, sd_v, bg_v = float4(0.0f), bu_v = float4(0.0f);
  TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
    const uint n = n0 + j;
    sg_v[j] = tf_exl3_scale(g_sv, n, g_signs);
    su_v[j] = tf_exl3_scale(u_sv, n, u_signs);
    sd_v[j] = tf_exl3_scale(d_su, n, d_signs);
    if (g_hb != 0u) bg_v[j] = float(g_bias[n]);
    if (u_hb != 0u) bu_v[j] = float(u_bias[n]);
  }
  const uint rem = min(128u, count - g0);
  for (uint r = sg; r < rem; r += 8u) {
    const ulong col_off = ulong(exp_off + g0 + r) * a.inter + n0;
    const float4 vg = exl3_vec4_hadamard4(*(device const float4*)(sums_g + col_off), lane);
    const float4 vu = exl3_vec4_hadamard4(*(device const float4*)(sums_u + col_off), lane);
    ushort act_bf[4];
    TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
      const float rg = float(bfloat(exl3_vec4_term_hoist(vg[j], sg_v[j], bg_v[j], g_hb)));
      const float ru = float(bfloat(exl3_vec4_term_hoist(vu[j], su_v[j], bu_v[j], u_hb)));
      act_bf[j] = as_type<ushort>(bfloat(exl3_epi_swiglu(rg, ru, a.gate_cap, a.up_cap)));
    }
    exl3_vec4_rot_in4_hoist(act_bf, sd_v, down_x, col_off, lane);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_units_combine_vec4_sorted_f32(
    device const float* sums [[buffer(0)]], const device TfExl3Expert* desc [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* gammas [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant Exl3EpiCombineArgs& a [[buffer(5)]],
    const device uint* inv_pos [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y * 4u + sg;
  if (row >= a.rows) return;
  const uint n0 = tg.x * 128u + 4u * lane;
  const ulong routes = ulong(row) * a.topk;
  const uint order = simd_broadcast(lane == 0u ? exl3_epi_route_order(ids + routes, a.topk, a.experts) : 0u, 0u);
  const uint limit = min(a.topk, 8u);
  float4 acc = float4(0.0f);
  const uint slot0 = (limit > 0u) ? (order & 0xfu) : 0xfu;
  if (slot0 != 0xfu) {
    const ulong pair0 = routes + slot0;
    float4 cur_raw = *(device const float4*)(sums + ulong(inv_pos[pair0]) * a.hidden + n0);
    uint cur_id = ids[pair0];
    float cur_w = gammas[pair0];
    for (uint rank = 0u; rank < limit; ++rank) {
      const uint next_slot = (rank + 1u < limit) ? ((order >> (4u * (rank + 1u))) & 0xfu) : 0xfu;
      float4 next_raw = float4(0.0f);
      uint next_id = 0u;
      float next_w = 0.0f;
      if (next_slot != 0xfu) {
        const ulong next_pair = routes + next_slot;
        next_raw = *(device const float4*)(sums + ulong(inv_pos[next_pair]) * a.hidden + n0);
        next_id = ids[next_pair];
        next_w = gammas[next_pair];
      }
      const device TfExl3Expert* d = desc + cur_id;
      const float4 v = exl3_vec4_hadamard4(cur_raw, lane);
      const device ushort* sv = d->sv;
      const uint signs = d->sv_signs, hb = d->has_bias;
      const device half* bias = d->bias;
      TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
        const float o = exl3_epi_term(v[j], sv, n0 + j, signs, bias, hb);
        acc[j] += float(bfloat(o)) * cur_w;
      }
      if (next_slot == 0xfu) break;
      cur_raw = next_raw;
      cur_id = next_id;
      cur_w = next_w;
    }
  }
  *(device bfloat4*)(out + ulong(row) * a.hidden + n0) = bfloat4(bfloat(acc.x), bfloat(acc.y), bfloat(acc.z), bfloat(acc.w));
}

#endif
