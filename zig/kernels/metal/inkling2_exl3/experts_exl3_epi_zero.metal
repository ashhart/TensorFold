// Zero-TG zero-barrier EXL3 register epilogues (1-SG TF_INK_EXL3_EPI_ZERO and 4-SG TF_INK_EXL3_PREFILL_EPI_FAST).
#if TF_INK_EXL3_EPI_ZERO || TF_INK_EXL3_PREFILL_EPI_FAST

#pragma METAL fp contract(fast)
inline void exl3_epi_reg_rot_in(const thread ushort (&act_bf)[4], const device ushort* scales,
                                uint signs, device half* rotated, ulong row_off, uint base, uint lane) {
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = as_type<float>(uint(act_bf[j]) << 16) * tf_exl3_scale(scales, k, signs);
  }
  tf_exl3_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j)
    rotated[row_off + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
}
#pragma METAL fp contract(off)

__attribute__((always_inline)) inline void exl3_epi_reg_swiglu_rot(
    device const float* sums_g, device const float* sums_u,
    const device TfExl3Expert* desc_g, const device TfExl3Expert* desc_u,
    const device TfExl3Expert* desc_d, const device uint* ids,
    device half* down_x, constant Exl3EpiSwigluArgs& a,
    uint pair, uint tg_x, uint lane) {
  if (pair >= a.pairs) return;
  const uint base = tg_x * 128u;
  const uint expert = ids[pair];
  const device TfExl3Expert* dg = desc_g + expert;
  const device TfExl3Expert* du = desc_u + expert;
  const device TfExl3Expert* dd = desc_d + expert;
  const ulong row_off = ulong(pair) * a.inter;
  float vg[4], vu[4];
  for (uint j = 0u; j < 4u; ++j) vg[j] = sums_g[row_off + base + lane + 32u * j];
  tf_exl3_hadamard(vg, lane);
  for (uint j = 0u; j < 4u; ++j) vu[j] = sums_u[row_off + base + lane + 32u * j];
  tf_exl3_hadamard(vu, lane);
  ushort act_bf[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    const float rg = float(bfloat(exl3_epi_term(vg[j], dg->sv, n, dg->sv_signs, dg->bias, dg->has_bias)));
    const float ru = float(bfloat(exl3_epi_term(vu[j], du->sv, n, du->sv_signs, du->bias, du->has_bias)));
    act_bf[j] = as_type<ushort>(bfloat(exl3_epi_swiglu(rg, ru, a.gate_cap, a.up_cap)));
  }
  exl3_epi_reg_rot_in(act_bf, dd->su, dd->su_signs, down_x, row_off, base, lane);
}

__attribute__((always_inline)) inline void exl3_epi_reg_combine(
    device const float* sums, const device TfExl3Expert* desc,
    const device uint* ids, const device float* gammas,
    device bfloat* out, constant Exl3EpiCombineArgs& a,
    uint row, uint tg_x, uint lane) {
  if (row >= a.rows) return;
  const uint base = tg_x * 128u;
  const ulong routes = ulong(row) * a.topk;
  const uint order = simd_broadcast(lane == 0u ? exl3_epi_route_order(ids + routes, a.topk, a.experts) : 0u, 0u);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint rank = 0u; rank < a.topk && rank < 8u; ++rank) {
    const uint slot = (order >> (4u * rank)) & 0xfu;
    if (slot == 0xfu) break;
    const ulong pair = routes + slot;
    const device TfExl3Expert* d = desc + ids[pair];
    float v[4];
    for (uint j = 0u; j < 4u; ++j) v[j] = sums[pair * a.hidden + base + lane + 32u * j];
    tf_exl3_hadamard(v, lane);
    const float w = gammas[pair];
    for (uint j = 0u; j < 4u; ++j) {
      const uint n = base + lane + 32u * j;
      const float o = exl3_epi_term(v[j], d->sv, n, d->sv_signs, d->bias, d->has_bias);
      acc[j] += float(bfloat(o)) * w;
    }
  }
  for (uint j = 0u; j < 4u; ++j) out[ulong(row) * a.hidden + base + lane + 32u * j] = bfloat(acc[j]);
}

#if TF_INK_EXL3_EPI_ZERO
// 1 SG (32 threads) per (pair, 128-col tile), 0 B TG, 0 barriers: saturates wide Apple Silicon GPUs from rows=1.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3_units_swiglu_rot_zero(
    device const float* sums_g [[buffer(0)]], device const float* sums_u [[buffer(1)]],
    const device TfExl3Expert* desc_g [[buffer(2)]], const device TfExl3Expert* desc_u [[buffer(3)]],
    const device TfExl3Expert* desc_d [[buffer(4)]], const device uint* ids [[buffer(5)]],
    device half* down_x [[buffer(6)]], constant Exl3EpiSwigluArgs& a [[buffer(7)]],
    uint lane [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  exl3_epi_reg_swiglu_rot(sums_g, sums_u, desc_g, desc_u, desc_d, ids, down_x, a, tg.y, tg.x, lane);
}

// 1 SG (32 threads) per (row, 128-col tile), 0 B TG, 0 barriers: exact ascending-expert order in registers.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3_units_combine_zero(
    device const float* sums [[buffer(0)]], const device TfExl3Expert* desc [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* gammas [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant Exl3EpiCombineArgs& a [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  exl3_epi_reg_combine(sums, desc, ids, gammas, out, a, tg.y, tg.x, lane);
}
#endif

#if TF_INK_EXL3_PREFILL_EPI_FAST
// 4 SGs = 4 pairs per TG, 0 B TG memory, 0 barriers: gate/up rotate_out + SwiGLU + down rotate_in in registers.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_units_swiglu_rot_pfast(
    device const float* sums_g [[buffer(0)]], device const float* sums_u [[buffer(1)]],
    const device TfExl3Expert* desc_g [[buffer(2)]], const device TfExl3Expert* desc_u [[buffer(3)]],
    const device TfExl3Expert* desc_d [[buffer(4)]], const device uint* ids [[buffer(5)]],
    device half* down_x [[buffer(6)]], constant Exl3EpiSwigluArgs& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  exl3_epi_reg_swiglu_rot(sums_g, sums_u, desc_g, desc_u, desc_d, ids, down_x, a, tg.y * 4u + sg, tg.x, lane);
}

// 4 SGs = 4 rows per TG, 0 B TG memory, 0 barriers: 1 SG processes all 8 ranks in exact ascending order in registers.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_units_combine_pfast(
    device const float* sums [[buffer(0)]], const device TfExl3Expert* desc [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* gammas [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant Exl3EpiCombineArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  exl3_epi_reg_combine(sums, desc, ids, gammas, out, a, tg.y * 4u + sg, tg.x, lane);
}
#endif

#endif
