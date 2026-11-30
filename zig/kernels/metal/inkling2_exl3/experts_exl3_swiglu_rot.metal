// Fused SwiGLU + down rotate_in epilogue (TF_INK_EXL3_FUSE_SWIGLU_ROT): bit-exact to units_swiglu + rotate_in(down).
#if TF_INK_EXL3_FUSE_SWIGLU_ROT

// Down rotate_in on 128 bf16 values under contract(fast), matching exl3_projection.metal::tf_exl3_rotate_in.
#pragma METAL fp contract(fast)
inline void exl3_epi_rotate_in(const threadgroup ushort* act_bf, const device ushort* scales,
                               uint signs, device half* rotated, ulong row_off, uint base, uint lane) {
  float v[4];
  for (uint j = 0; j < 4; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = as_type<float>(uint(act_bf[lane + 32u * j]) << 16) * tf_exl3_scale(scales, k, signs);
  }
  tf_exl3_hadamard(v, lane);
  for (uint j = 0; j < 4; ++j)
    rotated[row_off + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
}
#pragma METAL fp contract(off)

// Two simdgroups per (pair, 128-wide inter tile): gate/up rotate_out, SwiGLU to bf16, then down rotate_in to half.
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_exl3_units_swiglu_rot(
    device const float* sums_g [[buffer(0)]], device const float* sums_u [[buffer(1)]],
    const device TfExl3Expert* desc_g [[buffer(2)]], const device TfExl3Expert* desc_u [[buffer(3)]],
    const device TfExl3Expert* desc_d [[buffer(4)]], const device uint* ids [[buffer(5)]],
    device half* down_x [[buffer(6)]], constant Exl3EpiSwigluArgs& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pair = tg.y, base = tg.x * 128u;
  const uint expert = ids[pair];
  const device TfExl3Expert* d = (sg == 0u ? desc_g : desc_u) + expert;
  const device float* sums = sg == 0u ? sums_g : sums_u;
  threadgroup float rot[2][128];
  threadgroup ushort act_bf[128];
  float v[4];
  for (uint j = 0; j < 4; ++j) v[j] = sums[ulong(pair) * a.inter + base + lane + 32u * j];
  tf_exl3_hadamard(v, lane);
  for (uint j = 0; j < 4; ++j) {
    const uint n = base + lane + 32u * j;
    rot[sg][lane + 32u * j] = exl3_epi_term(v[j], d->sv, n, d->sv_signs, d->bias, d->has_bias);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = t; c < 128u; c += 64u) {
    const bfloat bf = bfloat(exl3_epi_swiglu(float(bfloat(rot[0][c])), float(bfloat(rot[1][c])), a.gate_cap, a.up_cap));
    act_bf[c] = as_type<ushort>(bf);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  const device TfExl3Expert* dd = desc_d + expert;
  exl3_epi_rotate_in(act_bf, dd->su, dd->su_signs, down_x, ulong(pair) * a.inter, base, lane);
}

#endif
