[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_dory_fp8_head_reduce_argmax(
    const device float* part_vals [[buffer(0)]],
    const device uint* part_ids [[buffer(1)]],
    constant DoryFp8HeadArgs& a [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float sm_val[32];
  threadgroup uint sm_idx[32];
  const ulong base = ulong(row) * a.part_stride;
  float bv = 0.0f;
  uint bid = 0xffffffffu;
  for (uint k = tid; k < a.part_stride; k += 1024u) {
    const float v = part_vals[base + k];
    const uint id = part_ids[base + k];
    if (dory_fp8_argmax_better(v, id, bv, bid)) { bv = v; bid = id; }
  }
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(bv, d);
    const uint oid = simd_shuffle_xor(bid, d);
    if (dory_fp8_argmax_better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) {
    sm_val[sg] = bv;
    sm_idx[sg] = bid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float fv = sm_val[lane];
    uint fid = sm_idx[lane];
    for (ushort d = 16u; d > 0u; d >>= 1u) {
      const float ov = simd_shuffle_xor(fv, d);
      const uint oid = simd_shuffle_xor(fid, d);
      if (dory_fp8_argmax_better(ov, oid, fv, fid)) { fv = ov; fid = oid; }
    }
    if (lane == 0u) out_ids[row] = fid;
  }
}
