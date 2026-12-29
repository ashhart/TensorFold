// Dory 1.0 Metal 4.1 native half x metal_fp8_e4m3_format NAX fused LM head (0-ULP exact fallback).
#if defined(TF_HAS_FP8_NAX41)

// Cold exact FP32 fallback for a 32-column Dory LM head tile with logit_eff scaling and greedy argmax.
[[clang::noinline]]
inline void dory_fp8_nax41_head_exact32(
    const device ushort* Xr, const device uchar* W, const device uchar* S, const device float* logit_eff,
    device float* logits_out, device float* part_vals, device uint* part_ids,
    constant DoryFp8HeadArgs& a, uint row0, uint nr, uint o_sg, uint part_x, uint lane) {
  const uint col = o_sg + lane;
  const bool valid = (col < a.vocab);
  const float le = valid ? logit_eff[col] : 0.0f;
  const device uchar* wr = valid ? (W + ulong(col) * a.k) : nullptr;
  const ulong s_row = valid ? (ulong(col / a.row_block) * a.kb) : 0ul;
  for (uint r = 0u; r < nr; ++r) {
    const device ushort* xr = Xr + ulong(r) * a.k;
    float acc = 0.0f;
    if (valid) {
      for (uint cb = 0u; cb < a.kb; ++cb) {
        const float sc = tf_fp8nax41::read_scale(S, a.scale_dtype, s_row + cb);
        float ba = 0.0f;
        const uint k0 = cb * 128u;
        for (uint k = 0u; k < 128u; ++k) ba = fma(float(as_type<bfloat>(xr[k0 + k])), tf_fp8nax41::decode_e4m3(wr[k0 + k]), ba);
        acc = fma(sc, ba, acc);
      }
    }
    float bv = valid ? (float(bfloat(acc)) * le) : 0.0f;
    uint bid = valid ? col : 0xffffffffu;
    if (valid && (a.flags & 1u) != 0u) logits_out[ulong(row0 + r) * a.vocab + col] = bv;
    if ((a.flags & 2u) != 0u) {
      for (ushort d = 16u; d > 0u; d >>= 1u) {
        const float ov = simd_shuffle_xor(bv, d);
        const uint oid = simd_shuffle_xor(bid, d);
        if (dory_fp8_argmax_better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
      }
      if (lane == 0u) {
        const ulong idx = ulong(row0 + r) * a.part_stride + part_x;
        part_vals[idx] = bv;
        part_ids[idx] = bid;
      }
    }
  }
}

// Each simdgroup owns disjoint rows and folds all K blocks in ascending order.
template <uint TILE_ROWS, uint SG_ROWS>
inline void dory_fp8_nax41_head(
    const device bfloat* X, const device uchar* W, const device uchar* S, const device float* logit_eff,
    device float* logits_out, device float* part_vals, device uint* part_ids,
    constant DoryFp8HeadArgs& a, uint2 tg, uint sg, uint lane, threadgroup float* red) {
  constexpr int MT_DESC = (SG_ROWS <= 16u) ? 16 : 32;
  using namespace mpp::tensor_ops;
  const uint row0 = tg.y * TILE_ROWS + sg * SG_ROWS, o_sg = tg.x * 32u;
  if (row0 >= a.rows || o_sg >= a.vocab) return;
  const uint nr = min(uint(SG_ROWS), a.rows - row0);
  const device ushort* Xr = reinterpret_cast<const device ushort*>(X + ulong(row0) * a.k);

  if (a.row_block == 128u && o_sg + 32u <= a.vocab) {
    constexpr auto d_mac = matmul2d_descriptor(MT_DESC, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_mac, execution_simdgroup> op;
    auto lt_t = op.template get_left_input_cooperative_tensor<half, metal_fp8_e4m3_format, float>();
    using LtT = metal::remove_addrspace_t<decltype(lt_t)>;
    using WtT = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
    auto tot = op.template get_destination_cooperative_tensor<LtT, WtT, float>();
    if (tf_fp8nax41::accum_block128_contig<MT_DESC, 32>(Xr, a.k, W, S, nr, o_sg, a.k, a.kb, a.scale_dtype, tot)) {
      const uint col = o_sg + lane;
      const float le = logit_eff[col];
      threadgroup float* sg_buf = red + sg * 16u * 32u;
      for (uint rb = 0u; rb < nr; rb += 16u) {
        const uint bnr = min(16u, nr - rb);
        tf_fp8nax41::scatter_rows_to_tg<32u>(tot, sg_buf, rb, bnr);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint lr = 0u; lr < bnr; ++lr) {
          const uint row = row0 + rb + lr;
          float bv = float(bfloat(sg_buf[lr * 32u + lane])) * le;
          uint bid = col;
          if ((a.flags & 1u) != 0u) logits_out[ulong(row) * a.vocab + col] = bv;
          if ((a.flags & 2u) != 0u) {
            for (ushort d = 16u; d > 0u; d >>= 1u) {
              const float ov = simd_shuffle_xor(bv, d);
              const uint oid = simd_shuffle_xor(bid, d);
              if (dory_fp8_argmax_better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
            }
            if (lane == 0u) {
              const ulong idx = ulong(row) * a.part_stride + tg.x;
              part_vals[idx] = bv;
              part_ids[idx] = bid;
            }
          }
        }
        if (rb + 16u < nr) simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      return;
    }
  }
  dory_fp8_nax41_head_exact32(Xr, W, S, logit_eff, logits_out, part_vals, part_ids, a, row0, nr, o_sg, tg.x, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dory_fp8_head_nax41_r8(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], const device float* logit_eff [[buffer(3)]],
    device float* logits_out [[buffer(4)]], device float* part_vals [[buffer(5)]],
    device uint* part_ids [[buffer(6)]], constant DoryFp8HeadArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[16 * 32];
  dory_fp8_nax41_head<8, 8>(X, W, S, logit_eff, logits_out, part_vals, part_ids, a, tg, sg, lane, red);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dory_fp8_head_nax41_r16(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], const device float* logit_eff [[buffer(3)]],
    device float* logits_out [[buffer(4)]], device float* part_vals [[buffer(5)]],
    device uint* part_ids [[buffer(6)]], constant DoryFp8HeadArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[16 * 32];
  dory_fp8_nax41_head<16, 16>(X, W, S, logit_eff, logits_out, part_vals, part_ids, a, tg, sg, lane, red);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dory_fp8_head_nax41_r32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], const device float* logit_eff [[buffer(3)]],
    device float* logits_out [[buffer(4)]], device float* part_vals [[buffer(5)]],
    device uint* part_ids [[buffer(6)]], constant DoryFp8HeadArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[16 * 32];
  dory_fp8_nax41_head<32, 32>(X, W, S, logit_eff, logits_out, part_vals, part_ids, a, tg, sg, lane, red);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dory_fp8_head_nax41_r64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], const device float* logit_eff [[buffer(3)]],
    device float* logits_out [[buffer(4)]], device float* part_vals [[buffer(5)]],
    device uint* part_ids [[buffer(6)]], constant DoryFp8HeadArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[2 * 16 * 32];
  dory_fp8_nax41_head<64, 32>(X, W, S, logit_eff, logits_out, part_vals, part_ids, a, tg, sg, lane, red);
}

#endif
