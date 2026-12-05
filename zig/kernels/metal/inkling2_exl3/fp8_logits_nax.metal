// Native Block-FP8 NAX logits and raw unembed kernels (0-ULP FP32 exact, after fp8_matmul_nax.metal).

template <uint NSG_M, uint NSG_K, bool ROWS8, bool PREFETCH>
inline void ink_fp8_nax_logits_u4(const device bfloat* X, const device uchar* W, const device uchar* S,
                                  device float* logits_out, device float* part_vals, device uint* part_ids,
                                  device bfloat* raw_out, constant InkFp8LogitsArgs& a, uint2 tg, uint sg,
                                  uint lane, threadgroup float* tg_part) {
  constexpr uint M_BAND_ROWS = ROWS8 ? 8u : 16u;
  constexpr uint TG_ROWS = NSG_M * M_BAND_ROWS;
  const uint row0 = tg.y * TG_ROWS, o_sg = tg.x * 32u;
  if (row0 >= a.rows || o_sg >= a.vocab) return;
  const uint rows_rem = min(a.rows - row0, TG_ROWS), n_rem = min(a.vocab - o_sg, 32u);
  const short2 home = tfp::frag_home(ushort(lane));
  tfp::frag<float> tot_lo[1], tot_hi[1];
  ink_fp8_nax_accum_u4<NSG_M, 1u, NSG_K, ROWS8, PREFETCH>(
      X + ulong(row0) * a.k, W, S, rows_rem, a.vocab, a.k, a.kb, a.row_block, a.scale_dtype,
      a.k, o_sg, sg, lane, home, tg_part, tot_lo, tot_hi);
  const uint sg_m = (NSG_M == 1u) ? 0u : (sg / NSG_K);
  const uint sg_k = (NSG_M == 1u) ? sg : (sg % NSG_K);
  if (sg_k != 0u) return;
  const uint m_row0 = sg_m * M_BAND_ROWS;
  if (m_row0 >= rows_rem) return;
  const uint m_rows_rem = min(rows_rem - m_row0, M_BAND_ROWS);
  if ((a.flags & 4u) != 0u) {
    ink_fp8_store_bands<1u, ROWS8>(tot_lo, tot_hi, raw_out + ulong(row0 + m_row0) * a.vocab + o_sg, a.vocab, m_rows_rem, n_rem, home);
    return;
  }
  constexpr uint NQ = ROWS8 ? 1u : 2u;
  TF_UNROLL for (uint q = 0u; q < NQ; ++q) {
    const uint row = row0 + m_row0 + uint(home.y) + q * 8u;
    float bv = 0.0f;
    uint bid = 0xffffffffu;
    if (row < a.rows) {
      TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
        const short e = short(q * 4u + j);
        const uint col_lo = o_sg + uint(home.x) + j;
        if (col_lo < a.vocab) {
          const float v = ink_fp8_cap(float(bfloat(tot_lo[0][e])), a.softcap);
          if ((a.flags & 1u) != 0u) logits_out[ulong(row) * a.vocab + col_lo] = v;
          if ((a.flags & 2u) != 0u && ink_fp8_argmax_better(v, col_lo, bv, bid)) { bv = v; bid = col_lo; }
        }
        const uint col_hi = col_lo + 16u;
        if (col_hi < a.vocab) {
          const float v = ink_fp8_cap(float(bfloat(tot_hi[0][e])), a.softcap);
          if ((a.flags & 1u) != 0u) logits_out[ulong(row) * a.vocab + col_hi] = v;
          if ((a.flags & 2u) != 0u && ink_fp8_argmax_better(v, col_hi, bv, bid)) { bv = v; bid = col_hi; }
        }
      }
    }
    if ((a.flags & 2u) != 0u) {
      for (ushort d = 1u; d <= 8u; d <<= 3u) {
        const float ov = simd_shuffle_xor(bv, d);
        const uint oid = simd_shuffle_xor(bid, d);
        if (ink_fp8_argmax_better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
      }
      if ((lane & 9u) == 0u && row < a.rows) {
        const ulong idx = ulong(row) * a.part_stride + tg.x;
        part_vals[idx] = bv;
        part_ids[idx] = bid;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_logits_nax_r8(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* logits_out [[buffer(3)]],
    device float* part_vals [[buffer(4)]], device uint* part_ids [[buffer(5)]],
    device bfloat* raw_out [[buffer(6)]], constant InkFp8LogitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[5 * 256];
  ink_fp8_nax_logits_u4<1u, 6u, true, true>(X, W, S, logits_out, part_vals, part_ids, raw_out, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_logits_nax_r16(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* logits_out [[buffer(3)]],
    device float* part_vals [[buffer(4)]], device uint* part_ids [[buffer(5)]],
    device bfloat* raw_out [[buffer(6)]], constant InkFp8LogitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[3 * 512];
  ink_fp8_nax_logits_u4<1u, 4u, false, false>(X, W, S, logits_out, part_vals, part_ids, raw_out, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_logits_nax_r32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* logits_out [[buffer(3)]],
    device float* part_vals [[buffer(4)]], device uint* part_ids [[buffer(5)]],
    device bfloat* raw_out [[buffer(6)]], constant InkFp8LogitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[2 * 2 * 512];
  ink_fp8_nax_logits_u4<2u, 3u, false, false>(X, W, S, logits_out, part_vals, part_ids, raw_out, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_logits_nax_r64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* logits_out [[buffer(3)]],
    device float* part_vals [[buffer(4)]], device uint* part_ids [[buffer(5)]],
    device bfloat* raw_out [[buffer(6)]], constant InkFp8LogitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup bfloat tg_w[64 * 136];
  const uint row0 = tg.y * 64u, o_sg = tg.x * 64u;
  if (row0 >= a.rows || o_sg >= a.vocab) return;
  const uint rows_rem = min(a.rows - row0, 64u), n_rem = min(a.vocab - o_sg, 64u);
  constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(row0) * a.k), dextents<int32_t, 2>(int(a.k), int(rows_rem)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(tg_w, dextents<int32_t, 2>(136, 64));
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  ink_fp8_nax_accum_pf<64, false>(
      X + ulong(row0) * a.k, W, S, rows_rem, a.vocab, a.k, a.kb, a.row_block, a.scale_dtype,
      a.k, o_sg, sg, lane, tg_w, tot);
  if ((a.flags & 4u) != 0u) {
    ink_fp8_store_coop(tot, raw_out + ulong(row0) * a.vocab + o_sg, a.vocab, rows_rem, n_rem);
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* sc_tg = reinterpret_cast<threadgroup float*>(tg_w);
  TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < rows_rem && c < n_rem) {
        const float v = ink_fp8_cap(float(bfloat(tot[i])), a.softcap);
        if ((a.flags & 1u) != 0u) logits_out[ulong(row0 + r) * a.vocab + o_sg + c] = v;
        if ((a.flags & 2u) != 0u) sc_tg[r * 64u + c] = v;
      }
    }
  }
  if ((a.flags & 2u) != 0u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32u + lane;
    if (tid < rows_rem) {
      float bv = 0.0f;
      uint bid = 0xffffffffu;
      for (uint c = 0u; c < n_rem; ++c) {
        const float v = sc_tg[tid * 64u + c];
        if (ink_fp8_argmax_better(v, o_sg + c, bv, bid)) { bv = v; bid = o_sg + c; }
      }
      const ulong idx = ulong(row0 + tid) * a.part_stride + tg.x;
      part_vals[idx] = bv;
      part_ids[idx] = bid;
    }
  }
}
