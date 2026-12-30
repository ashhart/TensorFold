// Metal 4.1 native half x metal_fp8_e4m3_format NAX logits kernels for Inkling 2 Mini (0-ULP exact fallback).
#if defined(TF_HAS_FP8_NAX41)

// Cold exact FP32 logits + softcap30 + argmax fallback for one 32-column tile.
[[clang::noinline]]
inline void ink_fp8_nax41_logits_exact32(
    const device ushort* Xr, const device uchar* W, const device uchar* S,
    device float* logits_out, device float* part_vals, device uint* part_ids, device bfloat* raw_out,
    constant InkFp8LogitsArgs& a, uint row0, uint nr, uint o_sg, uint part_x, uint lane) {
  const uint col = o_sg + lane;
  const bool valid = (col < a.vocab);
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
      if ((a.flags & 4u) != 0u) {
        raw_out[ulong(row0 + r) * a.vocab + col] = bfloat(acc);
        continue;
      }
    }
    if ((a.flags & 4u) != 0u) continue;
    float bv = valid ? ink_fp8_cap(float(bfloat(acc)), a.softcap) : 0.0f;
    uint bid = valid ? col : 0xffffffffu;
    if (valid && (a.flags & 1u) != 0u) logits_out[ulong(row0 + r) * a.vocab + col] = bv;
    if ((a.flags & 2u) != 0u) {
      for (ushort d = 16u; d > 0u; d >>= 1u) {
        const float ov = simd_shuffle_xor(bv, d);
        const uint oid = simd_shuffle_xor(bid, d);
        if (ink_fp8_argmax_better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
      }
      if (lane == 0u) {
        const ulong idx = ulong(row0 + r) * a.part_stride + part_x;
        part_vals[idx] = bv;
        part_ids[idx] = bid;
      }
    }
  }
}

template <int MT_EFF, uint SG_COUNT>
inline void ink_fp8_nax41_logits_rows(
    const device bfloat* X, const device uchar* W, const device uchar* S,
    device float* logits_out, device float* part_vals, device uint* part_ids, device bfloat* raw_out,
    constant InkFp8LogitsArgs& a, uint2 tg, uint sg, uint lane,
    threadgroup float* red) {
  using namespace mpp::tensor_ops;
  constexpr int MT_DESC = (MT_EFF <= 16) ? 16 : 32;
  constexpr uint RH = 8u;
  const uint row0 = (tg.y * SG_COUNT + sg) * uint(MT_EFF), o_sg = tg.x * 32u;
  if (row0 >= a.rows || o_sg >= a.vocab) return;
  const uint nr = min(uint(MT_EFF), a.rows - row0);
  const device ushort* Xr = reinterpret_cast<const device ushort*>(X + ulong(row0) * a.k);

  if (a.row_block == 128u && o_sg + 32u <= a.vocab) {
    constexpr auto d_mac = matmul2d_descriptor(MT_DESC, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_mac, execution_simdgroup> op;
    auto lt_t = op.template get_left_input_cooperative_tensor<half, metal_fp8_e4m3_format, float>();
    using LtT = metal::remove_addrspace_t<decltype(lt_t)>;
    using WtT = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
    auto tot = op.template get_destination_cooperative_tensor<LtT, WtT, float>();
    if (tf_fp8nax41::accum_block128_contig<MT_DESC, 32>(Xr, a.k, W, S, nr, o_sg, a.k, a.kb, a.scale_dtype, tot)) {
      threadgroup float* sg_buf = red + sg * RH * 32u;
      for (uint rb = 0u; rb < nr; rb += RH) {
        const uint bnr = min(RH, nr - rb);
        tf_fp8nax41::scatter_rows_to_tg<32u>(tot, sg_buf, rb, bnr);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint lr = 0u; lr < bnr; ++lr) {
          const float sum = sg_buf[lr * 32u + lane];
          const uint row = row0 + rb + lr, col = o_sg + lane;
          if ((a.flags & 4u) != 0u) {
            raw_out[ulong(row) * a.vocab + col] = bfloat(sum);
            continue;
          }
          float bv = ink_fp8_cap(float(bfloat(sum)), a.softcap);
          uint bid = col;
          if ((a.flags & 1u) != 0u) logits_out[ulong(row) * a.vocab + col] = bv;
          if ((a.flags & 2u) != 0u) {
            for (ushort d = 16u; d > 0u; d >>= 1u) {
              const float ov = simd_shuffle_xor(bv, d);
              const uint oid = simd_shuffle_xor(bid, d);
              if (ink_fp8_argmax_better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
            }
            if (lane == 0u) {
              const ulong idx = ulong(row) * a.part_stride + tg.x;
              part_vals[idx] = bv;
              part_ids[idx] = bid;
            }
          }
        }
        if (rb + RH < nr) simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      return;
    }
  }
  ink_fp8_nax41_logits_exact32(Xr, W, S, logits_out, part_vals, part_ids, raw_out, a, row0, nr, o_sg, tg.x, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_fp8_logits_nax41_r8(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* logits_out [[buffer(3)]],
    device float* part_vals [[buffer(4)]], device uint* part_ids [[buffer(5)]],
    device bfloat* raw_out [[buffer(6)]], constant InkFp8LogitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[1 * 8 * 32];
  ink_fp8_nax41_logits_rows<8, 1u>(X, W, S, logits_out, part_vals, part_ids, raw_out, a, tg, sg, lane, red);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_fp8_logits_nax41_r16(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* logits_out [[buffer(3)]],
    device float* part_vals [[buffer(4)]], device uint* part_ids [[buffer(5)]],
    device bfloat* raw_out [[buffer(6)]], constant InkFp8LogitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[1 * 8 * 32];
  ink_fp8_nax41_logits_rows<16, 1u>(X, W, S, logits_out, part_vals, part_ids, raw_out, a, tg, sg, lane, red);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void tf_ink2_fp8_logits_nax41_r32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* logits_out [[buffer(3)]],
    device float* part_vals [[buffer(4)]], device uint* part_ids [[buffer(5)]],
    device bfloat* raw_out [[buffer(6)]], constant InkFp8LogitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[2 * 8 * 32];
  ink_fp8_nax41_logits_rows<16, 2u>(X, W, S, logits_out, part_vals, part_ids, raw_out, a, tg, sg, lane, red);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_logits_nax41_r64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* logits_out [[buffer(3)]],
    device float* part_vals [[buffer(4)]], device uint* part_ids [[buffer(5)]],
    device bfloat* raw_out [[buffer(6)]], constant InkFp8LogitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup float sc_tg[32 * 64];
  const uint row0_tg = tg.y * 64u, o_tg = tg.x * 64u;
  if (row0_tg >= a.rows || o_tg >= a.vocab) return;
  const uint sg_m = sg >> 1u, sg_n = sg & 1u;
  const uint row0 = row0_tg + sg_m * 32u, o_sg = o_tg + sg_n * 32u;
  const uint nr = (row0 < a.rows) ? min(32u, a.rows - row0) : 0u;
  const uint n_rem_tg = min(64u, a.vocab - o_tg);
  constexpr auto d_mac = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mac, execution_simdgroup> op;
  auto lt_t = op.template get_left_input_cooperative_tensor<half, metal_fp8_e4m3_format, float>();
  using LtT = metal::remove_addrspace_t<decltype(lt_t)>;
  using WtT = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
  auto tot = op.template get_destination_cooperative_tensor<LtT, WtT, float>();
  bool ok = false;
  if (nr > 0u && a.row_block == 128u && o_sg + 32u <= a.vocab) {
    const device ushort* Xr = reinterpret_cast<const device ushort*>(X + ulong(row0) * a.k);
    ok = tf_fp8nax41::accum_block128_contig<32, 32>(Xr, a.k, W, S, nr, o_sg, a.k, a.kb, a.scale_dtype, tot);
  }
  if ((a.flags & 4u) != 0u) {
    if (nr > 0u && o_sg < a.vocab) {
      if (ok) {
        tf_fp8nax41::store_coop_bf16<32, 32>(tot, raw_out, a.vocab, row0, nr, o_sg, a.vocab);
      } else {
        const device ushort* Xr = reinterpret_cast<const device ushort*>(X + ulong(row0) * a.k);
        tf_fp8nax41::exact_tile_contig_bf16<32u>(
            Xr, a.k, W, S, raw_out + ulong(row0) * a.vocab, a.vocab, nr, o_sg, a.vocab, a.k, a.kb, a.row_block, a.scale_dtype, lane);
      }
    }
    return;
  }
  const uint tid = sg * 32u + lane;
  for (uint mb = 0u; mb < 2u; ++mb) {
    const uint m_row0 = row0_tg + mb * 32u;
    if (m_row0 >= a.rows) break;
    const uint m_nr = min(32u, a.rows - m_row0);
    if (sg_m == mb && o_sg < a.vocab) {
      if (ok) {
        TF_UNROLL for (ushort i = 0u; i < tot.get_capacity(); ++i) {
          if (!tot.is_valid_element(i)) continue;
          auto idx = tot.get_multidimensional_index(i);
          const uint rr = uint(idx[1]), cc = sg_n * 32u + uint(idx[0]);
          if (rr < m_nr && cc < n_rem_tg) {
            const float v = ink_fp8_cap(float(bfloat(tot[i])), a.softcap);
            if ((a.flags & 1u) != 0u) logits_out[ulong(m_row0 + rr) * a.vocab + o_tg + cc] = v;
            if ((a.flags & 2u) != 0u) sc_tg[rr * 64u + cc] = v;
          }
        }
      } else {
        const uint col = o_sg + lane;
        const bool valid = (col < a.vocab);
        const device ushort* Xr = reinterpret_cast<const device ushort*>(X + ulong(m_row0) * a.k);
        const device uchar* wr = valid ? (W + ulong(col) * a.k) : nullptr;
        const ulong s_row = valid ? (ulong(col / a.row_block) * a.kb) : 0ul;
        for (uint rr = 0u; rr < m_nr; ++rr) {
          if (!valid) continue;
          const device ushort* xr = Xr + ulong(rr) * a.k;
          float acc = 0.0f;
          for (uint cb = 0u; cb < a.kb; ++cb) {
            const float sc = tf_fp8nax41::read_scale(S, a.scale_dtype, s_row + cb);
            float ba = 0.0f;
            const uint k0 = cb * 128u;
            for (uint k = 0u; k < 128u; ++k) ba = fma(float(as_type<bfloat>(xr[k0 + k])), tf_fp8nax41::decode_e4m3(wr[k0 + k]), ba);
            acc = fma(sc, ba, acc);
          }
          const float v = ink_fp8_cap(float(bfloat(acc)), a.softcap);
          if ((a.flags & 1u) != 0u) logits_out[ulong(m_row0 + rr) * a.vocab + col] = v;
          if ((a.flags & 2u) != 0u) sc_tg[rr * 64u + sg_n * 32u + lane] = v;
        }
      }
    }
    if ((a.flags & 2u) != 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < m_nr) {
        float bv = 0.0f;
        uint bid = 0xffffffffu;
        for (uint c = 0u; c < n_rem_tg; ++c) {
          const float v = sc_tg[tid * 64u + c];
          if (ink_fp8_argmax_better(v, o_tg + c, bv, bid)) { bv = v; bid = o_tg + c; }
        }
        const ulong idx = ulong(m_row0 + tid) * a.part_stride + tg.x;
        part_vals[idx] = bv;
        part_ids[idx] = bid;
      }
      if (mb == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

#endif
