inline uint sioq_load_sg_word(const device uint* sg_ptr, uint nw, ushort lane, uint wi) {
  const uint q4 = nw & ~3u;
  if (wi < q4) return sg_ptr[((wi & ~3u) << 5u) + uint(lane) * 4u + (wi & 3u)];
  const uint q2 = nw & ~1u;
  if (wi < q2) return sg_ptr[(q4 << 5u) + uint(lane) * 2u + (wi - q4)];
  return sg_ptr[(q2 << 5u) + uint(lane)];
}

// Zero-branch, zero-spill CPT_LUT12 tiled MMA (BM=16, BN=32/sg, BK=16) with compile-time bit offsets!
template <uint NW, uint P0, uint P1, uint P2, uint P3>
inline void trellis_ring128_mma_lut12(
    const device uint* sg_ptr,
    const threadgroup half (&tg_x)[16][136],
    threadgroup half (&tg_w)[16][36],
    const device half* cpt_lut12,
    ushort lane,
    bool do_m1,
    half sc_h,
    thread simdgroup_matrix<float, 8, 8> (&acc)[2][4])
{
  uint w[NW];
  uint off = 0u;
  #pragma clang loop unroll(full)
  for (uint s = 0u; s < NW / 4u; ++s) {
    uint4 v = *(const device uint4*)(sg_ptr + off + uint(lane) * 4u);
    w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
    w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    off += 128u;
  }
  if ((NW & 2u) != 0u) {
    uint2 v = *(const device uint2*)(sg_ptr + off + uint(lane) * 2u);
    w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
    off += 64u;
  }
  if ((NW & 1u) != 0u) {
    w[NW - 1u] = sg_ptr[off + uint(lane)];
  }
  constexpr uint TOTAL_BITS = NW * 32u;
  constexpr uint STEP4 = P0 + P1 + P2 + P3;
  constexpr uint P[4] = { P0, P1, P2, P3 };
  #pragma clang loop unroll(full)
  for (uint kg = 0u; kg < 8u; ++kg) {
    #pragma clang loop unroll(full)
    for (uint gd = 0u; gd < 4u; ++gd) {
      uint base_eb = (kg * 4u + gd) * STEP4;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        base_eb += P[j];
        const uint bp = TOTAL_BITS - base_eb;
        const uint wi = bp >> 5u;
        const uint bo = bp & 31u;
        uint val = w[wi] >> bo;
        if (bo > 20u) {
          const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
          val |= w[wi1] << (32u - bo);
        }
        tg_w[gd * 4u + j][lane] = cpt_lut12[val & 4095u] * sc_h;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint k0 = kg * 16u;
    #pragma clang loop unroll(full)
    for (uint kk = 0u; kk < 2u; ++kk) {
      simdgroup_matrix<half, 8, 8> ma0, ma1;
      simdgroup_load(ma0, &tg_x[0][k0 + kk * 8u], 136u, ulong2(0, 0), false);
      if (do_m1) simdgroup_load(ma1, &tg_x[8][k0 + kk * 8u], 136u, ulong2(0, 0), false);
      #pragma clang loop unroll(full)
      for (uint ni = 0u; ni < 4u; ++ni) {
        simdgroup_matrix<half, 8, 8> mb;
        simdgroup_load(mb, &tg_w[kk * 8u][ni * 8u], 36u, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc[0][ni], ma0, mb, acc[0][ni]);
        if (do_m1) simdgroup_multiply_accumulate(acc[1][ni], ma1, mb, acc[1][ni]);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Generic fallback tiled MMA (POP25 / CPT-I8 / CPT-FP8 / CPT-16 / arbitrary rate_q4).
inline void trellis_ring128_mma_generic(
    const device uint* sg_ptr,
    const threadgroup half (&tg_x)[16][136],
    threadgroup half (&tg_w)[16][36],
    const device half* cpt_lut12,
    uint nw,
    uint s_bits,
    uint cb,
    ushort lane,
    bool do_m1,
    half sc_h,
    thread simdgroup_matrix<float, 8, 8> (&acc)[2][4],
    bool allow_lut12 = true)
{
  uchar pat[4];
  sioq_rate_pat(nw, pat);
  const uint p0 = pat[0], p1 = pat[1], p2 = pat[2], p3 = pat[3];
  const uint total_bits = nw * 32u;
  const uint s_mask = (1u << s_bits) - 1u;
  const uint shift_up = 16u - s_bits;
  const bool use_lut12 = ((cb == 1u || cb == 2u) && s_bits == 12u && allow_lut12);
  const bool is_cpt = (cb == 1u);
  const bool is_fp8 = (cb == 2u);
  const uint q4 = nw & ~3u;

  uint cur_blk = 0xFFFFFFFFu;
  uint4 blk = uint4(0u);
  uint cur_wi = nw - 1u;
  uint w_hi = sg_ptr[uint(lane) * 4u];
  uint w_lo;
  if (cur_wi < q4) {
    cur_blk = cur_wi >> 2u;
    blk = *(const device uint4*)(sg_ptr + (cur_blk << 7u) + uint(lane) * 4u);
    const uint r = cur_wi & 3u;
    w_lo = (r == 3u) ? blk.w : ((r == 2u) ? blk.z : ((r == 1u) ? blk.y : blk.x));
  } else {
    w_lo = sioq_load_sg_word(sg_ptr, nw, lane, cur_wi);
  }
  uint end_bit = 0u;

  for (uint kg = 0u; kg < 8u; ++kg) {
    for (uint gd = 0u; gd < 4u; ++gd) {
      const uint ps[4] = { p0, p1, p2, p3 };
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        end_bit += ps[j];
        const uint bp = total_bits - end_bit;
        const uint wi = bp >> 5u;
        const uint bo = bp & 31u;
        if (wi != cur_wi) {
          w_hi = w_lo;
          cur_wi = wi;
          if (wi < q4) {
            const uint b = wi >> 2u;
            if (b != cur_blk) {
              cur_blk = b;
              blk = *(const device uint4*)(sg_ptr + (b << 7u) + uint(lane) * 4u);
            }
            const uint r = wi & 3u;
            w_lo = (r == 3u) ? blk.w : ((r == 2u) ? blk.z : ((r == 1u) ? blk.y : blk.x));
          } else {
            w_lo = sioq_load_sg_word(sg_ptr, nw, lane, wi);
          }
        }
        uint val = w_lo >> bo;
        if (bo + s_bits > 32u) val |= w_hi << (32u - bo);
        if (use_lut12) {
          tg_w[gd * 4u + j][lane] = cpt_lut12[val & 4095u] * sc_h;
        } else {
          const ushort st16 = ushort((val & s_mask) << shift_up);
          const half wh = is_fp8 ? sioq_cpt_fp8(st16) : half(is_cpt ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16));
          tg_w[gd * 4u + j][lane] = wh * sc_h;
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint k0 = kg * 16u;
    #pragma clang loop unroll(full)
    for (uint kk = 0u; kk < 2u; ++kk) {
      simdgroup_matrix<half, 8, 8> ma0, ma1;
      simdgroup_load(ma0, &tg_x[0][k0 + kk * 8u], 136u, ulong2(0, 0), false);
      if (do_m1) simdgroup_load(ma1, &tg_x[8][k0 + kk * 8u], 136u, ulong2(0, 0), false);
      #pragma clang loop unroll(full)
      for (uint ni = 0u; ni < 4u; ++ni) {
        simdgroup_matrix<half, 8, 8> mb;
        simdgroup_load(mb, &tg_w[kk * 8u][ni * 8u], 36u, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc[0][ni], ma0, mb, acc[0][ni]);
        if (do_m1) simdgroup_multiply_accumulate(acc[1][ni], ma1, mb, acc[1][ni]);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline void trellis_ring128_mma_tile(
    const device uint* sg_ptr,
    const threadgroup half (&tg_x)[16][136],
    threadgroup half (&tg_w)[16][36],
    const device half* cpt_lut12,
    uint nw,
    uint s_bits,
    uint cb,
    ushort lane,
    bool do_m1,
    half sc_h,
    thread simdgroup_matrix<float, 8, 8> (&acc)[2][4],
    bool allow_lut12 = true)
{
  if ((cb == 1u || cb == 2u) && s_bits == 12u && allow_lut12) {
    switch (nw) {
      case  8u: trellis_ring128_mma_lut12< 8u, 2u, 2u, 2u, 2u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
      case  9u: trellis_ring128_mma_lut12< 9u, 2u, 2u, 2u, 3u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
      case 10u: trellis_ring128_mma_lut12<10u, 2u, 3u, 2u, 3u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
      case 11u: trellis_ring128_mma_lut12<11u, 2u, 3u, 3u, 3u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
      case 12u: trellis_ring128_mma_lut12<12u, 3u, 3u, 3u, 3u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
      case 13u: trellis_ring128_mma_lut12<13u, 3u, 3u, 3u, 4u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
      case 14u: trellis_ring128_mma_lut12<14u, 3u, 4u, 3u, 4u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
      case 16u: trellis_ring128_mma_lut12<16u, 4u, 4u, 4u, 4u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
      default: break;
    }
  }
  trellis_ring128_mma_generic(sg_ptr, tg_x, tg_w, cpt_lut12, nw, s_bits, cb, lane, do_m1, sc_h, acc, allow_lut12);
}
