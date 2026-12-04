
// Zero-SRAM 2D split-K=8 decode (grid = (n/32, 8) of 64 threads; reduced in tfq3_fwht_y).
template <uint BITS>
kernel void tfq3_dec_2dsk8_1_t(
    const device uint* W     [[buffer(0)]],
    const device half* scales[[buffer(1)]],
    constant Tfq3Tables* T   [[buffer(2)]],
    const device half* X_rot [[buffer(3)]],
    device float* YR_out     [[buffer(4)]],
    constant Tfq3Dims& d     [[buffer(5)]],
    uint2 gid                [[threadgroup_position_in_grid]],
    ushort sg                [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]]
) {
  uint strip = gid.x * 2u + uint(sg), kp = gid.y, n_bc = d.k >> 7;
  uint bc0 = (kp * n_bc) >> 3, bc1 = ((kp + 1u) * n_bc) >> 3;
  constexpr uint wpb = BITS * 2u;
  const device uint* w_base = W + ulong(strip) * ulong(n_bc) * wpb * 32ul;
  const device half* s_base = scales + ulong(strip >> 3) * ulong(n_bc);
  short2 home = tfq3_frag_home(lane);
  float a0, a1;
  tfq3_mv_range1<BITS>(w_base, s_base, bc0, bc1, T, X_rot, lane, home, a0, a1);
  if ((lane & 9u) == 0u) {
    ulong pbase = ulong(kp) * ulong(d.n);
    YR_out[pbase + strip * 16u + uint(home.y)]      = a0;
    YR_out[pbase + strip * 16u + uint(home.y) + 8u] = a1;
  }
}

template <uint BITS>
kernel void tfq3_dec_2dsk8_2_t(
    const device uint* W     [[buffer(0)]],
    const device half* scales[[buffer(1)]],
    constant Tfq3Tables* T   [[buffer(2)]],
    const device half* X_rot [[buffer(3)]],
    device float* YR_out     [[buffer(4)]],
    constant Tfq3Dims& d     [[buffer(5)]],
    uint2 gid                [[threadgroup_position_in_grid]],
    ushort sg                [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]]
) {
  uint strip = gid.x * 2u + uint(sg), kp = gid.y, n_bc = d.k >> 7;
  uint bc0 = (kp * n_bc) >> 3, bc1 = ((kp + 1u) * n_bc) >> 3;
  constexpr uint wpb = BITS * 2u;
  const device uint* w_base = W + ulong(strip) * ulong(n_bc) * wpb * 32ul;
  const device half* s_base = scales + ulong(strip >> 3) * ulong(n_bc);
  short2 home = tfq3_frag_home(lane);
  float2 a0, a1;
  tfq3_mv_range2<BITS>(w_base, s_base, bc0, bc1, T, X_rot, X_rot + ulong(d.k), lane, home, a0, a1);
  if ((lane & 9u) == 0u) {
    uint r = strip * 16u + uint(home.y);
    ulong pbase = ulong(kp) * 2ul * ulong(d.n);
    YR_out[pbase + r] = a0.x; YR_out[pbase + r + 8u] = a1.x;
    YR_out[pbase + ulong(d.n) + r] = a0.y; YR_out[pbase + ulong(d.n) + r + 8u] = a1.y;
  }
}

template <uint BITS>
kernel void tfq3_dec_2dsk8_4_t(
    const device uint* W     [[buffer(0)]],
    const device half* scales[[buffer(1)]],
    constant Tfq3Tables* T   [[buffer(2)]],
    const device half* X_rot [[buffer(3)]],
    device float* YR_out     [[buffer(4)]],
    constant Tfq3Dims& d     [[buffer(5)]],
    uint2 gid                [[threadgroup_position_in_grid]],
    ushort sg                [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]]
) {
  uint strip = gid.x * 2u + uint(sg), kp = gid.y, n_bc = d.k >> 7;
  uint bc0 = (kp * n_bc) >> 3, bc1 = ((kp + 1u) * n_bc) >> 3;
  constexpr uint wpb = BITS * 2u;
  const device uint* w_base = W + ulong(strip) * ulong(n_bc) * wpb * 32ul;
  const device half* s_base = scales + ulong(strip >> 3) * ulong(n_bc);
  short2 home = tfq3_frag_home(lane);
  ulong pbase = ulong(kp) * ulong(d.rows) * ulong(d.n);
  for (uint rb = 0u; rb < d.rows; rb += 4u) {
    uint nc = metal::min(4u, d.rows - rb);
    const device half* x0 = X_rot + ulong(rb + 0u) * ulong(d.k);
    const device half* x1 = X_rot + ulong(rb + ((nc > 1u) ? 1u : 0u)) * ulong(d.k);
    const device half* x2 = X_rot + ulong(rb + ((nc > 2u) ? 2u : 0u)) * ulong(d.k);
    const device half* x3 = X_rot + ulong(rb + ((nc > 3u) ? 3u : 0u)) * ulong(d.k);
    float4 a0, a1;
    tfq3_mv_range4<BITS>(w_base, s_base, bc0, bc1, T, x0, x1, x2, x3, lane, home, a0, a1);
    if ((lane & 9u) == 0u) {
      uint r = strip * 16u + uint(home.y);
      YR_out[pbase + ulong(rb + 0u) * ulong(d.n) + r] = a0.x; YR_out[pbase + ulong(rb + 0u) * ulong(d.n) + r + 8u] = a1.x;
      if (nc > 1u) { YR_out[pbase + ulong(rb + 1u) * ulong(d.n) + r] = a0.y; YR_out[pbase + ulong(rb + 1u) * ulong(d.n) + r + 8u] = a1.y; }
      if (nc > 2u) { YR_out[pbase + ulong(rb + 2u) * ulong(d.n) + r] = a0.z; YR_out[pbase + ulong(rb + 2u) * ulong(d.n) + r + 8u] = a1.z; }
      if (nc > 3u) { YR_out[pbase + ulong(rb + 3u) * ulong(d.n) + r] = a0.w; YR_out[pbase + ulong(rb + 3u) * ulong(d.n) + r + 8u] = a1.w; }
    }
  }
}

// Universal M1-M5 multi-row TFQ3 prefill using hardware simdgroup_matrix (16 M-rows x 128 N-cols per TG).
// Grid: threadgroups ((rows + 15) / 16, n / 128, 1) of 128 threads (4 simdgroups, 2 strips = 32 cols/SG).
// X-major m-tile ordering shares each 128-row weight block across concurrent M-tiles in L2/SLC!
inline void tfq3_stage_subtile(threadgroup half* dst, half4 q0, half4 q1, short2 home) {
  *(threadgroup half4*)(dst + uint(home.y) * 16u + uint(home.x)) = q0;
  *(threadgroup half4*)(dst + uint(home.y + 8) * 16u + uint(home.x)) = q1;
}

inline void tfq3_mma_step16(
    const threadgroup half* tg_a,
    const threadgroup half* tg_b0,
    const threadgroup half* tg_b1,
    uint kt,
    uint nb,
    thread simdgroup_float8x8 bc_acc[2][4]
) {
  const uint k_off = kt * 16u;
  TFQ3_UNROLL for (uint ki = 0u; ki < 2u; ++ki) {
    simdgroup_half8x8 a0, a1;
    simdgroup_load(a0, tg_a + k_off + ki * 8u, 128u);
    if (nb > 8u) simdgroup_load(a1, tg_a + 8u * 128u + k_off + ki * 8u, 128u);

    simdgroup_half8x8 b[4];
    simdgroup_load(b[0], tg_b0 + 0u * 16u + ki * 8u, 16u, ulong2(0, 0), true);
    simdgroup_load(b[1], tg_b0 + 8u * 16u + ki * 8u, 16u, ulong2(0, 0), true);
    simdgroup_load(b[2], tg_b1 + 0u * 16u + ki * 8u, 16u, ulong2(0, 0), true);
    simdgroup_load(b[3], tg_b1 + 8u * 16u + ki * 8u, 16u, ulong2(0, 0), true);

    TFQ3_UNROLL for (uint ni = 0u; ni < 4u; ++ni) {
      simdgroup_multiply_accumulate(bc_acc[0][ni], a0, b[ni], bc_acc[0][ni]);
      if (nb > 8u) simdgroup_multiply_accumulate(bc_acc[1][ni], a1, b[ni], bc_acc[1][ni]);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint BITS>
kernel void tfq3_prefill_t(
    const device uint* W     [[buffer(0)]],
    const device half* scales[[buffer(1)]],
    constant Tfq3Tables* T   [[buffer(2)]],
    const device half* X_rot [[buffer(3)]],
    device bfloat* OUT       [[buffer(4)]],
    constant Tfq3Dims& d     [[buffer(5)]],
    uint2 gid                [[threadgroup_position_in_grid]],
    ushort tid               [[thread_index_in_threadgroup]],
    ushort sg                [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]]
) {
  const uint m0 = gid.x * 16u;
  const uint rb = gid.y;
  const uint r0 = rb * 128u;
  if (m0 >= d.rows) return;
  const uint nb = metal::min(16u, d.rows - m0);
  const uint n_bc = d.k >> 7;
  constexpr uint wpb = BITS * 2u;
  const uint strip0 = rb * 8u + uint(sg) * 2u;
  const device uint* w_s0 = W + ulong(strip0 + 0u) * ulong(n_bc) * wpb * 32ul;
  const device uint* w_s1 = W + ulong(strip0 + 1u) * ulong(n_bc) * wpb * 32ul;
  const device half* sc0  = scales + ulong(rb) * ulong(n_bc);

  uint st0 = 0x13579BDFu ^ (uint(lane) * 0x9E3779B1u);
  uint st1 = st0;
  const short2 home = tfq3_frag_home(lane);

  threadgroup float tg_f[16 * 128]; // 8 KiB: holds tg_a (4 KiB half) during K-loop, output during epilogue
  threadgroup half* tg_a = (threadgroup half*)tg_f;
  threadgroup half tg_b[4][512];    // 4 KiB: per-SG 2x(16x16) decoded weight subtiles

  // Final accumulated 16x128 float tile is reduced per-block into tg_f via a separate staging or direct scale:
  // Use tg_accum[16 * 128] or keep per-SG float8x8 accumulators (only 8 matrices = 16 regs/lane!).
  // Wait: simdgroup_float8x8 supports scaling via threadgroup store/add or element loop; keep tg_acc[16*128] (8 KiB):
  threadgroup float tg_acc[16 * 128];
  for (uint i = tid; i < 16u * 128u; i += 128u) tg_acc[i] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row_l = tid >> 3;           // 0..15 (16 rows)
  const uint col_l = (tid & 7u) * 16u;   // 0, 16, ..., 112 (16 halfs = 4 half4 per thread)

  for (uint bc = 0u; bc < n_bc; ++bc) {
    if (row_l < nb) {
      const device half4* src4 = (const device half4*)(X_rot + ulong(m0 + row_l) * ulong(d.k) + (bc << 7) + col_l);
      threadgroup half4* dst4 = (threadgroup half4*)(tg_a + row_l * 128u + col_l);
      TFQ3_UNROLL for (uint j = 0u; j < 4u; ++j) dst4[j] = src4[j];
    } else {
      threadgroup half4* dst4 = (threadgroup half4*)(tg_a + row_l * 128u + col_l);
      TFQ3_UNROLL for (uint j = 0u; j < 4u; ++j) dst4[j] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 bc_acc[2][4];
    TFQ3_UNROLL for (uint mi = 0u; mi < 2u; ++mi) {
      TFQ3_UNROLL for (uint ni = 0u; ni < 4u; ++ni) {
        bc_acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }

    if constexpr (BITS == 4u) {
      const device uint4* p0 = (const device uint4*)(w_s0 + ulong(bc) * 8u * 32u);
      const device uint4* p1 = (const device uint4*)(w_s1 + ulong(bc) * 8u * 32u);
      for (uint h = 0u; h < 2u; ++h) {
        uint4 v0 = p0[h * 32u + lane], v1 = p1[h * 32u + lane];
        uint kb = h * 4u;
        half4 q0a, q1a, q0b, q1b;
        tfq3_q8_4b(st0, v0.x, T, q0a, q1a); tfq3_q8_4b(st1, v1.x, T, q0b, q1b);
        tfq3_stage_subtile(tg_b[sg], q0a, q1a, home); tfq3_stage_subtile(tg_b[sg] + 256, q0b, q1b, home);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tfq3_mma_step16(tg_a, tg_b[sg], tg_b[sg] + 256, kb + 0u, nb, bc_acc);

        tfq3_q8_4b(st0, v0.y, T, q0a, q1a); tfq3_q8_4b(st1, v1.y, T, q0b, q1b);
        tfq3_stage_subtile(tg_b[sg], q0a, q1a, home); tfq3_stage_subtile(tg_b[sg] + 256, q0b, q1b, home);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tfq3_mma_step16(tg_a, tg_b[sg], tg_b[sg] + 256, kb + 1u, nb, bc_acc);

        tfq3_q8_4b(st0, v0.z, T, q0a, q1a); tfq3_q8_4b(st1, v1.z, T, q0b, q1b);
        tfq3_stage_subtile(tg_b[sg], q0a, q1a, home); tfq3_stage_subtile(tg_b[sg] + 256, q0b, q1b, home);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tfq3_mma_step16(tg_a, tg_b[sg], tg_b[sg] + 256, kb + 2u, nb, bc_acc);

        tfq3_q8_4b(st0, v0.w, T, q0a, q1a); tfq3_q8_4b(st1, v1.w, T, q0b, q1b);
        tfq3_stage_subtile(tg_b[sg], q0a, q1a, home); tfq3_stage_subtile(tg_b[sg] + 256, q0b, q1b, home);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tfq3_mma_step16(tg_a, tg_b[sg], tg_b[sg] + 256, kb + 3u, nb, bc_acc);
      }
    } else if constexpr (BITS == 3u) {
      for (uint h = 0u; h < 2u; ++h) {
        const device uint* p0 = w_s0 + (ulong(bc) * 6u + h * 3u) * 32u + lane;
        const device uint* p1 = w_s1 + (ulong(bc) * 6u + h * 3u) * 32u + lane;
        uint a0 = p0[0], a1 = p0[32], a2 = p0[64];
        uint q0 = p1[0], q1 = p1[32], q2 = p1[64];
        uint kb = h * 4u;
        half4 q0a, q1a, q0b, q1b;
        uint m0a = a0 >> 8, m0b = q0 >> 8;
        uint m1a = ((a0 << 16) | (a1 >> 16)) & 0xFFFFFFu, m1b = ((q0 << 16) | (q1 >> 16)) & 0xFFFFFFu;
        uint m2a = ((a1 << 8) | (a2 >> 24)) & 0xFFFFFFu,  m2b = ((q1 << 8) | (q2 >> 24)) & 0xFFFFFFu;
        uint m3a = a2 & 0xFFFFFFu, m3b = q2 & 0xFFFFFFu;

        tfq3_q8_3b(st0, m0a, T, q0a, q1a); tfq3_q8_3b(st1, m0b, T, q0b, q1b);
        tfq3_stage_subtile(tg_b[sg], q0a, q1a, home); tfq3_stage_subtile(tg_b[sg] + 256, q0b, q1b, home);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tfq3_mma_step16(tg_a, tg_b[sg], tg_b[sg] + 256, kb + 0u, nb, bc_acc);

        tfq3_q8_3b(st0, m1a, T, q0a, q1a); tfq3_q8_3b(st1, m1b, T, q0b, q1b);
        tfq3_stage_subtile(tg_b[sg], q0a, q1a, home); tfq3_stage_subtile(tg_b[sg] + 256, q0b, q1b, home);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tfq3_mma_step16(tg_a, tg_b[sg], tg_b[sg] + 256, kb + 1u, nb, bc_acc);

        tfq3_q8_3b(st0, m2a, T, q0a, q1a); tfq3_q8_3b(st1, m2b, T, q0b, q1b);
        tfq3_stage_subtile(tg_b[sg], q0a, q1a, home); tfq3_stage_subtile(tg_b[sg] + 256, q0b, q1b, home);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tfq3_mma_step16(tg_a, tg_b[sg], tg_b[sg] + 256, kb + 2u, nb, bc_acc);

        tfq3_q8_3b(st0, m3a, T, q0a, q1a); tfq3_q8_3b(st1, m3b, T, q0b, q1b);
        tfq3_stage_subtile(tg_b[sg], q0a, q1a, home); tfq3_stage_subtile(tg_b[sg] + 256, q0b, q1b, home);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tfq3_mma_step16(tg_a, tg_b[sg], tg_b[sg] + 256, kb + 3u, nb, bc_acc);
      }
    } else {
      for (uint h = 0u; h < 2u; ++h) {
        const device uint* p0 = w_s0 + (ulong(bc) * 10u + h * 5u) * 32u + lane;
        const device uint* p1 = w_s1 + (ulong(bc) * 10u + h * 5u) * 32u + lane;
        uint a0 = p0[0], a1 = p0[32], a2 = p0[64], a3 = p0[96], a4 = p0[128];
        uint q0 = p1[0], q1 = p1[32], q2 = p1[64], q3 = p1[96], q4 = p1[128];
        uint kb = h * 4u;
        half4 q0a, q1a, q0b, q1b;

        tfq3_q8_5b(st0, a0 >> 24, (a0 << 8) | (a1 >> 24), T, q0a, q1a);
        tfq3_q8_5b(st1, q0 >> 24, (q0 << 8) | (q1 >> 24), T, q0b, q1b);
        tfq3_stage_subtile(tg_b[sg], q0a, q1a, home); tfq3_stage_subtile(tg_b[sg] + 256, q0b, q1b, home);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tfq3_mma_step16(tg_a, tg_b[sg], tg_b[sg] + 256, kb + 0u, nb, bc_acc);

        tfq3_q8_5b(st0, (a1 >> 16) & 255u, (a1 << 16) | (a2 >> 16), T, q0a, q1a);
        tfq3_q8_5b(st1, (q1 >> 16) & 255u, (q1 << 16) | (q2 >> 16), T, q0b, q1b);
        tfq3_stage_subtile(tg_b[sg], q0a, q1a, home); tfq3_stage_subtile(tg_b[sg] + 256, q0b, q1b, home);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tfq3_mma_step16(tg_a, tg_b[sg], tg_b[sg] + 256, kb + 1u, nb, bc_acc);

        tfq3_q8_5b(st0, (a2 >> 8) & 255u, (a2 << 24) | (a3 >> 8), T, q0a, q1a);
        tfq3_q8_5b(st1, (q2 >> 8) & 255u, (q2 << 24) | (q3 >> 8), T, q0b, q1b);
        tfq3_stage_subtile(tg_b[sg], q0a, q1a, home); tfq3_stage_subtile(tg_b[sg] + 256, q0b, q1b, home);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tfq3_mma_step16(tg_a, tg_b[sg], tg_b[sg] + 256, kb + 2u, nb, bc_acc);

        tfq3_q8_5b(st0, a3 & 255u, a4, T, q0a, q1a);
        tfq3_q8_5b(st1, q3 & 255u, q4, T, q0b, q1b);
        tfq3_stage_subtile(tg_b[sg], q0a, q1a, home); tfq3_stage_subtile(tg_b[sg] + 256, q0b, q1b, home);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tfq3_mma_step16(tg_a, tg_b[sg], tg_b[sg] + 256, kb + 3u, nb, bc_acc);
      }
    }

    // Store this block's 16x32 partial product into tg_f (safe after barrier since tg_a is done for this bc)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TFQ3_UNROLL for (uint ni = 0u; ni < 4u; ++ni) {
      simdgroup_store(bc_acc[0][ni], tg_f + 0u * 128u + uint(sg) * 32u + ni * 8u, 128u);
      if (nb > 8u) simdgroup_store(bc_acc[1][ni], tg_f + 8u * 128u + uint(sg) * 32u + ni * 8u, 128u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float fsv = float(sc0[bc]);
    for (uint m = 0u; m < nb; ++m) {
      const uint idx = m * 128u + uint(sg) * 32u + uint(lane);
      tg_acc[idx] = fma(tg_f[idx], fsv, tg_acc[idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint m = uint(sg); m < nb; m += 4u) {
    const threadgroup float* ys = tg_acc + m * 128u;
    float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
    tfq3_fwht128_simd4(v, lane);
    uint sr0 = tfq3_sr0(r0, d.sr_split);
    device bfloat* dst = OUT + ulong(m0 + m) * ulong(d.ldo) + r0;
    tfq3_store_out4(dst, lane, v, sr0, d.add_res);
  }
}

template [[host_name("tfq3_dec_fused1_3b")]]  kernel void tfq3_dec_fused1_t<3u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device bfloat*, constant Tfq3Dims&, uint, ushort, ushort);
template [[host_name("tfq3_dec_fused1_4b")]]  kernel void tfq3_dec_fused1_t<4u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device bfloat*, constant Tfq3Dims&, uint, ushort, ushort);
template [[host_name("tfq3_dec_fused1_5b")]]  kernel void tfq3_dec_fused1_t<5u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device bfloat*, constant Tfq3Dims&, uint, ushort, ushort);
template [[host_name("tfq3_dec_fused2_3b")]]  kernel void tfq3_dec_fused2_t<3u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device bfloat*, constant Tfq3Dims&, uint, ushort, ushort);
template [[host_name("tfq3_dec_fused2_4b")]]  kernel void tfq3_dec_fused2_t<4u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device bfloat*, constant Tfq3Dims&, uint, ushort, ushort);
template [[host_name("tfq3_dec_fused2_5b")]]  kernel void tfq3_dec_fused2_t<5u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device bfloat*, constant Tfq3Dims&, uint, ushort, ushort);
template [[host_name("tfq3_dec_fused4_3b")]]  kernel void tfq3_dec_fused4_t<3u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device bfloat*, constant Tfq3Dims&, uint, ushort, ushort);
template [[host_name("tfq3_dec_fused4_4b")]]  kernel void tfq3_dec_fused4_t<4u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device bfloat*, constant Tfq3Dims&, uint, ushort, ushort);
template [[host_name("tfq3_dec_fused4_5b")]]  kernel void tfq3_dec_fused4_t<5u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device bfloat*, constant Tfq3Dims&, uint, ushort, ushort);
template [[host_name("tfq3_dec_2dsk8_1_3b")]] kernel void tfq3_dec_2dsk8_1_t<3u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device float*, constant Tfq3Dims&, uint2, ushort, ushort);
template [[host_name("tfq3_dec_2dsk8_1_4b")]] kernel void tfq3_dec_2dsk8_1_t<4u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device float*, constant Tfq3Dims&, uint2, ushort, ushort);
template [[host_name("tfq3_dec_2dsk8_1_5b")]] kernel void tfq3_dec_2dsk8_1_t<5u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device float*, constant Tfq3Dims&, uint2, ushort, ushort);
template [[host_name("tfq3_dec_2dsk8_2_3b")]] kernel void tfq3_dec_2dsk8_2_t<3u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device float*, constant Tfq3Dims&, uint2, ushort, ushort);
template [[host_name("tfq3_dec_2dsk8_2_4b")]] kernel void tfq3_dec_2dsk8_2_t<4u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device float*, constant Tfq3Dims&, uint2, ushort, ushort);
template [[host_name("tfq3_dec_2dsk8_2_5b")]] kernel void tfq3_dec_2dsk8_2_t<5u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device float*, constant Tfq3Dims&, uint2, ushort, ushort);
template [[host_name("tfq3_dec_2dsk8_4_3b")]] kernel void tfq3_dec_2dsk8_4_t<3u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device float*, constant Tfq3Dims&, uint2, ushort, ushort);
template [[host_name("tfq3_dec_2dsk8_4_4b")]] kernel void tfq3_dec_2dsk8_4_t<4u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device float*, constant Tfq3Dims&, uint2, ushort, ushort);
template [[host_name("tfq3_dec_2dsk8_4_5b")]] kernel void tfq3_dec_2dsk8_4_t<5u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device float*, constant Tfq3Dims&, uint2, ushort, ushort);
template [[host_name("tfq3_prefill_3b")]]     kernel void tfq3_prefill_t<3u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device bfloat*, constant Tfq3Dims&, uint2, ushort, ushort, ushort);
template [[host_name("tfq3_prefill_4b")]]     kernel void tfq3_prefill_t<4u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device bfloat*, constant Tfq3Dims&, uint2, ushort, ushort, ushort);
template [[host_name("tfq3_prefill_5b")]]     kernel void tfq3_prefill_t<5u>(const device uint*, const device half*, constant Tfq3Tables*, const device half*, device bfloat*, constant Tfq3Dims&, uint2, ushort, ushort, ushort);
