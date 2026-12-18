// GLM-5.3-Flash TFQ3 prompt prefill kernels.
[[kernel]] void pw_tile_scan(
    const device int* offsets [[buffer(0)]],
    device uint* tile_meta    [[buffer(1)]],
    device uint* tile_cnt     [[buffer(2)]],
    constant PwDims& d        [[buffer(3)]],
    ushort tid                [[thread_index_in_threadgroup]],
    ushort sg                 [[simdgroup_index_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]]
) {
  PW_TILE_SCAN_BODY(10u, true);
}

template <uint BITS>
[[kernel]] void pw_dense_prefill_nax_t(
    const device uint* W        [[buffer(0)]],
    const device half* scales   [[buffer(1)]],
    constant PwV3Tables* T      [[buffer(2)]],
    const device half* X_rot    [[buffer(3)]],
    device bfloat* OUT          [[buffer(4)]],
    constant PwDenseDims& d     [[buffer(5)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]]
) {
  uint rb = gid.x, r0 = rb * 128u;
  uint m0 = gid.y * 32u;
  if (m0 >= d.rows) return;
  uint nb = metal::min(32u, d.rows - m0);
  uint n_bc = d.k >> 7;
  constexpr uint wpb = BITS * 2u;
  uint strip0 = rb * 8u + uint(sg) * 2u;
  const device uint* w_s0 = W + ulong(strip0 + 0u) * ulong(n_bc) * wpb * 32ul;
  const device uint* w_s1 = W + ulong(strip0 + 1u) * ulong(n_bc) * wpb * 32ul;
  const device half* sc0  = scales + ulong(rb) * ulong(n_bc);
  uint st0 = 0x13579BDFu ^ (uint(lane) * 0x9E3779B1u);
  uint st1 = st0;
  short2 home = tfp::frag_home(lane);
#ifdef TF_SIMD_FRAGS
  short2 m5h = pw_frag_home(lane);
#endif
  pw_frag<float> c0_lo = 0.0f, c0_hi = 0.0f, c1_lo = 0.0f, c1_hi = 0.0f;
  threadgroup float tg_f[32 * 128];
  threadgroup half* tg_a = (threadgroup half*)tg_f;
#ifdef TF_SIMD_FRAGS
  threadgroup half tg_b[4][512];
#endif
  uint row_l = tid >> 2, col_l = (tid & 3u) * 32u;

  for (uint bc = 0u; bc < n_bc; ++bc) {
    if (row_l < nb) {
      const device half4* src4 = (const device half4*)(X_rot + ulong(m0 + row_l) * ulong(d.k) + (bc << 7) + col_l);
      threadgroup half4* dst4 = (threadgroup half4*)(tg_a + row_l * 128u + col_l);
      PW_UNROLL for (uint j = 0u; j < 8u; ++j) dst4[j] = src4[j];
    } else if (row_l < ((nb + 15u) & ~15u)) {
      threadgroup half4* dst4 = (threadgroup half4*)(tg_a + row_l * 128u + col_l);
      PW_UNROLL for (uint j = 0u; j < 8u; ++j) dst4[j] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pw_frag<float> bc0_lo = 0.0f, bc0_hi = 0.0f, bc1_lo = 0.0f, bc1_hi = 0.0f;
    pw_frag<half> b0, b1;
    if constexpr (BITS == 4u) { PW_NAX_BC_4B(w_s0, w_s1, bc); } else { PW_NAX_BC_5B(w_s0, w_s1, bc); }
    PW_NAX_SCALE_ACC(sc0[bc]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  PW_NAX_STORE_TILE(tg_f, sg * 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint m = uint(sg); m < nb; m += 4u) {
    const threadgroup float* ys = tg_f + m * 128u;
    float4 v = float4(ys[lane], ys[lane+32u], ys[lane+64u], ys[lane+96u]);
    pw_fwht128_simd4(v, lane);
    uint sr0 = pw_sr0(r0, d);
    device bfloat* dst = OUT + ulong(m0 + m) * ulong(d.ldo) + r0;
    dst[lane +  0u] = bfloat(v.x * pw_sgn(0x9E3779B9u, sr0 + lane +  0u));
    dst[lane + 32u] = bfloat(v.y * pw_sgn(0x9E3779B9u, sr0 + lane + 32u));
    dst[lane + 64u] = bfloat(v.z * pw_sgn(0x9E3779B9u, sr0 + lane + 64u));
    dst[lane + 96u] = bfloat(v.w * pw_sgn(0x9E3779B9u, sr0 + lane + 96u));
  }
}

template <bool HAS_5B>
[[kernel]] void pw_prefill_nax_glu_t(
    const device uint* W          [[buffer(0)]],
    const device half* scales     [[buffer(1)]],
    const device PwExpertMeta* M  [[buffer(2)]],
    constant PwV3Tables* T        [[buffer(3)]],
    const device half* X_rot      [[buffer(4)]],
    const device int* offsets     [[buffer(5)]],
    const device int* order       [[buffer(6)]],
    device half* ACT_rot          [[buffer(7)]],
    constant PwDims& d            [[buffer(8)]],
    const device uint* tile_meta  [[buffer(9)]],
    const device uint* tile_cnt   [[buffer(10)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
  uint tidx = gid.y;
  if (tidx >= tile_cnt[0]) return;
  uint meta = tile_meta[tidx];
  uint e = meta >> 18;
  int base = int(meta & 0x3FFFFu);
  int hi = (e + 1u < d.experts) ? offsets[e + 1u] : int(d.slots);
  uint nb = uint(metal::min(32, hi - base));
  uint rb = gid.x, r0 = rb * 128u;

  threadgroup half tg_a[32 * 128];
  threadgroup half tg_g[32 * 128];
#ifdef TF_SIMD_FRAGS
  threadgroup half tg_b[8][512];
#endif
  threadgroup uint tg_src[32];
  if (tid < nb) tg_src[tid] = uint(order[base + int(tid)]) / d.topk;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  PwExpertMeta em = M[e];
  ushort is_up = sg >> 2;
  ushort sg_n  = sg & 3u;
  uint b_bits = em.b_bits;
  uint wpb = b_bits * 2u;
  ulong w_off = is_up ? em.up_word_off : em.gate_word_off;
  uint sc_off = is_up ? em.up_sc_off   : em.gate_sc_off;
  uint strip0 = rb * 8u + uint(sg_n) * 2u;
  const device uint* w_s0 = W + w_off + ulong(strip0 + 0u) * 32ul * wpb * 32ul;
  const device uint* w_s1 = W + w_off + ulong(strip0 + 1u) * 32ul * wpb * 32ul;
  const device half* sc0  = scales + ulong(sc_off) + ulong(rb) * 32ul;
  uint st0 = 0x13579BDFu ^ (uint(lane) * 0x9E3779B1u);
  uint st1 = st0;
  short2 home = tfp::frag_home(lane);
#ifdef TF_SIMD_FRAGS
  short2 m5h = pw_frag_home(lane);
#endif
  pw_frag<float> c0_lo = 0.0f, c0_hi = 0.0f, c1_lo = 0.0f, c1_hi = 0.0f;
  uint row_l = tid >> 3, col_l = (tid & 7u) * 16u;

  for (uint bc = 0u; bc < 32u; ++bc) {
    if (row_l < nb) {
      const device half4* src4 = (const device half4*)(X_rot + ulong(tg_src[row_l]) * 4096ul + (bc << 7) + col_l);
      threadgroup half4* dst4 = (threadgroup half4*)(tg_a + row_l * 128u + col_l);
      dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
    } else if (row_l < ((nb + 15u) & ~15u)) {
      threadgroup half4* dst4 = (threadgroup half4*)(tg_a + row_l * 128u + col_l);
      dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pw_frag<float> bc0_lo = 0.0f, bc0_hi = 0.0f, bc1_lo = 0.0f, bc1_hi = 0.0f;
    pw_frag<half> b0, b1;
    PW_NAX_BC_DISPATCH(b_bits, HAS_5B, w_s0, w_s1, bc);
    PW_NAX_SCALE_ACC(sc0[bc]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup half* tg_out = is_up ? tg_a : tg_g;
  PW_NAX_STORE_TILE(tg_out, sg_n * 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint m = uint(sg); m < nb; m += 8u) {
    const threadgroup half* gs = tg_g + m * 128u;
    const threadgroup half* us = tg_a + m * 128u;
    float4 gv = float4(float(gs[lane]), float(gs[lane+32u]), float(gs[lane+64u]), float(gs[lane+96u]));
    float4 uv = float4(float(us[lane]), float(us[lane+32u]), float(us[lane+64u]), float(us[lane+96u]));
    pw_fwht128_simd4(gv, lane); pw_fwht128_simd4(uv, lane);
    float4 z;
    z.x = float(pw_glu(gv.x * pw_sgn(0x9E3779B9u, r0 + lane +  0u), uv.x * pw_sgn(0x9E3779B9u, r0 + lane +  0u), d.lim)) * pw_sgn(0x12345678u, r0 + lane +  0u);
    z.y = float(pw_glu(gv.y * pw_sgn(0x9E3779B9u, r0 + lane + 32u), uv.y * pw_sgn(0x9E3779B9u, r0 + lane + 32u), d.lim)) * pw_sgn(0x12345678u, r0 + lane + 32u);
    z.z = float(pw_glu(gv.z * pw_sgn(0x9E3779B9u, r0 + lane + 64u), uv.z * pw_sgn(0x9E3779B9u, r0 + lane + 64u), d.lim)) * pw_sgn(0x12345678u, r0 + lane + 64u);
    z.w = float(pw_glu(gv.w * pw_sgn(0x9E3779B9u, r0 + lane + 96u), uv.w * pw_sgn(0x9E3779B9u, r0 + lane + 96u), d.lim)) * pw_sgn(0x12345678u, r0 + lane + 96u);
    pw_fwht128_simd4(z, lane);
    device half* dst = ACT_rot + ulong(uint(base) + m) * 2048ul + r0;
    dst[lane +  0u] = half(z.x); dst[lane + 32u] = half(z.y);
    dst[lane + 64u] = half(z.z); dst[lane + 96u] = half(z.w);
  }
}

template <bool HAS_5B>
[[kernel]] void pw_prefill_nax_down_t(
    const device uint* W          [[buffer(0)]],
    const device half* scales     [[buffer(1)]],
    const device PwExpertMeta* M  [[buffer(2)]],
    constant PwV3Tables* T        [[buffer(3)]],
    const device half* ACT_rot    [[buffer(4)]],
    const device int* offsets     [[buffer(5)]],
    const device int* order       [[buffer(6)]],
    device bfloat* YE             [[buffer(7)]],
    constant PwDims& d            [[buffer(8)]],
    const device uint* tile_meta  [[buffer(9)]],
    const device uint* tile_cnt   [[buffer(10)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
  uint tidx = gid.y;
  if (tidx >= tile_cnt[0]) return;
  uint meta = tile_meta[tidx];
  uint e = meta >> 18;
  int base = int(meta & 0x3FFFFu);
  int hi = (e + 1u < d.experts) ? offsets[e + 1u] : int(d.slots);
  uint nb = uint(metal::min(32, hi - base));
  uint rb = gid.x, r0 = rb * 128u;

  threadgroup float tg_f[32 * 128];
  threadgroup half* tg_a = (threadgroup half*)tg_f;
#ifdef TF_SIMD_FRAGS
  threadgroup half tg_b[4][512];
#endif
  threadgroup uint tg_src[32];
  if (tid < nb) tg_src[tid] = uint(base) + tid;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  PwExpertMeta em = M[e];
  uint b_bits = em.b_bits;
  uint wpb = b_bits * 2u;
  uint strip0 = rb * 8u + uint(sg) * 2u;
  const device uint* w_s0 = W + em.down_word_off + ulong(strip0 + 0u) * 16ul * wpb * 32ul;
  const device uint* w_s1 = W + em.down_word_off + ulong(strip0 + 1u) * 16ul * wpb * 32ul;
  const device half* sc0  = scales + ulong(em.down_sc_off) + ulong(rb) * 16ul;
  uint st0 = 0x13579BDFu ^ (uint(lane) * 0x9E3779B1u);
  uint st1 = st0;
  short2 home = tfp::frag_home(lane);
#ifdef TF_SIMD_FRAGS
  short2 m5h = pw_frag_home(lane);
#endif
  pw_frag<float> c0_lo = 0.0f, c0_hi = 0.0f, c1_lo = 0.0f, c1_hi = 0.0f;
  uint row_l = tid >> 2, col_l = (tid & 3u) * 32u;

  for (uint bc = 0u; bc < 16u; ++bc) {
    if (row_l < nb) {
      const device half4* src4 = (const device half4*)(ACT_rot + ulong(tg_src[row_l]) * 2048ul + (bc << 7) + col_l);
      threadgroup half4* dst4 = (threadgroup half4*)(tg_a + row_l * 128u + col_l);
      PW_UNROLL for (uint j = 0u; j < 8u; ++j) dst4[j] = src4[j];
    } else if (row_l < ((nb + 15u) & ~15u)) {
      threadgroup half4* dst4 = (threadgroup half4*)(tg_a + row_l * 128u + col_l);
      PW_UNROLL for (uint j = 0u; j < 8u; ++j) dst4[j] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pw_frag<float> bc0_lo = 0.0f, bc0_hi = 0.0f, bc1_lo = 0.0f, bc1_hi = 0.0f;
    pw_frag<half> b0, b1;
    PW_NAX_BC_DISPATCH(b_bits, HAS_5B, w_s0, w_s1, bc);
    PW_NAX_SCALE_ACC(sc0[bc]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  PW_NAX_STORE_TILE(tg_f, sg * 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint m = uint(sg); m < nb; m += 4u) {
    const threadgroup float* ys = tg_f + m * 128u;
    float4 v = float4(ys[lane], ys[lane+32u], ys[lane+64u], ys[lane+96u]);
    pw_fwht128_simd4(v, lane);
    uint out_slot = uint(order[base + int(m)]);
    device bfloat* dst = YE + ulong(out_slot) * 4096ul + r0;
    dst[lane +  0u] = bfloat(v.x * pw_sgn(0x9E3779B9u, r0 + lane +  0u));
    dst[lane + 32u] = bfloat(v.y * pw_sgn(0x9E3779B9u, r0 + lane + 32u));
    dst[lane + 64u] = bfloat(v.z * pw_sgn(0x9E3779B9u, r0 + lane + 64u));
    dst[lane + 96u] = bfloat(v.w * pw_sgn(0x9E3779B9u, r0 + lane + 96u));
  }
}

template [[host_name("pw_prefill_nax_glu_543")]]  [[kernel]] decltype(pw_prefill_nax_glu_t<true>)     pw_prefill_nax_glu_t<true>;
template [[host_name("pw_prefill_nax_glu_43")]]   [[kernel]] decltype(pw_prefill_nax_glu_t<false>)    pw_prefill_nax_glu_t<false>;
template [[host_name("pw_prefill_nax_down_543")]] [[kernel]] decltype(pw_prefill_nax_down_t<true>)    pw_prefill_nax_down_t<true>;
template [[host_name("pw_prefill_nax_down_43")]]  [[kernel]] decltype(pw_prefill_nax_down_t<false>)   pw_prefill_nax_down_t<false>;
template [[host_name("pw_dense_prefill_nax_4b")]] [[kernel]] decltype(pw_dense_prefill_nax_t<4u>)     pw_dense_prefill_nax_t<4u>;
template [[host_name("pw_dense_prefill_nax_5b")]] [[kernel]] decltype(pw_dense_prefill_nax_t<5u>)     pw_dense_prefill_nax_t<5u>;
