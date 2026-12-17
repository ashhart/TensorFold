// FlashNext TFQ3 prompt prefill kernels.
[[kernel]] void fn_pw_prefill_fwht_x(
    const device bfloat* XS [[buffer(0)]],
    device half* X_rot      [[buffer(1)]],
    constant FnPwDims& d    [[buffer(2)]],
    uint2 gid               [[threadgroup_position_in_grid]],
    ushort lane             [[thread_index_in_simdgroup]]
) {
  uint pair = gid.y;
  if (pair >= d.slots) return;
  uint c0 = gid.x * 128u;
  const device bfloat* src = XS + ulong(pair) * 2560ul + c0;
  float4 v;
  v.x = float(src[lane +  0u]) * pw_sgn(0x12345678u, c0 + lane +  0u);
  v.y = float(src[lane + 32u]) * pw_sgn(0x12345678u, c0 + lane + 32u);
  v.z = float(src[lane + 64u]) * pw_sgn(0x12345678u, c0 + lane + 64u);
  v.w = float(src[lane + 96u]) * pw_sgn(0x12345678u, c0 + lane + 96u);
  pw_fwht128_simd4(v, lane);
  device half* dst = X_rot + ulong(pair) * 2560ul + c0;
  dst[lane +  0u] = half(v.x); dst[lane + 32u] = half(v.y);
  dst[lane + 64u] = half(v.z); dst[lane + 96u] = half(v.w);
}

[[kernel]] void fn_pw_tile_scan(
    const device int* offsets [[buffer(0)]],
    device uint* tile_meta    [[buffer(1)]],
    device uint* tile_cnt     [[buffer(2)]],
    constant FnPwDims& d      [[buffer(3)]],
    ushort tid                [[thread_index_in_threadgroup]],
    ushort sg                 [[simdgroup_index_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]]
) {
  PW_TILE_SCAN_BODY(16u, false);
}

template <bool HAS_5B>
[[kernel]] void fn_pw_prefill_gu_t(
    const device uint* W           [[buffer(0)]],
    const device half* scales      [[buffer(1)]],
    const device FnPwExpertMeta* M [[buffer(2)]],
    constant FnPwV3Tables* T       [[buffer(3)]],
    const device half* X_rot       [[buffer(4)]],
    const device int* offsets      [[buffer(5)]],
    device half* ACT_rot           [[buffer(6)]],
    constant FnPwDims& d           [[buffer(7)]],
    const device uint* tile_meta   [[buffer(8)]],
    const device uint* tile_cnt    [[buffer(9)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
  uint tidx = gid.y;
  if (tidx >= tile_cnt[0]) return;
  uint meta = tile_meta[tidx];
  uint e = meta >> 18;
  int base = int(meta & 0x3FFFFu);
  int hi = offsets[e + 1u];
  uint nb = uint(metal::min(32, hi - base));
  uint rb = gid.x, r0 = rb * 128u;

  threadgroup half tg_a[32 * 128];
  threadgroup half tg_g[32 * 128];
#ifdef TF_SIMD_FRAGS
  threadgroup half tg_b[8][512];
#endif

  FnPwExpertMeta em = M[e];
  ushort is_up = sg >> 2;
  ushort sg_n  = sg & 3u;
  uint b_bits = em.b_bits;
  uint wpb = b_bits * 2u;
  ulong w_off = is_up ? em.up_word_off : em.gate_word_off;
  uint sc_off = is_up ? em.up_sc_off   : em.gate_sc_off;
  uint strip0 = rb * 8u + uint(sg_n) * 2u;
  const device uint* w_s0 = W + w_off + ulong(strip0 + 0u) * 20ul * wpb * 32ul;
  const device uint* w_s1 = W + w_off + ulong(strip0 + 1u) * 20ul * wpb * 32ul;
  const device half* sc0  = scales + ulong(sc_off) + ulong(rb) * 20ul;
  uint st0 = 0x13579BDFu ^ (uint(lane) * 0x9E3779B1u);
  uint st1 = st0;
  short2 home = tfp::frag_home(lane);
#ifdef TF_SIMD_FRAGS
  short2 m5h = pw_frag_home(lane);
#endif
  pw_frag<float> c0_lo = 0.0f, c0_hi = 0.0f, c1_lo = 0.0f, c1_hi = 0.0f;
  uint row_l = tid >> 3, col_l = (tid & 7u) * 16u;

  for (uint bc = 0u; bc < 20u; ++bc) {
    if (row_l < nb) {
      const device half4* src4 = (const device half4*)(X_rot + ulong(base + int(row_l)) * 2560ul + (bc << 7) + col_l);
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

  threadgroup half* dst_tg = is_up ? tg_a : tg_g;
  PW_NAX_STORE_TILE(dst_tg, sg_n * 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint m = uint(sg); m < nb; m += 8u) {
    const threadgroup half* gs = tg_g + m * 128u;
    const threadgroup half* us = tg_a + m * 128u;
    float4 gv = float4(gs[lane], gs[lane + 32u], gs[lane + 64u], gs[lane + 96u]);
    float4 uv = float4(us[lane], us[lane + 32u], us[lane + 64u], us[lane + 96u]);
    pw_fwht128_simd4(gv, lane);
    pw_fwht128_simd4(uv, lane);
    float4 z;
    z.x = float(fn_pw_swiglu(gv.x * pw_sgn(0x9E3779B9u, r0 + lane +  0u), uv.x * pw_sgn(0x9E3779B9u, r0 + lane +  0u))) * pw_sgn(0x12345678u, r0 + lane +  0u);
    z.y = float(fn_pw_swiglu(gv.y * pw_sgn(0x9E3779B9u, r0 + lane + 32u), uv.y * pw_sgn(0x9E3779B9u, r0 + lane + 32u))) * pw_sgn(0x12345678u, r0 + lane + 32u);
    z.z = float(fn_pw_swiglu(gv.z * pw_sgn(0x9E3779B9u, r0 + lane + 64u), uv.z * pw_sgn(0x9E3779B9u, r0 + lane + 64u))) * pw_sgn(0x12345678u, r0 + lane + 64u);
    z.w = float(fn_pw_swiglu(gv.w * pw_sgn(0x9E3779B9u, r0 + lane + 96u), uv.w * pw_sgn(0x9E3779B9u, r0 + lane + 96u))) * pw_sgn(0x12345678u, r0 + lane + 96u);
    pw_fwht128_simd4(z, lane);
    device half* dst = ACT_rot + ulong(base + int(m)) * 640ul + r0;
    dst[lane +  0u] = half(z.x); dst[lane + 32u] = half(z.y);
    dst[lane + 64u] = half(z.z); dst[lane + 96u] = half(z.w);
  }
}

template <bool HAS_5B>
[[kernel]] void fn_pw_prefill_down_t(
    const device uint* W           [[buffer(0)]],
    const device half* scales      [[buffer(1)]],
    const device FnPwExpertMeta* M [[buffer(2)]],
    constant FnPwV3Tables* T       [[buffer(3)]],
    const device half* ACT_rot     [[buffer(4)]],
    const device int* offsets      [[buffer(5)]],
    device bfloat* DS_out          [[buffer(6)]],
    constant FnPwDims& d           [[buffer(7)]],
    const device uint* tile_meta   [[buffer(8)]],
    const device uint* tile_cnt    [[buffer(9)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
  uint tidx = gid.y;
  if (tidx >= tile_cnt[0]) return;
  uint meta = tile_meta[tidx];
  uint e = meta >> 18;
  int base = int(meta & 0x3FFFFu);
  int hi = offsets[e + 1u];
  uint nb = uint(metal::min(32, hi - base));
  uint rb = gid.x, r0 = rb * 128u;

  threadgroup float tg_f[32 * 128];
  threadgroup half* tg_a = (threadgroup half*)tg_f;
#ifdef TF_SIMD_FRAGS
  threadgroup half tg_b[4][512];
#endif

  FnPwExpertMeta em = M[e];
  uint b_bits = em.b_bits;
  uint wpb = b_bits * 2u;
  uint strip0 = rb * 8u + uint(sg) * 2u;
  const device uint* w_s0 = W + em.down_word_off + ulong(strip0 + 0u) * 5ul * wpb * 32ul;
  const device uint* w_s1 = W + em.down_word_off + ulong(strip0 + 1u) * 5ul * wpb * 32ul;
  const device half* sc0  = scales + ulong(em.down_sc_off) + ulong(rb) * 5ul;
  uint st0 = 0x13579BDFu ^ (uint(lane) * 0x9E3779B1u);
  uint st1 = st0;
  short2 home = tfp::frag_home(lane);
#ifdef TF_SIMD_FRAGS
  short2 m5h = pw_frag_home(lane);
#endif
  pw_frag<float> c0_lo = 0.0f, c0_hi = 0.0f, c1_lo = 0.0f, c1_hi = 0.0f;
  uint row_l = tid >> 2, col_l = (tid & 3u) * 32u;

  for (uint bc = 0u; bc < 5u; ++bc) {
    if (row_l < nb) {
      const device half4* src4 = (const device half4*)(ACT_rot + ulong(base + int(row_l)) * 640ul + (bc << 7) + col_l);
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
    float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
    pw_fwht128_simd4(v, lane);
    device bfloat* dst = DS_out + ulong(base + int(m)) * 2560ul + r0;
    dst[lane +  0u] = bfloat(v.x * pw_sgn(0x9E3779B9u, r0 + lane +  0u));
    dst[lane + 32u] = bfloat(v.y * pw_sgn(0x9E3779B9u, r0 + lane + 32u));
    dst[lane + 64u] = bfloat(v.z * pw_sgn(0x9E3779B9u, r0 + lane + 64u));
    dst[lane + 96u] = bfloat(v.w * pw_sgn(0x9E3779B9u, r0 + lane + 96u));
  }
}

template [[host_name("fn_pw_prefill_gu_543")]]   [[kernel]] decltype(fn_pw_prefill_gu_t<true>)    fn_pw_prefill_gu_t<true>;
template [[host_name("fn_pw_prefill_down_543")]] [[kernel]] decltype(fn_pw_prefill_down_t<true>)  fn_pw_prefill_down_t<true>;
template [[host_name("fn_pw_prefill_gu_43")]]    [[kernel]] decltype(fn_pw_prefill_gu_t<false>)   fn_pw_prefill_gu_t<false>;
template [[host_name("fn_pw_prefill_down_43")]]  [[kernel]] decltype(fn_pw_prefill_down_t<false>) fn_pw_prefill_down_t<false>;
