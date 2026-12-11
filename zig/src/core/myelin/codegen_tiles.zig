//! Multi-tile and cooperative-simdgroup Metal 4 kernel templates for TensorFold Myelin.

pub const kernel_rm_multi =
    \\TF_TG_ATTR
    \\[[kernel]] void tf_lane_reg(const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    \\    const device bfloat* SB [[buffer(2)]], const device int* mdims [[buffer(3)]], device TF_OUT* Y [[buffer(4)]],
    \\    const device float* XS [[buffer(5)]], uint sgi [[simdgroup_index_in_threadgroup]],
    \\    uint lanei [[thread_index_in_simdgroup]], uint2 tg_raw [[threadgroup_position_in_grid]]
    \\#if TF_SWIZZLE > 1
    \\    , uint2 ntg [[threadgroups_per_grid]]
    \\#endif
    \\    ) {
    \\#if TF_SWIZZLE > 1
    \\  const uint2 tg = tf_swizzle_tg(tg_raw, ntg);
    \\#else
    \\  const uint2 tg = tg_raw;
    \\#endif
    \\  const int r0 = int(tg.y) * (16 * TF_RM), rem = mdims[0] - r0;
    \\  if (rem <= 0) return;
    \\  X += (size_t)r0 * TF_K;
    \\  Y += (size_t)r0 * TF_YS;
    \\  XS += r0;
    \\  const int lane = int(lanei), ks = int(sgi), M_all = min(rem, 16 * TF_RM);
    \\  const int stride = mdims[1], max_r = M_all - 1, tile = tf_tile(int(tg.x)), n0 = tile * NT;
    \\  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1), mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
    \\  const int first = TF_G0 + (ks * TF_GN) / TF_SK, last = TF_G0 + ((ks + 1) * TF_GN) / TF_SK;
    \\  constexpr auto desc = matmul2d_descriptor(16 * TF_RM, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)X, dextents<int32_t, 2>(TF_K, M_all));
    \\  auto a0 = a.slice(0, 0);
    \\  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    \\  auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    \\  thread half2* b2 = (thread half2*)&cb[0];
    \\  const device uint4* wl = W + (size_t)tile * KG * 32 * TF_REG_QUADS + lane;
    \\  const device uint4* sbv = (const device uint4*)SB;
    \\  const half2 bias = half2(1024.0h);
    \\  float C[TF_RM][16];
    \\  #pragma unroll
    \\  for (int rb = 0; rb < TF_RM; rb++) for (int i = 0; i < 16; i++) C[rb][i] = 0.0f;
    \\#if TF_PF >= 1
    \\  tf_reg_w p0 = {};
    \\  if (first < last) p0 = tf_fetch_w(wl, sbv, first, n0 + nb);
    \\#endif
    \\#if TF_PF == 2
    \\  tf_reg_w p1 = {};
    \\  if (first + 1 < last) p1 = tf_fetch_w(wl, sbv, first + 1, n0 + nb);
    \\#endif
    \\#ifdef TF_UNROLL
    \\  #pragma unroll(TF_UNROLL)
    \\#endif
    \\  for (int g = first; g < last; g++) {
    \\#if TF_PF == 0
    \\    const tf_reg_w cur = tf_fetch_w(wl, sbv, g, n0 + nb);
    \\#else
    \\    const tf_reg_w cur = p0;
    \\#endif
    \\    tf_unpack_w(cur, b2, bias);
    \\#if TF_PF == 2
    \\    p0 = p1;
    \\    if (g + 2 < last) p1 = tf_fetch_w(wl, sbv, g + 2, n0 + nb);
    \\#elif TF_PF == 1
    \\    if (g + 1 < last) p0 = tf_fetch_w(wl, sbv, g + 1, n0 + nb);
    \\#endif
    \\    auto x = a.slice(g * GS, 0);
    \\    op.run(x, cb, P);
    \\    const int xsg = g * stride;
    \\    #pragma unroll
    \\    for (int rb = 0; rb < TF_RM; rb++) {
    \\      const int row0 = rb * 16 + mb;
    \\      const float x0 = XS[xsg + min(row0, max_r)];
    \\      const float x1 = XS[xsg + min(row0 + 8, max_r)];
    \\      #pragma unroll
    \\      for (int j = 0; j < 4; j++) {
    \\        const float s0 = as_type<float>(cur.q0[j] << 16), b0 = as_type<float>(cur.q0[j] & 0xFFFF0000u);
    \\        const float s1 = as_type<float>(cur.q1[j] << 16), b1 = as_type<float>(cur.q1[j] & 0xFFFF0000u);
    \\        const int po = rb * 16;
    \\        C[rb][j] = fma(s0, P[po + j], fma(b0, x0, C[rb][j]));
    \\        C[rb][4 + j] = fma(s0, P[po + 4 + j], fma(b0, x1, C[rb][4 + j]));
    \\        C[rb][8 + j] = fma(s1, P[po + 8 + j], fma(b1, x0, C[rb][8 + j]));
    \\        C[rb][12 + j] = fma(s1, P[po + 12 + j], fma(b1, x1, C[rb][12 + j]));
    \\      }
    \\    }
    \\  }
    \\#if TF_SK > 1
    \\  threadgroup float part[(TF_SK - 1) * 16 * 32];
    \\#endif
    \\  const int RB = (M_all + 15) / 16;
    \\  for (int rb = 0; rb < RB; rb++) {
    \\#if TF_SK > 1
    \\    if (ks > 0) for (int i = 0; i < 16; i++) part[((ks - 1) * 16 + i) * 32 + lane] = C[rb][i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (ks == 0) for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++) C[rb][i] += part[((s2 - 1) * 16 + i) * 32 + lane];
    \\    if (rb + 1 < RB) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\#endif
    \\    if (ks == 0) {
    \\      const int M_r = min(M_all - rb * 16, 16);
    \\      device TF_OUT* Yr = Y + (size_t)rb * 16 * TF_YS;
    \\      for (int i = 0; i < 16; i++) {
    \\        const int m = mb + 8 * ((i >> 2) & 1), n = n0 + nb + 16 * (i >> 3) + (i & 3);
    \\        if (m < M_r && n < TF_N) Yr[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C[rb][i]);
    \\      }
    \\    }
    \\  }
    \\}
    \\
;

pub const kernel_tn2 =
    \\TF_TG_ATTR
    \\[[kernel]] void tf_lane_reg(const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    \\    const device bfloat* SB [[buffer(2)]], const device int* mdims [[buffer(3)]], device TF_OUT* Y [[buffer(4)]],
    \\    const device float* XS [[buffer(5)]], uint sgi [[simdgroup_index_in_threadgroup]],
    \\    uint lanei [[thread_index_in_simdgroup]], uint2 tg_raw [[threadgroup_position_in_grid]]
    \\#if TF_SWIZZLE > 1
    \\    , uint2 ntg [[threadgroups_per_grid]]
    \\#endif
    \\    ) {
    \\#if TF_SWIZZLE > 1
    \\  const uint2 tg = tf_swizzle_tg(tg_raw, ntg);
    \\#else
    \\  const uint2 tg = tg_raw;
    \\#endif
    \\  const int r0 = int(tg.y) * 16, rows = mdims[0] - r0;
    \\  if (rows <= 0) return;
    \\  X += (size_t)r0 * TF_K;
    \\  Y += (size_t)r0 * TF_YS;
    \\  XS += r0;
    \\  const int lane = int(lanei), ks = int(sgi), M = min(rows, 16), stride = mdims[1];
    \\  const int t0 = int(tg.x) * 2;
    \\  if (t0 >= TF_TILES) return;
    \\  const bool has1 = (t0 + 1) < TF_TILES;
    \\  const int tile0 = tf_tile(t0), tile1 = has1 ? tf_tile(t0 + 1) : tile0;
    \\  const int n0 = tile0 * NT, n1 = tile1 * NT;
    \\  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1), mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
    \\  const int first = TF_G0 + (ks * TF_GN) / TF_SK, last = TF_G0 + ((ks + 1) * TF_GN) / TF_SK;
    \\  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)X, dextents<int32_t, 2>(TF_K, M));
    \\  auto a0 = a.slice(0, 0);
    \\  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    \\  auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    \\  thread half2* b2 = (thread half2*)&cb[0];
    \\  const device uint4* wl0 = W + (size_t)tile0 * KG * 32 * TF_REG_QUADS + lane;
    \\  const device uint4* wl1 = W + (size_t)tile1 * KG * 32 * TF_REG_QUADS + lane;
    \\  const device uint4* sbv = (const device uint4*)SB;
    \\  const half2 bias = half2(1024.0h);
    \\  float C0[16], C1[16];
    \\  for (int i = 0; i < 16; i++) { C0[i] = 0.0f; C1[i] = 0.0f; }
    \\#ifdef TF_INLINE_SUMS
    \\  constexpr int TF_GPS = (TF_GN + TF_SK - 1) / TF_SK;
    \\  threadgroup float xs_all[TF_SK * TF_GPS * 16];
    \\  threadgroup float* XT = xs_all + ks * TF_GPS * 16;
    \\  for (int p = lane; p < (last - first) * 16; p += 32) XT[p] = 0.0f;
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (int p = lane; p < (last - first) * M; p += 32) XT[(p / M) * 16 + p % M] = tf_lane_xsum(X, p % M, first + p / M, M);
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\#define TF_TN2_X0(g) XT[((g) - first) * 16 + mb]
    \\#define TF_TN2_X1(g) XT[((g) - first) * 16 + mb + 8]
    \\#else
    \\#define TF_TN2_X0(g) XS[(g) * stride + mb]
    \\#define TF_TN2_X1(g) XS[(g) * stride + mb + 8]
    \\#endif
    \\#if TF_PF >= 1
    \\  tf_reg_w a_next = {}, b_next = {};
    \\  float x0_next = 0.0f, x1_next = 0.0f;
    \\  if (first < last) {
    \\    a_next = tf_fetch_w(wl0, sbv, first, n0 + nb);
    \\    if (has1) b_next = tf_fetch_w(wl1, sbv, first, n1 + nb);
    \\    x0_next = TF_TN2_X0(first); x1_next = TF_TN2_X1(first);
    \\  }
    \\#endif
    \\#if TF_PF == 2
    \\  tf_reg_w a_next2 = {}, b_next2 = {};
    \\  float x0_next2 = 0.0f, x1_next2 = 0.0f;
    \\  if (first + 1 < last) {
    \\    a_next2 = tf_fetch_w(wl0, sbv, first + 1, n0 + nb);
    \\    if (has1) b_next2 = tf_fetch_w(wl1, sbv, first + 1, n1 + nb);
    \\    x0_next2 = TF_TN2_X0(first + 1); x1_next2 = TF_TN2_X1(first + 1);
    \\  }
    \\#endif
    \\#ifdef TF_UNROLL
    \\  #pragma unroll(TF_UNROLL)
    \\#endif
    \\  for (int g = first; g < last; g++) {
    \\#if TF_PF == 0
    \\    const tf_reg_w cur0 = tf_fetch_w(wl0, sbv, g, n0 + nb);
    \\    const tf_reg_w cur1 = has1 ? tf_fetch_w(wl1, sbv, g, n1 + nb) : cur0;
    \\    const float x0 = TF_TN2_X0(g), x1 = TF_TN2_X1(g);
    \\#else
    \\    const tf_reg_w cur0 = a_next, cur1 = b_next;
    \\    const float x0 = x0_next, x1 = x1_next;
    \\#endif
    \\#if TF_PF == 2
    \\    a_next = a_next2; b_next = b_next2; x0_next = x0_next2; x1_next = x1_next2;
    \\    if (g + 2 < last) {
    \\      a_next2 = tf_fetch_w(wl0, sbv, g + 2, n0 + nb);
    \\      if (has1) b_next2 = tf_fetch_w(wl1, sbv, g + 2, n1 + nb);
    \\      x0_next2 = TF_TN2_X0(g + 2); x1_next2 = TF_TN2_X1(g + 2);
    \\    }
    \\#elif TF_PF == 1
    \\    if (g + 1 < last) {
    \\      a_next = tf_fetch_w(wl0, sbv, g + 1, n0 + nb);
    \\      if (has1) b_next = tf_fetch_w(wl1, sbv, g + 1, n1 + nb);
    \\      x0_next = TF_TN2_X0(g + 1); x1_next = TF_TN2_X1(g + 1);
    \\    }
    \\#endif
    \\    auto x = a.slice(g * GS, 0);
    \\    tf_unpack_w(cur0, b2, bias);
    \\    op.run(x, cb, P);
    \\    for (int j = 0; j < 4; j++) {
    \\      const float s0 = as_type<float>(cur0.q0[j] << 16), b0 = as_type<float>(cur0.q0[j] & 0xFFFF0000u);
    \\      const float s1 = as_type<float>(cur0.q1[j] << 16), b1 = as_type<float>(cur0.q1[j] & 0xFFFF0000u);
    \\      C0[j] = fma(s0, P[j], fma(b0, x0, C0[j]));
    \\      C0[4 + j] = fma(s0, P[4 + j], fma(b0, x1, C0[4 + j]));
    \\      C0[8 + j] = fma(s1, P[8 + j], fma(b1, x0, C0[8 + j]));
    \\      C0[12 + j] = fma(s1, P[12 + j], fma(b1, x1, C0[12 + j]));
    \\    }
    \\    if (has1) {
    \\      tf_unpack_w(cur1, b2, bias);
    \\      op.run(x, cb, P);
    \\      for (int j = 0; j < 4; j++) {
    \\        const float s0 = as_type<float>(cur1.q0[j] << 16), b0 = as_type<float>(cur1.q0[j] & 0xFFFF0000u);
    \\        const float s1 = as_type<float>(cur1.q1[j] << 16), b1 = as_type<float>(cur1.q1[j] & 0xFFFF0000u);
    \\        C1[j] = fma(s0, P[j], fma(b0, x0, C1[j]));
    \\        C1[4 + j] = fma(s0, P[4 + j], fma(b0, x1, C1[4 + j]));
    \\        C1[8 + j] = fma(s1, P[8 + j], fma(b1, x0, C1[8 + j]));
    \\        C1[12 + j] = fma(s1, P[12 + j], fma(b1, x1, C1[12 + j]));
    \\      }
    \\    }
    \\  }
    \\#undef TF_TN2_X0
    \\#undef TF_TN2_X1
    \\#if TF_SK > 1
    \\  threadgroup float part[(TF_SK - 1) * 16 * 32];
    \\  if (ks > 0) for (int i = 0; i < 16; i++) part[((ks - 1) * 16 + i) * 32 + lane] = C0[i];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (ks == 0) for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++) C0[i] += part[((s2 - 1) * 16 + i) * 32 + lane];
    \\#endif
    \\  if (ks == 0)
    \\    for (int i = 0; i < 16; i++) {
    \\      const int m = mb + 8 * ((i >> 2) & 1), n = n0 + nb + 16 * (i >> 3) + (i & 3);
    \\      if (m < M && n < TF_N) Y[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C0[i]);
    \\    }
    \\  if (has1) {
    \\#if TF_SK > 1
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (ks > 0) for (int i = 0; i < 16; i++) part[((ks - 1) * 16 + i) * 32 + lane] = C1[i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (ks == 0) for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++) C1[i] += part[((s2 - 1) * 16 + i) * 32 + lane];
    \\#endif
    \\    if (ks == 0)
    \\      for (int i = 0; i < 16; i++) {
    \\        const int m = mb + 8 * ((i >> 2) & 1), n = n1 + nb + 16 * (i >> 3) + (i & 3);
    \\        if (m < M && n < TF_N) Y[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C1[i]);
    \\      }
    \\  }
    \\}
    \\
;

pub const kernel_sg_m =
    \\TF_TG_ATTR
    \\[[kernel]] void tf_lane_reg(const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    \\    const device bfloat* SB [[buffer(2)]], const device int* mdims [[buffer(3)]], device TF_OUT* Y [[buffer(4)]],
    \\    const device float* XS [[buffer(5)]], uint sgi [[simdgroup_index_in_threadgroup]],
    \\    uint lanei [[thread_index_in_simdgroup]], uint2 tg_raw [[threadgroup_position_in_grid]]
    \\#if TF_SWIZZLE > 1
    \\    , uint2 ntg [[threadgroups_per_grid]]
    \\#endif
    \\    ) {
    \\#if TF_SWIZZLE > 1
    \\  const uint2 tg = tf_swizzle_tg(tg_raw, ntg);
    \\#else
    \\  const uint2 tg = tg_raw;
    \\#endif
    \\  const int r0 = int(tg.y) * (16 * TF_SGM), rem = mdims[0] - r0;
    \\  if (rem <= 0) return;
    \\  const int ks = int(sgi) % TF_SK, sm = int(sgi) / TF_SK, lane = int(lanei);
    \\  const int r_sm = r0 + sm * 16;
    \\  const int M_sm = clamp(mdims[0] - r_sm, 0, 16);
    \\  const bool active = M_sm > 0;
    \\  const int stride = mdims[1], tile = tf_tile(int(tg.x)), n0 = tile * NT;
    \\  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1), mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
    \\  const int first = TF_G0 + (ks * TF_GN) / TF_SK, last = TF_G0 + ((ks + 1) * TF_GN) / TF_SK;
    \\  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  const device bfloat* Xsm = X + (size_t)(active ? r_sm : r0) * TF_K;
    \\  const int M_view = active ? M_sm : 1;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)Xsm, dextents<int32_t, 2>(TF_K, M_view));
    \\  auto a0 = a.slice(0, 0);
    \\  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    \\  auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    \\  thread half2* b2 = (thread half2*)&cb[0];
    \\  const device uint4* wl = W + (size_t)tile * KG * 32 * TF_REG_QUADS + lane;
    \\  const device uint4* sbv = (const device uint4*)SB;
    \\  const half2 bias = half2(1024.0h);
    \\  float C[16];
    \\  for (int i = 0; i < 16; i++) C[i] = 0.0f;
    \\  threadgroup tf_reg_w w_shared[2][TF_SK * 32];
    \\  tf_reg_w p0 = {};
    \\  if (sm == 0 && first < last) p0 = tf_fetch_w(wl, sbv, first, n0 + nb);
    \\#if TF_PF == 2
    \\  tf_reg_w p1 = {};
    \\  if (sm == 0 && first + 1 < last) p1 = tf_fetch_w(wl, sbv, first + 1, n0 + nb);
    \\#endif
    \\  const device float* XSsm = XS + (active ? r_sm : r0);
    \\  const int max_iters = (TF_GN + TF_SK - 1) / TF_SK;
    \\#ifdef TF_UNROLL
    \\  #pragma unroll(TF_UNROLL)
    \\#endif
    \\  for (int it = 0; it < max_iters; it++) {
    \\    const int g = first + it;
    \\    const bool in_g = g < last;
    \\    const int slot = it & 1;
    \\    if (sm == 0 && in_g) w_shared[slot][ks * 32 + lane] = p0;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sm == 0) {
    \\#if TF_PF == 2
    \\      p0 = p1;
    \\      if (g + 2 < last) p1 = tf_fetch_w(wl, sbv, g + 2, n0 + nb);
    \\#else
    \\      if (g + 1 < last) p0 = tf_fetch_w(wl, sbv, g + 1, n0 + nb);
    \\#endif
    \\    }
    \\    if (active && in_g) {
    \\      const tf_reg_w cur = w_shared[slot][ks * 32 + lane];
    \\      const float x0 = XSsm[g * stride + mb], x1 = XSsm[g * stride + mb + 8];
    \\      tf_unpack_w(cur, b2, bias);
    \\      auto x = a.slice(g * GS, 0);
    \\      op.run(x, cb, P);
    \\      for (int j = 0; j < 4; j++) {
    \\        const float s0 = as_type<float>(cur.q0[j] << 16), b0 = as_type<float>(cur.q0[j] & 0xFFFF0000u);
    \\        const float s1 = as_type<float>(cur.q1[j] << 16), b1 = as_type<float>(cur.q1[j] & 0xFFFF0000u);
    \\        C[j] = fma(s0, P[j], fma(b0, x0, C[j]));
    \\        C[4 + j] = fma(s0, P[4 + j], fma(b0, x1, C[4 + j]));
    \\        C[8 + j] = fma(s1, P[8 + j], fma(b1, x0, C[8 + j]));
    \\        C[12 + j] = fma(s1, P[12 + j], fma(b1, x1, C[12 + j]));
    \\      }
    \\    }
    \\  }
    \\#if TF_SK > 1
    \\  threadgroup float part[(TF_SK - 1) * TF_SGM * 16 * 32];
    \\  if (ks > 0 && active) for (int i = 0; i < 16; i++) part[(((ks - 1) * TF_SGM + sm) * 16 + i) * 32 + lane] = C[i];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (ks == 0 && active)
    \\    for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++) C[i] += part[(((s2 - 1) * TF_SGM + sm) * 16 + i) * 32 + lane];
    \\#endif
    \\  if (ks == 0 && active) {
    \\    device TF_OUT* Ysm = Y + (size_t)r_sm * TF_YS;
    \\    for (int i = 0; i < 16; i++) {
    \\      const int m = mb + 8 * ((i >> 2) & 1), n = n0 + nb + 16 * (i >> 3) + (i & 3);
    \\      if (m < M_sm && n < TF_N) Ysm[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C[i]);
    \\    }
    \\  }
    \\}
    \\
;

pub const kernel_rm2_tn2 =
    \\TF_TG_ATTR
    \\[[kernel]] void tf_lane_reg(const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    \\    const device bfloat* SB [[buffer(2)]], const device int* mdims [[buffer(3)]], device TF_OUT* Y [[buffer(4)]],
    \\    const device float* XS [[buffer(5)]], uint sgi [[simdgroup_index_in_threadgroup]],
    \\    uint lanei [[thread_index_in_simdgroup]], uint2 tg_raw [[threadgroup_position_in_grid]]
    \\#if TF_SWIZZLE > 1
    \\    , uint2 ntg [[threadgroups_per_grid]]
    \\#endif
    \\    ) {
    \\#if TF_SWIZZLE > 1
    \\  const uint2 tg = tf_swizzle_tg(tg_raw, ntg);
    \\#else
    \\  const uint2 tg = tg_raw;
    \\#endif
    \\  const int r0 = int(tg.y) * 32, rem = mdims[0] - r0;
    \\  if (rem <= 0) return;
    \\  const int t0 = int(tg.x) * 2;
    \\  if (t0 >= TF_TILES) return;
    \\  const bool has1 = (t0 + 1) < TF_TILES;
    \\  const int tile0 = tf_tile(t0), tile1 = has1 ? tf_tile(t0 + 1) : tile0;
    \\  const int n0 = tile0 * NT, n1 = tile1 * NT;
    \\  X += (size_t)r0 * TF_K;
    \\  Y += (size_t)r0 * TF_YS;
    \\  XS += r0;
    \\  const int lane = int(lanei), ks = int(sgi), M_all = min(rem, 32), stride = mdims[1], max_r = M_all - 1;
    \\  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1), mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
    \\  const int first = TF_G0 + (ks * TF_GN) / TF_SK, last = TF_G0 + ((ks + 1) * TF_GN) / TF_SK;
    \\  constexpr auto desc = matmul2d_descriptor(32, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)X, dextents<int32_t, 2>(TF_K, M_all));
    \\  auto a0 = a.slice(0, 0);
    \\  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    \\  auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    \\  thread half2* b2 = (thread half2*)&cb[0];
    \\  const device uint4* wl0 = W + (size_t)tile0 * KG * 32 * TF_REG_QUADS + lane;
    \\  const device uint4* wl1 = W + (size_t)tile1 * KG * 32 * TF_REG_QUADS + lane;
    \\  const device uint4* sbv = (const device uint4*)SB;
    \\  const half2 bias = half2(1024.0h);
    \\  float C0[2][16], C1[2][16];
    \\  #pragma unroll
    \\  for (int rb = 0; rb < 2; rb++) for (int i = 0; i < 16; i++) { C0[rb][i] = 0.0f; C1[rb][i] = 0.0f; }
    \\#if TF_PF >= 1
    \\  tf_reg_w a_next = {}, b_next = {};
    \\  if (first < last) {
    \\    a_next = tf_fetch_w(wl0, sbv, first, n0 + nb);
    \\    if (has1) b_next = tf_fetch_w(wl1, sbv, first, n1 + nb);
    \\  }
    \\#endif
    \\#ifdef TF_UNROLL
    \\  #pragma unroll(TF_UNROLL)
    \\#endif
    \\  for (int g = first; g < last; g++) {
    \\#if TF_PF == 0
    \\    const tf_reg_w cur0 = tf_fetch_w(wl0, sbv, g, n0 + nb);
    \\    const tf_reg_w cur1 = has1 ? tf_fetch_w(wl1, sbv, g, n1 + nb) : cur0;
    \\#else
    \\    const tf_reg_w cur0 = a_next, cur1 = b_next;
    \\    if (g + 1 < last) {
    \\      a_next = tf_fetch_w(wl0, sbv, g + 1, n0 + nb);
    \\      if (has1) b_next = tf_fetch_w(wl1, sbv, g + 1, n1 + nb);
    \\    }
    \\#endif
    \\    const int xsg = g * stride;
    \\    const float x0a = XS[xsg + min(mb, max_r)], x1a = XS[xsg + min(mb + 8, max_r)];
    \\    const float x0b = XS[xsg + min(16 + mb, max_r)], x1b = XS[xsg + min(24 + mb, max_r)];
    \\    auto x = a.slice(g * GS, 0);
    \\    tf_unpack_w(cur0, b2, bias);
    \\    op.run(x, cb, P);
    \\    #pragma unroll
    \\    for (int j = 0; j < 4; j++) {
    \\      const float s0 = as_type<float>(cur0.q0[j] << 16), b0 = as_type<float>(cur0.q0[j] & 0xFFFF0000u);
    \\      const float s1 = as_type<float>(cur0.q1[j] << 16), b1 = as_type<float>(cur0.q1[j] & 0xFFFF0000u);
    \\      C0[0][j] = fma(s0, P[j], fma(b0, x0a, C0[0][j]));
    \\      C0[0][4 + j] = fma(s0, P[4 + j], fma(b0, x1a, C0[0][4 + j]));
    \\      C0[0][8 + j] = fma(s1, P[8 + j], fma(b1, x0a, C0[0][8 + j]));
    \\      C0[0][12 + j] = fma(s1, P[12 + j], fma(b1, x1a, C0[0][12 + j]));
    \\      C0[1][j] = fma(s0, P[16 + j], fma(b0, x0b, C0[1][j]));
    \\      C0[1][4 + j] = fma(s0, P[20 + j], fma(b0, x1b, C0[1][4 + j]));
    \\      C0[1][8 + j] = fma(s1, P[24 + j], fma(b1, x0b, C0[1][8 + j]));
    \\      C0[1][12 + j] = fma(s1, P[28 + j], fma(b1, x1b, C0[1][12 + j]));
    \\    }
    \\    if (has1) {
    \\      tf_unpack_w(cur1, b2, bias);
    \\      op.run(x, cb, P);
    \\      #pragma unroll
    \\      for (int j = 0; j < 4; j++) {
    \\        const float s0 = as_type<float>(cur1.q0[j] << 16), b0 = as_type<float>(cur1.q0[j] & 0xFFFF0000u);
    \\        const float s1 = as_type<float>(cur1.q1[j] << 16), b1 = as_type<float>(cur1.q1[j] & 0xFFFF0000u);
    \\        C1[0][j] = fma(s0, P[j], fma(b0, x0a, C1[0][j]));
    \\        C1[0][4 + j] = fma(s0, P[4 + j], fma(b0, x1a, C1[0][4 + j]));
    \\        C1[0][8 + j] = fma(s1, P[8 + j], fma(b1, x0a, C1[0][8 + j]));
    \\        C1[0][12 + j] = fma(s1, P[12 + j], fma(b1, x1a, C1[0][12 + j]));
    \\        C1[1][j] = fma(s0, P[16 + j], fma(b0, x0b, C1[1][j]));
    \\        C1[1][4 + j] = fma(s0, P[20 + j], fma(b0, x1b, C1[1][4 + j]));
    \\        C1[1][8 + j] = fma(s1, P[24 + j], fma(b1, x0b, C1[1][8 + j]));
    \\        C1[1][12 + j] = fma(s1, P[28 + j], fma(b1, x1b, C1[1][12 + j]));
    \\      }
    \\    }
    \\  }
    \\#if TF_SK > 1
    \\  threadgroup float part[(TF_SK - 1) * 16 * 32];
    \\#endif
    \\  const int RB = (M_all + 15) / 16;
    \\  for (int rb = 0; rb < RB; rb++) {
    \\    const int M_r = min(M_all - rb * 16, 16);
    \\    device TF_OUT* Yr = Y + (size_t)rb * 16 * TF_YS;
    \\#if TF_SK > 1
    \\    if (ks > 0) for (int i = 0; i < 16; i++) part[((ks - 1) * 16 + i) * 32 + lane] = C0[rb][i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (ks == 0) for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++) C0[rb][i] += part[((s2 - 1) * 16 + i) * 32 + lane];
    \\#endif
    \\    if (ks == 0)
    \\      for (int i = 0; i < 16; i++) {
    \\        const int m = mb + 8 * ((i >> 2) & 1), n = n0 + nb + 16 * (i >> 3) + (i & 3);
    \\        if (m < M_r && n < TF_N) Yr[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C0[rb][i]);
    \\      }
    \\    if (has1) {
    \\#if TF_SK > 1
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (ks > 0) for (int i = 0; i < 16; i++) part[((ks - 1) * 16 + i) * 32 + lane] = C1[rb][i];
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (ks == 0) for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++) C1[rb][i] += part[((s2 - 1) * 16 + i) * 32 + lane];
    \\#endif
    \\      if (ks == 0)
    \\        for (int i = 0; i < 16; i++) {
    \\          const int m = mb + 8 * ((i >> 2) & 1), n = n1 + nb + 16 * (i >> 3) + (i & 3);
    \\          if (m < M_r && n < TF_N) Yr[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C1[rb][i]);
    \\        }
    \\    }
    \\#if TF_SK > 1
    \\    if (rb + 1 < RB) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\#endif
    \\  }
    \\}
    \\
;
