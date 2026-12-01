//! High-arithmetic-intensity M>1 Metal 4 Tensor-Core tiles (SGM2/4·TN2 cooperative & RM1·TN4 wide-N).

/// Cooperative multi-simdgroup-M + dual-N tile (32x64 / 64x64): sm=0 and sm=1 issue parallel tile fetches into TGEM.
pub const kernel_sg_m_tn2 =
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
    \\  const int t0 = int(tg.x) * 2;
    \\  if (t0 >= TF_TILES) return;
    \\  const bool has1 = (t0 + 1) < TF_TILES;
    \\  const int tile0 = tf_tile(t0), tile1 = has1 ? tf_tile(t0 + 1) : tile0;
    \\  const int n0 = tile0 * NT, n1 = tile1 * NT;
    \\  const int ks = int(sgi) % TF_SK, sm = int(sgi) / TF_SK, lane = int(lanei);
    \\  const int r_sm = r0 + sm * 16;
    \\  const int M_sm = clamp(mdims[0] - r_sm, 0, 16);
    \\  const bool active = M_sm > 0;
    \\  const int stride = mdims[1];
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
    \\  const device uint4* wl0 = W + (size_t)tile0 * KG * 32 * TF_REG_QUADS + lane;
    \\  const device uint4* wl1 = W + (size_t)tile1 * KG * 32 * TF_REG_QUADS + lane;
    \\  const device uint4* sbv = (const device uint4*)SB;
    \\  const half2 bias = half2(1024.0h);
    \\  float C0[16], C1[16];
    \\  for (int i = 0; i < 16; i++) { C0[i] = 0.0f; C1[i] = 0.0f; }
    \\  threadgroup tf_reg_w w_shared[2][TF_SK * 32];
    \\  const device uint4* my_wl = (sm == 0) ? wl0 : wl1;
    \\  const int my_n = (sm == 0) ? n0 : n1;
    \\  const bool is_loader = (sm == 0) || (sm == 1 && has1);
    \\#if TF_PF >= 1
    \\  tf_reg_w p_next = {};
    \\  if (is_loader && first < last) p_next = tf_fetch_w(my_wl, sbv, first, my_n + nb);
    \\#endif
    \\  const device float* XSsm = XS + (active ? r_sm : r0);
    \\  const int max_iters = (TF_GN + TF_SK - 1) / TF_SK;
    \\#ifdef TF_UNROLL
    \\  #pragma unroll(TF_UNROLL)
    \\#endif
    \\  for (int it = 0; it < max_iters; it++) {
    \\    const int g = first + it;
    \\    const bool in_g = g < last;
    \\    if (is_loader && in_g) {
    \\#if TF_PF >= 1
    \\      w_shared[sm][ks * 32 + lane] = p_next;
    \\#else
    \\      w_shared[sm][ks * 32 + lane] = tf_fetch_w(my_wl, sbv, g, my_n + nb);
    \\#endif
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\#if TF_PF >= 1
    \\    if (is_loader && g + 1 < last) p_next = tf_fetch_w(my_wl, sbv, g + 1, my_n + nb);
    \\#endif
    \\    if (active && in_g) {
    \\      const float x0 = XSsm[g * stride + mb], x1 = XSsm[g * stride + mb + 8];
    \\      auto x = a.slice(g * GS, 0);
    \\      const tf_reg_w cur0 = w_shared[0][ks * 32 + lane];
    \\      tf_unpack_w(cur0, b2, bias);
    \\      op.run(x, cb, P);
    \\      #pragma unroll
    \\      for (int j = 0; j < 4; j++) {
    \\        const float s0 = as_type<float>(cur0.q0[j] << 16), b0 = as_type<float>(cur0.q0[j] & 0xFFFF0000u);
    \\        const float s1 = as_type<float>(cur0.q1[j] << 16), b1 = as_type<float>(cur0.q1[j] & 0xFFFF0000u);
    \\        C0[j] = fma(s0, P[j], fma(b0, x0, C0[j]));
    \\        C0[4 + j] = fma(s0, P[4 + j], fma(b0, x1, C0[4 + j]));
    \\        C0[8 + j] = fma(s1, P[8 + j], fma(b1, x0, C0[8 + j]));
    \\        C0[12 + j] = fma(s1, P[12 + j], fma(b1, x1, C0[12 + j]));
    \\      }
    \\      if (has1) {
    \\        const tf_reg_w cur1 = w_shared[1][ks * 32 + lane];
    \\        tf_unpack_w(cur1, b2, bias);
    \\        op.run(x, cb, P);
    \\        #pragma unroll
    \\        for (int j = 0; j < 4; j++) {
    \\          const float s0 = as_type<float>(cur1.q0[j] << 16), b0 = as_type<float>(cur1.q0[j] & 0xFFFF0000u);
    \\          const float s1 = as_type<float>(cur1.q1[j] << 16), b1 = as_type<float>(cur1.q1[j] & 0xFFFF0000u);
    \\          C1[j] = fma(s0, P[j], fma(b0, x0, C1[j]));
    \\          C1[4 + j] = fma(s0, P[4 + j], fma(b0, x1, C1[4 + j]));
    \\          C1[8 + j] = fma(s1, P[8 + j], fma(b1, x0, C1[8 + j]));
    \\          C1[12 + j] = fma(s1, P[12 + j], fma(b1, x1, C1[12 + j]));
    \\        }
    \\      }
    \\    }
    \\    if (it + 1 < max_iters) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\#if TF_SK > 1
    \\  threadgroup float part[(TF_SK - 1) * TF_SGM * 16 * 32];
    \\  if (ks > 0 && active) for (int i = 0; i < 16; i++) part[(((ks - 1) * TF_SGM + sm) * 16 + i) * 32 + lane] = C0[i];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (ks == 0 && active)
    \\    for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++) C0[i] += part[(((s2 - 1) * TF_SGM + sm) * 16 + i) * 32 + lane];
    \\#endif
    \\  if (ks == 0 && active) {
    \\    device TF_OUT* Ysm = Y + (size_t)r_sm * TF_YS;
    \\    for (int i = 0; i < 16; i++) {
    \\      const int m = mb + 8 * ((i >> 2) & 1), n = n0 + nb + 16 * (i >> 3) + (i & 3);
    \\      if (m < M_sm && n < TF_N) Ysm[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C0[i]);
    \\    }
    \\  }
    \\  if (has1) {
    \\#if TF_SK > 1
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (ks > 0 && active) for (int i = 0; i < 16; i++) part[(((ks - 1) * TF_SGM + sm) * 16 + i) * 32 + lane] = C1[i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (ks == 0 && active)
    \\      for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++) C1[i] += part[(((s2 - 1) * TF_SGM + sm) * 16 + i) * 32 + lane];
    \\#endif
    \\    if (ks == 0 && active) {
    \\      device TF_OUT* Ysm = Y + (size_t)r_sm * TF_YS;
    \\      for (int i = 0; i < 16; i++) {
    \\        const int m = mb + 8 * ((i >> 2) & 1), n = n1 + nb + 16 * (i >> 3) + (i & 3);
    \\        if (m < M_sm && n < TF_N) Ysm[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C1[i]);
    \\      }
    \\    }
    \\  }
    \\}
    \\
;

/// Wide 16x128 tile (RM1·TN4): 4x X activation reuse across 128 output columns for batched/speculative M=2..16 & prefill.
pub const kernel_tn4 =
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
    \\  const int t0 = int(tg.x) * 4;
    \\  if (t0 >= TF_TILES) return;
    \\  const int n_tiles = min(4, TF_TILES - t0);
    \\  int nt_n[4];
    \\  const device uint4* wl[4];
    \\  for (int k = 0; k < 4; k++) {
    \\    const int tk = tf_tile(k < n_tiles ? t0 + k : t0);
    \\    nt_n[k] = tk * NT;
    \\    wl[k] = W + (size_t)tk * KG * 32 * TF_REG_QUADS + lane;
    \\  }
    \\  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1), mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
    \\  const int first = TF_G0 + (ks * TF_GN) / TF_SK, last = TF_G0 + ((ks + 1) * TF_GN) / TF_SK;
    \\  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)X, dextents<int32_t, 2>(TF_K, M));
    \\  auto a0 = a.slice(0, 0);
    \\  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    \\  auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    \\  thread half2* b2 = (thread half2*)&cb[0];
    \\  const device uint4* sbv = (const device uint4*)SB;
    \\  const half2 bias = half2(1024.0h);
    \\  float C[4][16];
    \\  #pragma unroll
    \\  for (int k = 0; k < 4; k++) for (int i = 0; i < 16; i++) C[k][i] = 0.0f;
    \\#ifdef TF_INLINE_SUMS
    \\  constexpr int TF_GPS = (TF_GN + TF_SK - 1) / TF_SK;
    \\  threadgroup float xs_all[TF_SK * TF_GPS * 16];
    \\  threadgroup float* XT = xs_all + ks * TF_GPS * 16;
    \\  for (int p = lane; p < (last - first) * 16; p += 32) XT[p] = 0.0f;
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (int p = lane; p < (last - first) * M; p += 32) XT[(p / M) * 16 + p % M] = tf_lane_xsum(X, p % M, first + p / M, M);
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\#define TF_TN4_X0(g) XT[((g) - first) * 16 + mb]
    \\#define TF_TN4_X1(g) XT[((g) - first) * 16 + mb + 8]
    \\#else
    \\#define TF_TN4_X0(g) XS[(g) * stride + mb]
    \\#define TF_TN4_X1(g) XS[(g) * stride + mb + 8]
    \\#endif
    \\#ifdef TF_UNROLL
    \\  #pragma unroll(TF_UNROLL)
    \\#endif
    \\  for (int g = first; g < last; g++) {
    \\    const float x0 = TF_TN4_X0(g), x1 = TF_TN4_X1(g);
    \\    auto x = a.slice(g * GS, 0);
    \\#if TF_PF >= 1
    \\    tf_reg_w cur = tf_fetch_w(wl[0], sbv, g, nt_n[0] + nb);
    \\    #pragma unroll
    \\    for (int k = 0; k < 4; k++) {
    \\      if (k < n_tiles) {
    \\        tf_reg_w nxt = (k + 1 < n_tiles) ? tf_fetch_w(wl[k + 1], sbv, g, nt_n[k + 1] + nb) : cur;
    \\        tf_unpack_w(cur, b2, bias);
    \\        op.run(x, cb, P);
    \\        #pragma unroll
    \\        for (int j = 0; j < 4; j++) {
    \\          const float s0 = as_type<float>(cur.q0[j] << 16), b0 = as_type<float>(cur.q0[j] & 0xFFFF0000u);
    \\          const float s1 = as_type<float>(cur.q1[j] << 16), b1 = as_type<float>(cur.q1[j] & 0xFFFF0000u);
    \\          C[k][j] = fma(s0, P[j], fma(b0, x0, C[k][j]));
    \\          C[k][4 + j] = fma(s0, P[4 + j], fma(b0, x1, C[k][4 + j]));
    \\          C[k][8 + j] = fma(s1, P[8 + j], fma(b1, x0, C[k][8 + j]));
    \\          C[k][12 + j] = fma(s1, P[12 + j], fma(b1, x1, C[k][12 + j]));
    \\        }
    \\        cur = nxt;
    \\      }
    \\    }
    \\#else
    \\    #pragma unroll
    \\    for (int k = 0; k < 4; k++) {
    \\      if (k < n_tiles) {
    \\        const tf_reg_w cur = tf_fetch_w(wl[k], sbv, g, nt_n[k] + nb);
    \\        tf_unpack_w(cur, b2, bias);
    \\        op.run(x, cb, P);
    \\        #pragma unroll
    \\        for (int j = 0; j < 4; j++) {
    \\          const float s0 = as_type<float>(cur.q0[j] << 16), b0 = as_type<float>(cur.q0[j] & 0xFFFF0000u);
    \\          const float s1 = as_type<float>(cur.q1[j] << 16), b1 = as_type<float>(cur.q1[j] & 0xFFFF0000u);
    \\          C[k][j] = fma(s0, P[j], fma(b0, x0, C[k][j]));
    \\          C[k][4 + j] = fma(s0, P[4 + j], fma(b0, x1, C[k][4 + j]));
    \\          C[k][8 + j] = fma(s1, P[8 + j], fma(b1, x0, C[k][8 + j]));
    \\          C[k][12 + j] = fma(s1, P[12 + j], fma(b1, x1, C[k][12 + j]));
    \\        }
    \\      }
    \\    }
    \\#endif
    \\  }
    \\#undef TF_TN4_X0
    \\#undef TF_TN4_X1
    \\#if TF_SK > 1
    \\  threadgroup float part[(TF_SK - 1) * 16 * 32];
    \\#endif
    \\  for (int k = 0; k < 4; k++) {
    \\    if (k >= n_tiles) break;
    \\#if TF_SK > 1
    \\    if (k > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (ks > 0) for (int i = 0; i < 16; i++) part[((ks - 1) * 16 + i) * 32 + lane] = C[k][i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (ks == 0) for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++) C[k][i] += part[((s2 - 1) * 16 + i) * 32 + lane];
    \\#endif
    \\    if (ks == 0)
    \\      for (int i = 0; i < 16; i++) {
    \\        const int m = mb + 8 * ((i >> 2) & 1), n = nt_n[k] + nb + 16 * (i >> 3) + (i & 3);
    \\        if (m < M && n < TF_N) Y[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C[k][i]);
    \\      }
    \\  }
    \\}
    \\
;
