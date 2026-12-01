//! Compact M=1 single-row Metal 4 decode kernels (TN=1/2/4): branchless prefetched + single-barrier + 16x smaller TGEM.

pub const kernel_m1 =
    \\#if TF_BITS == 8
    \\struct tf_m1_load { uint4 w[4]; uint4 q0, q1; float x0; };
    \\#define TF_M1_CODES(wl, g) {wl[(size_t)(g) * 128], wl[(size_t)(g) * 128 + 32], wl[(size_t)(g) * 128 + 64], wl[(size_t)(g) * 128 + 96]}
    \\#else
    \\struct tf_m1_load { uint4 w0, w1, q0, q1; float x0; };
    \\#define TF_M1_CODES(wl, g) wl[(size_t)(g) * 64], wl[(size_t)(g) * 64 + 32]
    \\#endif
    \\inline tf_m1_load tf_m1_fetch(const device uint4* wl, const device uint4* sbv, const device float* XS, int g, int n, int stride) {
    \\  return {TF_M1_CODES(wl, g), sbv[((size_t)g * TF_N + n) / 4], sbv[((size_t)g * TF_N + n + 16) / 4], XS[g * stride]};
    \\}
    \\#ifdef TF_INLINE_SUMS
    \\inline tf_m1_load tf_m1_fetch_tg(const device uint4* wl, const device uint4* sbv, const threadgroup float* XT, int g, int first, int n) {
    \\  return {TF_M1_CODES(wl, g), sbv[((size_t)g * TF_N + n) / 4], sbv[((size_t)g * TF_N + n + 16) / 4], XT[g - first]};
    \\}
    \\#endif
    \\TF_TG_ATTR
    \\[[kernel]] void tf_lane_reg(const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    \\    const device bfloat* SB [[buffer(2)]], const device int* mdims [[buffer(3)]], device TF_OUT* Y [[buffer(4)]],
    \\    const device float* XS [[buffer(5)]], uint sgi [[simdgroup_index_in_threadgroup]],
    \\    uint lanei [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    \\  if (mdims[0] <= 0 || tg.y != 0) return;
    \\  const int lane = int(lanei), ks = int(sgi), stride = mdims[1];
    \\  const int tile = tf_tile(int(tg.x)), n0 = tile * NT;
    \\  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1), mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
    \\  const int first = TF_G0 + (ks * TF_GN) / TF_SK, last = TF_G0 + ((ks + 1) * TF_GN) / TF_SK;
    \\  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)X, dextents<int32_t, 2>(TF_K, 1));
    \\  auto a0 = a.slice(0, 0);
    \\  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    \\  auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    \\  thread half2* b2 = (thread half2*)&cb[0];
    \\  const device uint4* wl = W + (size_t)tile * KG * 32 * TF_REG_QUADS + lane;
    \\  const device uint4* sbv = (const device uint4*)SB;
    \\  const half2 bias = half2(1024.0h);
    \\  float C[8];
    \\  for (int i = 0; i < 8; i++) C[i] = 0.0f;
    \\#ifdef TF_INLINE_SUMS
    \\  constexpr int TF_GPS = (TF_GN + TF_SK - 1) / TF_SK;
    \\  threadgroup float xs_all[TF_SK * TF_GPS];
    \\  threadgroup float* XT = xs_all + ks * TF_GPS;
    \\  for (int p = lane; p < last - first; p += 32) XT[p] = tf_lane_xsum(X, 0, first + p, 1);
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\#define TF_M1_FETCH(g) tf_m1_fetch_tg(wl, sbv, XT, g, first, n0 + nb)
    \\#else
    \\#define TF_M1_FETCH(g) tf_m1_fetch(wl, sbv, XS, g, n0 + nb, stride)
    \\#endif
    \\#if TF_PF >= 1
    \\  tf_m1_load p0 = {};
    \\  if (first < last) p0 = TF_M1_FETCH(first);
    \\#endif
    \\#if TF_PF == 2
    \\  tf_m1_load p1 = {};
    \\  if (first + 1 < last) p1 = TF_M1_FETCH(first + 1);
    \\#endif
    \\#ifdef TF_UNROLL
    \\  #pragma unroll(TF_UNROLL)
    \\#endif
    \\  for (int g = first; g < last; g++) {
    \\#if TF_PF == 0
    \\    const tf_m1_load cur = TF_M1_FETCH(g);
    \\#else
    \\    const tf_m1_load cur = p0;
    \\#endif
    \\#if TF_BITS == 8
    \\    #pragma unroll
    \\    for (int w = 0; w < 8; w++) {
    \\      const int e = 16 * (w & 1) + 2 * (w >> 1);
    \\      const uint wa = cur.w[w >> 1][2 * (w & 1)], wc = cur.w[w >> 1][2 * (w & 1) + 1];
    \\      b2[e] = as_type<half2>((wa & 0xFFu) | ((wa << 8) & 0x00FF0000u) | 0x64006400u) - bias;
    \\      b2[e + 1] = as_type<half2>(((wa >> 16) & 0xFFu) | ((wa >> 8) & 0x00FF0000u) | 0x64006400u) - bias;
    \\      b2[e + 8] = as_type<half2>((wc & 0xFFu) | ((wc << 8) & 0x00FF0000u) | 0x64006400u) - bias;
    \\      b2[e + 9] = as_type<half2>(((wc >> 16) & 0xFFu) | ((wc >> 8) & 0x00FF0000u) | 0x64006400u) - bias;
    \\    }
    \\#else
    \\    #pragma unroll
    \\    for (int w = 0; w < 8; w++) {
    \\      const int e = 16 * (w & 1) + 2 * (w >> 1);
    \\      const uint word = w < 4 ? cur.w0[w] : cur.w1[w - 4], lo = word & 0x0F0F0F0Fu, hi = (word >> 4) & 0x0F0F0F0Fu;
    \\      b2[e] = as_type<half2>((lo & 0x00FF00FFu) | 0x64006400u) - bias;
    \\      b2[e + 1] = as_type<half2>((hi & 0x00FF00FFu) | 0x64006400u) - bias;
    \\      b2[e + 8] = as_type<half2>(((lo >> 8) & 0x00FF00FFu) | 0x64006400u) - bias;
    \\      b2[e + 9] = as_type<half2>(((hi >> 8) & 0x00FF00FFu) | 0x64006400u) - bias;
    \\    }
    \\#endif
    \\#if TF_PF == 2
    \\    p0 = p1;
    \\    if (g + 2 < last) p1 = TF_M1_FETCH(g + 2);
    \\#elif TF_PF == 1
    \\    if (g + 1 < last) p0 = TF_M1_FETCH(g + 1);
    \\#endif
    \\    auto x = a.slice(g * GS, 0);
    \\    op.run(x, cb, P);
    \\    #pragma unroll
    \\    for (int j = 0; j < 4; j++) {
    \\      const float s0 = as_type<float>(cur.q0[j] << 16), b0 = as_type<float>(cur.q0[j] & 0xFFFF0000u);
    \\      const float s1 = as_type<float>(cur.q1[j] << 16), b1 = as_type<float>(cur.q1[j] & 0xFFFF0000u);
    \\      C[j] = fma(s0, P[j], fma(b0, cur.x0, C[j]));
    \\      C[4 + j] = fma(s1, P[8 + j], fma(b1, cur.x0, C[4 + j]));
    \\    }
    \\  }
    \\#undef TF_M1_FETCH
    \\#if TF_SK > 1
    \\  threadgroup float part[(TF_SK - 1) * 32];
    \\  const int slot4 = (lane & 1) | ((lane >> 2) & 2);
    \\  if (ks > 0 && mb == 0) {
    \\    const int b = (ks - 1) * 32 + slot4 * 8;
    \\    for (int i = 0; i < 8; i++) part[b + i] = C[i];
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (ks == 0 && mb == 0) {
    \\    const int off = slot4 * 8;
    \\    for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 8; i++) C[i] += part[(s2 - 1) * 32 + off + i];
    \\  }
    \\#endif
    \\  if (ks == 0 && mb == 0) {
    \\    for (int j = 0; j < 4; j++) {
    \\      const int n1 = n0 + nb + j, n2 = n1 + 16;
    \\      if (n1 < TF_N) Y[n1] = static_cast<TF_OUT>(C[j]);
    \\      if (n2 < TF_N) Y[n2] = static_cast<TF_OUT>(C[4 + j]);
    \\    }
    \\  }
    \\}
    \\
;

pub const kernel_m1_tn2 =
    \\TF_TG_ATTR
    \\[[kernel]] void tf_lane_reg(const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    \\    const device bfloat* SB [[buffer(2)]], const device int* mdims [[buffer(3)]], device TF_OUT* Y [[buffer(4)]],
    \\    const device float* XS [[buffer(5)]], uint sgi [[simdgroup_index_in_threadgroup]],
    \\    uint lanei [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    \\  if (mdims[0] <= 0 || tg.y != 0) return;
    \\  const int t0 = int(tg.x) * 2;
    \\  if (t0 >= TF_TILES) return;
    \\  const bool has1 = (t0 + 1) < TF_TILES;
    \\  const int tile0 = tf_tile(t0), tile1 = has1 ? tf_tile(t0 + 1) : tile0;
    \\  const int n0 = tile0 * NT, n1 = tile1 * NT;
    \\  const int lane = int(lanei), ks = int(sgi), stride = mdims[1];
    \\  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1), mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
    \\  const int first = TF_G0 + (ks * TF_GN) / TF_SK, last = TF_G0 + ((ks + 1) * TF_GN) / TF_SK;
    \\  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)X, dextents<int32_t, 2>(TF_K, 1));
    \\  auto a0 = a.slice(0, 0);
    \\  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    \\  auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    \\  thread half2* b2 = (thread half2*)&cb[0];
    \\  const device uint4* wl0 = W + (size_t)tile0 * KG * 32 * TF_REG_QUADS + lane;
    \\  const device uint4* wl1 = W + (size_t)tile1 * KG * 32 * TF_REG_QUADS + lane;
    \\  const device uint4* sbv = (const device uint4*)SB;
    \\  const half2 bias = half2(1024.0h);
    \\  float C0[8], C1[8];
    \\  for (int i = 0; i < 8; i++) { C0[i] = 0.0f; C1[i] = 0.0f; }
    \\#ifdef TF_INLINE_SUMS
    \\  constexpr int TF_GPS = (TF_GN + TF_SK - 1) / TF_SK;
    \\  threadgroup float xs_all[TF_SK * TF_GPS];
    \\  threadgroup float* XT = xs_all + ks * TF_GPS;
    \\  for (int p = lane; p < last - first; p += 32) XT[p] = tf_lane_xsum(X, 0, first + p, 1);
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\#define TF_M1X(g) XT[(g) - first]
    \\#else
    \\#define TF_M1X(g) XS[(g) * stride]
    \\#endif
    \\#if TF_PF >= 1
    \\  tf_reg_w a_next = {}, b_next = {};
    \\  float x_next = 0.0f;
    \\  if (first < last) {
    \\    a_next = tf_fetch_w(wl0, sbv, first, n0 + nb);
    \\    if (has1) b_next = tf_fetch_w(wl1, sbv, first, n1 + nb);
    \\    x_next = TF_M1X(first);
    \\  }
    \\#endif
    \\#if TF_PF == 2
    \\  tf_reg_w a_next2 = {}, b_next2 = {};
    \\  float x_next2 = 0.0f;
    \\  if (first + 1 < last) {
    \\    a_next2 = tf_fetch_w(wl0, sbv, first + 1, n0 + nb);
    \\    if (has1) b_next2 = tf_fetch_w(wl1, sbv, first + 1, n1 + nb);
    \\    x_next2 = TF_M1X(first + 1);
    \\  }
    \\#endif
    \\#ifdef TF_UNROLL
    \\  #pragma unroll(TF_UNROLL)
    \\#endif
    \\  for (int g = first; g < last; g++) {
    \\#if TF_PF == 0
    \\    const tf_reg_w cur0 = tf_fetch_w(wl0, sbv, g, n0 + nb);
    \\    const tf_reg_w cur1 = has1 ? tf_fetch_w(wl1, sbv, g, n1 + nb) : cur0;
    \\    const float x0 = TF_M1X(g);
    \\#else
    \\    const tf_reg_w cur0 = a_next, cur1 = b_next;
    \\    const float x0 = x_next;
    \\#endif
    \\#if TF_PF == 2
    \\    a_next = a_next2; b_next = b_next2; x_next = x_next2;
    \\    if (g + 2 < last) {
    \\      a_next2 = tf_fetch_w(wl0, sbv, g + 2, n0 + nb);
    \\      if (has1) b_next2 = tf_fetch_w(wl1, sbv, g + 2, n1 + nb);
    \\      x_next2 = TF_M1X(g + 2);
    \\    }
    \\#elif TF_PF == 1
    \\    if (g + 1 < last) {
    \\      a_next = tf_fetch_w(wl0, sbv, g + 1, n0 + nb);
    \\      if (has1) b_next = tf_fetch_w(wl1, sbv, g + 1, n1 + nb);
    \\      x_next = TF_M1X(g + 1);
    \\    }
    \\#endif
    \\    auto x = a.slice(g * GS, 0);
    \\    tf_unpack_w(cur0, b2, bias);
    \\    op.run(x, cb, P);
    \\    #pragma unroll
    \\    for (int j = 0; j < 4; j++) {
    \\      const float s0 = as_type<float>(cur0.q0[j] << 16), b0 = as_type<float>(cur0.q0[j] & 0xFFFF0000u);
    \\      const float s1 = as_type<float>(cur0.q1[j] << 16), b1 = as_type<float>(cur0.q1[j] & 0xFFFF0000u);
    \\      C0[j] = fma(s0, P[j], fma(b0, x0, C0[j]));
    \\      C0[4 + j] = fma(s1, P[8 + j], fma(b1, x0, C0[4 + j]));
    \\    }
    \\    if (has1) {
    \\      tf_unpack_w(cur1, b2, bias);
    \\      op.run(x, cb, P);
    \\      #pragma unroll
    \\      for (int j = 0; j < 4; j++) {
    \\        const float s0 = as_type<float>(cur1.q0[j] << 16), b0 = as_type<float>(cur1.q0[j] & 0xFFFF0000u);
    \\        const float s1 = as_type<float>(cur1.q1[j] << 16), b1 = as_type<float>(cur1.q1[j] & 0xFFFF0000u);
    \\        C1[j] = fma(s0, P[j], fma(b0, x0, C1[j]));
    \\        C1[4 + j] = fma(s1, P[8 + j], fma(b1, x0, C1[4 + j]));
    \\      }
    \\    }
    \\  }
    \\#undef TF_M1X
    \\#if TF_SK > 1
    \\  threadgroup float part[(TF_SK - 1) * 64];
    \\  const int slot4 = (lane & 1) | ((lane >> 2) & 2);
    \\  if (ks > 0 && mb == 0) {
    \\    const int b = (ks - 1) * 64 + slot4 * 16;
    \\    for (int i = 0; i < 8; i++) { part[b + i] = C0[i]; if (has1) part[b + 8 + i] = C1[i]; }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (ks == 0 && mb == 0) {
    \\    const int off = slot4 * 16;
    \\    for (int s2 = 1; s2 < TF_SK; s2++) {
    \\      const int b = (s2 - 1) * 64 + off;
    \\      for (int i = 0; i < 8; i++) { C0[i] += part[b + i]; if (has1) C1[i] += part[b + 8 + i]; }
    \\    }
    \\  }
    \\#endif
    \\  if (ks == 0 && mb == 0) {
    \\    for (int j = 0; j < 4; j++) {
    \\      const int col0 = n0 + nb + j, col1 = col0 + 16;
    \\      if (col0 < TF_N) Y[col0] = static_cast<TF_OUT>(C0[j]);
    \\      if (col1 < TF_N) Y[col1] = static_cast<TF_OUT>(C0[4 + j]);
    \\    }
    \\    if (has1) {
    \\      for (int j = 0; j < 4; j++) {
    \\        const int col0 = n1 + nb + j, col1 = col0 + 16;
    \\        if (col0 < TF_N) Y[col0] = static_cast<TF_OUT>(C1[j]);
    \\        if (col1 < TF_N) Y[col1] = static_cast<TF_OUT>(C1[4 + j]);
    \\      }
    \\    }
    \\  }
    \\}
    \\
;

pub const kernel_m1_tn4 =
    \\TF_TG_ATTR
    \\[[kernel]] void tf_lane_reg(const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    \\    const device bfloat* SB [[buffer(2)]], const device int* mdims [[buffer(3)]], device TF_OUT* Y [[buffer(4)]],
    \\    const device float* XS [[buffer(5)]], uint sgi [[simdgroup_index_in_threadgroup]],
    \\    uint lanei [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    \\  if (mdims[0] <= 0 || tg.y != 0) return;
    \\  const int t0 = int(tg.x) * 4;
    \\  if (t0 >= TF_TILES) return;
    \\  const int lane = int(lanei), ks = int(sgi), stride = mdims[1];
    \\  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1), mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
    \\  const int first = TF_G0 + (ks * TF_GN) / TF_SK, last = TF_G0 + ((ks + 1) * TF_GN) / TF_SK;
    \\  bool has[4];
    \\  int ns[4];
    \\  const device uint4* wl[4];
    \\  #pragma unroll
    \\  for (int q = 0; q < 4; q++) {
    \\    has[q] = (t0 + q) < TF_TILES;
    \\    const int tile = has[q] ? tf_tile(t0 + q) : tf_tile(t0);
    \\    ns[q] = tile * NT;
    \\    wl[q] = W + (size_t)tile * KG * 32 * TF_REG_QUADS + lane;
    \\  }
    \\  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)X, dextents<int32_t, 2>(TF_K, 1));
    \\  auto a0 = a.slice(0, 0);
    \\  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    \\  auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    \\  thread half2* b2 = (thread half2*)&cb[0];
    \\  const device uint4* sbv = (const device uint4*)SB;
    \\  const half2 bias = half2(1024.0h);
    \\  float C[4][8];
    \\  #pragma unroll
    \\  for (int q = 0; q < 4; q++) for (int i = 0; i < 8; i++) C[q][i] = 0.0f;
    \\#ifdef TF_INLINE_SUMS
    \\  constexpr int TF_GPS = (TF_GN + TF_SK - 1) / TF_SK;
    \\  threadgroup float xs_all[TF_SK * TF_GPS];
    \\  threadgroup float* XT = xs_all + ks * TF_GPS;
    \\  for (int p = lane; p < last - first; p += 32) XT[p] = tf_lane_xsum(X, 0, first + p, 1);
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\#define TF_M4X(g) XT[(g) - first]
    \\#else
    \\#define TF_M4X(g) XS[(g) * stride]
    \\#endif
    \\#ifdef TF_UNROLL
    \\  #pragma unroll(TF_UNROLL)
    \\#endif
    \\  for (int g = first; g < last; g++) {
    \\    const float x0 = TF_M4X(g);
    \\    auto x = a.slice(g * GS, 0);
    \\    #pragma unroll
    \\    for (int q = 0; q < 4; q++) {
    \\      if (!has[q]) continue;
    \\      const tf_reg_w cur = tf_fetch_w(wl[q], sbv, g, ns[q] + nb);
    \\      tf_unpack_w(cur, b2, bias);
    \\      op.run(x, cb, P);
    \\      #pragma unroll
    \\      for (int j = 0; j < 4; j++) {
    \\        const float s0 = as_type<float>(cur.q0[j] << 16), b0 = as_type<float>(cur.q0[j] & 0xFFFF0000u);
    \\        const float s1 = as_type<float>(cur.q1[j] << 16), b1 = as_type<float>(cur.q1[j] & 0xFFFF0000u);
    \\        C[q][j] = fma(s0, P[j], fma(b0, x0, C[q][j]));
    \\        C[q][4 + j] = fma(s1, P[8 + j], fma(b1, x0, C[q][4 + j]));
    \\      }
    \\    }
    \\  }
    \\#undef TF_M4X
    \\#if TF_SK > 1
    \\  threadgroup float part[(TF_SK - 1) * 128];
    \\  const int slot4 = (lane & 1) | ((lane >> 2) & 2);
    \\  if (ks > 0 && mb == 0) {
    \\    const int b = (ks - 1) * 128 + slot4 * 32;
    \\    #pragma unroll
    \\    for (int q = 0; q < 4; q++) if (has[q]) for (int i = 0; i < 8; i++) part[b + q * 8 + i] = C[q][i];
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (ks == 0 && mb == 0) {
    \\    const int off = slot4 * 32;
    \\    for (int s2 = 1; s2 < TF_SK; s2++) {
    \\      const int b = (s2 - 1) * 128 + off;
    \\      #pragma unroll
    \\      for (int q = 0; q < 4; q++) if (has[q]) for (int i = 0; i < 8; i++) C[q][i] += part[b + q * 8 + i];
    \\    }
    \\  }
    \\#endif
    \\  if (ks == 0 && mb == 0) {
    \\    #pragma unroll
    \\    for (int q = 0; q < 4; q++) {
    \\      if (!has[q]) continue;
    \\      for (int j = 0; j < 4; j++) {
    \\        const int col0 = ns[q] + nb + j, col1 = col0 + 16;
    \\        if (col0 < TF_N) Y[col0] = static_cast<TF_OUT>(C[q][j]);
    \\        if (col1 < TF_N) Y[col1] = static_cast<TF_OUT>(C[q][4 + j]);
    \\      }
    \\    }
    \\  }
    \\}
    \\
;
