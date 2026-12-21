// Zero-spill multi-row (16 * TF_REG_RM) 8-bit g64 sk=1 register projection appended after core/lane_projection.metal.
#if (TF_BITS == 8) && defined(TF_REG) && defined(TF_REG_RM) && (TF_REG_RM > 1) && (TF_SK == 1) && !TF_INLINE_SUMS
[[kernel]] void tf_lane_reg_rm(const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]], const device bfloat* SB [[buffer(2)]],
    const device int* mdims [[buffer(3)]], device TF_OUT* Y [[buffer(4)]], const device float* XS [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  (void)sgi;
  const int r0 = int(tg.y) * (16 * TF_REG_RM), rows = mdims[0] - r0;
  if (rows <= 0) return;
  X += (size_t)r0 * TF_K;
  Y += (size_t)r0 * TF_YS;
  XS += r0;
  const int lane = int(lanei), M_all = min(rows, 16 * TF_REG_RM), max_r = M_all - 1, stride = mdims[1], tile = tf_tile(int(tg.x)), n0 = tile * NT;
  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1), mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int first = TF_G0, last = TF_G0 + TF_GN;
  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)X, dextents<int32_t, 2>(TF_K, M_all));
  auto a0 = a.slice(0, 0);
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  thread half2* b2 = (thread half2*)&cb[0];
  const device uint4* wt = W + (size_t)tile * KG * TF_REG_STRIDE;
  const device uint4* sbv = (const device uint4*)SB;
  const half2 bias = half2(1024.0h);
  float C[TF_REG_RM][16];
  #pragma unroll
  for (int rb = 0; rb < TF_REG_RM; rb++) for (int i = 0; i < 16; i++) C[rb][i] = 0.0f;
  tf_reg_load next = {};
  if (first < last) next = tf_reg_fetch(wt, sbv, XS, first, n0 + nb, mb, stride, lane);
  for (int g = first; g < last; g++) {
    const tf_reg_load cur = next;
    #pragma unroll
    for (int w = 0; w < 8; w++) {
      const int e = 16 * (w & 1) + 2 * (w >> 1);
      const uint a_w = cur.w[w >> 1][2 * (w & 1)], c_w = cur.w[w >> 1][2 * (w & 1) + 1];
      b2[e] = as_type<half2>((a_w & 0xFFu) | ((a_w << 8) & 0x00FF0000u) | 0x64006400u) - bias;
      b2[e + 1] = as_type<half2>(((a_w >> 16) & 0xFFu) | ((a_w >> 8) & 0x00FF0000u) | 0x64006400u) - bias;
      b2[e + 8] = as_type<half2>((c_w & 0xFFu) | ((c_w << 8) & 0x00FF0000u) | 0x64006400u) - bias;
      b2[e + 9] = as_type<half2>(((c_w >> 16) & 0xFFu) | ((c_w >> 8) & 0x00FF0000u) | 0x64006400u) - bias;
    }
    if (g + 1 < last) next = tf_reg_fetch(wt, sbv, XS, g + 1, n0 + nb, mb, stride, lane);
    const int xsg = g * stride;
    #pragma unroll
    for (int rb = 0; rb < TF_REG_RM; rb++) {
      if (rb * 16 >= M_all) break;
      auto x = a.slice(g * GS, rb * 16);
      op.run(x, cb, P);
      const float x0 = (rb == 0) ? cur.x0 : XS[xsg + min(rb * 16 + mb, max_r)];
      const float x1 = (rb == 0) ? cur.x1 : XS[xsg + min(rb * 16 + mb + 8, max_r)];
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        const float s0 = as_type<float>(cur.q0[j] << 16), b0 = as_type<float>(cur.q0[j] & 0xFFFF0000u);
        const float s1 = as_type<float>(cur.q1[j] << 16), b1 = as_type<float>(cur.q1[j] & 0xFFFF0000u);
        C[rb][j] = fma(s0, P[j], fma(b0, x0, C[rb][j]));
        C[rb][4 + j] = fma(s0, P[4 + j], fma(b0, x1, C[rb][4 + j]));
        C[rb][8 + j] = fma(s1, P[8 + j], fma(b1, x0, C[rb][8 + j]));
        C[rb][12 + j] = fma(s1, P[12 + j], fma(b1, x1, C[rb][12 + j]));
      }
    }
  }
  for (int rb = 0; rb < TF_REG_RM; rb++) {
    const int M_r = min(M_all - rb * 16, 16);
    if (M_r <= 0) break;
    device TF_OUT* Yr = Y + (size_t)rb * 16 * TF_YS;
    for (int i = 0; i < 16; i++) {
      const int m = mb + 8 * ((i >> 2) & 1), n = n0 + nb + 16 * (i >> 3) + (i & 3);
      if (m < M_r && n < TF_N) Yr[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C[rb][i]);
    }
  }
}
#endif
