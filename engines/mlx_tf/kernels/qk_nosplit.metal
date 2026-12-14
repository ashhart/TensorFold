kernel void qk_64_nosplit(const device bfloat* X [[buffer(0)]],
                          const device uchar* W [[buffer(1)]],
                          const device float* SUMS [[buffer(2)]],
                          device bfloat* Y [[buffer(3)]],
                          constant QkParams& p [[buffer(4)]],
                          uint2 grp [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const int row0 = p.first_row + (int)grp.x * 64 + (int)sg * 16;
  const uint tile = p.tile_first + grp.y;
  const int end_row = min(row0 + 16, p.first_row + p.M);
  if (row0 >= end_row) return;
  const device uchar* blocks = W + (size_t)tile * (size_t)p.G * BLOCK;

  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(p.K, end_row));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0((device uchar*)blocks, dextents<int32_t, 2>(GS, NT));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, uint4b_format, float>();
  auto Pdst = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(b0), float>();
  const auto home = Pdst.get_multidimensional_index(ushort(0));
  const int c0 = home[0];
  const int r0 = home[1];

  float4 roots[SK][4];
  for (int part = 0; part < SK; ++part) {
    float4 c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int g = p.G * part / SK; g < p.G * (part + 1) / SK; ++g) {
      auto a = xs.slice(g * GS, row0);
      tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(
          (device uchar*)blocks + (size_t)g * BLOCK, dextents<int32_t, 2>(GS, NT));
      LX.load(a);
      op.run(LX, b, Pdst);

      const uint4 w0 = *(const device uint4*)(blocks + (size_t)g * BLOCK + CODES + c0 * 4);
      const uint4 w1 = *(const device uint4*)(blocks + (size_t)g * BLOCK + CODES + (c0 + 16) * 4);
      const float4 sc0 = float4(as_type<float>(w0[0] << 16), as_type<float>(w0[1] << 16),
                                as_type<float>(w0[2] << 16), as_type<float>(w0[3] << 16));
      const float4 bi0 = float4(as_type<float>(w0[0] & 0xFFFF0000u), as_type<float>(w0[1] & 0xFFFF0000u),
                                as_type<float>(w0[2] & 0xFFFF0000u), as_type<float>(w0[3] & 0xFFFF0000u));
      const float4 sc1 = float4(as_type<float>(w1[0] << 16), as_type<float>(w1[1] << 16),
                                as_type<float>(w1[2] << 16), as_type<float>(w1[3] << 16));
      const float4 bi1 = float4(as_type<float>(w1[0] & 0xFFFF0000u), as_type<float>(w1[1] & 0xFFFF0000u),
                                as_type<float>(w1[2] & 0xFFFF0000u), as_type<float>(w1[3] & 0xFFFF0000u));
      const device float* gs = SUMS + (size_t)g * p.sums_stride;
      const float xs0 = (row0 + r0 < end_row) ? gs[row0 + r0] : 0.0f;
      const float xs1 = (row0 + r0 + 8 < end_row) ? gs[row0 + r0 + 8] : 0.0f;
      c00 = fma(sc0, float4(Pdst[0],  Pdst[1],  Pdst[2],  Pdst[3]),  fma(bi0, xs0, c00));
      c01 = fma(sc0, float4(Pdst[4],  Pdst[5],  Pdst[6],  Pdst[7]),  fma(bi0, xs1, c01));
      c10 = fma(sc1, float4(Pdst[8],  Pdst[9],  Pdst[10], Pdst[11]), fma(bi1, xs0, c10));
      c11 = fma(sc1, float4(Pdst[12], Pdst[13], Pdst[14], Pdst[15]), fma(bi1, xs1, c11));
    }
    roots[part][0] = c00;
    roots[part][1] = c01;
    roots[part][2] = c10;
    roots[part][3] = c11;
  }
  float4 c00 = roots[0][0];
  float4 c01 = roots[0][1];
  float4 c10 = roots[0][2];
  float4 c11 = roots[0][3];
  for (int part = 1; part < SK; ++part) {
    c00 += roots[part][0];
    c01 += roots[part][1];
    c10 += roots[part][2];
    c11 += roots[part][3];
  }

  const int n0 = (int)tile * NT + c0;
  if (row0 + r0 < end_row) {
    device bfloat* row = Y + (size_t)(row0 + r0) * p.N;
    *(device vec<bfloat, 4>*)(row + n0)      = vec<bfloat, 4>(c00);
    *(device vec<bfloat, 4>*)(row + n0 + 16) = vec<bfloat, 4>(c10);
  }
  if (row0 + r0 + 8 < end_row) {
    device bfloat* row = Y + (size_t)(row0 + r0 + 8) * p.N;
    *(device vec<bfloat, 4>*)(row + n0)      = vec<bfloat, 4>(c01);
    *(device vec<bfloat, 4>*)(row + n0 + 16) = vec<bfloat, 4>(c11);
  }
}
