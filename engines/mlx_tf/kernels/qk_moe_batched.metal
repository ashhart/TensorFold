kernel void moe_expert_qk64_batched(const device bfloat* X [[buffer(0)]],
                                    const device uchar* W [[buffer(1)]],
                                    const device float* SUMS [[buffer(2)]],
                                    const device uint* expert_offsets [[buffer(3)]],
                                    const device uint* expert_counts [[buffer(4)]],
                                    const device uint* bucket_slots [[buffer(5)]],
                                    device bfloat* Y [[buffer(6)]],
                                    constant MoeQkParams& p [[buffer(7)]],
                                    uint2 grp [[threadgroup_position_in_grid]],
                                    uint slice [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int VALUES = 16;
  const uint tile = grp.x;
  const uint e = grp.y;
  if ((int)(tile * NT) >= p.N || e >= p.n_experts) return;

  const uint count = expert_counts[e];
  if (count == 0) return;

  const uint start_idx = expert_offsets[e];
  const device uchar* blocks = W + (size_t)e * (size_t)p.expert_stride + (size_t)tile * (size_t)p.G * BLOCK;

  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0((device uchar*)blocks, dextents<int32_t, 2>(GS, NT));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, uint4b_format, float>();
  auto P = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(b0), float>();

  const auto home = P.get_multidimensional_index(ushort(0));
  const int c0 = home[0];
  const int r0 = home[1];
  const int n0 = (int)tile * NT + c0;

  threadgroup float partial[(SK - 1) * VALUES * 32];

  for (uint chunk = 0; chunk < count; chunk += 64) {
    const uint rem = count - chunk;
    if (rem <= 16) {
      // Sparse tail (<= 16 tokens): SK=4 K-split across all 4 SGs
      const int first_row = (int)(start_idx + chunk);
      const int end_row = first_row + (int)rem;
      const int g_first = p.G * (int)slice / SK;
      const int g_last = p.G * (int)(slice + 1) / SK;
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(p.K, end_row));

      float4 c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
      for (int g = g_first; g < g_last; g++) {
        auto a = xs.slice(g * GS, first_row);
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(
            (device uchar*)blocks + (size_t)g * BLOCK, dextents<int32_t, 2>(GS, NT));
        LX.load(a);
        op.run(LX, b, P);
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
        const float xs0 = (first_row + r0 < end_row) ? gs[first_row + r0] : 0.0f;
        const float xs1 = (first_row + r0 + 8 < end_row) ? gs[first_row + r0 + 8] : 0.0f;
        c00 = fma(sc0, float4(P[0],  P[1],  P[2],  P[3]),  fma(bi0, xs0, c00));
        c01 = fma(sc0, float4(P[4],  P[5],  P[6],  P[7]),  fma(bi0, xs1, c01));
        c10 = fma(sc1, float4(P[8],  P[9],  P[10], P[11]), fma(bi1, xs0, c10));
        c11 = fma(sc1, float4(P[12], P[13], P[14], P[15]), fma(bi1, xs1, c11));
      }
      if (slice > 0) {
        const uint base = (slice - 1) * VALUES;
        UNROLL for (int j = 0; j < 4; j++) {
          partial[(base + j) * 32 + lane] = c00[j];
          partial[(base + 4 + j) * 32 + lane] = c01[j];
          partial[(base + 8 + j) * 32 + lane] = c10[j];
          partial[(base + 12 + j) * 32 + lane] = c11[j];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (slice == 0) {
        UNROLL for (uint s = 0; s < SK - 1; s++) {
          const uint base = s * VALUES;
          UNROLL for (int j = 0; j < 4; j++) {
            c00[j] += partial[(base + j) * 32 + lane];
            c01[j] += partial[(base + 4 + j) * 32 + lane];
            c10[j] += partial[(base + 8 + j) * 32 + lane];
            c11[j] += partial[(base + 12 + j) * 32 + lane];
          }
        }
        auto store_row = [&](int m, float4 v0, float4 v1) {
          if (m >= end_row) return;
          const uint dst_row = (p.scatter_out != 0) ? bucket_slots[m] : (uint)m;
          device bfloat* row = Y + (size_t)dst_row * p.N;
          if (p.apply_relu2 != 0) {
            UNROLL for (int j = 0; j < 4; j++) {
              const float a = float(bfloat(v0[j])); v0[j] = (a > 0.0f) ? (a * a) : 0.0f;
              const float b = float(bfloat(v1[j])); v1[j] = (b > 0.0f) ? (b * b) : 0.0f;
            }
          }
          *(device vec<bfloat, 4>*)(row + n0)      = vec<bfloat, 4>(v0);
          *(device vec<bfloat, 4>*)(row + n0 + 16) = vec<bfloat, 4>(v1);
        };
        store_row(first_row + r0, c00, c10);
        store_row(first_row + r0 + 8, c01, c11);
      }
      break;
    }

    // Dense chunk (> 16 tokens): ZERO-BARRIER 4-SG M-split (up to 64 rows per weight read!)
    const uint sg_off = slice * 16;
    if (sg_off < rem) {
      const int first_row = (int)(start_idx + chunk + sg_off);
      const int end_row = (int)(start_idx + chunk + min(sg_off + 16, rem));
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(p.K, end_row));

      float4 roots[SK][4];
      for (int part = 0; part < SK; ++part) {
        float4 c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
        for (int g = p.G * part / SK; g < p.G * (part + 1) / SK; ++g) {
          auto a = xs.slice(g * GS, first_row);
          tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(
              (device uchar*)blocks + (size_t)g * BLOCK, dextents<int32_t, 2>(GS, NT));
          LX.load(a);
          op.run(LX, b, P);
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
          const float xs0 = (first_row + r0 < end_row) ? gs[first_row + r0] : 0.0f;
          const float xs1 = (first_row + r0 + 8 < end_row) ? gs[first_row + r0 + 8] : 0.0f;
          c00 = fma(sc0, float4(P[0],  P[1],  P[2],  P[3]),  fma(bi0, xs0, c00));
          c01 = fma(sc0, float4(P[4],  P[5],  P[6],  P[7]),  fma(bi0, xs1, c01));
          c10 = fma(sc1, float4(P[8],  P[9],  P[10], P[11]), fma(bi1, xs0, c10));
          c11 = fma(sc1, float4(P[12], P[13], P[14], P[15]), fma(bi1, xs1, c11));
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
      auto store_row = [&](int m, float4 v0, float4 v1) {
        if (m >= end_row) return;
        const uint dst_row = (p.scatter_out != 0) ? bucket_slots[m] : (uint)m;
        device bfloat* row = Y + (size_t)dst_row * p.N;
        if (p.apply_relu2 != 0) {
          UNROLL for (int j = 0; j < 4; j++) {
            const float a = float(bfloat(v0[j])); v0[j] = (a > 0.0f) ? (a * a) : 0.0f;
            const float b = float(bfloat(v1[j])); v1[j] = (b > 0.0f) ? (b * b) : 0.0f;
          }
        }
        *(device vec<bfloat, 4>*)(row + n0)      = vec<bfloat, 4>(v0);
        *(device vec<bfloat, 4>*)(row + n0 + 16) = vec<bfloat, 4>(v1);
      };
      store_row(first_row + r0, c00, c10);
      store_row(first_row + r0 + 8, c01, c11);
    }
  }
}

kernel void moe_swiglu_qk64_batched(const device bfloat* X [[buffer(0)]],
                                    const device uchar* W_gate [[buffer(1)]],
                                    const device uchar* W_up [[buffer(2)]],
                                    const device float* SUMS [[buffer(3)]],
                                    const device uint* expert_offsets [[buffer(4)]],
                                    const device uint* expert_counts [[buffer(5)]],
                                    device bfloat* Y [[buffer(6)]],
                                    constant MoeQkParams& p [[buffer(7)]],
                                    uint2 grp [[threadgroup_position_in_grid]],
                                    uint slice [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int VALUES = 16;
  const uint tile = grp.x;
  const uint e = grp.y;
  if ((int)(tile * NT) >= p.N || e >= p.n_experts) return;

  const uint count = expert_counts[e];
  if (count == 0) return;

  const uint start_idx = expert_offsets[e];
  const size_t e_off = (size_t)e * (size_t)p.expert_stride + (size_t)tile * (size_t)p.G * BLOCK;
  const device uchar* blk_g = W_gate + e_off;
  const device uchar* blk_u = W_up + e_off;

  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> btmp((device uchar*)blk_g, dextents<int32_t, 2>(GS, NT));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, uint4b_format, float>();
  auto Pg = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(btmp), float>();
  auto Pu = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(btmp), float>();

  const auto home = Pg.get_multidimensional_index(ushort(0));
  const int c0 = home[0];
  const int r0 = home[1];
  const int n0 = (int)tile * NT + c0;

  threadgroup float partial[2 * (SK - 1) * VALUES * 32]; // 12 KiB

  for (uint chunk = 0; chunk < count; chunk += 64) {
    const uint rem = count - chunk;
    if (rem <= 16) {
      const int first_row = (int)(start_idx + chunk);
      const int end_row = first_row + (int)rem;
      const int g_first = p.G * (int)slice / SK;
      const int g_last = p.G * (int)(slice + 1) / SK;
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(p.K, end_row));

      float4 g00 = 0.0f, g01 = 0.0f, g10 = 0.0f, g11 = 0.0f;
      float4 u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
      for (int g = g_first; g < g_last; g++) {
        auto a = xs.slice(g * GS, first_row);
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bg(
            (device uchar*)blk_g + (size_t)g * BLOCK, dextents<int32_t, 2>(GS, NT));
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bu(
            (device uchar*)blk_u + (size_t)g * BLOCK, dextents<int32_t, 2>(GS, NT));
        LX.load(a);
        op.run(LX, bg, Pg);
        op.run(LX, bu, Pu);
        const device float* gs = SUMS + (size_t)g * p.sums_stride;
        const float xs0 = (first_row + r0 < end_row) ? gs[first_row + r0] : 0.0f;
        const float xs1 = (first_row + r0 + 8 < end_row) ? gs[first_row + r0 + 8] : 0.0f;

        const uint4 wg0 = *(const device uint4*)(blk_g + (size_t)g * BLOCK + CODES + c0 * 4);
        const uint4 wg1 = *(const device uint4*)(blk_g + (size_t)g * BLOCK + CODES + (c0 + 16) * 4);
        const float4 sg0 = float4(as_type<float>(wg0[0] << 16), as_type<float>(wg0[1] << 16), as_type<float>(wg0[2] << 16), as_type<float>(wg0[3] << 16));
        const float4 bg0 = float4(as_type<float>(wg0[0] & 0xFFFF0000u), as_type<float>(wg0[1] & 0xFFFF0000u), as_type<float>(wg0[2] & 0xFFFF0000u), as_type<float>(wg0[3] & 0xFFFF0000u));
        const float4 sg1 = float4(as_type<float>(wg1[0] << 16), as_type<float>(wg1[1] << 16), as_type<float>(wg1[2] << 16), as_type<float>(wg1[3] << 16));
        const float4 bg1 = float4(as_type<float>(wg1[0] & 0xFFFF0000u), as_type<float>(wg1[1] & 0xFFFF0000u), as_type<float>(wg1[2] & 0xFFFF0000u), as_type<float>(wg1[3] & 0xFFFF0000u));
        g00 = fma(sg0, float4(Pg[0],  Pg[1],  Pg[2],  Pg[3]),  fma(bg0, xs0, g00));
        g01 = fma(sg0, float4(Pg[4],  Pg[5],  Pg[6],  Pg[7]),  fma(bg0, xs1, g01));
        g10 = fma(sg1, float4(Pg[8],  Pg[9],  Pg[10], Pg[11]), fma(bg1, xs0, g10));
        g11 = fma(sg1, float4(Pg[12], Pg[13], Pg[14], Pg[15]), fma(bg1, xs1, g11));

        const uint4 wu0 = *(const device uint4*)(blk_u + (size_t)g * BLOCK + CODES + c0 * 4);
        const uint4 wu1 = *(const device uint4*)(blk_u + (size_t)g * BLOCK + CODES + (c0 + 16) * 4);
        const float4 su0 = float4(as_type<float>(wu0[0] << 16), as_type<float>(wu0[1] << 16), as_type<float>(wu0[2] << 16), as_type<float>(wu0[3] << 16));
        const float4 bu0 = float4(as_type<float>(wu0[0] & 0xFFFF0000u), as_type<float>(wu0[1] & 0xFFFF0000u), as_type<float>(wu0[2] & 0xFFFF0000u), as_type<float>(wu0[3] & 0xFFFF0000u));
        const float4 su1 = float4(as_type<float>(wu1[0] << 16), as_type<float>(wu1[1] << 16), as_type<float>(wu1[2] << 16), as_type<float>(wu1[3] << 16));
        const float4 bu1 = float4(as_type<float>(wu1[0] & 0xFFFF0000u), as_type<float>(wu1[1] & 0xFFFF0000u), as_type<float>(wu1[2] & 0xFFFF0000u), as_type<float>(wu1[3] & 0xFFFF0000u));
        u00 = fma(su0, float4(Pu[0],  Pu[1],  Pu[2],  Pu[3]),  fma(bu0, xs0, u00));
        u01 = fma(su0, float4(Pu[4],  Pu[5],  Pu[6],  Pu[7]),  fma(bu0, xs1, u01));
        u10 = fma(su1, float4(Pu[8],  Pu[9],  Pu[10], Pu[11]), fma(bu1, xs0, u10));
        u11 = fma(su1, float4(Pu[12], Pu[13], Pu[14], Pu[15]), fma(bu1, xs1, u11));
      }
      if (slice > 0) {
        const uint bg_off = (slice - 1) * VALUES;
        const uint bu_off = (SK - 1 + slice - 1) * VALUES;
        UNROLL for (int j = 0; j < 4; j++) {
          partial[(bg_off + j) * 32 + lane] = g00[j];
          partial[(bg_off + 4 + j) * 32 + lane] = g01[j];
          partial[(bg_off + 8 + j) * 32 + lane] = g10[j];
          partial[(bg_off + 12 + j) * 32 + lane] = g11[j];
          partial[(bu_off + j) * 32 + lane] = u00[j];
          partial[(bu_off + 4 + j) * 32 + lane] = u01[j];
          partial[(bu_off + 8 + j) * 32 + lane] = u10[j];
          partial[(bu_off + 12 + j) * 32 + lane] = u11[j];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (slice == 0) {
        UNROLL for (uint s = 0; s < SK - 1; s++) {
          const uint bg_off = s * VALUES;
          const uint bu_off = (SK - 1 + s) * VALUES;
          UNROLL for (int j = 0; j < 4; j++) {
            g00[j] += partial[(bg_off + j) * 32 + lane];
            g01[j] += partial[(bg_off + 4 + j) * 32 + lane];
            g10[j] += partial[(bg_off + 8 + j) * 32 + lane];
            g11[j] += partial[(bg_off + 12 + j) * 32 + lane];
            u00[j] += partial[(bu_off + j) * 32 + lane];
            u01[j] += partial[(bu_off + 4 + j) * 32 + lane];
            u10[j] += partial[(bu_off + 8 + j) * 32 + lane];
            u11[j] += partial[(bu_off + 12 + j) * 32 + lane];
          }
        }
        auto silu_mul = [](float4 g, float4 u) { return (g / (1.0f + exp(-g))) * u; };
        if (first_row + r0 < end_row) {
          device bfloat* row = Y + (size_t)(first_row + r0) * p.N;
          *(device vec<bfloat, 4>*)(row + n0)      = vec<bfloat, 4>(silu_mul(g00, u00));
          *(device vec<bfloat, 4>*)(row + n0 + 16) = vec<bfloat, 4>(silu_mul(g10, u10));
        }
        if (first_row + r0 + 8 < end_row) {
          device bfloat* row = Y + (size_t)(first_row + r0 + 8) * p.N;
          *(device vec<bfloat, 4>*)(row + n0)      = vec<bfloat, 4>(silu_mul(g01, u01));
          *(device vec<bfloat, 4>*)(row + n0 + 16) = vec<bfloat, 4>(silu_mul(g11, u11));
        }
      }
      break;
    }

    // Dense chunk (> 16 tokens): ZERO-BARRIER 4-SG M-split
    const uint sg_off = slice * 16;
    if (sg_off < rem) {
      const int first_row = (int)(start_idx + chunk + sg_off);
      const int end_row = (int)(start_idx + chunk + min(sg_off + 16, rem));
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(p.K, end_row));

      float4 roots[SK][8];
      for (int part = 0; part < SK; ++part) {
        float4 g00 = 0.0f, g01 = 0.0f, g10 = 0.0f, g11 = 0.0f;
        float4 u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
        for (int g = p.G * part / SK; g < p.G * (part + 1) / SK; ++g) {
          auto a = xs.slice(g * GS, first_row);
          tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bg(
              (device uchar*)blk_g + (size_t)g * BLOCK, dextents<int32_t, 2>(GS, NT));
          tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bu(
              (device uchar*)blk_u + (size_t)g * BLOCK, dextents<int32_t, 2>(GS, NT));
          LX.load(a);
          op.run(LX, bg, Pg);
          op.run(LX, bu, Pu);
          const device float* gs = SUMS + (size_t)g * p.sums_stride;
          const float xs0 = (first_row + r0 < end_row) ? gs[first_row + r0] : 0.0f;
          const float xs1 = (first_row + r0 + 8 < end_row) ? gs[first_row + r0 + 8] : 0.0f;

          const uint4 wg0 = *(const device uint4*)(blk_g + (size_t)g * BLOCK + CODES + c0 * 4);
          const uint4 wg1 = *(const device uint4*)(blk_g + (size_t)g * BLOCK + CODES + (c0 + 16) * 4);
          const float4 sg0 = float4(as_type<float>(wg0[0] << 16), as_type<float>(wg0[1] << 16), as_type<float>(wg0[2] << 16), as_type<float>(wg0[3] << 16));
          const float4 bg0 = float4(as_type<float>(wg0[0] & 0xFFFF0000u), as_type<float>(wg0[1] & 0xFFFF0000u), as_type<float>(wg0[2] & 0xFFFF0000u), as_type<float>(wg0[3] & 0xFFFF0000u));
          const float4 sg1 = float4(as_type<float>(wg1[0] << 16), as_type<float>(wg1[1] << 16), as_type<float>(wg1[2] << 16), as_type<float>(wg1[3] << 16));
          const float4 bg1 = float4(as_type<float>(wg1[0] & 0xFFFF0000u), as_type<float>(wg1[1] & 0xFFFF0000u), as_type<float>(wg1[2] & 0xFFFF0000u), as_type<float>(wg1[3] & 0xFFFF0000u));
          g00 = fma(sg0, float4(Pg[0],  Pg[1],  Pg[2],  Pg[3]),  fma(bg0, xs0, g00));
          g01 = fma(sg0, float4(Pg[4],  Pg[5],  Pg[6],  Pg[7]),  fma(bg0, xs1, g01));
          g10 = fma(sg1, float4(Pg[8],  Pg[9],  Pg[10], Pg[11]), fma(bg1, xs0, g10));
          g11 = fma(sg1, float4(Pg[12], Pg[13], Pg[14], Pg[15]), fma(bg1, xs1, g11));

          const uint4 wu0 = *(const device uint4*)(blk_u + (size_t)g * BLOCK + CODES + c0 * 4);
          const uint4 wu1 = *(const device uint4*)(blk_u + (size_t)g * BLOCK + CODES + (c0 + 16) * 4);
          const float4 su0 = float4(as_type<float>(wu0[0] << 16), as_type<float>(wu0[1] << 16), as_type<float>(wu0[2] << 16), as_type<float>(wu0[3] << 16));
          const float4 bu0 = float4(as_type<float>(wu0[0] & 0xFFFF0000u), as_type<float>(wu0[1] & 0xFFFF0000u), as_type<float>(wu0[2] & 0xFFFF0000u), as_type<float>(wu0[3] & 0xFFFF0000u));
          const float4 su1 = float4(as_type<float>(wu1[0] << 16), as_type<float>(wu1[1] << 16), as_type<float>(wu1[2] << 16), as_type<float>(wu1[3] << 16));
          const float4 bu1 = float4(as_type<float>(wu1[0] & 0xFFFF0000u), as_type<float>(wu1[1] & 0xFFFF0000u), as_type<float>(wu1[2] & 0xFFFF0000u), as_type<float>(wu1[3] & 0xFFFF0000u));
          u00 = fma(su0, float4(Pu[0],  Pu[1],  Pu[2],  Pu[3]),  fma(bu0, xs0, u00));
          u01 = fma(su0, float4(Pu[4],  Pu[5],  Pu[6],  Pu[7]),  fma(bu0, xs1, u01));
          u10 = fma(su1, float4(Pu[8],  Pu[9],  Pu[10], Pu[11]), fma(bu1, xs0, u10));
          u11 = fma(su1, float4(Pu[12], Pu[13], Pu[14], Pu[15]), fma(bu1, xs1, u11));
        }
        roots[part][0] = g00;
        roots[part][1] = g01;
        roots[part][2] = g10;
        roots[part][3] = g11;
        roots[part][4] = u00;
        roots[part][5] = u01;
        roots[part][6] = u10;
        roots[part][7] = u11;
      }
      float4 g00 = roots[0][0];
      float4 g01 = roots[0][1];
      float4 g10 = roots[0][2];
      float4 g11 = roots[0][3];
      float4 u00 = roots[0][4];
      float4 u01 = roots[0][5];
      float4 u10 = roots[0][6];
      float4 u11 = roots[0][7];
      for (int part = 1; part < SK; ++part) {
        g00 += roots[part][0];
        g01 += roots[part][1];
        g10 += roots[part][2];
        g11 += roots[part][3];
        u00 += roots[part][4];
        u01 += roots[part][5];
        u10 += roots[part][6];
        u11 += roots[part][7];
      }
      auto silu_mul = [](float4 g, float4 u) { return (g / (1.0f + exp(-g))) * u; };
      if (first_row + r0 < end_row) {
        device bfloat* row = Y + (size_t)(first_row + r0) * p.N;
        *(device vec<bfloat, 4>*)(row + n0)      = vec<bfloat, 4>(silu_mul(g00, u00));
        *(device vec<bfloat, 4>*)(row + n0 + 16) = vec<bfloat, 4>(silu_mul(g10, u10));
      }
      if (first_row + r0 + 8 < end_row) {
        device bfloat* row = Y + (size_t)(first_row + r0 + 8) * p.N;
        *(device vec<bfloat, 4>*)(row + n0)      = vec<bfloat, 4>(silu_mul(g01, u01));
        *(device vec<bfloat, 4>*)(row + n0 + 16) = vec<bfloat, 4>(silu_mul(g11, u11));
      }
    }
  }
}
