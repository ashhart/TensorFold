// Metal 4 matmul2d BF16 dense prefill: cast X -> bf16, dequant W -> bf16, swizzled BM=128 BN=128 BK=64.
struct TfM4DenseArgs {
  uint rows, outs, ins, x_stride;
  uint y_stride, y_col, y_f32, job_idx;
};

kernel void tf_exlr8_cast_f32_bf16(const device float* X [[buffer(0)]], const device TfDenseJob* jobs [[buffer(1)]],
                                   device bfloat* Xb [[buffer(2)]], constant TfM4DenseArgs& a [[buffer(3)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const TfDenseJob j = jobs[a.job_idx];
  const uint row = tg.y * 8u + (tid >> 5);
  if (row >= a.rows) return;
  const uint col = tg.x * 128u + (tid & 31u) * 4u;
  if (col >= j.ins) return;
  const float4 v = *reinterpret_cast<const device float4*>(X + ulong(row) * a.x_stride + j.x_col + col);
  *reinterpret_cast<device bfloat4*>(Xb + ulong(row) * j.ins + col) = bfloat4(v);
}

kernel void tf_exlr8_dequant_bf16(const device uchar* W [[buffer(0)]], const device TfDenseJob* jobs [[buffer(1)]],
                                  device bfloat* Wb [[buffer(2)]], constant TfM4DenseArgs& a [[buffer(3)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const TfDenseJob j = jobs[a.job_idx];
  const uint row_loc = tg.y * 8u + (tid >> 5);
  if (row_loc >= j.outs) return;
  const uint col_loc = tg.x * 128u + (tid & 31u) * 4u;
  if (col_loc >= j.ins) return;
  const uint o = j.out0 + row_loc;
  const uint i = j.in0 + col_loc;
  bfloat4 out;
  if (j.format == TF_FP8_BLOCK) {
    const uint sc_stride = (j.in_total + 127u) / 128u;
    const float sc = reinterpret_cast<const device float*>(W + j.s)[ulong(o / 128u) * sc_stride + (i / 128u)] * 256.0f;
    const uint q = *reinterpret_cast<const device uint*>(W + j.w + ulong(o) * j.in_total + i);
    const ushort h0 = ushort(((q & 0x80u) << 8) | ((q & 0x7Fu) << 7));
    const ushort h1 = ushort((((q >> 8) & 0x80u) << 8) | (((q >> 8) & 0x7Fu) << 7));
    const ushort h2 = ushort((((q >> 16) & 0x80u) << 8) | (((q >> 16) & 0x7Fu) << 7));
    const ushort h3 = ushort((((q >> 24) & 0x80u) << 8) | (((q >> 24) & 0x7Fu) << 7));
    out = bfloat4(bfloat(float(as_type<half>(h0)) * sc), bfloat(float(as_type<half>(h1)) * sc),
                  bfloat(float(as_type<half>(h2)) * sc), bfloat(float(as_type<half>(h3)) * sc));
  } else if (j.format == TF_BF16) {
    out = *reinterpret_cast<const device bfloat4*>(W + j.w + 2ul * (ulong(o) * j.in_total + i));
  } else {
    out = bfloat4(*reinterpret_cast<const device float4*>(W + j.w + 4ul * (ulong(o) * j.in_total + i)));
  }
  *reinterpret_cast<device bfloat4*>(Wb + ulong(row_loc) * j.ins + col_loc) = out;
}

#ifndef TF_SIMD_FRAGS
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_exlr8_matmul2d_bf16(const device bfloat* A [[buffer(0)]], const device bfloat* B [[buffer(1)]],
                                   device uchar* Y [[buffer(2)]], constant TfM4DenseArgs& a [[buffer(3)]],
                                   uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  constexpr int BM = 128, BN = 128, BK = 64;
  const int M = int(a.rows), N = int(a.outs), K = int(a.ins);
  const int gn = (N + BN - 1) / BN, gm = (M + BM - 1) / BM;
  // 4-wide N panel swizzle for L2 weight reuse across M tiles.
  const int linear = int(tg.y) * gn + int(tg.x);
  const int swz = min(4, gn);
  const int panel_w = swz * gm;
  const int panel = linear / panel_w;
  const int rem = linear - panel * panel_w;
  const int rem_n = min(swz, gn - panel * swz);
  const int ty = rem / rem_n;
  const int tx = panel * swz + (rem - ty * rem_n);
  if (tx >= gn || ty >= gm) return;
  const int r0 = ty * BM, c0 = tx * BN;

  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(const_cast<device bfloat*>(A), dextents<int, 2>(K, M));
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tB(const_cast<device bfloat*>(B), dextents<int, 2>(K, N));
  auto sA0 = tA.slice(0, 0);
  auto sB0 = tB.slice(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  for (int i = 0; i < (int)acc.get_capacity(); ++i) acc[i] = 0.0f;

  for (int k = 0; k < K; k += BK) {
    auto sA = tA.slice(k, r0);
    auto sB = tB.slice(k, c0);
    op.run(sA, sB, acc);
  }

  if (a.y_f32 && r0 + BM <= M && c0 + BN <= N) {
    device float* Yf = reinterpret_cast<device float*>(Y) + a.y_col;
    tensor<device float, dextents<int, 2>, tensor_inline> tC(Yf, dextents<int, 2>(int(a.y_stride), M));
    auto sC = tC.slice(c0, r0);
    acc.store(sC);
  } else if (!a.y_f32 && r0 + BM <= M && c0 + BN <= N) {
    auto out_ct = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), bfloat>();
    for (int i = 0; i < (int)acc.get_capacity(); ++i) out_ct[i] = bfloat(acc[i]);
    device bfloat* Yb = reinterpret_cast<device bfloat*>(Y) + a.y_col;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tC(Yb, dextents<int, 2>(int(a.y_stride), M));
    auto sC = tC.slice(c0, r0);
    out_ct.store(sC);
  } else {
    for (int i = 0; i < (int)acc.get_capacity(); ++i) {
      auto idx = acc.get_multidimensional_index(i);
      const int col = c0 + idx[0];
      const int row = r0 + idx[1];
      if (row < M && col < N) {
        const ulong off = ulong(row) * a.y_stride + a.y_col + ulong(col);
        if (a.y_f32) reinterpret_cast<device float*>(Y)[off] = acc[i];
        else reinterpret_cast<device bfloat*>(Y)[off] = bfloat(acc[i]);
      }
    }
  }
}
#else
kernel void tf_exlr8_matmul2d_bf16(const device bfloat* A [[buffer(0)]], const device bfloat* B [[buffer(1)]],
                                   device uchar* Y [[buffer(2)]], constant TfM4DenseArgs& a [[buffer(3)]],
                                   uint2 tg [[threadgroup_position_in_grid]]) {
  (void)A; (void)B; (void)Y; (void)a; (void)tg;
}
#endif

// Metal 4 INT8xINT8->INT32 dense prefill: per-token int8 X + per-row int8 W -> dynamic_extent matmul2d.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_exlr8_cast_f32_i8(const device float* X [[buffer(0)]], const device TfDenseJob* jobs [[buffer(1)]],
                                 device int8_t* Xq [[buffer(2)]], constant TfM4DenseArgs& a [[buffer(3)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const TfDenseJob j = jobs[a.job_idx];
  const uint row = tg.y;
  if (row >= a.rows) return;
  const device float* xrow = X + ulong(row) * a.x_stride + j.x_col;
  float amax = 0.0f;
  for (uint col = tid * 4u; col < j.ins; col += 1024u) {
    const float4 v = fabs(*reinterpret_cast<const device float4*>(xrow + col));
    amax = max(amax, max(max(v.x, v.y), max(v.z, v.w)));
  }
  amax = simd_max(amax);
  threadgroup float smax[8];
  if (lane == 0u) smax[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rmax = 0.0f;
  for (uint s = 0u; s < 8u; ++s) rmax = max(rmax, smax[s]);
  const ulong xs_off = (ulong(a.rows) * ulong(j.ins) + 255ul) & ~255ul;
  if (tid == 0u) reinterpret_cast<device float*>(Xq + xs_off)[row] = rmax * (1.0f / 127.0f);
  const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  device int8_t* dst = Xq + ulong(row) * j.ins;
  for (uint col = tid * 4u; col < j.ins; col += 1024u) {
    const float4 v = clamp(rint(*reinterpret_cast<const device float4*>(xrow + col) * inv), -127.0f, 127.0f);
    *reinterpret_cast<device char4*>(dst + col) = char4(int8_t(v.x), int8_t(v.y), int8_t(v.z), int8_t(v.w));
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_exlr8_cast_bf16_i8(const device bfloat* X [[buffer(0)]], const device TfDenseJob* jobs [[buffer(1)]],
                                  device int8_t* Xq [[buffer(2)]], constant TfM4DenseArgs& a [[buffer(3)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const TfDenseJob j = jobs[a.job_idx];
  const uint row = tg.y;
  if (row >= a.rows) return;
  const device bfloat* xrow = X + ulong(row) * a.x_stride + j.x_col;
  float amax = 0.0f;
  for (uint col = tid * 4u; col < j.ins; col += 1024u) {
    const float4 v = fabs(float4(*reinterpret_cast<const device bfloat4*>(xrow + col)));
    amax = max(amax, max(max(v.x, v.y), max(v.z, v.w)));
  }
  amax = simd_max(amax);
  threadgroup float smax[8];
  if (lane == 0u) smax[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rmax = 0.0f;
  for (uint s = 0u; s < 8u; ++s) rmax = max(rmax, smax[s]);
  const ulong xs_off = (ulong(a.rows) * ulong(j.ins) + 255ul) & ~255ul;
  if (tid == 0u) reinterpret_cast<device float*>(Xq + xs_off)[row] = rmax * (1.0f / 127.0f);
  const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  device int8_t* dst = Xq + ulong(row) * j.ins;
  for (uint col = tid * 4u; col < j.ins; col += 1024u) {
    const float4 v = clamp(rint(float4(*reinterpret_cast<const device bfloat4*>(xrow + col)) * inv), -127.0f, 127.0f);
    *reinterpret_cast<device char4*>(dst + col) = char4(int8_t(v.x), int8_t(v.y), int8_t(v.z), int8_t(v.w));
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_exlr8_dequant_i8(const device uchar* W [[buffer(0)]], const device TfDenseJob* jobs [[buffer(1)]],
                                device int8_t* Wq [[buffer(2)]], constant TfM4DenseArgs& a [[buffer(3)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  const TfDenseJob j = jobs[a.job_idx];
  const uint row_loc = tg.y * 8u + (tid >> 5);
  if (row_loc >= j.outs) return;
  const uint col_loc = tg.x * 128u + lane * 4u;
  if (col_loc >= j.ins) return;
  const uint o = j.out0 + row_loc;
  const uint i = j.in0 + col_loc;
  const uint sc_stride = (j.in_total + 127u) / 128u;
  const uint c0_sc = j.in0 / 128u;
  const uint nbc = j.ins / 128u;
  const device float* sc_row = reinterpret_cast<const device float*>(W + j.s) + ulong(o / 128u) * sc_stride + c0_sc;
  float smax = 0.0f;
  for (uint bc = lane; bc < nbc; bc += 32u) smax = max(smax, fabs(sc_row[bc]));
  smax = simd_max(smax);
  const ulong ws_off = (ulong(a.outs) * ulong(a.ins) + 255ul) & ~255ul;
  if (tg.x == 0u && lane == 0u) {
    reinterpret_cast<device float*>(Wq + ws_off)[a.y_col + row_loc] = smax * (448.0f / 127.0f);
  }
  const float sc = sc_row[col_loc >> 7];
  const float mul = (smax > 0.0f) ? (sc * (256.0f * 127.0f / (448.0f * smax))) : 0.0f;
  const uint q = *reinterpret_cast<const device uint*>(W + j.w + ulong(o) * j.in_total + i);
  const float4 raw = float4(
      float(as_type<half>(ushort(((q & 0x80u) << 8) | ((q & 0x7Fu) << 7)))),
      float(as_type<half>(ushort((((q >> 8) & 0x80u) << 8) | (((q >> 8) & 0x7Fu) << 7)))),
      float(as_type<half>(ushort((((q >> 16) & 0x80u) << 8) | (((q >> 16) & 0x7Fu) << 7)))),
      float(as_type<half>(ushort((((q >> 24) & 0x80u) << 8) | (((q >> 24) & 0x7Fu) << 7)))));
  const float4 v = clamp(rint(raw * mul), -127.0f, 127.0f);
  *reinterpret_cast<device char4*>(Wq + ulong(a.y_col + row_loc) * a.ins + col_loc) = char4(int8_t(v.x), int8_t(v.y), int8_t(v.z), int8_t(v.w));
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_exlr8_dequant_row_i8(const device uchar* W [[buffer(0)]], const device TfDenseJob* jobs [[buffer(1)]],
                                    device int8_t* Wq [[buffer(2)]], constant TfM4DenseArgs& a [[buffer(3)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const TfDenseJob j = jobs[a.job_idx];
  const uint row_loc = tg.y;
  if (row_loc >= j.outs) return;
  const uint o = j.out0 + row_loc;
  const bool is_f32 = (j.format == TF_FP32);
  float amax = 0.0f;
  for (uint col = tid * 4u; col < j.ins; col += 1024u) {
    const uint i = j.in0 + col;
    const float4 v = is_f32 ? fabs(*reinterpret_cast<const device float4*>(W + j.w + 4ul * (ulong(o) * j.in_total + i)))
                            : fabs(float4(*reinterpret_cast<const device bfloat4*>(W + j.w + 2ul * (ulong(o) * j.in_total + i))));
    amax = max(amax, max(max(v.x, v.y), max(v.z, v.w)));
  }
  amax = simd_max(amax);
  threadgroup float smax[8];
  if (lane == 0u) smax[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rmax = 0.0f;
  for (uint s = 0u; s < 8u; ++s) rmax = max(rmax, smax[s]);
  const ulong ws_off = (ulong(a.outs) * ulong(a.ins) + 255ul) & ~255ul;
  if (tid == 0u) reinterpret_cast<device float*>(Wq + ws_off)[a.y_col + row_loc] = rmax * (1.0f / 127.0f);
  const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  device int8_t* dst = Wq + ulong(a.y_col + row_loc) * a.ins;
  for (uint col = tid * 4u; col < j.ins; col += 1024u) {
    const uint i = j.in0 + col;
    const float4 raw = is_f32 ? *reinterpret_cast<const device float4*>(W + j.w + 4ul * (ulong(o) * j.in_total + i))
                              : float4(*reinterpret_cast<const device bfloat4*>(W + j.w + 2ul * (ulong(o) * j.in_total + i)));
    const float4 v = clamp(rint(raw * inv), -127.0f, 127.0f);
    *reinterpret_cast<device char4*>(dst + col) = char4(int8_t(v.x), int8_t(v.y), int8_t(v.z), int8_t(v.w));
  }
}

#ifndef TF_SIMD_FRAGS
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_exlr8_matmul2d_i8(const device int8_t* A [[buffer(0)]], const device int8_t* B [[buffer(1)]],
                                 device uchar* Y [[buffer(2)]], constant TfM4DenseArgs& a [[buffer(3)]],
                                 uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  constexpr int BM = 128, BN = 128;
  const int M = int(a.rows), N = int(a.outs), K = int(a.ins);
  const int gn = (N + BN - 1) / BN, gm = (M + BM - 1) / BM;
  const int linear = int(tg.y) * gn + int(tg.x);
  const int swz = min(4, gn);
  const int panel_w = swz * gm;
  const int panel = linear / panel_w;
  const int rem = linear - panel * panel_w;
  const int rem_n = min(swz, gn - panel * swz);
  const int ty = rem / rem_n;
  const int tx = panel * swz + (rem - ty * rem_n);
  if (tx >= gn || ty >= gm) return;
  const int r0 = ty * BM, c0 = tx * BN;

  const ulong xs_off = (ulong(a.rows) * ulong(a.ins) + 255ul) & ~255ul;
  const ulong ws_off = (ulong(a.outs) * ulong(a.ins) + 255ul) & ~255ul;
  const device float* XS = reinterpret_cast<const device float*>(A + xs_off);
  const device float* WS = reinterpret_cast<const device float*>(B + ws_off);

  constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<8>> op;
  tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(const_cast<device int8_t*>(A), dextents<int, 2>(K, M));
  tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(const_cast<device int8_t*>(B), dextents<int, 2>(K, N));

  threadgroup float s_xs[128];
  threadgroup float s_ws[128];
  if (tid < 128u) s_xs[tid] = (r0 + int(tid) < M) ? XS[r0 + int(tid)] : 0.0f;
  else s_ws[tid - 128u] = (c0 + int(tid - 128u) < N) ? WS[c0 + int(tid - 128u)] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (r0 + BM <= M && c0 + BN <= N) {
    auto sA = tA.slice<dynamic_extent, BM>(0, r0);
    auto sB = tB.slice<dynamic_extent, BN>(0, c0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int>();
    op.run(sA, sB, acc);
    if (a.y_f32) {
      auto out_ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
      TF_UNROLL
      for (int i = 0; i < (int)acc.get_capacity(); ++i) {
        auto idx = acc.get_multidimensional_index(i);
        out_ct[i] = float(acc[i]) * (s_xs[idx[1]] * s_ws[idx[0]]);
      }
      device float* Yf = reinterpret_cast<device float*>(Y) + a.y_col;
      tensor<device float, dextents<int, 2>, tensor_inline> tC(Yf, dextents<int, 2>(int(a.y_stride), M));
      auto sC = tC.slice<BN, BM>(c0, r0);
      out_ct.store(sC);
    } else {
      auto out_ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), bfloat>();
      TF_UNROLL
      for (int i = 0; i < (int)acc.get_capacity(); ++i) {
        auto idx = acc.get_multidimensional_index(i);
        out_ct[i] = bfloat(float(acc[i]) * (s_xs[idx[1]] * s_ws[idx[0]]));
      }
      device bfloat* Yb = reinterpret_cast<device bfloat*>(Y) + a.y_col;
      tensor<device bfloat, dextents<int, 2>, tensor_inline> tC(Yb, dextents<int, 2>(int(a.y_stride), M));
      auto sC = tC.slice<BN, BM>(c0, r0);
      out_ct.store(sC);
    }
  } else {
    auto sA = tA.slice(0, r0);
    auto sB = tB.slice(0, c0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int>();
    op.run(sA, sB, acc);
    for (int i = 0; i < (int)acc.get_capacity(); ++i) {
      auto idx = acc.get_multidimensional_index(i);
      const int col = c0 + idx[0];
      const int row = r0 + idx[1];
      if (row < M && col < N) {
        const float v = float(acc[i]) * (s_xs[idx[1]] * s_ws[idx[0]]);
        const ulong off = ulong(row) * a.y_stride + a.y_col + ulong(col);
        if (a.y_f32) reinterpret_cast<device float*>(Y)[off] = v;
        else reinterpret_cast<device bfloat*>(Y)[off] = bfloat(v);
      }
    }
  }
}
#else
kernel void tf_exlr8_matmul2d_i8(const device int8_t* A [[buffer(0)]], const device int8_t* B [[buffer(1)]],
                                 device uchar* Y [[buffer(2)]], constant TfM4DenseArgs& a [[buffer(3)]],
                                 uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  (void)A; (void)B; (void)Y; (void)a; (void)tid; (void)tg;
}
#endif
