// Pre-dequantized tiled 128x128 8-SG NAX prefill FP8 GEMM and proj6 kernels (0-ULP FP32 exact).

struct InkFp8DeqArgs {
  uint n, k, kb;
};

struct InkFp8DeqProj5Args {
  uint k, kb, tq, tk, tv, tr, tg_n;
};

inline void ink_fp8_deq_tile128(
    const device uchar* W, device bfloat* Wbf, uint n, uint k, uint kb,
    uint cb, uint local_nt, uint dst_nt, uint tid) {
  const uint r_base = tid >> 3, c4 = tid & 7u;
  const uint k_off = cb * 128u + c4 * 16u;
  const ulong tile_base = (ulong(dst_nt) * kb + cb) * 16384ul;
  device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(Wbf + tile_base);
  TF_UNROLL for (uint r = r_base; r < 128u; r += 32u) {
    const uint row = local_nt * 128u + r;
    const uint4 q = (row < n)
        ? uint4(*reinterpret_cast<const device packed_uint4*>(W + ulong(row) * k + k_off))
        : uint4(0u);
    const uint d = r * 32u + c4 * 4u;
    dst4[d + 0u] = ink_fp8_unpack4_alu(q.x);
    dst4[d + 1u] = ink_fp8_unpack4_alu(q.y);
    dst4[d + 2u] = ink_fp8_unpack4_alu(q.z);
    dst4[d + 3u] = ink_fp8_unpack4_alu(q.w);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_fp8_deq_tl128_nax(
    const device uchar* W [[buffer(0)]], device bfloat* Wbf [[buffer(1)]],
    constant InkFp8DeqArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tg.x >= a.kb || tg.y * 128u >= a.n) return;
  ink_fp8_deq_tile128(W, Wbf, a.n, a.k, a.kb, tg.x, tg.y, tg.y, tid);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_fp8_deq_proj5_tl128_nax(
    const device uchar* wq [[buffer(0)]], const device uchar* wk [[buffer(1)]],
    const device uchar* wv [[buffer(2)]], const device uchar* wr [[buffer(3)]],
    const device uchar* wg [[buffer(4)]], device bfloat* Wbf [[buffer(5)]],
    constant InkFp8DeqProj5Args& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint cb = tg.x, dst_nt = tg.y;
  if (cb >= a.kb) return;
  uint tx = dst_nt;
  const device uchar* W = wq;
  uint tn = a.tq;
  if (tx < a.tq) {
    W = wq; tn = a.tq;
  } else if ((tx -= a.tq) < a.tk) {
    W = wk; tn = a.tk;
  } else if ((tx -= a.tk) < a.tv) {
    W = wv; tn = a.tv;
  } else if ((tx -= a.tv) < a.tr) {
    W = wr; tn = a.tr;
  } else if ((tx -= a.tr) < a.tg_n) {
    W = wg; tn = a.tg_n;
  } else {
    return;
  }
  ink_fp8_deq_tile128(W, Wbf, tn * 128u, a.k, a.kb, cb, tx, dst_nt, tid);
}

inline void ink_fp8_tl128_tile(
    const device bfloat* X, const device bfloat* Wbf_tile0, const device uchar* S,
    device bfloat* Y, uint row0, uint rows, uint o_sg, uint kb,
    uint scale_dtype, uint x_stride, uint y_stride) {
  using namespace mpp::tensor_ops;
  const bool full = (row0 + 128u <= rows);
  const uint rows_rem = full ? 128u : (rows - row0);
  constexpr auto desc = matmul2d_descriptor(
      128, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<8>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(row0) * x_stride),
      dextents<int32_t, 2>(int(x_stride), int(rows_rem)));
  tensor<device bfloat, extents<int32_t, 128, 128>, tensor_inline> tw0(
      const_cast<device bfloat*>(Wbf_tile0), extents<int32_t, 128, 128>());
  auto a0 = tx.slice(0, 0);
  auto b0 = tw0.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  auto part = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
  const ulong rb128 = ulong(o_sg >> 7);
  for (uint cb = 0u; cb < kb; ++cb) {
    tensor<device bfloat, extents<int32_t, 128, 128>, tensor_inline> twc(
        const_cast<device bfloat*>(Wbf_tile0 + ulong(cb) * 16384ul), extents<int32_t, 128, 128>());
    auto ak = tx.slice(int(cb * 128u), 0);
    auto bk = twc.slice(0, 0);
    op.run(ak, bk, part);
    const float sc = ink_fp8_scale(S, scale_dtype, rb128 * kb + cb);
    TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = fma(sc, part[i], tot[i]);
  }
  if (full) {
    auto tot_bf = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, bfloat>();
    TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) tot_bf[i] = bfloat(tot[i]);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(
        Y + ulong(row0) * y_stride + o_sg, dextents<int32_t, 2>(int(y_stride), 128));
    tot_bf.store(ty);
  } else {
    ink_fp8_store_coop(tot, Y + ulong(row0) * y_stride + o_sg, y_stride, rows_rem, 128u);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_fp8_gemm_tl128_nax(
    const device bfloat* X [[buffer(0)]], const device bfloat* Wbf [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = tg.y * 128u, o_sg = tg.x * 128u;
  if (row0 >= a.rows || o_sg >= a.n) return;
  const device bfloat* tile0 = Wbf + ulong(tg.x) * a.kb * 16384ul;
  ink_fp8_tl128_tile(X, tile0, S, Y, row0, a.rows, o_sg, a.kb, a.scale_dtype, a.x_stride, a.y_stride);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_fp8_proj6_tl128_nax(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]],
    const device bfloat* xv [[buffer(2)]], const device bfloat* Wbf [[buffer(3)]],
    const device bfloat* ws [[buffer(4)]], const device uchar* sq [[buffer(5)]],
    const device uchar* sk [[buffer(6)]], const device uchar* sv [[buffer(7)]],
    const device uchar* sr [[buffer(8)]], const device uchar* sg_s [[buffer(9)]],
    device bfloat* yq [[buffer(10)]], device bfloat* yk [[buffer(11)]],
    device bfloat* yv [[buffer(12)]], device bfloat* yr [[buffer(13)]],
    device bfloat* yg [[buffer(14)]], device bfloat* ys [[buffer(15)]],
    constant InkFp8Proj6Args& a [[buffer(16)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = tg.y * 128u;
  if (row0 >= a.rows) return;
  const uint tq = a.nq >> 7, tk = a.nk >> 7, tv = a.nv >> 7, tr = a.nr >> 7, tg_n = a.ng >> 7;
  uint tx = tg.x;
  const device bfloat* px = xq;
  const device uchar* ps = sq;
  device bfloat* py = yq;
  uint pn = a.nq, pdt = a.dt_q;
  if (tx < tq) {
    px = xq; ps = sq; py = yq; pn = a.nq; pdt = a.dt_q;
  } else if ((tx -= tq) < tk) {
    px = xk; ps = sk; py = yk; pn = a.nk; pdt = a.dt_k;
  } else if ((tx -= tk) < tv) {
    px = xv; ps = sv; py = yv; pn = a.nv; pdt = a.dt_v;
  } else if ((tx -= tv) < tr) {
    px = xq; ps = sr; py = yr; pn = a.nr; pdt = a.dt_r;
  } else if ((tx -= tr) < tg_n) {
    px = xq; ps = sg_s; py = yg; pn = a.ng; pdt = a.dt_g;
  } else {
    const uint o_sg = (tx - tg_n) * 32u;
    if (o_sg >= a.ns) return;
    const uint rows_rem = min(a.rows - row0, 128u);
    const uint n_rem = min(a.ns - o_sg, 32u);
    const short2 home = tfp::frag_home(ushort(lane));
    ink_fp8_sink_exact_band(
        xq + ulong(row0) * a.k, ws + ulong(o_sg) * a.k, ys + ulong(row0) * a.ns + o_sg,
        rows_rem, n_rem, a.k, a.ns, sg, home);
    return;
  }
  const device bfloat* tile0 = Wbf + ulong(tg.x) * a.kb * 16384ul;
  ink_fp8_tl128_tile(px, tile0, ps, py, row0, a.rows, tx * 128u, a.kb, pdt, a.k, pn);
}
