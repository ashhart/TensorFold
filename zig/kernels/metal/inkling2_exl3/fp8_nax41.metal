// Metal 4.1 native half x metal_fp8_e4m3_format NAX kernels for Inkling 2 Mini (0-ULP exact fallback).
#if defined(TF_HAS_FP8_NAX41)

template <int TILE_ROWS, uint SGN>
inline void ink_fp8_nax41_gemm_2d(
    const device bfloat* X, const device uchar* W, const device uchar* S, device bfloat* Y,
    uint rows, uint n, uint k, uint kb, uint row_block, uint scale_dtype, uint x_stride, uint y_stride,
    uint row0_tg, uint o_tg, uint sg, uint lane) {
  using namespace mpp::tensor_ops;
  constexpr int MT_DESC = TILE_ROWS <= 16 ? 16 : 32;
  const uint sg_m = sg / SGN, sg_n = sg % SGN;
  const uint row0 = row0_tg + sg_m * uint(TILE_ROWS);
  const uint o_sg = o_tg + sg_n * 32u;
  if (row0 >= rows || o_sg >= n) return;
  const uint nr = min(uint(TILE_ROWS), rows - row0);
  const device ushort* Xr = reinterpret_cast<const device ushort*>(X + ulong(row0) * x_stride);
  if (row_block == 128u && o_sg + 32u <= n) {
    constexpr auto d_mac = matmul2d_descriptor(MT_DESC, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_mac, execution_simdgroup> op;
    auto lt_t = op.template get_left_input_cooperative_tensor<half, metal_fp8_e4m3_format, float>();
    using LtT = metal::remove_addrspace_t<decltype(lt_t)>;
    using WtT = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
    auto tot = op.template get_destination_cooperative_tensor<LtT, WtT, float>();
    if (tf_fp8nax41::accum_block128_contig<MT_DESC, 32>(Xr, x_stride, W, S, nr, o_sg, k, kb, scale_dtype, tot)) {
      tf_fp8nax41::store_coop_bf16<MT_DESC, 32>(tot, Y, y_stride, row0, nr, o_sg, n);
      return;
    }
  }
  tf_fp8nax41::exact_tile_contig_bf16<32u>(
      Xr, x_stride, W, S, Y + ulong(row0) * y_stride, y_stride, nr, o_sg, n, k, kb, row_block, scale_dtype, lane);
}

// 8-SG (4M x 2N of 32x64) zero-TGSM, zero-barrier direct 128x128 FP8 prefill tile without BF16 scratch.
inline void ink_fp8_nax41_tl128_tile(
    const device bfloat* X, const device uchar* W, const device uchar* S, device bfloat* Y,
    uint row0_tg, uint rows, uint o_tg, uint n, uint k, uint kb, uint row_block,
    uint scale_dtype, uint x_stride, uint y_stride, uint sg, uint lane) {
  using namespace mpp::tensor_ops;
  const uint sg_m = sg >> 1u, sg_n = sg & 1u;
  const uint row0 = row0_tg + sg_m * 32u;
  const uint o_sg = o_tg + sg_n * 64u;
  if (row0 >= rows || o_sg >= n) return;
  const uint nr = min(32u, rows - row0);
  const device ushort* Xr = reinterpret_cast<const device ushort*>(X + ulong(row0) * x_stride);
  if (row_block == 128u && o_sg + 64u <= n) {
    constexpr auto d_mac = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_mac, execution_simdgroup> op;
    auto lt_t = op.template get_left_input_cooperative_tensor<half, metal_fp8_e4m3_format, float>();
    using LtT = metal::remove_addrspace_t<decltype(lt_t)>;
    using WtT = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
    auto tot0 = op.template get_destination_cooperative_tensor<LtT, WtT, float>();
    auto tot1 = op.template get_destination_cooperative_tensor<LtT, WtT, float>();
    if (tf_fp8nax41::accum_block128_contig_2n<32>(Xr, x_stride, W, S, nr, o_sg, k, kb, scale_dtype, tot0, tot1)) {
      tf_fp8nax41::store_coop_bf16<32, 32>(tot0, Y, y_stride, row0, nr, o_sg, n);
      tf_fp8nax41::store_coop_bf16<32, 32>(tot1, Y, y_stride, row0, nr, o_sg + 32u, n);
      return;
    }
  }
  device bfloat* Yr = Y + ulong(row0) * y_stride;
  tf_fp8nax41::exact_tile_contig_bf16<32u>(Xr, x_stride, W, S, Yr, y_stride, nr, o_sg, n, k, kb, row_block, scale_dtype, lane);
  tf_fp8nax41::exact_tile_contig_bf16<32u>(Xr, x_stride, W, S, Yr, y_stride, nr, o_sg + 32u, n, k, kb, row_block, scale_dtype, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_fp8_gemm_nax41_r8(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  ink_fp8_nax41_gemm_2d<8, 1u>(
      X, W, S, Y, a.rows, a.n, a.k, a.kb, a.row_block, a.scale_dtype, a.x_stride, a.y_stride,
      tg.y * 8u, tg.x * 32u, 0u, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_fp8_gemm_nax41_r16(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  ink_fp8_nax41_gemm_2d<16, 1u>(
      X, W, S, Y, a.rows, a.n, a.k, a.kb, a.row_block, a.scale_dtype, a.x_stride, a.y_stride,
      tg.y * 16u, tg.x * 32u, 0u, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_fp8_gemm_nax41_r32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  ink_fp8_nax41_gemm_2d<16, 1u>(
      X, W, S, Y, a.rows, a.n, a.k, a.kb, a.row_block, a.scale_dtype, a.x_stride, a.y_stride,
      tg.y * 16u, tg.x * 32u, 0u, lane);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void tf_ink2_fp8_gemm_nax41_r64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  ink_fp8_nax41_gemm_2d<32, 1u>(
      X, W, S, Y, a.rows, a.n, a.k, a.kb, a.row_block, a.scale_dtype, a.x_stride, a.y_stride,
      tg.y * 64u, tg.x * 32u, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_gemm_nax41_pf64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg_raw [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint2 tg = tf_fp8nax41::swizzle_2d(tg_raw, grid);
  ink_fp8_nax41_gemm_2d<32, 2u>(
      X, W, S, Y, a.rows, a.n, a.k, a.kb, a.row_block, a.scale_dtype, a.x_stride, a.y_stride,
      tg.y * 64u, tg.x * 64u, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_fp8_gemm_nax41_tl128(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg_raw [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint2 tg = tf_fp8nax41::swizzle_2d(tg_raw, grid);
  ink_fp8_nax41_tl128_tile(
      X, W, S, Y, tg.y * 128u, a.rows, tg.x * 128u, a.n, a.k, a.kb, a.row_block,
      a.scale_dtype, a.x_stride, a.y_stride, sg, lane);
}

struct InkFp8Nax41Proj6Sel {
  const device bfloat* px;
  const device uchar* pw;
  const device uchar* ps;
  device bfloat* py;
  uint pn;
  uint prb;
  uint pdt;
  uint o_sg;
  bool is_fp8;
};

// Selects one of the 5 FP8 attention projections or marks is_fp8=false for the trailing BF16 sink tile.
inline InkFp8Nax41Proj6Sel ink_fp8_nax41_proj6_pick(
    uint tx, uint col_tile, constant InkFp8Proj6Args& a,
    const device bfloat* xq, const device bfloat* xk, const device bfloat* xv,
    const device uchar* wq, const device uchar* wk, const device uchar* wv,
    const device uchar* wr, const device uchar* wg,
    const device uchar* sq, const device uchar* sk, const device uchar* sv,
    const device uchar* sr, const device uchar* sg_s,
    device bfloat* yq, device bfloat* yk, device bfloat* yv, device bfloat* yr, device bfloat* yg) {
  const uint tq = (a.nq + col_tile - 1u) / col_tile;
  const uint tk = (a.nk + col_tile - 1u) / col_tile;
  const uint tv = (a.nv + col_tile - 1u) / col_tile;
  const uint tr = (a.nr + col_tile - 1u) / col_tile;
  const uint tg_n = (a.ng + col_tile - 1u) / col_tile;
  if (tx < tq) return InkFp8Nax41Proj6Sel{xq, wq, sq, yq, a.nq, a.rb_q, a.dt_q, tx * col_tile, true};
  tx -= tq;
  if (tx < tk) return InkFp8Nax41Proj6Sel{xk, wk, sk, yk, a.nk, a.rb_k, a.dt_k, tx * col_tile, true};
  tx -= tk;
  if (tx < tv) return InkFp8Nax41Proj6Sel{xv, wv, sv, yv, a.nv, a.rb_v, a.dt_v, tx * col_tile, true};
  tx -= tv;
  if (tx < tr) return InkFp8Nax41Proj6Sel{xq, wr, sr, yr, a.nr, a.rb_r, a.dt_r, tx * col_tile, true};
  tx -= tr;
  if (tx < tg_n) return InkFp8Nax41Proj6Sel{xq, wg, sg_s, yg, a.ng, a.rb_g, a.dt_g, tx * col_tile, true};
  return InkFp8Nax41Proj6Sel{xq, wq, sq, yq, a.ns, 128u, 0u, (tx - tg_n) * (col_tile == 128u ? 32u : col_tile), false};
}

template <int MT_EFF>
inline void ink_fp8_nax41_proj6_small(
    const device bfloat* xq, const device bfloat* xk, const device bfloat* xv,
    const device uchar* wq, const device uchar* wk, const device uchar* wv,
    const device uchar* wr, const device uchar* wg, const device bfloat* ws,
    const device uchar* sq, const device uchar* sk, const device uchar* sv,
    const device uchar* sr, const device uchar* sg_s,
    device bfloat* yq, device bfloat* yk, device bfloat* yv,
    device bfloat* yr, device bfloat* yg, device bfloat* ys,
    constant InkFp8Proj6Args& a, uint2 tg, uint lane) {
  const uint row0 = tg.y * uint(MT_EFF);
  if (row0 >= a.rows) return;
  const InkFp8Nax41Proj6Sel s = ink_fp8_nax41_proj6_pick(
      tg.x, 32u, a, xq, xk, xv, wq, wk, wv, wr, wg, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg);
  const uint o_sg = s.o_sg;
  if (s.is_fp8) {
    ink_fp8_nax41_gemm_2d<MT_EFF, 1u>(
        s.px, s.pw, s.ps, s.py, a.rows, s.pn, a.k, a.kb, s.prb, s.pdt, a.k, s.pn, row0, o_sg, 0u, lane);
    return;
  }
  if (o_sg >= a.ns) return;
  const uint rows_rem = min(a.rows - row0, uint(MT_EFF)), n_rem = min(a.ns - o_sg, 32u);
  const short2 home = tfp::frag_home(ushort(lane));
  ink_fp8_sink_exact_band(
      xq + ulong(row0) * a.k, ws + ulong(o_sg) * a.k, ys + ulong(row0) * a.ns + o_sg,
      rows_rem, n_rem, a.k, a.ns, 0u, home);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_fp8_proj6_nax41_r8(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]],
    const device bfloat* xv [[buffer(2)]], const device uchar* wq [[buffer(3)]],
    const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]],
    const device bfloat* ws [[buffer(8)]], const device uchar* sq [[buffer(9)]],
    const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]],
    device bfloat* yv [[buffer(16)]], device bfloat* yr [[buffer(17)]],
    device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  ink_fp8_nax41_proj6_small<8>(
      xq, xk, xv, wq, wk, wv, wr, wg, ws, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, ys,
      a, tg, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_fp8_proj6_nax41_r16(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]],
    const device bfloat* xv [[buffer(2)]], const device uchar* wq [[buffer(3)]],
    const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]],
    const device bfloat* ws [[buffer(8)]], const device uchar* sq [[buffer(9)]],
    const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]],
    device bfloat* yv [[buffer(16)]], device bfloat* yr [[buffer(17)]],
    device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  ink_fp8_nax41_proj6_small<16>(
      xq, xk, xv, wq, wk, wv, wr, wg, ws, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, ys,
      a, tg, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_fp8_proj6_nax41_r32(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]],
    const device bfloat* xv [[buffer(2)]], const device uchar* wq [[buffer(3)]],
    const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]],
    const device bfloat* ws [[buffer(8)]], const device uchar* sq [[buffer(9)]],
    const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]],
    device bfloat* yv [[buffer(16)]], device bfloat* yr [[buffer(17)]],
    device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  ink_fp8_nax41_proj6_small<16>(
      xq, xk, xv, wq, wk, wv, wr, wg, ws, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, ys,
      a, tg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_proj6_nax41_r64(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]],
    const device bfloat* xv [[buffer(2)]], const device uchar* wq [[buffer(3)]],
    const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]],
    const device bfloat* ws [[buffer(8)]], const device uchar* sq [[buffer(9)]],
    const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]],
    device bfloat* yv [[buffer(16)]], device bfloat* yr [[buffer(17)]],
    device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = tg.y * 64u;
  if (row0 >= a.rows) return;
  const InkFp8Nax41Proj6Sel s = ink_fp8_nax41_proj6_pick(
      tg.x, 32u, a, xq, xk, xv, wq, wk, wv, wr, wg, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg);
  const uint o_sg = s.o_sg;
  if (s.is_fp8) {
    ink_fp8_nax41_gemm_2d<16, 1u>(s.px, s.pw, s.ps, s.py, a.rows, s.pn, a.k, a.kb, s.prb, s.pdt, a.k, s.pn, row0, o_sg, sg, lane);
    return;
  }
  if (o_sg >= a.ns) return;
  const short2 home = tfp::frag_home(ushort(lane));
  ink_fp8_sink_exact_band(
      xq + ulong(row0) * a.k, ws + ulong(o_sg) * a.k, ys + ulong(row0) * a.ns + o_sg,
      min(a.rows - row0, 64u), min(a.ns - o_sg, 32u), a.k, a.ns, sg, home);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_proj6_nax41_pf64(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]],
    const device bfloat* xv [[buffer(2)]], const device uchar* wq [[buffer(3)]],
    const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]],
    const device bfloat* ws [[buffer(8)]], const device uchar* sq [[buffer(9)]],
    const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]],
    device bfloat* yv [[buffer(16)]], device bfloat* yr [[buffer(17)]],
    device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = tg.y * 64u;
  if (row0 >= a.rows) return;
  const InkFp8Nax41Proj6Sel s = ink_fp8_nax41_proj6_pick(
      tg.x, 64u, a, xq, xk, xv, wq, wk, wv, wr, wg, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg);
  const uint o_sg = s.o_sg;
  if (s.is_fp8) {
    ink_fp8_nax41_gemm_2d<32, 2u>(s.px, s.pw, s.ps, s.py, a.rows, s.pn, a.k, a.kb, s.prb, s.pdt, a.k, s.pn, row0, o_sg, sg, lane);
    return;
  }
  if (o_sg >= a.ns) return;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint rows_rem = min(a.rows - row0, 64u);
  ink_fp8_sink_exact_band(
      xq + ulong(row0) * a.k, ws + ulong(o_sg) * a.k, ys + ulong(row0) * a.ns + o_sg,
      rows_rem, min(a.ns - o_sg, 32u), a.k, a.ns, sg, home);
  if (o_sg + 32u < a.ns) {
    ink_fp8_sink_exact_band(
        xq + ulong(row0) * a.k, ws + ulong(o_sg + 32u) * a.k, ys + ulong(row0) * a.ns + o_sg + 32u,
        rows_rem, min(a.ns - o_sg - 32u, 32u), a.k, a.ns, sg, home);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_fp8_proj6_nax41_tl128(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]],
    const device bfloat* xv [[buffer(2)]], const device uchar* wq [[buffer(3)]],
    const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]],
    const device bfloat* ws [[buffer(8)]], const device uchar* sq [[buffer(9)]],
    const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]],
    device bfloat* yv [[buffer(16)]], device bfloat* yr [[buffer(17)]],
    device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = tg.y * 128u;
  if (row0 >= a.rows) return;
  const InkFp8Nax41Proj6Sel s = ink_fp8_nax41_proj6_pick(
      tg.x, 128u, a, xq, xk, xv, wq, wk, wv, wr, wg, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg);
  const uint o_sg = s.o_sg;
  if (s.is_fp8) {
    ink_fp8_nax41_tl128_tile(s.px, s.pw, s.ps, s.py, row0, a.rows, o_sg, s.pn, a.k, a.kb, s.prb, s.pdt, a.k, s.pn, sg, lane);
    return;
  }
  if (o_sg >= a.ns) return;
  const short2 home = tfp::frag_home(ushort(lane));
  ink_fp8_sink_exact_band(
      xq + ulong(row0) * a.k, ws + ulong(o_sg) * a.k, ys + ulong(row0) * a.ns + o_sg,
      min(a.rows - row0, 128u), min(a.ns - o_sg, 32u), a.k, a.ns, sg, home);
}
#endif
