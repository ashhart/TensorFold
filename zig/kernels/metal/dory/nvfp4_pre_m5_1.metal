[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_pf(
    const device bfloat* X [[buffer(0)]],
    const device uint* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4M3Args& a [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[32 * 32];
  alignas(8) threadgroup half ws[4 * 16 * 36];
  dory_nvfp4_m3_shx64_pf32<false>(X, W, S, Y, nullptr, a.rows, a.n, a.k, a.ldy, a.global, 1u,
                                  64u * tg.x, 32u * tg.y, 0u, tid, sg, lane, xs, ws);
}

// Split-K entrypoints .
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_sk_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4M3Args& a [[buffer(3)]],
    device float* sums [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  dory_nvfp4_m3_u4_tile<true>(X, W, S, nullptr, sums, a.rows, a.n, a.k, a.ldy, a.global, a.sk, 16u * tg.x, tg.z, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_sk4_m8(
    const device bfloat* X [[buffer(0)]],
    const device uint* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4M3Args& a [[buffer(3)]],
    device float* sums [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[4 * 8 * 32];
  alignas(8) threadgroup half ws[4 * 16 * 36];
  dory_nvfp4_m3_halfx<8u, true>(X, W, S, nullptr, sums, a.rows, a.n, a.k, a.ldy, a.global, a.sk,
                                16u * tg.x, 0u, tg.z, sg, lane, xs, ws);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_sk4_m16(
    const device bfloat* X [[buffer(0)]],
    const device uint* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4M3Args& a [[buffer(3)]],
    device float* sums [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[16 * 32];
  alignas(8) threadgroup half ws[4 * 16 * 36];
  dory_nvfp4_m3_shx64_m16<true>(X, W, S, nullptr, sums, a.rows, a.n, a.k, a.ldy, a.global, a.sk,
                                64u * tg.x, tg.z, tid, sg, lane, xs, ws);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_sk_pf32(
    const device bfloat* X [[buffer(0)]],
    const device uint* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4M3Args& a [[buffer(3)]],
    device float* sums [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[32 * 32];
  alignas(8) threadgroup half ws[4 * 16 * 36];
  dory_nvfp4_m3_shx64_pf32<true>(X, W, S, nullptr, sums, a.rows, a.n, a.k, a.ldy, a.global, a.sk,
                                 64u * tg.x, 32u * tg.y, tg.z, tid, sg, lane, xs, ws);
}

// Fused pair entrypoints (k+v in absorbRows, gate+up in encodeBlock).
#define DORY_FP4_M3_PAIR_SELECT(COL_STEP)                                                      \
  const uint col = (COL_STEP) * tg.x;                                                          \
  if (col >= a.n0 + a.n1) return;                                                              \
  const bool is0 = col < a.n0;                                                                 \
  const device uint* W = is0 ? W0 : W1;                                                        \
  const device uchar* S = is0 ? S0 : S1;                                                       \
  device bfloat* Y = is0 ? Y0 : Y1;                                                            \
  const uint n_out = is0 ? a.n0 : a.n1;                                                        \
  const uint ldy = is0 ? a.ldy0 : a.ldy1;                                                      \
  const float g_out = is0 ? a.g0 : a.g1;                                                       \
  const uint w0 = is0 ? col : (col - a.n0)

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_pair_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint* W0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    const device uint* W1 [[buffer(3)]],
    const device uchar* S1 [[buffer(4)]],
    device bfloat* Y0 [[buffer(5)]],
    device bfloat* Y1 [[buffer(6)]],
    constant DoryFp4M3PairArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  DORY_FP4_M3_PAIR_SELECT(16u);
  dory_nvfp4_m3_u4_tile<false>(X, W, S, Y, nullptr, a.rows, n_out, a.k, ldy, g_out, 1u, w0, 0u, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_pair_m8(
    const device bfloat* X [[buffer(0)]],
    const device uint* W0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    const device uint* W1 [[buffer(3)]],
    const device uchar* S1 [[buffer(4)]],
    device bfloat* Y0 [[buffer(5)]],
    device bfloat* Y1 [[buffer(6)]],
    constant DoryFp4M3PairArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[4 * 8 * 32];
  alignas(8) threadgroup half ws[4 * 16 * 36];
  DORY_FP4_M3_PAIR_SELECT(16u);
  dory_nvfp4_m3_halfx<8u, false>(X, W, S, Y, nullptr, a.rows, n_out, a.k, ldy, g_out, 1u,
                                 w0, 0u, 0u, sg, lane, xs, ws);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_pair_m16(
    const device bfloat* X [[buffer(0)]],
    const device uint* W0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    const device uint* W1 [[buffer(3)]],
    const device uchar* S1 [[buffer(4)]],
    device bfloat* Y0 [[buffer(5)]],
    device bfloat* Y1 [[buffer(6)]],
    constant DoryFp4M3PairArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[16 * 32];
  alignas(8) threadgroup half ws[4 * 16 * 36];
  DORY_FP4_M3_PAIR_SELECT(64u);
  dory_nvfp4_m3_shx64_m16<false>(X, W, S, Y, nullptr, a.rows, n_out, a.k, ldy, g_out, 1u,
                                 w0, 0u, tid, sg, lane, xs, ws);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_pair_pf(
    const device bfloat* X [[buffer(0)]],
    const device uint* W0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    const device uint* W1 [[buffer(3)]],
    const device uchar* S1 [[buffer(4)]],
    device bfloat* Y0 [[buffer(5)]],
    device bfloat* Y1 [[buffer(6)]],
    constant DoryFp4M3PairArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[32 * 32];
  alignas(8) threadgroup half ws[4 * 16 * 36];
  DORY_FP4_M3_PAIR_SELECT(64u);
  dory_nvfp4_m3_shx64_pf32<false>(X, W, S, Y, nullptr, a.rows, n_out, a.k, ldy, g_out, 1u,
                                  w0, 32u * tg.y, 0u, tid, sg, lane, xs, ws);
}

// Fused QKV entrypoints (q+k+v in encodeBlock).
#define DORY_FP4_M3_QKV_SELECT(COL_STEP)                                                       \
  const uint col = (COL_STEP) * tg.x;                                                          \
  const uint b1 = a.nq;                                                                        \
  const uint b2 = b1 + a.nk;                                                                   \
  if (col >= b2 + a.nv) return;                                                                \
  const device uint* W;                                                                        \
  const device uchar* S;                                                                       \
  device bfloat* Y;                                                                            \
  uint n_out, ldy, w0;                                                                         \
  float g_out;                                                                                 \
  if (col < b1)      { W = Wq; S = Sq; Y = Yq; n_out = a.nq; ldy = a.ldyq; g_out = a.gq; w0 = col; }      \
  else if (col < b2) { W = Wk; S = Sk; Y = Yk; n_out = a.nk; ldy = a.ldyk; g_out = a.gk; w0 = col - b1; } \
  else               { W = Wv; S = Sv; Y = Yv; n_out = a.nv; ldy = a.ldyv; g_out = a.gv; w0 = col - b2; }

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_qkv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint* Wq [[buffer(1)]],
    const device uchar* Sq [[buffer(2)]],
    const device uint* Wk [[buffer(3)]],
    const device uchar* Sk [[buffer(4)]],
    const device uint* Wv [[buffer(5)]],
    const device uchar* Sv [[buffer(6)]],
    device bfloat* Yq [[buffer(7)]],
    device bfloat* Yk [[buffer(8)]],
    device bfloat* Yv [[buffer(9)]],
    constant DoryFp4M3QkvArgs& a [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  DORY_FP4_M3_QKV_SELECT(16u);
  dory_nvfp4_m3_u4_tile<false>(X, W, S, Y, nullptr, a.rows, n_out, a.k, ldy, g_out, 1u, w0, 0u, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_qkv_m8(
    const device bfloat* X [[buffer(0)]],
    const device uint* Wq [[buffer(1)]],
    const device uchar* Sq [[buffer(2)]],
    const device uint* Wk [[buffer(3)]],
    const device uchar* Sk [[buffer(4)]],
    const device uint* Wv [[buffer(5)]],
    const device uchar* Sv [[buffer(6)]],
    device bfloat* Yq [[buffer(7)]],
    device bfloat* Yk [[buffer(8)]],
    device bfloat* Yv [[buffer(9)]],
    constant DoryFp4M3QkvArgs& a [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[4 * 8 * 32];
  alignas(8) threadgroup half ws[4 * 16 * 36];
  DORY_FP4_M3_QKV_SELECT(16u);
  dory_nvfp4_m3_halfx<8u, false>(X, W, S, Y, nullptr, a.rows, n_out, a.k, ldy, g_out, 1u,
                                 w0, 0u, 0u, sg, lane, xs, ws);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_qkv_m16(
    const device bfloat* X [[buffer(0)]],
    const device uint* Wq [[buffer(1)]],
    const device uchar* Sq [[buffer(2)]],
    const device uint* Wk [[buffer(3)]],
    const device uchar* Sk [[buffer(4)]],
    const device uint* Wv [[buffer(5)]],
    const device uchar* Sv [[buffer(6)]],
    device bfloat* Yq [[buffer(7)]],
    device bfloat* Yk [[buffer(8)]],
    device bfloat* Yv [[buffer(9)]],
    constant DoryFp4M3QkvArgs& a [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[16 * 32];
  alignas(8) threadgroup half ws[4 * 16 * 36];
  DORY_FP4_M3_QKV_SELECT(64u);
  dory_nvfp4_m3_shx64_m16<false>(X, W, S, Y, nullptr, a.rows, n_out, a.k, ldy, g_out, 1u,
                                 w0, 0u, tid, sg, lane, xs, ws);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_qkv_pf(
    const device bfloat* X [[buffer(0)]],
    const device uint* Wq [[buffer(1)]],
    const device uchar* Sq [[buffer(2)]],
    const device uint* Wk [[buffer(3)]],
    const device uchar* Sk [[buffer(4)]],
    const device uint* Wv [[buffer(5)]],
    const device uchar* Sv [[buffer(6)]],
    device bfloat* Yq [[buffer(7)]],
    device bfloat* Yk [[buffer(8)]],
    device bfloat* Yv [[buffer(9)]],
    constant DoryFp4M3QkvArgs& a [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[32 * 32];
  alignas(8) threadgroup half ws[4 * 16 * 36];
  DORY_FP4_M3_QKV_SELECT(64u);
  dory_nvfp4_m3_shx64_pf32<false>(X, W, S, Y, nullptr, a.rows, n_out, a.k, ldy, g_out, 1u,
                                  w0, 32u * tg.y, 0u, tid, sg, lane, xs, ws);
}

// Coalesced Shared-X 64-col 64-row tile for multi-stream draft (n=4/8: 64/128 rows, 256 thr = 2Mx4N).
template <bool SK_MODE>
inline void dory_nvfp4_m3_shx64_pf64(
    const device bfloat* X,
    const device uint* W32,
    const device uchar* S,
    device bfloat* Y_bf16,
    device float* Y_sk,
    uint rows,
    uint n,
    uint K,
    uint ldy,
    float global,
    uint sk,
    uint w0_tg,
    uint r_base,
    uint split_id,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half* xs,
    threadgroup half* ws) {
  constexpr uint XS = 32u, WS = 32u;
  if (w0_tg >= n || r_base >= rows) return;
  const uint m_sg = sg >> 2u; // 0 (rows 0..31) or 1 (rows 32..63)
  const uint n_sg = sg & 3u;  // 0..3 (16 cols each = 64 cols)
  const uint w0 = w0_tg + n_sg * 16u;
  const uint kb = K >> 4u;
  const uint n_sk = SK_MODE ? max(sk, 1u) : 1u;

  const uint l_row = tid >> 2u;         // 0..63
  const uint l_col8 = (tid & 3u) << 3u; // 0, 8, 16, 24
  const uint w_kg = (tid >> 1u) & 1u;   // 0..1 (16-weight block inside BK=32)
  const uint w_hi = tid & 1u;           // 0..1 (low/high 8 weights in uint)
  const bool x_ok = (r_base + l_row) < rows;
  const bool live_w = (w0_tg + l_row) < n;
  const ulong x_base = ulong(x_ok ? (r_base + l_row) : 0u) * K;
  const ulong rwb = ulong(w0_tg + l_row) * kb;
  threadgroup half* x32 = xs + m_sg * (32u * XS);
  threadgroup half* w16 = ws + n_sg * (16u * WS);

  simdgroup_matrix<float, 8, 8> acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);
  simdgroup_matrix<float, 8, 8> acc20(0.0f), acc21(0.0f), acc30(0.0f), acc31(0.0f);

  for (uint k0 = SK_MODE ? (split_id * 32u) : 0u; k0 < K; k0 += n_sk * 32u) {
    threadgroup half4* xd = reinterpret_cast<threadgroup half4*>(xs + l_row * XS + l_col8);
    if (x_ok) {
      const device bfloat* xp = X + x_base + k0 + l_col8;
      xd[0] = half4(float4(*reinterpret_cast<const device bfloat4*>(xp)));
      xd[1] = half4(float4(*reinterpret_cast<const device bfloat4*>(xp + 4u)));
    } else {
      xd[0] = half4(0.0h);
      xd[1] = half4(0.0h);
    }
    threadgroup half4* wd = reinterpret_cast<threadgroup half4*>(ws + l_row * WS + l_col8);
    if (live_w) {
      const ulong blk = rwb + (k0 >> 4u) + w_kg;
      const uint q = W32[blk * 2u + w_hi];
      const half sc = dory_m3_e4m3_h(S[blk]);
      wd[0] = dory_m3_e2m1_h4(q) * sc;
      wd[1] = dory_m3_e2m1_h4(q >> 16u) * sc;
    } else {
      wd[0] = 0.0h;
      wd[1] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < 4u; ++kk) {
      simdgroup_matrix<half, 8, 8> a0, a1, a2, a3, b0, b1;
      simdgroup_load(a0, x32 + kk * 8u, XS);
      simdgroup_load(a1, x32 + 8u * XS + kk * 8u, XS);
      simdgroup_load(a2, x32 + 16u * XS + kk * 8u, XS);
      simdgroup_load(a3, x32 + 24u * XS + kk * 8u, XS);
      simdgroup_load(b0, w16 + kk * 8u, WS, ulong2(0, 0), true);
      simdgroup_load(b1, w16 + 8u * WS + kk * 8u, WS, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
      simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
      simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
      simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
      simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
      simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
      simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint hx = dory_fp4_hx(lane);
  const uint hy = dory_fp4_hy(lane);
  const ulong sk_base = SK_MODE ? (ulong(split_id) * rows) : 0ul;
  auto store8 = [&](simdgroup_matrix<float, 8, 8> c0, simdgroup_matrix<float, 8, 8> c1, uint roff) {
    if (roff + hy < rows) {
      if (w0 + hx + 1u < n) {
        const ulong dst = (sk_base + roff + hy) * ldy + w0 + hx;
        if (SK_MODE) {
          Y_sk[dst] = c0.thread_elements()[0];
          Y_sk[dst + 1u] = c0.thread_elements()[1];
        } else {
          Y_bf16[dst] = bfloat(c0.thread_elements()[0] * global);
          Y_bf16[dst + 1u] = bfloat(c0.thread_elements()[1] * global);
        }
      }
      if (w0 + 9u + hx < n) {
        const ulong dst = (sk_base + roff + hy) * ldy + w0 + 8u + hx;
        if (SK_MODE) {
          Y_sk[dst] = c1.thread_elements()[0];
          Y_sk[dst + 1u] = c1.thread_elements()[1];
        } else {
          Y_bf16[dst] = bfloat(c1.thread_elements()[0] * global);
          Y_bf16[dst + 1u] = bfloat(c1.thread_elements()[1] * global);
        }
      }
    }
  };
  const uint rb = r_base + m_sg * 32u;
  store8(acc00, acc01, rb);
  store8(acc10, acc11, rb + 8u);
  store8(acc20, acc21, rb + 16u);
  store8(acc30, acc31, rb + 24u);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_nvfp4_m3_pf64(
    const device bfloat* X [[buffer(0)]],
    const device uint* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4M3Args& a [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[64 * 32];
  alignas(8) threadgroup half ws[64 * 32];
  dory_nvfp4_m3_shx64_pf64<false>(X, W, S, Y, nullptr, a.rows, a.n, a.k, a.ldy, a.global, 1u,
                                  64u * tg.x, 64u * tg.y, 0u, tid, sg, lane, xs, ws);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_nvfp4_m3_sk_pf64(
    const device bfloat* X [[buffer(0)]],
    const device uint* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4M3Args& a [[buffer(3)]],
    device float* sums [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[64 * 32];
  alignas(8) threadgroup half ws[64 * 32];
  dory_nvfp4_m3_shx64_pf64<true>(X, W, S, nullptr, sums, a.rows, a.n, a.k, a.ldy, a.global, a.sk,
                                 64u * tg.x, 64u * tg.y, tg.z, tid, sg, lane, xs, ws);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_nvfp4_m3_pair_pf64(
    const device bfloat* X [[buffer(0)]],
    const device uint* W0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    const device uint* W1 [[buffer(3)]],
    const device uchar* S1 [[buffer(4)]],
    device bfloat* Y0 [[buffer(5)]],
    device bfloat* Y1 [[buffer(6)]],
    constant DoryFp4M3PairArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[64 * 32];
  alignas(8) threadgroup half ws[64 * 32];
  DORY_FP4_M3_PAIR_SELECT(64u);
  dory_nvfp4_m3_shx64_pf64<false>(X, W, S, Y, nullptr, a.rows, n_out, a.k, ldy, g_out, 1u,
                                  w0, 64u * tg.y, 0u, tid, sg, lane, xs, ws);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_nvfp4_m3_qkv_pf64(
    const device bfloat* X [[buffer(0)]],
    const device uint* Wq [[buffer(1)]],
    const device uchar* Sq [[buffer(2)]],
    const device uint* Wk [[buffer(3)]],
    const device uchar* Sk [[buffer(4)]],
    const device uint* Wv [[buffer(5)]],
    const device uchar* Sv [[buffer(6)]],
    device bfloat* Yq [[buffer(7)]],
    device bfloat* Yk [[buffer(8)]],
    device bfloat* Yv [[buffer(9)]],
    constant DoryFp4M3QkvArgs& a [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[64 * 32];
  alignas(8) threadgroup half ws[64 * 32];
  DORY_FP4_M3_QKV_SELECT(64u);
  dory_nvfp4_m3_shx64_pf64<false>(X, W, S, Y, nullptr, a.rows, n_out, a.k, ldy, g_out, 1u,
                                  w0, 64u * tg.y, 0u, tid, sg, lane, xs, ws);
}

#undef DORY_FP4_M3_PAIR_SELECT
#undef DORY_FP4_M3_QKV_SELECT
