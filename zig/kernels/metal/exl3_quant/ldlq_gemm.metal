// Dual FP32 GEMM, Gram W*W^T, and Metal 4 NAX kernels (concatenated after ldlq_update.metal).

// Double-buffered float4 dual 64x32 FP32 GEMM: C0 = A @ B0, C1 = A @ B1; grid (n / 32, k / 64, 1), TG = 256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_sgemm_nn_pair(
    const device float* a_mat [[buffer(0)]],
    const device float* b0_mat [[buffer(1)]],
    const device float* b1_mat [[buffer(2)]],
    device float* c0_mat [[buffer(3)]],
    device float* c1_mat [[buffer(4)]],
    constant TfExl3qLdlqArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint c_base = tg.x * 32u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.k || c_base >= a.n) return;

  threadgroup float a_tile[2][64 * 20];
  threadgroup float b0_tile[2][16 * 36];
  threadgroup float b1_tile[2][16 * 36];

  const uint sg_r = (sg >> 2) * 32u;
  const uint sg_c = (sg & 3u) * 8u;

  simdgroup_float8x8 acc0[4];
  simdgroup_float8x8 acc1[4];
  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    acc0[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc1[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const uint a_row = tid >> 2;
  const uint a_col = (tid & 3u) << 2;
  const uint b_row = (tid & 127u) >> 3;
  const uint b_col = (tid & 7u) << 2;
  const uint n_steps = a.k >> 4;
  if (n_steps == 0u) return;

  *(threadgroup float4*)(a_tile[0] + a_row * 20u + a_col) =
      *(const device float4*)(a_mat + ulong(r_base + a_row) * ulong(a.k) + ulong(a_col));
  if (tid < 128u) {
    *(threadgroup float4*)(b0_tile[0] + b_row * 36u + b_col) =
        *(const device float4*)(b0_mat + ulong(b_row) * ulong(a.n) + ulong(c_base + b_col));
  } else {
    *(threadgroup float4*)(b1_tile[0] + b_row * 36u + b_col) =
        *(const device float4*)(b1_mat + ulong(b_row) * ulong(a.n) + ulong(c_base + b_col));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < n_steps; ++step) {
    const uint cur = step & 1u;
    const uint nxt = cur ^ 1u;
    if (step + 1u < n_steps) {
      const uint kk_next = (step + 1u) << 4;
      *(threadgroup float4*)(a_tile[nxt] + a_row * 20u + a_col) =
          *(const device float4*)(a_mat + ulong(r_base + a_row) * ulong(a.k) + ulong(kk_next + a_col));
      const ulong bidx = ulong(kk_next + b_row) * ulong(a.n) + ulong(c_base + b_col);
      if (tid < 128u) {
        *(threadgroup float4*)(b0_tile[nxt] + b_row * 36u + b_col) = *(const device float4*)(b0_mat + bidx);
      } else {
        *(threadgroup float4*)(b1_tile[nxt] + b_row * 36u + b_col) = *(const device float4*)(b1_mat + bidx);
      }
    }

    #pragma unroll
    for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
      simdgroup_float8x8 a_f[4];
      simdgroup_float8x8 b0_f;
      simdgroup_float8x8 b1_f;
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) simdgroup_load(a_f[i], a_tile[cur] + (sg_r + i * 8u) * 20u + k0, 20ul);
      simdgroup_load(b0_f, b0_tile[cur] + k0 * 36u + sg_c, 36ul);
      simdgroup_load(b1_f, b1_tile[cur] + k0 * 36u + sg_c, 36ul);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        simdgroup_multiply_accumulate(acc0[i], a_f[i], b0_f, acc0[i]);
        simdgroup_multiply_accumulate(acc1[i], a_f[i], b1_f, acc1[i]);
      }
    }
    if (step + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    const ulong off = ulong(r_base + sg_r + i * 8u) * ulong(a.n) + ulong(c_base + sg_c);
    simdgroup_store(acc0[i], c0_mat + off, ulong(a.n));
    simdgroup_store(acc1[i], c1_mat + off, ulong(a.n));
  }
}

// Dual 64x64 FP32 GEMM: C0=A@B0, C1=A@B1; reads A once per 64 cols; grid (n / 64, k / 64, 1), TG = 256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_sgemm_nn_pair_64x64(
    const device float* a_mat [[buffer(0)]],
    const device float* b0_mat [[buffer(1)]],
    const device float* b1_mat [[buffer(2)]],
    device float* c0_mat [[buffer(3)]],
    device float* c1_mat [[buffer(4)]],
    constant TfExl3qLdlqArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint c_base = tg.x * 64u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.k || c_base >= a.n) return;

  threadgroup float a_tile[2][64 * 20];
  threadgroup float b0_tile[2][16 * 68];
  threadgroup float b1_tile[2][16 * 68];

  const uint sg_r = (sg >> 2) * 32u;
  const uint sg_c = (sg & 3u) * 16u;

  simdgroup_float8x8 acc0[4][2];
  simdgroup_float8x8 acc1[4][2];
  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
      acc0[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      acc1[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const uint a_row = tid >> 2;
  const uint a_col = (tid & 3u) << 2;
  const uint b_row = tid >> 4;
  const uint b_col = (tid & 15u) << 2;
  const uint n_steps = a.k >> 4;
  if (n_steps == 0u) return;

  *(threadgroup float4*)(a_tile[0] + a_row * 20u + a_col) =
      *(const device float4*)(a_mat + ulong(r_base + a_row) * ulong(a.k) + ulong(a_col));
  {
    const ulong bidx = ulong(b_row) * ulong(a.n) + ulong(c_base + b_col);
    *(threadgroup float4*)(b0_tile[0] + b_row * 68u + b_col) = *(const device float4*)(b0_mat + bidx);
    *(threadgroup float4*)(b1_tile[0] + b_row * 68u + b_col) = *(const device float4*)(b1_mat + bidx);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < n_steps; ++step) {
    const uint cur = step & 1u;
    const uint nxt = cur ^ 1u;
    if (step + 1u < n_steps) {
      const uint kk_next = (step + 1u) << 4;
      *(threadgroup float4*)(a_tile[nxt] + a_row * 20u + a_col) =
          *(const device float4*)(a_mat + ulong(r_base + a_row) * ulong(a.k) + ulong(kk_next + a_col));
      const ulong bidx = ulong(kk_next + b_row) * ulong(a.n) + ulong(c_base + b_col);
      *(threadgroup float4*)(b0_tile[nxt] + b_row * 68u + b_col) = *(const device float4*)(b0_mat + bidx);
      *(threadgroup float4*)(b1_tile[nxt] + b_row * 68u + b_col) = *(const device float4*)(b1_mat + bidx);
    }

    #pragma unroll
    for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
      simdgroup_float8x8 a_f[4];
      simdgroup_float8x8 b_f[2];
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) simdgroup_load(a_f[i], a_tile[cur] + (sg_r + i * 8u) * 20u + k0, 20ul);
      #pragma unroll
      for (uint j = 0u; j < 2u; ++j) simdgroup_load(b_f[j], b0_tile[cur] + k0 * 68u + sg_c + j * 8u, 68ul);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc0[i][j], a_f[i], b_f[j], acc0[i][j]);
      }
      #pragma unroll
      for (uint j = 0u; j < 2u; ++j) simdgroup_load(b_f[j], b1_tile[cur] + k0 * 68u + sg_c + j * 8u, 68ul);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc1[i][j], a_f[i], b_f[j], acc1[i][j]);
      }
    }
    if (step + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
      const ulong off = ulong(r_base + sg_r + i * 8u) * ulong(a.n) + ulong(c_base + sg_c + j * 8u);
      simdgroup_store(acc0[i][j], c0_mat + off, ulong(a.n));
      simdgroup_store(acc1[i][j], c1_mat + off, ulong(a.n));
    }
  }
}

// Symmetric [K,K] Gram G = W_hat@W_hat^T (K,N mult 128); upper triangle mirrored to lower; grid (k/64,k/64), TG=256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_gram_wwt(
    const device float* w_mat [[buffer(0)]],
    device float* g_mat [[buffer(1)]],
    constant TfExl3qLdlqArgs& a [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  if (tg.x < tg.y) return;
  const uint c_base = tg.x * 64u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.k || c_base >= a.k) return;

  threadgroup float a_tile[2][64 * 20];
  threadgroup float b_tile[2][64 * 20];

  const uint sg_r = (sg >> 2) * 32u;
  const uint sg_c = (sg & 3u) * 16u;

  simdgroup_float8x8 acc[4][2];
  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const uint row = tid >> 2;
  const uint col = (tid & 3u) << 2;
  const uint n_steps = a.n >> 4;
  if (n_steps == 0u) return;

  *(threadgroup float4*)(a_tile[0] + row * 20u + col) =
      *(const device float4*)(w_mat + ulong(r_base + row) * ulong(a.n) + ulong(col));
  *(threadgroup float4*)(b_tile[0] + row * 20u + col) =
      *(const device float4*)(w_mat + ulong(c_base + row) * ulong(a.n) + ulong(col));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < n_steps; ++step) {
    const uint cur = step & 1u;
    const uint nxt = cur ^ 1u;
    if (step + 1u < n_steps) {
      const uint kk_next = (step + 1u) << 4;
      *(threadgroup float4*)(a_tile[nxt] + row * 20u + col) =
          *(const device float4*)(w_mat + ulong(r_base + row) * ulong(a.n) + ulong(kk_next + col));
      *(threadgroup float4*)(b_tile[nxt] + row * 20u + col) =
          *(const device float4*)(w_mat + ulong(c_base + row) * ulong(a.n) + ulong(kk_next + col));
    }

    #pragma unroll
    for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
      simdgroup_float8x8 a_f[4];
      simdgroup_float8x8 b_f[2];
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) simdgroup_load(a_f[i], a_tile[cur] + (sg_r + i * 8u) * 20u + k0, 20ul);
      #pragma unroll
      for (uint j = 0u; j < 2u; ++j) simdgroup_load(b_f[j], b_tile[cur] + (sg_c + j * 8u) * 20u + k0, 20ul, ulong2(0, 0), true);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc[i][j], a_f[i], b_f[j], acc[i][j]);
      }
    }
    if (step + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
      const uint rr = r_base + sg_r + i * 8u;
      const uint cc = c_base + sg_c + j * 8u;
      simdgroup_store(acc[i][j], g_mat + ulong(rr) * ulong(a.k) + ulong(cc), ulong(a.k));
      if (tg.x > tg.y) {
        simdgroup_store(acc[i][j], g_mat + ulong(cc) * ulong(a.k) + ulong(rr), ulong(a.k), ulong2(0, 0), true);
      }
    }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// Metal 4 NAX 64x64 rank-128 LDLQ update (8 SGs): T[0..bk] += U[:,bk..bk+128]@(W_orig-W_hat); grid (n/64,bk/64).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_ldlq_update_128_nax(
    device float* t_mat [[buffer(0)]],
    const device float* u_mat [[buffer(1)]],
    const device float* w_orig [[buffer(2)]],
    const device float* w_hat [[buffer(3)]],
    constant TfExl3qLdlqArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const uint c_base = tg.x * 64u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.block_k || c_base >= a.n) return;

  constexpr int BK = 64;
  threadgroup float d_tile[BK * 64];
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tU(
      const_cast<device float*>(u_mat), dextents<int32_t, 2>(int(a.k), int(a.k)));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tT(
      t_mat, dextents<int32_t, 2>(int(a.n), int(a.k)));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tD(
      d_tile, dextents<int32_t, 2>(64, BK));

  constexpr auto desc = matmul2d_descriptor(
      64, 64, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto sU0 = tU.slice<BK, 64>(int(a.block_k), int(r_base));
  auto sT = tT.slice<64, 64>(int(c_base), int(r_base));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sU0), decltype(tD), float>();
  acc.load(sT);

  const uint d_row0 = tid >> 4;
  const uint d_col = (tid & 15u) << 2;
  for (uint kk = 0u; kk < 128u; kk += uint(BK)) {
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint dr = d_row0 + s * 16u;
      const ulong w_idx = ulong(a.block_k + kk + dr) * ulong(a.n) + ulong(c_base + d_col);
      const ulong h_idx = ulong(a.hat_row + kk + dr) * ulong(a.n) + ulong(c_base + d_col);
      *(threadgroup float4*)(d_tile + dr * 64u + d_col) =
          *(const device float4*)(w_orig + w_idx) - *(const device float4*)(w_hat + h_idx);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sU = tU.slice<BK, 64>(int(a.block_k + kk), int(r_base));
    op.run(sU, tD, acc);
    if (kk == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  acc.store(sT);
}

// Metal 4 NAX 64x64 dual GEMM: C0=A@B0, C1=C0+A@(B1-B0) to avoid cancellation; grid (n/64, k/64, 1), TG=256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_sgemm_nn_pair_nax(
    const device float* a_mat [[buffer(0)]],
    const device float* b0_mat [[buffer(1)]],
    const device float* b1_mat [[buffer(2)]],
    device float* c0_mat [[buffer(3)]],
    device float* c1_mat [[buffer(4)]],
    constant TfExl3qLdlqArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const uint c_base = tg.x * 64u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.k || c_base >= a.n) return;

  constexpr int BK = 32;
  threadgroup float a_tile[64 * BK];
  threadgroup float db_tile[BK * 64];
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tA(
      a_tile, dextents<int32_t, 2>(BK, 64));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tDB(
      db_tile, dextents<int32_t, 2>(64, BK));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tB0(
      const_cast<device float*>(b0_mat), dextents<int32_t, 2>(int(a.n), int(a.k)));

  constexpr auto desc = matmul2d_descriptor(
      64, 64, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto sB0_0 = tB0.slice<64, BK>(int(c_base), 0);
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(sB0_0), float>();
  auto accd = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tDB), float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc0.get_capacity(); ++i) {
    if (acc0.is_valid_element(i)) {
      acc0[i] = 0.0f;
      accd[i] = 0.0f;
    }
  }

  const uint ar0 = tid >> 3;
  const uint ac = (tid & 7u) << 2;
  const uint br0 = tid >> 4;
  const uint bc = (tid & 15u) << 2;

  for (uint kk = 0u; kk < a.k; kk += uint(BK)) {
    *(threadgroup float4*)(a_tile + ar0 * uint(BK) + ac) =
        *(const device float4*)(a_mat + ulong(r_base + ar0) * ulong(a.k) + ulong(kk + ac));
    *(threadgroup float4*)(a_tile + (ar0 + 32u) * uint(BK) + ac) =
        *(const device float4*)(a_mat + ulong(r_base + ar0 + 32u) * ulong(a.k) + ulong(kk + ac));
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s) {
      const uint br = br0 + s * 16u;
      const ulong bidx = ulong(kk + br) * ulong(a.n) + ulong(c_base + bc);
      *(threadgroup float4*)(db_tile + br * 64u + bc) =
          *(const device float4*)(b1_mat + bidx) - *(const device float4*)(b0_mat + bidx);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sB0 = tB0.slice<64, BK>(int(c_base), int(kk));
    op.run(tA, sB0, acc0);
    op.run(tA, tDB, accd);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC0(
      c0_mat, dextents<int32_t, 2>(int(a.n), int(a.k)));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC1(
      c1_mat, dextents<int32_t, 2>(int(a.n), int(a.k)));
  auto sC0 = tC0.slice<64, 64>(int(c_base), int(r_base));
  auto sC1 = tC1.slice<64, 64>(int(c_base), int(r_base));
  acc0.store(sC0);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc0.get_capacity(); ++i) {
    if (acc0.is_valid_element(i)) accd[i] += acc0[i];
  }
  accd.store(sC1);
}

// Metal 4 NAX symmetric [K,K] Gram G=W_hat@W_hat^T (FP32, 0 B TG SRAM); mirrors upper to lower; grid (k/64,k/64).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_gram_wwt_nax(
    const device float* w_mat [[buffer(0)]],
    device float* g_mat [[buffer(1)]],
    constant TfExl3qLdlqArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  if (tg.x < tg.y) return;
  const uint c_base = tg.x * 64u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.k || c_base >= a.k) return;

  tensor<device float, dextents<int32_t, 2>, tensor_inline> tW(
      const_cast<device float*>(w_mat), dextents<int32_t, 2>(int(a.n), int(a.k)));
  constexpr auto desc = matmul2d_descriptor(
      64, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto sA = tW.slice(0, int(r_base));
  auto sB = tW.slice(0, int(c_base));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
  op.run(sA, sB, acc);

  tensor<device float, dextents<int32_t, 2>, tensor_inline> tG(
      g_mat, dextents<int32_t, 2>(int(a.k), int(a.k)));
  auto sG = tG.slice<64, 64>(int(c_base), int(r_base));
  acc.store(sG);
  if (tg.x > tg.y) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        g_mat[ulong(c_base + uint(idx[0])) * ulong(a.k) + ulong(r_base + uint(idx[1]))] = acc[i];
      }
    }
  }
}

#endif
