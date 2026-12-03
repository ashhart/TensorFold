template <uint BITS>
inline void dory_exl3_sk4_m32_tile(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ks,
    ulong ns,
    uint w0,
    uint split_id,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n) return;
  const uint steps = K / 512u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint k_sg = (split_id * 8u + sg) * steps;
  const device uchar* r0 = trellis + ulong(k_sg) * ks + ulong(w0 / 16u) * ns;
  DoryExl3Dec<BITS> dec;
  dec.init(hy, lane);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) {
    acc0[e] = 0.0f;
    acc1[e] = 0.0f;
  }

  const bool live0 = hy < rows;
  const bool live1 = (hy + 8u) < rows;
  const bool live2 = (16u + hy) < rows;
  const bool live3 = (24u + hy) < rows;
  const ulong k8 = ulong(8u) * K;
  const device half* x0 = X + ulong(hy) * K + hx + 16u * k_sg;

  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    const half4 lx1 = live1 ? *(const device half4*)(x0 + k8) : half4(half(0.0));
    const device uint* t0 = reinterpret_cast<const device uint*>(r0);
    const device uint* t1 = reinterpret_cast<const device uint*>(r0 + ns);
    r0 += ks;
    half w[16];
    dec.decode(t0, t1, w);
    TF_UNROLL
    for (short e = 0; e < 16; ++e) right[e] = w[e];
    left[0] = lx0[0];
    left[1] = lx0[1];
    left[2] = lx0[2];
    left[3] = lx0[3];
    left[4] = lx1[0];
    left[5] = lx1[1];
    left[6] = lx1[2];
    left[7] = lx1[3];
    op.run(left, right, acc0);
    const half4 lx2 = live2 ? *(const device half4*)(x0 + 2u * k8) : half4(half(0.0));
    const half4 lx3 = live3 ? *(const device half4*)(x0 + 3u * k8) : half4(half(0.0));
    x0 += 16u;
    left[0] = lx2[0];
    left[1] = lx2[1];
    left[2] = lx2[2];
    left[3] = lx2[3];
    left[4] = lx3[0];
    left[5] = lx3[1];
    left[6] = lx3[2];
    left[7] = lx3[3];
    op.run(left, right, acc1);
  }

  if (live0) {
    const uint b0 = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) { part[b0 + uint(e)] = acc0[e]; part[b0 + 16u + uint(e)] = acc0[8 + e]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows) {
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
    sums[(ulong(split_id) * rows + sg) * n + w0 + lane] = v;
  }
  if (rows > 8u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live1) {
      const uint b1 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) { part[b1 + uint(e)] = acc0[4 + e]; part[b1 + 16u + uint(e)] = acc0[12 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (8u + sg < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      sums[(ulong(split_id) * rows + 8u + sg) * n + w0 + lane] = v;
    }
  }
  if (rows > 16u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live2) {
      const uint b2 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) { part[b2 + uint(e)] = acc1[e]; part[b2 + 16u + uint(e)] = acc1[8 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (16u + sg < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      sums[(ulong(split_id) * rows + 16u + sg) * n + w0 + lane] = v;
    }
  }
  if (rows > 24u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live3) {
      const uint b3 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) { part[b3 + uint(e)] = acc1[4 + e]; part[b3 + 16u + uint(e)] = acc1[12 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (24u + sg < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      sums[(ulong(split_id) * rows + 24u + sg) * n + w0 + lane] = v;
    }
  }
}

template <uint BITS>
inline void dory_exl3_sk4_pf_tile(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ks,
    ulong ns,
    uint w0,
    uint r_base,
    uint split_id,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n || r_base >= rows) return;
  const uint steps = K / 512u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint k_sg = (split_id * 8u + sg) * steps;
  const device uchar* r0 = trellis + ulong(k_sg) * ks + ulong(w0 / 16u) * ns;
  DoryExl3Dec<BITS> dec;
  dec.init(hy, lane);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) {
    acc0[e] = 0.0f;
    acc1[e] = 0.0f;
  }

  const bool live0 = (r_base + hy) < rows;
  const bool live1 = (r_base + hy + 8u) < rows;
  const bool live2 = (r_base + 16u + hy) < rows;
  const bool live3 = (r_base + 16u + hy + 8u) < rows;
  const ulong k8 = ulong(8u) * K;
  const device half* x0 = X + ulong(r_base + hy) * K + hx + 16u * k_sg;

  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    const half4 lx1 = live1 ? *(const device half4*)(x0 + k8) : half4(half(0.0));
    const device uint* t0 = reinterpret_cast<const device uint*>(r0);
    const device uint* t1 = reinterpret_cast<const device uint*>(r0 + ns);
    r0 += ks;
    half w[16];
    dec.decode(t0, t1, w);
    TF_UNROLL
    for (short e = 0; e < 16; ++e) right[e] = w[e];
    left[0] = lx0[0];
    left[1] = lx0[1];
    left[2] = lx0[2];
    left[3] = lx0[3];
    left[4] = lx1[0];
    left[5] = lx1[1];
    left[6] = lx1[2];
    left[7] = lx1[3];
    op.run(left, right, acc0);
    const half4 lx2 = live2 ? *(const device half4*)(x0 + 2u * k8) : half4(half(0.0));
    const half4 lx3 = live3 ? *(const device half4*)(x0 + 3u * k8) : half4(half(0.0));
    x0 += 16u;
    left[0] = lx2[0];
    left[1] = lx2[1];
    left[2] = lx2[2];
    left[3] = lx2[3];
    left[4] = lx3[0];
    left[5] = lx3[1];
    left[6] = lx3[2];
    left[7] = lx3[3];
    op.run(left, right, acc1);
  }

  if (live0) {
    const uint b0 = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) { part[b0 + uint(e)] = acc0[e]; part[b0 + 16u + uint(e)] = acc0[8 + e]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (r_base + sg < rows) {
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
    sums[(ulong(split_id) * rows + r_base + sg) * n + w0 + lane] = v;
  }
  if (r_base + 8u < rows) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live1) {
      const uint b1 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) { part[b1 + uint(e)] = acc0[4 + e]; part[b1 + 16u + uint(e)] = acc0[12 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r_base + 8u + sg < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      sums[(ulong(split_id) * rows + r_base + 8u + sg) * n + w0 + lane] = v;
    }
  }
  if (r_base + 16u < rows) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live2) {
      const uint b2 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) { part[b2 + uint(e)] = acc1[e]; part[b2 + 16u + uint(e)] = acc1[8 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r_base + 16u + sg < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      sums[(ulong(split_id) * rows + r_base + 16u + sg) * n + w0 + lane] = v;
    }
  }
  if (r_base + 24u < rows) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live3) {
      const uint b3 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) { part[b3 + uint(e)] = acc1[4 + e]; part[b3 + 16u + uint(e)] = acc1[12 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r_base + 24u + sg < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      sums[(ulong(split_id) * rows + r_base + 24u + sg) * n + w0 + lane] = v;
    }
  }
}

// Dequantize one EXL3 trellis matrix [K/16, N/16] once into row-major FP16 W [N, K] (SLC-resident for prefill).
template <uint BITS>
inline void dory_exl3_deq_f16_tile(
    const device uchar* trellis,
    device half* W,
    uint n,
    uint K,
    ulong ks,
    ulong ns,
    uint w0,
    uint kt,
    uint lane) {
  if (w0 >= n) return;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const device uchar* r0 = trellis + ulong(kt) * ks + ulong(w0 / 16u) * ns;
  const device uchar* r1 = r0 + ns;
  DoryExl3Dec<BITS> dec;
  dec.init(hy, lane);
  half w[16];
  dec.decode(reinterpret_cast<const device uint*>(r0), reinterpret_cast<const device uint*>(r1), w);
  const uint k0 = kt * 16u + hx;
  *reinterpret_cast<device half4*>(W + ulong(w0 + hy) * K + k0) = half4(w[0], w[1], w[2], w[3]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 8u + hy) * K + k0) = half4(w[4], w[5], w[6], w[7]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 16u + hy) * K + k0) = half4(w[8], w[9], w[10], w[11]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 24u + hy) * K + k0) = half4(w[12], w[13], w[14], w[15]);
}

struct DoryFp16GemmArgs {
  uint rows, n, k, swz;
  uint tn, tm, pad0, pad1;
};

// Pure FP16xFP16->FP32 64x128x256 swizzled NAX GEMM , 8 SGs (2x4), 0 B TG mem.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_fp16_gemm_f32(
    const device half* X [[buffer(0)]],
    const device half* W [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant DoryFp16GemmArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint ty = (tg.y << a.swz) + (tg.x & ((1u << a.swz) - 1u));
  const uint tx = tg.x >> a.swz;
  if (tx >= a.tn || ty >= a.tm) return;

  const uint row0 = ty * 64u + (sg >> 2u) * 32u;
  const uint col0 = tx * 128u + (sg & 3u) * 32u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const bool full_m = (row0 + 32u <= a.rows);
  const bool live_sg = (row0 < a.rows);

  tfp::frag<float> acc[2][2];
  TF_UNROLL
  for (short i = 0; i < 2; ++i) {
    TF_UNROLL
    for (short j = 0; j < 2; ++j) acc[i][j] = tfp::frag<float>(0.0f);
  }

  const uint rem = (row0 + hy < a.rows) ? (a.rows - (row0 + hy)) : 0u;
  const ulong s8 = ulong(8u) * a.k;
  const device half* xb = live_sg ? (X + ulong(row0 + hy) * a.k + hx) : X;
  const device half* wb = W + ulong(col0 + hy) * a.k + hx;

#pragma clang loop unroll(disable)
  for (uint kb = 0u; kb < a.k; kb += 256u) {
    threadgroup_barrier(mem_flags::mem_none);
    if (full_m) {
#pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < 256u; kk += 32u) {
        tfp::frag<half> fa[2][2], fb[2][2];
        TF_UNROLL
        for (short k = 0; k < 2; ++k) {
          const uint ko = kb + kk + uint(k) * 16u;
          const device half* xp = xb + ko;
          fa[0][k] = tfp::frag<half>(*reinterpret_cast<const device half4*>(xp),
                                     *reinterpret_cast<const device half4*>(xp + s8));
          fa[1][k] = tfp::frag<half>(*reinterpret_cast<const device half4*>(xp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(xp + 3u * s8));
          const device half* wp = wb + ko;
          fb[k][0] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp),
                                     *reinterpret_cast<const device half4*>(wp + s8));
          fb[k][1] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(wp + 3u * s8));
        }
        TF_UNROLL
        for (short m = 0; m < 2; ++m) {
          TF_UNROLL
          for (short k = 0; k < 2; ++k) {
            tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa[m][k], fb[k][0], fb[k][1]);
          }
        }
      }
    } else if (live_sg) {
#pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < 256u; kk += 32u) {
        tfp::frag<half> fa[2][2], fb[2][2];
        TF_UNROLL
        for (short k = 0; k < 2; ++k) {
          const uint ko = kb + kk + uint(k) * 16u;
          const device half* xp = xb + ko;
          fa[0][k] = tfp::frag<half>(
              (rem > 0u) ? *reinterpret_cast<const device half4*>(xp) : half4(half(0.0)),
              (rem > 8u) ? *reinterpret_cast<const device half4*>(xp + s8) : half4(half(0.0)));
          fa[1][k] = tfp::frag<half>(
              (rem > 16u) ? *reinterpret_cast<const device half4*>(xp + 2u * s8) : half4(half(0.0)),
              (rem > 24u) ? *reinterpret_cast<const device half4*>(xp + 3u * s8) : half4(half(0.0)));
          const device half* wp = wb + ko;
          fb[k][0] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp),
                                     *reinterpret_cast<const device half4*>(wp + s8));
          fb[k][1] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(wp + 3u * s8));
        }
        TF_UNROLL
        for (short m = 0; m < 2; ++m) {
          TF_UNROLL
          for (short k = 0; k < 2; ++k) {
            tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa[m][k], fb[k][0], fb[k][1]);
          }
        }
      }
    }
  }

  if (!live_sg) return;
  if (full_m) {
    TF_UNROLL
    for (short i = 0; i < 2; ++i) {
      TF_UNROLL
      for (short j = 0; j < 2; ++j) {
        tfp::frag_put(acc[i][j], sums + ulong(row0) * a.n + col0, int(a.n), 16 * i, 16 * j, home);
      }
    }
  } else {
    const int rows_rem = int(a.rows - row0);
    TF_UNROLL
    for (short i = 0; i < 2; ++i) {
      TF_UNROLL
      for (short j = 0; j < 2; ++j) {
        tfp::frag_put_in(acc[i][j], sums + ulong(row0) * a.n + col0, int(a.n), 16 * i, 16 * j, home, rows_rem, 32);
      }
    }
  }
}

#define DORY_EXL3_GU_SELECT()                                                                \
  const uint col = 32u * tg.x;                                                               \
  if (col >= a.ng + a.nu) return;                                                            \
  const bool is_g = col < a.ng;                                                              \
  const device uchar* tr = is_g ? tr_g : tr_u;                                               \
  device float* dst = is_g ? sums_g : sums_u;                                                \
  const uint n_out = is_g ? a.ng : a.nu;                                                     \
  const ulong ks_out = is_g ? a.ksg : a.ksu;                                                 \
  const uint w0 = is_g ? col : (col - a.ng)

#define DORY_EXL3_QKVG_SELECT()                                                              \
  const uint col = 32u * tg.x;                                                               \
  const uint b1 = a.nq;                                                                      \
  const uint b2 = b1 + a.nk;                                                                 \
  const uint b3 = b2 + a.nv;                                                                 \
  if (col >= b3 + a.ng) return;                                                              \
  const device uchar* tr;                                                                    \
  device float* dst;                                                                         \
  uint n_out, w0;                                                                            \
  ulong ks_out;                                                                              \
  if (col < b1)      { tr = tr_q; dst = sq;   n_out = a.nq; ks_out = a.ksq; w0 = col; }      \
  else if (col < b2) { tr = tr_k; dst = sk;   n_out = a.nk; ks_out = a.ksk; w0 = col - b1; } \
  else if (col < b3) { tr = tr_v; dst = sv;   n_out = a.nv; ks_out = a.ksv; w0 = col - b2; } \
  else               { tr = tr_g; dst = sg_s; n_out = a.ng; ks_out = a.ksg; w0 = col - b3; }

#define DORY_EXL3_SINGLE_SMALL(BITS, NAME, MAX_M, NP)                                        \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant DoryExl3Args& a [[buffer(3)]],                                                \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[NP];                                                              \
    dory_exl3_small_tile<BITS, MAX_M>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,        \
                                      32u * tg.x, sg, lane, part);                           \
  }

#define DORY_EXL3_GU_SMALL(BITS, NAME, MAX_M, NP)                                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_g [[buffer(1)]],                                                \
      const device uchar* tr_u [[buffer(2)]],                                                \
      device float* sums_g [[buffer(3)]],                                                    \
      device float* sums_u [[buffer(4)]],                                                    \
      constant DoryExl3GuArgs& a [[buffer(5)]],                                              \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[NP];                                                              \
    DORY_EXL3_GU_SELECT();                                                                   \
    dory_exl3_small_tile<BITS, MAX_M>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0,      \
                                      sg, lane, part);                                       \
  }

#define DORY_EXL3_QKVG_SMALL(BITS, NAME, MAX_M, NP)                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_q [[buffer(1)]],                                                \
      const device uchar* tr_k [[buffer(2)]],                                                \
      const device uchar* tr_v [[buffer(3)]],                                                \
      const device uchar* tr_g [[buffer(4)]],                                                \
      device float* sq [[buffer(5)]],                                                        \
      device float* sk [[buffer(6)]],                                                        \
      device float* sv [[buffer(7)]],                                                        \
      device float* sg_s [[buffer(8)]],                                                      \
      constant DoryExl3QkvgArgs& a [[buffer(9)]],                                            \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[NP];                                                              \
    DORY_EXL3_QKVG_SELECT();                                                                 \
    dory_exl3_small_tile<BITS, MAX_M>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0,      \
                                      sg, lane, part);                                       \
  }

#define DORY_EXL3_SK4_SMALL(BITS, NAME, MAX_M, NP)                                           \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant DoryExl3Args& a [[buffer(3)]],                                                \
      uint3 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[NP];                                                              \
    dory_exl3_sk4_small_tile<BITS, MAX_M>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,    \
                                          32u * tg.x, tg.z, sg, lane, part);                 \
  }
