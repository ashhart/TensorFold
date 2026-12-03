// Mid-batch (17..32 rows) EXL3 NAX tile: 16 KB TG, 3 barriers total (2 passes of 16 rows), 0-ULP to decode.
template <uint BITS>
inline void dory_exl3_m32_tile(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ks,
    ulong ns,
    uint w0,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n) return;
  const uint steps = K / 128u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint k_sg = sg * steps;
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
    sums[ulong(sg) * n + w0 + lane] = v;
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
      sums[ulong(8u + sg) * n + w0 + lane] = v;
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
      sums[ulong(16u + sg) * n + w0 + lane] = v;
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
      sums[ulong(24u + sg) * n + w0 + lane] = v;
    }
  }
}

// Prefill / wide-batch (rows > 32) EXL3 NAX tile: 32 rows per TG sharing one weight decode, 0-ULP to decode.
template <uint BITS>
inline void dory_exl3_pf_tile(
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
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n || r_base >= rows) return;
  const uint steps = K / 128u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint k_sg = sg * steps;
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
    sums[ulong(r_base + sg) * n + w0 + lane] = v;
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
      sums[ulong(r_base + 8u + sg) * n + w0 + lane] = v;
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
      sums[ulong(r_base + 16u + sg) * n + w0 + lane] = v;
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
      sums[ulong(r_base + 24u + sg) * n + w0 + lane] = v;
    }
  }
}

// Split-K4 (4 splits x 4 SGs = 128 threads/TG, grid.z = 4) EXL3 NAX tiles for output projections (o_proj, down_p...
template <uint BITS, uint MAX_M>
inline void dory_exl3_sk4_small_tile(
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
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const bool live0 = hy < rows;
  const device half* x0 = X + ulong(hy) * K + hx + 16u * k_sg;
  left[4] = half(0.0);
  left[5] = half(0.0);
  left[6] = half(0.0);
  left[7] = half(0.0);

  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    x0 += 16u;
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
    op.run(left, right, acc);
  }

  if (live0) {
    const uint base = (sg * MAX_M + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base + uint(e)] = acc[e];
      part[base + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows) {
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * MAX_M + sg) * 32u + lane];
    sums[(ulong(split_id) * rows + sg) * n + w0 + lane] = v;
  }
}

template <uint BITS>
inline void dory_exl3_sk4_m16_tile(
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
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const bool live0 = hy < rows;
  const bool live1 = (hy + 8u) < rows;
  const ulong k8 = ulong(8u) * K;
  const device half* x0 = X + ulong(hy) * K + hx + 16u * k_sg;

  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    const half4 lx1 = live1 ? *(const device half4*)(x0 + k8) : half4(half(0.0));
    x0 += 16u;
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
    op.run(left, right, acc);
  }

  if (live0) {
    const uint base0 = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base0 + uint(e)] = acc[e];
      part[base0 + 16u + uint(e)] = acc[8 + e];
    }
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
      const uint base1 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) {
        part[base1 + uint(e)] = acc[4 + e];
        part[base1 + 16u + uint(e)] = acc[12 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg + 8u < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      sums[(ulong(split_id) * rows + sg + 8u) * n + w0 + lane] = v;
    }
  }
}
