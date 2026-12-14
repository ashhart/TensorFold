// Dory 1.0 dense EXL3-K3/K4/K5 (mcg) Metal 4 NAX kernels: 1..32 decode/verify rows, 32-row prefill, split-K4, fu...
#pragma METAL fp contract(off)

using namespace metal;

struct DoryExl3RotInArgs {
  uint rows, k;
};

struct DoryExl3Args {
  uint rows, n, k, pad;
  ulong ks, ns;
};

struct DoryExl3QkvgArgs {
  uint rows, k, nq, nk, nv, ng;
  ulong ksq, ksk, ksv, ksg, ns;
};

struct DoryExl3GuArgs {
  uint rows, k, ng, nu;
  ulong ksg, ksu, ns;
};

struct DoryExl3RotOutArgs {
  uint rows, n0, n1, n2, n3;
};

// Exact inline mcg codebook (codebook == 1): half2 addition matches FP32-rounded sum on all 65536 states.
inline half dory_exl3_mcg(uint state) {
  uint x = state * 0xCBAC1FEDu;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}

// 128-point normalized Sylvester FWHT butterfly matching core/exl3_projection.metal bit-for-bit.
inline void dory_exl3_fwht128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b;
  v[1] = a - b;
  v[2] = c + d;
  v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g;
  v[1] = f + h;
  v[2] = e - g;
  v[3] = f - h;
}

// Rotate BF16 input rows with FP16 suh into FP16 rotated buffer; matches tf_exl3_rotate_in bit-for-bit.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dory_exl3_rot_in(
    const device ushort* x [[buffer(0)]],
    const device half* suh [[buffer(1)]],
    device half* rotated [[buffer(2)]],
    constant DoryExl3RotInArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= a.rows || base >= a.k) return;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = as_type<float>(uint(x[ulong(row) * a.k + k]) << 16) * float(suh[k]);
  }
  dory_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    rotated[ulong(row) * a.k + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

inline void dory_exl3_rot_out_chunk(const device float* sums,
                                    const device half* svh,
                                    device bfloat* y,
                                    uint row,
                                    uint n_dim,
                                    uint base,
                                    uint lane) {
  float v[4];
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[ulong(row) * n_dim + base + lane + 32u * j];
  dory_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    y[ulong(row) * n_dim + col] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dory_exl3_rot_out(
    const device float* sums [[buffer(0)]],
    const device half* svh [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant DoryExl3RotOutArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows || base >= a.n0) return;
  dory_exl3_rot_out_chunk(sums, svh, y, row, a.n0, base, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dory_exl3_rot_out_gu(
    const device float* sg_s [[buffer(0)]],
    const device float* su_s [[buffer(1)]],
    const device half* svh_g [[buffer(2)]],
    const device half* svh_u [[buffer(3)]],
    device bfloat* yg [[buffer(4)]],
    device bfloat* yu [[buffer(5)]],
    constant DoryExl3RotOutArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, col = tg.x * 128u;
  if (row >= a.rows || col >= a.n0 + a.n1) return;
  if (col < a.n0) {
    dory_exl3_rot_out_chunk(sg_s, svh_g, yg, row, a.n0, col, lane);
  } else {
    dory_exl3_rot_out_chunk(su_s, svh_u, yu, row, a.n1, col - a.n0, lane);
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dory_exl3_rot_out_qkvg(
    const device float* sq [[buffer(0)]],
    const device float* sk [[buffer(1)]],
    const device float* sv [[buffer(2)]],
    const device float* sg_s [[buffer(3)]],
    const device half* svh_q [[buffer(4)]],
    const device half* svh_k [[buffer(5)]],
    const device half* svh_v [[buffer(6)]],
    const device half* svh_g [[buffer(7)]],
    device bfloat* yq [[buffer(8)]],
    device bfloat* yk [[buffer(9)]],
    device bfloat* yv [[buffer(10)]],
    device bfloat* yg [[buffer(11)]],
    constant DoryExl3RotOutArgs& a [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, col = tg.x * 128u;
  const uint b1 = a.n0, b2 = b1 + a.n1, b3 = b2 + a.n2;
  if (row >= a.rows || col >= b3 + a.n3) return;
  if (col < b1) {
    dory_exl3_rot_out_chunk(sq, svh_q, yq, row, a.n0, col, lane);
  } else if (col < b2) {
    dory_exl3_rot_out_chunk(sk, svh_k, yk, row, a.n1, col - b1, lane);
  } else if (col < b3) {
    dory_exl3_rot_out_chunk(sv, svh_v, yv, row, a.n2, col - b2, lane);
  } else {
    dory_exl3_rot_out_chunk(sg_s, svh_g, yg, row, a.n3, col - b3, lane);
  }
}

// Compile-time constant-shift EXL3 right-fragment decoder for K=3 (halves=6), K=4 (halves=8), K=5 (halves=10).
template <uint BITS>
struct DoryExl3Dec;

template <>
struct DoryExl3Dec<3u> {
  uint s, s1, s2, sl;

  inline void init(uint hy, uint lane) {
    const uint L0 = 4u * hy + 2u * (lane & 1u);
    const uint b = (lane >> 3u) & 1u;
    const uint start0 = (24u * L0 + 6u * b + 755u) % 768u;
    s = start0 >> 5u;
    sl = start0 & 31u;
    s1 = (s + 1u) % 24u;
    s2 = (s + 2u) % 24u;
  }

  inline void decode(const device uint* t0, const device uint* t1, thread half (&w)[16]) const {
    const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
    const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
    const ulong p6 = (((ulong(a0) << 32) | ulong(a1)) << sl) | ((ulong(a2) << sl) >> 32);
    const ulong q6 = (((ulong(c0) << 32) | ulong(c1)) << sl) | ((ulong(c2) << sl) >> 32);
    w[0]  = dory_exl3_mcg(uint(ushort(p6 >> 48u)));
    w[8]  = dory_exl3_mcg(uint(ushort(q6 >> 48u)));
    w[1]  = dory_exl3_mcg(uint(ushort(p6 >> 45u)));
    w[9]  = dory_exl3_mcg(uint(ushort(q6 >> 45u)));
    w[2]  = dory_exl3_mcg(uint(ushort(p6 >> 24u)));
    w[10] = dory_exl3_mcg(uint(ushort(q6 >> 24u)));
    w[3]  = dory_exl3_mcg(uint(ushort(p6 >> 21u)));
    w[11] = dory_exl3_mcg(uint(ushort(q6 >> 21u)));
    w[4]  = dory_exl3_mcg(uint(ushort(p6 >> 36u)));
    w[12] = dory_exl3_mcg(uint(ushort(q6 >> 36u)));
    w[5]  = dory_exl3_mcg(uint(ushort(p6 >> 33u)));
    w[13] = dory_exl3_mcg(uint(ushort(q6 >> 33u)));
    w[6]  = dory_exl3_mcg(uint(ushort(p6 >> 12u)));
    w[14] = dory_exl3_mcg(uint(ushort(q6 >> 12u)));
    w[7]  = dory_exl3_mcg(uint(ushort(p6 >> 9u)));
    w[15] = dory_exl3_mcg(uint(ushort(q6 >> 9u)));
  }
};

template <>
struct DoryExl3Dec<4u> {
  uint s, s1, s2, sl;

  inline void init(uint hy, uint lane) {
    s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
    s1 = (s + 1u) & 31u;
    s2 = (s + 2u) & 31u;
    sl = lane & 8u;
  }

  inline void decode(const device uint* t0, const device uint* t1, thread half (&w)[16]) const {
    const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
    const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
    const uint hi0 = sl ? ((a0 << 16u) | (a1 >> 16u)) : ((a0 << 8u) | (a1 >> 24u));
    const uint lo0 = sl ? a1 : ((a0 << 24u) | (a1 >> 8u));
    const uint hi1 = sl ? ((a1 << 16u) | (a2 >> 16u)) : ((a1 << 8u) | (a2 >> 24u));
    const uint lo1 = sl ? a2 : ((a1 << 24u) | (a2 >> 8u));
    const uint qh0 = sl ? ((c0 << 16u) | (c1 >> 16u)) : ((c0 << 8u) | (c1 >> 24u));
    const uint ql0 = sl ? c1 : ((c0 << 24u) | (c1 >> 8u));
    const uint qh1 = sl ? ((c1 << 16u) | (c2 >> 16u)) : ((c1 << 8u) | (c2 >> 24u));
    const uint ql1 = sl ? c2 : ((c1 << 24u) | (c2 >> 8u));
    w[0]  = dory_exl3_mcg(uint(ushort(hi0 >> 4u)));
    w[8]  = dory_exl3_mcg(uint(ushort(qh0 >> 4u)));
    w[1]  = dory_exl3_mcg(uint(ushort(hi0)));
    w[9]  = dory_exl3_mcg(uint(ushort(qh0)));
    w[2]  = dory_exl3_mcg(uint(ushort(hi1 >> 4u)));
    w[10] = dory_exl3_mcg(uint(ushort(qh1 >> 4u)));
    w[3]  = dory_exl3_mcg(uint(ushort(hi1)));
    w[11] = dory_exl3_mcg(uint(ushort(qh1)));
    w[4]  = dory_exl3_mcg(uint(ushort(lo0 >> 4u)));
    w[12] = dory_exl3_mcg(uint(ushort(ql0 >> 4u)));
    w[5]  = dory_exl3_mcg(uint(ushort(lo0)));
    w[13] = dory_exl3_mcg(uint(ushort(ql0)));
    w[6]  = dory_exl3_mcg(uint(ushort(lo1 >> 4u)));
    w[14] = dory_exl3_mcg(uint(ushort(ql1 >> 4u)));
    w[7]  = dory_exl3_mcg(uint(ushort(lo1)));
    w[15] = dory_exl3_mcg(uint(ushort(ql1)));
  }
};

template <>
struct DoryExl3Dec<5u> {
  uint s, s1, s2, s3, sl;

  inline void init(uint hy, uint lane) {
    const uint L0 = 4u * hy + 2u * (lane & 1u);
    const uint b = (lane >> 3u) & 1u;
    const uint start0 = (40u * L0 + 10u * b + 1269u) % 1280u;
    s = start0 >> 5u;
    sl = start0 & 31u;
    s1 = (s + 1u) % 40u;
    s2 = (s + 2u) % 40u;
    s3 = (s + 3u) % 40u;
  }

  inline void decode(const device uint* t0, const device uint* t1, thread half (&w)[16]) const {
    const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2], a3 = t0[s3];
    const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2], c3 = t1[s3];
    const ulong p0 = (((ulong(a0) << 32) | ulong(a1)) << sl) | ((ulong(a2) << sl) >> 32);
    const ulong p1 = (((ulong(a1) << 32) | ulong(a2)) << sl) | ((ulong(a3) << sl) >> 32);
    const ulong q0 = (((ulong(c0) << 32) | ulong(c1)) << sl) | ((ulong(c2) << sl) >> 32);
    const ulong q1 = (((ulong(c1) << 32) | ulong(c2)) << sl) | ((ulong(c3) << sl) >> 32);
    w[0]  = dory_exl3_mcg(uint(ushort(p0 >> 48u)));
    w[8]  = dory_exl3_mcg(uint(ushort(q0 >> 48u)));
    w[1]  = dory_exl3_mcg(uint(ushort(p0 >> 43u)));
    w[9]  = dory_exl3_mcg(uint(ushort(q0 >> 43u)));
    w[2]  = dory_exl3_mcg(uint(ushort(p1 >> 40u)));
    w[10] = dory_exl3_mcg(uint(ushort(q1 >> 40u)));
    w[3]  = dory_exl3_mcg(uint(ushort(p1 >> 35u)));
    w[11] = dory_exl3_mcg(uint(ushort(q1 >> 35u)));
    w[4]  = dory_exl3_mcg(uint(ushort(p0 >> 28u)));
    w[12] = dory_exl3_mcg(uint(ushort(q0 >> 28u)));
    w[5]  = dory_exl3_mcg(uint(ushort(p0 >> 23u)));
    w[13] = dory_exl3_mcg(uint(ushort(q0 >> 23u)));
    w[6]  = dory_exl3_mcg(uint(ushort(p1 >> 20u)));
    w[14] = dory_exl3_mcg(uint(ushort(q1 >> 20u)));
    w[7]  = dory_exl3_mcg(uint(ushort(p1 >> 15u)));
    w[15] = dory_exl3_mcg(uint(ushort(q1 >> 15u)));
  }
};

// Small-M (1..8 rows) dense EXL3 NAX tile: compact TG memory (1..8 KB), 8-SG K-split, coalesced stores.
template <uint BITS, uint MAX_M>
inline void dory_exl3_small_tile(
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
    sums[ulong(sg) * n + w0 + lane] = v;
  }
}

// Medium-M (9..16 rows) dense EXL3 NAX tile: 8 KB TG memory (two 8-row reduction passes), 8-SG K-split.
template <uint BITS>
inline void dory_exl3_m16_tile(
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
    sums[ulong(sg) * n + w0 + lane] = v;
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
      sums[ulong(sg + 8u) * n + w0 + lane] = v;
    }
  }
}
