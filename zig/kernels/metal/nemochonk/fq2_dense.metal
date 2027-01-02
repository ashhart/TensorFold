// NemoChonk Metal 4 NAX FITQ 2.0 Fq3 dense rotations, decode/verify matmuls, dequantizer, and prefill GEMM.
#pragma METAL fp contract(off)
#include "exl3_common.h"

// 4-SG (128 thr) FITQ 2.0 Output * srow (FP32) -> FWHT128 -> * svh (+-1 FP16) -> BF16.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_fq2_rot_out(
    const device float* sums [[buffer(0)]], const device float* srow [[buffer(1)]],
    const device half* svh [[buffer(2)]], device bfloat* y [[buffer(3)]],
    constant NcExl3RotOutArgs& a [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.n) return;
  const ulong stride = ulong(a.rows) * a.n;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const ulong off = ulong(row) * a.n + col;
    float s = sums[off];
    if (a.splits == 4u) {
      s = s + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
    }
    v[j] = s * srow[col];
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    y[ulong(row) * a.y_stride + col] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
  }
}

// 4-SG (128 thr) Fused FITQ 2.0 W1 rot_out -> nc_exl3_clamped_relu2 -> W2 rot_in for Dense FFN & Shared Experts.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_fq2_rot_out_relu2_rot_in(
    const device float* sums [[buffer(0)]], const device float* srow_w1 [[buffer(1)]],
    const device half* svh_w1 [[buffer(2)]], const device half* suh_w2 [[buffer(3)]],
    device half* act_rot [[buffer(4)]], constant NcExl3Relu2RotArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.n) return;
  const ulong stride = ulong(a.rows) * a.n;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const ulong off = ulong(row) * a.n + col;
    float s = sums[off];
    if (a.splits == 4u) {
      s = s + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
    }
    v[j] = s * srow_w1[col];
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const float x = float(bfloat((v[j] * 0.08838834764831845f) * float(svh_w1[col])));
    const float act = float(bfloat(nc_exl3_clamped_relu2(x, a.clamp_scale)));
    v[j] = act * float(suh_w2[col]);
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    act_rot[ulong(row) * a.n + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

struct NcFq2Raw2K3 {
  uint2 a0, a1, af;
  uint2 b0, b1, bf;
};

inline uint nc_fq2_k0(uint t) {
  const uint lo = 0u - (t & 1u);
  const uint hi = 0u - ((t >> 1u) & 1u);
  const uint A = 0xA4B0A0D3u, B = 0x56A38BFBu, C = 0x67BC822Du, D = 0xED744423u;
  return A ^ (lo & (A ^ B)) ^ (hi & ((A ^ C) ^ (lo & (A ^ B ^ C ^ D))));
}

inline void nc_fq2_k3_idx(uint hx, uint hy, thread uint& p0, thread uint& p1, thread uint& pf,
                          thread uint& rs, thread uint& fsh, thread bool& turned0) {
  const uint t0 = 4u * hy + (hx >> 2u);
  const uint fb = (t0 * 8u + 488u) & 511u;
  const uint w0 = fb >> 5u;
  const uint w1 = (w0 + 1u) & 15u;
  const uint q0 = (w0 < 8u) ? (2u * w0) : (2u * (w0 - 8u) + 1u);
  const uint q1 = (w1 < 8u) ? (2u * w1) : (2u * (w1 - 8u) + 1u);
  p0 = q0 & ~1u;
  p1 = q1 & ~1u;
  turned0 = (q0 & 1u) != 0u;
  rs = 32u - (fb & 31u);
  pf = 16u + 2u * (t0 >> 3u);
  fsh = t0 & 7u;
}

inline void nc_fq2_pref2_k3(const device uint* t0, uint p0, uint p1, uint pf, thread NcFq2Raw2K3& r) {
  const device uint* t1 = t0 + 24u;
  r.a0 = *(const device uint2*)(t0 + p0);
  r.a1 = *(const device uint2*)(t0 + p1);
  r.af = *(const device uint2*)(t0 + pf);
  r.b0 = *(const device uint2*)(t1 + p0);
  r.b1 = *(const device uint2*)(t1 + p1);
  r.bf = *(const device uint2*)(t1 + pf);
}

template <typename R>
inline void nc_fq2_unpack2_k3(NcFq2Raw2K3 r, uint rs, uint fsh, bool turned0, uint k0, thread R& right) {
  const uint aw0_lo = turned0 ? r.a0.y : r.a0.x;
  const uint aw0_hi = turned0 ? r.a0.x : r.a0.y;
  const uint ax_lo = uint(as_type<ulong>(uint2(r.a1.x, aw0_lo)) >> rs);
  const uint ax_hi = uint(as_type<ulong>(uint2(r.a1.y, aw0_hi)) >> rs);
  const uint aA_lo = ax_lo * k0;
  const uint aA_hi = ax_hi * k0;
  const uint aq_lo = (aA_lo - 15u * ((aA_lo >> 4u) & 0x0F0F0F0Fu)) + 8u * ((r.af.x >> fsh) & 0x01010101u);
  const uint aq_hi = (aA_hi - 15u * ((aA_hi >> 4u) & 0x0F0F0F0Fu)) + 8u * ((r.af.y >> fsh) & 0x01010101u);
  const half4 ah0 = half4(as_type<uchar4>(aq_lo)) - half(19.0h);
  const half4 ah1 = half4(as_type<uchar4>(aq_hi)) - half(19.0h);

  const uint bw0_lo = turned0 ? r.b0.y : r.b0.x;
  const uint bw0_hi = turned0 ? r.b0.x : r.b0.y;
  const uint bx_lo = uint(as_type<ulong>(uint2(r.b1.x, bw0_lo)) >> rs);
  const uint bx_hi = uint(as_type<ulong>(uint2(r.b1.y, bw0_hi)) >> rs);
  const uint bA_lo = bx_lo * k0;
  const uint bA_hi = bx_hi * k0;
  const uint bq_lo = (bA_lo - 15u * ((bA_lo >> 4u) & 0x0F0F0F0Fu)) + 8u * ((r.bf.x >> fsh) & 0x01010101u);
  const uint bq_hi = (bA_hi - 15u * ((bA_hi >> 4u) & 0x0F0F0F0Fu)) + 8u * ((r.bf.y >> fsh) & 0x01010101u);
  const half4 bh0 = half4(as_type<uchar4>(bq_lo)) - half(19.0h);
  const half4 bh1 = half4(as_type<uchar4>(bq_hi)) - half(19.0h);

  right[0]  = ah0[0]; right[1]  = ah0[1]; right[2]  = ah0[2]; right[3]  = ah0[3];
  right[4]  = ah1[0]; right[5]  = ah1[1]; right[6]  = ah1[2]; right[7]  = ah1[3];
  right[8]  = bh0[0]; right[9]  = bh0[1]; right[10] = bh0[2]; right[11] = bh0[3];
  right[12] = bh1[0]; right[13] = bh1[1]; right[14] = bh1[2]; right[15] = bh1[3];
}

// Decode / verify FITQ 2.0 Fq3 dense matmul on word-paired [N/32, K/16, 192B] streams with 1-step prefetch.
template <uint MAX_M, bool SK4>
inline void nc_fq2_k3_small_impl(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ns,
    uint tg_x,
    uint split_id,
    uint sg,
    uint lane,
    threadgroup float* part) {
  constexpr ulong PAIR_B = 192ul;
  const uint w0 = 32u * tg_x;
  if (w0 >= n) return;
  const uint k_tiles = K >> 4;
  const uint n_parts = SK4 ? 32u : 8u;
  const uint my_p = SK4 ? (split_id * 8u + sg) : sg;
  const uint kt0 = (k_tiles * my_p) / n_parts;
  const uint kt1 = (k_tiles * (my_p + 1u)) / n_parts;
  const uint steps = kt1 - kt0;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  uint p0, p1, pf, rs, fsh;
  bool turned0;
  nc_fq2_k3_idx(hx, hy, p0, p1, pf, rs, fsh, turned0);
  const uint k0 = nc_fq2_k0(hx >> 2u);
  const device uchar* r0 = trellis + ulong(tg_x) * ns + ulong(kt0) * PAIR_B;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) {
    acc[e] = 0.0f;
    if constexpr (MAX_M > 16u) acc1[e] = 0.0f;
  }

  constexpr bool HAS_HI = (MAX_M > 8u);
  constexpr bool HAS_32 = (MAX_M > 16u);
  const bool live0 = hy < rows;
  const bool live1 = HAS_HI && ((hy + 8u) < rows);
  const bool live2 = HAS_32 && ((hy + 16u) < rows);
  const bool live3 = HAS_32 && ((hy + 24u) < rows);
  const ulong k8 = ulong(8u) * K;
  const device half* x0 = X + ulong(hy) * K + hx + 16u * kt0;
  if constexpr (!HAS_HI) {
    left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0);
  }

  NcFq2Raw2K3 cur_raw;
  if (steps > 0u) {
    nc_fq2_pref2_k3(reinterpret_cast<const device uint*>(r0), p0, p1, pf, cur_raw);
    r0 += PAIR_B;
  }
  for (uint step = 0u; step < steps; ++step) {
    NcFq2Raw2K3 nxt_raw;
    if (step + 1u < steps) {
      nc_fq2_pref2_k3(reinterpret_cast<const device uint*>(r0), p0, p1, pf, nxt_raw);
      r0 += PAIR_B;
    }
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    if constexpr (HAS_HI) {
      const half4 lx1 = live1 ? *(const device half4*)(x0 + k8) : half4(half(0.0));
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    }
    nc_fq2_unpack2_k3(cur_raw, rs, fsh, turned0, k0, right);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    op.run(left, right, acc);
    if constexpr (HAS_32) {
      if (rows > 16u) {
        const half4 lx2 = live2 ? *(const device half4*)(x0 + 2ul * k8) : half4(half(0.0));
        const half4 lx3 = live3 ? *(const device half4*)(x0 + 3ul * k8) : half4(half(0.0));
        left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
        left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
        op.run(left, right, acc1);
      }
    }
    x0 += 16u;
    cur_raw = nxt_raw;
  }

  constexpr uint PM = HAS_HI ? 8u : MAX_M;
  if (live0) {
    const uint base = (sg * PM + hy) * 32u + hx;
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
    for (uint o = 1u; o < 8u; ++o) v += part[(o * PM + sg) * 32u + lane];
    const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg) : ulong(sg);
    sums[dst_row * n + w0 + lane] = v;
  }
  if constexpr (HAS_HI) {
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
        const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg + 8u) : ulong(sg + 8u);
        sums[dst_row * n + w0 + lane] = v;
      }
    }
  }
  if constexpr (HAS_32) {
    if (rows > 16u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live2) {
        const uint base2 = (sg * 8u + hy) * 32u + hx;
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          part[base2 + uint(e)] = acc1[e];
          part[base2 + 16u + uint(e)] = acc1[8 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg + 16u < rows) {
        float v = part[sg * 32u + lane];
        TF_UNROLL
        for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
        const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg + 16u) : ulong(sg + 16u);
        sums[dst_row * n + w0 + lane] = v;
      }
    }
    if (rows > 24u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live3) {
        const uint base3 = (sg * 8u + hy) * 32u + hx;
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          part[base3 + uint(e)] = acc1[4 + e];
          part[base3 + 16u + uint(e)] = acc1[12 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg + 24u < rows) {
        float v = part[sg * 32u + lane];
        TF_UNROLL
        for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
        const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg + 24u) : ulong(sg + 24u);
        sums[dst_row * n + w0 + lane] = v;
      }
    }
  }
}

#define NC_FQ2_K3_KERNEL(NAME, MAX_M, NP) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
      const device half* X [[buffer(0)]], const device uchar* trellis [[buffer(1)]], \
      device float* sums [[buffer(2)]], constant NcExl3DenseArgs& a [[buffer(3)]], \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[NP]; \
    nc_fq2_k3_small_impl<MAX_M, false>(X, trellis, sums, a.rows, a.n, a.k, a.ns, tg.x, 0u, sg, lane, part); \
  }

#define NC_FQ2_K3_SK4_KERNEL(NAME, MAX_M, NP) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
      const device half* X [[buffer(0)]], const device uchar* trellis [[buffer(1)]], \
      device float* sums [[buffer(2)]], constant NcExl3DenseArgs& a [[buffer(3)]], \
      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[NP]; \
    nc_fq2_k3_small_impl<MAX_M, true>(X, trellis, sums, a.rows, a.n, a.k, a.ns, tg.x, tg.z, sg, lane, part); \
  }

NC_FQ2_K3_KERNEL(nc_fq2_k3_m1, 1u, 256)
NC_FQ2_K3_KERNEL(nc_fq2_k3_m2, 2u, 512)
NC_FQ2_K3_KERNEL(nc_fq2_k3_m4, 4u, 1024)
NC_FQ2_K3_KERNEL(nc_fq2_k3_m8, 8u, 2048)
NC_FQ2_K3_KERNEL(nc_fq2_k3_m16, 16u, 2048)
NC_FQ2_K3_KERNEL(nc_fq2_k3_m32, 32u, 2048)

NC_FQ2_K3_SK4_KERNEL(nc_fq2_k3_sk4_m1, 1u, 256)
NC_FQ2_K3_SK4_KERNEL(nc_fq2_k3_sk4_m2, 2u, 512)
NC_FQ2_K3_SK4_KERNEL(nc_fq2_k3_sk4_m4, 4u, 1024)
NC_FQ2_K3_SK4_KERNEL(nc_fq2_k3_sk4_m8, 8u, 2048)
NC_FQ2_K3_SK4_KERNEL(nc_fq2_k3_sk4_m16, 16u, 2048)
NC_FQ2_K3_SK4_KERNEL(nc_fq2_k3_sk4_m32, 32u, 2048)

// Dequantize word-paired FITQ 2.0 Fq3 [N/32, K/16, 192B] -> exact centred FP16 W [N, K] (q - 19.0h).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_fq2_k3_deq_f16(
    const device uchar* trellis [[buffer(0)]],
    device half* W [[buffer(1)]],
    constant NcExl3DenseArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pair_n = tg.x;
  const uint w0 = 32u * pair_n;
  const uint kt = 4u * tg.y + sg;
  if (w0 >= a.n || kt * 16u >= a.k) return;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const device uchar* r0 = trellis + ulong(pair_n) * a.ns + ulong(kt) * 192ul;
  uint p0, p1, pf, rs, fsh;
  bool turned0;
  nc_fq2_k3_idx(hx, hy, p0, p1, pf, rs, fsh, turned0);
  NcFq2Raw2K3 raw;
  nc_fq2_pref2_k3(reinterpret_cast<const device uint*>(r0), p0, p1, pf, raw);
  half w[16];
  nc_fq2_unpack2_k3(raw, rs, fsh, turned0, nc_fq2_k0(hx >> 2u), w);
  const uint k0 = kt * 16u + hx;
  *reinterpret_cast<device half4*>(W + ulong(w0 + hy) * a.k + k0) = half4(w[0], w[1], w[2], w[3]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 8u + hy) * a.k + k0) = half4(w[4], w[5], w[6], w[7]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 16u + hy) * a.k + k0) = half4(w[8], w[9], w[10], w[11]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 24u + hy) * a.k + k0) = half4(w[12], w[13], w[14], w[15]);
}

// 2D-L2-blocked 64x128 NAX GEMM with FP32 srow + FWHT128 epilogue matching nc_fq2_k3_small_impl K-split.
template <bool RELU2_ROT>
inline void nc_fq2_fp16_gemm_fused_impl(
    const device half* X,
    const device half* W,
    const device float* srow,
    const device half* svh,
    const device half* suh_w2,
    device bfloat* y_bf16,
    device half* act_rot,
    constant NcExl3Fp16GemmArgs& a,
    uint2 tg,
    uint sg,
    uint lane,
    threadgroup float* stage) {
  constexpr uint BM_SG = 32u;
  constexpr uint BM_TG = 64u;
  const uint mb_log = a.swz;
  const uint nb_log = a.pad1;
  const uint blk_log = mb_log + nb_log;
  const uint b_n = tg.x >> blk_log;
  const uint in_b = tg.x & ((1u << blk_log) - 1u);
  const uint ty = (tg.y << mb_log) + (in_b >> nb_log);
  const uint tx = (b_n << nb_log) + (in_b & ((1u << nb_log) - 1u));
  if (tx >= a.tn || ty >= a.tm) return;

  const uint g0 = ty * BM_TG;
  const uint base128 = tx * 128u;
  if (base128 >= a.n) return;
  const uint sg_m = sg >> 2u;
  const uint sg_n = sg & 3u;
  const uint row0 = g0 + sg_m * BM_SG;
  const uint col0 = base128 + sg_n * 32u;
  const bool active_n = (col0 < a.n);
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const bool full_m = (row0 + BM_SG <= a.rows);
  const bool live_sg = (row0 < a.rows) && active_n;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  float tot0[16], tot1[16];
  float sp0[16], sp1[16];
  TF_UNROLL
  for (short e = 0; e < 16; ++e) {
    tot0[e] = 0.0f; tot1[e] = 0.0f;
    sp0[e] = 0.0f; sp1[e] = 0.0f;
  }

  const uint sg_rem = (row0 < a.rows) ? (a.rows - row0) : 0u;
  const uint rem = (row0 + hy < a.rows) ? (a.rows - (row0 + hy)) : 0u;
  const ulong s8 = ulong(8u) * a.k;
  const device half* xb = live_sg ? (X + ulong(row0 + hy) * a.k + hx) : X;
  const device half* wb = active_n ? (W + ulong(col0 + hy) * a.k + hx) : W;
  const bool sk4 = (a.pad2 != 0u);
  const uint n_sp = sk4 ? 4u : 1u;
  const uint n_parts = sk4 ? 32u : 8u;
  const uint k_tiles = a.k >> 4;

  if (live_sg) {
    for (uint sp = 0u; sp < n_sp; ++sp) {
      for (uint sgp = 0u; sgp < 8u; ++sgp) {
        TF_UNROLL
        for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
        const uint my_p = sp * 8u + sgp;
        const uint kt0 = (k_tiles * my_p) / n_parts;
        const uint kt1 = (k_tiles * (my_p + 1u)) / n_parts;
        if (full_m) {
#pragma clang loop unroll(disable)
          for (uint kt = kt0; kt < kt1; ++kt) {
            const uint k_off = kt * 16u;
            const device half* wp = wb + k_off;
            const half4 r0 = *reinterpret_cast<const device half4*>(wp);
            const half4 r1 = *reinterpret_cast<const device half4*>(wp + s8);
            const half4 r2 = *reinterpret_cast<const device half4*>(wp + 2u * s8);
            const half4 r3 = *reinterpret_cast<const device half4*>(wp + 3u * s8);
            right[0] = r0[0]; right[1] = r0[1]; right[2] = r0[2]; right[3] = r0[3];
            right[4] = r1[0]; right[5] = r1[1]; right[6] = r1[2]; right[7] = r1[3];
            right[8] = r2[0]; right[9] = r2[1]; right[10] = r2[2]; right[11] = r2[3];
            right[12] = r3[0]; right[13] = r3[1]; right[14] = r3[2]; right[15] = r3[3];

            const device half* xp0 = xb + k_off;
            const half4 l0 = *reinterpret_cast<const device half4*>(xp0);
            const half4 l1 = *reinterpret_cast<const device half4*>(xp0 + s8);
            left[0] = l0[0]; left[1] = l0[1]; left[2] = l0[2]; left[3] = l0[3];
            left[4] = l1[0]; left[5] = l1[1]; left[6] = l1[2]; left[7] = l1[3];
            op.run(left, right, acc0);

            const device half* xp1 = xp0 + 2u * s8;
            const half4 l2 = *reinterpret_cast<const device half4*>(xp1);
            const half4 l3 = *reinterpret_cast<const device half4*>(xp1 + s8);
            left[0] = l2[0]; left[1] = l2[1]; left[2] = l2[2]; left[3] = l2[3];
            left[4] = l3[0]; left[5] = l3[1]; left[6] = l3[2]; left[7] = l3[3];
            op.run(left, right, acc1);
          }
        } else {
#pragma clang loop unroll(disable)
          for (uint kt = kt0; kt < kt1; ++kt) {
            const uint k_off = kt * 16u;
            const device half* wp = wb + k_off;
            const half4 r0 = *reinterpret_cast<const device half4*>(wp);
            const half4 r1 = *reinterpret_cast<const device half4*>(wp + s8);
            const half4 r2 = *reinterpret_cast<const device half4*>(wp + 2u * s8);
            const half4 r3 = *reinterpret_cast<const device half4*>(wp + 3u * s8);
            right[0] = r0[0]; right[1] = r0[1]; right[2] = r0[2]; right[3] = r0[3];
            right[4] = r1[0]; right[5] = r1[1]; right[6] = r1[2]; right[7] = r1[3];
            right[8] = r2[0]; right[9] = r2[1]; right[10] = r2[2]; right[11] = r2[3];
            right[12] = r3[0]; right[13] = r3[1]; right[14] = r3[2]; right[15] = r3[3];

            const device half* xp0 = xb + k_off;
            const half4 l0 = (rem > 0u) ? *reinterpret_cast<const device half4*>(xp0) : half4(half(0.0));
            const half4 l1 = (rem > 8u) ? *reinterpret_cast<const device half4*>(xp0 + s8) : half4(half(0.0));
            left[0] = l0[0]; left[1] = l0[1]; left[2] = l0[2]; left[3] = l0[3];
            left[4] = l1[0]; left[5] = l1[1]; left[6] = l1[2]; left[7] = l1[3];
            op.run(left, right, acc0);

            if (sg_rem > 16u) {
              const device half* xp1 = xp0 + 2u * s8;
              const half4 l2 = (rem > 16u) ? *reinterpret_cast<const device half4*>(xp1) : half4(half(0.0));
              const half4 l3 = (rem > 24u) ? *reinterpret_cast<const device half4*>(xp1 + s8) : half4(half(0.0));
              left[0] = l2[0]; left[1] = l2[1]; left[2] = l2[2]; left[3] = l2[3];
              left[4] = l3[0]; left[5] = l3[1]; left[6] = l3[2]; left[7] = l3[3];
              op.run(left, right, acc1);
            }
          }
        }
        if (sgp == 0u) {
          TF_UNROLL
          for (short e = 0; e < 16; ++e) { sp0[e] = acc0[e]; sp1[e] = acc1[e]; }
        } else {
          TF_UNROLL
          for (short e = 0; e < 16; ++e) { sp0[e] += acc0[e]; sp1[e] += acc1[e]; }
        }
      }
      if (sp == 0u) {
        TF_UNROLL
        for (short e = 0; e < 16; ++e) { tot0[e] = sp0[e]; tot1[e] = sp1[e]; }
      } else {
        TF_UNROLL
        for (short e = 0; e < 16; ++e) { tot0[e] += sp0[e]; tot1[e] += sp1[e]; }
      }
    }
  }

  // Fused FP32 srow + FWHT128 epilogue using stage[16][128] (8KB TG-SRAM, 4 passes x 16 rows).
  const uint tile_rows = (g0 < a.rows) ? (a.rows - g0) : 0u;
  auto epilogue_16 = [&](uint r_off, const thread float (&cc)[16], short lo_base, short hi_base) {
    if (active_n && (row0 + r_off + hy) < a.rows) {
      threadgroup float* sp = stage + (sg_m * 8u + hy) * 128u + sg_n * 32u + hx;
      *(threadgroup float4*)sp = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);
      *(threadgroup float4*)(sp + 16u) = float4(cc[hi_base], cc[hi_base + 1], cc[hi_base + 2], cc[hi_base + 3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
      const uint row = g0 + half_i * BM_SG + r_off + sg;
      if (row < a.rows) {
        const uint s_idx = half_i * 8u + sg;
        float v[4];
        threadgroup const float* rp = stage + s_idx * 128u + lane;
        for (uint j = 0u; j < 4u; ++j) {
          const uint col = base128 + lane + 32u * j;
          v[j] = rp[32u * j] * srow[col];
        }
        nc_exl3_fwht128(v, lane);
        if constexpr (!RELU2_ROT) {
          device bfloat* yp = y_bf16 + ulong(row) * a.y_stride + base128 + lane;
          for (uint j = 0u; j < 4u; ++j) {
            const uint col = base128 + lane + 32u * j;
            yp[32u * j] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
          }
        } else {
          for (uint j = 0u; j < 4u; ++j) {
            const uint col = base128 + lane + 32u * j;
            const float xv = float(bfloat((v[j] * 0.08838834764831845f) * float(svh[col])));
            const float act = float(bfloat(nc_exl3_clamped_relu2(xv, a.clamp_scale)));
            v[j] = act * float(suh_w2[col]);
          }
          nc_exl3_fwht128(v, lane);
          device half* ap = act_rot + ulong(row) * a.n + base128 + lane;
          for (uint j = 0u; j < 4u; ++j) ap[32u * j] = half(v[j] * 0.08838834764831845f);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };

  epilogue_16(0u, tot0, 0, 8);
  if (tile_rows > 8u) epilogue_16(8u, tot0, 4, 12);
  if (tile_rows > 16u) epilogue_16(16u, tot1, 0, 8);
  if (tile_rows > 24u) epilogue_16(24u, tot1, 4, 12);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_fq2_fp16_gemm_out(
    const device half* X [[buffer(0)]], const device half* W [[buffer(1)]],
    const device float* srow [[buffer(2)]], const device half* svh [[buffer(3)]],
    device bfloat* y [[buffer(4)]], constant NcExl3Fp16GemmArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float stage[16u * 128u];
  nc_fq2_fp16_gemm_fused_impl<false>(X, W, srow, svh, nullptr, y, nullptr, a, tg, sg, lane, stage);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_fq2_fp16_gemm_relu2_rot(
    const device half* X [[buffer(0)]], const device half* W [[buffer(1)]],
    const device float* srow_w1 [[buffer(2)]], const device half* svh_w1 [[buffer(3)]],
    const device half* suh_w2 [[buffer(4)]], device half* act_rot [[buffer(5)]],
    constant NcExl3Fp16GemmArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float stage[16u * 128u];
  nc_fq2_fp16_gemm_fused_impl<true>(X, W, srow_w1, svh_w1, suh_w2, nullptr, act_rot, a, tg, sg, lane, stage);
}

#endif
