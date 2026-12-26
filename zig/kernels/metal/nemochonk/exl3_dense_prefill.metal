// NemoChonk Metal 4 NAX FP16->FP32 dense prefill GEMM matching nc_exl3_small_impl K-split reduction.
#pragma METAL fp contract(off)
#include "exl3_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// 2D-L2-blocked 64x128 NAX GEMM with fused FWHT128 epilogue and bit-exact decode K-split parity.
template <bool RELU2_ROT>
inline void nc_exl3_fp16_gemm_fused_impl(
    const device half* X,
    const device half* W,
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
    tot0[e] = 0.0f;
    tot1[e] = 0.0f;
    sp0[e] = 0.0f;
    sp1[e] = 0.0f;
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
        for (short e = 0; e < 16; ++e) {
          acc0[e] = 0.0f;
          acc1[e] = 0.0f;
        }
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
          for (short e = 0; e < 16; ++e) {
            sp0[e] = acc0[e];
            sp1[e] = acc1[e];
          }
        } else {
          TF_UNROLL
          for (short e = 0; e < 16; ++e) {
            sp0[e] += acc0[e];
            sp1[e] += acc1[e];
          }
        }
      }
      if (sp == 0u) {
        TF_UNROLL
        for (short e = 0; e < 16; ++e) {
          tot0[e] = sp0[e];
          tot1[e] = sp1[e];
        }
      } else {
        TF_UNROLL
        for (short e = 0; e < 16; ++e) {
          tot0[e] += sp0[e];
          tot1[e] += sp1[e];
        }
      }
    }
  }

  // Fused FWHT128 epilogue using stage[16][128] (8KB TG-SRAM, 4 passes x 16 rows).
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
        v[0] = rp[0]; v[1] = rp[32]; v[2] = rp[64]; v[3] = rp[96];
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
          for (uint j = 0u; j < 4u; ++j) {
            ap[32u * j] = half(v[j] * 0.08838834764831845f);
          }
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

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_exl3_fp16_gemm_out(
    const device half* X [[buffer(0)]],
    const device half* W [[buffer(1)]],
    const device half* svh [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant NcExl3Fp16GemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float stage[16u * 128u];
  nc_exl3_fp16_gemm_fused_impl<false>(X, W, svh, nullptr, y, nullptr, a, tg, sg, lane, stage);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_exl3_fp16_gemm_relu2_rot(
    const device half* X [[buffer(0)]],
    const device half* W [[buffer(1)]],
    const device half* svh_w1 [[buffer(2)]],
    const device half* suh_w2 [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3Fp16GemmArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float stage[16u * 128u];
  nc_exl3_fp16_gemm_fused_impl<true>(X, W, svh_w1, suh_w2, nullptr, act_rot, a, tg, sg, lane, stage);
}

#endif
