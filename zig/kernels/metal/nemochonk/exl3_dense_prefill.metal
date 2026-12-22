// NemoChonk Metal 4 NAX FP16xFP16->FP32 dense prefill GEMM with fused FWHT128 / ReLU2 epilogue.
#pragma METAL fp contract(off)
#include "exl3_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// 2D-L2-blocked NAX GEMM (64x128 for K<=8192, 128x128 for K>8192) with fused FWHT128 epilogue.
template <bool RELU2_ROT, uint TM_SG>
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
  constexpr uint BM_SG = TM_SG * 16u;
  constexpr uint BM_TG = BM_SG * 2u;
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

  tfp::frag<float> acc[TM_SG][2];
  TF_UNROLL
  for (short i = 0; i < short(TM_SG); ++i) {
    TF_UNROLL
    for (short j = 0; j < 2; ++j) acc[i][j] = tfp::frag<float>(0.0f);
  }

  const uint rem = (row0 + hy < a.rows) ? (a.rows - (row0 + hy)) : 0u;
  const ulong s8 = ulong(8u) * a.k;
  const device half* xb = live_sg ? (X + ulong(row0 + hy) * a.k + hx) : X;
  const device half* wb = active_n ? (W + ulong(col0 + hy) * a.k + hx) : W;

#pragma clang loop unroll(disable)
  for (uint kb = 0u; kb < a.k; kb += 128u) {
    threadgroup_barrier(mem_flags::mem_none);
    if (full_m && active_n) {
#pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < 128u; kk += 32u) {
        tfp::frag<half> fb[2][2];
        TF_UNROLL
        for (short k = 0; k < 2; ++k) {
          const device half* wp = wb + kb + kk + uint(k) * 16u;
          fb[k][0] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp),
                                     *reinterpret_cast<const device half4*>(wp + s8));
          fb[k][1] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(wp + 3u * s8));
        }
        TF_UNROLL
        for (short m = 0; m < short(TM_SG); ++m) {
          const device half* xpm = xb + uint(2 * m) * s8 + kb + kk;
          const tfp::frag<half> fa0(*reinterpret_cast<const device half4*>(xpm),
                                    *reinterpret_cast<const device half4*>(xpm + s8));
          const tfp::frag<half> fa1(*reinterpret_cast<const device half4*>(xpm + 16u),
                                    *reinterpret_cast<const device half4*>(xpm + s8 + 16u));
          tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa0, fb[0][0], fb[0][1]);
          tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa1, fb[1][0], fb[1][1]);
        }
      }
    } else if (live_sg) {
#pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < 128u; kk += 32u) {
        tfp::frag<half> fb[2][2];
        TF_UNROLL
        for (short k = 0; k < 2; ++k) {
          const device half* wp = wb + kb + kk + uint(k) * 16u;
          fb[k][0] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp),
                                     *reinterpret_cast<const device half4*>(wp + s8));
          fb[k][1] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(wp + 3u * s8));
        }
        TF_UNROLL
        for (short m = 0; m < short(TM_SG); ++m) {
          const uint r0 = uint(m) * 16u;
          const device half* xpm = xb + uint(2 * m) * s8 + kb + kk;
          const tfp::frag<half> fa0(
              (rem > r0) ? *reinterpret_cast<const device half4*>(xpm) : half4(half(0.0)),
              (rem > r0 + 8u) ? *reinterpret_cast<const device half4*>(xpm + s8) : half4(half(0.0)));
          const tfp::frag<half> fa1(
              (rem > r0) ? *reinterpret_cast<const device half4*>(xpm + 16u) : half4(half(0.0)),
              (rem > r0 + 8u) ? *reinterpret_cast<const device half4*>(xpm + s8 + 16u) : half4(half(0.0)));
          tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa0, fb[0][0], fb[0][1]);
          tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa1, fb[1][0], fb[1][1]);
        }
      }
    }
  }

  // Fused FWHT128 epilogue using stage[16][128] (8KB TG-SRAM, 2*TM_SG passes x 16 rows).
  const uint tile_rows = (g0 < a.rows) ? (a.rows - g0) : 0u;
  auto epilogue_16 = [&](uint r_off, const thread tfp::frag<float>& f0, const thread tfp::frag<float>& f1, short base_e) {
    if (active_n && (row0 + r_off + hy) < a.rows) {
      threadgroup float* sp = stage + (sg_m * 8u + hy) * 128u + sg_n * 32u + hx;
      *(threadgroup float4*)sp = float4(f0[base_e], f0[base_e + 1], f0[base_e + 2], f0[base_e + 3]);
      *(threadgroup float4*)(sp + 16u) = float4(f1[base_e], f1[base_e + 1], f1[base_e + 2], f1[base_e + 3]);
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
            const float act = float(bfloat(nc_clamped_relu2(xv, a.clamp_scale)));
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

  epilogue_16(0u, acc[0][0], acc[0][1], 0);
  if (tile_rows > 8u) epilogue_16(8u, acc[0][0], acc[0][1], 4);
  if (tile_rows > 16u) epilogue_16(16u, acc[1][0], acc[1][1], 0);
  if (tile_rows > 24u) epilogue_16(24u, acc[1][0], acc[1][1], 4);
  if constexpr (TM_SG == 4u) {
    if (tile_rows > 32u) epilogue_16(32u, acc[2][0], acc[2][1], 0);
    if (tile_rows > 40u) epilogue_16(40u, acc[2][0], acc[2][1], 4);
    if (tile_rows > 48u) epilogue_16(48u, acc[3][0], acc[3][1], 0);
    if (tile_rows > 56u) epilogue_16(56u, acc[3][0], acc[3][1], 4);
  }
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
  nc_exl3_fp16_gemm_fused_impl<false, 2u>(X, W, svh, nullptr, y, nullptr, a, tg, sg, lane, stage);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_exl3_fp16_gemm_out_m128(
    const device half* X [[buffer(0)]],
    const device half* W [[buffer(1)]],
    const device half* svh [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant NcExl3Fp16GemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float stage[16u * 128u];
  nc_exl3_fp16_gemm_fused_impl<false, 4u>(X, W, svh, nullptr, y, nullptr, a, tg, sg, lane, stage);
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
  nc_exl3_fp16_gemm_fused_impl<true, 2u>(X, W, svh_w1, suh_w2, nullptr, act_rot, a, tg, sg, lane, stage);
}

#endif
