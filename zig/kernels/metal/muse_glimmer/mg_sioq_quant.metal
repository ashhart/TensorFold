// Muse Glimmer 1.5 SiOQ v0.9.8 activation quantization and cast kernels. Includes core/sioq_hi6_lut64.metal once for t
#include "sioq_hi6_lut64.metal"
#include "mg_common.h"
#include "mg_sioq_common.h"

// BF16 activation optional SplitMix64 sign + orthonormal FWHT-128 + symmetric INT8 quantization. Grid: (M, 1, 1), TG
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_bf16_fwht_quant_i8(
    const device bfloat*      x_bf16    [[buffer(0)]],
    const device float*       rot_signs [[buffer(1)]],
    device int8_t*            act_i8    [[buffer(2)]],
    device float*             act_scale [[buffer(3)]],
    constant MgSioqQuantArgs& a         [[buffer(4)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint row = tgid.x;
  if (row >= a.M || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const bool use_rot = (a.flags & 1u) != 0u;
  const bool blk128  = (a.flags & 2u) != 0u;

  const device bfloat* x_row = x_bf16 + size_t(row) * a.x_stride;
  device int8_t*       q_row = act_i8 + size_t(row) * K;

  if (blk128) {
    device float* s_row = act_scale + size_t(row) * nb;
    for (uint kb = sg; kb < nb; kb += 4u) {
      const uint off = (kb << 7u) + (lane << 2u);
      const packed_ushort4 raw = *reinterpret_cast<const device packed_ushort4*>(x_row + off);
      float4 v = float4(
          float(as_type<bfloat>(raw.x)),
          float(as_type<bfloat>(raw.y)),
          float(as_type<bfloat>(raw.z)),
          float(as_type<bfloat>(raw.w)));
      if (use_rot) {
        v *= *reinterpret_cast<const device float4*>(rot_signs + off);
        mg_sioq_fwht128_exact_simd4(v, lane);
      }
      float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                              metal::max(metal::abs(v.z), metal::abs(v.w)));
      amax = simd_max(amax);
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
      const float inv_sc = 1.0f / sc;
      if (lane == 0u) s_row[kb] = sc;
      *reinterpret_cast<device char4*>(q_row + off) = char4(
          int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
    }
    return;
  }

  // I8_ROT: per-row symmetric absmax reduction across all K, then exact second-pass quantize.
  float row_amax = 0.0f;
  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const packed_ushort4 raw = *reinterpret_cast<const device packed_ushort4*>(x_row + off);
    float4 v = float4(
        float(as_type<bfloat>(raw.x)),
        float(as_type<bfloat>(raw.y)),
        float(as_type<bfloat>(raw.z)),
        float(as_type<bfloat>(raw.w)));
    if (use_rot) {
      v *= *reinterpret_cast<const device float4*>(rot_signs + off);
      mg_sioq_fwht128_exact_simd4(v, lane);
    }
    const float bmax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                                  metal::max(metal::abs(v.z), metal::abs(v.w)));
    row_amax = metal::max(row_amax, bmax);
  }
  row_amax = simd_max(row_amax);
  threadgroup float tg_amax[4];
  if (lane == 0u) tg_amax[sg] = row_amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float amax = metal::max(metal::max(tg_amax[0], tg_amax[1]),
                                metal::max(tg_amax[2], tg_amax[3]));
  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
  const float inv_sc = 1.0f / sc;
  if (sg == 0u && lane == 0u) act_scale[row] = sc;

  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const packed_ushort4 raw = *reinterpret_cast<const device packed_ushort4*>(x_row + off);
    float4 v = float4(
        float(as_type<bfloat>(raw.x)),
        float(as_type<bfloat>(raw.y)),
        float(as_type<bfloat>(raw.z)),
        float(as_type<bfloat>(raw.w)));
    if (use_rot) {
      v *= *reinterpret_cast<const device float4*>(rot_signs + off);
      mg_sioq_fwht128_exact_simd4(v, lane);
    }
    *reinterpret_cast<device char4*>(q_row + off) = char4(
        int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
  }
}

// Convert FP32 GEMM output [M, N] -> BF16 [M, y_stride]. Grid: (ceil(N/256), M, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_sioq_f32_to_bf16(
    const device float*     src [[buffer(0)]],
    device bfloat*          dst [[buffer(1)]],
    constant MgSioqCastArgs& a  [[buffer(2)]],
    uint3 gid                   [[thread_position_in_grid]]) {
  if (gid.x >= a.N || gid.y >= a.M) return;
  dst[size_t(gid.y) * a.y_stride + gid.x] = bfloat(src[size_t(gid.y) * a.N + gid.x]);
}


// Batched single-pass BF16 -> (FWHT-128) -> INT8 quant for up to 4 targets sharing x_bf16. Grid: (M, n_targets, 1), TG
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_quant_batch(
    const device bfloat*           x_bf16     [[buffer(0)]],
    const device float*            rot0       [[buffer(1)]],
    const device float*            rot1       [[buffer(2)]],
    const device float*            rot2       [[buffer(3)]],
    const device float*            rot3       [[buffer(4)]],
    device int8_t*                 act_i8     [[buffer(5)]],
    device float*                  act_scales [[buffer(6)]],
    constant MgSioqQuantBatchArgs& a          [[buffer(7)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  const uint row = tgid.x;
  const uint ti  = tgid.y;
  if (row >= a.M || ti >= a.n_targets || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint fl = a.flags[ti];
  if ((fl & 4u) != 0u) return; // reuses an earlier target's slot

  const uint K = a.K;
  const uint nb = K >> 7u;
  const bool use_rot = (fl & 1u) != 0u;
  const bool blk128  = (fl & 2u) != 0u;

  const device float* rot_signs = (ti == 0u) ? rot0 : (ti == 1u) ? rot1 : (ti == 2u) ? rot2 : rot3;
  const device bfloat* x_row = x_bf16 + size_t(row) * a.x_stride;
  device int8_t* q_row = act_i8 + a.act_i8_off[ti] + size_t(row) * K;
  device float*  s_base = reinterpret_cast<device float*>(reinterpret_cast<device uint8_t*>(act_scales) + a.act_sc_off[ti]);

  if (blk128) {
    device float* s_row = s_base + size_t(row) * nb;
    for (uint kb = sg; kb < nb; kb += 4u) {
      const uint off = (kb << 7u) + (lane << 2u);
      const packed_ushort4 raw = *reinterpret_cast<const device packed_ushort4*>(x_row + off);
      float4 v = float4(
          float(as_type<bfloat>(raw.x)),
          float(as_type<bfloat>(raw.y)),
          float(as_type<bfloat>(raw.z)),
          float(as_type<bfloat>(raw.w)));
      if (use_rot) {
        v *= *reinterpret_cast<const device float4*>(rot_signs + off);
        mg_sioq_fwht128_exact_simd4(v, lane);
      }
      float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                              metal::max(metal::abs(v.z), metal::abs(v.w)));
      amax = simd_max(amax);
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
      const float inv_sc = 1.0f / sc;
      if (lane == 0u) s_row[kb] = sc;
      *reinterpret_cast<device char4*>(q_row + off) = char4(
          int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
    }
    return;
  }

  // I8_ROT single-pass register-cached path for nb <= 64 (K <= 8192; covers H=6656 nb=52).
  if (nb <= 64u) {
    float4 v_cache[16];
    float row_amax = 0.0f;
    uint it = 0u;
    for (uint kb = sg; kb < nb; kb += 4u, ++it) {
      const uint off = (kb << 7u) + (lane << 2u);
      const packed_ushort4 raw = *reinterpret_cast<const device packed_ushort4*>(x_row + off);
      float4 v = float4(
          float(as_type<bfloat>(raw.x)),
          float(as_type<bfloat>(raw.y)),
          float(as_type<bfloat>(raw.z)),
          float(as_type<bfloat>(raw.w)));
      if (use_rot) {
        v *= *reinterpret_cast<const device float4*>(rot_signs + off);
        mg_sioq_fwht128_exact_simd4(v, lane);
      }
      v_cache[it] = v;
      const float bmax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                                    metal::max(metal::abs(v.z), metal::abs(v.w)));
      row_amax = metal::max(row_amax, bmax);
    }
    row_amax = simd_max(row_amax);
    threadgroup float tg_amax[4];
    if (lane == 0u) tg_amax[sg] = row_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = metal::max(metal::max(tg_amax[0], tg_amax[1]),
                                  metal::max(tg_amax[2], tg_amax[3]));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (sg == 0u && lane == 0u) s_base[row] = sc;

    it = 0u;
    for (uint kb = sg; kb < nb; kb += 4u, ++it) {
      const uint off = (kb << 7u) + (lane << 2u);
      const float4 v = v_cache[it];
      *reinterpret_cast<device char4*>(q_row + off) = char4(
          int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
    }
    return;
  }

  // Fallback 2-pass I8_ROT for K > 8192.
  float row_amax = 0.0f;
  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const packed_ushort4 raw = *reinterpret_cast<const device packed_ushort4*>(x_row + off);
    float4 v = float4(
        float(as_type<bfloat>(raw.x)),
        float(as_type<bfloat>(raw.y)),
        float(as_type<bfloat>(raw.z)),
        float(as_type<bfloat>(raw.w)));
    if (use_rot) {
      v *= *reinterpret_cast<const device float4*>(rot_signs + off);
      mg_sioq_fwht128_exact_simd4(v, lane);
    }
    const float bmax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                                  metal::max(metal::abs(v.z), metal::abs(v.w)));
    row_amax = metal::max(row_amax, bmax);
  }
  row_amax = simd_max(row_amax);
  threadgroup float tg_amax[4];
  if (lane == 0u) tg_amax[sg] = row_amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float amax = metal::max(metal::max(tg_amax[0], tg_amax[1]),
                                metal::max(tg_amax[2], tg_amax[3]));
  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
  const float inv_sc = 1.0f / sc;
  if (sg == 0u && lane == 0u) s_base[row] = sc;

  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const packed_ushort4 raw = *reinterpret_cast<const device packed_ushort4*>(x_row + off);
    float4 v = float4(
        float(as_type<bfloat>(raw.x)),
        float(as_type<bfloat>(raw.y)),
        float(as_type<bfloat>(raw.z)),
        float(as_type<bfloat>(raw.w)));
    if (use_rot) {
      v *= *reinterpret_cast<const device float4*>(rot_signs + off);
      mg_sioq_fwht128_exact_simd4(v, lane);
    }
    *reinterpret_cast<device char4*>(q_row + off) = char4(
        int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
  }
}

// Fused Direct-BF16 QKVG Decode (M = 1..8, 1 kernel launch, 0 barriers, 0 cast_bf16)
