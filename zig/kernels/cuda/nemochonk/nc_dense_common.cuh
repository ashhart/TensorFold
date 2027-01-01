#pragma once
// NemoChonk dense projections on CUDA SM12.1: GPU weight packers: MXFP8, MXFP4, Affine Q4G32 (5.0bpw), Q4G64
#include "nc_common.cuh"

struct DenseArgs {
  uint32_t K;
  uint32_t N;
  uint32_t rows;
  uint32_t x_stride;
  uint32_t y_stride;
  float clamp_scale;
};

struct GateDownArgs {
  uint32_t K;
  uint32_t N_gate; // 512
  uint32_t N_down; // 768
  uint32_t rows;
};

struct PackArgs {
  uint32_t K;
  uint32_t N;
  uint32_t dst_row_off;
  uint32_t has_qscale;
};

template <typename OutT>
__device__ __forceinline__ OutT nc_cast_out(float v);
template <>
__device__ __forceinline__ __nv_bfloat16 nc_cast_out<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <>
__device__ __forceinline__ float nc_cast_out<float>(float v) { return v; }

// Streaming raw payload for one 256-weight LBF11 block (L1::no_allocate + L2::evict_first on sm_90+).
struct NcLbf11Raw {
  uint2 sm2;
  uint32_t bp_raw;
};

__device__ __forceinline__ NcLbf11Raw nc_lbf11_fetch_raw(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    uint64_t blk,
    uint32_t lane) {
  NcLbf11Raw r;
  r.sm2 = tf_common::ld_u2_nc_evict_first(sm + blk * 256u + lane * 8u);
  r.bp_raw = (lane < 24u) ? tf_common::ld_nc_evict_first32(bp + blk * 24u + lane) : 0u;
  return r;
}

// Bit-exact lane-local LBF11 unpack to packed uint4 (8x BF16, 2 bp shuffles, fast-skip escape path).
__device__ __forceinline__ uint4 nc_lbf11_unpack_u4(
    NcLbf11Raw raw,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    uint64_t blk,
    uint32_t lane,
    uint32_t e_base) {
  const uint32_t lo_w = __shfl_sync(0xFFFFFFFFu, raw.bp_raw, static_cast<int>(lane >> 1));
  const uint32_t hi_w = __shfl_sync(0xFFFFFFFFu, raw.bp_raw, static_cast<int>(16u + (lane >> 2)));
  const uint32_t lo16 = (lo_w >> ((lane & 1u) * 16u)) & 0xFFFFu;
  const uint32_t hi8 = (hi_w >> ((lane & 3u) * 8u)) & 0xFFu;
  const uint32_t bits24 = lo16 | (hi8 << 16);

  const uint32_t m7 = bits24 & (bits24 >> 1) & (bits24 >> 2) & 0x00249249u;
  const uint32_t b24 = bits24 ^ (m7 * 7u);
  const uint32_t base_pair = (e_base << 7) | (e_base << 23);

  const uint32_t e01 = base_pair + ((b24 & 0x000007u) << 7) + ((b24 & 0x000038u) << 20);
  const uint32_t e23 = base_pair + ((b24 & 0x0001C0u) << 1) + ((b24 & 0x000E00u) << 14);
  const uint32_t e45 = base_pair + ((b24 & 0x007000u) >> 5) + ((b24 & 0x038000u) << 8);
  const uint32_t e67 = base_pair + ((b24 & 0x1C0000u) >> 11) + ((b24 & 0xE00000u) << 2);

  uint32_t b01 = ((raw.sm2.x & 0x00800080u) << 8) | (raw.sm2.x & 0x007F007Fu) | e01;
  uint32_t b23 = (raw.sm2.x & 0x80008000u) | ((raw.sm2.x >> 8) & 0x007F007Fu) | e23;
  uint32_t b45 = ((raw.sm2.y & 0x00800080u) << 8) | (raw.sm2.y & 0x007F007Fu) | e45;
  uint32_t b67 = (raw.sm2.y & 0x80008000u) | ((raw.sm2.y >> 8) & 0x007F007Fu) | e67;

  const uint32_t any_esc = __ballot_sync(0xFFFFFFFFu, m7 != 0u);
  if (any_esc != 0u) {
    const uint32_t multi = __ballot_sync(0xFFFFFFFFu, (m7 & (m7 - 1u)) != 0u);
    const uint32_t pfx = (multi == 0u)
        ? __popc(any_esc & ((1u << lane) - 1u))
        : nc_warp_excl_scan_u32(__popc(m7), lane);
    if (m7 != 0u) {
      const uint8_t* ep = esc + static_cast<uint64_t>(tf_common::ld_nc32(esc_off + blk)) + pfx;
      if (m7 & 0x000001u) b01 = (b01 & 0xFFFF807Fu) | (static_cast<uint32_t>(__ldg(ep++)) << 7);
      if (m7 & 0x000008u) b01 = (b01 & 0x807FFFFFu) | (static_cast<uint32_t>(__ldg(ep++)) << 23);
      if (m7 & 0x000040u) b23 = (b23 & 0xFFFF807Fu) | (static_cast<uint32_t>(__ldg(ep++)) << 7);
      if (m7 & 0x000200u) b23 = (b23 & 0x807FFFFFu) | (static_cast<uint32_t>(__ldg(ep++)) << 23);
      if (m7 & 0x001000u) b45 = (b45 & 0xFFFF807Fu) | (static_cast<uint32_t>(__ldg(ep++)) << 7);
      if (m7 & 0x008000u) b45 = (b45 & 0x807FFFFFu) | (static_cast<uint32_t>(__ldg(ep++)) << 23);
      if (m7 & 0x040000u) b67 = (b67 & 0xFFFF807Fu) | (static_cast<uint32_t>(__ldg(ep++)) << 7);
      if (m7 & 0x200000u) b67 = (b67 & 0x807FFFFFu) | (static_cast<uint32_t>(__ldg(ep++)) << 23);
    }
  }
  return make_uint4(b01, b23, b45, b67);
}

__device__ __forceinline__ float nc_lbf11_dot8_f4(float4 x0, float4 x1, float4 w0, float4 w1, float acc) {
  acc = fmaf(x0.x, w0.x, acc);
  acc = fmaf(x0.y, w0.y, acc);
  acc = fmaf(x0.z, w0.z, acc);
  acc = fmaf(x0.w, w0.w, acc);
  acc = fmaf(x1.x, w1.x, acc);
  acc = fmaf(x1.y, w1.y, acc);
  acc = fmaf(x1.z, w1.z, acc);
  acc = fmaf(x1.w, w1.w, acc);
  return acc;
}

__device__ __forceinline__ float nc_lbf11_dot8_u4(float4 x0, float4 x1, uint4 wv, float acc) {
  const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
  const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
  return nc_lbf11_dot8_f4(x0, x1, w0, w1, acc);
}
