// Lossless 11.3-bit BF16 (LBF11) GPU histogram, block count, bitplane packer, exact unpacker, and LUT gather.
#include "nc_dense_common.cuh"

__device__ __forceinline__ uint32_t nc_lbf11_encode_exp(uint32_t exp, uint32_t e_base) {
  const uint32_t diff = exp - e_base;
  return (diff < 7u) ? diff : 7u;
}

// 1. Histogram of BF16 exponents across `total` weights. Grid: min((total+1023)/1024, 1024), Block: 256.
extern "C" __global__ void __launch_bounds__(256) nc_lbf11_hist(
    const uint16_t* __restrict__ src,
    uint32_t* __restrict__ hist,
    uint32_t total) {
  __shared__ uint32_t s_h[256];
  const uint32_t tid = threadIdx.x;
  s_h[tid] = 0u;
  __syncthreads();
  const uint32_t stride = gridDim.x * 256u;
  for (uint32_t i = blockIdx.x * 256u + tid; i < total; i += stride) {
    const uint32_t exp = (static_cast<uint32_t>(__ldg(src + i)) >> 7) & 0xFFu;
    atomicAdd(&s_h[exp], 1u);
  }
  __syncthreads();
  if (s_h[tid] != 0u) atomicAdd(&hist[tid], s_h[tid]);
}

// 2. Count escape exponents per 256-weight block (1 warp per block). Grid: (num_blks+3)/4, Block: 128.
extern "C" __global__ void __launch_bounds__(128) nc_lbf11_count(
    const uint16_t* __restrict__ src,
    uint32_t* __restrict__ blk_counts,
    uint32_t num_blks,
    uint32_t e_base) {
  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t blk = blockIdx.x * 4u + sg;
  if (blk >= num_blks) return;
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(src + static_cast<uint64_t>(blk) * 256u + lane * 8u));
  const uint16_t* wu = reinterpret_cast<const uint16_t*>(&wv);
  uint32_t cnt = 0u;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const uint32_t exp = (static_cast<uint32_t>(wu[e]) >> 7) & 0xFFu;
    if (nc_lbf11_encode_exp(exp, e_base) == 7u) cnt += 1u;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, off);
  if (lane == 0u) blk_counts[blk] = cnt;
}

// 3. Bit-exact LBF11 bitplane packer (1 warp per 256-weight block). Grid: (num_blks+3)/4, Block: 128.
extern "C" __global__ void __launch_bounds__(128) nc_lbf11_pack(
    const uint16_t* __restrict__ src,
    uint8_t* __restrict__ sm,
    uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    uint8_t* __restrict__ esc,
    uint32_t num_blks,
    uint32_t e_base) {
  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t blk = blockIdx.x * 4u + sg;
  if (blk >= num_blks) return;
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(src + static_cast<uint64_t>(blk) * 256u + lane * 8u));
  const uint16_t* wu = reinterpret_cast<const uint16_t*>(&wv);

  uint32_t sm_lo = 0u, sm_hi = 0u;
#pragma unroll
  for (uint32_t e = 0u; e < 4u; ++e) {
    const uint32_t b0 = ((wu[e] >> 8) & 0x80u) | (wu[e] & 0x7Fu);
    const uint32_t b1 = ((wu[e + 4u] >> 8) & 0x80u) | (wu[e + 4u] & 0x7Fu);
    sm_lo |= (b0 << (e * 8u));
    sm_hi |= (b1 << (e * 8u));
  }
  *reinterpret_cast<uint2*>(sm + static_cast<uint64_t>(blk) * 256u + lane * 8u) = make_uint2(sm_lo, sm_hi);

  uint32_t off = esc_off[blk];
  const uint32_t lane_mask = (1u << lane) - 1u;
  uint32_t* bp_dst = bp + static_cast<uint64_t>(blk) * 24u;
#pragma unroll
  for (uint32_t e = 0u; e < 8u; ++e) {
    const uint32_t exp = (static_cast<uint32_t>(wu[e]) >> 7) & 0xFFu;
    const uint32_t ec = nc_lbf11_encode_exp(exp, e_base);
    const uint32_t b0 = __ballot_sync(0xFFFFFFFFu, (ec & 1u) != 0u);
    const uint32_t b1 = __ballot_sync(0xFFFFFFFFu, (ec & 2u) != 0u);
    const uint32_t b2 = __ballot_sync(0xFFFFFFFFu, (ec & 4u) != 0u);
    if (lane == 0u) {
      bp_dst[e * 3u + 0u] = b0;
      bp_dst[e * 3u + 1u] = b1;
      bp_dst[e * 3u + 2u] = b2;
    }
    const uint32_t esc_mask = b0 & b1 & b2;
    if (ec == 7u) esc[off + __popc(esc_mask & lane_mask)] = static_cast<uint8_t>(exp);
    off += __popc(esc_mask);
  }
}

// 4. Bit-exact LBF11 -> BF16 unpacker (memcmp == 0) for cuBLAS prefill GEMM. Grid: (num_blks+3)/4, Block: 128.
extern "C" __global__ void __launch_bounds__(128) nc_lbf11_unpack_bf16(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    uint16_t* __restrict__ dst,
    uint32_t num_blks,
    uint32_t e_base) {
  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t blk = blockIdx.x * 4u + sg;
  if (blk >= num_blks) return;
  const uint2 sm2 = __ldg(reinterpret_cast<const uint2*>(sm + static_cast<uint64_t>(blk) * 256u + lane * 8u));
  const uint32_t* bp_blk = bp + static_cast<uint64_t>(blk) * 24u;
  const uint32_t my_bp = (lane < 24u) ? __ldg(bp_blk + lane) : 0u;
  const uint8_t* ep = esc + __ldg(esc_off + blk);
  const uint32_t lane_mask = (1u << lane) - 1u;

  uint16_t out[8];
#pragma unroll
  for (uint32_t e = 0u; e < 8u; ++e) {
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 0u);
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 1u);
    const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 2u);
    const uint32_t esc_mask = b0 & b1 & b2;
    const uint32_t ec = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1) | (((b2 >> lane) & 1u) << 2);
    const uint32_t exp = (ec == 7u)
        ? static_cast<uint32_t>(__ldg(ep + __popc(esc_mask & lane_mask)))
        : (e_base + ec);
    ep += __popc(esc_mask);
    const uint32_t word = (e < 4u) ? sm2.x : sm2.y;
    const uint32_t smb = (word >> ((e & 3u) * 8u)) & 0xFFu;
    out[e] = static_cast<uint16_t>(((smb & 0x80u) << 8) | (exp << 7) | (smb & 0x7Fu));
  }
  *reinterpret_cast<uint4*>(dst + static_cast<uint64_t>(blk) * 256u + lane * 8u) = *reinterpret_cast<const uint4*>(out);
}

// 5. Gather exact BF16 rows from split LBF11 output.weight halves via LUT (for ASCII_32K draft head).
extern "C" __global__ void __launch_bounds__(128) nc_lbf11_gather_lut_bf16(
    const uint8_t* __restrict__ sm_lo, const uint32_t* __restrict__ bp_lo,
    const uint32_t* __restrict__ eo_lo, const uint8_t* __restrict__ es_lo, uint32_t eb_lo,
    const uint8_t* __restrict__ sm_hi, const uint32_t* __restrict__ bp_hi,
    const uint32_t* __restrict__ eo_hi, const uint8_t* __restrict__ es_hi, uint32_t eb_hi,
    const uint32_t* __restrict__ row_lut,
    uint16_t* __restrict__ dst,
    uint32_t n_rows,
    uint32_t K,
    uint32_t half_v) {
  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t G = K >> 8;
  const uint32_t out_blk = blockIdx.x * 4u + sg;
  const uint32_t out_r = out_blk / G;
  const uint32_t g = out_blk - out_r * G;
  if (out_r >= n_rows) return;
  const uint32_t src_r = row_lut[out_r];
  const bool is_hi = (src_r >= half_v);
  const uint32_t local_r = is_hi ? (src_r - half_v) : src_r;
  const uint64_t sblk = static_cast<uint64_t>(local_r) * G + g;

  const uint8_t* sm = is_hi ? sm_hi : sm_lo;
  const uint32_t* bp = is_hi ? bp_hi : bp_lo;
  const uint32_t* eo = is_hi ? eo_hi : eo_lo;
  const uint8_t* es = is_hi ? es_hi : es_lo;
  const uint32_t e_base = is_hi ? eb_hi : eb_lo;

  const uint2 sm2 = __ldg(reinterpret_cast<const uint2*>(sm + sblk * 256u + lane * 8u));
  const uint32_t my_bp = (lane < 24u) ? __ldg(bp + sblk * 24u + lane) : 0u;
  const uint8_t* ep = es + __ldg(eo + sblk);
  const uint32_t lane_mask = (1u << lane) - 1u;

  uint16_t out[8];
#pragma unroll
  for (uint32_t e = 0u; e < 8u; ++e) {
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 0u);
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 1u);
    const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 2u);
    const uint32_t esc_mask = b0 & b1 & b2;
    const uint32_t ec = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1) | (((b2 >> lane) & 1u) << 2);
    const uint32_t exp = (ec == 7u)
        ? static_cast<uint32_t>(__ldg(ep + __popc(esc_mask & lane_mask)))
        : (e_base + ec);
    ep += __popc(esc_mask);
    const uint32_t word = (e < 4u) ? sm2.x : sm2.y;
    const uint32_t smb = (word >> ((e & 3u) * 8u)) & 0xFFu;
    out[e] = static_cast<uint16_t>(((smb & 0x80u) << 8) | (exp << 7) | (smb & 0x7Fu));
  }
  *reinterpret_cast<uint4*>(dst + static_cast<uint64_t>(out_blk) * 256u + lane * 8u) = *reinterpret_cast<const uint4*>(out);
}
