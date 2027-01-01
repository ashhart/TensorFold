// Helpers, Q4 load-time packers, and FP64 round-up row norm for NemoChonk certified head screening.


namespace {

constexpr uint32_t kHsBlk = 32u;          // vocab rows per screening block
constexpr uint32_t kHsMaxRows = 16u;      // max decode/verify rows per screened pass

struct HsPartOut {
  float val;
  uint32_t idx;
};

__device__ __forceinline__ bool hs_better(float v, uint32_t i, float bv, uint32_t bi) {
  return (v > bv) || (v == bv && i < bi);
}

// Strictly order-preserving u64 key for finite float (higher val, lower idx wins atomicMax).
__device__ __forceinline__ unsigned long long hs_pack_best(float v, uint32_t id) {
  if (v == 0.0f) v = 0.0f;
  const uint32_t u = __float_as_uint(v);
  const uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  return (static_cast<unsigned long long>(ord) << 32) | static_cast<unsigned long long>(~id);
}

__device__ __forceinline__ float hs_unpack_val(unsigned long long key) {
  const uint32_t ord = static_cast<uint32_t>(key >> 32);
  const uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
  return __uint_as_float(u);
}

__device__ __forceinline__ uint32_t hs_unpack_id(unsigned long long key) {
  return ~static_cast<uint32_t>(key & 0xFFFFFFFFULL);
}

// Exact lane-local LBF11 8-weight decode into packed uint4 (zero bitplane shuffles, low register pressure).
__device__ __forceinline__ uint4 hs_lbf11_decode8_u4(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    uint64_t blk,
    uint32_t lane,
    uint32_t e_base) {
  const uint2 sm2 = tf_common::ld_u2_nc_evict_first(sm + blk * 256u + lane * 8u);
  const uint32_t* bp_blk = bp + blk * 24u;
  const uint32_t bits24 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(bp_blk) + lane))
      | (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint8_t*>(bp_blk + 16u) + lane)) << 16);

  const uint32_t m7 = bits24 & (bits24 >> 1) & (bits24 >> 2) & 0x00249249u;
  const uint32_t b24 = bits24 ^ (m7 * 7u);
  const uint32_t base_pair = (e_base << 7) | (e_base << 23);

  uint32_t b01 = ((sm2.x & 0x00800080u) << 8) | (sm2.x & 0x007F007Fu)
      | (base_pair + ((b24 & 0x000007u) << 7) + ((b24 & 0x000038u) << 20));
  uint32_t b23 = (sm2.x & 0x80008000u) | ((sm2.x >> 8) & 0x007F007Fu)
      | (base_pair + ((b24 & 0x0001C0u) << 1) + ((b24 & 0x000E00u) << 14));
  uint32_t b45 = ((sm2.y & 0x00800080u) << 8) | (sm2.y & 0x007F007Fu)
      | (base_pair + ((b24 & 0x007000u) >> 5) + ((b24 & 0x038000u) << 8));
  uint32_t b67 = (sm2.y & 0x80008000u) | ((sm2.y >> 8) & 0x007F007Fu)
      | (base_pair + ((b24 & 0x1C0000u) >> 11) + ((b24 & 0xE00000u) << 2));

  if (__ballot_sync(0xFFFFFFFFu, m7 != 0u) != 0u) {
    const uint32_t pfx = nc_warp_excl_scan_u32(__popc(m7), lane);
    if (m7 != 0u) {
      const uint8_t* ep = esc + static_cast<uint64_t>(__ldg(esc_off + blk)) + pfx;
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

__device__ __forceinline__ float hs_bf16_dot8(uint4 xv, uint4 wv, float acc) {
  const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
  const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
  const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
  const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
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

__device__ __forceinline__ float hs_exact_lbf11_row(
    const __nv_bfloat16* xr,
    const uint8_t* __restrict__ sm_lo, const uint32_t* __restrict__ bp_lo,
    const uint32_t* __restrict__ eo_lo, const uint8_t* __restrict__ es_lo, uint32_t eb_lo, uint32_t lo_N,
    const uint8_t* __restrict__ sm_hi, const uint32_t* __restrict__ bp_hi,
    const uint32_t* __restrict__ eo_hi, const uint8_t* __restrict__ es_hi, uint32_t eb_hi,
    uint32_t n, uint32_t G, uint32_t lane) {
  const bool in_lo = (n < lo_N);
  const uint8_t* sm = in_lo ? sm_lo : sm_hi;
  const uint32_t* bp = in_lo ? bp_lo : bp_hi;
  const uint32_t* eo = in_lo ? eo_lo : eo_hi;
  const uint8_t* es = in_lo ? es_lo : es_hi;
  const uint32_t eb = in_lo ? eb_lo : eb_hi;
  const uint64_t b_base = static_cast<uint64_t>(in_lo ? n : (n - lo_N)) * G;
  const uint4* xq = reinterpret_cast<const uint4*>(xr);
  float acc = 0.0f;
  for (uint32_t g = 0u; g < G; ++g) {
    const uint4 wv = hs_lbf11_decode8_u4(sm, bp, eo, es, b_base + g, lane, eb);
    acc = hs_bf16_dot8(xq[g * 32u + lane], wv, acc);
  }
  return nc_warp_sum(acc);
}

__device__ __forceinline__ float hs_exact_bf16_row(
    const __nv_bfloat16* xr,
    const __nv_bfloat16* __restrict__ w_lo, uint32_t lo_N,
    const __nv_bfloat16* __restrict__ w_hi,
    uint32_t n, uint32_t K, uint32_t lane) {
  const bool in_lo = (n < lo_N);
  const __nv_bfloat16* wr = (in_lo ? w_lo : w_hi) + static_cast<uint64_t>(in_lo ? n : (n - lo_N)) * K;
  const uint4* xq = reinterpret_cast<const uint4*>(xr);
  const uint4* wq = reinterpret_cast<const uint4*>(wr);
  const uint64_t pol = tf_common::ld_nc_evict_pol();
  if (K <= 768u) {
    const uint32_t blocks = K >> 3;
    float acc = 0.0f;
    if (lane < 8u) {
      for (uint32_t b = lane; b < blocks; b += 8u) {
        acc = hs_bf16_dot8(xq[b], tf_common::ld_nc_evict(wq + b, pol), acc);
      }
    }
    return nc_tree8(acc);
  }
  const uint32_t G = K >> 8;
  float acc = 0.0f;
  for (uint32_t g = 0u; g < G; ++g) {
    const uint32_t b = g * 32u + lane;
    acc = hs_bf16_dot8(xq[b], tf_common::ld_nc_evict(wq + b, pol), acc);
  }
  return nc_warp_sum(acc);
}

__device__ __forceinline__ double hs_warp_sum_d(double v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ void hs_pack_block_w8(
    const float (&w)[8], uint32_t lane, uint32_t sub_g,
    uint32_t* __restrict__ q4_dst, __half2* __restrict__ sb_dst,
    double& err_sq, double& w_sq, double& sq_sq, double& b_sq, bool& bad) {
  float lo = w[0], hi = w[0];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    if (!isfinite(w[e])) bad = true;
    lo = fminf(lo, w[e]);
    hi = fmaxf(hi, w[e]);
  }
  // Reduce min/max within the 8-lane (64-element) subgroup.
  lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, 1));
  lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, 2));
  lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, 4));
  hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, 1));
  hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, 2));
  hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, 4));

  const float sc_f = (hi > lo) ? ((hi - lo) * (1.0f / 15.0f)) : 0.0f;
  const __half2 sb = __floats2half2_rn(sc_f, lo);
  const float sc = __low2float(sb);
  const float bi = __high2float(sb);
  if (!isfinite(sc) || !isfinite(bi)) bad = true;

  uint32_t packed = 0u;
#pragma unroll
  for (uint32_t e = 0u; e < 8u; ++e) {
    uint32_t q = 0u;
    if (sc > 0.0f) {
      const float r = rintf((w[e] - bi) / sc);
      const float c = fminf(fmaxf(r, 0.0f), 15.0f);
      q = static_cast<uint32_t>(c);
    }
    packed |= (q << (e * 4u));
    const double wd = static_cast<double>(w[e]);
    const double sqd = static_cast<double>(sc) * static_cast<double>(q);
    const double bid = static_cast<double>(bi);
    const double diff = wd - (sqd + bid);
    err_sq += diff * diff;
    w_sq += wd * wd;
    sq_sq += sqd * sqd;
    b_sq += bid * bid;
  }
  *q4_dst = packed;
  if ((lane & 7u) == 0u) sb_dst[sub_g] = sb;
}

__device__ __forceinline__ float hs_finalize_err_norm(
    double err_sq, double w_sq, double sq_sq, double b_sq, bool bad, uint32_t K, float bound_scale) {
  const bool any_bad = (__ballot_sync(0xFFFFFFFFu, bad) != 0u);
  err_sq = hs_warp_sum_d(err_sq);
  w_sq = hs_warp_sum_d(w_sq);
  sq_sq = hs_warp_sum_d(sq_sq);
  b_sq = hs_warp_sum_d(b_sq);
  if (any_bad) return INFINITY;
  const double kd = static_cast<double>(K);
  const double u = 5.9604644775390625e-8; // 2^-24 (binary32 unit roundoff)
  const double g_k = (kd * u) / (1.0 - kd * u);
  const double g_exact = fmax(2.0 * g_k, 1e-3);
  const double n_q4 = 64.0 + 2.0 * (kd / 64.0) + 16.0;
  const double g_q4 = 2.0 * (n_q4 * u) / (1.0 - n_q4 * u);
  const double norm_inflate = 1.002;
  const double bound_floor = 1e-4;
  const double wn = sqrt(w_sq);
  if (!isfinite(wn) || wn > 1e9) return INFINITY;
  const double e = sqrt(err_sq) + g_exact * wn + g_q4 * (sqrt(sq_sq) + sqrt(b_sq));
  const double scaled = (norm_inflate * e + bound_floor) * static_cast<double>(bound_scale);
  float en = static_cast<float>(scaled);
  if (bound_scale >= 1.0f) en = nextafterf(en, INFINITY);
  return isfinite(en) ? en : INFINITY;
}

__device__ __forceinline__ float hs_q4_dot8_f(float4 x0, float4 x1, uint32_t qw) {
  float dq = 0.0f;
  dq = fmaf(x0.x, static_cast<float>(qw & 0xFu), dq);
  dq = fmaf(x0.y, static_cast<float>((qw >> 4) & 0xFu), dq);
  dq = fmaf(x0.z, static_cast<float>((qw >> 8) & 0xFu), dq);
  dq = fmaf(x0.w, static_cast<float>((qw >> 12) & 0xFu), dq);
  dq = fmaf(x1.x, static_cast<float>((qw >> 16) & 0xFu), dq);
  dq = fmaf(x1.y, static_cast<float>((qw >> 20) & 0xFu), dq);
  dq = fmaf(x1.z, static_cast<float>((qw >> 24) & 0xFu), dq);
  dq = fmaf(x1.w, static_cast<float>((qw >> 28) & 0xFu), dq);
  return dq;
}

__device__ __forceinline__ float hs_sum8_f(float4 x0, float4 x1) {
  return ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
}

} // namespace

// 1a. Pack LBF11 weight half [N, K] into 4-bit group-64 shadow proxy + FP64 Cauchy-Schwarz err_norm.
extern "C" __global__ void __launch_bounds__(128) nc_hs_pack_lbf11(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    uint32_t e_base,
    uint32_t N,
    uint32_t K,
    uint32_t dst_row_off,
    float bound_scale,
    uint32_t* __restrict__ q4_out,
    __half2* __restrict__ sb_out,
    float* __restrict__ err_norm_out) {
  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t sub_g = lane >> 3;
  const uint32_t n = blockIdx.x * 4u + sg;
  if (n >= N) return;
  const uint32_t G = K >> 8;
  const uint64_t b_base = static_cast<uint64_t>(n) * G;
  const uint64_t dst_row = static_cast<uint64_t>(dst_row_off + n);

  double err_sq = 0.0, w_sq = 0.0, sq_sq = 0.0, b_sq = 0.0;
  bool bad = false;
  for (uint32_t g = 0u; g < G; ++g) {
    const uint4 wv = hs_lbf11_decode8_u4(sm, bp, esc_off, esc, b_base + g, lane, e_base);
    const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
    const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
    float w[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
    hs_pack_block_w8(
        w, lane, sub_g,
        q4_out + (dst_row * G + g) * 32u + lane,
        sb_out + (dst_row * G + g) * 4u,
        err_sq, w_sq, sq_sq, b_sq, bad);
  }
  const float en = hs_finalize_err_norm(err_sq, w_sq, sq_sq, b_sq, bad, K, bound_scale);
  if (lane == 0u) err_norm_out[dst_row] = en;
}

// 1b. Pack BF16 weight half [N, K] into 4-bit group-64 shadow proxy + FP64 Cauchy-Schwarz err_norm.
extern "C" __global__ void __launch_bounds__(128) nc_hs_pack_bf16(
    const __nv_bfloat16* __restrict__ W,
    uint32_t N,
    uint32_t K,
    uint32_t dst_row_off,
    float bound_scale,
    uint32_t* __restrict__ q4_out,
    __half2* __restrict__ sb_out,
    float* __restrict__ err_norm_out) {
  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t sub_g = lane >> 3;
  const uint32_t n = blockIdx.x * 4u + sg;
  if (n >= N) return;
  const uint32_t G = K >> 8;
  const uint4* wq = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n) * K);
  const uint64_t dst_row = static_cast<uint64_t>(dst_row_off + n);

  double err_sq = 0.0, w_sq = 0.0, sq_sq = 0.0, b_sq = 0.0;
  bool bad = false;
  for (uint32_t g = 0u; g < G; ++g) {
    const uint4 wv = __ldg(wq + g * 32u + lane);
    const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
    const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
    float w[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
    hs_pack_block_w8(
        w, lane, sub_g,
        q4_out + (dst_row * G + g) * 32u + lane,
        sb_out + (dst_row * G + g) * 4u,
        err_sq, w_sq, sq_sq, b_sq, bad);
  }
  const float en = hs_finalize_err_norm(err_sq, w_sq, sq_sq, b_sq, bad, K, bound_scale);
  if (lane == 0u) err_norm_out[dst_row] = en;
}

// 2. Compute outward-rounded row L2 norm x_norm[r] = sqrt_ru(sum x_k^2) and reset step metadata.
extern "C" __global__ void __launch_bounds__(256) nc_hs_xnorm(
    const __nv_bfloat16* X,
    uint32_t K,
    uint32_t x_stride,
    uint32_t rows,
    float* __restrict__ x_norm,
    uint32_t* __restrict__ row_fallback,
    uint32_t* __restrict__ fallback_any,
    uint32_t* __restrict__ ucount,
    unsigned long long* __restrict__ best_u64,
    uint32_t* __restrict__ sample_cnt) {
  qmm_frag::grid_launch();
  __shared__ double s_sq[8];
  __shared__ uint32_t s_bad;
  const uint32_t r = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  qmm_frag::grid_wait();
  if (r == 0u && tid == 0u) {
    *fallback_any = 0u;
    *ucount = 0u;
  }
  if (r >= rows) return;
  if (tid == 0u) {
    s_bad = 0u;
    best_u64[r] = 0ULL;
    if (sample_cnt != nullptr) sample_cnt[r] = 0u;
  }
  __syncthreads();

  const uint4* xq = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(r) * x_stride);
  const uint32_t vecs = K >> 3;
  double sq = 0.0;
  uint32_t bad = 0u;
  for (uint32_t i = tid; i < vecs; i += 256u) {
    const uint4 xv = xq[i];
    const float4 a = nc_bf16x4(make_uint2(xv.x, xv.y));
    const float4 b = nc_bf16x4(make_uint2(xv.z, xv.w));
    if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(a.z) || !isfinite(a.w) ||
        !isfinite(b.x) || !isfinite(b.y) || !isfinite(b.z) || !isfinite(b.w)) {
      bad = 1u;
    }
    const double ax = static_cast<double>(a.x), ay = static_cast<double>(a.y);
    const double az = static_cast<double>(a.z), aw = static_cast<double>(a.w);
    const double bx = static_cast<double>(b.x), by = static_cast<double>(b.y);
    const double bz = static_cast<double>(b.z), bw = static_cast<double>(b.w);
    sq = __dadd_ru(sq, __dmul_ru(ax, ax));
    sq = __dadd_ru(sq, __dmul_ru(ay, ay));
    sq = __dadd_ru(sq, __dmul_ru(az, az));
    sq = __dadd_ru(sq, __dmul_ru(aw, aw));
    sq = __dadd_ru(sq, __dmul_ru(bx, bx));
    sq = __dadd_ru(sq, __dmul_ru(by, by));
    sq = __dadd_ru(sq, __dmul_ru(bz, bz));
    sq = __dadd_ru(sq, __dmul_ru(bw, bw));
  }
  if (bad) atomicOr(&s_bad, 1u);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq = __dadd_ru(sq, __shfl_down_sync(0xFFFFFFFFu, sq, off));
  }
  if ((tid & 31u) == 0u) s_sq[tid >> 5] = sq;
  __syncthreads();
  if (tid == 0u) {
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot = __dadd_ru(tot, s_sq[w]);
    const float xn = __double2float_ru(__dsqrt_ru(tot));
    const uint32_t fb = (s_bad != 0u || !isfinite(xn) || (tot > 0.0 && xn < 0x1.0p-105f)) ? 1u : 0u;
    x_norm[r] = fb ? INFINITY : xn;
    row_fallback[r] = fb;
    if (fb) atomicOr(fallback_any, 1u);
  }
}
