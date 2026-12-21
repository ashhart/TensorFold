#include <metal_stdlib>
using namespace metal;

struct HiRotArgs {
  uint rows, cols, rot_width, has_signs;
};

struct HiLinearArgs {
  uint rows, n, k, tier, scale_mode, ldy, col_off, pad2;
};

// Exact normalized Sylvester FWHT over rot_width in 128..4096 (128 threads per row/block).
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_rot_x(
    const device bfloat* X     [[buffer(0)]],
    const device float* signsR [[buffer(1)]],
    device float* X_rot        [[buffer(2)]],
    constant HiRotArgs& a      [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]])
{
  const uint rw = a.rot_width;
  const uint blk = tgid.x;
  const uint row = tgid.y;
  const uint c0 = blk * rw;
  if (row >= a.rows || c0 >= a.cols) return;

  const device bfloat* src = X + ulong(row) * ulong(a.cols) + c0;
  device float* dst = X_rot + ulong(row) * ulong(a.cols) + c0;

  if (rw <= 1u) {
    for (uint i = tid; i < a.cols; i += 128u) {
      dst[i] = float(src[i]);
    }
    return;
  }

  threadgroup float tg[4096];
  const device float* sr = signsR + c0;
  for (uint i = tid; i < rw; i += 128u) {
    float v = float(src[i]);
    tg[i] = (a.has_signs != 0u) ? (v * sr[i]) : v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint half_w = rw >> 1u;
  for (uint len = 1u; len < rw; len <<= 1u) {
    const uint mask = len - 1u;
    for (uint p = tid; p < half_w; p += 128u) {
      const uint g = p / len;
      const uint o = p & mask;
      const uint i0 = (g * (len << 1u)) + o;
      const uint i1 = i0 + len;
      const float x0 = tg[i0];
      const float x1 = tg[i1];
      tg[i0] = x0 + x1;
      tg[i1] = x0 - x1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float inv_sq = rsqrt(float(rw));
  for (uint i = tid; i < rw; i += 128u) {
    dst[i] = tg[i] * inv_sq;
  }
}

// Precomputed 16x16 = 256-byte exact table for HSQ4-Gauss-G16 (0 multiplies, 0 branches, 0-ULP)
constant char SIOQ_HSQ4_G16_TAB[256] = {
    -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
   -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
   -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
   -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
   -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
   -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
   -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
   -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
   -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
   -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
   -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
   -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
  -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
  -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
  -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
  -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
};

// Zero-alloca Family H linear: HI8/HSQ4/HI6/HI4 -> BF16 Y[rows,N], BM=8 with identical FMA order.
template <uint RN>
__attribute__((always_inline)) inline void q4_hi_accum_rn(
    const device float* X_rot, ulong row0, uint K, uint k0, uint cnt,
    float4 w4, bool is_row_sc, float sc_b, thread float4& al, thread float4& ah)
{
  #define Q4_HI_ACC_M(M, ACC) do { \
    const float4 x4 = *(const device float4*)(X_rot + ulong(row0 + M) * ulong(K) + k0); \
    const float d = dot(w4, x4); \
    ACC = is_row_sc ? (ACC + d) : fma(d, sc_b, ACC); \
  } while (0)
  Q4_HI_ACC_M(0u, al.x);
  if (RN >= 2u && 1u < cnt) Q4_HI_ACC_M(1u, al.y);
  if (RN >= 4u && 2u < cnt) Q4_HI_ACC_M(2u, al.z);
  if (RN >= 4u && 3u < cnt) Q4_HI_ACC_M(3u, al.w);
  if (RN >= 8u && 4u < cnt) Q4_HI_ACC_M(4u, ah.x);
  if (RN >= 8u && 5u < cnt) Q4_HI_ACC_M(5u, ah.y);
  if (RN >= 8u && 6u < cnt) Q4_HI_ACC_M(6u, ah.z);
  if (RN >= 8u && 7u < cnt) Q4_HI_ACC_M(7u, ah.w);
  #undef Q4_HI_ACC_M
}

template <uint RN>
__attribute__((always_inline)) inline void q4_hi_store_rn(
    device bfloat* Y, ulong row0, uint ldy, uint col_off, uint out_r, uint cnt,
    bool is_row_sc, float rsc, uint lane, float4 al, float4 ah)
{
  #define Q4_HI_ST_M(M, ACC) do { \
    float sum = simd_sum(ACC); \
    if (is_row_sc) sum *= rsc; \
    if (lane == 0u) Y[ulong(row0 + M) * ulong(ldy) + ulong(col_off) + out_r] = bfloat(sum); \
  } while (0)
  Q4_HI_ST_M(0u, al.x);
  if (RN >= 2u && 1u < cnt) Q4_HI_ST_M(1u, al.y);
  if (RN >= 4u && 2u < cnt) Q4_HI_ST_M(2u, al.z);
  if (RN >= 4u && 3u < cnt) Q4_HI_ST_M(3u, al.w);
  if (RN >= 8u && 4u < cnt) Q4_HI_ST_M(4u, ah.x);
  if (RN >= 8u && 5u < cnt) Q4_HI_ST_M(5u, ah.y);
  if (RN >= 8u && 6u < cnt) Q4_HI_ST_M(6u, ah.z);
  if (RN >= 8u && 7u < cnt) Q4_HI_ST_M(7u, ah.w);
  #undef Q4_HI_ST_M
}

template <uint RN>
__attribute__((always_inline)) inline void q4_hi_linear_rn(
    const device float* X_rot,
    const device uchar* W_data,
    const device uchar* W_sc,
    device bfloat* Y,
    constant HiLinearArgs& a,
    uint out_r, uint row0, uint cnt, uint lane)
{
  const uint K = a.k;
  const uint k_blocks = K >> 7u;
  const device half* super_f16 = (const device half*)W_sc;
  float4 al = float4(0.0f), ah = float4(0.0f);

  if (a.tier == 17u) {
    const device char* w_row = ((const device char*)W_data) + ulong(out_r) * ulong(K);
    const bool is_row_sc = (a.scale_mode == 11u);
    for (uint b = 0u; b < k_blocks; ++b) {
      const uint k0 = b * 128u + lane * 4u;
      const float4 w4 = float4(*(const device char4*)(w_row + k0));
      const float sc_b = is_row_sc ? 1.0f : float(super_f16[ulong(out_r) * ulong(k_blocks) + b]);
      q4_hi_accum_rn<RN>(X_rot, row0, K, k0, cnt, w4, is_row_sc, sc_b, al, ah);
    }
    const float rsc = is_row_sc ? float(super_f16[out_r]) : 1.0f;
    q4_hi_store_rn<RN>(Y, row0, a.ldy, a.col_off, out_r, cnt, is_row_sc, rsc, lane, al, ah);
  } else if (a.tier == 23u) {
    const ulong lo_bytes = ulong(K >> 1u);
    const ulong row_stride = lo_bytes + ulong(K >> 2u);
    const device uchar* lo4 = W_data + ulong(out_r) * row_stride;
    const device uchar* hi2 = lo4 + lo_bytes;
    const bool is_lut64 = (a.scale_mode == 22u);
    const bool is_row_sc = (a.scale_mode == 11u);
    const device char* lut64 = (const device char*)W_sc;
    const device half* blk_sc = is_lut64 ? (const device half*)(W_sc + 64ul) : super_f16;
    for (uint b = 0u; b < k_blocks; ++b) {
      const uint k0 = b * 128u + lane * 4u;
      const uint lo16 = uint(*(const device ushort*)(lo4 + (k0 >> 1u)));
      const uchar h = hi2[k0 >> 2u];
      const uint u0 = (lo16 & 0x0Fu) | ((uint(h >> 0u) & 3u) << 4u);
      const uint u1 = ((lo16 >> 4u) & 0x0Fu) | ((uint(h >> 2u) & 3u) << 4u);
      const uint u2 = ((lo16 >> 8u) & 0x0Fu) | ((uint(h >> 4u) & 3u) << 4u);
      const uint u3 = ((lo16 >> 12u) & 0x0Fu) | ((uint(h >> 6u) & 3u) << 4u);
      const float4 w4 = is_lut64
          ? float4(float(lut64[u0]), float(lut64[u1]), float(lut64[u2]), float(lut64[u3]))
          : float4(
                float(char(((u0 & 0x3Fu) << 2u) ^ 0x80u)),
                float(char(((u1 & 0x3Fu) << 2u) ^ 0x80u)),
                float(char(((u2 & 0x3Fu) << 2u) ^ 0x80u)),
                float(char(((u3 & 0x3Fu) << 2u) ^ 0x80u)));
      const float sc_b = is_row_sc ? 1.0f : float(blk_sc[ulong(out_r) * ulong(k_blocks) + b]);
      q4_hi_accum_rn<RN>(X_rot, row0, K, k0, cnt, w4, is_row_sc, sc_b, al, ah);
    }
    const float rsc = is_row_sc ? float(super_f16[out_r]) : 1.0f;
    q4_hi_store_rn<RN>(Y, row0, a.ldy, a.col_off, out_r, cnt, is_row_sc, rsc, lane, al, ah);
  } else if (a.tier == 18u) {
    const device uchar* sub_base = W_sc + ulong(a.n) * 2ul;
    const device uchar* rcodes = W_data + ulong(out_r) * ulong(K >> 1u);
    const device uchar* rsubs  = sub_base + ulong(out_r) * ulong(K >> 5u);
    if (a.scale_mode == 14u) {
      for (uint b = 0u; b < k_blocks; ++b) {
        const uint k0 = b * 128u + lane * 4u;
        const uint g8 = k0 >> 3u;
        const uchar sp = rsubs[g8 >> 2u];
        const uint cg = (uint(sp) >> ((g8 & 3u) * 2u)) & 3u;
        const int mult = 2 * (4 - int(cg));
        const uint lo16 = uint(*(const device ushort*)(rcodes + (k0 >> 1u)));
        const float4 w4 = float4(
            float((2 * int(lo16 & 0x0Fu) - 15) * mult),
            float((2 * int((lo16 >> 4u) & 0x0Fu) - 15) * mult),
            float((2 * int((lo16 >> 8u) & 0x0Fu) - 15) * mult),
            float((2 * int((lo16 >> 12u) & 0x0Fu) - 15) * mult));
        q4_hi_accum_rn<RN>(X_rot, row0, K, k0, cnt, w4, true, 1.0f, al, ah);
      }
    } else {
      for (uint b = 0u; b < k_blocks; ++b) {
        const uint k0 = b * 128u + lane * 4u;
        const uint sg = k0 >> 4u;
        const uchar sb = rsubs[sg >> 1u];
        const uint m_off = uint(((sg & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
        const constant char* rl = SIOQ_HSQ4_G16_TAB + m_off;
        const uint lo16 = uint(*(const device ushort*)(rcodes + (k0 >> 1u)));
        const float4 w4 = float4(
            float(rl[lo16 & 0x0Fu]), float(rl[(lo16 >> 4u) & 0x0Fu]),
            float(rl[(lo16 >> 8u) & 0x0Fu]), float(rl[(lo16 >> 12u) & 0x0Fu]));
        q4_hi_accum_rn<RN>(X_rot, row0, K, k0, cnt, w4, true, 1.0f, al, ah);
      }
    }
    const float rsc = float(super_f16[out_r]);
    q4_hi_store_rn<RN>(Y, row0, a.ldy, a.col_off, out_r, cnt, true, rsc, lane, al, ah);
  } else {
    const bool is_row_sc = (a.scale_mode == 15u);
    const ulong sup_count = is_row_sc ? ulong(a.n) : (ulong(a.n) * ulong(k_blocks));
    const device uchar* sub_base = W_sc + sup_count * 2ul;
    const device uchar* rcodes = W_data + ulong(out_r) * ulong(K >> 1u);
    const device uchar* rsubs  = sub_base + ulong(out_r) * ulong(K >> 5u);
    for (uint b = 0u; b < k_blocks; ++b) {
      const uint k0 = b * 128u + lane * 4u;
      const uint sg = k0 >> 4u;
      const uchar sb = rsubs[sg >> 1u];
      const int mv = int(((sg & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) + 1;
      const uint lo16 = uint(*(const device ushort*)(rcodes + (k0 >> 1u)));
      const float4 w4 = float4(
          float(clamp(int(lo16 & 0x0Fu) - 8, -7, 7) * mv),
          float(clamp(int((lo16 >> 4u) & 0x0Fu) - 8, -7, 7) * mv),
          float(clamp(int((lo16 >> 8u) & 0x0Fu) - 8, -7, 7) * mv),
          float(clamp(int((lo16 >> 12u) & 0x0Fu) - 8, -7, 7) * mv));
      const float sc_b = is_row_sc ? 1.0f : float(super_f16[ulong(out_r) * ulong(k_blocks) + b]);
      q4_hi_accum_rn<RN>(X_rot, row0, K, k0, cnt, w4, is_row_sc, sc_b, al, ah);
    }
    const float rsc = is_row_sc ? float(super_f16[out_r]) : 1.0f;
    q4_hi_store_rn<RN>(Y, row0, a.ldy, a.col_off, out_r, cnt, is_row_sc, rsc, lane, al, ah);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_linear_bf16(
    const device float* X_rot  [[buffer(0)]],
    const device uchar* W_data [[buffer(1)]],
    const device uchar* W_sc   [[buffer(2)]],
    device bfloat* Y           [[buffer(3)]],
    constant HiLinearArgs& a   [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]])
{
  const uint out_r = tgid.x * 4u + sgi;
  const uint row0  = tgid.y * 8u;
  if (out_r >= a.n || row0 >= a.rows) return;
  const uint cnt = min(8u, a.rows - row0);
  if (cnt == 1u) {
    q4_hi_linear_rn<1u>(X_rot, W_data, W_sc, Y, a, out_r, row0, cnt, lane);
  } else if (cnt <= 2u) {
    q4_hi_linear_rn<2u>(X_rot, W_data, W_sc, Y, a, out_r, row0, cnt, lane);
  } else if (cnt <= 4u) {
    q4_hi_linear_rn<4u>(X_rot, W_data, W_sc, Y, a, out_r, row0, cnt, lane);
  } else {
    q4_hi_linear_rn<8u>(X_rot, W_data, W_sc, Y, a, out_r, row0, cnt, lane);
  }
}
