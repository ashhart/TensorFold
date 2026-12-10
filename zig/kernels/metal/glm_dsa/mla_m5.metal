// M5 NAX tensor-unit FlashMLA attend kernels for GLM-5.3 (inlines ../nax.h).
#include "../nax.h"
#pragma METAL fp contract(off)
using namespace metal;

constant constexpr uint M5_LAT = 512u, M5_ROPE = 64u, M5_NOPE = 192u, M5_KEY = 576u, M5_QK = 256u;
constant constexpr uint M5_IH = 32u, M5_ID = 128u, M5_IROPE = 64u;
constant constexpr uint M5_SPLITS = 16u;
constant constexpr ulong M5_FP8_KEY_BYTES = 648ul;
constant constexpr ulong M5_FP8_IDX_BYTES = 132ul;

struct M5MlaRow {
  uint slot, pos, list, nkeys;
};

struct M5MlaArgs {
  uint rows, heads, head0, slot_keys;
  uint proj_stride, q_stride, kvb_bf16, kvb_in_blocks;
  float eps, scale;
  uint kv_fp8, pad1;
  ulong kvb, kvb_scale;
};

struct M5IndexArgs {
  uint rows, slot_keys, proj_stride, k_col;
  uint w_col, q_stride, score_stride, kv_fp8;
  float eps, key_scale, head_scale, pad1;
};

inline half4 m5_e4m3_4_half(uint q) {
  const uint lo = ((q & 0x007F007Fu) << 7) | ((q & 0x00800080u) << 8);
  const uint q8 = q >> 8;
  const uint hi = ((q8 & 0x007F007Fu) << 7) | ((q8 & 0x00800080u) << 8);
  const half2 p0 = as_type<half2>(lo);
  const half2 p1 = as_type<half2>(hi);
  return half4(p0.x, p1.x, p0.y, p1.y);
}

inline float2 m5_rope(float x0, float x1, uint pos, const device float* inv, uint i) {
  const float a = float(pos) * inv[i];
  const float c = precise::cos(a), s = precise::sin(a);
  return float2(fma(x0, c, -(x1 * s)), fma(x1, c, x0 * s));
}

inline uint2 m5_split(uint n, uint s) {
  const uint span = 128u * ((n + 128u * M5_SPLITS - 1u) / (128u * M5_SPLITS));
  return uint2(min(s * span, n), min((s + 1u) * span, n));
}

// 1. M5 NAX FlashMLA attend: 32 heads x 1 row per TG (8 simdgroups, 64 latent dims each; split or direct output).
template <bool SPLIT, bool Q_BF16 = false>
inline void glm_mla_attend_m5_impl(
    const device uchar* qlat_raw, const device float* qrope,
    const device M5MlaRow* rows, const device uint* keys,
    const device uchar* cache, constant M5MlaArgs& a,
    device float* dst_buf,
    uint3 tg, uint tid, uint sg, uint lane,
    threadgroup uint* smem, threadgroup bfloat* K_rope, threadgroup bfloat* P_tile,
    threadgroup float* m_tg, threadgroup float* l_tg, threadgroup float* corr_tg) {
  const uint h0 = tg.x * 32u;
  const uint s = SPLIT ? tg.y : 0u;
  const uint r = SPLIT ? tg.z : tg.y;
  if (h0 >= a.heads || r >= a.rows) return;
  const M5MlaRow row = rows[r];
  const uint2 span = SPLIT ? m5_split(row.nkeys, s) : uint2(0u, row.nkeys);
  if (span.x >= span.y) return;

  threadgroup bfloat* K_lat = reinterpret_cast<threadgroup bfloat*>(smem);
  threadgroup float* S_part = reinterpret_cast<threadgroup float*>(smem);

  if (tid < 32u) {
    m_tg[tid] = -INFINITY;
    l_tg[tid] = 0.0f;
  }

  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint c_sg = sg * 64u;
  const uint h_lim = min(32u, a.heads - h0);
  const uint h_lim0 = min(16u, h_lim);
  const uint h_lim1 = (h_lim > 16u) ? (h_lim - 16u) : 0u;

  const device float* qlat_f32 = reinterpret_cast<const device float*>(qlat_raw);
  const device bfloat* qlat_bf16 = reinterpret_cast<const device bfloat*>(qlat_raw);
  const device float* q0_base = qlat_f32 + (ulong(r) * a.heads + h0) * M5_LAT + c_sg;
  const device float* q1_base = qlat_f32 + (ulong(r) * a.heads + h0 + 16u) * M5_LAT + c_sg;
  const device bfloat* q0_bf_base = qlat_bf16 + (ulong(r) * a.heads + h0) * M5_LAT + c_sg;
  const device bfloat* q1_bf_base = qlat_bf16 + (ulong(r) * a.heads + h0 + 16u) * M5_LAT + c_sg;
  const device float* qr0_base = qrope + (ulong(r) * a.heads + h0) * M5_ROPE;
  const device float* qr1_base = qrope + (ulong(r) * a.heads + h0 + 16u) * M5_ROPE;
  const bool q0_hi_ok = (hy + 8u) < h_lim0;
  const bool q0_lo_ok = hy < h_lim0;
  const bool q1_hi_ok = (hy + 8u) < h_lim1;
  const bool q1_lo_ok = hy < h_lim1;
  const device float* q0_r0 = q0_base + ulong(hy) * M5_LAT + hx;
  const device float* q0_r1 = q0_base + ulong(hy + 8u) * M5_LAT + hx;
  const device float* q1_r0 = q1_base + ulong(hy) * M5_LAT + hx;
  const device float* q1_r1 = q1_base + ulong(hy + 8u) * M5_LAT + hx;
  const device bfloat* q0_bf_r0 = q0_bf_base + ulong(hy) * M5_LAT + hx;
  const device bfloat* q0_bf_r1 = q0_bf_base + ulong(hy + 8u) * M5_LAT + hx;
  const device bfloat* q1_bf_r0 = q1_bf_base + ulong(hy) * M5_LAT + hx;
  const device bfloat* q1_bf_r1 = q1_bf_base + ulong(hy + 8u) * M5_LAT + hx;

  // Output accumulators: 2 head-halves x 2 col-tiles of (16x32) = 32 heads x 64 dims per simdgroup.
  tfp::frag<float> o0_lo[2], o0_hi[2], o1_lo[2], o1_hi[2];
  TF_UNROLL
  for (uint ct = 0u; ct < 2u; ++ct) {
    o0_lo[ct] = tfp::frag<float>(0.0f);
    o0_hi[ct] = tfp::frag<float>(0.0f);
    o1_lo[ct] = tfp::frag<float>(0.0f);
    o1_hi[ct] = tfp::frag<float>(0.0f);
  }

  const device uchar* cache_fp8 = cache + ulong(row.slot) * a.slot_keys * M5_FP8_KEY_BYTES;
  const device bfloat* cache_bf16 = reinterpret_cast<const device bfloat*>(cache) + ulong(row.slot) * a.slot_keys * M5_KEY;
  const uint k_sub = tid >> 7;
  const uint t128 = tid & 127u;
  const uint scale_idx = t128 >> 5;

  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint j0 = span.x; j0 < span.y; j0 += 16u) {
    const uint nb = min(16u, span.y - j0);

    // 1. Load & decode up to 16 keys (2 keys/step) into K_lat[16][512] and K_rope[16][64].
    for (uint k2 = 0u; k2 < 16u; k2 += 2u) {
      const uint k = k2 + k_sub;
      if (k < nb) {
        const uint kid = keys[row.list + j0 + k];
        if (a.kv_fp8 == 0u) {
          const device bfloat* kp = cache_bf16 + ulong(kid) * M5_KEY;
          *reinterpret_cast<threadgroup bfloat4*>(K_lat + k * 512u + 4u * t128) =
              *reinterpret_cast<const device bfloat4*>(kp + 4u * t128);
          if (t128 < 16u) {
            *reinterpret_cast<threadgroup bfloat4*>(K_rope + k * 64u + 4u * t128) =
                *reinterpret_cast<const device bfloat4*>(kp + M5_LAT + 4u * t128);
          }
        } else {
          const device uchar* kp = cache_fp8 + ulong(kid) * M5_FP8_KEY_BYTES;
          const half ksc = reinterpret_cast<const device half*>(kp + 512)[scale_idx];
          const uint q4 = *reinterpret_cast<const device uint*>(kp + 4u * t128);
          const half4 hv = m5_e4m3_4_half(q4) * half4(ksc);
          *reinterpret_cast<threadgroup bfloat4*>(K_lat + k * 512u + 4u * t128) = bfloat4(hv);
          if (t128 < 16u) {
            const device bfloat* rk = reinterpret_cast<const device bfloat*>(kp + 520);
            *reinterpret_cast<threadgroup bfloat4*>(K_rope + k * 64u + 4u * t128) =
                *reinterpret_cast<const device bfloat4*>(rk + 4u * t128);
          }
        }
      } else {
        *reinterpret_cast<threadgroup bfloat4*>(K_lat + k * 512u + 4u * t128) = bfloat4(bfloat(0.0f));
        if (t128 < 16u) {
          *reinterpret_cast<threadgroup bfloat4*>(K_rope + k * 64u + 4u * t128) = bfloat4(bfloat(0.0f));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 1: K_lat & K_rope ready

    // 2. Full-width NAX QK^T: keep v[0..3] in registers to reuse directly in PV (zero double-load of K_lat).
    tfp::frag<float> s_lo = tfp::frag<float>(0.0f);
    tfp::frag<float> s_hi = tfp::frag<float>(0.0f);
    const bfloat4 bz = bfloat4(bfloat(0.0f));
    tfp::frag<bfloat> v[4];
    TF_UNROLL
    for (uint k16 = 0u; k16 < 4u; ++k16) {
      const uint off = 16u * k16;
      tfp::frag_get_tg(v[k16], K_lat, 512, 0, int(c_sg + off), home);
      bfloat4 a0, a1, b0, b1;
      if (Q_BF16) {
        a0 = q0_lo_ok ? *reinterpret_cast<const device bfloat4*>(q0_bf_r0 + off) : bz;
        a1 = q0_hi_ok ? *reinterpret_cast<const device bfloat4*>(q0_bf_r1 + off) : bz;
        b0 = q1_lo_ok ? *reinterpret_cast<const device bfloat4*>(q1_bf_r0 + off) : bz;
        b1 = q1_hi_ok ? *reinterpret_cast<const device bfloat4*>(q1_bf_r1 + off) : bz;
      } else {
        a0 = q0_lo_ok ? bfloat4(*reinterpret_cast<const device float4*>(q0_r0 + off)) : bz;
        a1 = q0_hi_ok ? bfloat4(*reinterpret_cast<const device float4*>(q0_r1 + off)) : bz;
        b0 = q1_lo_ok ? bfloat4(*reinterpret_cast<const device float4*>(q1_r0 + off)) : bz;
        b1 = q1_hi_ok ? bfloat4(*reinterpret_cast<const device float4*>(q1_r1 + off)) : bz;
      }
      tfp::mma_16x32<false, true>(s_lo, s_hi, v[k16], tfp::frag<bfloat>(a0, a1), tfp::frag<bfloat>(b0, b1));
    }
    if (sg < 4u) {
      const uint rc = sg * 16u;
      tfp::frag<bfloat> krf, qr0, qr1;
      tfp::frag_get_tg(krf, K_rope, 64, 0, int(rc), home);
      tfp::frag_get_in(qr0, qr0_base + rc, int(M5_ROPE), 0, 0, home, int(h_lim0), 16);
      if (h_lim1 > 0u) {
        tfp::frag_get_in(qr1, qr1_base + rc, int(M5_ROPE), 0, 0, home, int(h_lim1), 16);
      } else {
        qr1 = tfp::frag<bfloat>(bfloat(0.0f));
      }
      tfp::mma_16x32<false, true>(s_lo, s_hi, krf, qr0, qr1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 2: all reads of K_lat finished -> reuse smem for S_part

    // 3. Write both head halves (32 heads x 16 keys) transposed into S_part[sg][32][16].
    threadgroup float* sp = S_part + sg * 512u;
    TF_UNROLL
    for (short e = 0; e < 8; ++e) {
      const uint kk = hy + uint(e >> 2) * 8u;
      const uint hh = hx + uint(e & 3);
      sp[hh * 16u + kk] = s_lo[e];
      sp[(16u + hh) * 16u + kk] = s_hi[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 3: S_part ready

    // 4. Online softmax for all 32 heads simultaneously (8 consecutive lanes/head -> 3 shuffles, 2 keys/lane).
    {
      const uint hh = tid >> 3; // 0..31
      const uint kk = tid & 7u; // 0..7
      const uint off0 = hh * 16u + kk;
      const uint off1 = off0 + 8u;
      const float raw0 = S_part[0u * 512u + off0] + S_part[1u * 512u + off0] +
                         S_part[2u * 512u + off0] + S_part[3u * 512u + off0] +
                         S_part[4u * 512u + off0] + S_part[5u * 512u + off0] +
                         S_part[6u * 512u + off0] + S_part[7u * 512u + off0];
      const float raw1 = S_part[0u * 512u + off1] + S_part[1u * 512u + off1] +
                         S_part[2u * 512u + off1] + S_part[3u * 512u + off1] +
                         S_part[4u * 512u + off1] + S_part[5u * 512u + off1] +
                         S_part[6u * 512u + off1] + S_part[7u * 512u + off1];
      const float sc0 = (kk < nb) ? (raw0 * a.scale) : -INFINITY;
      const float sc1 = ((kk + 8u) < nb) ? (raw1 * a.scale) : -INFINITY;
      float bmax = max(sc0, sc1);
      bmax = max(bmax, simd_shuffle_xor(bmax, 4));
      bmax = max(bmax, simd_shuffle_xor(bmax, 2));
      bmax = max(bmax, simd_shuffle_xor(bmax, 1));
      const float m_old = m_tg[hh];
      const float m_new = max(m_old, bmax);
      const float corr = (m_old == -INFINITY) ? 0.0f : precise::exp(m_old - m_new);
      const float p0 = (kk < nb) ? precise::exp(sc0 - m_new) : 0.0f;
      const float p1 = ((kk + 8u) < nb) ? precise::exp(sc1 - m_new) : 0.0f;
      float bsum = p0 + p1;
      bsum += simd_shuffle_xor(bsum, 4);
      bsum += simd_shuffle_xor(bsum, 2);
      bsum += simd_shuffle_xor(bsum, 1);
      P_tile[off0] = bfloat(p0);
      P_tile[off1] = bfloat(p1);
      if (kk == 0u) {
        m_tg[hh] = m_new;
        l_tg[hh] = fma(l_tg[hh], corr, bsum);
        corr_tg[hh] = corr;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 4: P_tile & corr_tg ready; smem free for next K_lat!

    // 5. Rescale O and accumulate PV for both head halves using P_tile and v[0..3] in registers.
    {
      const float c0_h = corr_tg[hy];
      const float c1_h = corr_tg[hy + 8u];
      TF_UNROLL
      for (uint ct = 0u; ct < 2u; ++ct) {
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          o0_lo[ct][e] *= c0_h;
          o0_hi[ct][e] *= c0_h;
          o0_lo[ct][4 + e] *= c1_h;
          o0_hi[ct][4 + e] *= c1_h;
        }
      }
      tfp::frag<bfloat> pf0;
      tfp::frag_get_tg(pf0, P_tile, 16, 0, 0, home);
      tfp::mma_16x32<false, false>(o0_lo[0], o0_hi[0], pf0, v[0], v[1]);
      tfp::mma_16x32<false, false>(o0_lo[1], o0_hi[1], pf0, v[2], v[3]);
    }
    if (h_lim1 > 0u) {
      const float c0_h = corr_tg[16u + hy];
      const float c1_h = corr_tg[16u + hy + 8u];
      TF_UNROLL
      for (uint ct = 0u; ct < 2u; ++ct) {
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          o1_lo[ct][e] *= c0_h;
          o1_hi[ct][e] *= c0_h;
          o1_lo[ct][4 + e] *= c1_h;
          o1_hi[ct][4 + e] *= c1_h;
        }
      }
      tfp::frag<bfloat> pf1;
      tfp::frag_get_tg(pf1, P_tile, 16, 16, 0, home);
      tfp::mma_16x32<false, false>(o1_lo[0], o1_hi[0], pf1, v[0], v[1]);
      tfp::mma_16x32<false, false>(o1_lo[1], o1_hi[1], pf1, v[2], v[3]);
    }
  }

  // 6. Store output: either split partials (m, l, o[512]) for glm_mla_merge, or normalized olat directly.
  const uint hh0 = hy, hh1 = hy + 8u;
  if (SPLIT) {
    if (tid < h_lim) {
      device float* out = dst_buf + ((ulong(r) * a.heads + h0 + tid) * M5_SPLITS + s) * (M5_LAT + 2u);
      out[0] = m_tg[tid];
      out[1] = l_tg[tid];
    }
    if (hh0 < h_lim0) {
      device float* out0 = dst_buf + ((ulong(r) * a.heads + h0 + hh0) * M5_SPLITS + s) * (M5_LAT + 2u) + 2u + c_sg;
      TF_UNROLL
      for (uint ct = 0u; ct < 2u; ++ct) {
        out0[32u * ct + hx + 0u] = o0_lo[ct][0]; out0[32u * ct + hx + 1u] = o0_lo[ct][1];
        out0[32u * ct + hx + 2u] = o0_lo[ct][2]; out0[32u * ct + hx + 3u] = o0_lo[ct][3];
        out0[32u * ct + 16u + hx + 0u] = o0_hi[ct][0]; out0[32u * ct + 16u + hx + 1u] = o0_hi[ct][1];
        out0[32u * ct + 16u + hx + 2u] = o0_hi[ct][2]; out0[32u * ct + 16u + hx + 3u] = o0_hi[ct][3];
      }
    }
    if (hh1 < h_lim0) {
      device float* out1 = dst_buf + ((ulong(r) * a.heads + h0 + hh1) * M5_SPLITS + s) * (M5_LAT + 2u) + 2u + c_sg;
      TF_UNROLL
      for (uint ct = 0u; ct < 2u; ++ct) {
        out1[32u * ct + hx + 0u] = o0_lo[ct][4]; out1[32u * ct + hx + 1u] = o0_lo[ct][5];
        out1[32u * ct + hx + 2u] = o0_lo[ct][6]; out1[32u * ct + hx + 3u] = o0_lo[ct][7];
        out1[32u * ct + 16u + hx + 0u] = o0_hi[ct][4]; out1[32u * ct + 16u + hx + 1u] = o0_hi[ct][5];
        out1[32u * ct + 16u + hx + 2u] = o0_hi[ct][6]; out1[32u * ct + 16u + hx + 3u] = o0_hi[ct][7];
      }
    }
    if (hh0 < h_lim1) {
      device float* out0 = dst_buf + ((ulong(r) * a.heads + h0 + 16u + hh0) * M5_SPLITS + s) * (M5_LAT + 2u) + 2u + c_sg;
      TF_UNROLL
      for (uint ct = 0u; ct < 2u; ++ct) {
        out0[32u * ct + hx + 0u] = o1_lo[ct][0]; out0[32u * ct + hx + 1u] = o1_lo[ct][1];
        out0[32u * ct + hx + 2u] = o1_lo[ct][2]; out0[32u * ct + hx + 3u] = o1_lo[ct][3];
        out0[32u * ct + 16u + hx + 0u] = o1_hi[ct][0]; out0[32u * ct + 16u + hx + 1u] = o1_hi[ct][1];
        out0[32u * ct + 16u + hx + 2u] = o1_hi[ct][2]; out0[32u * ct + 16u + hx + 3u] = o1_hi[ct][3];
      }
    }
    if (hh1 < h_lim1) {
      device float* out1 = dst_buf + ((ulong(r) * a.heads + h0 + 16u + hh1) * M5_SPLITS + s) * (M5_LAT + 2u) + 2u + c_sg;
      TF_UNROLL
      for (uint ct = 0u; ct < 2u; ++ct) {
        out1[32u * ct + hx + 0u] = o1_lo[ct][4]; out1[32u * ct + hx + 1u] = o1_lo[ct][5];
        out1[32u * ct + hx + 2u] = o1_lo[ct][6]; out1[32u * ct + hx + 3u] = o1_lo[ct][7];
        out1[32u * ct + 16u + hx + 0u] = o1_hi[ct][4]; out1[32u * ct + 16u + hx + 1u] = o1_hi[ct][5];
        out1[32u * ct + 16u + hx + 2u] = o1_hi[ct][6]; out1[32u * ct + 16u + hx + 3u] = o1_hi[ct][7];
      }
    }
  } else {
    if (hh0 < h_lim0) {
      const float inv_l = precise::divide(1.0f, l_tg[hh0]);
      device float* out0 = dst_buf + (ulong(r) * a.heads + h0 + hh0) * M5_LAT + c_sg + hx;
      TF_UNROLL
      for (uint ct = 0u; ct < 2u; ++ct) {
        *reinterpret_cast<device float4*>(out0 + 32u * ct) = float4(o0_lo[ct][0], o0_lo[ct][1], o0_lo[ct][2], o0_lo[ct][3]) * inv_l;
        *reinterpret_cast<device float4*>(out0 + 32u * ct + 16u) = float4(o0_hi[ct][0], o0_hi[ct][1], o0_hi[ct][2], o0_hi[ct][3]) * inv_l;
      }
    }
    if (hh1 < h_lim0) {
      const float inv_l = precise::divide(1.0f, l_tg[hh1]);
      device float* out1 = dst_buf + (ulong(r) * a.heads + h0 + hh1) * M5_LAT + c_sg + hx;
      TF_UNROLL
      for (uint ct = 0u; ct < 2u; ++ct) {
        *reinterpret_cast<device float4*>(out1 + 32u * ct) = float4(o0_lo[ct][4], o0_lo[ct][5], o0_lo[ct][6], o0_lo[ct][7]) * inv_l;
        *reinterpret_cast<device float4*>(out1 + 32u * ct + 16u) = float4(o0_hi[ct][4], o0_hi[ct][5], o0_hi[ct][6], o0_hi[ct][7]) * inv_l;
      }
    }
    if (hh0 < h_lim1) {
      const float inv_l = precise::divide(1.0f, l_tg[16u + hh0]);
      device float* out0 = dst_buf + (ulong(r) * a.heads + h0 + 16u + hh0) * M5_LAT + c_sg + hx;
      TF_UNROLL
      for (uint ct = 0u; ct < 2u; ++ct) {
        *reinterpret_cast<device float4*>(out0 + 32u * ct) = float4(o1_lo[ct][0], o1_lo[ct][1], o1_lo[ct][2], o1_lo[ct][3]) * inv_l;
        *reinterpret_cast<device float4*>(out0 + 32u * ct + 16u) = float4(o1_hi[ct][0], o1_hi[ct][1], o1_hi[ct][2], o1_hi[ct][3]) * inv_l;
      }
    }
    if (hh1 < h_lim1) {
      const float inv_l = precise::divide(1.0f, l_tg[16u + hh1]);
      device float* out1 = dst_buf + (ulong(r) * a.heads + h0 + 16u + hh1) * M5_LAT + c_sg + hx;
      TF_UNROLL
      for (uint ct = 0u; ct < 2u; ++ct) {
        *reinterpret_cast<device float4*>(out1 + 32u * ct) = float4(o1_lo[ct][4], o1_lo[ct][5], o1_lo[ct][6], o1_lo[ct][7]) * inv_l;
        *reinterpret_cast<device float4*>(out1 + 32u * ct + 16u) = float4(o1_hi[ct][4], o1_hi[ct][5], o1_hi[ct][6], o1_hi[ct][7]) * inv_l;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void glm_mla_attend_m5(
    const device uchar* qlat [[buffer(0)]], const device float* qrope [[buffer(1)]],
    const device M5MlaRow* rows [[buffer(2)]], const device uint* keys [[buffer(3)]],
    const device uchar* cache [[buffer(4)]], constant M5MlaArgs& a [[buffer(5)]],
    device float* partial [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint smem[4096];
  threadgroup bfloat K_rope[16 * 64];
  threadgroup bfloat P_tile[32 * 16];
  threadgroup float m_tg[32], l_tg[32], corr_tg[32];
  glm_mla_attend_m5_impl<true, false>(qlat, qrope, rows, keys, cache, a, partial, tg, tid, sg, lane, smem, K_rope, P_tile, m_tg, l_tg, corr_tg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void glm_mla_attend_m5_nosplit(
    const device uchar* qlat [[buffer(0)]], const device float* qrope [[buffer(1)]],
    const device M5MlaRow* rows [[buffer(2)]], const device uint* keys [[buffer(3)]],
    const device uchar* cache [[buffer(4)]], constant M5MlaArgs& a [[buffer(5)]],
    device float* olat [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint smem[4096];
  threadgroup bfloat K_rope[16 * 64];
  threadgroup bfloat P_tile[32 * 16];
  threadgroup float m_tg[32], l_tg[32], corr_tg[32];
  glm_mla_attend_m5_impl<false, false>(qlat, qrope, rows, keys, cache, a, olat, tg, tid, sg, lane, smem, K_rope, P_tile, m_tg, l_tg, corr_tg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void glm_mla_attend_m5_nosplit_bf16(
    const device uchar* qlat [[buffer(0)]], const device float* qrope [[buffer(1)]],
    const device M5MlaRow* rows [[buffer(2)]], const device uint* keys [[buffer(3)]],
    const device uchar* cache [[buffer(4)]], constant M5MlaArgs& a [[buffer(5)]],
    device float* olat [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint smem[4096];
  threadgroup bfloat K_rope[16 * 64];
  threadgroup bfloat P_tile[32 * 16];
  threadgroup float m_tg[32], l_tg[32], corr_tg[32];
  glm_mla_attend_m5_impl<false, true>(qlat, qrope, rows, keys, cache, a, olat, tg, tid, sg, lane, smem, K_rope, P_tile, m_tg, l_tg, corr_tg);
}
