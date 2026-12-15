// DeepSeek-V4.1's hyper-connection boundary on Metal: the mixes, the collapse with the LAGGED pre mix, the expand.

// model.py hc_mixes 951-957, hc_pre 959-963, hc_post 964-969; kernel.py hc_split_sinkhorn_kernel 407-462.

// hc_mult 4, hc_sinkhorn_iters, hc_eps and hc_post_alpha arrive as arguments; hc_fn is fp32 and exp is precise.

// A sublayer's coefficients are used by the NEXT one (model.py:984-997), so `pre` arrives from outside unfused.

// O1 the norm's squares and each of the 24 matvecs: a lane chains its own i = t, t+256, t+512, ... upward.

// The lane total folds through the 5-level adjacent-lane butterfly (xor 1, 2, 4, 8, 16).

// The eight simdgroup partials then add in order sg 0, 1, ..., 7, on thread 0 only, then the fold's last adds.

// O2 a softmax row's exp terms add in index order k = 0, 1, 2, 3, and the divide-back is k = 0, 1, 2, 3.

// O3 Sinkhorn (kernel.py:438-445): the row softmax, then iters-1 passes of (row sums, then column sums).

// Every inner sum runs in index order, with the +eps inside the divisor exactly where the reference puts it.

// O4 hc_pre: the four streams add in stream order 0, 1, 2, 3, one thread an output, then one round to bf16.

// O5 hc_post: post[k]*branch, then comb[0][k]*r0 + comb[1][k]*r1 + comb[2][k]*r2 + comb[3][k]*r3, then bf16.

// Controls (TF_CTL, all three kernels): 1 a non-finite input reads as 0; 2 a part of the formula is lost.

// 3 a running fp32 sum flushes to fp16; 4 one element is written past the output, into its guard.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#define TF_HC_TG 256u
#define TF_HC_MULT 4u
#define TF_HC_MIX 24u // (2 + hc_mult) * hc_mult: pre 0-3, post 4-7, comb 8-23 (kernel.py:430-435)
#define TF_HC_SG (TF_HC_TG / 32u)

// O1's fold: the same 5-level butterfly whatever the launch.
inline float tf_hc_tree(float v) {
  for (ushort m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m);
  return v;
}

// Control 1 turns a non-finite input into 0, so the output's class changes. Over bf16 and fp32 inputs alike.
template <typename T>
inline float tf_hc_nv(const device T* p, ulong i) {
#if TF_CTL == 1
  const float v = float(p[i]);
  return isfinite(v) ? v : 0.0f;
#else
  return float(p[i]);
#endif
}

struct TfHcMixArgs {
  uint dim, rows, iters;
  float eps, hc_eps, alpha;
};

// hc_mixes and hc_split_sinkhorn of one row: the norm and the 24 matvecs share one scan, each its own O1 chain.
[[kernel, max_total_threads_per_threadgroup(TF_HC_TG)]] void tf_dsv41_hc_mix(
    const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]], const device float* SCALE [[buffer(2)]],
    const device float* BASE [[buffer(3)]], device float* PRE [[buffer(4)]], device float* POST [[buffer(5)]],
    device float* COMB [[buffer(6)]], constant TfHcMixArgs& a [[buffer(7)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float ss_part[TF_HC_SG];
  threadgroup float part[TF_HC_SG * TF_HC_MIX];
  const device bfloat* x = X + ulong(r) * a.dim;
  float ss = 0.0f;
  float acc[TF_HC_MIX];
  for (uint m = 0; m < TF_HC_MIX; ++m) acc[m] = 0.0f;
  for (uint i = t; i < a.dim; i += TF_HC_TG) {
    const float v = tf_hc_nv(x, i);
    ss = ss + v * v;
    for (uint m = 0; m < TF_HC_MIX; ++m) {
      acc[m] = fma(tf_hc_nv(FN, ulong(m) * a.dim + i), v, acc[m]); // fma, as the glue's hcmix: one rounding
#if TF_CTL == 3 // control 3: the lane's running fp32 total flushes to fp16
      acc[m] = float(half(acc[m]));
#endif
    }
  }
  const float sst = tf_hc_tree(ss); // the norm's own O1 chain, kept apart from the matvecs'
  float tots[TF_HC_MIX];
  for (uint m = 0; m < TF_HC_MIX; ++m) tots[m] = tf_hc_tree(acc[m]); // O1: the matvecs fold in m order
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    ss_part[sg] = sst;
    for (uint m = 0; m < TF_HC_MIX; ++m) part[sg * TF_HC_MIX + m] = tots[m];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  float tot = ss_part[0];
  for (uint s = 1; s < TF_HC_SG; ++s) tot += ss_part[s]; // O1's tail: the eight partials, in order
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  float mix[TF_HC_MIX];
  for (uint m = 0; m < TF_HC_MIX; ++m) {
    float dot = part[m];
    for (uint s = 1; s < TF_HC_SG; ++s) dot += part[s * TF_HC_MIX + m];
    mix[m] = dot * inv;
  }
  // kernel.py:430-435. Control 2 takes the post mix from the pre slot, so the coefficients are the wrong ones.
  float c[TF_HC_MULT][TF_HC_MULT];
  for (uint j = 0; j < TF_HC_MULT; ++j) {
    PRE[r * TF_HC_MULT + j] = precise::divide(1.0f, 1.0f + precise::exp(-(mix[j] * SCALE[0] + BASE[j]))) + a.hc_eps;
#if TF_CTL == 2
    const uint wj = j;
#else
    const uint wj = 4u + j;
#endif
    POST[r * TF_HC_MULT + j] = a.alpha * precise::divide(1.0f, 1.0f + precise::exp(-(mix[wj] * SCALE[1] + BASE[wj])));
    for (uint k = 0; k < TF_HC_MULT; ++k) c[j][k] = mix[8u + 4u * j + k] * SCALE[2] + BASE[8u + 4u * j + k];
  }
  // O2, then O3. Control 2 also stops before the Sinkhorn has run at all.
  for (uint j = 0; j < TF_HC_MULT; ++j) {
    const float mx = max(max(c[j][0], c[j][1]), max(c[j][2], c[j][3]));
    float s = 0.0f;
    for (uint k = 0; k < TF_HC_MULT; ++k) c[j][k] = precise::exp(c[j][k] - mx), s += c[j][k];
    for (uint k = 0; k < TF_HC_MULT; ++k) c[j][k] = precise::divide(c[j][k], s) + a.hc_eps;
  }
#if TF_CTL == 2
  const uint iters = 0u;
#else
  const uint iters = a.iters;
#endif
  for (uint it = 0; it < iters; ++it) {
    if (it > 0) {
      for (uint j = 0; j < TF_HC_MULT; ++j) {
        const float s = ((c[j][0] + c[j][1]) + c[j][2]) + c[j][3];
        for (uint k = 0; k < TF_HC_MULT; ++k) c[j][k] = precise::divide(c[j][k], s + a.hc_eps);
      }
    }
    for (uint k = 0; k < TF_HC_MULT; ++k) {
      const float s = ((c[0][k] + c[1][k]) + c[2][k]) + c[3][k];
      for (uint j = 0; j < TF_HC_MULT; ++j) c[j][k] = precise::divide(c[j][k], s + a.hc_eps);
    }
  }
  for (uint j = 0; j < TF_HC_MULT; ++j)
    for (uint k = 0; k < TF_HC_MULT; ++k) COMB[r * 16u + 4u * j + k] = c[j][k];
#if TF_CTL == 4 // control 4: one float past the last comb, into its guard
  if (r == 0u && t == 0u) COMB[a.rows * 16u] = 1.0f;
#endif
}

// 0-ULP bit-exact tiled hc_mix (8 rows/TG, 3 passes x 8 outputs): 8x less FN traffic with exact O1/O2/O3 order.
[[kernel, max_total_threads_per_threadgroup(TF_HC_TG)]] void tf_dsv41_hc_mix_tiled(
    const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]], const device float* SCALE [[buffer(2)]],
    const device float* BASE [[buffer(3)]], device float* PRE [[buffer(4)]], device float* POST [[buffer(5)]],
    device float* COMB [[buffer(6)]], constant TfHcMixArgs& a [[buffer(7)]], uint tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint TR = 8u;
  constexpr uint MB = 8u;
  const uint r0 = tg * TR;
  if (r0 >= a.rows) return;
  const uint nr = min(TR, a.rows - r0);
  threadgroup float ss_part[TR * TF_HC_SG];
  threadgroup float part[TR * TF_HC_SG * MB];
  threadgroup float mix_tot[TR * TF_HC_MIX];
  threadgroup float inv_tg[TR];

  const device bfloat* xr[TR];
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < TR; ++k) xr[k] = X + ulong(k < nr ? (r0 + k) : r0) * a.dim;

  for (uint blk = 0u; blk < 3u; ++blk) {
    const uint m0 = blk * MB;
    float ss[TR];
    float acc[TR][MB];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < TR; ++k) {
      ss[k] = 0.0f;
      #pragma clang loop unroll(full)
      for (uint mb = 0u; mb < MB; ++mb) acc[k][mb] = 0.0f;
    }
    for (uint i = t; i < a.dim; i += TF_HC_TG) {
      float vx[TR];
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < TR; ++k) {
        vx[k] = (k < nr) ? float(xr[k][i]) : 0.0f;
        if (blk == 0u) ss[k] = ss[k] + vx[k] * vx[k];
      }
      #pragma clang loop unroll(full)
      for (uint mb = 0u; mb < MB; ++mb) {
        const float fw = FN[ulong(m0 + mb) * a.dim + i];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < TR; ++k) acc[k][mb] = fma(fw, vx[k], acc[k][mb]);
      }
    }
    if (blk == 0u) {
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < TR; ++k) {
        const float sst = tf_hc_tree(ss[k]);
        if (lane == 0u) ss_part[k * TF_HC_SG + sg] = sst;
      }
    }
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < TR; ++k) {
      #pragma clang loop unroll(full)
      for (uint mb = 0u; mb < MB; ++mb) {
        const float tot = tf_hc_tree(acc[k][mb]);
        if (lane == 0u) part[(k * MB + mb) * TF_HC_SG + sg] = tot;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (blk == 0u && t < nr) {
      float tot = ss_part[t * TF_HC_SG];
      for (uint s = 1u; s < TF_HC_SG; ++s) tot += ss_part[t * TF_HC_SG + s];
      inv_tg[t] = precise::rsqrt(tot / float(a.dim) + a.eps);
    }
    if (t < nr * MB) {
      const uint k = t / MB, mb = t % MB;
      const uint base = (k * MB + mb) * TF_HC_SG;
      float dot = part[base];
      for (uint s = 1u; s < TF_HC_SG; ++s) dot += part[base + s];
      mix_tot[k * TF_HC_MIX + m0 + mb] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (t >= nr) return;
  const uint r = r0 + t;
  const float inv = inv_tg[t];
  float mix[TF_HC_MIX];
  for (uint m = 0u; m < TF_HC_MIX; ++m) mix[m] = mix_tot[t * TF_HC_MIX + m] * inv;
  float c[TF_HC_MULT][TF_HC_MULT];
  for (uint j = 0u; j < TF_HC_MULT; ++j) {
    PRE[r * TF_HC_MULT + j] = precise::divide(1.0f, 1.0f + precise::exp(-(mix[j] * SCALE[0] + BASE[j]))) + a.hc_eps;
    POST[r * TF_HC_MULT + j] = a.alpha * precise::divide(1.0f, 1.0f + precise::exp(-(mix[4u + j] * SCALE[1] + BASE[4u + j])));
    for (uint k = 0u; k < TF_HC_MULT; ++k) c[j][k] = mix[8u + 4u * j + k] * SCALE[2] + BASE[8u + 4u * j + k];
  }
  for (uint j = 0u; j < TF_HC_MULT; ++j) {
    const float mx = max(max(c[j][0], c[j][1]), max(c[j][2], c[j][3]));
    float s = 0.0f;
    for (uint k = 0u; k < TF_HC_MULT; ++k) c[j][k] = precise::exp(c[j][k] - mx), s += c[j][k];
    for (uint k = 0u; k < TF_HC_MULT; ++k) c[j][k] = precise::divide(c[j][k], s) + a.hc_eps;
  }
  for (uint it = 0u; it < a.iters; ++it) {
    if (it > 0u) {
      for (uint j = 0u; j < TF_HC_MULT; ++j) {
        const float s = ((c[j][0] + c[j][1]) + c[j][2]) + c[j][3];
        for (uint k = 0u; k < TF_HC_MULT; ++k) c[j][k] = precise::divide(c[j][k], s + a.hc_eps);
      }
    }
    for (uint k = 0u; k < TF_HC_MULT; ++k) {
      const float s = ((c[0][k] + c[1][k]) + c[2][k]) + c[3][k];
      for (uint j = 0u; j < TF_HC_MULT; ++j) c[j][k] = precise::divide(c[j][k], s + a.hc_eps);
    }
  }
  for (uint j = 0u; j < TF_HC_MULT; ++j)
    for (uint k = 0u; k < TF_HC_MULT; ++k) COMB[r * 16u + 4u * j + k] = c[j][k];
}

// FP32 simdgroup_matrix hc_mix (16 rows x 24 cols, BK=64, SK=2): 256 TGs for 4K rows + 4x fewer barriers.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_hc_mix_sgmm(
    const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]], const device float* SCALE [[buffer(2)]],
    const device float* BASE [[buffer(3)]], device float* PRE [[buffer(4)]], device float* POST [[buffer(5)]],
    device float* COMB [[buffer(6)]], constant TfHcMixArgs& a [[buffer(7)]], uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 16u, BK = 64u, LDX = 68u, LDF = 28u;
  const uint r0 = tg * BM;
  if (r0 >= a.rows) return;
  const uint nr = min(BM, a.rows - r0);
  threadgroup float tx[BM * LDX];
  threadgroup float tf[BK * LDF];
  threadgroup float inv_tg[BM];

  simdgroup_matrix<float, 8, 8> acc[3];
  acc[0] = simdgroup_matrix<float, 8, 8>(0.0f);
  acc[1] = simdgroup_matrix<float, 8, 8>(0.0f);
  acc[2] = simdgroup_matrix<float, 8, 8>(0.0f);

  const uint sg_m = sg >> 1u, sg_k = sg & 1u;
  const uint rx = tid >> 3u;
  const uint kx = (tid & 7u) * 8u;
  const bool rx_ok = rx < nr;
  const device bfloat* x_row = X + ulong(rx_ok ? (r0 + rx) : r0) * a.dim;
  const uint mf = lane;
  const uint kf = sg * 16u;
  const bool mf_ok = mf < TF_HC_MIX;
  const device float* fn_row = FN + ulong(mf_ok ? mf : 0u) * a.dim;
  float ss = 0.0f;

  for (uint k0 = 0u; k0 < a.dim; k0 += BK) {
    const bool full = (k0 + BK) <= a.dim;
    if (rx_ok && full) {
      const bfloat4 v0 = *(const device bfloat4*)(x_row + k0 + kx);
      const bfloat4 v1 = *(const device bfloat4*)(x_row + k0 + kx + 4u);
      const float4 f0 = float4(float(v0.x), float(v0.y), float(v0.z), float(v0.w));
      const float4 f1 = float4(float(v1.x), float(v1.y), float(v1.z), float(v1.w));
      ss = fma(f0.x, f0.x, fma(f0.y, f0.y, fma(f0.z, f0.z, fma(f0.w, f0.w, ss))));
      ss = fma(f1.x, f1.x, fma(f1.y, f1.y, fma(f1.z, f1.z, fma(f1.w, f1.w, ss))));
      *(threadgroup float4*)(tx + rx * LDX + kx) = f0;
      *(threadgroup float4*)(tx + rx * LDX + kx + 4u) = f1;
    } else {
      for (uint j = 0u; j < 8u; ++j) {
        const uint col = k0 + kx + j;
        const float v = (rx_ok && col < a.dim) ? float(x_row[col]) : 0.0f;
        ss = fma(v, v, ss);
        tx[rx * LDX + kx + j] = v;
      }
    }
    if (mf_ok) {
      if (full) {
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
          const float4 wv = *(const device float4*)(fn_row + k0 + kf + q * 4u);
          tf[(kf + q * 4u + 0u) * LDF + mf] = wv.x;
          tf[(kf + q * 4u + 1u) * LDF + mf] = wv.y;
          tf[(kf + q * 4u + 2u) * LDF + mf] = wv.z;
          tf[(kf + q * 4u + 3u) * LDF + mf] = wv.w;
        }
      } else {
        for (uint j = 0u; j < 16u; ++j) {
          const uint col = k0 + kf + j;
          tf[(kf + j) * LDF + mf] = (col < a.dim) ? fn_row[col] : 0.0f;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k_base = sg_k * 32u;
    #pragma clang loop unroll(full)
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_matrix<float, 8, 8> ma, mb;
      simdgroup_load(ma, tx + (sg_m * 8u) * LDX + k_base + kk, LDX);
      #pragma clang loop unroll(full)
      for (uint nb = 0u; nb < 3u; ++nb) {
        simdgroup_load(mb, tf + (k_base + kk) * LDF + nb * 8u, LDF);
        simdgroup_multiply_accumulate(acc[nb], ma, mb, acc[nb]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  ss += simd_shuffle_xor(ss, 1u);
  ss += simd_shuffle_xor(ss, 2u);
  ss += simd_shuffle_xor(ss, 4u);
  if ((tid & 7u) == 0u && rx_ok) inv_tg[rx] = precise::rsqrt(ss / float(a.dim) + a.eps);
  #pragma clang loop unroll(full)
  for (uint nb = 0u; nb < 3u; ++nb) simdgroup_store(acc[nb], tx + (sg_m * 8u) * LDX + sg_k * 24u + nb * 8u, LDX);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid >= nr) return;
  const uint r = r0 + tid;
  const float inv = inv_tg[tid];
  float mix[TF_HC_MIX];
  for (uint m = 0u; m < TF_HC_MIX; ++m) mix[m] = (tx[tid * LDX + m] + tx[tid * LDX + 24u + m]) * inv;
  float c[TF_HC_MULT][TF_HC_MULT];
  for (uint j = 0u; j < TF_HC_MULT; ++j) {
    PRE[r * TF_HC_MULT + j] = precise::divide(1.0f, 1.0f + precise::exp(-(mix[j] * SCALE[0] + BASE[j]))) + a.hc_eps;
    POST[r * TF_HC_MULT + j] = a.alpha * precise::divide(1.0f, 1.0f + precise::exp(-(mix[4u + j] * SCALE[1] + BASE[4u + j])));
    for (uint k = 0u; k < TF_HC_MULT; ++k) c[j][k] = mix[8u + 4u * j + k] * SCALE[2] + BASE[8u + 4u * j + k];
  }
  for (uint j = 0u; j < TF_HC_MULT; ++j) {
    const float mx = max(max(c[j][0], c[j][1]), max(c[j][2], c[j][3]));
    float s = 0.0f;
    for (uint k = 0u; k < TF_HC_MULT; ++k) c[j][k] = precise::exp(c[j][k] - mx), s += c[j][k];
    for (uint k = 0u; k < TF_HC_MULT; ++k) c[j][k] = precise::divide(c[j][k], s) + a.hc_eps;
  }
  for (uint it = 0u; it < a.iters; ++it) {
    if (it > 0u) {
      for (uint j = 0u; j < TF_HC_MULT; ++j) {
        const float s = ((c[j][0] + c[j][1]) + c[j][2]) + c[j][3];
        for (uint k = 0u; k < TF_HC_MULT; ++k) c[j][k] = precise::divide(c[j][k], s + a.hc_eps);
      }
    }
    for (uint k = 0u; k < TF_HC_MULT; ++k) {
      const float s = ((c[0][k] + c[1][k]) + c[2][k]) + c[3][k];
      for (uint j = 0u; j < TF_HC_MULT; ++j) c[j][k] = precise::divide(c[j][k], s + a.hc_eps);
    }
  }
  for (uint j = 0u; j < TF_HC_MULT; ++j)
    for (uint k = 0u; k < TF_HC_MULT; ++k) COMB[r * 16u + 4u * j + k] = c[j][k];
}

struct TfHcArgs2 {
  uint dim, rows;
};

// hc_pre (model.py:959-963): O4, `pre` being the mix the PREVIOUS sublayer made; no cross-thread sum here.
[[kernel, max_total_threads_per_threadgroup(TF_HC_TG)]] void tf_dsv41_hc_pre(const device bfloat* X [[buffer(0)]],
                                                                                 const device float* PRE [[buffer(1)]],
                                                                                 device bfloat* Y [[buffer(2)]],
                                                                                 constant TfHcArgs2& a [[buffer(3)]],
                                                                                 uint2 g [[thread_position_in_grid]]) {
  if (g.x >= a.dim || g.y >= a.rows) return;
  const device bfloat* x = X + ulong(g.y) * TF_HC_MULT * a.dim + g.x;
  const device float* p = PRE + g.y * TF_HC_MULT;
#if TF_CTL == 2 // control 2: the weights rotated by one stream
  const float w0 = p[1], w1 = p[2], w2 = p[3], w3 = p[0];
#else
  const float w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3];
#endif
  float y = w0 * tf_hc_nv(x, 0) + w1 * tf_hc_nv(x, a.dim);
#if TF_CTL == 3 // control 3: the running total, holding the small term, flushes to fp16 and drops it
  y = float(half(y));
#endif
  y = (y + w2 * tf_hc_nv(x, 2u * a.dim)) + w3 * tf_hc_nv(x, 3u * a.dim);
  Y[ulong(g.y) * a.dim + g.x] = bfloat(y);
#if TF_CTL == 4 // control 4: the last thread also writes one bf16 past the payload, into the buffer's guard
  if (g.y == a.rows - 1u && g.x == a.dim - 1u) Y[ulong(a.rows) * a.dim] = bfloat(1.0f);
#endif
}

// hc_post (model.py:964-969): O5, the branch term first, then the residual streams through comb in j order.
[[kernel, max_total_threads_per_threadgroup(TF_HC_TG)]] void tf_dsv41_hc_post(const device bfloat* B [[buffer(0)]],
                                                                                  const device bfloat* RES [[buffer(1)]],
                                                                                  const device float* POST [[buffer(2)]],
                                                                                  const device float* COMB [[buffer(3)]],
                                                                                  device bfloat* Y [[buffer(4)]],
                                                                                  constant TfHcArgs2& a [[buffer(5)]],
                                                                                  uint2 g [[thread_position_in_grid]]) {
  if (g.x >= a.dim || g.y >= a.rows) return;
  const device bfloat* res = RES + ulong(g.y) * TF_HC_MULT * a.dim + g.x;
  const device float* c = COMB + g.y * 16u;
  const float b = tf_hc_nv(B, ulong(g.y) * a.dim + g.x);
  const float r0 = tf_hc_nv(res, 0), r1 = tf_hc_nv(res, a.dim), r2 = tf_hc_nv(res, 2u * a.dim),
              r3 = tf_hc_nv(res, 3u * a.dim);
  for (uint k = 0; k < TF_HC_MULT; ++k) {
    float mm = c[k] * r0 + c[4u + k] * r1;
#if TF_CTL == 3 // control 3: the running total, holding the small term, flushes to fp16 and drops it
    mm = float(half(mm));
#endif
    mm = (mm + c[8u + k] * r2) + c[12u + k] * r3;
#if TF_CTL == 2 // control 2: the branch added without its post weight
    const float v = b + mm;
#else
    const float v = POST[g.y * TF_HC_MULT + k] * b + mm;
#endif
    Y[ulong(g.y) * TF_HC_MULT * a.dim + k * a.dim + g.x] = bfloat(v);
#if TF_CTL == 4 // control 4: the last thread also writes past the payload, into the buffer's guard
    if (g.y == a.rows - 1u && k == TF_HC_MULT - 1u && g.x == a.dim - 1u) Y[ulong(a.rows) * TF_HC_MULT * a.dim] = bfloat(1.0f);
#endif
  }
}
