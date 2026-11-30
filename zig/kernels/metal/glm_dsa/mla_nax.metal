// GLM-5.3 NAX prompt MLA kernels: zero-TG FP8_BLOCK absorb + FlashMLA causal/DSA attention on M5 tensor units.
#include "../nax.h"
using namespace metal;

constant constexpr uint NAX_LAT = 512u, NAX_ROPE = 64u, NAX_NOPE = 192u, NAX_KEY = NAX_LAT + NAX_ROPE, NAX_QK = NAX_NOPE + NAX_ROPE;
constant constexpr float NAX_NO_SCORE = -3.4028234663852886e38f;

struct MlaNaxRow {
  uint slot, pos, list, nkeys;
};
struct MlaNaxArgs {
  uint rows, heads, head0, slot_keys;
  uint proj_stride, q_stride, pad2, kvb_in_blocks;
  float eps, scale, pad0, pad1;
  ulong kvb, kvb_scale;
};

inline float2 glm_nax_rope(float x0, float x1, uint pos, const device float* inv, uint i) {
  const float a = float(pos) * inv[i];
  const float c = precise::cos(a), s = precise::sin(a);
  return float2(fma(x0, c, -(x1 * s)), fma(x1, c, x0 * s));
}

inline bfloat4 glm_nax_e4m3_bf4(uint q) {
  const ushort h0 = ushort(((q & 0x80u) << 8) | ((q & 0x7Fu) << 7));
  const ushort h1 = ushort((((q >> 8) & 0x80u) << 8) | (((q >> 8) & 0x7Fu) << 7));
  const ushort h2 = ushort((((q >> 16) & 0x80u) << 8) | (((q >> 16) & 0x7Fu) << 7));
  const ushort h3 = ushort((((q >> 24) & 0x80u) << 8) | (((q >> 24) & 0x7Fu) << 7));
  return bfloat4(bfloat(as_type<half>(h0)), bfloat(as_type<half>(h1)), bfloat(as_type<half>(h2)), bfloat(as_type<half>(h3)));
}

inline float glm_nax_row_max(float v) {
  v = max(v, simd_shuffle_xor(v, ushort(1)));
  return max(v, simd_shuffle_xor(v, ushort(8)));
}
inline float glm_nax_row_sum(float v) {
  v += simd_shuffle_xor(v, ushort(1));
  return v + simd_shuffle_xor(v, ushort(8));
}

#ifndef TF_SIMD_FRAGS
// Zero-TG BM=64 BN=128 NAX MLA absorb: qlat_bf16[rows, heads, 512] = q_nope @ W_uk + roped qrope[rows, heads, 64].
[[max_total_threads_per_threadgroup(256)]]
kernel void glm_mla_absorb_nax(const device float* q [[buffer(0)]], const device uchar* W [[buffer(1)]],
                               const device MlaNaxRow* rows_tab [[buffer(2)]], constant MlaNaxArgs& a [[buffer(3)]],
                               device bfloat* qlat [[buffer(4)]], device bfloat* qrope [[buffer(5)]],
                               const device float* inv [[buffer(6)]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
                               uint3 tg [[threadgroup_position_in_grid]]) {
  const uint tg_r0 = 64u * tg.y;
  if (tg_r0 >= a.rows) return;
  const uint h = tg.z, hg = a.head0 + h;
  const uint sg_m = sg >> 2, sg_n = sg & 3u;
  const uint r0 = tg_r0 + 32u * sg_m;
  const uint col0 = 128u * tg.x + 32u * sg_n;
  const bool live = (r0 < a.rows);
  const bool full_m = (r0 + 32u <= a.rows);
  const short2 home = tfp::frag_home(ushort(lane));

  const device uchar* fp8 = W + a.kvb;
  const device float* scale = reinterpret_cast<const device float*>(W + a.kvb_scale);
  const uint o_base = 448u * hg;

  tfp::frag<float> total[2][2];
  TF_UNROLL
  for (short m = 0; m < 2; ++m) {
    total[m][0] = tfp::frag<float>(0.0f);
    total[m][1] = tfp::frag<float>(0.0f);
  }

  // NOPE = 192 = 3 * 64; because 448 % 128 in {0, 64}, each 64-row slice of W_uk shares one single FP8 block scale.
  for (uint c64 = 0u; c64 < 3u; ++c64) {
    threadgroup_barrier(mem_flags::mem_none);
    if (!live) continue;
    const uint d_base = 64u * c64;
    const float sc = scale[ulong((o_base + d_base) / 128u) * a.kvb_in_blocks + tg.x] * 256.0f;
    TF_UNROLL
    for (uint k16 = 0u; k16 < 4u; ++k16) {
      const uint d0 = d_base + 16u * k16;
      tfp::frag<bfloat> qf[2], wf[2];
      if (full_m) {
        const device float* q0 = q + ulong(r0 + uint(home.y)) * a.q_stride + h * NAX_QK + d0 + uint(home.x);
        const device float* q1 = q0 + 16ul * a.q_stride;
        const ulong qs8 = 8ul * a.q_stride;
        qf[0] = tfp::frag<bfloat>(bfloat4(*reinterpret_cast<const device float4*>(q0) * sc),
                                  bfloat4(*reinterpret_cast<const device float4*>(q0 + qs8) * sc));
        qf[1] = tfp::frag<bfloat>(bfloat4(*reinterpret_cast<const device float4*>(q1) * sc),
                                  bfloat4(*reinterpret_cast<const device float4*>(q1 + qs8) * sc));
      } else {
        TF_UNROLL
        for (short m = 0; m < 2; ++m) {
          const uint ra = r0 + 16u * uint(m) + uint(home.y), rb = ra + 8u;
          const bfloat4 qa = (ra < a.rows) ? bfloat4(*reinterpret_cast<const device float4*>(q + ulong(ra) * a.q_stride + h * NAX_QK + d0 + uint(home.x)) * sc) : bfloat4(bfloat(0.0f));
          const bfloat4 qb = (rb < a.rows) ? bfloat4(*reinterpret_cast<const device float4*>(q + ulong(rb) * a.q_stride + h * NAX_QK + d0 + uint(home.x)) * sc) : bfloat4(bfloat(0.0f));
          qf[m] = tfp::frag<bfloat>(qa, qb);
        }
      }
      // W_uk[o_base + d, col] is row-major [K, N], so TB=false loads 4 contiguous bytes along col.
      const device uchar* w0 = fp8 + ulong(o_base + d0 + uint(home.y)) * NAX_LAT + col0 + uint(home.x);
      const uint wa0 = *reinterpret_cast<const device uint*>(w0);
      const uint wb0 = *reinterpret_cast<const device uint*>(w0 + 8ul * NAX_LAT);
      const uint wa1 = *reinterpret_cast<const device uint*>(w0 + 16u);
      const uint wb1 = *reinterpret_cast<const device uint*>(w0 + 8ul * NAX_LAT + 16u);
      wf[0] = tfp::frag<bfloat>(glm_nax_e4m3_bf4(wa0), glm_nax_e4m3_bf4(wb0));
      wf[1] = tfp::frag<bfloat>(glm_nax_e4m3_bf4(wa1), glm_nax_e4m3_bf4(wb1));
      tfp::mma_16x32<false, false>(total[0][0], total[0][1], qf[0], wf[0], wf[1]);
      tfp::mma_16x32<false, false>(total[1][0], total[1][1], qf[1], wf[0], wf[1]);
    }
  }

  if (live) {
    const ulong row_stride = ulong(a.heads) * NAX_KEY;
    if (full_m) {
      TF_UNROLL
      for (short m = 0; m < 2; ++m) {
        const ulong ra = ulong(r0 + 16u * uint(m) + uint(home.y)) * row_stride + ulong(h) * NAX_KEY + col0 + uint(home.x);
        const ulong rb = ra + 8ul * row_stride;
        TF_UNROLL
        for (short n = 0; n < 2; ++n) {
          *reinterpret_cast<device bfloat4*>(qlat + ra + 16u * uint(n)) =
              bfloat4(bfloat(total[m][n][0]), bfloat(total[m][n][1]), bfloat(total[m][n][2]), bfloat(total[m][n][3]));
          *reinterpret_cast<device bfloat4*>(qlat + rb + 16u * uint(n)) =
              bfloat4(bfloat(total[m][n][4]), bfloat(total[m][n][5]), bfloat(total[m][n][6]), bfloat(total[m][n][7]));
        }
      }
    } else {
      TF_UNROLL
      for (short m = 0; m < 2; ++m) {
        TF_UNROLL
        for (short n = 0; n < 2; ++n) {
          TF_UNROLL
          for (short e = 0; e < 8; ++e) {
            const uint r = r0 + 16u * uint(m) + uint(home.y) + uint(e >> 2) * 8u;
            if (r >= a.rows) continue;
            const uint col = col0 + 16u * uint(n) + uint(home.x) + uint(e & 3);
            qlat[ulong(r) * row_stride + ulong(h) * NAX_KEY + col] = bfloat(total[m][n][e]);
          }
        }
      }
    }
  }

  // Block 0 also ropes q_rope[r, h, 64] directly into qlat[..., 512..575] for unified 576-col FlashMLA M4!
  if (tg.x == 0u) {
    (void)qrope;
    const uint pair_i = tid & 31u;
    const uint row_step = tid >> 5;
    for (uint dr = row_step; dr < 64u; dr += 8u) {
      const uint r = tg_r0 + dr;
      if (r >= a.rows) break;
      const device float* xr = q + ulong(r) * a.q_stride + h * NAX_QK + NAX_NOPE;
      const float2 o = glm_nax_rope(xr[2u * pair_i], xr[2u * pair_i + 1u], rows_tab[r].pos, inv, pair_i);
      const ulong dst = (ulong(r) * a.heads + h) * NAX_KEY + NAX_LAT;
      qlat[dst + pair_i] = bfloat(o.x);
      qlat[dst + 32u + pair_i] = bfloat(o.y);
    }
  }
}

// NAX FlashMLA over bf16 latent+rope KV cache: 16 heads x 1 row/TG (full pos<2048 or sparse DSA; a.pad2 = row0).
[[max_total_threads_per_threadgroup(128)]]
kernel void glm_mla_attend_nax(const device bfloat* qlat [[buffer(0)]], const device bfloat* qrope [[buffer(1)]],
                               const device MlaNaxRow* rows_tab [[buffer(2)]], const device uint* keys [[buffer(3)]],
                               const device bfloat* cache [[buffer(4)]], constant MlaNaxArgs& a [[buffer(5)]],
                               device bfloat* olat [[buffer(6)]], uint s [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  (void)qrope;
  threadgroup float partial[4][16][32]; // 8 KB, [lane] last -> zero 16-way TG bank conflicts!
  const uint row_idx = a.pad2 + tg.y, h0 = tg.x * 16u;
  if (row_idx >= a.rows || h0 >= a.heads) return;
  const uint d0 = s * 128u, r0 = s * 16u;
  const short2 home = tfp::frag_home(ushort(lane));

  const device bfloat* qbase = qlat + (ulong(row_idx) * a.heads + h0) * NAX_KEY + d0;
  tfp::frag<bfloat> q[8];
  TF_UNROLL
  for (short t = 0; t < 8; ++t) {
    const device bfloat* qp = qbase + ulong(home.y) * NAX_KEY + 16u * uint(t) + uint(home.x);
    q[t] = tfp::frag<bfloat>(*reinterpret_cast<const device bfloat4*>(qp),
                             *reinterpret_cast<const device bfloat4*>(qp + 8ul * NAX_KEY));
  }
  const device bfloat* qrbase = qlat + (ulong(row_idx) * a.heads + h0) * NAX_KEY + NAX_LAT + r0 + ulong(home.y) * NAX_KEY + uint(home.x);
  const tfp::frag<bfloat> qr = tfp::frag<bfloat>(*reinterpret_cast<const device bfloat4*>(qrbase),
                                                  *reinterpret_cast<const device bfloat4*>(qrbase + 8ul * NAX_KEY));

  tfp::frag<float> acc[4][2];
  TF_UNROLL
  for (short c = 0; c < 4; ++c) {
    acc[c][0] = tfp::frag<float>(0.0f);
    acc[c][1] = tfp::frag<float>(0.0f);
  }
  float m[2] = {NAX_NO_SCORE, NAX_NO_SCORE};
  float l[2] = {0.0f, 0.0f};

  const MlaNaxRow row = rows_tab[row_idx];
  const bool all_vis = (row.pos < 2048u);
  const uint nkeys = all_vis ? (row.pos + 1u) : row.nkeys;
  const device bfloat* base = cache + ulong(row.slot) * a.slot_keys * NAX_KEY;
  const device uint* klist = keys + row.list;

  for (uint j0 = 0u; j0 < nkeys; j0 += 32u) {
    tfp::frag<float> lo_s = tfp::frag<float>(0.0f), hi_s = tfp::frag<float>(0.0f);
    const device bfloat* kl[4];
    const device bfloat* kr[4];
    bool kv_ok[4];
    TF_UNROLL
    for (short i = 0; i < 4; ++i) {
      const uint jj = j0 + 8u * uint(i) + uint(home.y);
      kv_ok[i] = (jj < nkeys);
      const ulong krow = kv_ok[i] ? ulong(all_vis ? jj : klist[jj]) * NAX_KEY : 0ul;
      kl[i] = base + krow + d0 + uint(home.x);
      kr[i] = base + krow + NAX_LAT + r0 + uint(home.x);
    }
    TF_UNROLL
    for (short t = 0; t < 8; ++t) {
      const tfp::frag<bfloat> b0 = tfp::frag<bfloat>(*reinterpret_cast<const device bfloat4*>(kl[0] + 16u * uint(t)),
                                                     *reinterpret_cast<const device bfloat4*>(kl[1] + 16u * uint(t)));
      const tfp::frag<bfloat> b1 = tfp::frag<bfloat>(*reinterpret_cast<const device bfloat4*>(kl[2] + 16u * uint(t)),
                                                     *reinterpret_cast<const device bfloat4*>(kl[3] + 16u * uint(t)));
      tfp::mma_16x32<false, true>(lo_s, hi_s, q[t], b0, b1);
    }
    {
      const tfp::frag<bfloat> r0_f = tfp::frag<bfloat>(*reinterpret_cast<const device bfloat4*>(kr[0]),
                                                       *reinterpret_cast<const device bfloat4*>(kr[1]));
      const tfp::frag<bfloat> r1_f = tfp::frag<bfloat>(*reinterpret_cast<const device bfloat4*>(kr[2]),
                                                       *reinterpret_cast<const device bfloat4*>(kr[3]));
      tfp::mma_16x32<false, true>(lo_s, hi_s, qr, r0_f, r1_f);
    }
    TF_UNROLL
    for (short e = 0; e < 8; ++e) {
      partial[s][e][lane] = lo_s[e];
      partial[s][8 + e][lane] = hi_s[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc[16];
    TF_UNROLL
    for (short i = 0; i < 16; ++i) {
      const float v = ((partial[0][i][lane] + partial[1][i][lane]) + partial[2][i][lane]) + partial[3][i][lane];
      const short e = i & 7;
      const uint jj = j0 + (i < 8 ? 0u : 16u) + uint(home.x) + uint(e & 3);
      sc[i] = (jj < nkeys) ? v * a.scale : NAX_NO_SCORE;
    }

    float factor[2];
    TF_UNROLL
    for (short h = 0; h < 2; ++h) {
      float bmax = NAX_NO_SCORE;
      TF_UNROLL
      for (short i = 0; i < 4; ++i) bmax = max(bmax, max(sc[4 * h + i], sc[8 + 4 * h + i]));
      const float new_max = max(m[h], glm_nax_row_max(bmax));
      factor[h] = fast::exp(m[h] - new_max);
      m[h] = new_max;
    }

    tfp::frag<bfloat> p1[2];
    float bsum[2] = {0.0f, 0.0f};
    TF_UNROLL
    for (short i = 0; i < 16; ++i) {
      const short e = i & 7, h = e >> 2, kb = i < 8 ? 0 : 1;
      const float pv = (sc[i] > NAX_NO_SCORE || isnan(sc[i])) ? fast::exp(sc[i] - m[h]) : 0.0f;
      bsum[h] += pv;
      p1[kb][e] = bfloat(pv);
    }
    TF_UNROLL
    for (short h = 0; h < 2; ++h) l[h] = l[h] * factor[h] + glm_nax_row_sum(bsum[h]);

    if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
      TF_UNROLL
      for (short c = 0; c < 4; ++c) {
        TF_UNROLL
        for (short e = 0; e < 8; ++e) {
          acc[c][0][e] *= factor[e >> 2];
          acc[c][1][e] *= factor[e >> 2];
        }
      }
    }

    TF_UNROLL
    for (short kb = 0; kb < 2; ++kb) {
      const bool oka = kv_ok[2 * kb], okb = kv_ok[2 * kb + 1];
      const device bfloat* va = kl[2 * kb];
      const device bfloat* vb = kl[2 * kb + 1];
      TF_UNROLL
      for (short c = 0; c < 4; ++c) {
        const bfloat4 v0a = oka ? *reinterpret_cast<const device bfloat4*>(va + 32u * uint(c)) : bfloat4(bfloat(0.0f));
        const bfloat4 v0b = okb ? *reinterpret_cast<const device bfloat4*>(vb + 32u * uint(c)) : bfloat4(bfloat(0.0f));
        const bfloat4 v1a = oka ? *reinterpret_cast<const device bfloat4*>(va + 32u * uint(c) + 16u) : bfloat4(bfloat(0.0f));
        const bfloat4 v1b = okb ? *reinterpret_cast<const device bfloat4*>(vb + 32u * uint(c) + 16u) : bfloat4(bfloat(0.0f));
        const tfp::frag<bfloat> v0 = tfp::frag<bfloat>(v0a, v0b);
        const tfp::frag<bfloat> v1 = tfp::frag<bfloat>(v1a, v1b);
        tfp::mma_16x32<false, false>(acc[c][0], acc[c][1], p1[kb], v0, v1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device bfloat* obase_row = olat + ulong(row_idx) * NAX_LAT + d0 + uint(home.x);
  const float inv_l0 = l[0] == 0.0f ? 0.0f : (1.0f / l[0]);
  const float inv_l1 = l[1] == 0.0f ? 0.0f : (1.0f / l[1]);
  const ulong ha_off = ulong(h0 + uint(home.y)) * a.rows * NAX_LAT;
  const ulong hb_off = ulong(h0 + uint(home.y) + 8u) * a.rows * NAX_LAT;
  TF_UNROLL
  for (short c = 0; c < 4; ++c) {
    TF_UNROLL
    for (short j = 0; j < 2; ++j) {
      const uint col = 32u * uint(c) + 16u * uint(j);
      *reinterpret_cast<device bfloat4*>(obase_row + ha_off + col) =
          bfloat4(float4(acc[c][j][0], acc[c][j][1], acc[c][j][2], acc[c][j][3]) * inv_l0);
      *reinterpret_cast<device bfloat4*>(obase_row + hb_off + col) =
          bfloat4(float4(acc[c][j][4], acc[c][j][5], acc[c][j][6], acc[c][j][7]) * inv_l1);
    }
  }
}

// Metal 4 matmul2d Causal FlashMLA: 32 heads x 1 row/TG, BK=128, pos<2048; a.pad2 packs row0 | (sub_rows << 16).
[[max_total_threads_per_threadgroup(256)]]
kernel void glm_mla_attend_m4(const device bfloat* qkv [[buffer(0)]], const device MlaNaxRow* rows_tab [[buffer(1)]],
                              const device bfloat* cache [[buffer(2)]], constant MlaNaxArgs& a [[buffer(3)]],
                              device bfloat* olat [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const uint row0 = a.pad2 & 0xFFFFu;
  const uint sub_rows = (a.pad2 >> 16) ? (a.pad2 >> 16) : a.rows;
  const uint r = row0 + (sub_rows - 1u) - tg.x;
  const uint h0 = tg.y * 32u;
  if (h0 >= a.heads) return;
  const MlaNaxRow row = rows_tab[r];
  const uint nkeys = row.pos + 1u;
  threadgroup float sm_s[32 * 128]; // 16 KB (aliased as bfloat sm_p[32 * 128] = 8 KB)
  threadgroup bfloat* sm_p = reinterpret_cast<threadgroup bfloat*>(sm_s);
  threadgroup float sm_m[32], sm_l[32], sm_corr[32];
  if (tid < 32u) {
    sm_m[tid] = -INFINITY;
    sm_l[tid] = 0.0f;
  }

  const device bfloat* q_row = qkv + (ulong(r) * a.heads + h0) * NAX_KEY;
  const device bfloat* kv_base = cache + ulong(row.slot) * a.slot_keys * NAX_KEY;
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ(const_cast<device bfloat*>(q_row), dextents<int, 2>(int(NAX_KEY), 32));
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tK(const_cast<device bfloat*>(kv_base), dextents<int, 2>(int(NAX_KEY), int(nkeys)));
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tP(sm_p, dextents<int, 2>(128, 32));

  constexpr auto desc_qk = matmul2d_descriptor(32, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(32, 256, dynamic_extent, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

  auto sQ_full = tQ.slice<576, 32>(0, 0);
  auto sP0 = tP.slice<128, 32>(0, 0);
  auto sV0 = tK.slice<256, 128>(0, 0);
  auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(sP0), decltype(sV0), float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(sP0), decltype(sV0), float>();
  for (int i = 0; i < (int)o0.get_capacity(); ++i) {
    o0[i] = 0.0f;
    o1[i] = 0.0f;
  }

  for (uint k0 = 0u; k0 < nkeys; k0 += 128u) {
    const uint k_valid = min(128u, nkeys - k0);
    auto sK = tK.slice<576, 128>(0, int(k0));
    auto acc_s = op_qk.template get_destination_cooperative_tensor<decltype(sQ_full), decltype(sK), float>();
    op_qk.run(sQ_full, sK, acc_s);
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_s, dextents<int, 2>(128, 32));
    auto sS = tS.slice(0, 0);
    acc_s.store(sS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bfloat p_reg[4][4];
    TF_UNROLL
    for (uint hh = 0u; hh < 4u; ++hh) {
      const uint h = sg + hh * 8u;
      float v[4], rm = -INFINITY;
      TF_UNROLL
      for (uint j = 0u; j < 4u; ++j) {
        const uint c = lane * 4u + j;
        v[j] = (c < k_valid) ? (sm_s[h * 128u + c] * a.scale) : -INFINITY;
        rm = max(rm, v[j]);
      }
      rm = simd_max(rm);
      const float m_old = sm_m[h];
      const float m_new = max(m_old, rm);
      const float corr = precise::exp(m_old - m_new);
      float rs = 0.0f;
      TF_UNROLL
      for (uint j = 0u; j < 4u; ++j) {
        const uint c = lane * 4u + j;
        const float pv = (c < k_valid) ? precise::exp(v[j] - m_new) : 0.0f;
        p_reg[hh][j] = bfloat(pv);
        rs += pv;
      }
      rs = simd_sum(rs);
      if (lane == 0u) {
        sm_m[h] = m_new;
        sm_l[h] = fma(sm_l[h], corr, rs);
        sm_corr[h] = corr;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (uint hh = 0u; hh < 4u; ++hh) {
      const uint h = sg + hh * 8u;
      TF_UNROLL
      for (uint j = 0u; j < 4u; ++j) sm_p[h * 128u + lane * 4u + j] = p_reg[hh][j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k0 > 0u) {
      for (int i = 0; i < (int)o0.get_capacity(); ++i) {
        const float c = sm_corr[o0.get_multidimensional_index(i)[1]];
        o0[i] *= c;
        o1[i] *= c;
      }
    }
    auto sV_0 = tK.slice<256, 128>(0, int(k0));
    auto sV_1 = tK.slice<256, 128>(256, int(k0));
    op_pv.run(sP0, sV_0, o0);
    op_pv.run(sP0, sV_1, o1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Store bfloat directly into [heads, rows, 512] (half write bytes + 100% contiguous per head for zero-TG uv_m4!).
  for (int i = 0; i < (int)o0.get_capacity(); ++i) {
    auto idx = o0.get_multidimensional_index(i);
    const uint h_loc = uint(idx[1]);
    const float invl = precise::divide(1.0f, sm_l[h_loc]);
    device bfloat* od = olat + (ulong(h0 + h_loc) * a.rows + r) * NAX_LAT;
    od[idx[0]] = bfloat(o0[i] * invl);
    od[256u + idx[0]] = bfloat(o1[i] * invl);
  }
}

// Dequants W_uk[448*(head0+h)+d, lat] FP8_BLOCK transposed into w_uk_t[h, lat, d] bf16 (runs alongside q_b).
[[max_total_threads_per_threadgroup(256)]]
kernel void glm_mla_dequant_uk_bf16(const device uchar* W [[buffer(0)]], constant MlaNaxArgs& a [[buffer(1)]],
                                    device bfloat* w_uk_t [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                                    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint lat0 = tg.x * 64u, d0 = tg.y * 16u, h = tg.z;
  if (h >= a.heads) return;
  const uint hg = a.head0 + h, o_base = 448u * hg;
  const device uchar* fp8 = W + a.kvb;
  const device float* scale = reinterpret_cast<const device float*>(W + a.kvb_scale);
  threadgroup bfloat tile[64 * 17]; // 2.1 KB, bank-conflict free transpose
  const uint ty = tid >> 4;         // 0..15 (d offset)
  const uint tx4 = (tid & 15u) * 4u; // 0..60 (lat offset)
  const uint d_abs = o_base + d0 + ty;
  const uint lat_abs = lat0 + tx4;
  const float sc = scale[ulong(d_abs >> 7) * a.kvb_in_blocks + (lat_abs >> 7)] * 256.0f;
  const uint q = *reinterpret_cast<const device uint*>(fp8 + ulong(d_abs) * NAX_LAT + lat_abs);
  const ushort h0 = ushort(((q & 0x80u) << 8) | ((q & 0x7Fu) << 7));
  const ushort h1 = ushort((((q >> 8) & 0x80u) << 8) | (((q >> 8) & 0x7Fu) << 7));
  const ushort h2 = ushort((((q >> 16) & 0x80u) << 8) | (((q >> 16) & 0x7Fu) << 7));
  const ushort h3 = ushort((((q >> 24) & 0x80u) << 8) | (((q >> 24) & 0x7Fu) << 7));
  tile[(tx4 + 0u) * 17u + ty] = bfloat(float(as_type<half>(h0)) * sc);
  tile[(tx4 + 1u) * 17u + ty] = bfloat(float(as_type<half>(h1)) * sc);
  tile[(tx4 + 2u) * 17u + ty] = bfloat(float(as_type<half>(h2)) * sc);
  tile[(tx4 + 3u) * 17u + ty] = bfloat(float(as_type<half>(h3)) * sc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint r_lat = tid >> 2;         // 0..63
  const uint c4 = (tid & 3u) * 4u;     // 0..12
  const bfloat4 out = bfloat4(tile[r_lat * 17u + c4 + 0u], tile[r_lat * 17u + c4 + 1u],
                              tile[r_lat * 17u + c4 + 2u], tile[r_lat * 17u + c4 + 3u]);
  *reinterpret_cast<device bfloat4*>(w_uk_t + (ulong(h) * NAX_LAT + lat0 + r_lat) * NAX_NOPE + d0 + c4) = out;
}

// Zero-TG Metal 4 matmul2d<64, 128> MLA absorb: q_bf @ w_uk_t^T + rope -> qkv[rows, heads, 576] (4 SGs).
[[max_total_threads_per_threadgroup(128)]]
kernel void glm_mla_absorb_m4(const device bfloat* q_bf [[buffer(0)]], const device bfloat* w_uk_t [[buffer(1)]],
                              const device MlaNaxRow* rows_tab [[buffer(2)]], constant MlaNaxArgs& a [[buffer(3)]],
                              device bfloat* qkv [[buffer(4)]], const device float* inv [[buffer(5)]],
                              uint tid [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const uint lat0 = tg.x * 128u, h = tg.y, r0 = tg.z * 64u;
  if (r0 >= a.rows || h >= a.heads) return;
  constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_extent, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(const_cast<device bfloat*>(q_bf), dextents<int, 2>(int(a.q_stride), int(a.rows)));
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tB(const_cast<device bfloat*>(w_uk_t + ulong(h) * NAX_LAT * NAX_NOPE), dextents<int, 2>(int(NAX_NOPE), int(NAX_LAT)));
  auto sA = tA.slice<192, 64>(int(h * NAX_QK), int(r0));
  auto sB = tB.slice<192, 128>(0, int(lat0));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
  op.run(sA, sB, acc);
  auto out_ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), bfloat>();
  for (int i = 0; i < (int)acc.get_capacity(); ++i) out_ct[i] = bfloat(acc[i]);
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tC(qkv, dextents<int, 2>(int(a.heads * NAX_KEY), int(a.rows)));
  auto sC = tC.slice(int(h * NAX_KEY + lat0), int(r0));
  out_ct.store(sC);
  if (tg.x == 0u) {
    const uint pair_i = tid & 31u;
    const uint row_step = tid >> 5;
    for (uint dr = row_step; dr < 64u; dr += 4u) {
      const uint r = r0 + dr;
      if (r >= a.rows) break;
      const device bfloat* xr = q_bf + ulong(r) * a.q_stride + h * NAX_QK + NAX_NOPE;
      const float2 o = glm_nax_rope(float(xr[2u * pair_i]), float(xr[2u * pair_i + 1u]), rows_tab[r].pos, inv, pair_i);
      const ulong dst = (ulong(r) * a.heads + h) * NAX_KEY + NAX_LAT;
      qkv[dst + pair_i] = bfloat(o.x);
      qkv[dst + 32u + pair_i] = bfloat(o.y);
    }
  }
}

// Dequants W_uv[448*(head0+h)+192+nr, k] FP8_BLOCK -> w_uv_bf[h, nr, k] bf16 (runs alongside attendM4).
[[max_total_threads_per_threadgroup(256)]]
kernel void glm_mla_dequant_uv_bf16(const device uchar* W [[buffer(0)]], constant MlaNaxArgs& a [[buffer(1)]],
                                    device bfloat* w_uv_bf [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                                    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint nr = tg.y * 8u + (tid >> 5);
  const uint k = tg.x * 128u + (tid & 31u) * 4u;
  const uint h = tg.z;
  if (h >= a.heads || nr >= 256u) return;
  const uint hg = a.head0 + h;
  const uint o_abs = 448u * hg + NAX_NOPE + nr;
  const device uchar* fp8 = W + a.kvb;
  const device float* scale = reinterpret_cast<const device float*>(W + a.kvb_scale);
  const float sc = scale[ulong(o_abs >> 7) * a.kvb_in_blocks + (k >> 7)] * 256.0f;
  const uint q = *reinterpret_cast<const device uint*>(fp8 + ulong(o_abs) * NAX_LAT + k);
  const ushort h0 = ushort(((q & 0x80u) << 8) | ((q & 0x7Fu) << 7));
  const ushort h1 = ushort((((q >> 8) & 0x80u) << 8) | (((q >> 8) & 0x7Fu) << 7));
  const ushort h2 = ushort((((q >> 16) & 0x80u) << 8) | (((q >> 16) & 0x7Fu) << 7));
  const ushort h3 = ushort((((q >> 24) & 0x80u) << 8) | (((q >> 24) & 0x7Fu) << 7));
  *reinterpret_cast<device bfloat4*>(w_uv_bf + (ulong(h) * 256ul + nr) * NAX_LAT + k) =
      bfloat4(bfloat(float(as_type<half>(h0)) * sc), bfloat(float(as_type<half>(h1)) * sc),
              bfloat(float(as_type<half>(h2)) * sc), bfloat(float(as_type<half>(h3)) * sc));
}

// Zero-TG Metal 4 matmul2d<128, 128> uv_g: olat_bf @ w_uv_bf^T -> o_out (bf16 when pad2==0, fp32 otherwise).
[[max_total_threads_per_threadgroup(256)]]
kernel void glm_mla_uv_m4(const device bfloat* olat_bf [[buffer(0)]], const device bfloat* w_uv_bf [[buffer(1)]],
                          constant MlaNaxArgs& a [[buffer(2)]], device uchar* o_out [[buffer(3)]],
                          uint3 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 128u, h = tg.y, r0 = tg.z * 128u;
  if (r0 >= a.rows || h >= a.heads) return;
  constexpr auto desc = matmul2d_descriptor(128, 128, dynamic_extent, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<8>> op;
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(const_cast<device bfloat*>(olat_bf + ulong(h) * a.rows * NAX_LAT), dextents<int, 2>(int(NAX_LAT), int(a.rows)));
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tB(const_cast<device bfloat*>(w_uv_bf + ulong(h) * 256ul * NAX_LAT), dextents<int, 2>(int(NAX_LAT), 256));
  auto sA = tA.slice<512, 128>(0, int(r0));
  auto sB = tB.slice<512, 128>(0, int(n0));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
  op.run(sA, sB, acc);
  if (a.pad2 == 0u) {
    auto out_ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), bfloat>();
    for (int i = 0; i < (int)acc.get_capacity(); ++i) out_ct[i] = bfloat(acc[i]);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tC(reinterpret_cast<device bfloat*>(o_out), dextents<int, 2>(int(a.heads * 256u), int(a.rows)));
    auto sC = tC.slice(int(h * 256u + n0), int(r0));
    out_ct.store(sC);
  } else {
    tensor<device float, dextents<int, 2>, tensor_inline> tC(reinterpret_cast<device float*>(o_out), dextents<int, 2>(int(a.heads * 256u), int(a.rows)));
    auto sC = tC.slice(int(h * 256u + n0), int(r0));
    acc.store(sC);
  }
}
#else
kernel void glm_mla_absorb_nax(const device float* q [[buffer(0)]], const device uchar* W [[buffer(1)]],
                               const device MlaNaxRow* rows_tab [[buffer(2)]], constant MlaNaxArgs& a [[buffer(3)]],
                               device bfloat* qlat [[buffer(4)]], device bfloat* qrope [[buffer(5)]],
                               const device float* inv [[buffer(6)]]) {
  (void)q; (void)W; (void)rows_tab; (void)a; (void)qlat; (void)qrope; (void)inv;
}
kernel void glm_mla_attend_nax(const device bfloat* qlat [[buffer(0)]], const device bfloat* qrope [[buffer(1)]],
                               const device MlaNaxRow* rows_tab [[buffer(2)]], const device uint* keys [[buffer(3)]],
                               const device bfloat* cache [[buffer(4)]], constant MlaNaxArgs& a [[buffer(5)]],
                               device bfloat* olat [[buffer(6)]]) {
  (void)qlat; (void)qrope; (void)rows_tab; (void)keys; (void)cache; (void)a; (void)olat;
}
kernel void glm_mla_attend_m4(const device bfloat* qkv [[buffer(0)]], const device MlaNaxRow* rows_tab [[buffer(1)]],
                              const device bfloat* cache [[buffer(2)]], constant MlaNaxArgs& a [[buffer(3)]],
                              device bfloat* olat [[buffer(4)]]) {
  (void)qkv; (void)rows_tab; (void)cache; (void)a; (void)olat;
}
kernel void glm_mla_dequant_uk_bf16(const device uchar* W [[buffer(0)]], constant MlaNaxArgs& a [[buffer(1)]],
                                    device bfloat* w_uk_t [[buffer(2)]]) {
  (void)W; (void)a; (void)w_uk_t;
}
kernel void glm_mla_absorb_m4(const device bfloat* q_bf [[buffer(0)]], const device bfloat* w_uk_t [[buffer(1)]],
                              const device MlaNaxRow* rows_tab [[buffer(2)]], constant MlaNaxArgs& a [[buffer(3)]],
                              device bfloat* qkv [[buffer(4)]], const device float* inv [[buffer(5)]]) {
  (void)q_bf; (void)w_uk_t; (void)rows_tab; (void)a; (void)qkv; (void)inv;
}
kernel void glm_mla_dequant_uv_bf16(const device uchar* W [[buffer(0)]], constant MlaNaxArgs& a [[buffer(1)]],
                                    device bfloat* w_uv_bf [[buffer(2)]]) {
  (void)W; (void)a; (void)w_uv_bf;
}
kernel void glm_mla_uv_m4(const device bfloat* olat_bf [[buffer(0)]], const device bfloat* w_uv_bf [[buffer(1)]],
                          constant MlaNaxArgs& a [[buffer(2)]], device uchar* o_out [[buffer(3)]]) {
  (void)olat_bf; (void)w_uv_bf; (void)a; (void)o_out;
}
#endif
