// DeepSeek V4.1 Metal 4 NAX FP4 indexer scores: 64 rows x 32 keys, shared decoded keys, 0-ULP bit-exact.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
#pragma METAL fp contract(off)

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

#define IH 32u
#define ID 128u
#define CBS 8u
#define QROW 2048u
#define QSROW 128u
#define IX_NAX_KPAD 144u
#define UNR _Pragma("clang loop unroll(full)")

struct TfDsv41IxNaxArgs {
  uint rows, keys, start, ratio, chunk, out_stride, w_stride, ik_stride, mask_stride;
  float w_scale;
};

static inline float tf_ixn_e8m0(const uint c) {
  return c == 255u ? as_type<float>(0x7FC00000u) : (c == 0u ? as_type<float>(0x00400000u) : as_type<float>(c << 23));
}

static inline float tf_ixn_relu(const float x) {
  return (x != x || x > 0.0f) ? x : 0.0f;
}

static inline short2 tf_ixn_home(ushort l) {
  return short2(short((l & 8u) + ((l & 1u) << 2u)), short(((l & 16u) >> 2u) | ((l >> 1u) & 3u)));
}

#define IX_L2R(h) {0.0h,h},{0.5h,h},{1.0h,h},{1.5h,h},{2.0h,h},{3.0h,h},{4.0h,h},{6.0h,h},{-0.0h,h},{-0.5h,h},{-1.0h,h},{-1.5h,h},{-2.0h,h},{-3.0h,h},{-4.0h,h},{-6.0h,h}
constant constexpr half2 tf_ixn_lut2[256] = {
  IX_L2R(0.0h), IX_L2R(0.5h), IX_L2R(1.0h), IX_L2R(1.5h), IX_L2R(2.0h), IX_L2R(3.0h), IX_L2R(4.0h), IX_L2R(6.0h),
  IX_L2R(-0.0h), IX_L2R(-0.5h), IX_L2R(-1.0h), IX_L2R(-1.5h), IX_L2R(-2.0h), IX_L2R(-3.0h), IX_L2R(-4.0h), IX_L2R(-6.0h),
};
#undef IX_L2R

// Scores 64 query rows (4 simdgroups x 16 rows) against 32 keys per tile via 16x32x16 NAX half->f32 MMA.
template <bool MASKED>
static inline void tf_ix_nax_run(
    const device uchar* Q, const device uchar* QS, const device bfloat* W, const device uchar* IK,
    device float* S, const device uchar* CM, constant TfDsv41IxNaxArgs& a, uint2 tg, uint tid, uint sg,
    uint lane, threadgroup half (&tg_k)[32][IX_NAX_KPAD], threadgroup float (&tg_sk)[4][32],
    threadgroup uint (&tg_sg_live)[4]) {
  using namespace mpp::tensor_ops;
  const uint tg_r0 = tg.y * 64u;
  if (tg_r0 >= a.rows) return;

  const short2 hm = tf_ixn_home(ushort(lane));
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const uint sg_r0 = tg_r0 + sg * 16u;
  const uint ra = sg_r0 + hy, rb = sg_r0 + hy + 8u;
  const bool ra_ok = ra < a.rows, rb_ok = rb < a.rows;
  const uint row_a = ra_ok ? ra : (a.rows - 1u);
  const uint row_b = rb_ok ? rb : (a.rows - 1u);
  const uint vis_a = (a.start + row_a) / a.ratio;
  const uint vis_b = (a.start + row_b) / a.ratio;
  const uint sg_vmax = sg_r0 < a.rows ? (a.start + min(sg_r0 + 16u, a.rows) - 1u) / a.ratio : 0u;
  const uint tg_vmax = (a.start + min(tg_r0 + 64u, a.rows) - 1u) / a.ratio;

  const uint first = tg.x * a.chunk;
  const uint last = min(first + a.chunk, a.keys);
  const uint rvis_a = MASKED ? min(vis_a, last) : 0u;
  const uint rvis_b = MASKED ? min(vis_b, last) : 0u;
  const size_t cm_a = MASKED ? size_t(row_a) * a.mask_stride : 0u;
  const size_t cm_b = MASKED ? size_t(row_b) * a.mask_stride : 0u;
  const device uchar* qa_ptr = Q + size_t(row_a) * QROW;
  const device uchar* qb_ptr = Q + size_t(row_b) * QROW;

  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto shape_mac = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  matmul2d<shape_mac, execution_simdgroup> op_mac;
  auto la = op_mul.template get_left_input_cooperative_tensor<half, half, float>();
  auto rb_t = op_mul.template get_right_input_cooperative_tensor<half, half, float>();

  const uint ki = tid >> 2u;
  const uint qi = tid & 3u;
  const uint b_off = qi * 16u;

  for (uint key0 = first; key0 < last; key0 += 32u) {
    if (key0 >= tg_vmax) {
      for (uint k0 = key0; k0 < last; k0 += 32u) {
        if (ra_ok) {
          UNR for (uint c = 0u; c < 4u; ++c) {
            const uint k_lo = k0 + hx + c;
            if (k_lo < last) S[size_t(row_a) * a.out_stride + k_lo] = -INFINITY;
            const uint k_hi = k0 + 16u + hx + c;
            if (k_hi < last) S[size_t(row_a) * a.out_stride + k_hi] = -INFINITY;
          }
        }
        if (rb_ok) {
          UNR for (uint c = 0u; c < 4u; ++c) {
            const uint k_lo = k0 + hx + c;
            if (k_lo < last) S[size_t(row_b) * a.out_stride + k_lo] = -INFINITY;
            const uint k_hi = k0 + 16u + hx + c;
            if (k_hi < last) S[size_t(row_b) * a.out_stride + k_hi] = -INFINITY;
          }
        }
      }
      break;
    }

    bool sg_live = sg_r0 < a.rows && key0 < sg_vmax;
    if (MASKED && sg_live) {
      bool hit = false;
      if (ra_ok && key0 < rvis_a) {
        const uint b0 = key0 / CBS;
        const uint b1 = min(key0 + 31u, rvis_a - 1u) / CBS;
        for (uint b = b0; b <= b1; ++b) hit = hit || CM[cm_a + b] != 0u;
      }
      if (rb_ok && key0 < rvis_b) {
        const uint b0 = key0 / CBS;
        const uint b1 = min(key0 + 31u, rvis_b - 1u) / CBS;
        for (uint b = b0; b <= b1; ++b) hit = hit || CM[cm_b + b] != 0u;
      }
      sg_live = simd_any(hit);
    }

    if (MASKED) {
      if (lane == 0u) tg_sg_live[sg] = sg_live ? 1u : 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const bool any_tg = (tg_sg_live[0] | tg_sg_live[1] | tg_sg_live[2] | tg_sg_live[3]) != 0u;
      if (!any_tg) {
        if (ra_ok) {
          UNR for (uint c = 0u; c < 4u; ++c) {
            const uint k_lo = key0 + hx + c;
            if (k_lo < last) S[size_t(row_a) * a.out_stride + k_lo] = -INFINITY;
            const uint k_hi = key0 + 16u + hx + c;
            if (k_hi < last) S[size_t(row_a) * a.out_stride + k_hi] = -INFINITY;
          }
        }
        if (rb_ok) {
          UNR for (uint c = 0u; c < 4u; ++c) {
            const uint k_lo = key0 + hx + c;
            if (k_lo < last) S[size_t(row_b) * a.out_stride + k_lo] = -INFINITY;
            const uint k_hi = key0 + 16u + hx + c;
            if (k_hi < last) S[size_t(row_b) * a.out_stride + k_hi] = -INFINITY;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        continue;
      }
    }

    // Cooperatively decode 32 keys (4 threads/key x 32 dims) into shared TG-SRAM once for all 4 simdgroups.
    const uint k_idx = min(key0 + ki, a.keys - 1u);
    const device uchar* ik = IK + size_t(k_idx) * a.ik_stride;
    threadgroup half4* dst = (threadgroup half4*)(&tg_k[ki][qi * 32u]);
    UNR for (uint w = 0u; w < 8u; ++w) {
      const uchar b0 = ik[b_off + 2u * w];
      const uchar b1 = ik[b_off + 2u * w + 1u];
      dst[w] = half4(tf_ixn_lut2[b0], tf_ixn_lut2[b1]);
    }
    tg_sk[qi][ki] = tf_ixn_e8m0(ik[ID / 2u + qi]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sacc[16];
    UNR for (uint e = 0u; e < 16u; ++e) sacc[e] = 0.0f;

    if (sg_live) {
      const uint hx_half = hx >> 1u;
      for (uint h = 0u; h < IH; ++h) {
        const float wv_a = float(W[size_t(row_a) * a.w_stride + h]) * a.w_scale;
        const float wv_b = float(W[size_t(row_b) * a.w_stride + h]) * a.w_scale;
        const uchar4 qsa4 = *(const device uchar4*)(QS + size_t(row_a) * QSROW + h * 4u);
        const uchar4 qsb4 = *(const device uchar4*)(QS + size_t(row_b) * QSROW + h * 4u);
        const device uchar* qa_h = qa_ptr + h * (ID / 2u) + hx_half;
        const device uchar* qb_h = qb_ptr + h * (ID / 2u) + hx_half;
        ushort qa_v[8], qb_v[8];
        UNR for (uint u = 0u; u < 8u; ++u) {
          qa_v[u] = *(const device ushort*)(qa_h + u * 8u);
          qb_v[u] = *(const device ushort*)(qb_h + u * 8u);
        }
        float s01[16], s23[16];

        UNR for (uint g = 0u; g < 4u; ++g) {
          const float qsa = tf_ixn_e8m0(qsa4[g]);
          const float qsb = tf_ixn_e8m0(qsb4[g]);
          auto acc = op_mul.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(la)>, metal::remove_addrspace_t<decltype(rb_t)>, float>();

          UNR for (uint kk = 0u; kk < 2u; ++kk) {
            const uint d0 = g * 32u + kk * 16u + hx;
            const ushort qa16 = qa_v[g * 2u + kk];
            const ushort qb16 = qb_v[g * 2u + kk];
            const half2 qa_lo = tf_ixn_lut2[qa16 & 0xFFu], qa_hi = tf_ixn_lut2[qa16 >> 8u];
            const half2 qb_lo = tf_ixn_lut2[qb16 & 0xFFu], qb_hi = tf_ixn_lut2[qb16 >> 8u];
            la[0] = qa_lo.x; la[1] = qa_lo.y; la[2] = qa_hi.x; la[3] = qa_hi.y;
            la[4] = qb_lo.x; la[5] = qb_lo.y; la[6] = qb_hi.x; la[7] = qb_hi.y;

            const half4 k0 = *(const threadgroup half4*)(&tg_k[hy][d0]);
            const half4 k1 = *(const threadgroup half4*)(&tg_k[hy + 8u][d0]);
            const half4 k2 = *(const threadgroup half4*)(&tg_k[hy + 16u][d0]);
            const half4 k3 = *(const threadgroup half4*)(&tg_k[hy + 24u][d0]);
            rb_t[0] = k0[0]; rb_t[1] = k0[1]; rb_t[2] = k0[2]; rb_t[3] = k0[3];
            rb_t[4] = k1[0]; rb_t[5] = k1[1]; rb_t[6] = k1[2]; rb_t[7] = k1[3];
            rb_t[8] = k2[0]; rb_t[9] = k2[1]; rb_t[10] = k2[2]; rb_t[11] = k2[3];
            rb_t[12] = k3[0]; rb_t[13] = k3[1]; rb_t[14] = k3[2]; rb_t[15] = k3[3];

            if (kk == 0u) op_mul.run(la, rb_t, acc);
            else op_mac.run(la, rb_t, acc);
          }

          const float4 skl4 = *(const threadgroup float4*)(&tg_sk[g][hx]);
          const float4 skh4 = *(const threadgroup float4*)(&tg_sk[g][16u + hx]);
          UNR for (uint c = 0u; c < 4u; ++c) {
            const float skl = skl4[c];
            const float skh = skh4[c];
            const float v0 = (acc[c] * qsa) * skl;
            const float v1 = (acc[4u + c] * qsb) * skl;
            const float v2 = (acc[8u + c] * qsa) * skh;
            const float v3 = (acc[12u + c] * qsb) * skh;
            if (g == 0u) {
              s01[c] = v0; s01[4u + c] = v1; s01[8u + c] = v2; s01[12u + c] = v3;
            } else if (g == 1u) {
              s01[c] += v0; s01[4u + c] += v1; s01[8u + c] += v2; s01[12u + c] += v3;
            } else if (g == 2u) {
              s23[c] = v0; s23[4u + c] = v1; s23[8u + c] = v2; s23[12u + c] = v3;
            } else {
              sacc[c] += tf_ixn_relu(s01[c] + (s23[c] + v0)) * wv_a;
              sacc[4u + c] += tf_ixn_relu(s01[4u + c] + (s23[4u + c] + v1)) * wv_b;
              sacc[8u + c] += tf_ixn_relu(s01[8u + c] + (s23[8u + c] + v2)) * wv_a;
              sacc[12u + c] += tf_ixn_relu(s01[12u + c] + (s23[12u + c] + v3)) * wv_b;
            }
          }
        }
      }
    }

    if (ra_ok) {
      UNR for (uint c = 0u; c < 4u; ++c) {
        const uint k_lo = key0 + hx + c;
        if (k_lo < last) {
          const bool live = k_lo < vis_a && (!MASKED || CM[cm_a + k_lo / CBS] != 0u);
          S[size_t(row_a) * a.out_stride + k_lo] = live ? sacc[c] : -INFINITY;
        }
        const uint k_hi = key0 + 16u + hx + c;
        if (k_hi < last) {
          const bool live = k_hi < vis_a && (!MASKED || CM[cm_a + k_hi / CBS] != 0u);
          S[size_t(row_a) * a.out_stride + k_hi] = live ? sacc[8u + c] : -INFINITY;
        }
      }
    }
    if (rb_ok) {
      UNR for (uint c = 0u; c < 4u; ++c) {
        const uint k_lo = key0 + hx + c;
        if (k_lo < last) {
          const bool live = k_lo < vis_b && (!MASKED || CM[cm_b + k_lo / CBS] != 0u);
          S[size_t(row_b) * a.out_stride + k_lo] = live ? sacc[4u + c] : -INFINITY;
        }
        const uint k_hi = key0 + 16u + hx + c;
        if (k_hi < last) {
          const bool live = k_hi < vis_b && (!MASKED || CM[cm_b + k_hi / CBS] != 0u);
          S[size_t(row_b) * a.out_stride + k_hi] = live ? sacc[12u + c] : -INFINITY;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_ix_scores_nax(
    const device uchar* Q [[buffer(0)]], const device uchar* QS [[buffer(1)]], const device bfloat* W [[buffer(2)]],
    const device uchar* IK [[buffer(3)]], device float* S [[buffer(4)]], const device uchar* CM [[buffer(5)]],
    constant TfDsv41IxNaxArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half tg_k[32][IX_NAX_KPAD];
  threadgroup float tg_sk[4][32];
  threadgroup uint tg_sg_live[4];
  if (a.mask_stride == 0u) tf_ix_nax_run<false>(Q, QS, W, IK, S, CM, a, tg, tid, sg, lane, tg_k, tg_sk, tg_sg_live);
  else tf_ix_nax_run<true>(Q, QS, W, IK, S, CM, a, tg, tid, sg, lane, tg_k, tg_sk, tg_sg_live);
}
#endif
