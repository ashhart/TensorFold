// DeepSeek-V4.1 M5+ lossless fused prefill kernels: NAX hcmix, prenorm/post+actq, actq_v8, inplace RoPE, joinpost.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

#define TF_PF_TG 256u
#define TF_PF_MULT 4u
#define TF_PF_MIX 24u

inline float tf_pf_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }

inline int tf_pf_log2c(float v) {
  const uint b = as_type<uint>(v);
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline uint tf_pf_e4m3(float a) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
}

inline float tf_pf_e4m3v(uint c) { return float(as_type<half>(ushort((c & 0x7Fu) << 7))) * 256.0f; }

inline bfloat tf_pf_q1(float v, float inv_s, float s, bool bad) {
  const float q = tf_pf_e4m3v(tf_pf_e4m3(min(fabs(v) * inv_s, 448.0f))) * s;
  return bfloat(bad ? NAN : (signbit(v) ? -q : q));
}

// Exact 8-lane x 4-elem (32-element block) E4M3 act_quant round trip (0-ULP bit-identical to fused.metal).
inline bfloat4 tf_pf_actq4(float4 v) {
  bool bad = !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w);
  float amax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
  amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
  amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
  amax = max(amax, simd_shuffle_xor(amax, ushort(4)));
  uint bu = bad ? 1u : 0u;
  bu |= simd_shuffle_xor(bu, ushort(1));
  bu |= simd_shuffle_xor(bu, ushort(2));
  bu |= simd_shuffle_xor(bu, ushort(4));
  bad = (bu != 0u);
  const int e = tf_pf_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
  const float inv_s = tf_pf_pow2(-e), s = tf_pf_pow2(e);
  return bfloat4(tf_pf_q1(v.x, inv_s, s, bad), tf_pf_q1(v.y, inv_s, s, bad),
                 tf_pf_q1(v.z, inv_s, s, bad), tf_pf_q1(v.w, inv_s, s, bad));
}

// Exact 4-lane x 8-elem (32-element block) E4M3 act_quant round trip (0-ULP bit-identical to fused.metal).
inline void tf_pf_actq8(float4 v0, float4 v1, thread bfloat4& o0, thread bfloat4& o1) {
  bool bad = !isfinite(v0.x) || !isfinite(v0.y) || !isfinite(v0.z) || !isfinite(v0.w) ||
             !isfinite(v1.x) || !isfinite(v1.y) || !isfinite(v1.z) || !isfinite(v1.w);
  float amax = max(max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w))),
                   max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w))));
  amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
  amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
  uint bu = bad ? 1u : 0u;
  bu |= simd_shuffle_xor(bu, ushort(1));
  bu |= simd_shuffle_xor(bu, ushort(2));
  bad = (bu != 0u);
  const int e = tf_pf_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
  const float inv_s = tf_pf_pow2(-e), s = tf_pf_pow2(e);
  o0 = bfloat4(tf_pf_q1(v0.x, inv_s, s, bad), tf_pf_q1(v0.y, inv_s, s, bad),
               tf_pf_q1(v0.z, inv_s, s, bad), tf_pf_q1(v0.w, inv_s, s, bad));
  o1 = bfloat4(tf_pf_q1(v1.x, inv_s, s, bad), tf_pf_q1(v1.y, inv_s, s, bad),
               tf_pf_q1(v1.z, inv_s, s, bad), tf_pf_q1(v1.w, inv_s, s, bad));
}

struct TfPfHcMixArgs {
  uint dim, rows, iters;
  float eps, hc_eps, alpha;
};

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Multi-row Metal 4 NAX hcmix (BM=32, BN=32, BK=64, 4-SG, 16 KiB TGSM): shares FN [24][dim] across 32 rows.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_pf_hcmix_nax(
    const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]],
    const device float* SCALE [[buffer(2)]], const device float* BASE [[buffer(3)]],
    device float* PRE [[buffer(4)]], device float* POST [[buffer(5)]],
    device float* COMB [[buffer(6)]], constant TfPfHcMixArgs& a [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint BM = 32u, BN = 32u, BK = 64u;
  const uint r0 = tg * BM;
  if (r0 >= a.rows) return;
  const uint r_lim = min(BM, a.rows - r0);

  // 8 KiB Xtg (float) + 8 KiB Ftg (float) = 16.0 KiB TGSM (2 TGs/core); rows 24..31 of Ftg stay zero.
  alignas(16) threadgroup float Xtg[BM * BK];
  alignas(16) threadgroup float Ftg[BN * BK];

  {
    const uint m = 24u + (tid >> 4u);
    const uint k4 = tid & 15u;
    *(threadgroup float4*)(Ftg + m * BK + k4 * 4u) = float4(0.0f);
  }

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      int(BM), int(BN), int(BK), false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
  auto tX = metal::tensor<threadgroup float, metal::extents<int, int(BK), int(BM)>, metal::tensor_inline>(
      Xtg, metal::extents<int, int(BK), int(BM)>{});
  auto tF = metal::tensor<threadgroup float, metal::extents<int, int(BK), int(BN)>, metal::tensor_inline>(
      Ftg, metal::extents<int, int(BK), int(BN)>{});
  auto acc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tF), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  // 128 threads = 32 rows x 4 quarters (16 bf16 = 2 uint4 per thread per K-step).
  const uint rl = tid >> 2u;
  const uint q4 = tid & 3u;
  const bool row_ok = rl < r_lim;
  const device bfloat* xrow = X + ulong(r0 + min(rl, r_lim - 1u)) * a.dim;
  float ss_q = 0.0f;

  for (uint k = 0u; k < a.dim; k += BK) {
    threadgroup float4* xd = (threadgroup float4*)(Xtg + rl * BK + q4 * 16u);
    if (row_ok) {
      const device uint4* xs = (const device uint4*)(xrow + k + q4 * 16u);
      _Pragma("clang loop unroll(full)") for (uint u = 0u; u < 2u; ++u) {
        const uint4 v = xs[u];
        const float4 f0 = float4(float2(as_type<bfloat2>(v[0])), float2(as_type<bfloat2>(v[1])));
        const float4 f1 = float4(float2(as_type<bfloat2>(v[2])), float2(as_type<bfloat2>(v[3])));
        xd[2u * u] = f0;
        xd[2u * u + 1u] = f1;
        ss_q += (f0.x * f0.x + f0.y * f0.y) + (f0.z * f0.z + f0.w * f0.w) +
                (f1.x * f1.x + f1.y * f1.y) + (f1.z * f1.z + f1.w * f1.w);
      }
    } else {
      _Pragma("clang loop unroll(full)") for (uint u = 0u; u < 4u; ++u) xd[u] = float4(0.0f);
    }

    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 3u; ++j) {
      const uint idx = j * 128u + tid;
      *(threadgroup float4*)(Ftg + (idx >> 4u) * BK + (idx & 15u) * 4u) =
          *(const device float4*)(FN + ulong(idx >> 4u) * a.dim + k + (idx & 15u) * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tX, tF, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Fold the 4 quarters of each row's ss (all 4 lanes are in the same simdgroup).
  float ss_row = ss_q + simd_shuffle_xor(ss_q, ushort(1));
  ss_row += simd_shuffle_xor(ss_row, ushort(2));
  threadgroup float* dot_tg = Ftg; // 32*24 = 768 floats + 32 ss = 800 <= 2048 floats.
  threadgroup float* ss_tg = Ftg + BM * TF_PF_MIX;
  if (q4 == 0u) ss_tg[rl] = ss_row;
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint m = uint(idx[0]), rloc = uint(idx[1]);
    if (m < TF_PF_MIX) dot_tg[rloc * TF_PF_MIX + m] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid >= r_lim) return;
  const uint r = r0 + tid;
  const float inv = precise::rsqrt(ss_tg[tid] / float(a.dim) + a.eps);
  float mix[TF_PF_MIX];
  for (uint m = 0u; m < TF_PF_MIX; ++m) mix[m] = dot_tg[tid * TF_PF_MIX + m] * inv;

  float c[TF_PF_MULT][TF_PF_MULT];
  for (uint j = 0u; j < TF_PF_MULT; ++j) {
    PRE[r * TF_PF_MULT + j] = precise::divide(1.0f, 1.0f + precise::exp(-(mix[j] * SCALE[0] + BASE[j]))) + a.hc_eps;
    const uint wj = 4u + j;
    POST[r * TF_PF_MULT + j] = a.alpha * precise::divide(1.0f, 1.0f + precise::exp(-(mix[wj] * SCALE[1] + BASE[wj])));
    for (uint k = 0u; k < TF_PF_MULT; ++k) c[j][k] = mix[8u + 4u * j + k] * SCALE[2] + BASE[8u + 4u * j + k];
  }
  for (uint j = 0u; j < TF_PF_MULT; ++j) {
    const float mx = max(max(c[j][0], c[j][1]), max(c[j][2], c[j][3]));
    float s = 0.0f;
    for (uint k = 0u; k < TF_PF_MULT; ++k) c[j][k] = precise::exp(c[j][k] - mx), s += c[j][k];
    for (uint k = 0u; k < TF_PF_MULT; ++k) c[j][k] = precise::divide(c[j][k], s) + a.hc_eps;
  }
  for (uint it = 0u; it < a.iters; ++it) {
    if (it > 0u) {
      for (uint j = 0u; j < TF_PF_MULT; ++j) {
        const float s = ((c[j][0] + c[j][1]) + c[j][2]) + c[j][3];
        for (uint k = 0u; k < TF_PF_MULT; ++k) c[j][k] = precise::divide(c[j][k], s + a.hc_eps);
      }
    }
    for (uint k = 0u; k < TF_PF_MULT; ++k) {
      const float s = ((c[0][k] + c[1][k]) + c[2][k]) + c[3][k];
      for (uint j = 0u; j < TF_PF_MULT; ++j) c[j][k] = precise::divide(c[j][k], s + a.hc_eps);
    }
  }
  for (uint j = 0u; j < TF_PF_MULT; ++j)
    for (uint k = 0u; k < TF_PF_MULT; ++k) COMB[r * 16u + 4u * j + k] = c[j][k];
}
#endif

struct TfPfNormArgs {
  uint dim, rows;
  float eps;
};

// Vectorized bfloat4 fused hc_pre + rmsnorm + act_quant (dim % 32 == 0, dim <= 256*4*NV4).
template <uint NV4>
[[kernel, max_total_threads_per_threadgroup(TF_PF_TG)]] void tf_dsv41_pf_prenorm_actq(
    const device bfloat* X [[buffer(0)]], const device float* PRE [[buffer(1)]],
    const device float* Wt [[buffer(2)]], device bfloat* HN [[buffer(3)]],
    device bfloat* HQ [[buffer(4)]], constant TfPfNormArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8];
  const uint d4 = a.dim >> 2u;
  const device bfloat4* x = (const device bfloat4*)(X + ulong(r) * 4u * a.dim);
  const device float4* wt4 = (const device float4*)Wt;
  const device float* p = PRE + r * 4u;
  const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
  bfloat4 y[NV4];
  float s = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < NV4; ++j) {
    const uint i4 = t + 256u * j;
    if (i4 < d4) {
      const float4 h = ((p0 * float4(x[i4]) + p1 * float4(x[d4 + i4])) + p2 * float4(x[2u * d4 + i4])) +
                       p3 * float4(x[3u * d4 + i4]);
      const bfloat4 hb = bfloat4(h);
      y[j] = hb;
      const float4 hf = float4(hb);
      s += (hf.x * hf.x + hf.y * hf.y) + (hf.z * hf.z + hf.w * hf.w);
    }
  }
  s = simd_sum(s);
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0];
  for (uint k = 1u; k < 8u; ++k) tot += part[k];
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  device bfloat4* hn_row = (device bfloat4*)(HN + ulong(r) * a.dim);
  device bfloat4* hq_row = (device bfloat4*)(HQ + ulong(r) * a.dim);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < NV4; ++j) {
    const uint i4 = t + 256u * j;
    if (i4 < d4) {
      const bfloat4 hn = bfloat4(wt4[i4] * (float4(y[j]) * inv));
      hn_row[i4] = hn;
      hq_row[i4] = tf_pf_actq4(float4(hn));
    }
  }
}

template [[host_name("tf_dsv41_pf_prenorm_actq_v5")]] [[kernel]] decltype(tf_dsv41_pf_prenorm_actq<5>)
    tf_dsv41_pf_prenorm_actq<5>;
template [[host_name("tf_dsv41_pf_prenorm_actq_v8")]] [[kernel]] decltype(tf_dsv41_pf_prenorm_actq<8>)
    tf_dsv41_pf_prenorm_actq<8>;

// Vectorized bfloat4 fused hc_post(aout, x -> x1) + hc_pre(x1 -> h2) + rmsnorm(h2 -> hn2) + act_quant(hn2 -> hq2).
template <uint NV4>
[[kernel, max_total_threads_per_threadgroup(TF_PF_TG)]] void tf_dsv41_pf_post_prenorm_actq(
    const device bfloat* B [[buffer(0)]], const device bfloat* RES [[buffer(1)]],
    const device float* POST [[buffer(2)]], const device float* COMB [[buffer(3)]],
    const device float* PRE [[buffer(4)]], const device float* Wt [[buffer(5)]],
    device bfloat* X1 [[buffer(6)]], device bfloat* HN2 [[buffer(7)]],
    device bfloat* HQ2 [[buffer(8)]], constant TfPfNormArgs& a [[buffer(9)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8];
  const uint d4 = a.dim >> 2u;
  const device bfloat4* br = (const device bfloat4*)(B + ulong(r) * a.dim);
  const device bfloat4* res = (const device bfloat4*)(RES + ulong(r) * 4u * a.dim);
  const device float4* wt4 = (const device float4*)Wt;
  device bfloat4* x1 = (device bfloat4*)(X1 + ulong(r) * 4u * a.dim);
  const device float* po = POST + r * 4u;
  const device float* c = COMB + r * 16u;
  const device float* pr = PRE + r * 4u;
  const float po0 = po[0], po1 = po[1], po2 = po[2], po3 = po[3];
  const float p0 = pr[0], p1 = pr[1], p2 = pr[2], p3 = pr[3];
  const float c00 = c[0], c01 = c[1], c02 = c[2], c03 = c[3];
  const float c10 = c[4], c11 = c[5], c12 = c[6], c13 = c[7];
  const float c20 = c[8], c21 = c[9], c22 = c[10], c23 = c[11];
  const float c30 = c[12], c31 = c[13], c32 = c[14], c33 = c[15];

  bfloat4 y[NV4];
  float s = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < NV4; ++j) {
    const uint i4 = t + 256u * j;
    if (i4 < d4) {
      const float4 b = float4(br[i4]);
      const float4 r0 = float4(res[i4]);
      const float4 r1 = float4(res[d4 + i4]);
      const float4 r2 = float4(res[2u * d4 + i4]);
      const float4 r3 = float4(res[3u * d4 + i4]);
      const bfloat4 v0 = bfloat4(po0 * b + (((c00 * r0 + c10 * r1) + c20 * r2) + c30 * r3));
      const bfloat4 v1 = bfloat4(po1 * b + (((c01 * r0 + c11 * r1) + c21 * r2) + c31 * r3));
      const bfloat4 v2 = bfloat4(po2 * b + (((c02 * r0 + c12 * r1) + c22 * r2) + c32 * r3));
      const bfloat4 v3 = bfloat4(po3 * b + (((c03 * r0 + c13 * r1) + c23 * r2) + c33 * r3));
      x1[i4] = v0;
      x1[d4 + i4] = v1;
      x1[2u * d4 + i4] = v2;
      x1[3u * d4 + i4] = v3;
      const bfloat4 hb = bfloat4(((p0 * float4(v0) + p1 * float4(v1)) + p2 * float4(v2)) + p3 * float4(v3));
      y[j] = hb;
      const float4 hf = float4(hb);
      s += (hf.x * hf.x + hf.y * hf.y) + (hf.z * hf.z + hf.w * hf.w);
    }
  }
  s = simd_sum(s);
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0];
  for (uint k = 1u; k < 8u; ++k) tot += part[k];
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  device bfloat4* hn_row = (device bfloat4*)(HN2 + ulong(r) * a.dim);
  device bfloat4* hq_row = (device bfloat4*)(HQ2 + ulong(r) * a.dim);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < NV4; ++j) {
    const uint i4 = t + 256u * j;
    if (i4 < d4) {
      const bfloat4 hn = bfloat4(wt4[i4] * (float4(y[j]) * inv));
      hn_row[i4] = hn;
      hq_row[i4] = tf_pf_actq4(float4(hn));
    }
  }
}

template [[host_name("tf_dsv41_pf_post_prenorm_actq_v5")]] [[kernel]] decltype(tf_dsv41_pf_post_prenorm_actq<5>)
    tf_dsv41_pf_post_prenorm_actq<5>;
template [[host_name("tf_dsv41_pf_post_prenorm_actq_v8")]] [[kernel]] decltype(tf_dsv41_pf_post_prenorm_actq<8>)
    tf_dsv41_pf_post_prenorm_actq<8>;

struct TfPfQuantArgs {
  uint k, nb, na, sa, sb, ta, tb;
};

// Vectorized uint4 (8-wide, 4 lanes per 32-elem block) exact E4M3 act_quant (0-ULP bit-identical to fused.metal).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_pf_actq_v8(
    const device bfloat* X [[buffer(0)]], device bfloat* Y [[buffer(1)]],
    constant TfPfQuantArgs& a [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
  const uint k8 = a.k >> 3u;
  if (g.x >= k8 || g.y >= a.nb || g.z >= a.na) return;
  const ulong src = ulong(g.z) * a.sa + ulong(g.y) * a.sb + ulong(g.x) * 8u;
  const ulong dst = ulong(g.z) * a.ta + ulong(g.y) * a.tb + ulong(g.x) * 8u;
  const uint4 xv = *(const device uint4*)(X + src);
  const float4 v0 = float4(float2(as_type<bfloat2>(xv[0])), float2(as_type<bfloat2>(xv[1])));
  const float4 v1 = float4(float2(as_type<bfloat2>(xv[2])), float2(as_type<bfloat2>(xv[3])));
  bfloat4 o0, o1;
  tf_pf_actq8(v0, v1, o0, o1);
  *(device uint4*)(Y + dst) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
}

struct TfPfRopeArgs {
  uint heads, head_stride, row_stride, off, positions, rows;
};

// In-place RoPE over ONLY the last 64 dims (32 pairs) per head: eliminates 7/8 memcpy on s.q (896 MiB/layer)!
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_pf_rope_inplace(
    device bfloat* Y [[buffer(0)]], const device int* P [[buffer(1)]],
    const device float* CS [[buffer(2)]], constant TfPfRopeArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 8u + sg;
  const uint r = tg.y;
  if (h >= a.heads || r >= a.rows) return;
  const int pos = P[r];
  if (pos < 0 || uint(pos) >= a.positions) return;
  const ulong at = ulong(r) * a.row_stride + ulong(h) * a.head_stride + a.off + 2u * lane;
  const float2 v = float2(*(const device bfloat2*)(Y + at));
  const float c = CS[ulong(pos) * 64u + lane];
  const float s = CS[ulong(pos) * 64u + 32u + lane];
  *(device bfloat2*)(Y + at) = bfloat2(bfloat(v.x * c - v.y * s), bfloat(v.x * s + v.y * c));
}

struct TfPfPostArgs {
  uint dim, rows;
};

// Vectorized 4-wide fused MoE join + hc_post (skips dead mout write, 0-ULP bit-exact; dim % 4 == 0).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_pf_joinpost_v4(
    const device float* RT [[buffer(0)]], const device bfloat* SH [[buffer(1)]],
    const device bfloat* RES [[buffer(2)]], const device float* POST [[buffer(3)]],
    const device float* COMB [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant TfPfPostArgs& a [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
  const uint d4 = a.dim >> 2u;
  if (g.x >= d4 || g.y >= a.rows) return;
  const uint r = g.y;
  const ulong off4 = ulong(r) * d4 + g.x;
  const float4 rt = ((const device float4*)RT)[off4];
  const float4 sh = float4(((const device bfloat4*)SH)[off4]);
  const float4 b = float4(bfloat4(rt + sh));
  const device bfloat4* res = (const device bfloat4*)(RES + ulong(r) * 4u * a.dim);
  device bfloat4* out = (device bfloat4*)(Y + ulong(r) * 4u * a.dim);
  const float4 r0 = float4(res[g.x]);
  const float4 r1 = float4(res[d4 + g.x]);
  const float4 r2 = float4(res[2u * d4 + g.x]);
  const float4 r3 = float4(res[3u * d4 + g.x]);
  const device float* po = POST + r * 4u;
  const device float* c = COMB + r * 16u;
  _Pragma("clang loop unroll(full)") for (uint k = 0u; k < 4u; ++k) {
    const float4 mm = ((c[k] * r0 + c[4u + k] * r1) + c[8u + k] * r2) + c[12u + k] * r3;
    out[k * d4 + g.x] = bfloat4(po[k] * b + mm);
  }
}

struct TfPfCombPostArgs {
  uint dim, rows, topk, per_group;
};

// 4-wide fused routed combine + shared join + hc_post (skips 336 MB s.yr + s.mout R/W, 0-ULP bit-exact).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_pf_combine_joinpost_v4(
    const device bfloat* EOUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]],
    const device uint* IDS [[buffer(2)]], const device bfloat* SH [[buffer(3)]],
    const device bfloat* RES [[buffer(4)]], const device float* POST [[buffer(5)]],
    const device float* COMB [[buffer(6)]], device bfloat* Y [[buffer(7)]],
    constant TfPfCombPostArgs& a [[buffer(8)]], uint2 g [[thread_position_in_grid]]) {
  const uint d4 = a.dim >> 2u;
  if (g.x >= d4 || g.y >= a.rows) return;
  const uint r = g.y;
  float4 part[8];
  _Pragma("clang loop unroll(full)") for (uint i = 0u; i < 8u; ++i) part[i] = float4(0.0f);
  const ulong rb = ulong(r) * a.topk;
  for (uint k = 0u; k < a.topk; ++k) {
    const uint p = WHERE[rb + k];
    if (p == 0xFFFFFFFFu) continue;
    const uint grp = IDS[rb + k] / a.per_group;
    const float4 ev = float4(((const device bfloat4*)(EOUT + ulong(p) * a.dim))[g.x]);
    part[grp] = fma(float4(1.0f), ev, part[grp]);
  }
  const float4 s0 = (part[0] + part[1]) + (part[2] + part[3]);
  const float4 s1 = (part[4] + part[5]) + (part[6] + part[7]);
  const float4 rt = s0 + s1;
  const float4 sh = float4(((const device bfloat4*)(SH + ulong(r) * a.dim))[g.x]);
  const float4 b = float4(bfloat4(rt + sh));
  const device bfloat4* res = (const device bfloat4*)(RES + ulong(r) * 4u * a.dim);
  device bfloat4* out = (device bfloat4*)(Y + ulong(r) * 4u * a.dim);
  const float4 r0 = float4(res[g.x]);
  const float4 r1 = float4(res[d4 + g.x]);
  const float4 r2 = float4(res[2u * d4 + g.x]);
  const float4 r3 = float4(res[3u * d4 + g.x]);
  const device float* po = POST + r * 4u;
  const device float* c = COMB + r * 16u;
  _Pragma("clang loop unroll(full)") for (uint k = 0u; k < 4u; ++k) {
    const float4 mm = ((c[k] * r0 + c[4u + k] * r1) + c[8u + k] * r2) + c[12u + k] * r3;
    out[k * d4 + g.x] = bfloat4(po[k] * b + mm);
  }
}
