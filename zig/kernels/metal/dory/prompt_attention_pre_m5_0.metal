// Dory 1.0 compact <= 8 KB TG-memory Metal 3 prompt attention for pre-M5 Apple GPUs (Apple7/8/9).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#pragma METAL fp contract(off)

using namespace metal;

#ifndef DH
#define DH 256
#endif
#ifndef NQ
#define NQ 16
#endif
#ifndef G
#define G 4
#endif
#ifndef KVH
#define KVH 4
#endif
#ifndef WINDOW
#define WINDOW 0
#endif
#ifndef RING
#define RING 0
#endif
#ifndef SCALE
#define SCALE 0.0625f
#endif

struct DoryPromptSplitArgs {
  int R;
  int p0;
  int first_split;
  int n_splits;
  int kv_chunk;
  int pad;
};

inline uint dory_pa_hx(uint lane) { return ((lane & 8u) >> 1u) | ((lane & 1u) << 1u); }
inline uint dory_pa_hy(uint lane) { return ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u); }
inline half2 dory_pa_bf2h2(const device bfloat* p) {
  const ushort2 u = *reinterpret_cast<const device ushort2*>(p);
  return half2(as_type<float2>(uint2(u) << 16u));
}
inline half4 dory_pa_bf4h4(const device bfloat* p) {
  const ushort4 u = *reinterpret_cast<const device ushort4*>(p);
  return half4(as_type<float4>(uint4(u) << 16u));
}

#if G == 4
template <bool SPLIT>
inline void dory_prompt_attention_core_gqa4(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    device bfloat* O,
    device float* PM,
    device float* PL,
    device float* PO,
    int R,
    int p0,
    int first_split,
    int n_splits,
    int kv_chunk,
    uint sg,
    uint lane,
    uint3 tg,
    threadgroup half* sh,
    threadgroup float* rmax) {
  constexpr int LD = KVH * DH;
  constexpr int QS = NQ * DH;
  constexpr int RT = 8;
  constexpr int NS_K = 8;
  constexpr int KS = 8;
  constexpr int BKT = NS_K * KS; // 64 keys/block
  constexpr int PP = BKT + 8;    // 72 half pitch -> 4 heads * 8 rows * 72 * 2 = 4,608 B <= sh[2560]
  constexpr int KP = 20;         // 16 + 4 half pitch -> 16 SGs * 8 * 20 * 2 = 5,120 B (zero TG barriers in d-loop!)
  constexpr float kMasked = -3.402823466e+38f;
  constexpr float kScaleLog2e = SCALE * 1.44269504089f;

  // Zero-spill 16-SG (512 thr) GQA-4 M-dim packing: 1 TG owns all 4 Q heads of kv = tg.x across RT=8 rows (32 M...
  const int kv = int(tg.x);
  const int qh0 = kv * 4;
  const int r0 = int(tg.y) * RT;
  const int q_rows = min(RT, R - r0);
  if (q_rows <= 0 || kv >= KVH) return;

  const uint ks_id = sg >> 1u;
  const uint h_half = sg & 1u;
  const uint h0 = h_half * 2u;
  const uint h1 = h0 + 1u;
  const uint hx = dory_pa_hx(lane);
  const uint hy = dory_pa_hy(lane);
  const uint kr = lane >> 2u;          // 0..7 key row
  const uint kc_d = (lane & 3u) << 2u; // 0, 4, 8, 12 dim offset (1 bfloat4/thr!)
  const bool qok = int(hy) < q_rows;

  const int first_pos = p0 + r0;
  const int last_pos = first_pos + q_rows - 1;
  const int lo = WINDOW ? max(0, first_pos - WINDOW + 1) : 0;

  const int split_z = SPLIT ? int(tg.z) : 0;
  const int split_abs = SPLIT ? (first_split + split_z) : 0;
  const int split_lo = SPLIT ? max(lo, split_abs * kv_chunk) : lo;
  const int split_hi = SPLIT ? min(last_pos + 1, (split_abs + 1) * kv_chunk) : (last_pos + 1);

  if (SPLIT && split_lo >= split_hi) {
    if (sg == 0u && hx == 0u && qok) {
      #pragma unroll
      for (int h = 0; h < 4; ++h) {
        const ulong slot = (ulong(qh0 + h) * uint(R) + uint(r0 + int(hy))) * uint(n_splits) + uint(split_z);
        PM[slot] = kMasked;
        PL[slot] = 0.0f;
      }
    }
    return;
  }

  const device bfloat* q_base0 = Q + long(r0 + (qok ? int(hy) : 0)) * QS + (qh0 + int(h0)) * DH + hx;
  const device bfloat* q_base1 = q_base0 + DH;
  const device bfloat* kc = K + kv * DH;
  const device bfloat* vc = V + kv * DH + int(sg) * 16;
  threadgroup half* k_sg = sh + sg * (8u * KP);

  simdgroup_matrix<float, 8, 8> acc[4][2];
  #pragma unroll
  for (uint h = 0u; h < 4u; ++h) {
    acc[h][0] = simdgroup_matrix<float, 8, 8>(0.0f);
    acc[h][1] = simdgroup_matrix<float, 8, 8>(0.0f);
  }
  float top[4] = { kMasked, kMasked, kMasked, kMasked };
  float tot0 = 0.0f, tot1 = 0.0f;

  const int kb_start = split_lo / BKT;
  const int kb_end = (split_hi - 1) / BKT;

  for (int kb = kb_start; kb <= kb_end; ++kb) {
    const int kb_lo = kb * BKT;
    const int kb_hi = kb_lo + BKT;
    const bool interior = (q_rows == RT) && (kb_lo >= split_lo) && (kb_hi <= split_hi) &&
                          (kb_hi <= first_pos) && (!WINDOW || kb_lo >= last_pos - WINDOW + 1) &&
                          (!RING || (kb_lo % RING) + BKT <= RING);
    const int kpos = kb_lo + int(ks_id) * KS;
    simdgroup_matrix<float, 8, 8> s0(0.0f);
    simdgroup_matrix<float, 8, 8> s1(0.0f);

    if (interior) {
      const int kslot = RING ? (kpos % RING) : kpos;
      const device bfloat* ksrc = kc + long(kslot + int(kr)) * LD + kc_d;
      threadgroup half4* kd = reinterpret_cast<threadgroup half4*>(k_sg + kr * KP + kc_d);
      half4 k_cur = dory_pa_bf4h4(ksrc);
      for (int d = 0; d < DH; d += 16) {
        *kd = k_cur;
        const half2 qv0_0 = dory_pa_bf2h2(q_base0 + d);
        const half2 qv0_1 = dory_pa_bf2h2(q_base0 + d + 8);
        const half2 qv1_0 = dory_pa_bf2h2(q_base1 + d);
        const half2 qv1_1 = dory_pa_bf2h2(q_base1 + d + 8);
        half4 k_nxt;
        if (d + 16 < DH) k_nxt = dory_pa_bf4h4(ksrc + d + 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const half2 qv0s[2] = { qv0_0, qv0_1 };
        const half2 qv1s[2] = { qv1_0, qv1_1 };
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          simdgroup_matrix<half, 8, 8> q0, q1, kf;
          simdgroup_load(kf, k_sg + kk * 8, KP, ulong2(0, 0), true);
          q0.thread_elements()[0] = qv0s[kk].x; q0.thread_elements()[1] = qv0s[kk].y;
          q1.thread_elements()[0] = qv1s[kk].x; q1.thread_elements()[1] = qv1s[kk].y;
          simdgroup_multiply_accumulate(s0, q0, kf, s0);
          simdgroup_multiply_accumulate(s1, q1, kf, s1);
        }
        if (d + 16 < DH) {
          k_cur = k_nxt;
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }

      const float a00 = s0.thread_elements()[0] * kScaleLog2e;
      const float a01 = s0.thread_elements()[1] * kScaleLog2e;
      const float a10 = s1.thread_elements()[0] * kScaleLog2e;
      const float a11 = s1.thread_elements()[1] * kScaleLog2e;

      float mx0 = max(top[h0], max(a00, a01));
      mx0 = max(mx0, simd_shuffle_xor(mx0, 1u));
      mx0 = max(mx0, simd_shuffle_xor(mx0, 8u));
      float mx1 = max(top[h1], max(a10, a11));
      mx1 = max(mx1, simd_shuffle_xor(mx1, 1u));
      mx1 = max(mx1, simd_shuffle_xor(mx1, 8u));
      if (hx == 0u) {
        rmax[(ks_id * 4u + h0) * 8u + hy] = mx0;
        rmax[(ks_id * 4u + h1) * 8u + hy] = mx1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float gmx[4], gkh[4];
      #pragma unroll
      for (uint h = 0u; h < 4u; ++h) {
        float mx = top[h];
        for (uint t = 0u; t < 8u; ++t) mx = max(mx, rmax[(t * 4u + h) * 8u + hy]);
        const float kh = (top[h] == kMasked) ? 0.0f : fast::exp2(top[h] - mx);
        top[h] = mx;
        gmx[h] = mx;
        gkh[h] = kh;
        acc[h][0].thread_elements()[0] *= kh;
        acc[h][0].thread_elements()[1] *= kh;
        acc[h][1].thread_elements()[0] *= kh;
        acc[h][1].thread_elements()[1] *= kh;
      }

      tot0 *= gkh[h0];
      tot1 *= gkh[h1];
      const float p00 = fast::exp2(a00 - gmx[h0]);
      const float p01 = fast::exp2(a01 - gmx[h0]);
      const float p10 = fast::exp2(a10 - gmx[h1]);
      const float p11 = fast::exp2(a11 - gmx[h1]);
      float ps0 = p00 + p01;
      ps0 += simd_shuffle_xor(ps0, 1u);
      ps0 += simd_shuffle_xor(ps0, 8u);
      tot0 += ps0;
      float ps1 = p10 + p11;
      ps1 += simd_shuffle_xor(ps1, 1u);
      ps1 += simd_shuffle_xor(ps1, 8u);
      tot1 += ps1;

      sh[(h0 * 8u + hy) * PP + ks_id * 8u + hx] = half(p00);
      sh[(h0 * 8u + hy) * PP + ks_id * 8u + hx + 1u] = half(p01);
      sh[(h1 * 8u + hy) * PP + ks_id * 8u + hx] = half(p10);
      sh[(h1 * 8u + hy) * PP + ks_id * 8u + hx + 1u] = half(p11);

      const int vslot0 = RING ? (kb_lo % RING) : kb_lo;
      const device bfloat* vbase = vc + long(vslot0 + int(hy)) * LD + hx;
      half2 v_cur0 = dory_pa_bf2h2(vbase);
      half2 v_cur1 = dory_pa_bf2h2(vbase + 8u);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (int kk = 0; kk < BKT; kk += 8) {
        half2 v_nxt0, v_nxt1;
        if (kk + 8 < BKT) {
          const device bfloat* vrow_n = vbase + long(kk + 8) * LD;
          v_nxt0 = dory_pa_bf2h2(vrow_n);
          v_nxt1 = dory_pa_bf2h2(vrow_n + 8u);
        }
        simdgroup_matrix<half, 8, 8> vf0, vf1;
        vf0.thread_elements()[0] = v_cur0.x; vf0.thread_elements()[1] = v_cur0.y;
        vf1.thread_elements()[0] = v_cur1.x; vf1.thread_elements()[1] = v_cur1.y;
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
          simdgroup_matrix<half, 8, 8> pm;
          simdgroup_load(pm, sh + (h * 8) * PP + kk, PP);
          simdgroup_multiply_accumulate(acc[h][0], pm, vf0, acc[h][0]);
          simdgroup_multiply_accumulate(acc[h][1], pm, vf1, acc[h][1]);
        }
        if (kk + 8 < BKT) {
          v_cur0 = v_nxt0;
          v_cur1 = v_nxt1;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

    if (kpos < split_hi) {
      const int kslot = RING ? (kpos % RING) : kpos;
      const bool kok = int(kr) < (split_hi - kpos);
      const device bfloat* ksrc = kc + long(kslot + (kok ? int(kr) : 0)) * LD + kc_d;
      for (int d = 0; d < DH; d += 16) {
        *reinterpret_cast<threadgroup half4*>(k_sg + kr * KP + kc_d) = kok ? dory_pa_bf4h4(ksrc + d) : half4(0.0h);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const int dd = d + kk * 8;
          simdgroup_matrix<half, 8, 8> q0, q1, kf;
          simdgroup_load(kf, k_sg + kk * 8, KP, ulong2(0, 0), true);
          const half2 qv0 = qok ? dory_pa_bf2h2(q_base0 + dd) : half2(0.0h);
          const half2 qv1 = qok ? dory_pa_bf2h2(q_base1 + dd) : half2(0.0h);
          q0.thread_elements()[0] = qv0.x; q0.thread_elements()[1] = qv0.y;
          q1.thread_elements()[0] = qv1.x; q1.thread_elements()[1] = qv1.y;
          simdgroup_multiply_accumulate(s0, q0, kf, s0);
          simdgroup_multiply_accumulate(s1, q1, kf, s1);
        }
        if (d + 16 < DH) simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    const int row0 = first_pos + int(hy);
    const int c0 = kpos + int(hx);
    const int c1 = c0 + 1;
    const bool in0 = (!SPLIT) || (c0 >= split_lo && c0 < split_hi);
    const bool in1 = (!SPLIT) || (c1 >= split_lo && c1 < split_hi);
    const bool m0 = !qok || !in0 || (c0 > row0) || (WINDOW && c0 < row0 - WINDOW + 1);
    const bool m1 = !qok || !in1 || (c1 > row0) || (WINDOW && c1 < row0 - WINDOW + 1);

    const float a00 = m0 ? kMasked : (s0.thread_elements()[0] * kScaleLog2e);
    const float a01 = m1 ? kMasked : (s0.thread_elements()[1] * kScaleLog2e);
    const float a10 = m0 ? kMasked : (s1.thread_elements()[0] * kScaleLog2e);
    const float a11 = m1 ? kMasked : (s1.thread_elements()[1] * kScaleLog2e);

    float mx0 = max(top[h0], max(a00, a01));
    mx0 = max(mx0, simd_shuffle_xor(mx0, 1u));
    mx0 = max(mx0, simd_shuffle_xor(mx0, 8u));
    float mx1 = max(top[h1], max(a10, a11));
    mx1 = max(mx1, simd_shuffle_xor(mx1, 1u));
    mx1 = max(mx1, simd_shuffle_xor(mx1, 8u));
    if (hx == 0u) {
      rmax[(ks_id * 4u + h0) * 8u + hy] = mx0;
      rmax[(ks_id * 4u + h1) * 8u + hy] = mx1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gmx[4], gkh[4];
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
      float mx = top[h];
      for (uint t = 0u; t < 8u; ++t) mx = max(mx, rmax[(t * 4u + h) * 8u + hy]);
      const float kh = (top[h] == kMasked) ? 0.0f : fast::exp2(top[h] - mx);
      top[h] = mx;
      gmx[h] = mx;
      gkh[h] = kh;
      acc[h][0].thread_elements()[0] *= kh;
      acc[h][0].thread_elements()[1] *= kh;
      acc[h][1].thread_elements()[0] *= kh;
      acc[h][1].thread_elements()[1] *= kh;
    }

    tot0 *= gkh[h0];
    tot1 *= gkh[h1];
    const float p00 = (a00 == kMasked) ? 0.0f : fast::exp2(a00 - gmx[h0]);
    const float p01 = (a01 == kMasked) ? 0.0f : fast::exp2(a01 - gmx[h0]);
    const float p10 = (a10 == kMasked) ? 0.0f : fast::exp2(a10 - gmx[h1]);
    const float p11 = (a11 == kMasked) ? 0.0f : fast::exp2(a11 - gmx[h1]);
    float ps0 = p00 + p01;
    ps0 += simd_shuffle_xor(ps0, 1u);
    ps0 += simd_shuffle_xor(ps0, 8u);
    tot0 += ps0;
    float ps1 = p10 + p11;
    ps1 += simd_shuffle_xor(ps1, 1u);
    ps1 += simd_shuffle_xor(ps1, 8u);
    tot1 += ps1;

    sh[(h0 * 8u + hy) * PP + ks_id * 8u + hx] = half(p00);
    sh[(h0 * 8u + hy) * PP + ks_id * 8u + hx + 1u] = half(p01);
    sh[(h1 * 8u + hy) * PP + ks_id * 8u + hx] = half(p10);
    sh[(h1 * 8u + hy) * PP + ks_id * 8u + hx + 1u] = half(p11);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < BKT; kk += 8) {
      const int kp = kb * BKT + kk;
      if (kp >= split_hi) break;
      const int valid_v = split_hi - kp;
      const int vslot = RING ? (kp % RING) : kp;
      const bool vok = int(hy) < valid_v;
      const device bfloat* vrow = vc + long(vslot + (vok ? int(hy) : 0)) * LD + hx;
      simdgroup_matrix<half, 8, 8> vf0, vf1;
      const half2 vv0 = vok ? dory_pa_bf2h2(vrow) : half2(0.0h);
      const half2 vv1 = vok ? dory_pa_bf2h2(vrow + 8u) : half2(0.0h);
      vf0.thread_elements()[0] = vv0.x; vf0.thread_elements()[1] = vv0.y;
      vf1.thread_elements()[0] = vv1.x; vf1.thread_elements()[1] = vv1.y;
      #pragma unroll
      for (uint h = 0u; h < 4u; ++h) {
        simdgroup_matrix<half, 8, 8> pm;
        simdgroup_load(pm, sh + (h * 8) * PP + kk, PP);
        simdgroup_multiply_accumulate(acc[h][0], pm, vf0, acc[h][0]);
        simdgroup_multiply_accumulate(acc[h][1], pm, vf1, acc[h][1]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (hx == 0u) {
    rmax[(ks_id * 4u + h0) * 8u + hy] = tot0;
    rmax[(ks_id * 4u + h1) * 8u + hy] = tot1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!qok) return;

  if (!SPLIT) {
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
      float s = 0.0f;
      for (uint t = 0u; t < 8u; ++t) s += rmax[(t * 4u + h) * 8u + hy];
      const float inv = 1.0f / s;
      device bfloat* o_dst = O + long(r0 + int(hy)) * QS + (qh0 + int(h)) * DH + int(sg) * 16;
      o_dst[hx] = bfloat(acc[h][0].thread_elements()[0] * inv);
      o_dst[hx + 1u] = bfloat(acc[h][0].thread_elements()[1] * inv);
      o_dst[8u + hx] = bfloat(acc[h][1].thread_elements()[0] * inv);
      o_dst[8u + hx + 1u] = bfloat(acc[h][1].thread_elements()[1] * inv);
    }
    return;
  }

  #pragma unroll
  for (uint h = 0u; h < 4u; ++h) {
    float s = 0.0f;
    for (uint t = 0u; t < 8u; ++t) s += rmax[(t * 4u + h) * 8u + hy];
    const ulong slot = (ulong(qh0 + int(h)) * uint(R) + uint(r0 + int(hy))) * uint(n_splits) + uint(split_z);
    if (sg == 0u && hx == 0u) {
      PM[slot] = (s > 0.0f) ? top[h] : kMasked;
      PL[slot] = s;
    }
    if (s > 0.0f) {
      device float* po_dst = PO + slot * DH + int(sg) * 16;
      po_dst[hx] = acc[h][0].thread_elements()[0];
      po_dst[hx + 1u] = acc[h][0].thread_elements()[1];
      po_dst[8u + hx] = acc[h][1].thread_elements()[0];
      po_dst[8u + hx + 1u] = acc[h][1].thread_elements()[1];
    }
  }
}
#endif
