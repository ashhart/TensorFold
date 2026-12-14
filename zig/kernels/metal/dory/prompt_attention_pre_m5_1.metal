template <bool SPLIT>
inline void dory_prompt_attention_core_8sg(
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
  constexpr int RT = 16;
  constexpr int NS = 8;
  constexpr int KS = 8;
  constexpr int BKT = NS * KS; // 64 keys/block (divides RING multiple of 128 -> zero block wrap)
  constexpr int PP = BKT + 8;  // 72 half pitch -> 16 * 72 * 2 = 2,304 B <= 4,608 B
  constexpr int KP = 36;       // 32 + 4 half pitch -> 8 * 8 * 36 * 2 = 4,608 B
  constexpr float kMasked = -3.402823466e+38f;
  constexpr float kScaleLog2e = SCALE * 1.44269504089f;

  // tg.x = qh (0..NQ-1), tg.y = row_tile so G=4 GQA heads share K/V blocks in L2/SLC in lockstep!
  const int qh = int(tg.x);
  const int kv = qh / G;
  const int r0 = int(tg.y) * RT;
  const int q_rows = min(RT, R - r0);
  if (q_rows <= 0 || qh >= NQ) return;

  const uint hx = dory_pa_hx(lane);
  const uint hy = dory_pa_hy(lane);
  const uint kr = lane >> 2u;          // 0..7 key row within SG's 8 keys
  const uint kc_d = (lane & 3u) << 3u; // 0, 8, 16, 24 dim offset within 32-dim tile

  const bool qok0 = int(hy) < q_rows;
  const bool qok1 = int(8u + hy) < q_rows;

  const int first_pos = p0 + r0;
  const int last_pos = first_pos + q_rows - 1;
  const int lo = WINDOW ? max(0, first_pos - WINDOW + 1) : 0;

  const int split_z = SPLIT ? int(tg.z) : 0;
  const int split_abs = SPLIT ? (first_split + split_z) : 0;
  const int split_lo = SPLIT ? max(lo, split_abs * kv_chunk) : lo;
  const int split_hi = SPLIT ? min(last_pos + 1, (split_abs + 1) * kv_chunk) : (last_pos + 1);

  if (SPLIT && split_lo >= split_hi) {
    if (sg == 0u && hx == 0u) {
      const ulong base_slot = (ulong(qh) * uint(R) + uint(r0)) * uint(n_splits) + uint(split_z);
      if (qok0) { PM[base_slot + ulong(hy) * uint(n_splits)] = kMasked; PL[base_slot + ulong(hy) * uint(n_splits)] = 0.0f; }
      if (qok1) { PM[base_slot + ulong(8u + hy) * uint(n_splits)] = kMasked; PL[base_slot + ulong(8u + hy) * uint(n_splits)] = 0.0f; }
    }
    return;
  }

  const device bfloat* q_base0 = Q + long(r0 + (qok0 ? int(hy) : 0)) * QS + qh * DH + hx;
  const device bfloat* q_base1 = Q + long(r0 + (qok1 ? int(8u + hy) : 0)) * QS + qh * DH + hx;
  const device bfloat* kc = K + kv * DH;
  const device bfloat* vc = V + kv * DH + int(sg) * 32;
  threadgroup half* k_sg = sh + sg * (8u * KP);

  simdgroup_matrix<float, 8, 8> acc0[4];
  simdgroup_matrix<float, 8, 8> acc1[4];
  #pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    acc0[c] = simdgroup_matrix<float, 8, 8>(0.0f);
    acc1[c] = simdgroup_matrix<float, 8, 8>(0.0f);
  }
  float top0 = kMasked, top1 = kMasked;
  float tot0 = 0.0f, tot1 = 0.0f;

  const int kb_start = split_lo / BKT;
  const int kb_end = (split_hi - 1) / BKT;

  for (int kb = kb_start; kb <= kb_end; ++kb) {
    const int kb_lo = kb * BKT;
    const int kb_hi = kb_lo + BKT;
    const bool interior = (q_rows == RT) && (kb_lo >= split_lo) && (kb_hi <= split_hi) &&
                          (kb_hi <= first_pos) && (!WINDOW || kb_lo >= last_pos - WINDOW + 1) &&
                          (!RING || (kb_lo % RING) + BKT <= RING);
    const int kpos = kb_lo + int(sg) * KS;
    simdgroup_matrix<float, 8, 8> s0(0.0f);
    simdgroup_matrix<float, 8, 8> s1(0.0f);

    if (interior) {
      const int kslot = RING ? (kpos % RING) : kpos;
      const device bfloat* ksrc = kc + long(kslot + int(kr)) * LD + kc_d;
      threadgroup half4* kd = reinterpret_cast<threadgroup half4*>(k_sg + kr * KP + kc_d);
      half4 k_cur0 = dory_pa_bf4h4(ksrc);
      half4 k_cur1 = dory_pa_bf4h4(ksrc + 4);
      for (int d = 0; d < DH; d += 32) {
        kd[0] = k_cur0;
        kd[1] = k_cur1;
        const half2 qv0_0 = dory_pa_bf2h2(q_base0 + d);
        const half2 qv0_1 = dory_pa_bf2h2(q_base0 + d + 8);
        const half2 qv0_2 = dory_pa_bf2h2(q_base0 + d + 16);
        const half2 qv0_3 = dory_pa_bf2h2(q_base0 + d + 24);
        const half2 qv1_0 = dory_pa_bf2h2(q_base1 + d);
        const half2 qv1_1 = dory_pa_bf2h2(q_base1 + d + 8);
        const half2 qv1_2 = dory_pa_bf2h2(q_base1 + d + 16);
        const half2 qv1_3 = dory_pa_bf2h2(q_base1 + d + 24);
        half4 k_nxt0, k_nxt1;
        if (d + 32 < DH) {
          k_nxt0 = dory_pa_bf4h4(ksrc + d + 32);
          k_nxt1 = dory_pa_bf4h4(ksrc + d + 36);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const half2 qv0s[4] = { qv0_0, qv0_1, qv0_2, qv0_3 };
        const half2 qv1s[4] = { qv1_0, qv1_1, qv1_2, qv1_3 };
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          simdgroup_matrix<half, 8, 8> q0, q1, kf;
          simdgroup_load(kf, k_sg + kk * 8, KP, ulong2(0, 0), true);
          q0.thread_elements()[0] = qv0s[kk].x; q0.thread_elements()[1] = qv0s[kk].y;
          q1.thread_elements()[0] = qv1s[kk].x; q1.thread_elements()[1] = qv1s[kk].y;
          simdgroup_multiply_accumulate(s0, q0, kf, s0);
          simdgroup_multiply_accumulate(s1, q1, kf, s1);
        }
        if (d + 32 < DH) {
          k_cur0 = k_nxt0;
          k_cur1 = k_nxt1;
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }

      const float a0 = s0.thread_elements()[0] * kScaleLog2e;
      const float a1 = s0.thread_elements()[1] * kScaleLog2e;
      const float b0 = s1.thread_elements()[0] * kScaleLog2e;
      const float b1 = s1.thread_elements()[1] * kScaleLog2e;

      float m0 = max(top0, max(a0, a1));
      m0 = max(m0, simd_shuffle_xor(m0, 1u));
      m0 = max(m0, simd_shuffle_xor(m0, 8u));
      float m1 = max(top1, max(b0, b1));
      m1 = max(m1, simd_shuffle_xor(m1, 1u));
      m1 = max(m1, simd_shuffle_xor(m1, 8u));
      if (hx == 0u) {
        rmax[sg * 16u + hy] = m0;
        rmax[sg * 16u + 8u + hy] = m1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint t = 0u; t < 8u; ++t) {
        m0 = max(m0, rmax[t * 16u + hy]);
        m1 = max(m1, rmax[t * 16u + 8u + hy]);
      }
      const float k0 = (top0 == kMasked) ? 0.0f : fast::exp2(top0 - m0);
      const float k1 = (top1 == kMasked) ? 0.0f : fast::exp2(top1 - m1);
      top0 = m0; top1 = m1;
      tot0 *= k0; tot1 *= k1;

      const float p00 = fast::exp2(a0 - m0);
      const float p01 = fast::exp2(a1 - m0);
      const float p10 = fast::exp2(b0 - m1);
      const float p11 = fast::exp2(b1 - m1);
      float ps0 = p00 + p01;
      ps0 += simd_shuffle_xor(ps0, 1u);
      ps0 += simd_shuffle_xor(ps0, 8u);
      tot0 += ps0;
      float ps1 = p10 + p11;
      ps1 += simd_shuffle_xor(ps1, 1u);
      ps1 += simd_shuffle_xor(ps1, 8u);
      tot1 += ps1;

      sh[hy * PP + sg * 8u + hx] = half(p00);
      sh[hy * PP + sg * 8u + hx + 1u] = half(p01);
      sh[(8u + hy) * PP + sg * 8u + hx] = half(p10);
      sh[(8u + hy) * PP + sg * 8u + hx + 1u] = half(p11);

      const int vslot0 = RING ? (kb_lo % RING) : kb_lo;
      const device bfloat* vbase = vc + long(vslot0 + int(hy)) * LD + hx;
      half2 v_cur[4];
      #pragma unroll
      for (uint c = 0u; c < 4u; ++c) v_cur[c] = dory_pa_bf2h2(vbase + c * 8u);

      #pragma unroll
      for (uint c = 0u; c < 4u; ++c) {
        acc0[c].thread_elements()[0] *= k0;
        acc0[c].thread_elements()[1] *= k0;
        acc1[c].thread_elements()[0] *= k1;
        acc1[c].thread_elements()[1] *= k1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (int kk = 0; kk < BKT; kk += 8) {
        half2 v_nxt[4];
        if (kk + 8 < BKT) {
          const device bfloat* vrow_n = vbase + long(kk + 8) * LD;
          #pragma unroll
          for (uint c = 0u; c < 4u; ++c) v_nxt[c] = dory_pa_bf2h2(vrow_n + c * 8u);
        }
        simdgroup_matrix<half, 8, 8> p0m, p1m;
        simdgroup_load(p0m, sh + kk, PP);
        simdgroup_load(p1m, sh + 8 * PP + kk, PP);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
          simdgroup_matrix<half, 8, 8> vf;
          vf.thread_elements()[0] = v_cur[c].x;
          vf.thread_elements()[1] = v_cur[c].y;
          simdgroup_multiply_accumulate(acc0[c], p0m, vf, acc0[c]);
          simdgroup_multiply_accumulate(acc1[c], p1m, vf, acc1[c]);
        }
        if (kk + 8 < BKT) {
          #pragma unroll
          for (uint c = 0u; c < 4u; ++c) v_cur[c] = v_nxt[c];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

    if (kpos < split_hi) {
      const int kslot = RING ? (kpos % RING) : kpos;
      const int valid_k = split_hi - kpos;
      const bool kok = int(kr) < valid_k;
      const device bfloat* ksrc = kc + long(kslot + (kok ? int(kr) : 0)) * LD + kc_d;
      for (int d = 0; d < DH; d += 32) {
        threadgroup half4* kd = reinterpret_cast<threadgroup half4*>(k_sg + kr * KP + kc_d);
        if (kok) {
          kd[0] = dory_pa_bf4h4(ksrc + d);
          kd[1] = dory_pa_bf4h4(ksrc + d + 4);
        } else {
          kd[0] = half4(0.0h);
          kd[1] = half4(0.0h);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const int dd = d + kk * 8;
          simdgroup_matrix<half, 8, 8> q0, q1, kf;
          simdgroup_load(kf, k_sg + kk * 8, KP, ulong2(0, 0), true);
          const half2 qv0 = qok0 ? dory_pa_bf2h2(q_base0 + dd) : half2(0.0h);
          const half2 qv1 = qok1 ? dory_pa_bf2h2(q_base1 + dd) : half2(0.0h);
          q0.thread_elements()[0] = qv0.x; q0.thread_elements()[1] = qv0.y;
          q1.thread_elements()[0] = qv1.x; q1.thread_elements()[1] = qv1.y;
          simdgroup_multiply_accumulate(s0, q0, kf, s0);
          simdgroup_multiply_accumulate(s1, q1, kf, s1);
        }
        if (d + 32 < DH) simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    const int row0 = first_pos + int(hy);
    const int row1 = row0 + 8;
    const int c0 = kpos + int(hx);
    const int c1 = c0 + 1;
    const bool in0 = (!SPLIT) || (c0 >= split_lo && c0 < split_hi);
    const bool in1 = (!SPLIT) || (c1 >= split_lo && c1 < split_hi);

    const bool m00 = !qok0 || !in0 || (c0 > row0) || (WINDOW && c0 < row0 - WINDOW + 1);
    const bool m01 = !qok0 || !in1 || (c1 > row0) || (WINDOW && c1 < row0 - WINDOW + 1);
    const bool m10 = !qok1 || !in0 || (c0 > row1) || (WINDOW && c0 < row1 - WINDOW + 1);
    const bool m11 = !qok1 || !in1 || (c1 > row1) || (WINDOW && c1 < row1 - WINDOW + 1);

    const float a0 = m00 ? kMasked : (s0.thread_elements()[0] * kScaleLog2e);
    const float a1 = m01 ? kMasked : (s0.thread_elements()[1] * kScaleLog2e);
    const float b0 = m10 ? kMasked : (s1.thread_elements()[0] * kScaleLog2e);
    const float b1 = m11 ? kMasked : (s1.thread_elements()[1] * kScaleLog2e);

    float m0 = max(top0, max(a0, a1));
    m0 = max(m0, simd_shuffle_xor(m0, 1u));
    m0 = max(m0, simd_shuffle_xor(m0, 8u));
    float m1 = max(top1, max(b0, b1));
    m1 = max(m1, simd_shuffle_xor(m1, 1u));
    m1 = max(m1, simd_shuffle_xor(m1, 8u));
    if (hx == 0u) {
      rmax[sg * 16u + hy] = m0;
      rmax[sg * 16u + 8u + hy] = m1;
    }
    // Barrier ensures all SGs finished reading sh (ks) and wrote rmax before writing sh (pt).
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < 8u; ++t) {
      m0 = max(m0, rmax[t * 16u + hy]);
      m1 = max(m1, rmax[t * 16u + 8u + hy]);
    }
    const float k0 = (top0 == kMasked) ? 0.0f : fast::exp2(top0 - m0);
    const float k1 = (top1 == kMasked) ? 0.0f : fast::exp2(top1 - m1);
    top0 = m0; top1 = m1;
    tot0 *= k0; tot1 *= k1;

    const float p00 = (a0 == kMasked) ? 0.0f : fast::exp2(a0 - m0);
    const float p01 = (a1 == kMasked) ? 0.0f : fast::exp2(a1 - m0);
    const float p10 = (b0 == kMasked) ? 0.0f : fast::exp2(b0 - m1);
    const float p11 = (b1 == kMasked) ? 0.0f : fast::exp2(b1 - m1);
    float ps0 = p00 + p01;
    ps0 += simd_shuffle_xor(ps0, 1u);
    ps0 += simd_shuffle_xor(ps0, 8u);
    tot0 += ps0;
    float ps1 = p10 + p11;
    ps1 += simd_shuffle_xor(ps1, 1u);
    ps1 += simd_shuffle_xor(ps1, 8u);
    tot1 += ps1;

    sh[hy * PP + sg * 8u + hx] = half(p00);
    sh[hy * PP + sg * 8u + hx + 1u] = half(p01);
    sh[(8u + hy) * PP + sg * 8u + hx] = half(p10);
    sh[(8u + hy) * PP + sg * 8u + hx + 1u] = half(p11);

    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      acc0[c].thread_elements()[0] *= k0;
      acc0[c].thread_elements()[1] *= k0;
      acc1[c].thread_elements()[0] *= k1;
      acc1[c].thread_elements()[1] *= k1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < BKT; kk += 8) {
      const int kp = kb_lo + kk;
      if (kp >= split_hi) break;
      const int valid_v = split_hi - kp;
      const int vslot = RING ? (kp % RING) : kp;
      const bool vok = int(hy) < valid_v;
      const device bfloat* vrow = vc + long(vslot + (vok ? int(hy) : 0)) * LD + hx;
      half2 vv[4];
      #pragma unroll
      for (uint c = 0u; c < 4u; ++c) vv[c] = vok ? dory_pa_bf2h2(vrow + c * 8u) : half2(0.0h);
      simdgroup_matrix<half, 8, 8> p0m, p1m;
      simdgroup_load(p0m, sh + kk, PP);
      simdgroup_load(p1m, sh + 8 * PP + kk, PP);
      #pragma unroll
      for (uint c = 0u; c < 4u; ++c) {
        simdgroup_matrix<half, 8, 8> vf;
        vf.thread_elements()[0] = vv[c].x;
        vf.thread_elements()[1] = vv[c].y;
        simdgroup_multiply_accumulate(acc0[c], p0m, vf, acc0[c]);
        simdgroup_multiply_accumulate(acc1[c], p1m, vf, acc1[c]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (hx == 0u) {
    rmax[sg * 16u + hy] = tot0;
    rmax[sg * 16u + 8u + hy] = tot1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!SPLIT) {
    device bfloat* o_base = O + long(r0) * QS + qh * DH + int(sg) * 32;
    if (qok0) {
      float s0 = 0.0f;
      for (uint t = 0u; t < 8u; ++t) s0 += rmax[t * 16u + hy];
      const float inv0 = 1.0f / s0;
      #pragma unroll
      for (uint c = 0u; c < 4u; ++c) {
        o_base[long(hy) * QS + c * 8u + hx] = bfloat(acc0[c].thread_elements()[0] * inv0);
        o_base[long(hy) * QS + c * 8u + hx + 1u] = bfloat(acc0[c].thread_elements()[1] * inv0);
      }
    }
    if (qok1) {
      float s1 = 0.0f;
      for (uint t = 0u; t < 8u; ++t) s1 += rmax[t * 16u + 8u + hy];
      const float inv1 = 1.0f / s1;
      #pragma unroll
      for (uint c = 0u; c < 4u; ++c) {
        o_base[long(8u + hy) * QS + c * 8u + hx] = bfloat(acc1[c].thread_elements()[0] * inv1);
        o_base[long(8u + hy) * QS + c * 8u + hx + 1u] = bfloat(acc1[c].thread_elements()[1] * inv1);
      }
    }
    return;
  }

  const ulong base_slot = (ulong(qh) * uint(R) + uint(r0)) * uint(n_splits) + uint(split_z);
  auto write_split = [&](bool ok, uint roff, float topv, thread simdgroup_matrix<float, 8, 8> (&acc)[4]) {
    if (!ok) return;
    float s = 0.0f;
    for (uint t = 0u; t < 8u; ++t) s += rmax[t * 16u + roff + hy];
    const ulong slot = base_slot + ulong(roff + hy) * uint(n_splits);
    if (sg == 0u && hx == 0u) {
      PM[slot] = (s > 0.0f) ? topv : kMasked;
      PL[slot] = s;
    }
    if (s > 0.0f) {
      device float* po_dst = PO + slot * DH + int(sg) * 32;
      #pragma unroll
      for (uint c = 0u; c < 4u; ++c) {
        po_dst[c * 8u + hx] = acc[c].thread_elements()[0];
        po_dst[c * 8u + hx + 1u] = acc[c].thread_elements()[1];
      }
    }
  };
  write_split(qok0, 0u, top0, acc0);
  write_split(qok1, 8u, top1, acc1);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void dory_prompt_attention(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant int2& P [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(8) threadgroup half sh[2304];   // 4,608 B
  alignas(8) threadgroup float rmax[128]; // 512 B -> total 5,120 B (5.0 KB <= 8 KB)
  dory_prompt_attention_core_8sg<false>(Q, K, V, O, nullptr, nullptr, nullptr, P.x, P.y, 0, 1, 1024, sg, lane, tg, sh, rmax);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void dory_prompt_attention_split(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device float* PM [[buffer(3)]],
    device float* PL [[buffer(4)]],
    device float* PO [[buffer(5)]],
    constant DoryPromptSplitArgs& a [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(8) threadgroup half sh[2304];   // 4,608 B
  alignas(8) threadgroup float rmax[128]; // 512 B -> total 5,120 B (5.0 KB <= 8 KB)
  dory_prompt_attention_core_8sg<true>(Q, K, V, nullptr, PM, PL, PO, a.R, a.p0, a.first_split, a.n_splits, a.kv_chunk, sg, lane, tg, sh, rmax);
}

#if G == 4
[[kernel, max_total_threads_per_threadgroup(512)]] void dory_prompt_attention_gqa4(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant int2& P [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(8) threadgroup half sh[2560];   // 5,120 B (ks[16*8*20] in Q@K^T, pt[32*72] in P@V)
  alignas(8) threadgroup float rmax[256]; // 1,024 B -> total 6,144 B (6.0 KB <= 8 KB)
  dory_prompt_attention_core_gqa4<false>(Q, K, V, O, nullptr, nullptr, nullptr, P.x, P.y, 0, 1, 1024, sg, lane, tg, sh, rmax);
}

[[kernel, max_total_threads_per_threadgroup(512)]] void dory_prompt_attention_gqa4_split(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device float* PM [[buffer(3)]],
    device float* PL [[buffer(4)]],
    device float* PO [[buffer(5)]],
    constant DoryPromptSplitArgs& a [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  alignas(8) threadgroup half sh[2560];   // 5,120 B
  alignas(8) threadgroup float rmax[256]; // 1,024 B -> total 6,144 B (6.0 KB <= 8 KB)
  dory_prompt_attention_core_gqa4<true>(Q, K, V, nullptr, PM, PL, PO, a.R, a.p0, a.first_split, a.n_splits, a.kv_chunk, sg, lane, tg, sh, rmax);
}
#endif

// Single-simdgroup (32 thr, 0 B TG) deterministic chronological Split-KV merge matching fast::exp2 log2 scale.
[[kernel, max_total_threads_per_threadgroup(32)]] void dory_prompt_attention_merge(
    const device float* PM [[buffer(0)]],
    const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]],
    constant DoryPromptSplitArgs& a [[buffer(3)]],
    device bfloat* O [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint qh = tg.x, row = tg.y;
  if (qh >= NQ || int(row) >= a.R) return;
  const uint n_sp = uint(a.n_splits);
  const ulong base = (ulong(qh) * uint(a.R) + row) * n_sp;
  const device float* ms = PM + base;
  const device float* ls = PL + base;

  float top = -3.402823466e+38f;
  for (uint b = lane; b < n_sp; b += 32u) {
    if (ls[b] > 0.0f) top = max(top, ms[b]);
  }
  top = simd_max(top);

  float total = 0.0f;
  float4 acc0 = 0.0f, acc1 = 0.0f;
  for (uint b0 = 0u; b0 < n_sp; b0 += 32u) {
    const uint b_l = b0 + lane;
    const float ll = (b_l < n_sp) ? ls[b_l] : 0.0f;
    const float fl = (ll > 0.0f) ? fast::exp2(ms[b_l] - top) : 0.0f;
    total += simd_sum(ll * fl);
    const uint cnt = min(32u, n_sp - b0);
    for (uint k = 0u; k < cnt; ++k) {
      const float f = simd_shuffle(fl, ushort(k));
      if (f == 0.0f) continue;
      const device float* po = PO + (base + b0 + k) * DH + 8u * lane;
      acc0 += f * (*reinterpret_cast<const device float4*>(po));
      acc1 += f * (*reinterpret_cast<const device float4*>(po + 4u));
    }
  }
  const float inv = 1.0f / total;
  device bfloat* dst = O + (ulong(row) * NQ + qh) * DH + 8u * lane;
  *reinterpret_cast<device bfloat4*>(dst) = bfloat4(acc0 * inv);
  *reinterpret_cast<device bfloat4*>(dst + 4u) = bfloat4(acc1 * inv);
}
