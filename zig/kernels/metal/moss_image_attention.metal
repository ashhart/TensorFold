// MOSS-Image FlashAttention kernel after moss_image.metal (BQ=64, BK=32, D=128).
#if !defined(TF_SIMD_FRAGS) && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

struct MiFlashAttn {
  uint L;
  uint heads;
  float scale2;
  uint pad0;
};

// Register-resident Q + TG-staged bfloat4 K/V FlashAttention (BQ=64, BK=32, D=128, 8.7 KB TG SRAM, 4 SGs).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void mi_flash_attn_nax(
    const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]], device bfloat* O [[buffer(3)]],
    constant MiFlashAttn& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint BQ = 64u, BK = 32u, D = 128u, LD_KV = 136u;
  const uint q0 = tg.x * BQ;
  const uint h = tg.y;
  if (q0 >= p.L || h >= p.heads) return;

  const ulong head_off = ulong(h) * p.L * D;
  const device bfloat* Qh = Q + head_off;
  const device bfloat* Kh = K + head_off;
  const device bfloat* Vh = V + head_off;

  const short2 home = tfp::frag_home(ushort(lane));
  const uint qr0 = q0 + sg * 16u + uint(home.y);
  const uint qr1 = qr0 + 8u;
  const bool q0_ok = qr0 < p.L;
  const bool q1_ok = qr1 < p.L;

  tfp::frag<bfloat> q_reg[8];
  const device bfloat* qp0 = Qh + ulong(q0_ok ? qr0 : 0u) * D + uint(home.x);
  const device bfloat* qp1 = Qh + ulong(q1_ok ? qr1 : 0u) * D + uint(home.x);
  TF_UNROLL
  for (short d = 0; d < 8; d++) {
    const bfloat4 a = q0_ok ? *(const device bfloat4*)(qp0 + d * 16) : bfloat4(bfloat(0.0f));
    const bfloat4 b = q1_ok ? *(const device bfloat4*)(qp1 + d * 16) : bfloat4(bfloat(0.0f));
    q_reg[d] = tfp::frag<bfloat>(a, b);
  }

  threadgroup bfloat KV[BK * LD_KV];
  tfp::frag<float> acc[8];
  TF_UNROLL
  for (short i = 0; i < 8; i++) acc[i] = tfp::frag<float>(0);
  float top[2] = {tfp::kMasked, tfp::kMasked};
  float total[2] = {0.0f, 0.0f};

  const uint lr = tid >> 3;
  const uint lc = (tid & 7u) << 4;
  const bfloat4 zero4 = bfloat4(bfloat(0.0f));

  for (uint k0 = 0u; k0 < p.L; k0 += BK) {
    TF_UNROLL
    for (uint ri = 0u; ri < 2u; ri++) {
      const uint kr = lr + ri * 16u;
      const uint gk = k0 + kr;
      threadgroup bfloat* dst = KV + kr * LD_KV + lc;
      if (gk < p.L) {
        const device bfloat* src = Kh + ulong(gk) * D + lc;
        *(threadgroup bfloat4*)(dst + 0u) = *(const device bfloat4*)(src + 0u);
        *(threadgroup bfloat4*)(dst + 4u) = *(const device bfloat4*)(src + 4u);
        *(threadgroup bfloat4*)(dst + 8u) = *(const device bfloat4*)(src + 8u);
        *(threadgroup bfloat4*)(dst + 12u) = *(const device bfloat4*)(src + 12u);
      } else {
        *(threadgroup bfloat4*)(dst + 0u) = zero4;
        *(threadgroup bfloat4*)(dst + 4u) = zero4;
        *(threadgroup bfloat4*)(dst + 8u) = zero4;
        *(threadgroup bfloat4*)(dst + 12u) = zero4;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfp::frag<float> s[2] = {tfp::frag<float>(0), tfp::frag<float>(0)};
    TF_UNROLL
    for (short d = 0; d < 8; d++) {
      tfp::frag<bfloat> k0_f, k1_f;
      tfp::frag_get_tg(k0_f, KV, LD_KV, 0, 16 * d, home);
      tfp::frag_get_tg(k1_f, KV, LD_KV, 16, 16 * d, home);
      tfp::mma_16x32<false, true>(s[0], s[1], q_reg[d], k0_f, k1_f);
    }

    TF_UNROLL
    for (short f = 0; f < 2; f++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) s[f][e] *= p.scale2;
    }
    if (k0 + BK > p.L) {
      const int k_rem = int(p.L - k0);
      TF_UNROLL
      for (short f = 0; f < 2; f++) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          s[f][e] = (16 * f + home.x + (e & 3)) < k_rem ? s[f][e] : tfp::kMasked;
        }
      }
    }

    float top_new[2] = {top[0], top[1]};
    tfp::row_fold<true>(s[0], top_new);
    tfp::row_fold<true>(s[1], top_new);
    TF_UNROLL
    for (short f = 0; f < 2; f++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) s[f][e] = fast::exp2(s[f][e] - top_new[e >> 2]);
    }
    float scale_old[2];
    TF_UNROLL
    for (short r = 0; r < 2; r++) {
      scale_old[r] = fast::exp2(top[r] - top_new[r]);
      top[r] = top_new[r];
      total[r] = total[r] * scale_old[r];
    }
    tfp::row_fold<false>(s[0], total);
    tfp::row_fold<false>(s[1], total);
    TF_UNROLL
    for (short i = 0; i < 8; i++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) acc[i][e] *= scale_old[e >> 2];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    TF_UNROLL
    for (uint ri = 0u; ri < 2u; ri++) {
      const uint kr = lr + ri * 16u;
      const uint gk = k0 + kr;
      threadgroup bfloat* dst = KV + kr * LD_KV + lc;
      if (gk < p.L) {
        const device bfloat* src = Vh + ulong(gk) * D + lc;
        *(threadgroup bfloat4*)(dst + 0u) = *(const device bfloat4*)(src + 0u);
        *(threadgroup bfloat4*)(dst + 4u) = *(const device bfloat4*)(src + 4u);
        *(threadgroup bfloat4*)(dst + 8u) = *(const device bfloat4*)(src + 8u);
        *(threadgroup bfloat4*)(dst + 12u) = *(const device bfloat4*)(src + 12u);
      } else {
        *(threadgroup bfloat4*)(dst + 0u) = zero4;
        *(threadgroup bfloat4*)(dst + 4u) = zero4;
        *(threadgroup bfloat4*)(dst + 8u) = zero4;
        *(threadgroup bfloat4*)(dst + 12u) = zero4;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    TF_UNROLL
    for (short d = 0; d < 8; d += 2) {
      TF_UNROLL
      for (short kk = 0; kk < 2; kk++) {
        tfp::frag<bfloat> v0, v1;
        tfp::frag_get_tg(v0, KV, LD_KV, 16 * kk, 16 * d, home);
        tfp::frag_get_tg(v1, KV, LD_KV, 16 * kk, 16 * d + 16, home);
        tfp::attention_pv(acc[d], acc[d + 1], s[kk], v0, v1, ushort(lane));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float inv0 = 1.0f / total[0];
  const float inv1 = 1.0f / total[1];
  const ulong os = ulong(p.heads) * D;
  device bfloat* op0 = O + ulong(q0_ok ? qr0 : 0u) * os + ulong(h) * D + uint(home.x);
  device bfloat* op1 = O + ulong(q1_ok ? qr1 : 0u) * os + ulong(h) * D + uint(home.x);
  TF_UNROLL
  for (short i = 0; i < 8; i++) {
    if (q0_ok) {
      *(device bfloat4*)(op0 + i * 16) = bfloat4(
          bfloat(acc[i][0] * inv0), bfloat(acc[i][1] * inv0),
          bfloat(acc[i][2] * inv0), bfloat(acc[i][3] * inv0));
    }
    if (q1_ok) {
      *(device bfloat4*)(op1 + i * 16) = bfloat4(
          bfloat(acc[i][4] * inv1), bfloat(acc[i][5] * inv1),
          bfloat(acc[i][6] * inv1), bfloat(acc[i][7] * inv1));
    }
  }
}

#endif
