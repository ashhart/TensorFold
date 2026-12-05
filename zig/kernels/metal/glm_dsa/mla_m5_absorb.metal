// M5 NAX latent query absorb (16 rows x 32 cols per TG) and DSA indexer scorer for GLM-5.3.
template <bool OUT_BF16>
inline void glm_mla_absorb_m5_impl(
    const device float* q, const device uchar* W,
    const device M5MlaRow* rows, constant M5MlaArgs& a,
    device uchar* qlat_raw, device float* qrope,
    const device float* inv,
    uint3 tg, uint lane) {
  const uint c0 = tg.x * 32u;
  const uint h = tg.y;
  const uint r0 = tg.z * 16u;
  if (h >= a.heads || r0 >= a.rows) return;
  const uint nr = min(16u, a.rows - r0);
  const uint hg = a.head0 + h;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);

  tfp::frag<float> acc_lo = tfp::frag<float>(0.0f);
  tfp::frag<float> acc_hi = tfp::frag<float>(0.0f);

  const uint o0 = 448u * hg;
  const device float* q_base = q + ulong(r0) * a.q_stride + h * M5_QK;

  if (a.kvb_bf16) {
    const device bfloat* bf = reinterpret_cast<const device bfloat*>(W + a.kvb) + ulong(o0) * M5_LAT + c0;
    for (uint d16 = 0u; d16 < 12u; ++d16) {
      tfp::frag<bfloat> qf, w0, w1;
      tfp::frag_get_in(qf, q_base, int(a.q_stride), 0, int(16u * d16), home, int(nr), int(M5_NOPE));
      tfp::frag_get(w0, bf, int(M5_LAT), int(16u * d16), 0, home);
      tfp::frag_get(w1, bf, int(M5_LAT), int(16u * d16), 16, home);
      tfp::mma_16x32<false, false>(acc_lo, acc_hi, qf, w0, w1);
    }
  } else {
    const device uchar* fp8 = W + a.kvb + ulong(o0) * M5_LAT + c0;
    const device float* scale = reinterpret_cast<const device float*>(W + a.kvb_scale);
    const uint cb = c0 >> 7;
    const uint b0 = o0 >> 7;
    const uint b1_cut = (b0 + 1u) * 128u - o0;
    const uint b2_cut = (b0 + 2u) * 128u - o0;
    const half sc0 = half(scale[b0 * a.kvb_in_blocks + cb] * 256.0f);
    const half sc1 = half(scale[(b0 + 1u) * a.kvb_in_blocks + cb] * 256.0f);
    const half sc2 = (b2_cut < M5_NOPE) ? half(scale[(b0 + 2u) * a.kvb_in_blocks + cb] * 256.0f) : sc1;

    for (uint d16 = 0u; d16 < 12u; ++d16) {
      const uint d_row0 = 16u * d16 + hy;
      const uint d_row1 = d_row0 + 8u;
      const half s_r0 = (d_row0 < b1_cut) ? sc0 : ((d_row0 < b2_cut) ? sc1 : sc2);
      const half s_r1 = (d_row1 < b1_cut) ? sc0 : ((d_row1 < b2_cut) ? sc1 : sc2);
      const uint q00 = *reinterpret_cast<const device uint*>(fp8 + ulong(d_row0) * M5_LAT + hx);
      const uint q01 = *reinterpret_cast<const device uint*>(fp8 + ulong(d_row1) * M5_LAT + hx);
      const uint q10 = *reinterpret_cast<const device uint*>(fp8 + ulong(d_row0) * M5_LAT + 16u + hx);
      const uint q11 = *reinterpret_cast<const device uint*>(fp8 + ulong(d_row1) * M5_LAT + 16u + hx);
      const bfloat4 b00 = bfloat4(m5_e4m3_4_half(q00) * half4(s_r0));
      const bfloat4 b01 = bfloat4(m5_e4m3_4_half(q01) * half4(s_r1));
      const bfloat4 b10 = bfloat4(m5_e4m3_4_half(q10) * half4(s_r0));
      const bfloat4 b11 = bfloat4(m5_e4m3_4_half(q11) * half4(s_r1));
      const tfp::frag<bfloat> w0 = tfp::frag<bfloat>(b00, b01);
      const tfp::frag<bfloat> w1 = tfp::frag<bfloat>(b10, b11);
      tfp::frag<bfloat> qf;
      tfp::frag_get_in(qf, q_base, int(a.q_stride), 0, int(16u * d16), home, int(nr), int(M5_NOPE));
      tfp::mma_16x32<false, false>(acc_lo, acc_hi, qf, w0, w1);
    }
  }

  if (OUT_BF16) {
    device bfloat* qlat = reinterpret_cast<device bfloat*>(qlat_raw);
    if (hy < nr) {
      device bfloat* dst = qlat + (ulong(r0 + hy) * a.heads + h) * M5_LAT + c0 + hx;
      *reinterpret_cast<device bfloat4*>(dst) = bfloat4(float4(acc_lo[0], acc_lo[1], acc_lo[2], acc_lo[3]));
      *reinterpret_cast<device bfloat4*>(dst + 16u) = bfloat4(float4(acc_hi[0], acc_hi[1], acc_hi[2], acc_hi[3]));
    }
    if ((hy + 8u) < nr) {
      device bfloat* dst = qlat + (ulong(r0 + hy + 8u) * a.heads + h) * M5_LAT + c0 + hx;
      *reinterpret_cast<device bfloat4*>(dst) = bfloat4(float4(acc_lo[4], acc_lo[5], acc_lo[6], acc_lo[7]));
      *reinterpret_cast<device bfloat4*>(dst + 16u) = bfloat4(float4(acc_hi[4], acc_hi[5], acc_hi[6], acc_hi[7]));
    }
  } else {
    device float* qlat = reinterpret_cast<device float*>(qlat_raw);
    if (hy < nr) {
      device float* dst = qlat + (ulong(r0 + hy) * a.heads + h) * M5_LAT + c0 + hx;
      *reinterpret_cast<device float4*>(dst) = float4(acc_lo[0], acc_lo[1], acc_lo[2], acc_lo[3]);
      *reinterpret_cast<device float4*>(dst + 16u) = float4(acc_hi[0], acc_hi[1], acc_hi[2], acc_hi[3]);
    }
    if ((hy + 8u) < nr) {
      device float* dst = qlat + (ulong(r0 + hy + 8u) * a.heads + h) * M5_LAT + c0 + hx;
      *reinterpret_cast<device float4*>(dst) = float4(acc_lo[4], acc_lo[5], acc_lo[6], acc_lo[7]);
      *reinterpret_cast<device float4*>(dst + 16u) = float4(acc_hi[4], acc_hi[5], acc_hi[6], acc_hi[7]);
    }
  }

  if (tg.x != 0u) return;
  for (uint r = 0u; r < nr; ++r) {
    const device float* x = q + ulong(r0 + r) * a.q_stride + h * M5_QK + M5_NOPE;
    const float2 o = m5_rope(x[2u * lane], x[2u * lane + 1u], rows[r0 + r].pos, inv, lane);
    qrope[(ulong(r0 + r) * a.heads + h) * M5_ROPE + lane] = o.x;
    qrope[(ulong(r0 + r) * a.heads + h) * M5_ROPE + M5_ROPE / 2u + lane] = o.y;
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void glm_mla_absorb_m5(
    const device float* q [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device M5MlaRow* rows [[buffer(2)]], constant M5MlaArgs& a [[buffer(3)]],
    device uchar* qlat [[buffer(4)]], device float* qrope [[buffer(5)]],
    const device float* inv [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  glm_mla_absorb_m5_impl<false>(q, W, rows, a, qlat, qrope, inv, tg, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void glm_mla_absorb_m5_bf16(
    const device float* q [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device M5MlaRow* rows [[buffer(2)]], constant M5MlaArgs& a [[buffer(3)]],
    device uchar* qlat [[buffer(4)]], device float* qrope [[buffer(5)]],
    const device float* inv [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  glm_mla_absorb_m5_impl<true>(q, W, rows, a, qlat, qrope, inv, tg, lane);
}

// 3. M5 NAX DSA indexer scorer: 4 simdgroups = 64 keys per TG, each computes K[16, 128] @ Q[32, 128]^T in 8 NAX ops.
[[kernel, max_total_threads_per_threadgroup(128)]] void glm_index_scores_m5(
    const device float* q [[buffer(0)]], const device float* proj [[buffer(1)]],
    const device uchar* cache [[buffer(2)]], const device M5MlaRow* rows [[buffer(3)]],
    constant M5IndexArgs& a [[buffer(4)]], device float* score [[buffer(5)]],
    const device float* inv [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat qs[M5_IH * M5_ID];
  threadgroup float ws[M5_IH];
  const uint r = tg.y;
  const M5MlaRow row = rows[r];
  const uint k0_tg = tg.x * 64u;
  if (k0_tg > row.pos) return;

  const device float* qr = q + ulong(r) * a.q_stride;
  for (uint i = tid; i < M5_IH * M5_ID; i += 128u) {
    const uint h = i / M5_ID, c = i % M5_ID;
    if (c >= M5_IROPE) {
      qs[i] = bfloat(qr[i]);
    } else if (c < M5_IROPE / 2u) {
      const float2 o = m5_rope(qr[h * M5_ID + 2u * c], qr[h * M5_ID + 2u * c + 1u], row.pos, inv, c);
      qs[h * M5_ID + c] = bfloat(o.x);
      qs[h * M5_ID + M5_IROPE / 2u + c] = bfloat(o.y);
    }
  }
  if (tid < M5_IH) ws[tid] = proj[ulong(r) * a.proj_stride + a.w_col + tid] * a.head_scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint k0 = k0_tg + sg * 16u;
  if (k0 > row.pos) return;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint key0 = k0 + hy;
  const uint key1 = k0 + hy + 8u;
  const bool live0 = key0 <= row.pos;
  const bool live1 = key1 <= row.pos;

  tfp::frag<float> acc_lo = tfp::frag<float>(0.0f);
  tfp::frag<float> acc_hi = tfp::frag<float>(0.0f);
  float ksc0 = a.key_scale, ksc1 = a.key_scale;

  if (a.kv_fp8 == 0u) {
    const device bfloat* base = reinterpret_cast<const device bfloat*>(cache) + ulong(row.slot) * a.slot_keys * M5_ID;
    const device bfloat* kp0 = base + ulong(key0) * M5_ID + hx;
    const device bfloat* kp1 = base + ulong(key1) * M5_ID + hx;
    const bfloat4 z = bfloat4(bfloat(0.0f));
    TF_UNROLL
    for (uint d16 = 0u; d16 < 8u; ++d16) {
      const bfloat4 kv0 = live0 ? *reinterpret_cast<const device bfloat4*>(kp0 + 16u * d16) : z;
      const bfloat4 kv1 = live1 ? *reinterpret_cast<const device bfloat4*>(kp1 + 16u * d16) : z;
      const tfp::frag<bfloat> kf = tfp::frag<bfloat>(kv0, kv1);
      tfp::frag<bfloat> q0, q1;
      tfp::frag_get_tg(q0, qs, int(M5_ID), 0, int(16u * d16), home);
      tfp::frag_get_tg(q1, qs, int(M5_ID), 16, int(16u * d16), home);
      tfp::mma_16x32<false, true>(acc_lo, acc_hi, kf, q0, q1);
    }
  } else {
    const device uchar* base = cache + ulong(row.slot) * a.slot_keys * M5_FP8_IDX_BYTES;
    const device uchar* kp0 = base + ulong(key0) * M5_FP8_IDX_BYTES;
    const device uchar* kp1 = base + ulong(key1) * M5_FP8_IDX_BYTES;
    ksc0 = live0 ? (*reinterpret_cast<const device float*>(kp0 + 128) * a.key_scale) : 0.0f;
    ksc1 = live1 ? (*reinterpret_cast<const device float*>(kp1 + 128) * a.key_scale) : 0.0f;
    const bfloat4 z = bfloat4(bfloat(0.0f));
    TF_UNROLL
    for (uint d16 = 0u; d16 < 8u; ++d16) {
      const uint off = 16u * d16 + hx;
      const bfloat4 kv0 = live0 ? bfloat4(m5_e4m3_4_half(*reinterpret_cast<const device uint*>(kp0 + off))) : z;
      const bfloat4 kv1 = live1 ? bfloat4(m5_e4m3_4_half(*reinterpret_cast<const device uint*>(kp1 + off))) : z;
      const tfp::frag<bfloat> kf = tfp::frag<bfloat>(kv0, kv1);
      tfp::frag<bfloat> q0, q1;
      tfp::frag_get_tg(q0, qs, int(M5_ID), 0, int(16u * d16), home);
      tfp::frag_get_tg(q1, qs, int(M5_ID), 16, int(16u * d16), home);
      tfp::mma_16x32<false, true>(acc_lo, acc_hi, kf, q0, q1);
    }
  }

  float s0 = 0.0f, s1 = 0.0f;
  TF_UNROLL
  for (uint e = 0u; e < 4u; ++e) {
    const float w_lo = ws[hx + e];
    const float w_hi = ws[16u + hx + e];
    s0 = fma(w_lo, max(acc_lo[e] * ksc0, 0.0f), s0);
    s0 = fma(w_hi, max(acc_hi[e] * ksc0, 0.0f), s0);
    s1 = fma(w_lo, max(acc_lo[4u + e] * ksc1, 0.0f), s1);
    s1 = fma(w_hi, max(acc_hi[4u + e] * ksc1, 0.0f), s1);
  }
  // Lanes sharing the same home.y differ only in bits 0 and 3 (xor 1 and xor 8).
  s0 += simd_shuffle_xor(s0, 1);
  s0 += simd_shuffle_xor(s0, 8);
  s1 += simd_shuffle_xor(s1, 1);
  s1 += simd_shuffle_xor(s1, 8);

  if (hx == 0u) {
    if (live0) score[ulong(r) * a.score_stride + key0] = s0;
    if (live1) score[ulong(r) * a.score_stride + key1] = s1;
  }
}
