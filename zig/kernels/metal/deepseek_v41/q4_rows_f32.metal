


// FP32 dense kernels: V3F streaming K-loop, SKF split-K K-loop, V3E_Q3A asymmetric Q3a_g64 for the DSpark head.
template <uint RT, uint NB, uint CL, uint MODE, typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_q_v3f(
    const device uchar* X0 [[buffer(0)]],
    const device uchar* Q0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    device uchar*       Y0 [[buffer(3)]],
    constant TfDsv41QWArgs& a [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
  (void)S0;
  constexpr uint BW = CL * NB;
  constexpr ulong sb_bytes = (MODE == 1u) ? 176ul : ((MODE == 2u) ? 160ul : 144ul);
  const uint col_base = (tg.x * nsg + sg) * BW;
  if (col_base >= a.N) return;
  const device bfloat4* X4 = reinterpret_cast<const device bfloat4*>(X0 + long(tg.y) * a.xs);
  const device uchar* Wbase = Q0 + long(tg.y) * a.ws;
  device T* Y = reinterpret_cast<device T*>(Y0 + long(tg.y) * a.ys);
  const uint GL = 32u / CL, c = lane / GL, gl = lane % GL, k4 = a.K >> 2u;
  const ulong row_bytes = a.h_off;

  float acc[NB][RT];
  for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) acc[nb][r] = 0.0f;

  for (uint g = gl; g < a.groups; g += GL) {
    const uint sb = g >> 3u, gi = g & 7u;
    uint4 ql[NB]; uint qh[NB]; float sc[NB], mn[NB];
    for (uint nb = 0; nb < NB; ++nb) {
      const uint n = col_base + c * NB + nb;
      const device uchar* sbp = Wbase + ulong(min(n, a.N - 1u)) * row_bytes + ulong(sb) * sb_bytes;
      ql[nb] = reinterpret_cast<const device uint4*>(sbp)[gi];
      if (MODE == 1u) { qh[nb] = reinterpret_cast<const device uint*>(sbp + 128ul)[gi]; sc[nb] = float(reinterpret_cast<const device half*>(sbp + 160ul)[gi]); mn[nb] = 0.0f; }
      else if (MODE == 2u) { const half2 sm = reinterpret_cast<const device half2*>(sbp + 128ul)[gi]; sc[nb] = float(sm.x); mn[nb] = float(sm.y); qh[nb] = 0u; }
      else { sc[nb] = float(reinterpret_cast<const device half*>(sbp + 128ul)[gi]); mn[nb] = 0.0f; qh[nb] = 0u; }
    }
    float gp[NB][RT];
    for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) gp[nb][r] = 0.0f;
    float xsum[RT];
    if (MODE == 2u) for (uint r = 0; r < RT; ++r) xsum[r] = 0.0f;
    for (uint w = 0; w < 4u; ++w) for (uint h = 0; h < 2u; ++h) {
      float4 wf[NB];
      for (uint nb = 0; nb < NB; ++nb) {
        if (MODE == 1u) wf[nb] = tf_q5_f4(ql[nb][w] >> (h * 16u), qh[nb] >> (w * 8u + h * 4u));
        else if (MODE == 2u) wf[nb] = tf_q4a_f4(ql[nb][w] >> (h * 16u));
        else wf[nb] = tf_q4_f4(ql[nb][w] >> (h * 16u));
      }
      const uint x_at = 8u * g + 2u * w + h;
      for (uint r = 0; r < RT; ++r) {
        const float4 x4 = float4(X4[ulong(min(r, a.R - 1u)) * k4 + x_at]);
        if (MODE == 2u) xsum[r] += (x4.x + x4.y) + (x4.z + x4.w);
        for (uint nb = 0; nb < NB; ++nb) gp[nb][r] += dot(x4, wf[nb]);
      }
    }
    for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r)
      acc[nb][r] = (MODE == 2u) ? fma(gp[nb][r], sc[nb], fma(mn[nb], xsum[r], acc[nb][r])) : fma(gp[nb][r], sc[nb], acc[nb][r]);
  }
  for (uint nb = 0; nb < NB; ++nb) {
    const uint col = col_base + c * NB + nb;
    if (col >= a.N) continue;
    for (uint r = 0; r < RT; ++r) {
      float v = acc[nb][r];
      for (uint m = 1; m < GL; m <<= 1) v += simd_shuffle_xor(v, m);
      if (gl == 0u && r < a.R) Y[ulong(r) * a.N + col] = T(v);
    }
  }
}

template <uint RT, uint NB, uint CL, uint MODE, typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_q_skf(
    const device uchar* X0 [[buffer(0)]],
    const device uchar* Q0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    device uchar*       Y0 [[buffer(3)]],
    constant TfDsv41QWArgs& a [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tile  [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
  (void)S0;
  constexpr uint BW = CL * NB;
  threadgroup float roots[8 * BW * RT];
  const device bfloat4* X4 = reinterpret_cast<const device bfloat4*>(X0 + long(tg.y) * a.xs);
  const device uchar* Wbase = Q0 + long(tg.y) * a.ws;
  device T* Y = reinterpret_cast<device T*>(Y0 + long(tg.y) * a.ys);
  const uint GL = 32u / CL, c = lane / GL, gl = lane % GL, k4 = a.K >> 2u;
  const ulong row_bytes = a.h_off;
  constexpr ulong sb_bytes = (MODE == 1u) ? 176ul : ((MODE == 2u) ? 160ul : 144ul);

  float acc[NB][RT];
  for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) acc[nb][r] = 0.0f;

  for (uint g = tile * GL + gl; g < a.groups; g += nsg * GL) {
    const uint sb = g >> 3u, gi = g & 7u;
    uint4 ql[NB]; uint qh[NB]; float sc[NB], mn[NB];
    for (uint nb = 0; nb < NB; ++nb) {
      const uint n = tg.x * BW + c * NB + nb;
      const device uchar* sbp = Wbase + ulong(min(n, a.N - 1u)) * row_bytes + ulong(sb) * sb_bytes;
      ql[nb] = reinterpret_cast<const device uint4*>(sbp)[gi];
      if (MODE == 1u) { qh[nb] = reinterpret_cast<const device uint*>(sbp + 128ul)[gi]; sc[nb] = float(reinterpret_cast<const device half*>(sbp + 160ul)[gi]); mn[nb] = 0.0f; }
      else if (MODE == 2u) { const half2 sm = reinterpret_cast<const device half2*>(sbp + 128ul)[gi]; sc[nb] = float(sm.x); mn[nb] = float(sm.y); qh[nb] = 0u; }
      else { sc[nb] = float(reinterpret_cast<const device half*>(sbp + 128ul)[gi]); mn[nb] = 0.0f; qh[nb] = 0u; }
    }
    float gp[NB][RT];
    for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) gp[nb][r] = 0.0f;
    float xsum[RT];
    if (MODE == 2u) for (uint r = 0; r < RT; ++r) xsum[r] = 0.0f;
    for (uint w = 0; w < 4u; ++w) for (uint h = 0; h < 2u; ++h) {
      float4 wf[NB];
      for (uint nb = 0; nb < NB; ++nb) {
        if (MODE == 1u) wf[nb] = tf_q5_f4(ql[nb][w] >> (h * 16u), qh[nb] >> (w * 8u + h * 4u));
        else if (MODE == 2u) wf[nb] = tf_q4a_f4(ql[nb][w] >> (h * 16u));
        else wf[nb] = tf_q4_f4(ql[nb][w] >> (h * 16u));
      }
      const uint x_at = 8u * g + 2u * w + h;
      for (uint r = 0; r < RT; ++r) {
        const float4 x4 = float4(X4[ulong(min(r, a.R - 1u)) * k4 + x_at]);
        if (MODE == 2u) xsum[r] += (x4.x + x4.y) + (x4.z + x4.w);
        for (uint nb = 0; nb < NB; ++nb) gp[nb][r] += dot(x4, wf[nb]);
      }
    }
    for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r)
      acc[nb][r] = (MODE == 2u) ? fma(gp[nb][r], sc[nb], fma(mn[nb], xsum[r], acc[nb][r])) : fma(gp[nb][r], sc[nb], acc[nb][r]);
  }
  for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) {
    float v = acc[nb][r];
    for (uint m = 1; m < GL; m <<= 1) v += simd_shuffle_xor(v, m);
    if (gl == 0u) roots[(tile * BW + c * NB + nb) * RT + r] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tile == 0u) {
    for (uint o = lane; o < BW * RT; o += 32u) {
      const uint col = o / RT, r = o % RT;
      if (r >= a.R || tg.x * BW + col >= a.N) continue;
      float v = 0.0f;
      for (uint s = 0; s < nsg; ++s) v += roots[(s * BW + col) * RT + r];
      Y[ulong(r) * a.N + tg.x * BW + col] = T(v);
    }
  }
}

// Q3a_g64 (3.50 bpw, 112B/256w): 8 sub-groups x 12B (lo16, hi16, b2) + 4 x half2(scale, min)
inline half4 tf_q3a_h4(uint q8, uint h4) {
  const ushort4 u = ushort4(
      ushort((q8 & 3u)         | ((h4 & 1u) << 2u)) | 0x5400u,
      ushort(((q8 >> 2u) & 3u) | ((h4 & 2u) << 1u)) | 0x5400u,
      ushort(((q8 >> 4u) & 3u) | (h4 & 4u))         | 0x5400u,
      ushort(((q8 >> 6u) & 3u) | ((h4 & 8u) >> 1u)) | 0x5400u);
  return as_type<half4>(u) - half4(64.0h);
}

template <uint RT>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_q3a_v3e(
    const device uchar* X0 [[buffer(0)]],
    const device uchar* Q0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    device uchar*       Y0 [[buffer(3)]],
    constant TfDsv41QWArgs& a [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
  (void)S0;
  constexpr uint NB = 2u;
  constexpr ulong sb_bytes = 112ul;
  const uint col_base = (tg.x * nsg + sg) * NB;
  if (col_base >= a.N) return;
  const device bfloat4* X4 = reinterpret_cast<const device bfloat4*>(X0 + long(tg.y) * a.xs);
  const device uchar* Wbase = Q0 + long(tg.y) * a.ws;
  device float* Y = reinterpret_cast<device float*>(Y0 + long(tg.y) * a.ys);
  const uint k4 = a.K >> 2u;
  const ulong row_bytes = a.h_off;

  float acc[NB][RT];
  for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) acc[nb][r] = 0.0f;

  for (uint g = lane; g < a.groups; g += 32u) {
    const uint sb = g >> 3u, gi = g & 7u;
    uint lo16[NB], hi16[NB], b2[NB];
    float sc[NB], mn[NB];
    for (uint nb = 0; nb < NB; ++nb) {
      const uint n = col_base + nb;
      const device uchar* sbp = Wbase + ulong(min(n, a.N - 1u)) * row_bytes + ulong(sb) * sb_bytes;
      const device uint* qp = reinterpret_cast<const device uint*>(sbp + ulong(gi) * 12ul);
      lo16[nb] = qp[0];
      hi16[nb] = qp[1];
      b2[nb]   = qp[2];
      const half2 sm = reinterpret_cast<const device half2*>(sbp + 96ul)[gi >> 1u];
      sc[nb] = float(sm.x) * 16.0f;
      mn[nb] = float(sm.y);
    }
    half4 hd[NB][RT];
    for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) hd[nb][r] = half4(0.0h);
    half4 hx[RT];
    for (uint r = 0; r < RT; ++r) hx[r] = half4(0.0h);
    for (uint j = 0; j < 4u; ++j) {
      half4 wh[NB];
      for (uint nb = 0; nb < NB; ++nb) wh[nb] = tf_q3a_h4(lo16[nb] >> (j * 8u), b2[nb] >> (j * 4u));
      const uint x_at = 8u * g + j;
      for (uint r = 0; r < RT; ++r) {
        const half4 xh = half4(X4[ulong(min(r, a.R - 1u)) * k4 + x_at]);
        hx[r] += xh;
        for (uint nb = 0; nb < NB; ++nb) hd[nb][r] = fma(xh, wh[nb], hd[nb][r]);
      }
    }
    for (uint j = 0; j < 4u; ++j) {
      half4 wh[NB];
      for (uint nb = 0; nb < NB; ++nb) wh[nb] = tf_q3a_h4(hi16[nb] >> (j * 8u), b2[nb] >> (16u + j * 4u));
      const uint x_at = 8u * g + 4u + j;
      for (uint r = 0; r < RT; ++r) {
        const half4 xh = half4(X4[ulong(min(r, a.R - 1u)) * k4 + x_at]);
        hx[r] += xh;
        for (uint nb = 0; nb < NB; ++nb) hd[nb][r] = fma(xh, wh[nb], hd[nb][r]);
      }
    }
    for (uint r = 0; r < RT; ++r) {
      const float xs = float(hx[r].x + hx[r].y) + float(hx[r].z + hx[r].w);
      for (uint nb = 0; nb < NB; ++nb) {
        const float d = float(hd[nb][r].x + hd[nb][r].y) + float(hd[nb][r].z + hd[nb][r].w);
        acc[nb][r] = fma(d, sc[nb], fma(mn[nb], xs, acc[nb][r]));
      }
    }
  }
  for (uint nb = 0; nb < NB; ++nb) {
    const uint col = col_base + nb;
    if (col >= a.N) continue;
    for (uint r = 0; r < RT; ++r) {
      float v = acc[nb][r];
      for (uint m = 1; m < 32u; m <<= 1) v += simd_shuffle_xor(v, m);
      if (lane == 0u && r < a.R) Y[ulong(r) * a.N + col] = v;
    }
  }
}

// V3F and SKF instantiations.
template [[host_name("tf_dsv41_q4a_w9_c4n2_r2_bf16")]] [[kernel]] decltype(tf_dsv41_q_whole<2, 2, 4, 2u, bfloat>) tf_dsv41_q_whole<2, 2, 4, 2u, bfloat>;
template [[host_name("tf_dsv41_q4a_w9_c4n2_r3_bf16")]] [[kernel]] decltype(tf_dsv41_q_whole<3, 2, 4, 2u, bfloat>) tf_dsv41_q_whole<3, 2, 4, 2u, bfloat>;

// V3F for f32 LM heads (the opt-in target Q5 head, DSpark Q5/Q4a heads).
#define TF_QV3F_F32_INST(PFX, MODE, RT) template [[host_name("tf_dsv41_" PFX "_v3e_r" #RT "_f32")]] [[kernel]] decltype(tf_dsv41_q_v3f<RT, 2, 1, MODE, float>) tf_dsv41_q_v3f<RT, 2, 1, MODE, float>;
#define TF_QV3F_F32_R(PFX, MODE) \
  TF_QV3F_F32_INST(PFX, MODE, 1) TF_QV3F_F32_INST(PFX, MODE, 2) TF_QV3F_F32_INST(PFX, MODE, 3) \
  TF_QV3F_F32_INST(PFX, MODE, 4) TF_QV3F_F32_INST(PFX, MODE, 5) TF_QV3F_F32_INST(PFX, MODE, 6) \
  TF_QV3F_F32_INST(PFX, MODE, 8)
TF_QV3F_F32_R("q4",  0u)
TF_QV3F_F32_R("q5",  1u)
TF_QV3F_F32_R("q4a", 2u)

template [[host_name("tf_dsv41_q4a_v3f_g_r2_bf16")]]    [[kernel]] decltype(tf_dsv41_q_v3f<2, 2, 2, 2u, bfloat>) tf_dsv41_q_v3f<2, 2, 2, 2u, bfloat>;
template [[host_name("tf_dsv41_q4a_v3f_g_r3_bf16")]]    [[kernel]] decltype(tf_dsv41_q_v3f<3, 2, 2, 2u, bfloat>) tf_dsv41_q_v3f<3, 2, 2, 2u, bfloat>;
template [[host_name("tf_dsv41_q4a_v3f_a_r4_bf16")]]    [[kernel]] decltype(tf_dsv41_q_v3f<4, 4, 1, 2u, bfloat>) tf_dsv41_q_v3f<4, 4, 1, 2u, bfloat>;
template [[host_name("tf_dsv41_q4a_v3f_c4n4_r4_bf16")]] [[kernel]] decltype(tf_dsv41_q_v3f<4, 4, 4, 2u, bfloat>) tf_dsv41_q_v3f<4, 4, 4, 2u, bfloat>;
template [[host_name("tf_dsv41_q5_v3f_a_r4_bf16")]]     [[kernel]] decltype(tf_dsv41_q_v3f<4, 4, 1, 1u, bfloat>) tf_dsv41_q_v3f<4, 4, 1, 1u, bfloat>;

template [[host_name("tf_dsv41_q4a_skf_h_r1_bf16")]]    [[kernel]] decltype(tf_dsv41_q_skf<1, 4, 2, 2u, bfloat>) tf_dsv41_q_skf<1, 4, 2, 2u, bfloat>;
template [[host_name("tf_dsv41_q4a_skf_e_r1_bf16")]]    [[kernel]] decltype(tf_dsv41_q_skf<1, 2, 1, 2u, bfloat>) tf_dsv41_q_skf<1, 2, 1, 2u, bfloat>;
template [[host_name("tf_dsv41_q4a_skf_g_r2_bf16")]]    [[kernel]] decltype(tf_dsv41_q_skf<2, 2, 2, 2u, bfloat>) tf_dsv41_q_skf<2, 2, 2, 2u, bfloat>;
template [[host_name("tf_dsv41_q4a_skf_h_r3_bf16")]]    [[kernel]] decltype(tf_dsv41_q_skf<3, 4, 2, 2u, bfloat>) tf_dsv41_q_skf<3, 4, 2, 2u, bfloat>;
template [[host_name("tf_dsv41_q4a_skf_h_r4_bf16")]]    [[kernel]] decltype(tf_dsv41_q_skf<4, 4, 2, 2u, bfloat>) tf_dsv41_q_skf<4, 4, 2, 2u, bfloat>;
template [[host_name("tf_dsv41_q5_skf_c4n2_r1_bf16")]]  [[kernel]] decltype(tf_dsv41_q_skf<1, 2, 4, 1u, bfloat>) tf_dsv41_q_skf<1, 2, 4, 1u, bfloat>;

template [[host_name("tf_dsv41_q3a_v3e_r1_f32")]] [[kernel]] decltype(tf_dsv41_q3a_v3e<1>) tf_dsv41_q3a_v3e<1>;
template [[host_name("tf_dsv41_q3a_v3e_r2_f32")]] [[kernel]] decltype(tf_dsv41_q3a_v3e<2>) tf_dsv41_q3a_v3e<2>;
template [[host_name("tf_dsv41_q3a_v3e_r3_f32")]] [[kernel]] decltype(tf_dsv41_q3a_v3e<3>) tf_dsv41_q3a_v3e<3>;
template [[host_name("tf_dsv41_q3a_v3e_r4_f32")]] [[kernel]] decltype(tf_dsv41_q3a_v3e<4>) tf_dsv41_q3a_v3e<4>;
template [[host_name("tf_dsv41_q3a_v3e_r5_f32")]] [[kernel]] decltype(tf_dsv41_q3a_v3e<5>) tf_dsv41_q3a_v3e<5>;
template [[host_name("tf_dsv41_q3a_v3e_r6_f32")]] [[kernel]] decltype(tf_dsv41_q3a_v3e<6>) tf_dsv41_q3a_v3e<6>;
template [[host_name("tf_dsv41_q3a_v3e_r8_f32")]] [[kernel]] decltype(tf_dsv41_q3a_v3e<8>) tf_dsv41_q3a_v3e<8>;


// FP32 Q4a_g64: 144 bytes a 256 weights (128 B uint4 nibbles, 16 B half2 scale/min), 4.50 bpw.
template <uint RT>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_q4a64_v3f(
    const device uchar* X0 [[buffer(0)]],
    const device uchar* Q0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    device uchar*       Y0 [[buffer(3)]],
    constant TfDsv41QWArgs& a [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
  (void)S0;
  constexpr uint NB = 2u;
  constexpr ulong sb_bytes = 144ul;
  const uint col_base = (tg.x * nsg + sg) * NB;
  if (col_base >= a.N) return;
  const device bfloat4* X4 = reinterpret_cast<const device bfloat4*>(X0 + long(tg.y) * a.xs);
  const device uchar* Wbase = Q0 + long(tg.y) * a.ws;
  device float* Y = reinterpret_cast<device float*>(Y0 + long(tg.y) * a.ys);
  const uint k4 = a.K >> 2u;
  const ulong row_bytes = a.h_off;

  float acc[NB][RT];
  for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) acc[nb][r] = 0.0f;

  for (uint g = lane; g < a.groups; g += 32u) {
    const uint sb = g >> 3u, gi = g & 7u;
    uint4 ql[NB];
    float sc[NB], mn[NB];
    for (uint nb = 0; nb < NB; ++nb) {
      const uint n = col_base + nb;
      const device uchar* sbp = Wbase + ulong(min(n, a.N - 1u)) * row_bytes + ulong(sb) * sb_bytes;
      ql[nb] = reinterpret_cast<const device uint4*>(sbp)[gi];
      const half2 sm = reinterpret_cast<const device half2*>(sbp + 128ul)[gi >> 1u];
      sc[nb] = float(sm.x);
      mn[nb] = float(sm.y);
    }
    float gp[NB][RT];
    for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) gp[nb][r] = 0.0f;
    float xsum[RT];
    for (uint r = 0; r < RT; ++r) xsum[r] = 0.0f;
    for (uint w = 0; w < 4u; ++w) for (uint h = 0; h < 2u; ++h) {
      const float4 wf0 = tf_q4a_f4(ql[0][w] >> (h * 16u));
      const float4 wf1 = tf_q4a_f4(ql[1][w] >> (h * 16u));
      const uint x_at = 8u * g + 2u * w + h;
      for (uint r = 0; r < RT; ++r) {
        const float4 x4 = float4(X4[ulong(min(r, a.R - 1u)) * k4 + x_at]);
        xsum[r] += (x4.x + x4.y) + (x4.z + x4.w);
        gp[0][r] += dot(x4, wf0);
        gp[1][r] += dot(x4, wf1);
      }
    }
    for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r)
      acc[nb][r] = fma(gp[nb][r], sc[nb], fma(mn[nb], xsum[r], acc[nb][r]));
  }
  for (uint nb = 0; nb < NB; ++nb) {
    const uint col = col_base + nb;
    if (col >= a.N) continue;
    for (uint r = 0; r < RT; ++r) {
      const float v = simd_sum(acc[nb][r]);
      if (lane == 0u && r < a.R) Y[ulong(r) * a.N + col] = v;
    }
  }
}

template [[host_name("tf_dsv41_q5_skf_g_r2_bf16")]]   [[kernel]] decltype(tf_dsv41_q_skf<2, 2, 2, 1u, bfloat>) tf_dsv41_q_skf<2, 2, 2, 1u, bfloat>;
template [[host_name("tf_dsv41_q5_skf_d_r2_bf16")]]   [[kernel]] decltype(tf_dsv41_q_skf<2, 1, 1, 1u, bfloat>) tf_dsv41_q_skf<2, 1, 1, 1u, bfloat>;

template [[host_name("tf_dsv41_q4a64_v3f_r1_f32")]] [[kernel]] decltype(tf_dsv41_q4a64_v3f<1>) tf_dsv41_q4a64_v3f<1>;
template [[host_name("tf_dsv41_q4a64_v3f_r2_f32")]] [[kernel]] decltype(tf_dsv41_q4a64_v3f<2>) tf_dsv41_q4a64_v3f<2>;
template [[host_name("tf_dsv41_q4a64_v3f_r3_f32")]] [[kernel]] decltype(tf_dsv41_q4a64_v3f<3>) tf_dsv41_q4a64_v3f<3>;
template [[host_name("tf_dsv41_q4a64_v3f_r4_f32")]] [[kernel]] decltype(tf_dsv41_q4a64_v3f<4>) tf_dsv41_q4a64_v3f<4>;
template [[host_name("tf_dsv41_q4a64_v3f_r5_f32")]] [[kernel]] decltype(tf_dsv41_q4a64_v3f<5>) tf_dsv41_q4a64_v3f<5>;
template [[host_name("tf_dsv41_q4a64_v3f_r6_f32")]] [[kernel]] decltype(tf_dsv41_q4a64_v3f<6>) tf_dsv41_q4a64_v3f<6>;
template [[host_name("tf_dsv41_q4a64_v3f_r8_f32")]] [[kernel]] decltype(tf_dsv41_q4a64_v3f<8>) tf_dsv41_q4a64_v3f<8>;


// Fused Q4a wo_a, act_quant and the [G][R][ol] to [R][G][ol] transpose in one dispatch.
inline float tf_q4_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }
inline int tf_q4_log2c(float v) {
  const uint b = as_type<uint>(v);
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}
inline uint tf_q4_e4m3(float a) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
}
inline float tf_q4_e4m3v(uint c) { return float(as_type<half>(ushort((c & 0x7Fu) << 7))) * 256.0f; }
inline bfloat tf_q4_actq(float v) {
  const bool bad = simd_any(!isfinite(v));
  const float amax = simd_max(fabs(v));
  const int e = tf_q4_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
  const float q = tf_q4_e4m3v(tf_q4_e4m3(min(fabs(v) * tf_q4_pow2(-e), 448.0f))) * tf_q4_pow2(e);
  return bfloat(bad ? NAN : (signbit(v) ? -q : q));
}

template <uint RT>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_q4a_woa_actq(
    const device uchar* X0 [[buffer(0)]],
    const device uchar* Q0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    device uchar*       Y0 [[buffer(3)]],
    constant TfDsv41QWArgs& a [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]) {
  (void)S0;
  constexpr uint NB = 2u;
  constexpr uint CL = 2u;
  constexpr uint GL = 16u;
  constexpr ulong sb_bytes = 160ul;
  const uint blk_col = tg.x * 32u;
  if (blk_col >= a.N) return;
  const uint sg_col = blk_col + sg * 4u;
  const uint c = lane >> 4u;
  const uint gl = lane & 15u;
  const device bfloat4* X4 = reinterpret_cast<const device bfloat4*>(X0 + long(tg.y) * a.xs);
  const device uchar* Wbase = Q0 + long(tg.y) * a.ws;
  const uint k4 = a.K >> 2u;
  const ulong row_bytes = a.h_off;

  float acc[NB][RT];
  for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) acc[nb][r] = 0.0f;

  for (uint g = gl; g < a.groups; g += GL) {
    const uint sb = g >> 3u, gi = g & 7u;
    uint4 ql[NB]; float sc[NB], mn[NB];
    for (uint nb = 0; nb < NB; ++nb) {
      const uint n = sg_col + c * NB + nb;
      const device uchar* sbp = Wbase + ulong(min(n, a.N - 1u)) * row_bytes + ulong(sb) * sb_bytes;
      ql[nb] = reinterpret_cast<const device uint4*>(sbp)[gi];
      const half2 sm = reinterpret_cast<const device half2*>(sbp + 128ul)[gi];
      sc[nb] = float(sm.x);
      mn[nb] = float(sm.y);
    }
    float gp[NB][RT];
    for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) gp[nb][r] = 0.0f;
    float xsum[RT];
    for (uint r = 0; r < RT; ++r) xsum[r] = 0.0f;
    for (uint w = 0; w < 4u; ++w) for (uint h = 0; h < 2u; ++h) {
      const float4 wf0 = tf_q4a_f4(ql[0][w] >> (h * 16u));
      const float4 wf1 = tf_q4a_f4(ql[1][w] >> (h * 16u));
      const uint x_at = 8u * g + 2u * w + h;
      for (uint r = 0; r < RT; ++r) {
        const float4 x4 = float4(X4[ulong(min(r, a.R - 1u)) * k4 + x_at]);
        xsum[r] += (x4.x + x4.y) + (x4.z + x4.w);
        gp[0][r] += dot(x4, wf0);
        gp[1][r] += dot(x4, wf1);
      }
    }
    for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r)
      acc[nb][r] = fma(gp[nb][r], sc[nb], fma(mn[nb], xsum[r], acc[nb][r]));
  }

  threadgroup float blk[RT][32];
  for (uint nb = 0; nb < NB; ++nb) {
    const uint col_in_blk = sg * 4u + c * NB + nb;
    for (uint r = 0; r < RT; ++r) {
      float v = acc[nb][r];
      v += simd_shuffle_xor(v, 1);
      v += simd_shuffle_xor(v, 2);
      v += simd_shuffle_xor(v, 4);
      v += simd_shuffle_xor(v, 8);
      if (gl == 0u && r < a.R) blk[r][col_in_blk] = float(bfloat(v));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel act_quant across R rows (sg == r, 32 lanes == 32-element block) + direct [R][G][ol] write!
  if (sg < a.R) {
    const bfloat qv = tf_q4_actq(blk[sg][lane]);
    device bfloat* Y = reinterpret_cast<device bfloat*>(Y0);
    const ulong G = ulong(a.hs);
    Y[(ulong(sg) * G + ulong(tg.y)) * ulong(a.N) + blk_col + lane] = qv;
  }
}

template [[host_name("tf_dsv41_q4a_woa_actq_r1")]] [[kernel]] decltype(tf_dsv41_q4a_woa_actq<1>) tf_dsv41_q4a_woa_actq<1>;
template [[host_name("tf_dsv41_q4a_woa_actq_r2")]] [[kernel]] decltype(tf_dsv41_q4a_woa_actq<2>) tf_dsv41_q4a_woa_actq<2>;
template [[host_name("tf_dsv41_q4a_woa_actq_r3")]] [[kernel]] decltype(tf_dsv41_q4a_woa_actq<3>) tf_dsv41_q4a_woa_actq<3>;
template [[host_name("tf_dsv41_q4a_woa_actq_r4")]] [[kernel]] decltype(tf_dsv41_q4a_woa_actq<4>) tf_dsv41_q4a_woa_actq<4>;
