#if WINDOW == 0
// Deterministic coalesced reduction of Split-KV full prompt attention partials (log2 m domain).
[[max_total_threads_per_threadgroup(32)]]
[[kernel]] void dory_prompt_attention_merge(const device float* pm [[buffer(0)]], const device float* pl [[buffer(1)]],
                                            const device float* po [[buffer(2)]], device bfloat* O [[buffer(3)]],
                                            constant int2& P [[buffer(4)]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint2 tg [[threadgroup_position_in_grid]]) {
  const int R = P.x, n_splits = P.y;
  const int head = int(tg.x), row = int(tg.y);
  if (head >= NQ || row >= R) return;
  const long slot0 = (long(row) * NQ + head) * n_splits;
  float m_max = kMasked;
  for (int b = int(lane); b < n_splits; b += 32) {
    m_max = max(m_max, pm[slot0 + b]);
  }
  m_max = simd_max(m_max);
  float l_sum = 0.0f;
  for (int b = int(lane); b < n_splits; b += 32) {
    const float mb = pm[slot0 + b];
    const float lb = pl[slot0 + b];
    if (mb != kMasked && lb > 0.0f) l_sum += lb * fast::exp2(mb - m_max);
  }
  l_sum = simd_sum(l_sum);
  const float inv = (l_sum > 0.0f) ? precise::divide(1.0f, l_sum) : 0.0f;
#if DH == 256
  float4 acc0 = 0.0f, acc1 = 0.0f;
  for (int b = 0; b < n_splits; b++) {
    const float mb = pm[slot0 + b];
    const float lb = pl[slot0 + b];
    if (mb == kMasked || lb <= 0.0f) continue;
    const float w = fast::exp2(mb - m_max);
    const device float* pb = po + (slot0 + b) * 256 + 8 * int(lane);
    acc0 = fma(w, *(const device float4*)pb, acc0);
    acc1 = fma(w, *(const device float4*)(pb + 4), acc1);
  }
  device bfloat* dst = O + (long(row) * NQ + head) * 256 + 8 * int(lane);
  *(device bfloat4*)dst = bfloat4(acc0 * inv);
  *(device bfloat4*)(dst + 4) = bfloat4(acc1 * inv);
#else
  float acc[DH / 32];
  TF_UNROLL
  for (int d = 0; d < DH / 32; d++) acc[d] = 0.0f;
  for (int b = 0; b < n_splits; b++) {
    const float mb = pm[slot0 + b];
    const float lb = pl[slot0 + b];
    if (mb == kMasked || lb <= 0.0f) continue;
    const float w = fast::exp2(mb - m_max);
    const device float* pb = po + (slot0 + b) * DH + int(lane);
    TF_UNROLL
    for (int d = 0; d < DH / 32; d++) acc[d] += pb[d * 32] * w;
  }
  device bfloat* dst = O + (long(row) * NQ + head) * DH + int(lane);
  TF_UNROLL
  for (int d = 0; d < DH / 32; d++) dst[d * 32] = bfloat(acc[d] * inv);
#endif
}

struct dory_pa_merge_gate_args {
  int rows, n_splits;
  float eps, pad;
};

#if DH == 256
inline void dory_pa_fwht128(thread float (&v)[4], uint lane) {
  TF_UNROLL
  for (uint d = 1u; d < 32u; d <<= 1) {
    const float s = (lane & d) ? -1.0f : 1.0f;
    TF_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = peer + s * v[j];
    }
  }
  const float a0 = v[0] + v[1], b0 = v[0] - v[1];
  const float a1 = v[2] + v[3], b1 = v[2] - v[3];
  v[0] = a0 + a1;
  v[1] = b0 + b1;
  v[2] = a0 - a1;
  v[3] = b0 - b1;
}

inline float dory_pa_pick_bf8(uint2 p0, uint2 p1, ushort src_lane, uint sub) {
  const uint q0 = simd_shuffle(p0.x, src_lane);
  const uint q1 = simd_shuffle(p0.y, src_lane);
  const uint q2 = simd_shuffle(p1.x, src_lane);
  const uint q3 = simd_shuffle(p1.y, src_lane);
  const uint w = (sub & 4u) ? ((sub & 2u) ? q3 : q2) : ((sub & 2u) ? q1 : q0);
  const bfloat2 pair = as_type<bfloat2>(w);
  return float((sub & 1u) ? pair.y : pair.x);
}
#endif

// Fused Split-KV merge + gate + row L2 + o.suh FWHT128 rotation: NQ*32 thr (512), 128 B TG, 0-ULP exact to merge...
[[max_total_threads_per_threadgroup(1024)]]
[[kernel]] void dory_prompt_attention_merge_gate_l2_rot(
    const device float* pm [[buffer(0)]],
    const device float* pl [[buffer(1)]],
    const device float* po [[buffer(2)]],
    const device float* SIG [[buffer(3)]],
    const device half* o_suh [[buffer(4)]],
    constant dory_pa_merge_gate_args& P [[buffer(5)]],
    device half* rot_dst [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint head [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
#if DH == 256
  if (int(row) >= P.rows || int(head) >= NQ) return;
  threadgroup float part[32];
  const int n_splits = P.n_splits;
  const long slot0 = (long(row) * NQ + int(head)) * n_splits;
  float m_max = kMasked;
  for (int b = int(lane); b < n_splits; b += 32) {
    m_max = max(m_max, pm[slot0 + b]);
  }
  m_max = simd_max(m_max);
  float l_sum = 0.0f;
  for (int b = int(lane); b < n_splits; b += 32) {
    const float mb = pm[slot0 + b];
    const float lb = pl[slot0 + b];
    if (mb != kMasked && lb > 0.0f) l_sum += lb * fast::exp2(mb - m_max);
  }
  l_sum = simd_sum(l_sum);
  const float inv_t = (l_sum > 0.0f) ? precise::divide(1.0f, l_sum) : 0.0f;
  float4 acc0 = 0.0f, acc1 = 0.0f;
  for (int b = 0; b < n_splits; b++) {
    const float mb = pm[slot0 + b];
    const float lb = pl[slot0 + b];
    if (mb == kMasked || lb <= 0.0f) continue;
    const float w = fast::exp2(mb - m_max);
    const device float* pb = po + (slot0 + b) * 256 + 8 * int(lane);
    acc0 = fma(w, *(const device float4*)pb, acc0);
    acc1 = fma(w, *(const device float4*)(pb + 4), acc1);
  }
  const size_t obase = ((size_t)row * NQ + head) * 256u + 8u * lane;
  const float4 a0 = float4(bfloat4(acc0 * inv_t));
  const float4 a1 = float4(bfloat4(acc1 * inv_t));
  const float4 s0 = *(const device float4*)(SIG + obase);
  const float4 s1 = *(const device float4*)(SIG + obase + 4u);
  const bfloat4 t0 = bfloat4(a0 * s0);
  const bfloat4 t1 = bfloat4(a1 * s1);
  const float4 f0 = float4(t0), f1 = float4(t1);
  const float ss = fma(f0.x, f0.x, fma(f0.y, f0.y, fma(f0.z, f0.z, fma(f0.w, f0.w,
                   fma(f1.x, f1.x, fma(f1.y, f1.y, fma(f1.z, f1.z, f1.w * f1.w)))))));
  const float hss = simd_sum(ss);
  if (lane == 0u) part[head] = hss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = precise::divide(1.0f, precise::sqrt(simd_sum(int(lane) < NQ ? part[lane] : 0.0f) + P.eps));
  const uint2 p0 = as_type<uint2>(bfloat4(float4(t0) * inv));
  const uint2 p1 = as_type<uint2>(bfloat4(float4(t1) * inv));
  const uint sub = lane & 7u;
  const uint base_lane = lane >> 3;
  const uint hcol = head * 256u;
  const size_t rbase = (size_t)row * (size_t)NQ * 256u + hcol;
  const float inv_sqrt128 = 0.08838834764831845f;
  float rv0[4], rv1[4];
  TF_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint c0 = lane + 32u * j;
    const uint c1 = 128u + c0;
    rv0[j] = dory_pa_pick_bf8(p0, p1, ushort(base_lane + 4u * j), sub) * float(o_suh[hcol + c0]);
    rv1[j] = dory_pa_pick_bf8(p0, p1, ushort(16u + base_lane + 4u * j), sub) * float(o_suh[hcol + c1]);
  }
  dory_pa_fwht128(rv0, lane);
  dory_pa_fwht128(rv1, lane);
  TF_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint c0 = lane + 32u * j;
    rot_dst[rbase + c0] = half(rv0[j] * inv_sqrt128);
    rot_dst[rbase + 128u + c0] = half(rv1[j] * inv_sqrt128);
  }
#else
  (void)pm; (void)pl; (void)po; (void)SIG; (void)o_suh; (void)P; (void)rot_dst;
  (void)row; (void)head; (void)lane;
#endif
}
#endif
