// Fused attention EXL3 epilogues: rotate_out+RoPE, wo_a/wo_b actq+rotate, normq+rot_in, wob_out+postnorm.

struct TfExl3RotRopeArgs {
  uint rows, n, head_dim, positions;
  uint sv_signs, has_bias, pad0, pad1;
};
static_assert(sizeof(TfExl3RotRopeArgs) == 32, "TfExl3RotRopeArgs ABI mismatch");

// Fused dense rotate_out + head-tail 64-dim RoPE (bit-equal to tf_exl3_fast_rotate_out + tf_dsv41_g_rope).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_rotate_out_rope(
    const device float* sums [[buffer(0)]],
    const device ushort* sv [[buffer(1)]],
    const device half* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    const device int* pos_buf [[buffer(4)]],
    const device float* cs [[buffer(5)]],
    constant TfExl3RotRopeArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  #pragma clang fp contract(off)
  const uint row = tg.y;
  const uint base = (tg.x * (tptg.x / 32u) + sg) * 128u;
  if (row >= a.rows || base >= a.n) return;
  const int pos = pos_buf[row];
  if (pos < 0 || uint(pos) >= a.positions) return;
  float v[4];
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[ulong(row) * a.n + base + lane + 32u * j];
  tf_fast_hadamard(v, lane);
  const bool tail_blk = ((base % a.head_dim) + 128u) == a.head_dim;
  const ulong cs_base = ulong(pos) * 64u;
  const uint odd = lane & 1u;
  const uint pair_lo = lane >> 1u;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float out = (v[j] * 0.08838834764831845f) * tf_fast_scale(sv, col, a.sv_signs);
    if (a.has_bias) out += float(bias[col]);
    bfloat b = bfloat(out);
    if (tail_blk && j >= 2u) {
      const float xf = float(b);
      const float other = simd_shuffle_xor(xf, 1u);
      const float x0 = odd ? other : xf;
      const float x1 = odd ? xf : other;
      const uint pr = (j == 2u ? 0u : 16u) + pair_lo;
      const float c = cs[cs_base + pr];
      const float s = cs[cs_base + 32u + pr];
      b = bfloat(odd ? (x0 * s + x1 * c) : (x0 * c - x1 * s));
    }
    y[ulong(row) * a.n + col] = b;
  }
}

inline float tf_fast_actq_val(float vq) {
  const float amax = simd_max(isfinite(vq) ? fabs(vq) : 0.0f);
  const float bad = simd_max(isfinite(vq) ? 0.0f : 1.0f);
  const int e = tf_fast_e4m3_exp(amax);
  const float q = tf_fast_e4m3_val(tf_fast_e4m3_code(min(fabs(vq) * tf_fast_pow2(-e), 448.0f), signbit(vq))) * tf_fast_pow2(e);
  return tf_fast_bf(tf_fast_round_bf16(bad != 0.0f ? NAN : q));
}

struct TfExl3WoGroup {
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong rot_off;
  ulong sum_off;
  uint su_signs, sv_signs, has_bias, pad;
};

struct TfExl3WoArgs {
  uint rows, kg, ol, groups;
  const device ushort* wob_su;
  uint wob_su_signs, pad0;
  TfExl3WoGroup g[16];
};
static_assert(sizeof(TfExl3WoGroup) == 56 && sizeof(TfExl3WoArgs) == 928, "TfExl3WoArgs ABI mismatch");

// Fused attention output act_quant + transpose + all-group wo_a rotate_in (replaces actq + G rotate_ins + 1 barrier).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_woa_actq_rot_in(
    const device ushort* o [[buffer(0)]],
    device uchar* scratch [[buffer(1)]],
    constant TfExl3WoArgs& a [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, gi = tg.z;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || gi >= a.groups || base >= a.kg) return;
  const ulong row_stride = ulong(a.groups) * a.kg;
  const ulong src_base = ulong(row) * row_stride + ulong(gi) * a.kg + base + lane;
  const device ushort* su = a.g[gi].su;
  const uint signs = a.g[gi].su_signs;
  float v[4];
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    v[j] = tf_fast_actq_val(tf_fast_bf(o[src_base + 32u * j])) * tf_fast_scale(su, col, signs);
  }
  tf_fast_hadamard(v, lane);
  device half* dst = reinterpret_cast<device half*>(scratch + a.g[gi].rot_off) + ulong(row) * a.kg + base + lane;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) dst[32u * j] = half(v[j] * 0.08838834764831845f);
}

// Fused all-group wo_a rotate_out + act_quant + transpose + wo_b rotate_in (kills G+2 launches & 2 barriers).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_woa_out_actq_wob_in(
    device uchar* scratch [[buffer(0)]],
    device half* wob_rot [[buffer(1)]],
    constant TfExl3WoArgs& a [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, gi = tg.z;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || gi >= a.groups || base >= a.ol) return;
  const device float* sums = reinterpret_cast<const device float*>(scratch + a.g[gi].sum_off) + ulong(row) * a.ol + base + lane;
  float v[4];
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[32u * j];
  tf_fast_hadamard(v, lane);
  const device ushort* sv = a.g[gi].sv;
  const device half* bias = a.g[gi].bias;
  const uint sv_signs = a.g[gi].sv_signs, has_bias = a.g[gi].has_bias;
  const uint wob_k = a.groups * a.ol;
  const uint wob_off = gi * a.ol;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float out = (v[j] * 0.08838834764831845f) * tf_fast_scale(sv, col, sv_signs);
    if (has_bias) out += float(bias[col]);
    const float aq = tf_fast_actq_val(float(bfloat(out)));
    v[j] = aq * tf_fast_scale(a.wob_su, wob_off + col, a.wob_su_signs);
  }
  tf_fast_hadamard(v, lane);
  device half* dst = wob_rot + ulong(row) * wob_k + wob_off + base + lane;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) dst[32u * j] = half(v[j] * 0.08838834764831845f);
}

struct TfExl3NormqRotArgs {
  uint dim, rows, su0_signs, su1_signs;
  uint has_second, pad0;
  float eps, pad1;
};
static_assert(sizeof(TfExl3NormqRotArgs) == 32, "TfExl3NormqRotArgs ABI mismatch");

// Fused q_norm (RMSNorm + act_quant) + wq_b (& optional ix_wq_b) rotate_in for dim <= 2048 (multiple of 128).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_normq_rot_in(
    const device ushort* qa [[buffer(0)]], const device float* w [[buffer(1)]],
    device ushort* qr [[buffer(2)]], device ushort* qrq [[buffer(3)]],
    const device ushort* su0 [[buffer(4)]], device half* rot0 [[buffer(5)]],
    const device ushort* su1 [[buffer(6)]], device half* rot1 [[buffer(7)]],
    constant TfExl3NormqRotArgs& a [[buffer(8)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part[8];
  threadgroup float hqs[2048];
  const device ushort* x = qa + ulong(r) * a.dim;
  float y[8], wv[8], s = 0.0f;
  for (uint j = 0u; j < 8u; ++j) {
    const uint i = min(t + 256u * j, a.dim - 1u);
    y[j] = tf_fast_bf(x[i]);
    wv[j] = w[i];
    if (t + 256u * j < a.dim) s += y[j] * y[j];
  }
  for (ushort m = 1u; m < 32u; m *= 2u) s += simd_shuffle_xor(s, m);
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0];
  for (uint k = 1u; k < 8u; ++k) tot += part[k];
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  for (uint j = 0u; j < 8u; ++j) {
    const uint i = t + 256u * j;
    if (i - lane < a.dim) {
      const ushort hn = tf_fast_round_bf16(wv[j] * (y[j] * inv));
      const ushort hqb = tf_fast_round_bf16(tf_fast_actq_val(tf_fast_bf(hn)));
      if (i < a.dim) {
        qr[ulong(r) * a.dim + i] = hn;
        qrq[ulong(r) * a.dim + i] = hqb;
        hqs[i] = tf_fast_bf(hqb);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_blk = a.dim >> 7u;
  for (uint blk = sg; blk < n_blk; blk += 8u) {
    const uint base = blk * 128u;
    float h0[4], v0[4];
    TF_FAST_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      h0[j] = hqs[col];
      v0[j] = h0[j] * tf_fast_scale(su0, col, a.su0_signs);
    }
    tf_fast_hadamard(v0, lane);
    device half* d0 = rot0 + ulong(r) * a.dim + base + lane;
    TF_FAST_UNROLL
    for (uint j = 0u; j < 4u; ++j) d0[32u * j] = half(v0[j] * 0.08838834764831845f);
    if (a.has_second) {
      float v1[4];
      TF_FAST_UNROLL
      for (uint j = 0u; j < 4u; ++j) v1[j] = h0[j] * tf_fast_scale(su1, base + lane + 32u * j, a.su1_signs);
      tf_fast_hadamard(v1, lane);
      device half* d1 = rot1 + ulong(r) * a.dim + base + lane;
      TF_FAST_UNROLL
      for (uint j = 0u; j < 4u; ++j) d1[32u * j] = half(v1[j] * 0.08838834764831845f);
    }
  }
}

struct TfExl3WobPostArgs {
  uint dim, rows, sv_signs, has_bias;
  float eps, pad0;
};
static_assert(sizeof(TfExl3WobPostArgs) == 24, "TfExl3WobPostArgs ABI mismatch");

// Fused wo_b rotate_out + mHC hc_post + hc_pre + ffn RMSNorm + act_quant (replaces rotate_out + postnorm + 1 barrier).
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_exl3_wob_out_postnorm(
    const device float* sums [[buffer(0)]], const device ushort* sv [[buffer(1)]],
    const device half* bias [[buffer(2)]], device ushort* aout [[buffer(3)]],
    const device ushort* X [[buffer(4)]], const device float* PRE [[buffer(5)]],
    const device float* Wt [[buffer(6)]], device ushort* H [[buffer(7)]],
    device ushort* HN [[buffer(8)]], device ushort* HQ [[buffer(9)]],
    const device float* PO [[buffer(10)]], const device float* CB [[buffer(11)]],
    device ushort* X1 [[buffer(12)]], constant TfExl3WobPostArgs& a [[buffer(13)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  threadgroup float hs[5120];
  threadgroup float part[8];
  const device ushort* x = X + ulong(r) * 4u * a.dim;
  const device float* p = PRE + r * 4u;
  const device float* po = PO + r * 4u;
  const device float* cb = CB + r * 16u;
  const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
  const uint n_blk = a.dim >> 7u;
  for (uint blk = sg; blk < n_blk; blk += 32u) {
    const uint base = blk * 128u;
    float wv[4];
    TF_FAST_UNROLL
    for (uint j = 0u; j < 4u; ++j) wv[j] = sums[ulong(r) * a.dim + base + lane + 32u * j];
    tf_fast_hadamard(wv, lane);
    TF_FAST_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const uint i = base + lane + 32u * j;
      float out = (wv[j] * 0.08838834764831845f) * tf_fast_scale(sv, i, a.sv_signs);
      if (a.has_bias) out += float(bias[i]);
      const ushort bv = tf_fast_round_bf16(out);
      aout[ulong(r) * a.dim + i] = bv;
      const float b = tf_fast_bf(bv);
      const float v0 = tf_fast_bf(x[i]), v1 = tf_fast_bf(x[a.dim + i]);
      const float v2 = tf_fast_bf(x[2u * a.dim + i]), v3 = tf_fast_bf(x[3u * a.dim + i]);
      float o[4];
      for (uint k = 0u; k < 4u; ++k) {
        const float mm = ((cb[k] * v0 + cb[4u + k] * v1) + cb[8u + k] * v2) + cb[12u + k] * v3;
        const ushort ok = tf_fast_round_bf16(po[k] * b + mm);
        X1[ulong(r) * 4u * a.dim + k * a.dim + i] = ok;
        o[k] = tf_fast_bf(ok);
      }
      const ushort yb = tf_fast_round_bf16(((p0 * o[0] + p1 * o[1]) + p2 * o[2]) + p3 * o[3]);
      hs[i] = tf_fast_bf(yb);
      H[ulong(r) * a.dim + i] = yb;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 256u) {
    float s = 0.0f;
    for (uint i = t; i < a.dim; i += 256u) s += hs[i] * hs[i];
    for (ushort m = 1u; m < 32u; m *= 2u) s += simd_shuffle_xor(s, m);
    if (lane == 0u) part[sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0];
  for (uint k = 1u; k < 8u; ++k) tot += part[k];
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  for (uint i = t; i - lane < a.dim; i += 1024u) {
    const float hv = i < a.dim ? hs[i] : 0.0f;
    const ushort hn = tf_fast_round_bf16(Wt[min(i, a.dim - 1u)] * (hv * inv));
    const float hq = tf_fast_actq_val(tf_fast_bf(hn));
    if (i < a.dim) {
      HN[ulong(r) * a.dim + i] = hn;
      HQ[ulong(r) * a.dim + i] = tf_fast_round_bf16(hq);
    }
  }
}
