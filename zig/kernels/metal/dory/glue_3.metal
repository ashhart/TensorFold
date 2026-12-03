// Fused final leave: L2(h) to state and h, with optional tap and next rot_in.
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_leave_l2_rot(
    device bfloat* h [[buffer(0)]],
    device bfloat* state_dst [[buffer(1)]],
    const device half* next_suh [[buffer(2)]],
    constant dory_args& a [[buffer(3)]],
    device half* rot_dst [[buffer(4)]],
    device bfloat* tap_dst [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint chunks = a.width / 128u;
  if (sg >= chunks) return;
  threadgroup float part[32];
  const size_t base = (size_t)row * a.width;
  const uint cbase = sg * 128u;
  const float inv_sqrt128 = 0.08838834764831845f;
  float xh[4];
  float ss = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    xh[j] = float(h[base + col]);
    ss = fma(xh[j], xh[j], ss);
  }
  const float inv = dory_inv_l2_sgs(ss, a.eps, sg, lane, chunks, part);
  const uint n_taps = a.extra >> 8u;
  const uint tap_idx = a.extra & 0xFFu;
  const size_t tbase = ((size_t)row * n_taps + tap_idx) * a.width;
  if (a.stride != 0u) {
    float rv[4];
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      const bfloat st_bf = bfloat(xh[j] * inv);
      state_dst[base + col] = st_bf;
      h[base + col] = st_bf;
      if (n_taps != 0u) tap_dst[tbase + col] = st_bf;
      rv[j] = float(st_bf) * float(next_suh[col]);
    }
    dory_fwht128(rv, lane);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      rot_dst[base + cbase + lane + 32u * j] = half(rv[j] * inv_sqrt128);
    }
  } else {
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      const bfloat st_bf = bfloat(xh[j] * inv);
      state_dst[base + col] = st_bf;
      h[base + col] = st_bf;
      if (n_taps != 0u) tap_dst[tbase + col] = st_bf;
    }
  }
}

// Multi-TG deterministic chunk-widened EXL3 SwiGLU glue.
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_exl3_rot_swiglu_p1(
    const device float* sums_g [[buffer(0)]],
    const device float* sums_u [[buffer(1)]],
    const device half* svg [[buffer(2)]],
    const device half* svu [[buffer(3)]],
    const device float* su_g [[buffer(4)]],
    const device float* su_u [[buffer(5)]],
    constant dory_args& a [[buffer(6)]],
    device bfloat* mv_dst [[buffer(7)]],
    device float* part [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint chunks = a.width / 128u;
  const uint chunk = tg.x, row = tg.y;
  if (chunk >= chunks || row >= a.rows) return;
  const size_t base = (size_t)row * a.width;
  const size_t plane = (size_t)a.rows * a.width;
  const uint cbase = chunk * 128u;
  const float inv_sqrt128 = 0.08838834764831845f;
  float gv[4], uv[4];
  dory_sk_load4(gv, sums_g + base + cbase + lane, plane, a.extra);
  dory_sk_load4(uv, sums_u + base + cbase + lane, plane, a.extra);
  dory_fwht128(gv, lane);
  dory_fwht128(uv, lane);
  float sum = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    const float g_bf = float(bfloat((gv[j] * inv_sqrt128) * float(svg[col])));
    const float u_bf = float(bfloat((uv[j] * inv_sqrt128) * float(svu[col])));
    const float gs = float(bfloat(g_bf * su_g[col]));
    const float us = float(bfloat(u_bf * su_u[col]));
    const float silu_gs = precise::divide(gs, 1.0f + precise::exp(-gs));
    const bfloat mv = bfloat(silu_gs * us);
    mv_dst[base + col] = mv;
    const float mvf = float(mv);
    sum = fma(mvf, mvf, sum);
  }
  const float s = simd_sum(sum);
  if (lane == 0u) part[(size_t)row * chunks + chunk] = s;
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_exl3_rot_swiglu_p2(
    const device bfloat* mv_src [[buffer(0)]],
    const device float* part [[buffer(1)]],
    const device half* down_suh [[buffer(2)]],
    constant dory_args& a [[buffer(3)]],
    device half* rot_dst [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint chunks = a.width / 128u;
  const uint chunk = tg.x, row = tg.y;
  if (chunk >= chunks || row >= a.rows) return;
  const device float* prow = part + (size_t)row * chunks;
  float part_ss = 0.0f;
  for (uint c = lane; c < chunks; c += 32u) part_ss += prow[c];
  const float inv = precise::divide(1.0f, precise::sqrt(simd_sum(part_ss) + a.eps));
  const size_t base = (size_t)row * a.width;
  const uint cbase = chunk * 128u;
  const float inv_sqrt128 = 0.08838834764831845f;
  float rv[4];
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    rv[j] = float(bfloat(float(mv_src[base + col]) * inv)) * float(down_suh[col]);
  }
  dory_fwht128(rv, lane);
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    rot_dst[base + cbase + lane + 32u * j] = half(rv[j] * inv_sqrt128);
  }
}

// logits_f32[r, v] = float(raw_bf16[r, v]) * logit_eff[v].
[[kernel]] void tf_dory_scale_logits(const device bfloat* raw [[buffer(0)]],
                                     const device float* logit_eff [[buffer(1)]],
                                     constant dory_args& a [[buffer(2)]],
                                     device float* logits [[buffer(3)]],
                                     uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const size_t at = (size_t)p.y * a.width + p.x;
  logits[at] = float(raw[at]) * logit_eff[p.x];
}

// Total order for argmax: lowest NaN id wins, else largest logit with ties to lower id.
static inline bool dory_better(float a, uint ia, float b, uint ib) {
  if (ia == 0xffffffffu) return false;
  if (ib == 0xffffffffu) return true;
  if (isnan(a)) return !isnan(b) || ia < ib;
  if (isnan(b)) return false;
  return a > b || (a == b && ia < ib);
}

// First maximum on ties over fp32 logits [rows, vocab] into out_ids[row] (1024-thread vectorized float4).
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_argmax_f32(
    const device float* logits [[buffer(0)]],
    constant dory_args& a [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float sm_val[32];
  threadgroup uint sm_idx[32];
  const device float* x = logits + (size_t)row * a.width;
  float best_v = -INFINITY;
  uint best_i = 0xffffffffu;
  if ((a.width & 3u) == 0u) {
    const uint n4 = a.width >> 2u;
    for (uint k = tid; k < n4; k += 1024u) {
      const uint base = k << 2u;
      const float4 v = *(const device float4*)(x + base);
      if (dory_better(v.x, base, best_v, best_i)) { best_v = v.x; best_i = base; }
      if (dory_better(v.y, base + 1u, best_v, best_i)) { best_v = v.y; best_i = base + 1u; }
      if (dory_better(v.z, base + 2u, best_v, best_i)) { best_v = v.z; best_i = base + 2u; }
      if (dory_better(v.w, base + 3u, best_v, best_i)) { best_v = v.w; best_i = base + 3u; }
    }
  } else {
    for (uint i = tid; i < a.width; i += 1024u) {
      const float v = x[i];
      if (dory_better(v, i, best_v, best_i)) {
        best_v = v;
        best_i = i;
      }
    }
  }
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(best_v, d);
    const uint oi = simd_shuffle_xor(best_i, d);
    if (dory_better(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0u) {
    sm_val[sg] = best_v;
    sm_idx[sg] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float bv = sm_val[lane];
    uint bi = sm_idx[lane];
    for (ushort d = 16u; d > 0u; d >>= 1u) {
      const float ov = simd_shuffle_xor(bv, d);
      const uint oi = simd_shuffle_xor(bi, d);
      if (dory_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0u) out_ids[row] = bi;
  }
}

// Fused scale_logits + argmax_f32 directly over bf16 raw_logits * logit_eff (skips fp32 logits buffer write+read).
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_scale_argmax(
    const device bfloat* raw [[buffer(0)]],
    const device float* logit_eff [[buffer(1)]],
    constant dory_args& a [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float sm_val[32];
  threadgroup uint sm_idx[32];
  const device bfloat* r = raw + (size_t)row * a.width;
  float best_v = -INFINITY;
  uint best_i = 0xffffffffu;
  if ((a.width & 3u) == 0u) {
    const uint n4 = a.width >> 2u;
    for (uint k = tid; k < n4; k += 1024u) {
      const uint base = k << 2u;
      const float4 v = float4(*(const device bfloat4*)(r + base)) * (*(const device float4*)(logit_eff + base));
      if (dory_better(v.x, base, best_v, best_i)) { best_v = v.x; best_i = base; }
      if (dory_better(v.y, base + 1u, best_v, best_i)) { best_v = v.y; best_i = base + 1u; }
      if (dory_better(v.z, base + 2u, best_v, best_i)) { best_v = v.z; best_i = base + 2u; }
      if (dory_better(v.w, base + 3u, best_v, best_i)) { best_v = v.w; best_i = base + 3u; }
    }
  } else {
    for (uint i = tid; i < a.width; i += 1024u) {
      const float v = float(r[i]) * logit_eff[i];
      if (dory_better(v, i, best_v, best_i)) {
        best_v = v;
        best_i = i;
      }
    }
  }
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(best_v, d);
    const uint oi = simd_shuffle_xor(best_i, d);
    if (dory_better(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0u) {
    sm_val[sg] = best_v;
    sm_idx[sg] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float bv = sm_val[lane];
    uint bi = sm_idx[lane];
    for (ushort d = 16u; d > 0u; d >>= 1u) {
      const float ov = simd_shuffle_xor(bv, d);
      const uint oi = simd_shuffle_xor(bi, d);
      if (dory_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0u) out_ids[row] = bi;
  }
}

// EXL3 LM head output rotation with folded FP32 svh_eff = svh * logit_scale / std -> FP32 logits (in-place safe).
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_exl3_head_rot_f32(
    const device float* sums [[buffer(0)]],
    const device float* svh_eff [[buffer(1)]],
    constant dory_args& a [[buffer(2)]],
    device float* logits [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tg.x, row = tg.y;
  const uint base = blk << 7u;
  if (base >= a.width || row >= a.rows) return;
  const size_t rbase = (size_t)row * a.width + base;
  float v[4];
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[rbase + lane + 32u * j];
  dory_fwht128(v, lane);
  const float inv_sqrt128 = 0.08838834764831845f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    logits[rbase + lane + 32u * j] = (v[j] * inv_sqrt128) * svh_eff[col];
  }
}

// Fused EXL3 LM head FWHT128 + folded svh_eff + first-maximum argmax (skips writing [rows, vocab] logits).
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_exl3_head_rot_argmax(
    const device float* sums [[buffer(0)]],
    const device float* svh_eff [[buffer(1)]],
    constant dory_args& a [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float sm_val[32];
  threadgroup uint sm_idx[32];
  const device float* x = sums + (size_t)row * a.width;
  const uint n_blks = a.width >> 7u;
  const float inv_sqrt128 = 0.08838834764831845f;
  float best_v = -INFINITY;
  uint best_i = 0xffffffffu;
  for (uint blk = sg; blk < n_blks; blk += 32u) {
    const uint base = blk << 7u;
    float v[4];
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) v[j] = x[base + lane + 32u * j];
    dory_fwht128(v, lane);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const float val = (v[j] * inv_sqrt128) * svh_eff[col];
      if (best_i == 0xffffffffu || val > best_v || (val == best_v && col < best_i)) {
        best_v = val;
        best_i = col;
      }
    }
  }
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(best_v, d);
    const uint oi = simd_shuffle_xor(best_i, d);
    if (oi != 0xffffffffu && (best_i == 0xffffffffu || ov > best_v || (ov == best_v && oi < best_i))) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0u) {
    sm_val[sg] = best_v;
    sm_idx[sg] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float bv = sm_val[lane];
    uint bi = sm_idx[lane];
    for (ushort d = 16u; d > 0u; d >>= 1u) {
      const float ov = simd_shuffle_xor(bv, d);
      const uint oi = simd_shuffle_xor(bi, d);
      if (oi != 0xffffffffu && (bi == 0xffffffffu || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0u) out_ids[row] = bi;
  }
}

// 0-ULP gated attention store + per-head sum-of-squares (DH == 256, 32 lanes x 8 cols).
inline void dory_gate_store_256(
    device bfloat* O,
    const device float* SIG,
    device float* SS,
    size_t row,
    uint head,
    uint heads,
    float4 acc0,
    float4 acc1,
    float denom,
    uint lane) {
  const float inv = precise::divide(1.0f, denom);
  const size_t obase = (row * heads + head) * 256u + 8u * lane;
  const float4 a0 = float4(bfloat4(acc0 * inv));
  const float4 a1 = float4(bfloat4(acc1 * inv));
  const float4 s0 = *(const device float4*)(SIG + obase);
  const float4 s1 = *(const device float4*)(SIG + obase + 4u);
  const bfloat4 t0 = bfloat4(a0 * s0);
  const bfloat4 t1 = bfloat4(a1 * s1);
  *(device bfloat4*)(O + obase) = t0;
  *(device bfloat4*)(O + obase + 4u) = t1;
  const float4 f0 = float4(t0), f1 = float4(t1);
  const float ss = fma(f0.x, f0.x, fma(f0.y, f0.y, fma(f0.z, f0.z, fma(f0.w, f0.w,
                   fma(f1.x, f1.x, fma(f1.y, f1.y, fma(f1.z, f1.z, f1.w * f1.w)))))));
  const float hss = simd_sum(ss);
  if (lane == 0u) SS[row * heads + head] = hss;
}

// Vectorized GQA decode/verify attention partials over key block [from, to) into PM, PL, PO (or directly into O...
template <bool GATE = false>
inline void dory_decode_vec_core(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    device float* PM,
    device float* PL,
    device float* PO,
    device bfloat* O,
    const device float* SIG,
    device float* SS,
    uint head,
    uint kv,
    uint q_row,
    uint pos,
    uint heads,
    uint groups,
    uint ring,
    uint window,
    uint blocks,
    uint chunk,
    uint first,
    float scale,
    uint part_rows,
    uint part_row,
    uint slot_blocks,
    uint blk_z,
    uint lane) {
  constexpr uint DH = DORY_DH;
  if (head >= heads || blk_z >= blocks) return;
  const uint block = first + blk_z;
  const uint floor_k = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
  const uint from = max(floor_k, block * chunk);
  const uint to = min(pos + 1u, (block + 1u) * chunk);
  const size_t ld = (size_t)groups * DH;
  const size_t slot = ((size_t)head * part_rows + part_row) * slot_blocks + blk_z;
#if DORY_DH == 256
  constexpr float kLog2e = 1.44269504089f;
  const device ushort* q_u = reinterpret_cast<const device ushort*>(Q + ((size_t)q_row * heads + head) * DH + 8u * lane);
  const device ushort* k_u = reinterpret_cast<const device ushort*>(K);
  const device ushort* v_u = reinterpret_cast<const device ushort*>(V);
  const float s_log2 = scale * kLog2e;
  const float4 q0 = s_log2 * as_type<float4>(uint4(*(const device ushort4*)q_u) << 16u);
  const float4 q1 = s_log2 * as_type<float4>(uint4(*(const device ushort4*)(q_u + 4u)) << 16u);
  float4 acc0 = 0.0f, acc1 = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  const size_t kv_off = (size_t)kv * DH + 8u * lane;
  const uint safe_from = ring ? (from % ring) : from;
  uint cur = safe_from;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    size_t ats[4];
    float dp[4];
    DORY_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const bool live = i0 + u < to;
      const size_t at = (size_t)(live ? cur : safe_from) * ld + kv_off;
      ats[u] = at;
      if (live) {
        cur += 1u;
        if (ring != 0u && cur == ring) cur = 0u;
      }
      const float4 k0 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at)) << 16u);
      const float4 k1 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at + 4u)) << 16u);
      dp[u] = dot(q0, k0) + dot(q1, k1);
    }
    float score[4];
    DORY_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const float sc = simd_sum(dp[u]);
      score[u] = (i0 + u < to) ? sc : -INFINITY;
    }
    const ushort4 v0a = *(const device ushort4*)(v_u + ats[0]);
    const ushort4 v0b = *(const device ushort4*)(v_u + ats[0] + 4u);
    const ushort4 v1a = *(const device ushort4*)(v_u + ats[1]);
    const ushort4 v1b = *(const device ushort4*)(v_u + ats[1] + 4u);
    const ushort4 v2a = *(const device ushort4*)(v_u + ats[2]);
    const ushort4 v2b = *(const device ushort4*)(v_u + ats[2] + 4u);
    const ushort4 v3a = *(const device ushort4*)(v_u + ats[3]);
    const ushort4 v3b = *(const device ushort4*)(v_u + ats[3] + 4u);
    const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
    const float rescale = (top == -INFINITY) ? 0.0f : fast::exp2(top - peak);
    mass *= rescale;
    acc0 *= rescale;
    acc1 *= rescale;
    const float w0 = (i0 + 0u < to) ? fast::exp2(score[0] - peak) : 0.0f;
    const float w1 = (i0 + 1u < to) ? fast::exp2(score[1] - peak) : 0.0f;
    const float w2 = (i0 + 2u < to) ? fast::exp2(score[2] - peak) : 0.0f;
    const float w3 = (i0 + 3u < to) ? fast::exp2(score[3] - peak) : 0.0f;
    mass += (w0 + w1) + (w2 + w3);
    acc0 = fma(w0, as_type<float4>(uint4(v0a) << 16u), acc0);
    acc1 = fma(w0, as_type<float4>(uint4(v0b) << 16u), acc1);
    acc0 = fma(w1, as_type<float4>(uint4(v1a) << 16u), acc0);
    acc1 = fma(w1, as_type<float4>(uint4(v1b) << 16u), acc1);
    acc0 = fma(w2, as_type<float4>(uint4(v2a) << 16u), acc0);
    acc1 = fma(w2, as_type<float4>(uint4(v2b) << 16u), acc1);
    acc0 = fma(w3, as_type<float4>(uint4(v3a) << 16u), acc0);
    acc1 = fma(w3, as_type<float4>(uint4(v3b) << 16u), acc1);
    top = peak;
  }
  if (blocks == 1u) {
    const float inv_m = precise::divide(1.0f, mass);
    const size_t obase = ((size_t)q_row * heads + head) * DH + 8u * lane;
    if (GATE) {
      const float4 a0 = float4(bfloat4(acc0 * inv_m));
      const float4 a1 = float4(bfloat4(acc1 * inv_m));
      const float4 s0 = *(const device float4*)(SIG + obase);
      const float4 s1 = *(const device float4*)(SIG + obase + 4u);
      const bfloat4 t0 = bfloat4(a0 * s0);
      const bfloat4 t1 = bfloat4(a1 * s1);
      *(device bfloat4*)(O + obase) = t0;
      *(device bfloat4*)(O + obase + 4u) = t1;
      const float4 f0 = float4(t0), f1 = float4(t1);
      const float ss = fma(f0.x, f0.x, fma(f0.y, f0.y, fma(f0.z, f0.z, fma(f0.w, f0.w,
                       fma(f1.x, f1.x, fma(f1.y, f1.y, fma(f1.z, f1.z, f1.w * f1.w)))))));
      const float hss = simd_sum(ss);
      if (lane == 0u) SS[(size_t)q_row * heads + head] = hss;
    } else {
      *(device bfloat4*)(O + obase) = bfloat4(acc0 * inv_m);
      *(device bfloat4*)(O + obase + 4u) = bfloat4(acc1 * inv_m);
    }
    return;
  }
  if (lane == 0u) {
    PM[slot] = top;
    PL[slot] = mass;
  }
  *(device float4*)(PO + slot * DH + 8u * lane) = acc0;
  *(device float4*)(PO + slot * DH + 8u * lane + 4u) = acc1;
#else
  (void)SIG;
  (void)SS;
  const bool active = lane < DH;
  const float qv = active ? (scale * float(Q[((size_t)q_row * heads + head) * DH + lane])) : 0.0f;
  float acc = 0.0f, top = -INFINITY, mass = 0.0f;
  for (uint i = from; i < to; ++i) {
    const size_t at = (size_t)(ring ? i % ring : i) * ld + (size_t)kv * DH;
    const float kv_v = active ? float(K[at + lane]) : 0.0f;
    const float vv_v = active ? float(V[at + lane]) : 0.0f;
    const float sc = simd_sum(qv * kv_v);
    const float peak = max(top, sc);
    const float rescale = (top == -INFINITY) ? 0.0f : precise::exp(top - peak);
    const float w = precise::exp(sc - peak);
    mass = mass * rescale + w;
    acc = acc * rescale + w * vv_v;
    top = peak;
  }
  if (blocks == 1u) {
    if (active) O[((size_t)q_row * heads + head) * DH + lane] = bfloat(precise::divide(acc, mass));
    return;
  }
  if (lane == 0u) {
    PM[slot] = top;
    PL[slot] = mass;
  }
  if (active) PO[slot * DH + lane] = acc;
#endif
}

inline void dory_decode_vec_body(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    constant dory_vec_args& a,
    device float* PM,
    device float* PL,
    device float* PO,
    device bfloat* O,
    uint head,
    uint kv,
    uint row,
    uint blk_z,
    uint lane) {
  if (row >= a.rows) return;
  dory_decode_vec_core<false>(Q, K, V, PM, PL, PO, O, nullptr, nullptr, head, kv, row, a.pos + row, a.heads, a.groups, a.ring,
                              a.window, a.blocks, a.chunk, a.first, a.scale, a.rows, row, a.blocks, blk_z, lane);
}
