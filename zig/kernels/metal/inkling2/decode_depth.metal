//! Parallel raw prompt states and an ordered in-place fold for one-row global decode.
#pragma METAL fp contract(off)

// One original 1,024-key state; all three heads keep their original fragment rows and share KV staging.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_attn_depth_raw(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* rel [[buffer(3)]],
    const device bfloat* proj [[buffer(4)]], const device InkPromptSeg* segs [[buffer(5)]],
    device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    constant InkPromptArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat ks[KEYS * D], vs[KEYS * D];
  const InkPromptSeg s = segs[0];
  const uint group = a.heads / a.kv_heads, total = uint(s.n) * group, m0 = tg.x * PAIRS;
  if (m0 >= total) return;
  const uint kvh = tg.y, c = a.c0 + tg.z, b_lo = c * a.chunk;
  const uint tile_hi = uint(s.p0) + min(m0 + PAIRS - 1, total - 1) / group;
  if (b_lo > tile_hi) return;
  const uint k_hi = min(b_lo + a.chunk - 1, tile_hi), m = m0 + 16 * sg;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint row_a = m + uint(home.y), row_b = row_a + 8;
  const uint pair_a = min(row_a, total - 1), pair_b = min(row_b, total - 1);
  const device bfloat* qb0 = q + ink_prompt_rh(s, a.heads, group, kvh, pair_a) * D;
  const device bfloat* qb1 = q + ink_prompt_rh(s, a.heads, group, kvh, pair_b) * D;
  const size_t hb = s.off + size_t(kvh) * a.ring * D;
  tfp::frag<float> acc[8];
  for (uint d = 0; d < 8; ++d) acc[d] = tfp::frag<float>(0);
  float top[2] = {-INFINITY, -INFINITY}, mass[2] = {0.0f, 0.0f};
  for (uint kt = b_lo; kt <= k_hi; kt += KEYS) {
    const uint tile_end = min(kt + KEYS, k_hi + 1);
    for (uint e = t; e < KEYS * D; e += 256) {
      const uint key = e / D, col = e % D, kp = kt + key;
      const bool live = kp < tile_end;
      const size_t at = hb + size_t((live ? kp : kt) % a.ring) * D + col;
      ks[e] = live ? kc[at] : bfloat(0);
      vs[e] = live ? vc[at] : bfloat(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((kt - b_lo) % 1024 == 0) {
      for (uint d = 0; d < 8; ++d) acc[d] = tfp::frag<float>(0);
      top[0] = top[1] = -INFINITY; mass[0] = mass[1] = 0.0f;
    }
    tfp::frag<float> score[4] = {tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0)};
    if (m < total && kt <= uint(s.p0) + min(m + 15, total - 1) / group) {
      for (uint d = 0; d < 8; ++d) {
        tfp::frag<bfloat> qa, kb0, kb1, kb2, kb3;
        tfp::frag_get_rows(qa, qb0, qb1, 16 * d, home, row_a < total, row_b < total);
        tfp::frag_get_t(kb0, ks, D, 0, 16 * d, home);
        tfp::frag_get_t(kb1, ks, D, 16, 16 * d, home);
        tfp::frag_get_t(kb2, ks, D, 32, 16 * d, home);
        tfp::frag_get_t(kb3, ks, D, 48, 16 * d, home);
        tfp::mma_16x32<false, true>(score[0], score[1], qa, kb0, kb1);
        tfp::mma_16x32<false, true>(score[2], score[3], qa, kb2, kb3);
      }
      float peak[2] = {top[0], top[1]};
      const uint sub_lo = b_lo + ((kt - b_lo) / 1024) * 1024, sub_hi = sub_lo + 1023;
      for (uint h = 0; h < 2; ++h) {
        const uint row = m + uint(home.y) + 8 * h;
        const bool row_live = row < total;
        const uint pos = row_live ? uint(s.p0) + row / group : 0;
        const uint row_k_lo = max(kt, sub_lo), row_k_hi = min(kt + KEYS - 1, min(pos, sub_hi));
        const bool row_needs_rel = row_live && row_k_lo <= row_k_hi && (pos - row_k_hi) < EXTENT;
        float r[REL];
        if (row_needs_rel) {
          const size_t prow = ink_prompt_rh(s, a.heads, group, kvh, row);
          TF_UNROLL
          for (uint j = 0; j < REL; ++j) r[j] = float(rel[prow * REL + j]);
        }
        for (uint f = 0; f < 4; ++f) for (uint ce = 0; ce < 4; ++ce) {
          const uint e = 4 * h + ce, col = uint(home.x) + TF_COL(e), kp = kt + 16 * f + col;
          const bool live = row_live && kp <= pos && kp >= sub_lo && kp <= sub_hi;
          const uint distance = live ? pos - kp : 0;
          float bias = 0.0f;
          if (live && distance < EXTENT) {
            float acc_b = 0.0f;
            TF_UNROLL
            for (uint j = 0; j < REL; ++j) acc_b += r[j] * float(proj[j * EXTENT + distance]);
            bias = float(bfloat(acc_b));
          }
          score[f][e] = live ? (score[f][e] * a.scale + bias) * LOG2E : -INFINITY;
        }
      }
      ink_rows(score, peak, true);
      float keep[2];
      for (uint h = 0; h < 2; ++h) {
        const float mu = peak[h] == -INFINITY ? 0.0f : peak[h];
        keep[h] = precise::exp2(top[h] - mu);
        top[h] = peak[h]; mass[h] *= keep[h];
      }
      tfp::frag<bfloat> p[4];
      for (uint f = 0; f < 4; ++f) for (uint e = 0; e < 8; ++e) {
        const float mu = peak[e >> 2] == -INFINITY ? 0.0f : peak[e >> 2];
        p[f][e] = bfloat(precise::exp2(score[f][e] - mu));
      }
      // Reduce the rounded P, not its pre-bf16 exponential.
      tfp::frag<float> rounded[4];
      for (uint f = 0; f < 4; ++f) for (uint e = 0; e < 8; ++e) rounded[f][e] = float(p[f][e]);
      ink_rows(rounded, mass, false);
      for (uint d = 0; d < 8; ++d) for (uint e = 0; e < 8; ++e) acc[d][e] *= keep[e >> 2];
      for (uint f = 0; f < 4; ++f) for (uint d = 0; d < 8; d += 2) {
        tfp::frag<bfloat> v0, v1;
        tfp::frag_get(v0, vs, D, 16 * f, 16 * d, home);
        tfp::frag_get(v1, vs, D, 16 * f, 16 * d + 16, home);
        tfp::mma_16x32<false, false>(acc[d], acc[d + 1], p[f], v0, v1);
      }
    }
    // The ordered fold runs after every raw 1,024-key state is stored.
    threadgroup_barrier(mem_flags::mem_threadgroup); // no simdgroup reads ks/vs when the next tile overwrites them
  }
  if (m >= total) return;
  for (uint d = 0; d < 8; ++d) for (uint e = 0; e < 8; ++e) {
    const uint row = m + uint(home.y) + (e >> 2) * 8, col = uint(home.x) + TF_COL(e);
    if (row >= total) continue;
    const uint pos = uint(s.p0) + row / group;
    if (b_lo > pos) continue;
    const size_t prow = ink_prompt_rh(s, a.heads, group, kvh, row);
    part_o[(prow * a.chunks + c - a.c0) * D + 16 * d + col] = acc[d][e];
  }
  if (home.x == 0) for (uint h = 0; h < 2; ++h) {
    const uint row = m + uint(home.y) + 8 * h;
    if (row >= total || b_lo > uint(s.p0) + row / group) continue;
    const size_t prow = ink_prompt_rh(s, a.heads, group, kvh, row);
    part_ml[prow * a.chunks + c - a.c0] = float2(top[h], mass[h]);
  }
}

struct InkDepthFoldArgs { uint heads, window, chunk, c0, chunks, subs; };

// Replay main's raw-state folds, compacting each head in place only after every reader passed the barrier.
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_depth_fold(device float* part_o [[buffer(0)]], device float2* part_ml [[buffer(1)]],
    const device int* rpos [[buffer(2)]], constant InkDepthFoldArgs& a [[buffer(3)]],
    uint rh [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  const uint pos = uint(rpos[rh / a.heads]);
  for (uint c = 0; c <= pos / a.chunk; ++c) {
    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    const uint last = min(a.subs - 1, (pos - c * a.chunk) / 1024);
    for (uint u = 0; u <= last; ++u) {
      const size_t at = size_t(rh) * a.chunks + c * a.subs + u;
      const float2 ml = part_ml[at];
      if (ml.x == -INFINITY) continue;
      float x, y;
      ink_fold(mm, ll, ml.x, ml.y, x, y);
      o = o * x + part_o[at * D + d] * y;
    }
    threadgroup_barrier(mem_flags::mem_device);
    const size_t dst = size_t(rh) * a.chunks + c;
    part_o[dst * D + d] = o;
    if (d == 0) part_ml[dst] = float2(mm, ll);
  }
}
