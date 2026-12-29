//! M5 global prompts: one independent 1,024-key FP32 state per depth slice; no fold before the ordered replay.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint D = 128, REL = 16, EXTENT = 1024, KEYS = 64, PAIRS = 128;
constant constexpr float LOG2E = 1.4426950408889634f;
struct InkPromptSeg { int row0, n, p0, pad; long off; };
struct InkPromptArgs { uint heads, kv_heads, ring, chunk, c0, chunks; float scale; uint window; };

inline size_t ink_prompt_rh(const thread InkPromptSeg& s, uint heads, uint group, uint kvh, uint pair) {
  return (size_t(s.row0) + pair / group) * heads + kvh * group + pair % group;
}

// The 16x16 block at key row r, column c of a tile in the cache, two loads a lane; a key from `keys` on reads as zero.
inline void ink_tile_get(thread tfp::frag<bfloat>& f, const device bfloat* tile, int r, int c, short2 home, int keys) {
  const device bfloat* q = tile + (r + home.y) * int(D) + (c + home.x);
  const bfloat none = bfloat(0);
  const bfloat4 zero = bfloat4(none, none, none, none);
  f = tfp::frag<bfloat>(r + home.y < keys ? bfloat4(*(const device bfloat4*)q) : zero,
                        r + home.y + 8 < keys ? bfloat4(*(const device bfloat4*)(q + 8 * int(D))) : zero);
}

// Columns c .. c + 3 of two query rows as a left fragment's eight values; a row that is no pair reads as zero.
inline void ink_rows_get(thread tfp::frag<bfloat>& f, const device bfloat* r0, const device bfloat* r1, int c, bool lo, bool hi) {
  const bfloat none = bfloat(0);
  const bfloat4 zero = bfloat4(none, none, none, none);
  f = tfp::frag<bfloat>(lo ? bfloat4(*(const device bfloat4*)(r0 + c)) : zero, hi ? bfloat4(*(const device bfloat4*)(r1 + c)) : zero);
}

inline void ink_rows(thread const tfp::frag<float>* s, thread float (&r)[2], bool maximum) {
  for (uint f = 0; f < 4; ++f) for (uint h = 0; h < 2; ++h) {
    const uint b = 4 * h;
    float v = maximum ? max(max(s[f][b], s[f][b + 1]), max(s[f][b + 2], s[f][b + 3]))
                      : (s[f][b] + s[f][b + 1]) + (s[f][b + 2] + s[f][b + 3]);
    const float x = simd_shuffle_xor(v, ushort(1));
    v = maximum ? max(v, x) : v + x;
    const float y = simd_shuffle_xor(v, ushort(8));
    v = maximum ? max(v, y) : v + y;
    r[h] = maximum ? max(r[h], v) : r[h] + v;
  }
}

// 128 (row, head) pairs and one key head/chunk a 256-thread group; each simdgroup owns 16 pairs.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_attn_prompt_m5_raw1k(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* rel [[buffer(3)]],
    const device bfloat* proj [[buffer(4)]], const device InkPromptSeg* segs [[buffer(5)]],
    device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    constant InkPromptArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const InkPromptSeg s = segs[0];
  const uint group = a.heads / a.kv_heads, total = uint(s.n) * group, m0 = tg.x * PAIRS;
  if (m0 >= total) return;
  const uint kvh = tg.y, c = tg.z, b_lo = c * 1024;
  const uint tile_hi = uint(s.p0) + min(m0 + PAIRS - 1, total - 1) / group;
  if (b_lo > tile_hi) return;
  const uint k_hi = min(b_lo + 1023, tile_hi), m = m0 + 16 * sg;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint row_a = m + uint(home.y), row_b = row_a + 8;
  const uint pair_a = min(row_a, total - 1), pair_b = min(row_b, total - 1);
  const device bfloat* qb0 = q + ink_prompt_rh(s, a.heads, group, kvh, pair_a) * D;
  const device bfloat* qb1 = q + ink_prompt_rh(s, a.heads, group, kvh, pair_b) * D;
  const size_t hb = s.off + size_t(kvh) * a.ring * D;
  tfp::frag<float> acc[8];
  for (uint d = 0; d < 8; ++d) acc[d] = tfp::frag<float>(0);
  // The earlier of the lane's two rows: a tile wholly EXTENT or more before it is live and unbiased for both.
  const uint far_pos = uint(s.p0) + min(row_a, total - 1) / group;
  float top[2] = {-INFINITY, -INFINITY}, mass[2] = {0.0f, 0.0f};
  for (uint kt = b_lo; kt <= k_hi; kt += KEYS) {
    const uint tile_end = min(kt + KEYS, k_hi + 1);
    // Tiles start at multiples of 64 and rings are multiples of 64 rows (attention_plan.attend), so none wraps.
    const device bfloat* tile_k = kc + hb + size_t(kt) * D;
    const device bfloat* tile_v = vc + hb + size_t(kt) * D;
    const int keys = int(tile_end - kt);
    tfp::frag<float> score[4] = {tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0)};
    if (m < total && kt <= uint(s.p0) + min(m + 15, total - 1) / group) {
      for (uint d = 0; d < 8; ++d) {
        tfp::frag<bfloat> qa, kb0, kb1, kb2, kb3;
        ink_rows_get(qa, qb0, qb1, 16 * d + home.x, row_a < total, row_b < total);
        ink_tile_get(kb0, tile_k, 0, 16 * d, home, keys);
        ink_tile_get(kb1, tile_k, 16, 16 * d, home, keys);
        ink_tile_get(kb2, tile_k, 32, 16 * d, home, keys);
        ink_tile_get(kb3, tile_k, 48, 16 * d, home, keys);
        tfp::mma_16x32<false, true>(score[0], score[1], qa, kb0, kb1);
        tfp::mma_16x32<false, true>(score[2], score[3], qa, kb2, kb3);
      }
      float peak[2] = {top[0], top[1]};
      // A 64-key tile lies inside one 1,024-key fold; one ending EXTENT or more before both rows is live and unbiased.
      if (kt + KEYS - 1 + EXTENT <= far_pos) {
        for (uint f = 0; f < 4; ++f) for (uint e = 0; e < 8; ++e)
          score[f][e] = (e >> 2 ? row_b : row_a) < total ? (score[f][e] * a.scale + 0.0f) * LOG2E : -INFINITY;
      } else for (uint h = 0; h < 2; ++h) {
        const uint row = m + uint(home.y) + 8 * h;
        const bool row_live = row < total;
        const uint pos = row_live ? uint(s.p0) + row / group : 0;
        const uint row_k_lo = kt, row_k_hi = min(kt + KEYS - 1, pos);
        const bool row_needs_rel = row_live && row_k_lo <= row_k_hi && (pos - row_k_hi) < EXTENT;
        float r[REL];
        if (row_needs_rel) {
          const size_t prow = ink_prompt_rh(s, a.heads, group, kvh, row);
          TF_UNROLL
          for (uint j = 0; j < REL; ++j) r[j] = float(rel[prow * REL + j]);
        }
        for (uint f = 0; f < 4; ++f) for (uint ce = 0; ce < 4; ++ce) {
          const uint e = 4 * h + ce, col = uint(home.x) + TF_COL(e), kp = kt + 16 * f + col;
          const bool live = row_live && kp <= pos;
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
        ink_tile_get(v0, tile_v, 16 * f, 16 * d, home, keys);
        ink_tile_get(v1, tile_v, 16 * f, 16 * d + 16, home, keys);
        tfp::mma_16x32<false, false>(acc[d], acc[d + 1], p[f], v0, v1);
      }
    }
  }
  for (uint h = 0; h < 2; ++h) {
    const uint row = m + uint(home.y) + 8 * h;
    if (row >= total || b_lo > uint(s.p0) + row / group) continue;
    const size_t slot = ink_prompt_rh(s, a.heads, group, kvh, row) * a.chunks + c;
    if (home.x == 0) part_ml[slot] = float2(top[h], mass[h]);
    for (uint d = 0; d < 8; ++d) for (uint e = 4 * h; e < 4 * h + 4; ++e)
      part_o[slot * D + uint(home.x) + 16 * d + TF_COL(e)] = acc[d][e];
  }
}
