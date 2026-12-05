// Quantized sparse-row lookup kernels for DFlash2: NVFP4/EXL3 target embed and FP8/NVFP4 selector codebooks.

inline float df_q_e2m1(uint code) {
  const uint m = code & 7u;
  const float mag = m == 0u ? 0.0f : m == 1u ? 0.5f : m == 2u ? 1.0f : m == 3u ? 1.5f :
                    m == 4u ? 2.0f : m == 5u ? 3.0f : m == 6u ? 4.0f : 6.0f;
  return (code & 8u) ? -mag : mag;
}

inline float df_q_exl3_val(ushort s, uint cb) {
  const uint su = uint(s);
  if (cb == 2u) {
    const uint x = su * 0x83DCD12Du;
    const uint h = 1024u + (x & 255u) + ((x >> 8u) & 255u) + ((x >> 16u) & 255u) + ((x >> 24u) & 255u);
    return float(half(fma(float(h), float(as_type<half>(ushort(0x1EEEu))), float(as_type<half>(ushort(0xC931u))))));
  }
  const uint x = (cb == 1u) ? (su * 0xCBAC1FEDu) : (su * 89226354u + 64248484u);
  const uint m = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return float(half(float(as_type<half>(ushort(m & 0xFFFFu))) + float(as_type<half>(ushort(m >> 16u)))));
}

inline ushort df_q_exl3_state(const device ushort* tile, uint p, uint halves) {
  const uint ring = 128u * halves;
  const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1u;
  const uint start = (end + ring - 16u) % ring;
  const uint wi = start >> 5u, off = start & 31u;
  const uint next = (wi + 1u == 4u * halves) ? 0u : (wi + 1u);
  const uint w0 = uint(tile[2u * wi]) | (uint(tile[2u * wi + 1u]) << 16u);
  const uint w1 = uint(tile[2u * next]) | (uint(tile[2u * next + 1u]) << 16u);
  const uint sh = off == 0u ? (w0 >> 16u) : (off <= 16u ? ((w0 << off) >> 16u) : (((w0 << off) | (w1 >> (32u - off))) >> 16u));
  return ushort(sh & 0xFFFFu);
}

inline void df_q_hadamard128(thread float v[4], uint lane) {
  for (uint j = 0u; j < 4u; ++j) {
    for (ushort s = 1u; s <= 16u; s <<= 1u) {
      const float o = simd_shuffle_xor(v[j], s);
      v[j] = (lane & s) ? (o - v[j]) : (v[j] + o);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
}

inline float df_cb_load(const device uchar* buf, const device uchar* sc, uint row, uint col, uint rank, uint mode, uint scale_dtype, uint scale_row_div, float global) {
  if (mode == 0u) return float(((const device bfloat*)buf)[(size_t)row * rank + col]);
  if (mode == 1u) {
    const uint kb = (rank + 127u) >> 7u;
    const size_t sidx = (size_t)(row / scale_row_div) * kb + (col >> 7u);
    return df_e4m3(buf[(size_t)row * rank + col]) * df_fp8_scale(sc, sidx, scale_dtype);
  }
  const uint byte = buf[(size_t)row * (rank >> 1u) + (col >> 1u)];
  const uint nib = (col & 1u) ? (byte >> 4u) : (byte & 0xFu);
  const float s = df_e4m3(sc[(size_t)row * (rank >> 4u) + (col >> 4u)]);
  return (df_q_e2m1(nib) * s) * global;
}

struct df_embed_quant_args { uint rows, width; float eps; uint mode, halves, codebook; float global; uint pad; };
struct df_embed_quant_norm_args { uint rows, width; float eps_emb, eps_norm; uint mode, halves, codebook; float global; };

inline void df_embed_quant_row(const device uint* ids, const device uchar* E,
    const device uchar* aux0, const device uchar* aux1, const device bfloat* W,
    uint width, float eps, uint mode, uint halves, uint codebook, float global,
    device float* R, uint row, uint t, uint lane, threadgroup float* part) {
  const uint tok = ids[row], sg = t >> 5u;
  float vals[12];
  float sum = 0.0f;
  if (mode == 0u) {
    const device uchar* codes = E + (size_t)tok * (width >> 1u);
    const device uchar* scales = aux0 + (size_t)tok * (width >> 4u);
    for (uint j = 0u; j < 9u; ++j) {
      const uint d = t + j * 256u;
      if (d >= width) break;
      const uint byte = codes[d >> 1u];
      const uint nib = (d & 1u) ? (byte >> 4u) : (byte & 0xFu);
      const float v = (df_q_e2m1(nib) * df_e4m3(scales[d >> 4u])) * global;
      vals[j] = v;
      sum = fma(v, v, sum);
    }
  } else {
    const device ushort* trellis = (const device ushort*)E;
    const device half* svh = (const device half*)aux0;
    const device half* suh = (const device half*)aux1;
    const uint n_blocks = width >> 7u, tc_total = width >> 4u, tr = tok >> 4u, r = tok & 15u, tw = halves * 8u;
    const float su_tok = float(suh[tok]);
    for (uint bi = 0u; bi < 3u; ++bi) {
      const uint b = sg + bi * 8u;
      if (b >= n_blocks) break;
      float v[4];
      for (uint j = 0u; j < 4u; ++j) {
        const uint d = b * 128u + lane + j * 32u;
        const uint tc = d >> 4u, c = d & 15u;
        const uint l = ((c & 7u) << 2u) | ((r >> 1u) & 3u);
        const uint e = ((c >> 3u) << 2u) | ((r >> 3u) << 1u) | (r & 1u);
        const device ushort* tile = trellis + ((size_t)tr * tc_total + tc) * tw;
        v[j] = df_q_exl3_val(df_q_exl3_state(tile, (l << 3u) | e, halves), codebook);
      }
      df_q_hadamard128(v, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint d = b * 128u + lane + j * 32u;
        const float val = (v[j] * 0.08838834764831845f) * float(svh[d]) * su_tok;
        vals[bi * 4u + j] = val;
        sum = fma(val, val, sum);
      }
    }
  }
  sum = simd_sum(sum);
  if (lane == 0u) part[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(width) + eps);
  if (mode == 0u) {
    for (uint j = 0u; j < 9u; ++j) {
      const uint d = t + j * 256u;
      if (d >= width) break;
      R[(size_t)row * width + d] = float(bfloat(float(W[d]) * (vals[j] * inv)));
    }
  } else {
    const uint n_blocks = width >> 7u;
    for (uint bi = 0u; bi < 3u; ++bi) {
      const uint b = sg + bi * 8u;
      if (b >= n_blocks) break;
      for (uint j = 0u; j < 4u; ++j) {
        const uint d = b * 128u + lane + j * 32u;
        R[(size_t)row * width + d] = float(bfloat(float(W[d]) * (vals[bi * 4u + j] * inv)));
      }
    }
  }
}

// Target normed NVFP4 (mode=0) or row-local EXL3 (mode=1) embedding rows into drafter float residual.
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_embed_quant(const device uint* ids [[buffer(0)]], const device uchar* E [[buffer(1)]],
    const device uchar* aux0 [[buffer(2)]], const device uchar* aux1 [[buffer(3)]],
    const device bfloat* W [[buffer(4)]], constant df_embed_quant_args& a [[buffer(5)]],
    device float* R [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[32];
  df_embed_quant_row(ids, E, aux0, aux1, W, a.width, a.eps, a.mode, a.halves, a.codebook, a.global, R, row, t, lane, part);
}

// Fused quantized target embedding + layer-0 RMSNorm (0-ULP identical to df_embed_quant + df_norm).
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_embed_quant_norm(const device uint* ids [[buffer(0)]], const device uchar* E [[buffer(1)]],
    const device uchar* aux0 [[buffer(2)]], const device uchar* aux1 [[buffer(3)]],
    const device bfloat* W [[buffer(4)]], const device bfloat* W_norm [[buffer(5)]],
    constant df_embed_quant_norm_args& a [[buffer(6)]], device float* R [[buffer(7)]],
    device bfloat* out [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[32];
  df_embed_quant_row(ids, E, aux0, aux1, W, a.width, a.eps_emb, a.mode, a.halves, a.codebook, a.global, R, row, t, lane, part);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  df_norm_row(R + (size_t)row * a.width, W_norm, a.width, a.eps_norm, out + (size_t)row * a.width, t, 256u, part);
}

struct df_walk_quant_slot {
  uint row_base, slots, seq_off, pos0;
  uint seed_lo, seed_hi, top_k, flags;
  float inv_t, top_p, min_log, alpha;
};
struct df_walk_quant_args {
  uint n_blocks, rank, top, vocab, ustride;
  float softcap;
  uint cb_mode, scale_dtype, scale_row_div;
  float pred_global, succ_global;
  uint pad;
};

// Batched greedy and Gumbel-coupled selector walk reading packed FP8 or NVFP4 pred/succ codebooks.
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_walk_quant(const device float* UV [[buffer(0)]], const device uint* UI [[buffer(1)]],
    const device bfloat* H [[buffer(2)]], const device uchar* A [[buffer(3)]],
    const device uchar* AS [[buffer(4)]], const device uchar* B [[buffer(5)]],
    const device uchar* BS [[buffer(6)]], constant df_walk_quant_slot* slots [[buffer(7)]],
    constant df_walk_quant_args& a [[buffer(8)]], device uint* seq_base [[buffer(9)]],
    uint blk [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (blk >= a.n_blocks) return;
  const df_walk_quant_slot sl = slots[blk];
  const device float* uv = UV + (size_t)sl.row_base * a.ustride;
  const device uint* ui = UI + (size_t)sl.row_base * a.ustride;
  const device bfloat* hh = H + (size_t)sl.row_base * a.rank;
  device uint* seq = seq_base + sl.seq_off;
  threadgroup float part[8][32];
  threadgroup uint prev;
  if (t == 0u) prev = min(seq[0], a.vocab - 1u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong seed = (ulong(sl.seed_hi) << 32u) | ulong(sl.seed_lo);
  for (uint e = 0u; e < sl.slots; ++e) {
    const float av = df_cb_load(A, AS, prev, t, a.rank, a.cb_mode, a.scale_dtype, a.scale_row_div, a.pred_global);
    const float ah = float(bfloat(av * float(hh[(size_t)e * a.rank + t])));
    for (uint c = 0u; c < a.top; ++c) {
      const uint cand = min(ui[e * a.ustride + c], a.vocab - 1u);
      const float bv = df_cb_load(B, BS, cand, t, a.rank, a.cb_mode, a.scale_dtype, a.scale_row_div, a.succ_global);
      const float s = simd_sum(ah * bv);
      if (lane == 0u) part[sg][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      if ((sl.flags & 1u) == 0u) {
        float best = -INFINITY;
        uint bi = 0u;
        for (uint c = 0u; c < a.top; ++c) {
          float s = uv[e * a.ustride + c];
          for (uint k = 0u; k < a.rank / 32u; ++k) s += part[k][c];
          if (ui[e * a.ustride + c] < a.vocab && s > best) { best = s; bi = c; }
        }
        prev = min(ui[e * a.ustride + bi], a.vocab - 1u);
        seq[1u + e] = prev;
      } else {
        float sz[32];
        uint st[32];
        uint n = 0u;
        const uint lim = min(a.top, 32u);
        for (uint c = 0u; c < lim; ++c) {
          const uint tok = ui[e * a.ustride + c];
          if (tok >= a.vocab) continue;
          float raw = uv[e * a.ustride + c];
          for (uint k = 0u; k < a.rank / 32u; ++k) raw += part[k][c];
          const float sc = (a.softcap > 0.0f) ? (a.softcap * precise::tanh(raw / a.softcap)) : raw;
          const float z = sc * sl.inv_t;
          if (!isfinite(z)) continue;
          bool dup = false;
          for (uint j = 0u; j < n; ++j) if (st[j] == tok) { dup = true; break; }
          if (dup) continue;
          uint ins = n;
          while (ins > 0u && (z > sz[ins - 1u] || (z == sz[ins - 1u] && tok < st[ins - 1u]))) {
            sz[ins] = sz[ins - 1u]; st[ins] = st[ins - 1u]; --ins;
          }
          sz[ins] = z; st[ins] = tok; ++n;
        }
        if (n == 0u) {
          prev = min(ui[e * a.ustride], a.vocab - 1u);
          seq[1u + e] = prev;
        } else {
          uint keep = n;
          if (sl.top_k > 0u && sl.top_k < keep) keep = sl.top_k;
          const float eff_top_p = (sl.top_p > 0.0f && sl.top_p < 1.0f) ? min(1.0f, sl.top_p + 0.03f) : sl.top_p;
          if (eff_top_p > 0.0f && eff_top_p < 1.0f) {
            float w[32], total = 0.0f;
            for (uint j = 0u; j < keep; ++j) { w[j] = precise::exp(sz[j] - sz[0]); total += w[j]; }
            if (total > 0.0f && isfinite(total)) {
              float cum = 0.0f; uint below = 0u;
              for (uint j = 0u; j < keep; ++j) { cum += w[j] / total; if (cum < eff_top_p) ++below; }
              keep = min(keep, below + 1u);
            }
          }
          if (isfinite(sl.min_log)) {
            const float fl = sz[0] + sl.min_log; uint m = 0u;
            for (uint j = 0u; j < keep; ++j) { if (sz[j] >= fl) ++m; else break; }
            keep = max(1u, m);
          }
          const ulong kb = df_key_base(seed, sl.pos0 + e);
          float best_s = -INFINITY; uint best_tok = st[0];
          for (uint j = 0u; j < keep; ++j) {
            const float u = df_race_uniform(kb, st[j]);
            const float score = sz[j] + sl.alpha * (-precise::log(-precise::log(u)));
            if (j == 0u || score > best_s) { best_s = score; best_tok = st[j]; }
          }
          prev = min(best_tok, a.vocab - 1u);
          seq[1u + e] = prev;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct df_edges_quant_args {
  uint n_blocks, rank, k, vocab, ustride;
  float softcap;
  uint cb_mode, scale_dtype, scale_row_div;
  float pred_global, succ_global;
  uint pad;
};

// Full KxK selector edge probabilities per slot reading packed FP8 or NVFP4 pred/succ codebooks.
[[kernel, max_total_threads_per_threadgroup(32)]]
void df_edges_quant(const device uint* seq_base [[buffer(0)]], const device float* UV [[buffer(1)]],
    const device uint* UI [[buffer(2)]], const device bfloat* H [[buffer(3)]],
    const device uchar* A [[buffer(4)]], const device uchar* AS [[buffer(5)]],
    const device uchar* B [[buffer(6)]], const device uchar* BS [[buffer(7)]],
    constant df_edges_slot* slot_desc [[buffer(8)]], constant df_edges_quant_args& a [[buffer(9)]],
    device float* probs [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint p_idx = tg.x, e = tg.y, blk = tg.z;
  if (blk >= a.n_blocks || p_idx >= a.k) return;
  const df_edges_slot sl = slot_desc[blk];
  if (e >= sl.slots) return;
  const uint prev = (e == 0u) ? ((p_idx == 0u) ? min(seq_base[sl.seq_off], a.vocab - 1u) : a.vocab)
                              : UI[(size_t)(sl.row_base + e - 1u) * a.ustride + p_idx];
  device float* dst = probs + (((size_t)blk * 7u + e) * a.k + p_idx) * a.k;
  if (prev >= a.vocab) {
    if (lane < a.k) dst[lane] = 0.0f;
    return;
  }
  const device float* uv = UV + (size_t)(sl.row_base + e) * a.ustride;
  const device uint* ui = UI + (size_t)(sl.row_base + e) * a.ustride;
  const device bfloat* hh = H + (size_t)(sl.row_base + e) * a.rank;
  float ah[8];
  for (uint j = 0u; j < 8u; ++j) {
    const uint d = lane + j * 32u;
    const float av = df_cb_load(A, AS, prev, d, a.rank, a.cb_mode, a.scale_dtype, a.scale_row_div, a.pred_global);
    ah[j] = float(bfloat(av * float(hh[d])));
  }
  float my_score = -INFINITY;
  for (uint c = 0u; c < a.k; ++c) {
    const uint cand = ui[c];
    const uint cl = min(cand, a.vocab - 1u);
    float acc = 0.0f;
    for (uint j = 0u; j < 8u; ++j) {
      const uint d = lane + j * 32u;
      acc += ah[j] * df_cb_load(B, BS, cl, d, a.rank, a.cb_mode, a.scale_dtype, a.scale_row_div, a.succ_global);
    }
    const float dot_s = simd_sum(acc);
    if (lane == c && cand < a.vocab) {
      const float raw = uv[c] + dot_s;
      my_score = (a.softcap > 0.0f) ? (a.softcap * precise::tanh(raw / a.softcap)) : raw;
    }
  }
  const float peak = simd_max(my_score);
  const float ex = (lane < a.k && isfinite(my_score)) ? precise::exp(my_score - peak) : 0.0f;
  const float mass = simd_sum(ex);
  if (lane < a.k) dst[lane] = (mass > 0.0f) ? (ex / mass) : 0.0f;
}
