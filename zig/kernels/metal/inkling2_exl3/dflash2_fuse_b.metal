// Exact df_merge_vec_batch + left-to-right 64-element Q4 group sums into XS for o_proj.
[[kernel, max_total_threads_per_threadgroup(32)]]
void df_merge_vec_batch_xsum(
    const device float* PM [[buffer(0)]], const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]], constant df_mvec_batch_xsum_args& a [[buffer(3)]],
    constant df_blk_desc_f* descs [[buffer(4)]], device bfloat* O [[buffer(5)]],
    device float* XS [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y, s = tg.z;
  if (s >= a.n_blocks) return;
  const df_blk_desc_f desc = descs[s];
  const uint nblocks = desc.blocks;
  const size_t at = ((size_t)s * a.heads + head) * a.rows + row;
  const device float* ms = PM + at * a.max_blocks;
  const device float* ls = PL + at * a.max_blocks;
  float top = -INFINITY;
  for (uint b = lane; b < nblocks; b += 32u) top = max(top, ms[b]);
  top = simd_max(top);
  float total = 0.0f;
  float4 acc = 0.0f;
  for (uint b = 0u; b < nblocks; ++b) {
    if (ls[b] <= 0.0f) continue;
    const float f = fast::exp(ms[b] - top);
    total += ls[b] * f;
    acc += f * *(const device float4*)(PO + (at * a.max_blocks + b) * 128u + 4u * lane);
  }
  acc /= total;
  const bfloat4 bv = bfloat4(acc);
  const uint out_row = desc.row_base + row;
  *(device bfloat4*)(O + ((size_t)out_row * a.heads + head) * 128u + 4u * lane) = bv;
  threadgroup bfloat4 tg_o[32];
  tg_o[lane] = bv;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u || lane == 16u) {
    float sm = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
      const bfloat4 v = tg_o[lane + i];
      sm += float(v.x);
      sm += float(v.y);
      sm += float(v.z);
      sm += float(v.w);
    }
    XS[(size_t)(head * 2u + (lane >> 4)) * a.xs_stride + out_row] = sm;
  }
}

// Parallel batched selector greedy walk across all active blocks in one launch (bit-exact to df_walk).
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_walk_batch(
    const device float* UV [[buffer(0)]], const device uint* UI [[buffer(1)]],
    const device bfloat* H [[buffer(2)]], const device bfloat* A [[buffer(3)]],
    const device bfloat* B [[buffer(4)]], constant df_walk_slot* slots [[buffer(5)]],
    constant df_walk_batch_args& a [[buffer(6)]], device uint* seq_base [[buffer(7)]],
    uint blk [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (blk >= a.n_blocks) return;
  const df_walk_slot sl = slots[blk];
  device uint* seq = seq_base + sl.seq_off;
  const device float* uv = UV + (size_t)sl.row_base * a.ustride;
  const device uint* ui = UI + (size_t)sl.row_base * a.ustride;
  const device bfloat* hh = H + (size_t)sl.row_base * a.rank;
  threadgroup float part[8][32];
  threadgroup uint prev;
  if (t == 0u) prev = min(seq[0], a.vocab - 1u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = 0u; e < sl.slots; ++e) {
    const float ah = float(bfloat(float(A[(size_t)prev * a.rank + t]) * float(hh[(size_t)e * a.rank + t])));
    for (uint c = 0u; c < a.top; ++c) {
      const uint cand = ui[e * a.ustride + c];
      const float s = simd_sum(ah * float(B[(size_t)min(cand, a.vocab - 1u) * a.rank + t]));
      if (lane == 0u) part[sg][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float best = -INFINITY;
      uint bi = 0u;
      for (uint c = 0u; c < a.top; ++c) {
        float s = uv[e * a.ustride + c];
        for (uint k = 0u; k < a.rank / 32u; ++k) s += part[k][c];
        if (ui[e * a.ustride + c] < a.vocab && s > best) { best = s; bi = c; }
      }
      prev = min(ui[e * a.ustride + bi], a.vocab - 1u);
      seq[1u + e] = prev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline ulong df_f_sm64(ulong x) {
  x ^= x >> 30u;
  x *= 0xbf58476d1ce4e5b9UL;
  x ^= x >> 27u;
  x *= 0x94d049bb133111ebUL;
  return x ^ (x >> 31u);
}

inline ulong df_f_key_base(ulong seed, uint pos) {
  const ulong a = df_f_sm64(seed + 0x9e3779b97f4a7c15UL);
  return df_f_sm64(a ^ (ulong(pos) * 0xd1b54a32d192ed03UL));
}

inline float df_f_race_uniform(ulong kb, uint id) {
  const ulong x = df_f_sm64(kb ^ ulong(id));
  const float u = (float(uint(x >> 40u)) + 0.5f) * (1.0f / 16777216.0f);
  return min(u, as_type<float>(0x3f7fffffu));
}

// Parallel batched keyed Gumbel-coupled walk across mixed greedy/sampled blocks in one launch.
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_walk_batch_sample(
    const device float* UV [[buffer(0)]], const device uint* UI [[buffer(1)]],
    const device bfloat* H [[buffer(2)]], const device bfloat* A [[buffer(3)]],
    const device bfloat* B [[buffer(4)]], constant df_walk_sample_slot* slots [[buffer(5)]],
    constant df_walk_batch_sample_args& a [[buffer(6)]], device uint* seq_base [[buffer(7)]],
    uint blk [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (blk >= a.n_blocks) return;
  const df_walk_sample_slot sl = slots[blk];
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
    const float ah = float(bfloat(float(A[(size_t)prev * a.rank + t]) * float(hh[(size_t)e * a.rank + t])));
    for (uint c = 0u; c < a.top; ++c) {
      const uint cand = ui[e * a.ustride + c];
      const float s = simd_sum(ah * float(B[(size_t)min(cand, a.vocab - 1u) * a.rank + t]));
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
          for (uint j = 0u; j < n; ++j) {
            if (st[j] == tok) { dup = true; break; }
          }
          if (dup) continue;
          uint ins = n;
          while (ins > 0u && (z > sz[ins - 1u] || (z == sz[ins - 1u] && tok < st[ins - 1u]))) {
            sz[ins] = sz[ins - 1u];
            st[ins] = st[ins - 1u];
            --ins;
          }
          sz[ins] = z;
          st[ins] = tok;
          ++n;
        }
        if (n == 0u) {
          prev = min(ui[e * a.ustride], a.vocab - 1u);
          seq[1u + e] = prev;
        } else {
          uint keep = n;
          if (sl.top_k > 0u && sl.top_k < keep) keep = sl.top_k;
          const float eff_top_p = (sl.top_p > 0.0f && sl.top_p < 1.0f) ? min(1.0f, sl.top_p + 0.03f) : sl.top_p;
          if (eff_top_p > 0.0f && eff_top_p < 1.0f) {
            float w[32];
            float total = 0.0f;
            for (uint j = 0u; j < keep; ++j) {
              w[j] = precise::exp(sz[j] - sz[0]);
              total += w[j];
            }
            if (total > 0.0f && isfinite(total)) {
              float cum = 0.0f;
              uint below = 0u;
              for (uint j = 0u; j < keep; ++j) {
                cum += w[j] / total;
                if (cum < eff_top_p) ++below;
              }
              keep = min(keep, below + 1u);
            }
          }
          if (isfinite(sl.min_log)) {
            const float fl = sz[0] + sl.min_log;
            uint m = 0u;
            for (uint j = 0u; j < keep; ++j) {
              if (sz[j] >= fl) ++m; else break;
            }
            keep = max(1u, m);
          }
          const ulong kb = df_f_key_base(seed, sl.pos0 + e);
          float best_s = -INFINITY;
          uint best_tok = st[0];
          for (uint j = 0u; j < keep; ++j) {
            const float u = df_f_race_uniform(kb, st[j]);
            const float g = -precise::log(-precise::log(u));
            const float score = sz[j] + sl.alpha * g;
            if (j == 0u || score > best_s) {
              best_s = score;
              best_tok = st[j];
            }
          }
          prev = min(best_tok, a.vocab - 1u);
          seq[1u + e] = prev;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Gathers multi-stream absorb taps into contiguous BF16 rows and emits left-to-right Q4 group sums for fc.
[[kernel, max_total_threads_per_threadgroup(64)]]
void df_gather_taps_xsum(
    constant df_absorb_seg* segs [[buffer(0)]], constant df_gather_xsum_args& a [[buffer(1)]],
    device bfloat* dst [[buffer(2)]], device float* XS [[buffer(3)]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint g64 = tg.x, r = tg.y;
  const uint ch = g64 * 64u + t;
  if (r >= a.rows || ch >= a.width) return;
  uint si = 0u;
  while (si + 1u < a.n_segs && r >= segs[si].row0 + segs[si].rows) ++si;
  const df_absorb_seg seg = segs[si];
  const uint local = r - seg.row0;
  const device bfloat* src = (const device bfloat*)seg.src_ptr;
  const bfloat v = src[(size_t)local * a.width + ch];
  dst[(size_t)r * a.width + ch] = v;
  threadgroup bfloat tg_v[64];
  tg_v[t] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float acc = 0.0f;
    for (uint i = 0u; i < 64u; ++i) acc += float(tg_v[i]);
    XS[(size_t)g64 * a.xs_stride + r] = acc;
  }
}

// Exact df_norm16 + left-to-right 64-element Q4 group sums into XS for ctx_kv.
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_norm16_xsum(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    constant df_norm16_xsum_args& a [[buffer(2)]], device bfloat* out [[buffer(3)]],
    device float* XS [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[32];
  threadgroup bfloat tg_out[2304];
  const device bfloat* x = X + (size_t)row * a.width;
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += n) sum = fma(float(x[i]), float(x[i]), sum);
  sum = simd_sum(sum);
  if (t % 32 == 0) part[t / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < n / 32; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  device bfloat* dst = out + (size_t)row * a.width;
  for (uint i = t; i < a.width; i += n) {
    const bfloat ov = bfloat(float(W[i]) * float(bfloat(float(x[i]) * inv)));
    dst[i] = ov;
    tg_out[i] = ov;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint kg = a.width / 64u;
  if (t < kg) {
    float acc = 0.0f;
    const uint b0 = t * 64u;
    for (uint i = 0u; i < 64u; ++i) acc += float(tg_out[b0 + i]);
    XS[(size_t)t * a.xs_stride + row] = acc;
  }
}

// Batched context KV RMSNorm + RoPE + ring scatter across all absorb rows and all drafter layers in one launch.
[[kernel, max_total_threads_per_threadgroup(32)]]
void df_prep_ctx_batch(
    const device bfloat* X [[buffer(0)]], constant ulong* knorm_ptrs [[buffer(1)]],
    constant ulong* kv_ptrs [[buffer(2)]], constant df_ctx_row* row_desc [[buffer(3)]],
    constant df_prep_ctx_batch_args& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y, layer = tg.z;
  if (head >= a.kv_heads || row >= a.rows || layer >= a.layers) return;
  const df_ctx_row rd = row_desc[row];
  const uint kvw = a.kv_heads * 128u;
  const uint k_off = layer * 2u * kvw;
  const uint v_off = k_off + kvw;
  const device bfloat* src = X + (size_t)row * a.stride + k_off + (size_t)head * 128u;
  const device bfloat* kw = (const device bfloat*)knorm_ptrs[layer];
  const size_t ptr_idx = ((size_t)rd.seg_idx * a.layers + layer) * 2u;
  device bfloat* K = (device bfloat*)kv_ptrs[ptr_idx];
  device bfloat* V = (device bfloat*)kv_ptrs[ptr_idx + 1u];
  const size_t slot = rd.pos % a.ring;
  device bfloat* y = K + (slot * a.kv_heads + head) * 128u;
  float v[4];
  float sum = 0.0f;
  for (uint j = 0u; j < 4u; ++j) {
    v[j] = float(src[lane + 32u * j]);
    sum = fma(v[j], v[j], sum);
  }
  const float inv = precise::rsqrt(simd_sum(sum) / 128.0f + a.eps);
  threadgroup float nrm[128];
  for (uint j = 0u; j < 4u; ++j) nrm[lane + 32u * j] = float(bfloat(float(kw[lane + 32u * j]) * float(bfloat(v[j] * inv))));
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    const uint i = d % 64u;
    const float angle = float(rd.pos) * (1.0f / precise::pow(a.theta, float(2u * i) / 128.0f));
    const float c = float(bfloat(precise::cos(angle))), si = float(bfloat(precise::sin(angle)));
    const float rot = d < 64u ? -nrm[d + 64u] : nrm[d - 64u];
    y[d] = bfloat(float(bfloat(nrm[d] * c)) + float(bfloat(rot * si)));
  }
  const device bfloat* vs = X + (size_t)row * a.stride + v_off + (size_t)head * 128u;
  device bfloat* vd = V + (slot * a.kv_heads + head) * 128u;
  for (uint j = 0u; j < 4u; ++j) vd[lane + 32u * j] = vs[lane + 32u * j];
}
