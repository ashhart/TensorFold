// Page skipping over tf_shared_lane_attention_split: a page is left unread only where every output keeps its bits.
struct tf_page_skip_args { uint sealed; float reach; };

// One sealed page of one KV head: upper bounds on a key's distance from the centroid, a key's norm and any |V|.
struct tf_page_envelope { float radius, key_norm, value_max; uint rows; };

// What a page of one row and KV head is: unread, read in the first or second pass, or without a visible key.
#define TF_LEFT 0u
#define TF_FIRST 1u
#define TF_NEAR 2u
#define TF_BLIND 3u
// The split's last pass: every page a refused head still needs.
#define TF_REST 4u
#define TF_BOUND_PAGES 32

// A norm's upper bound from its computed root: at most 41 roundings of 2^-23 sit under the root, which halves them
inline float tf_page_up(float root) { return fma(root, 1.0f + 0x1p-18f, 0x1p-50f); }

// Seals a full page of one KV head: its bf16 mean key, then the bounds measured against that stored row.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_page_skip_seal(
    const device bfloat* K [[buffer(0)]], const device bfloat* V [[buffer(1)]], constant uint& start [[buffer(2)]],
    device bfloat* centroid [[buffer(3)]], device tf_page_envelope* envelope [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint kh = tg.x, page = start + tg.y;
  if (kh >= TF_KVH) return;
  const size_t slot = (size_t)page * TF_KVH + kh, stride = (size_t)TF_KVH * TF_D;
  const size_t from = ((size_t)page * TF_CHUNK * TF_KVH + kh) * TF_D + lane;
  float mean[TF_D / 32], middle[TF_D / 32];
  uint key_bits = 0, value_bits = 0;
  for (uint d = 0; d < TF_D / 32; ++d) mean[d] = 0.0f;
  for (uint key = 0; key < TF_CHUNK; ++key) {
    for (uint d = 0; d < TF_D / 32; ++d) {
      const bfloat k = K[from + key * stride + d * 32], v = V[from + key * stride + d * 32];
      mean[d] = fma(float(k), 0x1p-8f, mean[d]);
      key_bits = max(key_bits, uint(as_type<ushort>(k)) & 0x7fffu);
      value_bits = max(value_bits, uint(as_type<ushort>(v)) & 0x7fffu);
    }
  }
  for (uint d = 0; d < TF_D / 32; ++d) {
    const bfloat c = bfloat(mean[d]);
    centroid[slot * TF_D + lane + d * 32] = c;
    middle[d] = float(c);
  }
  float far = 0.0f, longest = 0.0f;
  for (uint key = 0; key < TF_CHUNK; ++key) {
    float away = 0.0f, size = 0.0f;
    for (uint d = 0; d < TF_D / 32; ++d) {
      const float k = float(K[from + key * stride + d * 32]);
      const float gap = k - middle[d];
      away = fma(gap, gap, away);
      size = fma(k, k, size);
    }
    far = max(far, simd_sum(away));
    longest = max(longest, simd_sum(size));
  }
  key_bits = simd_max(key_bits);
  value_bits = simd_max(value_bits);
  // bits, not floats: max() drops a NaN and a subnormal |V| may compare equal to zero
  const bool bounded = key_bits < 0x7f80u && value_bits < 0x7f80u && far < 0x1p80f && longest < 0x1p80f;
  if (lane != 0) return;
  envelope[slot].radius = tf_page_up(sqrt(far));
  envelope[slot].key_norm = tf_page_up(sqrt(longest));
  envelope[slot].value_max = value_bits == 0 ? 0.0f : max(as_type<float>(value_bits << 16), 0x1p-100f);
  envelope[slot].rows = bounded ? TF_CHUNK : 0;
}

// Each query head's bound on a page's scores, scale * (q.c + |q| radius), above every rounding of both products.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_page_skip_bound(
    const device bfloat* Q [[buffer(0)]], const device bfloat* centroid [[buffer(1)]],
    const device tf_page_envelope* envelope [[buffer(2)]], const device uchar* mask [[buffer(3)]],
    constant tf_context_args& args [[buffer(4)]], constant tf_page_skip_args& skip [[buffer(5)]],
    device float* bound [[buffer(6)]], device uint* mark [[buffer(7)]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint kh = tg.x, row = tg.y, start = tg.z * TF_BOUND_PAGES, pages = (args.keys + TF_CHUNK - 1) / TF_CHUNK;
  if (kh >= TF_KVH || row >= args.rows || start >= pages) return;
  const size_t pair = ((size_t)row * TF_KVH + kh) * pages;
  const float scale = as_type<float>(args.scale_bits);
  const bool scaled = scale > 0.0f && scale < 0x1p20f;
  float q[TF_G][TF_D / 32], norm[TF_G];
  for (uint g = 0; g < TF_G; ++g) {
    const size_t qi = ((size_t)row * TF_QH + kh * TF_G + g) * TF_D;
    float size = 0.0f;
    for (uint d = 0; d < TF_D / 32; ++d) {
      q[g][d] = float(Q[qi + lane + d * 32]);
      size = fma(q[g][d], q[g][d], size);
    }
    norm[g] = tf_page_up(sqrt(simd_sum(size)));
  }
  const uint last = min(pages, start + TF_BOUND_PAGES);
  for (uint page = start; page < last; ++page) {
    const size_t slot = (size_t)page * TF_KVH + kh;
    const bool sealed = page < skip.sealed;
    if (lane == 0 && !sealed) {
      for (uint g = 0; g < TF_G; ++g) bound[(pair + page) * TF_G + g] = INFINITY;
      mark[pair + page] = TF_LEFT;
    }
    if (!sealed) continue;
    uint seen = 0;
    for (uint i = 0; i < TF_CHUNK / 32; ++i)
      seen |= mask[(size_t)row * args.mask_stride + page * TF_CHUNK + lane + i * 32];
    seen = simd_or(seen);
    const bool bounded = scaled && envelope[slot].rows == TF_CHUNK;
    const float radius = envelope[slot].radius, key_norm = envelope[slot].key_norm;
    for (uint g = 0; g < TF_G; ++g) {
      float dot = 0.0f;
      for (uint d = 0; d < TF_D / 32; ++d) dot = fma(q[g][d], float(centroid[slot * TF_D + lane + d * 32]), dot);
      const float spread = norm[g] * fma(key_norm, 0x1p-16f, radius) * (1.0f + 0x1p-20f);
      const float score = (simd_sum(dot) + spread) * scale;
      float most = INFINITY;
      if (bounded && norm[g] < 0x1p40f) most = fma(fabs(score), 0x1p-20f, score) + 0x1p-40f;
      if (seen == 0) most = -INFINITY;
      if (lane == 0) bound[(pair + page) * TF_G + g] = most;
    }
    if (lane == 0) mark[pair + page] = seen == 0 ? TF_BLIND : TF_LEFT;
  }
}

// The pages read first: those without a bound, the first visible one, and each query head's highest bound.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_page_skip_first(
    const device float* bound [[buffer(0)]], constant tf_context_args& args [[buffer(1)]],
    device uint* mark [[buffer(2)]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint kh = tg.x, row = tg.y, pages = (args.keys + TF_CHUNK - 1) / TF_CHUNK;
  if (kh >= TF_KVH || row >= args.rows) return;
  const size_t pair = ((size_t)row * TF_KVH + kh) * pages;
  float best[TF_G];
  for (uint g = 0; g < TF_G; ++g) best[g] = -INFINITY;
  uint opening = pages;
  for (uint page = lane; page < pages; page += 32) {
    if (mark[pair + page] == TF_BLIND) continue;
    opening = min(opening, page);
    for (uint g = 0; g < TF_G; ++g) {
      const float most = bound[(pair + page) * TF_G + g];
      if (most < INFINITY) best[g] = max(best[g], most);
    }
  }
  opening = simd_min(opening);
  for (uint g = 0; g < TF_G; ++g) best[g] = simd_max(best[g]);
  for (uint page = lane; page < pages; page += 32) {
    if (mark[pair + page] == TF_BLIND) continue;
    bool first = page == opening;
    for (uint g = 0; g < TF_G; ++g) {
      const float most = bound[(pair + page) * TF_G + g];
      first = first || !(most < INFINITY) || most == best[g];
    }
    if (first) mark[pair + page] = TF_FIRST;
  }
}

// The pages read second: any whose bound comes within `reach` of the largest score the first pass computed.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_page_skip_near(
    const device float* bound [[buffer(0)]], constant tf_context_args& args [[buffer(1)]],
    constant tf_page_skip_args& skip [[buffer(2)]], const device float* part [[buffer(3)]],
    device uint* mark [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint kh = tg.x, row = tg.y, pages = (args.keys + TF_CHUNK - 1) / TF_CHUNK;
  if (kh >= TF_KVH || row >= args.rows) return;
  const size_t pair = ((size_t)row * TF_KVH + kh) * pages;
  float found[TF_G];
  for (uint g = 0; g < TF_G; ++g) found[g] = -INFINITY;
  for (uint page = lane; page < pages; page += 32) {
    if (mark[pair + page] != TF_FIRST) continue;
    for (uint g = 0; g < TF_G; ++g) found[g] = max(found[g], part[((pair + page) * TF_G + g) * (TF_D + 2) + TF_D]);
  }
  for (uint g = 0; g < TF_G; ++g) found[g] = simd_max(found[g]) - skip.reach;
  for (uint page = lane; page < pages; page += 32) {
    if (mark[pair + page] != TF_LEFT) continue;
    bool close = false;
    for (uint g = 0; g < TF_G; ++g) close = close || !(bound[(pair + page) * TF_G + g] < found[g]);
    if (close) mark[pair + page] = TF_NEAR;
  }
}

// Whether the split reads a page in `pass`; the last pass reads all a KV head has left once a head of it refused.
inline bool tf_page_due(const device uint* mark, const device uint* refused, uint pass, uint row, uint kh,
    uint page, uint pages) {
  const uint now = mark[((size_t)row * TF_KVH + kh) * pages + page];
  if (pass != TF_REST) return now == pass;
  uint any = 0;
  for (uint g = 0; g < TF_G; ++g) any |= refused[(size_t)row * TF_QH + kh * TF_G + g];
  return any != 0 && now != TF_FIRST && now != TF_NEAR;
}

// The dense merge over the pages read, each dense running sum held between two that an unread page pushes apart.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_page_skip_merge(
    const device float* part [[buffer(0)]], constant tf_context_args& args [[buffer(1)]],
    device TF_OUT* O [[buffer(2)]], const device float* bound [[buffer(3)]], const device uint* mark [[buffer(4)]],
    const device tf_page_envelope* envelope [[buffer(5)]], device uint* refused [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint head = tg.x, row = tg.y, chunks = (args.keys + TF_CHUNK - 1) / TF_CHUNK;
  if (head >= TF_QH || row >= args.rows) return;
  const uint kh = head / TF_G, g = head % TF_G;
  const size_t pair = ((size_t)row * TF_KVH + kh) * chunks;
  const device float* first = part + (pair * TF_G + g) * (TF_D + 2);
  const size_t step = (size_t)TF_G * (TF_D + 2);
  float maximum = -INFINITY, beyond = -INFINITY;
  uint unread = 0;
  for (uint c = 0; c < chunks; ++c) {
    const uint now = mark[pair + c];
    if (now == TF_LEFT) {
      beyond = max(beyond, bound[(pair + c) * TF_G + g]);
      ++unread;
    } else if (now != TF_BLIND) {
      maximum = max(maximum, first[c * step + TF_D]);
    }
  }
  float low[TF_D / 32], high[TF_D / 32];
  for (uint d = 0; d < TF_D / 32; ++d) { low[d] = 0.0f; high[d] = 0.0f; }
  float total_low = 0.0f, total_high = 0.0f;
  for (uint c = 0; c < chunks; ++c) {
    const uint now = mark[pair + c];
    if (now == TF_BLIND) continue;
    if (now == TF_LEFT) {
      // 256 keys at the bound's weight, 2^-12 above exp's error and 2^-10 above the page's own roundings
      const float w = fma(exp(bound[(pair + c) * TF_G + g] - maximum), 1.0f + 0x1p-12f, 0x1p-120f);
      const float mass = w * 256.25f, most = envelope[(size_t)c * TF_KVH + kh].value_max;
      total_high = fma(mass, 1.0f, total_high);
      for (uint d = 0; d < TF_D / 32; ++d) {
        low[d] = fma(mass, -most, low[d]);
        high[d] = fma(mass, most, high[d]);
      }
      continue;
    }
    const device float* p = first + c * step;
    if (p[TF_D] == -INFINITY) continue;
    const float w = exp(p[TF_D] - maximum);
    total_low = fma(p[TF_D + 1], w, total_low);
    total_high = fma(p[TF_D + 1], w, total_high);
    for (uint d = 0; d < TF_D / 32; ++d) {
      low[d] = fma(p[lane + d * 32], w, low[d]);
      high[d] = fma(p[lane + d * 32], w, high[d]);
    }
  }
  // the weights are the dense ones only while no unread page can hold a larger score
  bool sure = beyond <= maximum;
  const bool settled = as_type<uint>(total_low) == as_type<uint>(total_high);
  float result[TF_D / 32];
  for (uint d = 0; d < TF_D / 32; ++d) {
    float least = low[d] / (low[d] > 0.0f ? total_high : total_low);
    float most = high[d] / (high[d] > 0.0f ? total_low : total_high);
    if (!settled || as_type<uint>(low[d]) != as_type<uint>(high[d])) {
      least = fma(fabs(least), -0x1p-21f, least);
      most = fma(fabs(most), 0x1p-21f, most);
    }
    // what is unread moves the output by under a quarter of its bf16 step, and across no rounding boundary
    const float size = min(fabs(least), fabs(most));
    const float quarter = as_type<float>(as_type<uint>(size) & 0x7f800000u) * 0x1p-9f;
    sure = sure && isfinite(least) && isfinite(most) && size >= 0x1p-100f && most - least < quarter;
    sure = sure && TF_OUT(least) == TF_OUT(most);
    result[d] = unread == 0 ? (total_low == 0.0f ? 0.0f : low[d] / total_low) : least;
  }
  const bool kept = unread == 0 || simd_all(sure);
  if (lane == 0) refused[(size_t)row * TF_QH + head] = kept ? 0u : 1u;
  if (!kept) return;
  const size_t qi = ((size_t)row * TF_QH + head) * TF_D;
  for (uint d = 0; d < TF_D / 32; ++d) O[qi + lane + d * 32] = TF_OUT(result[d]);
}
