// Coalesced multi-row EXL3 routed MoE: gate+up route expander, 0-ULP 16-col row groups, 32-col rows, fallback.

struct TfExl3GateUpRoutesArgs {
  uint rows, picks, experts, reserved;
};

// Expands route picks [rows * picks] into fused gate+up routes [2 * rows * picks] and row source IDs.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3_fast_gateup_routes(
    const device uint* picks [[buffer(0)]],
    device uint* fused_ids [[buffer(1)]],
    device uint* fused_sources [[buffer(2)]],
    constant TfExl3GateUpRoutesArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint slots = a.rows * a.picks;
  for (uint i = tid; i < slots; i += 32u) {
    const uint ex = picks[i];
    const uint row = i / a.picks;
    fused_ids[i] = ex;
    fused_ids[slots + i] = (ex < a.experts) ? (ex + a.experts) : ex;
    fused_sources[i] = row;
    fused_sources[slots + i] = row;
  }
}

struct TfMoeMultiPlan {
  uint ind[5][4];
  uint off[5];
  uint pad[3];
  TfMoeJob jobs[128];
};
static_assert(sizeof(TfMoeMultiPlan) == 3184, "TfMoeMultiPlan ABI mismatch");

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3_fast_moe_multi_plan(
    const device uint* routes [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    device TfMoeMultiPlan* plan [[buffer(2)]],
    constant TfExl3FastArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint ex_arr[128];
  threadgroup uchar cnt_arr[128];
  threadgroup ushort row_arr[128][4];
  threadgroup uchar bkt_arr[128];
  threadgroup ushort open_job[1024];
  threadgroup ushort bcnt[5];
  threadgroup ushort boff[5];
  for (uint k = tid; k < 1024u; k += 32u) open_job[k] = 0xFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint nj = 0u;
    const uint n = min(a.rows, 128u);
    const bool hashed = a.experts <= 1024u;
    for (uint i = 0u; i < n; ++i) {
      const uint ex = routes[i];
      if (ex >= a.experts) continue;
      uint found = 0xFFFFu;
      if (hashed) {
        const uint j = open_job[ex];
        if (j != 0xFFFFu) found = j;
      } else {
        for (uint j = 0u; j < nj; ++j) {
          if (ex_arr[j] == ex && cnt_arr[j] < 4u) {
            found = j;
            break;
          }
        }
      }
      if (found == 0xFFFFu) {
        ex_arr[nj] = ex;
        cnt_arr[nj] = 1u;
        row_arr[nj][0] = ushort(i);
        if (hashed) open_job[ex] = ushort(nj);
        ++nj;
      } else {
        const uint c = cnt_arr[found];
        row_arr[found][c] = ushort(i);
        cnt_arr[found] = uchar(c + 1u);
        if (hashed and c + 1u == 4u) open_job[ex] = 0xFFFFu;
      }
    }
    for (uint b = 0u; b < 5u; ++b) bcnt[b] = 0u;
    for (uint j = 0u; j < nj; ++j) {
      const TfExl3FastExpert d = descriptors[ex_arr[j]];
      const bool fast_ok = (d.codebook == 2u) && ((ulong(d.trellis) & 1u) == 0u) &&
                           ((d.tile_k_stride & 1u) == 0u) && ((d.tile_n_stride & 1u) == 0u);
      const bool r1_32_ok = fast_ok && (cnt_arr[j] == 1u) &&
                            (d.halves == 6u || d.halves == 5u || d.halves == 8u || d.halves == 4u) &&
                            ((a.n & 31u) == 0u) && ((d.reserved == 0u) || ((d.reserved & 31u) == 0u));
      uint b = 4u;
      if (r1_32_ok) b = 0u;
      else if (fast_ok && d.halves == 6u && cnt_arr[j] >= 2u) b = 1u;
      else if (fast_ok && d.halves == 5u && cnt_arr[j] >= 2u) b = 2u;
      else if (fast_ok && d.halves == 8u && cnt_arr[j] >= 2u) b = 3u;
      bkt_arr[j] = uchar(b);
      bcnt[b] += 1u;
    }
    uint acc = 0u;
    for (uint b = 0u; b < 5u; ++b) {
      boff[b] = ushort(acc);
      plan->off[b] = acc;
      const uint gx = (b == 0u) ? (a.n / 32u) : (a.n / 16u);
      const uint c = bcnt[b];
      plan->ind[b][0] = c > 0u ? gx : 0u;
      plan->ind[b][1] = c;
      plan->ind[b][2] = c > 0u ? 1u : 0u;
      plan->ind[b][3] = 0u;
      acc += c;
    }
    uint cur[5] = { boff[0], boff[1], boff[2], boff[3], boff[4] };
    for (uint j = 0u; j < nj; ++j) {
      const uint dst = cur[bkt_arr[j]]++;
      const uint c = cnt_arr[j];
      plan->jobs[dst].expert = ex_arr[j];
      plan->jobs[dst].count = c;
      TF_FAST_UNROLL
      for (uint r = 0u; r < 4u; ++r) plan->jobs[dst].rows[r] = (r < c) ? uint(row_arr[j][r]) : 0u;
    }
  }
}

template <uint H, uint R, uint W, bool Aligned4>
inline void tf_exl3_fast_moe16_exact_multi(const device half* x, const device uchar* base_n,
                                           ulong ks, uint k_dim, const thread uint (&job_rows)[4], uint rc,
                                           uint blocks, TfFastWalk walk, uint lane, uint sg,
                                           threadgroup float* red_buf, device float* sums, uint n_dim, uint nb) {
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  float a[R][8];
  TF_FAST_UNROLL
  for (uint r = 0u; r < R; ++r) {
    TF_FAST_UNROLL
    for (uint j = 0u; j < 8u; ++j) a[r][j] = 0.0f;
  }
  const device uchar* ptr = base_n + ulong(b0) * ks;
#define TF_MULTI_EXACT_BLOCK(BB) { \
  uint p0 = 0u, p1 = 0u, p2 = 0u; \
  tf_fast_load_words<Two, Aligned4>(ptr, walk, p0, p1, p2); \
  ptr += ks; \
  uint c0, c1; \
  tf_fast_funnel<H>(p0, p1, p2, walk, c0, c1); \
  half2 xa[R], xb[R]; \
  TF_FAST_UNROLL \
  for (uint r = 0u; r < R; ++r) { \
    if (r < rc) { \
      const device half* xr = x + ulong(job_rows[r]) * k_dim + ((BB) << 4u) + xoff; \
      xa[r] = *(const device half2*)xr; \
      xb[r] = *(const device half2*)(xr + 8u); \
    } else { \
      xa[r] = half2(0.0h); \
      xb[r] = half2(0.0h); \
    } \
  } \
  tf_fast_accum_scalar8_multi<H, R>(c0, c1, xa, xb, a); }
  uint bb = b0;
  for (; bb + 1u < b1; bb += 2u) {
    TF_MULTI_EXACT_BLOCK(bb)
    TF_MULTI_EXACT_BLOCK(bb + 1u)
  }
  if (bb < b1) {
    TF_MULTI_EXACT_BLOCK(bb)
  }
#undef TF_MULTI_EXACT_BLOCK
  TF_FAST_UNROLL
  for (uint r = 0u; r < R; ++r) {
    if (r >= rc) break;
    float s0 = (a[r][0] + a[r][1]) + (a[r][2] + a[r][3]);
    float s1 = (a[r][4] + a[r][5]) + (a[r][6] + a[r][7]);
    s0 += simd_shuffle_xor(s0, ushort(1));
    s0 += simd_shuffle_xor(s0, ushort(2));
    s1 += simd_shuffle_xor(s1, ushort(1));
    s1 += simd_shuffle_xor(s1, ushort(2));
    if ((lane & 3u) == 0u) {
      const uint c = lane >> 2u;
      red_buf[(r * W + sg) * 16u + c] = s0;
      red_buf[(r * W + sg) * 16u + c + 8u] = s1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rc && lane < 16u) {
    float s = 0.0f;
    const uint wlim = TF_FAST_CTL == 2 ? (W - 1u) : W;
    for (uint w = 0u; w < wlim; ++w) s += red_buf[(sg * W + w) * 16u + lane];
    sums[ulong(job_rows[sg]) * n_dim + nb + lane] = (TF_FAST_CTL == 3) ? float(half(s)) : s;
  }
}

#define TF_MULTI_R32_CASE(H) { \
  const TfFastWalk walk = tf_fast_walk_init<H>(lane); \
  if (aligned4) tf_exl3_fast_routed_loop32<H, 2u, true>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, \
                                                         row, b0, b1, walk, tab, lane, sg, red_buf); \
  else tf_exl3_fast_routed_loop32<H, 2u, false>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, \
                                                 row, b0, b1, walk, tab, lane, sg, red_buf); \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  if (sg == 0u && lane < 32u) { \
    float s = 0.0f; \
    const uint wlim = TF_FAST_CTL == 2 ? 7u : 8u; \
    for (uint w = 0u; w < wlim; ++w) s += red_buf[w * 32u + lane]; \
    sums[ulong(row) * a.n + nb + lane] = s; \
  } \
  return; }

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_moe_multi_r1_32(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device TfMoeMultiPlan* plan [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint W = 8u;
  threadgroup float red_buf[W * 32u];
  const TfMoeJob job = plan->jobs[plan->off[0] + tg.y];
  const uint nb = tg.x * 32u;
  const TfExl3FastExpert desc = descriptors[job.expert];
  const uint width = desc.reserved != 0u ? desc.reserved : a.n;
  if (nb >= width) return;
  const uint row = job.rows[0];
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const bool aligned4 = ((ulong(desc.trellis) & 3u) == 0u) &&
                        ((desc.tile_k_stride & 3u) == 0u) && ((desc.tile_n_stride & 3u) == 0u);
  const device uchar* base_n = desc.trellis + ulong(nb >> 4u) * desc.tile_n_stride;
  const device half* tab = table + 2u * 65536u;
  if (desc.halves == 6u) { TF_MULTI_R32_CASE(6) }
  if (desc.halves == 5u) { TF_MULTI_R32_CASE(5) }
  if (desc.halves == 8u) { TF_MULTI_R32_CASE(8) }
  if (desc.halves == 4u) { TF_MULTI_R32_CASE(4) }
}
#undef TF_MULTI_R32_CASE

#define TF_MULTI_BUCKET_KERNEL(NAME, H, BUCKET) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME(const device half* x [[buffer(0)]], \
                 const device TfExl3FastExpert* descriptors [[buffer(1)]], \
                 const device TfMoeMultiPlan* plan [[buffer(2)]], \
                 device float* sums [[buffer(3)]], \
                 constant TfExl3FastArgs& a [[buffer(4)]], \
                 const device half* table [[buffer(5)]], \
                 uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
  (void)table; \
  constexpr uint W = 8u; \
  threadgroup float red_buf[4u * W * 16u]; \
  const TfMoeJob job = plan->jobs[plan->off[BUCKET] + tg.y]; \
  const uint nb = tg.x * 16u; \
  const TfExl3FastExpert desc = descriptors[job.expert]; \
  const uint width = desc.reserved != 0u ? desc.reserved : a.n; \
  if (nb >= width) return; \
  const uint blocks = a.k >> 4u; \
  const bool aligned4 = ((ulong(desc.trellis) & 3u) == 0u) && \
                        ((desc.tile_k_stride & 3u) == 0u) && ((desc.tile_n_stride & 3u) == 0u); \
  const TfFastWalk walk = tf_fast_walk_init<H>(lane); \
  const device uchar* base_n = desc.trellis + ulong(nb >> 4u) * desc.tile_n_stride; \
  uint jr[4] = { job.rows[0], job.rows[1], job.rows[2], job.rows[3] }; \
  if (job.count == 2u) { \
    if (aligned4) tf_exl3_fast_moe16_exact_multi<H, 2, W, true>(x, base_n, desc.tile_k_stride, a.k, jr, 2u, \
                                                                 blocks, walk, lane, sg, red_buf, sums, a.n, nb); \
    else tf_exl3_fast_moe16_exact_multi<H, 2, W, false>(x, base_n, desc.tile_k_stride, a.k, jr, 2u, \
                                                          blocks, walk, lane, sg, red_buf, sums, a.n, nb); \
  } else { \
    if (aligned4) tf_exl3_fast_moe16_exact_multi<H, 4, W, true>(x, base_n, desc.tile_k_stride, a.k, jr, job.count, \
                                                                 blocks, walk, lane, sg, red_buf, sums, a.n, nb); \
    else tf_exl3_fast_moe16_exact_multi<H, 4, W, false>(x, base_n, desc.tile_k_stride, a.k, jr, job.count, \
                                                          blocks, walk, lane, sg, red_buf, sums, a.n, nb); \
  } \
}

TF_MULTI_BUCKET_KERNEL(tf_exl3_fast_moe_multi_h6_r4, 6, 1)
TF_MULTI_BUCKET_KERNEL(tf_exl3_fast_moe_multi_h5_r4, 5, 2)
TF_MULTI_BUCKET_KERNEL(tf_exl3_fast_moe_multi_h8_r4, 8, 3)

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_moe_multi_other(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device TfMoeMultiPlan* plan [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint W = 8u;
  threadgroup float red_buf[W * 16u];
  const TfMoeJob job = plan->jobs[plan->off[4] + tg.y];
  const uint nb = tg.x * 16u;
  const TfExl3FastExpert desc = descriptors[job.expert];
  const uint width = desc.reserved != 0u ? desc.reserved : a.n;
  if (nb >= width) return;
  const device half* tab = table + ulong(desc.codebook) * 65536u;
  for (uint r = 0u; r < job.count; ++r) {
    tf_exl3_fast_routed_general<W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride,
                                   desc.halves, desc.codebook, tab, sums, a, job.rows[r], nb, lane, sg, red_buf);
    if (r + 1u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
