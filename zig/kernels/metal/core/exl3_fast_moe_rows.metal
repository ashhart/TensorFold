// A halves-5 mcg table's routed rows grouped by expert: one decode for a job's 1 to 4 rows, narrow32's bits a row.

// Precondition, kept by the host's mark: every descriptor is halves 5, mcg and full width (reserved == 0).

#define TF_ROWS_MAX_SLOTS 108u

struct TfMoeRowsPlanArgs {
  uint slots, experts, gu_n, dn_n;
};

// One routed pass's jobs: ind[b] = { threadgroups x, y, z, first job } of the jobs of b + 1 rows (indirect args).
struct TfMoeRowsPlan {
  uint ind[4][4];
  TfMoeJob jobs[2u * TF_ROWS_MAX_SLOTS];
};
static_assert(sizeof(TfMoeRowsPlan) == 5248, "TfMoeRowsPlan ABI mismatch");

// 16-column tiles a threadgroup of bucket b takes: two for one and two rows, one for three and four (32 chains).
inline uint tf_rows_tiles(uint b) { return b < 2u ? 2u : 1u; }

// Groups picks below `experts` four a job: plans[0] down, plans[1] gate/up (up: expert + experts, slot + slots).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_fast_moe_rows_plan(
    const device uint* picks [[buffer(0)]],
    device TfMoeRowsPlan* plans [[buffer(1)]],
    constant TfMoeRowsPlanArgs& a [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tex[128];
  threadgroup uchar tbk[128];
  const uint n = min(a.slots, TF_ROWS_MAX_SLOTS);
  const uint ex = tid < n ? picks[tid] : 0xFFFFFFFFu;
  const bool valid = ex < a.experts;
  tex[tid & 127u] = valid ? ex : 0xFFFFFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // the slots of this expert before this one, and the first three after it
  uint before = 0u, after = 0u, n1 = 0u, n2 = 0u, n3 = 0u;
  for (uint j = 0u; j < n; ++j) {
    const bool same = valid && tex[j] == ex;
    if (same && j < tid) ++before;
    if (same && j > tid) {
      if (after == 0u) n1 = j; else if (after == 1u) n2 = j; else if (after == 2u) n3 = j;
      ++after;
    }
  }
  const bool lead = valid && (before & 3u) == 0u;
  const uint count = min(4u, after + 1u);
  const uint b = count - 1u;
  tbk[tid & 127u] = lead ? uchar(b) : uchar(0xFFu);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, mine = 0u;
  for (uint j = 0u; j < n; ++j) {
    const uint bj = tbk[j];
    c0 += uint(bj == 0u); c1 += uint(bj == 1u); c2 += uint(bj == 2u); c3 += uint(bj == 3u);
    mine += uint(bj == b && j < tid);
  }
  const uint cnt[4] = { c0, c1, c2, c3 };
  const uint off[4] = { 0u, c0, c0 + c1, c0 + c1 + c2 };
  if (tid == 0u) {
    for (uint k = 0u; k < 4u; ++k) {
      const uint t16 = 16u * tf_rows_tiles(k), live = uint(cnt[k] > 0u);
      plans[0].ind[k][0] = live * (a.dn_n / t16); plans[0].ind[k][1] = cnt[k];
      plans[0].ind[k][2] = live; plans[0].ind[k][3] = off[k];
      plans[1].ind[k][0] = live * (a.gu_n / t16); plans[1].ind[k][1] = 2u * cnt[k];
      plans[1].ind[k][2] = live; plans[1].ind[k][3] = 2u * off[k];
    }
  }
  if (!lead) return;
  const uint at = off[b] + mine, s = a.slots;
  const uint r1 = count > 1u ? n1 : 0u, r2 = count > 2u ? n2 : 0u, r3 = count > 3u ? n3 : 0u;
  plans[0].jobs[at] = TfMoeJob{ ex, count, { tid, r1, r2, r3 } };
  plans[1].jobs[2u * at] = TfMoeJob{ ex, count, { tid, r1, r2, r3 } };
  plans[1].jobs[2u * at + 1u] = TfMoeJob{ ex + a.experts, count, { tid + s, count > 1u ? r1 + s : 0u,
                                                                   count > 2u ? r2 + s : 0u, count > 3u ? r3 + s : 0u } };
}

template <uint J>
inline float tf_rows_weight(uint c0, uint c1) { return float(tf_fast_mcg(tf_fast_state_h<5, J>(c0, c1))); }

// R rows of one expert over T 16-column tiles: a K block's weights decode once, then each row runs its own chains.
template <uint R, uint T, bool Aligned4>
inline void tf_exl3_fast_rows_loop(const device half* x, const device uchar* base_n, ulong ks, ulong ns, uint k_dim,
                                   const thread uint (&rows)[4], uint b0, uint b1, TfFastWalk walk,
                                   uint lane, uint sg, threadgroup float* red_buf) {
  const device uchar* ptr = base_n + ulong(b0) * ks;
  const device half* xptr[R];
  float a[R][T][8];
  TF_FAST_UNROLL
  for (uint r = 0u; r < R; ++r) {
    xptr[r] = x + ulong(rows[r]) * k_dim + (b0 << 4u) + 2u * (lane & 3u);
    TF_FAST_UNROLL for (uint t = 0u; t < T; ++t) TF_FAST_UNROLL for (uint j = 0u; j < 8u; ++j) a[r][t][j] = 0.0f;
  }
#define TF_ROWS_BLOCK { \
    float w[T][8]; \
    TF_FAST_UNROLL \
    for (uint t = 0u; t < T; ++t) { \
      uint p0 = 0u, p1 = 0u, p2 = 0u, c0, c1; \
      tf_fast_load_words<true, Aligned4>(ptr + ulong(t) * ns, walk, p0, p1, p2); \
      tf_fast_funnel<5>(p0, p1, p2, walk, c0, c1); \
      w[t][0] = tf_rows_weight<0>(c0, c1); w[t][1] = tf_rows_weight<1>(c0, c1); \
      w[t][2] = tf_rows_weight<2>(c0, c1); w[t][3] = tf_rows_weight<3>(c0, c1); \
      w[t][4] = tf_rows_weight<4>(c0, c1); w[t][5] = tf_rows_weight<5>(c0, c1); \
      w[t][6] = tf_rows_weight<6>(c0, c1); w[t][7] = tf_rows_weight<7>(c0, c1); \
    } \
    ptr += ks; \
    TF_FAST_UNROLL \
    for (uint r = 0u; r < R; ++r) { \
      const half2 xa = *(const device half2*)xptr[r]; \
      const half2 xb = *(const device half2*)(xptr[r] + 8u); \
      xptr[r] += 16u; \
      TF_FAST_UNROLL \
      for (uint t = 0u; t < T; ++t) { \
        a[r][t][0] = tf_fast_fma_step(float(xa.x), w[t][0], a[r][t][0]); \
        a[r][t][1] = tf_fast_fma_step(float(xa.y), w[t][1], a[r][t][1]); \
        a[r][t][2] = tf_fast_fma_step(float(xb.x), w[t][2], a[r][t][2]); \
        a[r][t][3] = tf_fast_fma_step(float(xb.y), w[t][3], a[r][t][3]); \
        a[r][t][4] = tf_fast_fma_step(float(xa.x), w[t][4], a[r][t][4]); \
        a[r][t][5] = tf_fast_fma_step(float(xa.y), w[t][5], a[r][t][5]); \
        a[r][t][6] = tf_fast_fma_step(float(xb.x), w[t][6], a[r][t][6]); \
        a[r][t][7] = tf_fast_fma_step(float(xb.y), w[t][7], a[r][t][7]); \
      } \
    } \
  }
  uint bb = b0;
  for (; bb + 3u < b1; bb += 4u) { TF_ROWS_BLOCK TF_ROWS_BLOCK TF_ROWS_BLOCK TF_ROWS_BLOCK }
  for (; bb + 1u < b1; bb += 2u) { TF_ROWS_BLOCK TF_ROWS_BLOCK }
  for (; bb < b1; ++bb) { TF_ROWS_BLOCK }
#undef TF_ROWS_BLOCK
  TF_FAST_UNROLL
  for (uint r = 0u; r < R; ++r) {
    TF_FAST_UNROLL
    for (uint t = 0u; t < T; ++t) {
      float s0 = (a[r][t][0] + a[r][t][1]) + (a[r][t][2] + a[r][t][3]);
      float s1 = (a[r][t][4] + a[r][t][5]) + (a[r][t][6] + a[r][t][7]);
      s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
      s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
      if ((lane & 3u) == 0u) {
        const uint c = ((r * 8u + sg) * T + t) * 16u + (lane >> 2u);
        red_buf[c] = s0;
        red_buf[c + 8u] = s1;
      }
    }
  }
}

// What a routed threadgroup of `desc` at column `nb` walks: its K slice, lane window and first tile.
#define TF_ROWS_WALK \
  const uint width = desc.reserved != 0u ? desc.reserved : a.n; \
  if (nb >= width) return; \
  const uint blocks = a.k >> 4u; \
  const uint b0 = (blocks * sg) / 8u, b1 = (blocks * (sg + 1u)) / 8u; \
  const bool aligned4 = ((ulong(desc.trellis) & 3u) == 0u) && ((desc.tile_k_stride & 3u) == 0u) && \
                        ((desc.tile_n_stride & 3u) == 0u); \
  const TfFastWalk walk = tf_fast_walk_init<5>(lane); \
  const device uchar* base_n = desc.trellis + ulong(nb >> 4u) * desc.tile_n_stride;

// One row over 32 columns through main's loop, then narrow32's K-slice sum.
#define TF_ROWS_ONE32 \
  if (aligned4) tf_exl3_fast_routed_loop32<5, 1u, true>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, \
                                                         row, b0, b1, walk, table, lane, sg, red_buf); \
  else tf_exl3_fast_routed_loop32<5, 1u, false>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, \
                                                 row, b0, b1, walk, table, lane, sg, red_buf); \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  if (sg == 0u && lane < 32u) { \
    float s = 0.0f; \
    const uint wlim = TF_FAST_CTL == 2 ? 7u : 8u; \
    for (uint w = 0u; w < wlim; ++w) s += red_buf[w * 32u + lane]; \
    sums[ulong(row) * a.n + nb + lane] = s; \
  }

// tf_exl3_fast_routed_narrow32 for a table of halves-5 mcg experts alone: no branch on halves or codebook.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_routed_h5mcg32(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device uint* routes [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red_buf[8u * 32u];
  const uint row = tg.y, nb = tg.x * 32u;
  if (row >= a.rows) return;
  const uint expert = routes[row];
  if (expert >= a.experts) return;
  const TfExl3FastExpert desc = descriptors[expert];
  TF_ROWS_WALK
  TF_ROWS_ONE32
}

// The plan's one-row jobs.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_moe_rows_r1(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device TfMoeRowsPlan* plan [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red_buf[8u * 32u];
  const TfMoeJob job = plan->jobs[plan->ind[0][3] + tg.y];
  const TfExl3FastExpert desc = descriptors[job.expert];
  const uint row = job.rows[0], nb = tg.x * 32u;
  TF_ROWS_WALK
  TF_ROWS_ONE32
}

// The plan's jobs of R rows: simdgroup r sums row r's eight K slices in ascending order, as narrow32 does.
#define TF_ROWS_KERNEL(NAME, R, T) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    const device half* x [[buffer(0)]], \
    const device TfExl3FastExpert* descriptors [[buffer(1)]], \
    const device TfMoeRowsPlan* plan [[buffer(2)]], \
    device float* sums [[buffer(3)]], \
    constant TfExl3FastArgs& a [[buffer(4)]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
  threadgroup float red_buf[(R) * 8u * (T) * 16u]; \
  const TfMoeJob job = plan->jobs[plan->ind[(R) - 1u][3] + tg.y]; \
  const TfExl3FastExpert desc = descriptors[job.expert]; \
  const uint nb = tg.x * (T) * 16u; \
  TF_ROWS_WALK \
  const uint jr[4] = { job.rows[0], job.rows[1], job.rows[2], job.rows[3] }; \
  if (aligned4) tf_exl3_fast_rows_loop<R, T, true>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, jr, \
                                                    b0, b1, walk, lane, sg, red_buf); \
  else tf_exl3_fast_rows_loop<R, T, false>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, jr, \
                                            b0, b1, walk, lane, sg, red_buf); \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  if (sg < (R) && lane < (T) * 16u) { \
    float s = 0.0f; \
    const uint wlim = TF_FAST_CTL == 2 ? 7u : 8u; \
    for (uint w = 0u; w < wlim; ++w) s += red_buf[(sg * 8u + w) * (T) * 16u + lane]; \
    sums[ulong(jr[sg]) * a.n + nb + lane] = s; \
  } \
}

TF_ROWS_KERNEL(tf_exl3_fast_moe_rows_r2, 2, 2)
TF_ROWS_KERNEL(tf_exl3_fast_moe_rows_r3, 3, 1)
TF_ROWS_KERNEL(tf_exl3_fast_moe_rows_r4, 4, 1)
#undef TF_ROWS_KERNEL
#undef TF_ROWS_ONE32
#undef TF_ROWS_WALK
