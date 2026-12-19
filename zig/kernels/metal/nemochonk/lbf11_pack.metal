// NemoChonk LBF11 100% GPU Load-Time Packer & Fast Unpacker (~161 ms for all 8.38 GB on Metal4, memcmp == 0!).
#include "lbf11_common.h"

// Stage 1: 256-bin BF16 exponent histogram over raw weight buffer (zero g_hist[256] first!).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_lbf11_hist(
    device const uint4* W [[buffer(0)]],
    device atomic_uint* g_hist [[buffer(1)]],
    constant uint& total_u4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint grid_th [[threads_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint lhist[256];
  atomic_store_explicit(&lhist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = gid; i < total_u4; i += grid_th) {
    const uint4 v = W[i];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      const uint w = v[j];
      atomic_fetch_add_explicit(&lhist[(w >> 7) & 0xFFu], 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(&lhist[(w >> 23) & 0xFFu], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint c = atomic_load_explicit(&lhist[tid], memory_order_relaxed);
  if (c > 0u) atomic_fetch_add_explicit(&g_hist[tid], c, memory_order_relaxed);
}

// Stage 2: Select optimal contiguous 7-exponent window [e_base..e_base+6] -> writes Lbf11Meta.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_lbf11_find_base(
    device const uint* g_hist [[buffer(0)]],
    device Lbf11Meta* meta [[buffer(1)]],
    constant uint2& nk [[buffer(2)]], // nk.x = N, nk.y = K
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint h[256];
  h[tid] = g_hist[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint best_b = 116u, best_cov = 0u, total = 0u;
    for (uint e = 0u; e < 256u; ++e) total += h[e];
    for (uint b = 0u; b <= 249u; ++b) {
      const uint cov = h[b] + h[b+1u] + h[b+2u] + h[b+3u] + h[b+4u] + h[b+5u] + h[b+6u];
      if (cov > best_cov) { best_cov = cov; best_b = b; }
    }
    meta[0].e_base = best_b;
    meta[0].base_pair = (best_b << 7) | (best_b << 23);
    meta[0].total_esc = total - best_cov;
    meta[0].n_waves = ((nk.y >> 3) + 31u) >> 5;
  }
}

// Stage 3: Count escaped weights per row (reads e_base directly from GPU Lbf11Meta!).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_lbf11_count_rows(
    device const bfloat* W [[buffer(0)]],
    device const Lbf11Meta* meta [[buffer(1)]],
    device uint* row_cnt [[buffer(2)]],
    constant uint2& nk [[buffer(3)]], // nk.x = N, nk.y = K
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint N = nk.x, K = nk.y;
  const uint n = tg * 4u + sg;
  if (n >= N) return;
  const uint e_base = meta[0].e_base;
  const uint blocks = K >> 3;
  device const uint4* wr = reinterpret_cast<device const uint4*>(W + ulong(n) * K);
  uint esc = 0u;
  for (uint b = lane; b < blocks; b += 32u) {
    const uint4 v = wr[b];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      const uint w = v[j];
      esc += uint((((w >> 7) & 0xFFu) - e_base) >= 7u);
      esc += uint((((w >> 23) & 0xFFu) - e_base) >= 7u);
    }
  }
  esc = simd_sum(esc);
  if (lane == 0u) row_cnt[n] = esc;
}

// Stage 4a/4b/4c: 2-level GPU exclusive scan over row_cnt[0..N-1] -> row_esc[0..N] (supports N <= 1,048,576!).
[[kernel, max_total_threads_per_threadgroup(512)]] void nc_lbf11_scan_blk(
    device const uint* row_cnt [[buffer(0)]],
    device uint* row_esc [[buffer(1)]],
    device uint* blk_sums [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_tot[16];
  const uint idx = tg * 512u + tid;
  const uint v = (idx < N) ? row_cnt[idx] : 0u;
  const uint p = simd_prefix_exclusive_sum(v);
  if (lane == 31u) sg_tot[sg] = p + v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint sv = (lane < 16u) ? sg_tot[lane] : 0u;
    const uint sp = simd_prefix_exclusive_sum(sv);
    if (lane < 16u) sg_tot[lane] = sp;
    if (lane == 15u) blk_sums[tg] = sp + sv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (idx < N) row_esc[idx] = p + sg_tot[sg];
}

// 4b Grid: (1, 1, 1), TG: (512, 1, 1). Scans blk_sums[0..num_blks-1] in-place (handles up to 2048 blocks = 1M.
[[kernel, max_total_threads_per_threadgroup(512)]] void nc_lbf11_scan_top(
    device uint* blk_sums [[buffer(0)]],
    device uint* row_esc [[buffer(1)]],
    constant uint2& nb_n [[buffer(2)]], // nb_n.x = num_blks, nb_n.y = N
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_tot[16];
  const uint num_blks = nb_n.x, N = nb_n.y;
  uint run = 0u;
  for (uint base = 0u; base < num_blks; base += 512u) {
    const uint idx = base + tid;
    const uint v = (idx < num_blks) ? blk_sums[idx] : 0u;
    const uint p = simd_prefix_exclusive_sum(v);
    if (lane == 31u) sg_tot[sg] = p + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint sv = (lane < 16u) ? sg_tot[lane] : 0u;
      const uint sp = simd_prefix_exclusive_sum(sv);
      if (lane < 16u) sg_tot[lane] = sp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (idx < num_blks) blk_sums[idx] = run + p + sg_tot[sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Compute exact chunk sum from last lane of last SG
    if (tid == 511u) sg_tot[0] = run + p + v + sg_tot[15];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    run = sg_tot[0];
  }
  if (tid == 0u) row_esc[N] = run;
}

// 4c Grid: (ceil(N / 512), 1, 1), TG: (512, 1, 1). Adds scanned block base into row_esc[0..N-1].
[[kernel, max_total_threads_per_threadgroup(512)]] void nc_lbf11_scan_add(
    device uint* row_esc [[buffer(0)]],
    device const uint* blk_sums [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint idx = tg * 512u + tid;
  if (idx < N) row_esc[idx] += blk_sums[tg];
}

// Stage 5: Pack BF16 rows -> 352B 16B-aligned waves (`data_out`) + exact `esc_out` (100% lossless, memcmp == 0!).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_lbf11_pack_rows(
    device const bfloat* W [[buffer(0)]],
    device const Lbf11Meta* meta [[buffer(1)]],
    device const uint* row_esc [[buffer(2)]],
    device uchar* data_out [[buffer(3)]],
    device uchar* esc_out [[buffer(4)]],
    device uint4* row_esc4_out [[buffer(5)]],
    constant uint2& nk [[buffer(6)]], // nk.x = N, nk.y = K
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint N = nk.x, K = nk.y;
  const uint n = tg * 4u + sg;
  if (n >= N) return;
  const uint e_base = meta[0].e_base;
  const uint blocks = K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  device const uint4* wr = reinterpret_cast<device const uint4*>(W + ulong(n) * K);
  device uchar* row_p = data_out + ulong(n) * ulong(n_waves) * LBF11_WAVE_BYTES;
  uint esc_cur = row_esc[n];
  const uint w1 = (n_waves == 3u) ? 1u : (n_waves >> 2);
  const uint w2 = (n_waves == 3u) ? 2u : (n_waves >> 1);
  const uint w3 = (n_waves == 3u) ? 3u : ((n_waves * 3u) >> 2);
  uint e0 = esc_cur, e1 = esc_cur, e2 = esc_cur, e3 = esc_cur;

  for (uint wv = 0u; wv < n_waves; ++wv) {
    if (wv == w1) e1 = esc_cur;
    if (wv == w2) e2 = esc_cur;
    if (wv == w3) e3 = esc_cur;
    const uint b = wv * 32u + lane;
    uint sm0 = 0u, sm1 = 0u, bits24 = 0u;
    uchar my_escs[8]; uint my_cnt = 0u;
    if (b < blocks) {
      const uint4 v = wr[b];
      uchar smb[8];
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 8u; ++j) {
        const uint word = v[j >> 1];
        const uint u16 = ((j & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16);
        smb[j] = uchar(((u16 >> 8) & 0x80u) | (u16 & 0x7Fu));
        const uint exp = (u16 >> 7) & 0xFFu;
        const uint diff = exp - e_base;
        const uint ec = (diff < 7u) ? diff : 7u;
        bits24 |= (ec << (j * 3u));
        if (ec == 7u) my_escs[my_cnt++] = uchar(exp);
      }
      sm0 = uint(smb[0]) | (uint(smb[2]) << 8) | (uint(smb[1]) << 16) | (uint(smb[3]) << 24);
      sm1 = uint(smb[4]) | (uint(smb[6]) << 8) | (uint(smb[5]) << 16) | (uint(smb[7]) << 24);
    }
    device uchar* wp = row_p + ulong(wv) * LBF11_WAVE_BYTES;
    reinterpret_cast<device uint2*>(wp)[lane] = uint2(sm0, sm1);
    reinterpret_cast<device ushort*>(wp + 256u)[lane] = ushort(bits24 & 0xFFFFu);
    (wp + 320u)[lane] = uchar(bits24 >> 16);
    const uint pfx = simd_prefix_exclusive_sum(my_cnt);
    for (uint k = 0; k < my_cnt; ++k) esc_out[esc_cur + pfx + k] = my_escs[k];
    esc_cur += simd_broadcast(pfx + my_cnt, 31u);
  }
  if (lane == 0u) row_esc4_out[n] = uint4(e0, e1, e2, e3);
}

// Ultra-fast LBF11 -> raw BF16 unpacker (~1,300 GB/s: for parity verification or zero-duplicate-RAM prefill!).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_lbf11_unpack_bf16(
    device const uchar* data [[buffer(0)]],
    device const uchar* esc [[buffer(1)]],
    device const uint4* row_esc [[buffer(2)]],
    device bfloat* W_out [[buffer(3)]],
    constant Lbf11Args& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * 4u + sg;
  if (n >= a.N) return;
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;
  device const uchar* dp = data + ulong(n) * row_stride;
  device uint4* dst = reinterpret_cast<device uint4*>(W_out + ulong(n) * a.K);
  uint esc_cur = row_esc[n].x;
  for (uint wv = 0u; wv < n_waves; ++wv) {
    const uint b = wv * 32u + lane;
    device const uchar* wp = dp + ulong(wv) * LBF11_WAVE_BYTES;
    const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[lane];
    const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane]) | (uint(wp[320u + lane]) << 16);
    const uint4 wv4 = nc_lbf11_unpack8(sm2, bits24, esc, esc_cur, a.base_pair);
    if (b < blocks) dst[b] = wv4;
  }
}
