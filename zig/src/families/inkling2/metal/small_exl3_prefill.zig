//! Sorted-IO 2D double-buffered BK=64 NAX EXL3 prefill kernels for Inkling 2 Small (H=4608, I=2304, E=384).

pub const exl3_prefill_suffix =
    \\
    \\struct Ink2SmallSortArgs { uint pairs, experts, w13_tiles, w2_tiles, sw_tiles, band_rows; };
    \\struct Ink2SmallWorkItem { uint expert, row_off, count, pad; };
    \\
    \\// Meta u32 layout for sorted prefill (meta_words = 4096):
    \\// 0..3 w13 ind, 4..7 w2 ind, 8..11 swiglu ind, 12..15 rot_in ind, 16..399 exp_off[384], 512.. work[].
    \\constant constexpr uint INK2S_WORK_WORD = 512u;
    \\constant constexpr uint INK2S_MAX_WORK = 1024u;
    \\
    \\// Histogram + prefix-sum + band-96 work list + sorted_pair/inv_pos scatter (1 TG x 256 thr).
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_exl3_group_sorted(
    \\    const device uint* ids [[buffer(0)]], device uint* counts [[buffer(1)]],
    \\    device uint* sorted_pair [[buffer(2)]], device uint* inv_pos [[buffer(3)]],
    \\    device uint* meta [[buffer(4)]], constant Ink2SmallSortArgs& a [[buffer(5)]],
    \\    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\  threadgroup atomic_uint tg_cnt[384], tg_cur[384];
    \\  threadgroup uint sg_sum[8], sg_wrk[8];
    \\  if (a.experts > 384u) return;
    \\  for (uint e = t; e < a.experts; e += 256u) atomic_store_explicit(&tg_cnt[e], 0u, memory_order_relaxed);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint p = t; p < a.pairs; p += 256u) {
    \\    const uint e = ids[p];
    \\    if (e < a.experts) atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const uint e0 = t, e1 = t + 256u;
    \\  const uint c0 = (e0 < a.experts) ? atomic_load_explicit(&tg_cnt[e0], memory_order_relaxed) : 0u;
    \\  const uint c1 = (e1 < a.experts) ? atomic_load_explicit(&tg_cnt[e1], memory_order_relaxed) : 0u;
    \\  if (e0 < a.experts) counts[e0] = c0;
    \\  if (e1 < a.experts) counts[e1] = c1;
    \\  const uint nb0 = (c0 != 0u) ? ((c0 + a.band_rows - 1u) / a.band_rows) : 0u;
    \\  const uint nb1 = (c1 != 0u) ? ((c1 + a.band_rows - 1u) / a.band_rows) : 0u;
    \\  const uint pc = simd_prefix_exclusive_sum(c0 + c1);
    \\  const uint pw = simd_prefix_exclusive_sum(nb0 + nb1);
    \\  if (lane == 31u) { sg_sum[sg] = pc + c0 + c1; sg_wrk[sg] = pw + nb0 + nb1; }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (sg == 0u && lane < 8u) {
    \\    const uint tc = sg_sum[lane], tw = sg_wrk[lane];
    \\    sg_sum[lane] = simd_prefix_exclusive_sum(tc);
    \\    const uint pw_sg = simd_prefix_exclusive_sum(tw);
    \\    sg_wrk[lane] = pw_sg;
    \\    if (lane == 7u) {
    \\      const uint nwork = min(pw_sg + tw, INK2S_MAX_WORK);
    \\      meta[0] = a.w13_tiles; meta[1] = nwork; meta[2] = 1u; meta[3] = 0u;
    \\      meta[4] = a.w2_tiles;  meta[5] = nwork; meta[6] = 1u; meta[7] = 0u;
    \\      meta[8] = a.sw_tiles;  meta[9] = nwork; meta[10] = 1u; meta[11] = 0u;
    \\      meta[12] = a.w2_tiles; meta[13] = nwork; meta[14] = 1u; meta[15] = 0u;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  device Ink2SmallWorkItem* work = reinterpret_cast<device Ink2SmallWorkItem*>(meta + INK2S_WORK_WORD);
    \\  const uint off0 = sg_sum[sg] + pc, w0 = sg_wrk[sg] + pw;
    \\  if (e0 < a.experts) {
    \\    atomic_store_explicit(&tg_cur[e0], off0, memory_order_relaxed);
    \\    meta[16u + e0] = off0;
    \\    for (uint b = 0u; b < nb0; ++b) {
    \\      const uint pos = w0 + b;
    \\      if (pos < INK2S_MAX_WORK) {
    \\        const uint r0 = b * a.band_rows;
    \\        work[pos] = { e0, off0 + r0, min(a.band_rows, c0 - r0), 0u };
    \\      }
    \\    }
    \\  }
    \\  if (e1 < a.experts) {
    \\    const uint off1 = off0 + c0, w1 = w0 + nb0;
    \\    atomic_store_explicit(&tg_cur[e1], off1, memory_order_relaxed);
    \\    meta[16u + e1] = off1;
    \\    for (uint b = 0u; b < nb1; ++b) {
    \\      const uint pos = w1 + b;
    \\      if (pos < INK2S_MAX_WORK) {
    \\        const uint r0 = b * a.band_rows;
    \\        work[pos] = { e1, off1 + r0, min(a.band_rows, c1 - r0), 0u };
    \\      }
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint p = t; p < a.pairs; p += 256u) {
    \\    const uint e = ids[p];
    \\    if (e < a.experts) {
    \\      const uint slot = atomic_fetch_add_explicit(&tg_cur[e], 1u, memory_order_relaxed);
    \\      sorted_pair[slot] = p;
    \\      inv_pos[p] = slot;
    \\    }
    \\  }
    \\}
    \\
    \\// Band-hoisted coalesced vec4 rotate_in directly into expert-sorted half buffer (grid: H/128 x nwork, 256 thr).
    \\struct Ink2SmallRotInArgs { uint hidden, topk; };
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_exl3_rot_in_sorted(
    \\    const device bfloat* x [[buffer(0)]], const device TfExl3Expert* desc [[buffer(1)]],
    \\    const device uint* sorted_pair [[buffer(2)]], const device Ink2SmallWorkItem* work [[buffer(3)]],
    \\    device half* dst [[buffer(4)]], constant Ink2SmallRotInArgs& a [[buffer(5)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    \\    uint2 tg [[threadgroup_position_in_grid]]) {
    \\  const Ink2SmallWorkItem it = work[tg.y];
    \\  const device TfExl3Expert* d = desc + it.expert;
    \\  const uint col0 = tg.x * 128u + 4u * lane;
    \\  float4 su_v;
    \\  TF_UNROLL for (uint j = 0u; j < 4u; ++j) su_v[j] = tf_exl3_scale(d->su, col0 + j, d->su_signs);
    \\  for (uint r = sg; r < it.count; r += 8u) {
    \\    const uint sidx = it.row_off + r;
    \\    const uint tok = sorted_pair[sidx] / a.topk;
    \\    const bfloat4 xv = *(const device bfloat4*)(x + ulong(tok) * a.hidden + col0);
    \\    float4 v = float4(xv) * su_v;
    \\    v = exl3_vec4_hadamard4(v, lane);
    \\    *(device half4*)(dst + ulong(sidx) * a.hidden + col0) = half4(
    \\        v.x * 0.08838834764831845f, v.y * 0.08838834764831845f,
    \\        v.z * 0.08838834764831845f, v.w * 0.08838834764831845f);
    \\  }
    \\}
    \\
    \\#define SMALL_PF_EMIT_SH(IDX, VAL) sh_w_dst[(IDX) >> 1][lane] = (VAL)
    \\#define SMALL_PF_DEC4(T0, T1) do { \
    \\  const ulong p = ((ulong((T0)[s]) << 32) | ulong((T0)[s1])) << sl; \
    \\  const ulong q = ((ulong((T1)[s]) << 32) | ulong((T1)[s1])) << sl; \
    \\  SMALL_PF_EMIT_SH(0,  small_mul1_h2(uint(ushort(p >> 30u)), uint(ushort(p >> 28u)))); \
    \\  SMALL_PF_EMIT_SH(2,  small_mul1_h2(uint(ushort(p >> 14u)), uint(ushort(p >> 12u)))); \
    \\  SMALL_PF_EMIT_SH(4,  small_mul1_h2(uint(ushort(p >> 22u)), uint(ushort(p >> 20u)))); \
    \\  SMALL_PF_EMIT_SH(6,  small_mul1_h2(uint(ushort(p >> 6u)),  uint(ushort(p >> 4u)))); \
    \\  SMALL_PF_EMIT_SH(8,  small_mul1_h2(uint(ushort(q >> 30u)), uint(ushort(q >> 28u)))); \
    \\  SMALL_PF_EMIT_SH(10, small_mul1_h2(uint(ushort(q >> 14u)), uint(ushort(q >> 12u)))); \
    \\  SMALL_PF_EMIT_SH(12, small_mul1_h2(uint(ushort(q >> 22u)), uint(ushort(q >> 20u)))); \
    \\  SMALL_PF_EMIT_SH(14, small_mul1_h2(uint(ushort(q >> 6u)),  uint(ushort(q >> 4u)))); \
    \\} while (0)
    \\#define SMALL_PF_DEC6(T0, T1) do { \
    \\  const ulong p6 = (((ulong((T0)[s]) << 32) | ulong((T0)[s1])) << sl) | ((ulong((T0)[s2]) << sl) >> 32); \
    \\  const ulong q6 = (((ulong((T1)[s]) << 32) | ulong((T1)[s1])) << sl) | ((ulong((T1)[s2]) << sl) >> 32); \
    \\  SMALL_PF_EMIT_SH(0,  small_mul1_h2(uint(ushort(p6 >> 45u)), uint(ushort(p6 >> 42u)))); \
    \\  SMALL_PF_EMIT_SH(2,  small_mul1_h2(uint(ushort(p6 >> 21u)), uint(ushort(p6 >> 18u)))); \
    \\  SMALL_PF_EMIT_SH(4,  small_mul1_h2(uint(ushort(p6 >> 33u)), uint(ushort(p6 >> 30u)))); \
    \\  SMALL_PF_EMIT_SH(6,  small_mul1_h2(uint(ushort(p6 >> 9u)),  uint(ushort(p6 >> 6u)))); \
    \\  SMALL_PF_EMIT_SH(8,  small_mul1_h2(uint(ushort(q6 >> 45u)), uint(ushort(q6 >> 42u)))); \
    \\  SMALL_PF_EMIT_SH(10, small_mul1_h2(uint(ushort(q6 >> 21u)), uint(ushort(q6 >> 18u)))); \
    \\  SMALL_PF_EMIT_SH(12, small_mul1_h2(uint(ushort(q6 >> 33u)), uint(ushort(q6 >> 30u)))); \
    \\  SMALL_PF_EMIT_SH(14, small_mul1_h2(uint(ushort(q6 >> 9u)),  uint(ushort(q6 >> 6u)))); \
    \\} while (0)
    \\
    \\// Sorted-IO 64x128 BK=32 256-thr coalesced uint4 X+W prefetched NAX EXL3 prefill (2x4 SGs, mul1_h2).
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_exl3_prefill(
    \\    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    \\    const device TfExl3Expert* descriptors [[buffer(2)]],
    \\    const device Ink2SmallWorkItem* work [[buffer(3)]], device float* sums [[buffer(4)]],
    \\    constant Exl3UnitsArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
    \\    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\  threadgroup half sh_x[64][40];
    \\  threadgroup half2 sh_w[2][4][8][32];
    \\  threadgroup uint st_all[8][48];
    \\  const Ink2SmallWorkItem it = work[tg.y];
    \\  const uint cnt = it.count;
    \\  if (cnt == 0u) return;
    \\  const uint sg_m = sg >> 2, sg_c = sg & 3u;
    \\  const uint w0 = 128u * tg.x + 32u * sg_c;
    \\  const bool col_live = w0 < a.n;
    \\  const uint K = a.k, steps = K >> 4u, k_pairs = steps >> 1;
    \\  const device TfExl3Expert* d = descriptors + it.expert;
    \\  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
    \\  const uint tn0 = w0 >> 4u, halves = d->halves;
    \\  const short2 home = tfp::frag_home(ushort(lane));
    \\  const uint hx = uint(home.x), hy = uint(home.y);
    \\  const uint xr = t >> 2, xc = (t & 3u) << 3;
    \\  const bool x_live = xr < cnt;
    \\  device const half* x_ptr = X + ulong(it.row_off + xr) * K + xc;
    \\  const uint r_base0 = sg_m * 16u, r_base1 = r_base0 + 32u;
    \\  const bool has0 = r_base0 < cnt, has1 = r_base1 < cnt;
    \\  using namespace mpp::tensor_ops;
    \\  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
    \\                                             matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<shape, execution_simdgroup> op;
    \\  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    \\  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    \\  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
    \\                                                             metal::remove_addrspace_t<decltype(right)>, float>();
    \\  auto acc1 = acc0;
    \\  TF_UNROLL for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
    \\  threadgroup half2 (*sh_w_dst)[32] = sh_w[sg_m][sg_c];
    \\  threadgroup uint* st = st_all[sg];
    \\  const device uchar* r_ptr = d->trellis + ulong(sg_m) * ks + ulong(tn0) * ns;
    \\  const bool fast_k2 = ((steps & 1u) == 0u) && (halves == 4u || halves == 6u) &&
    \\                       (ns == 16ul * halves) && ((ks & 15ul) == 0ul) && ((ulong(r_ptr) & 3ul) == 0ul);
    \\#define SMALL_PF2_RUN \
    \\  if (col_live && has0) { \
    \\    TF_UNROLL for (uint ks_i = 0u; ks_i < 2u; ++ks_i) { \
    \\      TF_UNROLL for (short q = 0; q < 8; ++q) { \
    \\        const half2 v = sh_w[ks_i][sg_c][q][lane]; right[2 * q] = v.x; right[2 * q + 1] = v.y; \
    \\      } \
    \\      const uint ko = ks_i * 16u + hx; \
    \\      const half4 x0 = *(threadgroup const half4*)(&sh_x[r_base0 + hy][ko]); \
    \\      const half4 x1 = *(threadgroup const half4*)(&sh_x[r_base0 + 8u + hy][ko]); \
    \\      left[0] = x0[0]; left[1] = x0[1]; left[2] = x0[2]; left[3] = x0[3]; \
    \\      left[4] = x1[0]; left[5] = x1[1]; left[6] = x1[2]; left[7] = x1[3]; \
    \\      op.run(left, right, acc0); \
    \\      if (has1) { \
    \\        const half4 x2 = *(threadgroup const half4*)(&sh_x[r_base1 + hy][ko]); \
    \\        const half4 x3 = *(threadgroup const half4*)(&sh_x[r_base1 + 8u + hy][ko]); \
    \\        left[0] = x2[0]; left[1] = x2[1]; left[2] = x2[2]; left[3] = x2[3]; \
    \\        left[4] = x3[0]; left[5] = x3[1]; left[6] = x3[2]; left[7] = x3[3]; \
    \\        op.run(left, right, acc1); \
    \\      } \
    \\    } \
    \\  }
    \\  if (fast_k2) {
    \\    const uint TW = 8u * halves, U4S = 2u * halves;
    \\    const uint rem = uint((ulong(r_ptr) & 15ul) >> 2);
    \\    const uint head = (rem == 0u) ? 0u : (4u - rem);
    \\    const uint n_vec = (rem == 0u) ? U4S : (U4S - 1u);
    \\    const bool is_vec = col_live && (lane < n_vec);
    \\    const bool is_bnd = col_live && (rem != 0u) && (lane >= n_vec) && (lane < n_vec + 4u);
    \\    const uint bi = lane - n_vec;
    \\    const uint b_off_u = (bi < head) ? bi : (TW - rem + (bi - head));
    \\    const uint st_vec = head + 4u * lane;
    \\    uint4 xv = x_live ? *(device const uint4*)x_ptr : uint4(0u);
    \\    x_ptr += 32u;
    \\    uint4 vreg = uint4(0u);
    \\    uint sreg = 0u;
    \\    if (is_vec) vreg = reinterpret_cast<const device uint4*>(r_ptr + 4u * head)[lane];
    \\    else if (is_bnd) sreg = reinterpret_cast<const device uint*>(r_ptr)[b_off_u];
    \\    r_ptr += 2ul * ks;
    \\    if (halves == 4u) {
    \\      const uint s = (2u * hy + (lane & 1u) + 15u) & 15u, s1 = (s + 1u) & 15u, sl = (lane & 8u) >> 1;
    \\      for (uint kp = 0u; kp < k_pairs; ++kp) {
    \\        *(threadgroup uint4*)(&sh_x[xr][xc]) = xv;
    \\        if (is_vec) { st[st_vec] = vreg.x; st[st_vec + 1u] = vreg.y; st[st_vec + 2u] = vreg.z; st[st_vec + 3u] = vreg.w; }
    \\        else if (is_bnd) { st[b_off_u] = sreg; }
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        if (col_live) SMALL_PF_DEC4(st, st + 16u);
    \\        if (kp + 1u < k_pairs) {
    \\          xv = x_live ? *(device const uint4*)x_ptr : uint4(0u);
    \\          x_ptr += 32u;
    \\          if (is_vec) vreg = reinterpret_cast<const device uint4*>(r_ptr + 4u * head)[lane];
    \\          else if (is_bnd) sreg = reinterpret_cast<const device uint*>(r_ptr)[b_off_u];
    \\          r_ptr += 2ul * ks;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        SMALL_PF2_RUN;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      }
    \\    } else {
    \\      const uint s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
    \\      const uint s1 = s == 23u ? 0u : s + 1u, s2 = s1 == 23u ? 0u : s1 + 1u;
    \\      const uint sl = ((lane & 1u) ? 0u : 16u) + ((lane & 8u) ? 6u : 0u);
    \\      for (uint kp = 0u; kp < k_pairs; ++kp) {
    \\        *(threadgroup uint4*)(&sh_x[xr][xc]) = xv;
    \\        if (is_vec) { st[st_vec] = vreg.x; st[st_vec + 1u] = vreg.y; st[st_vec + 2u] = vreg.z; st[st_vec + 3u] = vreg.w; }
    \\        else if (is_bnd) { st[b_off_u] = sreg; }
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        if (col_live) SMALL_PF_DEC6(st, st + 24u);
    \\        if (kp + 1u < k_pairs) {
    \\          xv = x_live ? *(device const uint4*)x_ptr : uint4(0u);
    \\          x_ptr += 32u;
    \\          if (is_vec) vreg = reinterpret_cast<const device uint4*>(r_ptr + 4u * head)[lane];
    \\          else if (is_bnd) sreg = reinterpret_cast<const device uint*>(r_ptr)[b_off_u];
    \\          r_ptr += 2ul * ks;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        SMALL_PF2_RUN;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      }
    \\    }
    \\  } else {
    \\    uint maps[8];
    \\    exl3_units_maps(halves, ushort(lane), &maps[0]);
    \\    const device uchar* rp = d->trellis + ulong(tn0) * ns;
    \\    for (uint step = 0u; step < steps; ++step) {
    \\      if (t < 128u) {
    \\        const uint r1 = t >> 1, c1 = (t & 1u) << 3;
    \\        *(threadgroup uint4*)(&sh_x[r1][c1]) = (r1 < cnt) ? *(device const uint4*)(X + ulong(it.row_off + r1) * K + step * 16u + c1) : uint4(0u);
    \\      }
    \\      if (col_live && sg_m == 0u) {
    \\        tfp::frag<half> b0, b1;
    \\        exl3_units_decode(0u, lut, reinterpret_cast<const device uint*>(rp), reinterpret_cast<const device uint*>(rp + ns), &maps[0], b0, b1);
    \\        TF_UNROLL for (short q = 0; q < 4; ++q) {
    \\          sh_w_dst[q][lane] = half2(b0[2 * q], b0[2 * q + 1]);
    \\          sh_w_dst[4 + q][lane] = half2(b1[2 * q], b1[2 * q + 1]);
    \\        }
    \\      }
    \\      rp += ks;
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (col_live && has0) {
    \\        TF_UNROLL for (short q = 0; q < 8; ++q) {
    \\          const half2 v = sh_w[0][sg_c][q][lane]; right[2 * q] = v.x; right[2 * q + 1] = v.y;
    \\        }
    \\        const half4 x0 = *(threadgroup const half4*)(&sh_x[r_base0 + hy][hx]);
    \\        const half4 x1 = *(threadgroup const half4*)(&sh_x[r_base0 + 8u + hy][hx]);
    \\        left[0] = x0[0]; left[1] = x0[1]; left[2] = x0[2]; left[3] = x0[3];
    \\        left[4] = x1[0]; left[5] = x1[1]; left[6] = x1[2]; left[7] = x1[3];
    \\        op.run(left, right, acc0);
    \\        if (has1) {
    \\          const half4 x2 = *(threadgroup const half4*)(&sh_x[r_base1 + hy][hx]);
    \\          const half4 x3 = *(threadgroup const half4*)(&sh_x[r_base1 + 8u + hy][hx]);
    \\          left[0] = x2[0]; left[1] = x2[1]; left[2] = x2[2]; left[3] = x2[3];
    \\          left[4] = x3[0]; left[5] = x3[1]; left[6] = x3[2]; left[7] = x3[3];
    \\          op.run(left, right, acc1);
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\#undef SMALL_PF2_RUN
    \\  if (!col_live || !has0) return;
    \\#define SMALL_PF_STORE(ACC, RBASE) do { \
    \\  const uint ma = (RBASE) + hy, mb = ma + 8u; \
    \\  if (ma < cnt) { \
    \\    device float* dst = sums + ulong(it.row_off + ma) * a.n + w0 + hx; \
    \\    *(device float4*)dst = float4(ACC[0], ACC[1], ACC[2], ACC[3]); \
    \\    *(device float4*)(dst + 16u) = float4(ACC[8], ACC[9], ACC[10], ACC[11]); \
    \\  } \
    \\  if (mb < cnt) { \
    \\    device float* dst = sums + ulong(it.row_off + mb) * a.n + w0 + hx; \
    \\    *(device float4*)dst = float4(ACC[4], ACC[5], ACC[6], ACC[7]); \
    \\    *(device float4*)(dst + 16u) = float4(ACC[12], ACC[13], ACC[14], ACC[15]); \
    \\  } \
    \\} while (0)
    \\  SMALL_PF_STORE(acc0, r_base0);
    \\  if (has1) SMALL_PF_STORE(acc1, r_base1);
    \\#undef SMALL_PF_STORE
    \\}
    \\#undef SMALL_PF_DEC6
    \\#undef SMALL_PF_DEC4
    \\#undef SMALL_PF_EMIT_SH
    \\
    \\// Band-hoisted vec4 interleaved w13 rotate_out + SwiGLU + w2 rotate_in (grid: I/128 x nwork, 256 thr).
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_exl3_swiglu_rot_sorted(
    \\    device const float* sums_w13 [[buffer(0)]], const device TfExl3Expert* desc_w13 [[buffer(1)]],
    \\    const device TfExl3Expert* desc_w2 [[buffer(2)]], const device Ink2SmallWorkItem* work [[buffer(3)]],
    \\    device half* down_x [[buffer(4)]], constant Exl3EpiSwigluArgs& a [[buffer(5)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    \\    uint2 tg [[threadgroup_position_in_grid]]) {
    \\  const Ink2SmallWorkItem it = work[tg.y];
    \\  const device TfExl3Expert* d13 = desc_w13 + it.expert;
    \\  const device TfExl3Expert* d2 = desc_w2 + it.expert;
    \\  const uint w13_n0 = (2u * tg.x) * 128u + 4u * lane;
    \\  const uint w13_n1 = w13_n0 + 128u;
    \\  const uint inter_n = tg.x * 128u + 4u * lane;
    \\  float4 sv0, sv1, b0 = float4(0.0f), b1 = float4(0.0f), su2;
    \\  const uint hb = d13->has_bias;
    \\  TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\    sv0[j] = tf_exl3_scale(d13->sv, w13_n0 + j, d13->sv_signs);
    \\    sv1[j] = tf_exl3_scale(d13->sv, w13_n1 + j, d13->sv_signs);
    \\    if (hb != 0u) { b0[j] = float(d13->bias[w13_n0 + j]); b1[j] = float(d13->bias[w13_n1 + j]); }
    \\    su2[j] = tf_exl3_scale(d2->su, inter_n + j, d2->su_signs);
    \\  }
    \\  threadgroup ushort act_all[8][128];
    \\  threadgroup ushort* act = act_all[sg];
    \\  for (uint r = sg; r < it.count; r += 8u) {
    \\    const uint sidx = it.row_off + r;
    \\    const ulong row_w13 = ulong(sidx) * (2u * a.inter);
    \\    const float4 v0 = exl3_vec4_hadamard4(*(const device float4*)(sums_w13 + row_w13 + w13_n0), lane);
    \\    const float4 v1 = exl3_vec4_hadamard4(*(const device float4*)(sums_w13 + row_w13 + w13_n1), lane);
    \\    float4 o0, o1;
    \\    TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\      o0[j] = float(bfloat(exl3_vec4_term_hoist(v0[j], sv0[j], b0[j], hb)));
    \\      o1[j] = float(bfloat(exl3_vec4_term_hoist(v1[j], sv1[j], b1[j], hb)));
    \\    }
    \\    act[2u * lane] = as_type<ushort>(bfloat(exl3_epi_swiglu(o0.x, o0.y, a.gate_cap, a.up_cap)));
    \\    act[2u * lane + 1u] = as_type<ushort>(bfloat(exl3_epi_swiglu(o0.z, o0.w, a.gate_cap, a.up_cap)));
    \\    act[64u + 2u * lane] = as_type<ushort>(bfloat(exl3_epi_swiglu(o1.x, o1.y, a.gate_cap, a.up_cap)));
    \\    act[64u + 2u * lane + 1u] = as_type<ushort>(bfloat(exl3_epi_swiglu(o1.z, o1.w, a.gate_cap, a.up_cap)));
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\    ushort ab[4];
    \\    TF_UNROLL for (uint j = 0u; j < 4u; ++j) ab[j] = act[4u * lane + j];
    \\    exl3_vec4_rot_in4_hoist(ab, su2, down_x, ulong(sidx) * a.inter + inter_n, lane);
    \\  }
    \\}
    \\
;
