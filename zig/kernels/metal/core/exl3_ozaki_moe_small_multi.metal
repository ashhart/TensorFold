// 32-col coalesced multi-slot (R=2..8) exact int64 MoE kernels (h5/h6/h8 mul1, ALU decode).

// R=2..4: simultaneous 32-col (2 tiles pA/pB) sharing one xq load; 8 KB red_buf.
template <uint H, uint R, bool Aligned4>
inline void tf_ozms_multi32_loop(const device uchar* slot_buf, const device int* ex_buf,
                                 thread const TfOzMoeExpert& desc, thread const TfOzMoeSmallJob& job,
                                 device float* sums, constant TfOzMoeSmallArgs& a,
                                 threadgroup long* red_buf, uint lane, uint sg, uint nb, uint valid_mask) {
  constexpr uint W = 8u;
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W, xoff = 2u * (lane & 3u);
  const TfOzMsWalk walk = tf_ozms_walk_init<H>(lane);
  const device uchar* pA = desc.trellis + ulong(nb >> 4u) * desc.tile_n_stride + ulong(b0) * desc.tile_k_stride;
  const device uchar* pB = pA + desc.tile_n_stride;
  const device int* sbuf = reinterpret_cast<const device int*>(slot_buf) + xoff;
  const ulong rk = ulong(a.k);
  (void)valid_mask;
  long2 s[R], t[R];
  TF_OZMS_UNROLL for (uint r = 0u; r < R; ++r) { s[r] = 0L; t[r] = 0L; }
  for (uint bb = b0; bb < b1; ++bb) {
    uint pa0, pa1, pb0, pb1;
    tf_ozms_load2<Aligned4>(pA, walk, pa0, pa1);
    tf_ozms_load2<Aligned4>(pB, walk, pb0, pb1);
    pA += desc.tile_k_stride;
    pB += desc.tile_k_stride;
    uint c0, c1, d0, d1;
    tf_ozms_funnel(pa0, pa1, walk, c0, c1);
    tf_ozms_funnel(pb0, pb1, walk, d0, d1);
    const int2 aw01 = tf_ozaki_wint_alu(tf_ozms_state<H, 0u>(c0, c1), tf_ozms_state<H, 4u>(c0, c1));
    const int2 aw23 = tf_ozaki_wint_alu(tf_ozms_state<H, 1u>(c0, c1), tf_ozms_state<H, 5u>(c0, c1));
    const int2 aw45 = tf_ozaki_wint_alu(tf_ozms_state<H, 2u>(c0, c1), tf_ozms_state<H, 6u>(c0, c1));
    const int2 aw67 = tf_ozaki_wint_alu(tf_ozms_state<H, 3u>(c0, c1), tf_ozms_state<H, 7u>(c0, c1));
    const int2 bw01 = tf_ozaki_wint_alu(tf_ozms_state<H, 0u>(d0, d1), tf_ozms_state<H, 4u>(d0, d1));
    const int2 bw23 = tf_ozaki_wint_alu(tf_ozms_state<H, 1u>(d0, d1), tf_ozms_state<H, 5u>(d0, d1));
    const int2 bw45 = tf_ozaki_wint_alu(tf_ozms_state<H, 2u>(d0, d1), tf_ozms_state<H, 6u>(d0, d1));
    const int2 bw67 = tf_ozaki_wint_alu(tf_ozms_state<H, 3u>(d0, d1), tf_ozms_state<H, 7u>(d0, d1));
    const uint kb = bb << 4u;
    TF_OZMS_UNROLL for (uint r = 0u; r < R; ++r) {
      const device int* xr = sbuf + ulong(job.slots[r]) * rk + kb;
      const int2 xa = *reinterpret_cast<const device int2*>(xr);
      const int2 xb = *reinterpret_cast<const device int2*>(xr + 8u);
      s[r] += long(xa.x) * long2(aw01); s[r] += long(xa.y) * long2(aw23);
      s[r] += long(xb.x) * long2(aw45); s[r] += long(xb.y) * long2(aw67);
      t[r] += long(xa.x) * long2(bw01); t[r] += long(xa.y) * long2(bw23);
      t[r] += long(xb.x) * long2(bw45); t[r] += long(xb.y) * long2(bw67);
    }
  }
  TF_OZMS_UNROLL for (uint r = 0u; r < R; ++r) {
    long2 a0 = s[r], b0v = t[r];
    a0.x += tf_ozms_shuf_long(a0.x, ushort(1u)); a0.y += tf_ozms_shuf_long(a0.y, ushort(1u));
    a0.x += tf_ozms_shuf_long(a0.x, ushort(2u)); a0.y += tf_ozms_shuf_long(a0.y, ushort(2u));
    b0v.x += tf_ozms_shuf_long(b0v.x, ushort(1u)); b0v.y += tf_ozms_shuf_long(b0v.y, ushort(1u));
    b0v.x += tf_ozms_shuf_long(b0v.x, ushort(2u)); b0v.y += tf_ozms_shuf_long(b0v.y, ushort(2u));
    if ((lane & 3u) == 0u) {
      const uint c = lane >> 2u;
      red_buf[(r * W + sg) * 32u + c] = a0.x;
      red_buf[(r * W + sg) * 32u + c + 8u] = a0.y;
      red_buf[(r * W + sg) * 32u + c + 16u] = b0v.x;
      red_buf[(r * W + sg) * 32u + c + 24u] = b0v.y;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < R) {
    const uint slot = job.slots[sg];
    const int exr = ex_buf[slot];
    if (exr != kTfOzMsNoEx) {
      long tot = 0L;
      for (uint w = 0u; w < W; ++w) tot += red_buf[(sg * W + w) * 32u + lane];
      sums[ulong(slot) * a.n + nb + lane] = ldexp(float(tot), exr - 47);
    }
  }
}

// R=5..8: 2 sequential 16-col halves inside the 32-col TG (1x weight read, <=32 acc regs, 8 KB red_buf).
template <uint H, uint R, bool Aligned4>
inline void tf_ozms_multi16x2_loop(const device uchar* slot_buf, const device int* ex_buf,
                                   thread const TfOzMoeExpert& desc, thread const TfOzMoeSmallJob& job,
                                   device float* sums, constant TfOzMoeSmallArgs& a,
                                   threadgroup long* red_buf, uint lane, uint sg, uint nb, uint valid_mask) {
  constexpr uint W = 8u;
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W, xoff = 2u * (lane & 3u);
  const TfOzMsWalk walk = tf_ozms_walk_init<H>(lane);
  const device int* sbuf = reinterpret_cast<const device int*>(slot_buf) + xoff;
  const ulong rk = ulong(a.k);
  for (uint hi = 0u; hi < 2u; ++hi) {
    const uint col_nb = nb + hi * 16u;
    const device uchar* ptr = desc.trellis + ulong(col_nb >> 4u) * desc.tile_n_stride + ulong(b0) * desc.tile_k_stride;
    (void)valid_mask;
    long2 acc[R];
    TF_OZMS_UNROLL for (uint r = 0u; r < R; ++r) acc[r] = 0L;
    for (uint bb = b0; bb < b1; ++bb) {
      uint p0, p1;
      tf_ozms_load2<Aligned4>(ptr, walk, p0, p1);
      ptr += desc.tile_k_stride;
      uint c0, c1;
      tf_ozms_funnel(p0, p1, walk, c0, c1);
      const int2 w01 = tf_ozaki_wint_alu(tf_ozms_state<H, 0u>(c0, c1), tf_ozms_state<H, 4u>(c0, c1));
      const int2 w23 = tf_ozaki_wint_alu(tf_ozms_state<H, 1u>(c0, c1), tf_ozms_state<H, 5u>(c0, c1));
      const int2 w45 = tf_ozaki_wint_alu(tf_ozms_state<H, 2u>(c0, c1), tf_ozms_state<H, 6u>(c0, c1));
      const int2 w67 = tf_ozaki_wint_alu(tf_ozms_state<H, 3u>(c0, c1), tf_ozms_state<H, 7u>(c0, c1));
      const uint kb = bb << 4u;
      TF_OZMS_UNROLL for (uint r = 0u; r < R; ++r) {
        const device int* xr = sbuf + ulong(job.slots[r]) * rk + kb;
        const int2 xa = *reinterpret_cast<const device int2*>(xr);
        const int2 xb = *reinterpret_cast<const device int2*>(xr + 8u);
        acc[r] += long(xa.x) * long2(w01);
        acc[r] += long(xa.y) * long2(w23);
        acc[r] += long(xb.x) * long2(w45);
        acc[r] += long(xb.y) * long2(w67);
      }
    }
    TF_OZMS_UNROLL for (uint r = 0u; r < R; ++r) {
      long2 s = acc[r];
      s.x += tf_ozms_shuf_long(s.x, ushort(1u)); s.y += tf_ozms_shuf_long(s.y, ushort(1u));
      s.x += tf_ozms_shuf_long(s.x, ushort(2u)); s.y += tf_ozms_shuf_long(s.y, ushort(2u));
      if ((lane & 3u) == 0u) {
        red_buf[(r * W + sg) * 16u + (lane >> 2u)] = s.x;
        red_buf[(r * W + sg) * 16u + (lane >> 2u) + 8u] = s.y;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < R && lane < 16u) {
      const uint slot = job.slots[sg];
      const int exr = ex_buf[slot];
      if (exr != kTfOzMsNoEx) {
        long tot = 0L;
        for (uint w = 0u; w < W; ++w) tot += red_buf[(sg * W + w) * 16u + lane];
        sums[ulong(slot) * a.n + col_nb + lane] = ldexp(float(tot), exr - 47);
      }
    }
    if (hi == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <uint H, uint BKT>
inline void tf_ozms_multi_impl(const device uchar* slot_buf, const device int* ex_buf,
                               const device TfOzMoeExpert* desc0, const device TfOzMoeExpert* desc1,
                               const device TfOzMoeSmallPlan* plan, device float* sums,
                               constant TfOzMoeSmallArgs& a, threadgroup long* red_buf,
                               uint lane, uint sg, uint3 tg) {
  const TfOzMoeSmallJob job = plan->jobs[plan->off[BKT] + tg.y];
  const TfOzMoeExpert desc = tf_ozms_desc(desc0, desc1, job.expert, a.experts);
  const uint nb = tg.x * 32u;
  if (nb + 32u > a.n) return;
  const uint rc = min(job.count, 8u);
  uint valid_mask = 0u;
  for (uint r = 0u; r < rc; ++r) {
    if (ex_buf[job.slots[r]] != kTfOzMsNoEx) valid_mask |= (1u << r);
  }
  if (valid_mask == 0u) return;
  const bool aligned4 = ((reinterpret_cast<ulong>(desc.trellis) & 3ul) == 0ul) &&
                        ((desc.tile_k_stride & 3ul) == 0ul) && ((desc.tile_n_stride & 3ul) == 0ul);
  #define TF_OZMS_M32(RR)                                                                                          \
    case RR:                                                                                                       \
      if (aligned4) tf_ozms_multi32_loop<H, RR, true>(slot_buf, ex_buf, desc, job, sums, a, red_buf, lane, sg, nb, valid_mask); \
      else tf_ozms_multi32_loop<H, RR, false>(slot_buf, ex_buf, desc, job, sums, a, red_buf, lane, sg, nb, valid_mask); \
      break
  #define TF_OZMS_M16(RR)                                                                                          \
    case RR:                                                                                                       \
      if (aligned4) tf_ozms_multi16x2_loop<H, RR, true>(slot_buf, ex_buf, desc, job, sums, a, red_buf, lane, sg, nb, valid_mask); \
      else tf_ozms_multi16x2_loop<H, RR, false>(slot_buf, ex_buf, desc, job, sums, a, red_buf, lane, sg, nb, valid_mask); \
      break
  switch (rc) {
    TF_OZMS_M32(2u);
    TF_OZMS_M32(3u);
    TF_OZMS_M32(4u);
    TF_OZMS_M16(5u);
    TF_OZMS_M16(6u);
    TF_OZMS_M16(7u);
    default:
      if (aligned4) tf_ozms_multi16x2_loop<H, 8u, true>(slot_buf, ex_buf, desc, job, sums, a, red_buf, lane, sg, nb, valid_mask);
      else tf_ozms_multi16x2_loop<H, 8u, false>(slot_buf, ex_buf, desc, job, sums, a, red_buf, lane, sg, nb, valid_mask);
      break;
  }
  #undef TF_OZMS_M32
  #undef TF_OZMS_M16
}

#define TF_OZMS_MULTI_KERNEL(NAME, H, BKT)                                                                         \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                    \
      const device uchar* slot_buf [[buffer(0)]], const device int* ex_buf [[buffer(1)]],                          \
      const device TfOzMoeExpert* desc0 [[buffer(2)]], const device TfOzMoeExpert* desc1 [[buffer(3)]],            \
      const device TfOzMoeSmallPlan* plan [[buffer(4)]], device float* sums [[buffer(5)]],                         \
      constant TfOzMoeSmallArgs& a [[buffer(6)]],                                                                  \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                         \
      uint3 tg [[threadgroup_position_in_grid]]) {                                                                 \
    threadgroup long red_buf[1024];                                                                                \
    tf_ozms_multi_impl<H, BKT>(slot_buf, ex_buf, desc0, desc1, plan, sums, a, red_buf, lane, sg, tg);              \
  }
TF_OZMS_MULTI_KERNEL(tf_oz_moe_s_multi_h6, 6u, 3u)
TF_OZMS_MULTI_KERNEL(tf_oz_moe_s_multi_h5, 5u, 4u)
TF_OZMS_MULTI_KERNEL(tf_oz_moe_s_multi_h8, 8u, 5u)
#undef TF_OZMS_MULTI_KERNEL
