// Pure Metal 3.2 exact int64/int96 small-row & decode routed MoE (h5/h6/h8 mul1): plan, rot_enc, r1_32.
#include <metal_stdlib>
using namespace metal;

#define TF_OZMS_UNROLL _Pragma("clang loop unroll(full)")
constant constexpr float kTfOzMsRotate = 0.08838834764831845f;
constant constexpr int kTfOzMsNoEx = 0x7fffffff;

struct TfOzMoeExpert {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};
static_assert(sizeof(TfOzMoeExpert) == 72, "TfOzMoeExpert ABI mismatch");

struct TfOzMoeSmallJob {
  uint expert;
  uint count;
  uint slots[8];
};
static_assert(sizeof(TfOzMoeSmallJob) == 40, "TfOzMoeSmallJob ABI mismatch");

struct TfOzMoeSmallPlan {
  uint ind[6][4];
  uint off[6];
  uint pad[2];
  TfOzMoeSmallJob jobs[256];
};
static_assert(sizeof(TfOzMoeSmallPlan) == 10368, "TfOzMoeSmallPlan ABI mismatch");

struct TfOzMoeSmallArgs {
  uint k, n, rows, topk, experts, fused_gu, direct, pad;
  ulong x_stride;
};
static_assert(sizeof(TfOzMoeSmallArgs) == 40, "TfOzMoeSmallArgs ABI mismatch");

struct TfOzMsWalk {
  uint w0, w1, bit, shift, mask;
};

template <uint H>
inline TfOzMsWalk tf_ozms_walk_init(uint lane) {
  constexpr uint TW = 4u * H, ring = 128u * H;
  uint start = (((lane * 8u + 1u) * H - (H & 1u)) >> 1u) + ring - 16u;
  if (start >= ring) start -= ring;
  TfOzMsWalk w;
  w.w0 = start >> 5u;
  w.bit = start & 31u;
  w.shift = (32u - w.bit) & 31u;
  w.mask = 0u - uint(w.bit != 0u);
  w.w1 = w.w0 + 1u;
  if (w.w1 >= TW) w.w1 -= TW;
  return w;
}

template <bool Aligned4>
inline void tf_ozms_load2(const device uchar* ptr, TfOzMsWalk w, thread uint& p0, thread uint& p1) {
  if constexpr (Aligned4) {
    const device uint* q = reinterpret_cast<const device uint*>(ptr);
    p0 = q[w.w0];
    p1 = q[w.w1];
  } else {
    const device ushort* q = reinterpret_cast<const device ushort*>(ptr);
    p0 = uint(q[2u * w.w0]) | (uint(q[2u * w.w0 + 1u]) << 16u);
    p1 = uint(q[2u * w.w1]) | (uint(q[2u * w.w1 + 1u]) << 16u);
  }
}

inline void tf_ozms_funnel(uint w0, uint w1, TfOzMsWalk walk, thread uint& c0, thread uint& c1) {
  c0 = (w0 << walk.bit) | ((w1 >> walk.shift) & walk.mask);
  c1 = w1 << walk.bit;
}

template <uint H, uint J>
inline ushort tf_ozms_state(uint c0, uint c1) {
  constexpr uint bit = (H == 5u) ? ((J * 5u + (J & 1u)) >> 1u) : ((H >> 1u) * J);
  if constexpr (bit <= 16u) return ushort((c0 >> (16u - bit)) & 0xFFFFu);
  else if constexpr (bit <= 31u) return ushort(((c0 << (bit - 16u)) | (c1 >> (48u - bit))) & 0xFFFFu);
  else return ushort((c1 >> (48u - bit)) & 0xFFFFu);
}

inline long tf_ozms_shuf_long(long v, ushort mask) {
  const ulong u = ulong(v);
  const uint lo = simd_shuffle_xor(uint(u), mask), hi = simd_shuffle_xor(uint(u >> 32u), mask);
  return long(ulong(lo) | (ulong(hi) << 32u));
}

inline TfOzMoeExpert tf_ozms_desc(const device TfOzMoeExpert* d0, const device TfOzMoeExpert* d1,
                                  uint ex_id, uint experts) {
  return (ex_id < experts) ? d0[ex_id] : d1[ex_id - experts];
}

// Coalescing planner (up to 8 slots/job) into 6 buckets: 0..2 = h6/h5/h8 r1, 3..5 = h6/h5/h8 multi.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_oz_moe_s_plan(
    const device uint* picks [[buffer(0)]], const device TfOzMoeExpert* desc0 [[buffer(1)]],
    const device TfOzMoeExpert* desc1 [[buffer(2)]], device TfOzMoeSmallPlan* plan [[buffer(3)]],
    constant TfOzMoeSmallArgs& a [[buffer(4)]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint ex_arr[256];
  threadgroup uchar cnt_arr[256];
  threadgroup ushort sl_arr[256][8];
  threadgroup uchar bkt_arr[256];
  threadgroup ushort open_job[1024];
  threadgroup ushort bcnt[6];
  threadgroup ushort boff[6];
  for (uint k = tid; k < 1024u; k += 32u) open_job[k] = 0xFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0u) return;
  const uint base_slots = a.rows * a.topk;
  const uint total_slots = (a.fused_gu != 0u) ? (2u * base_slots) : base_slots;
  const uint n = min(total_slots, 256u);
  const uint total_ex = (a.fused_gu != 0u) ? (2u * a.experts) : a.experts;
  const bool hashed = total_ex <= 1024u;
  uint nj = 0u;
  for (uint s = 0u; s < n; ++s) {
    const bool is_up = (a.fused_gu != 0u) && (s >= base_slots);
    const uint raw_id = picks[is_up ? (s - base_slots) : s];
    if (raw_id >= a.experts) continue;
    const uint ex = is_up ? (a.experts + raw_id) : raw_id;
    uint found = 0xFFFFu;
    if (hashed) {
      found = open_job[ex];
    } else {
      for (uint j = 0u; j < nj; ++j) {
        if (ex_arr[j] == ex && cnt_arr[j] < 8u) { found = j; break; }
      }
    }
    if (found == 0xFFFFu) {
      ex_arr[nj] = ex;
      cnt_arr[nj] = 1u;
      sl_arr[nj][0] = ushort(s);
      if (hashed) open_job[ex] = ushort(nj);
      ++nj;
    } else {
      const uint c = cnt_arr[found];
      sl_arr[found][c] = ushort(s);
      cnt_arr[found] = uchar(c + 1u);
      if (hashed && c + 1u == 8u) open_job[ex] = 0xFFFFu;
    }
  }
  for (uint b = 0u; b < 6u; ++b) bcnt[b] = 0u;
  for (uint j = 0u; j < nj; ++j) {
    const TfOzMoeExpert d = tf_ozms_desc(desc0, desc1, ex_arr[j], a.experts);
    const uint wi = (d.halves == 5u) ? 1u : ((d.halves == 8u) ? 2u : 0u);
    const uint b = (cnt_arr[j] == 1u) ? wi : (3u + wi);
    bkt_arr[j] = uchar(b);
    bcnt[b] += 1u;
  }
  uint acc = 0u;
  const uint gx = a.n / 32u;
  for (uint b = 0u; b < 6u; ++b) {
    boff[b] = ushort(acc);
    plan->off[b] = acc;
    const uint c = bcnt[b];
    plan->ind[b][0] = c > 0u ? gx : 0u;
    plan->ind[b][1] = c;
    plan->ind[b][2] = c > 0u ? 1u : 0u;
    plan->ind[b][3] = 0u;
    acc += c;
  }
  uint cur[6] = { boff[0], boff[1], boff[2], boff[3], boff[4], boff[5] };
  for (uint j = 0u; j < nj; ++j) {
    const uint dst = cur[bkt_arr[j]]++;
    const uint c = cnt_arr[j];
    plan->jobs[dst].expert = ex_arr[j];
    plan->jobs[dst].count = c;
    TF_OZMS_UNROLL
    for (uint r = 0u; r < 8u; ++r) plan->jobs[dst].slots[r] = (r < c) ? uint(sl_arr[j][r]) : 0u;
  }
}

// Register-only 640-thread (20 SG) rotate_in + 30-bit int32 encode (or half xr union on lossy/non-finite).
[[kernel, max_total_threads_per_threadgroup(640)]] void tf_oz_moe_s_rot_enc(
    const device ushort* x [[buffer(0)]], const device uint* picks [[buffer(1)]],
    const device TfOzMoeExpert* desc0 [[buffer(2)]], const device TfOzMoeExpert* desc1 [[buffer(3)]],
    device uchar* slot_buf [[buffer(4)]], device int* ex_buf [[buffer(5)]],
    device atomic_uint* cum_fixup [[buffer(6)]], constant TfOzMoeSmallArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red[20];
  threadgroup uint bad_sg[20];
  const uint base_slots = a.rows * a.topk;
  const uint total_slots = (a.fused_gu != 0u) ? (2u * base_slots) : base_slots;
  const uint slot = tg.x;
  if (slot >= total_slots) return;
  const bool is_up = (a.fused_gu != 0u) && (slot >= base_slots);
  const uint s0 = is_up ? (slot - base_slots) : slot;
  const uint raw_id = picks[s0];
  if (raw_id >= a.experts) {
    if (tid == 0u) ex_buf[slot] = 0;
    return;
  }
  const TfOzMoeExpert d = is_up ? desc1[raw_id] : desc0[raw_id];
  const uint src = s0 / a.topk;
  const uint k = a.k;
  half hreg[2][4];
  float local = 0.0f;
  for (uint it = 0u; it < 2u; ++it) {
    const uint base = (sg + it * 20u) * 128u;
    if (base < k) {
      float v[4];
      for (uint q = 0u; q < 4u; ++q) {
        const uint at = base + lane + 32u * q;
        v[q] = as_type<float>(uint(x[ulong(src) * a.x_stride + at]) << 16u) * tf_ozaki_scale(d.su, at, d.su_signs);
      }
      tf_ozaki_hadamard(v, lane);
      for (uint q = 0u; q < 4u; ++q) {
        const half h = half(v[q] * kTfOzMsRotate);
        hreg[it][q] = h;
        const float av = fabs(float(h));
        local = (av != av || av > local) ? av : local;
      }
    }
  }
  const bool lane_bad = !isfinite(local);
  local = simd_max(local);
  const bool sg_bad = simd_any(lane_bad);
  if (sg_bad) local = NAN;
  if (lane == 0u) red[sg] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = 0.0f;
  bool nf = false;
  for (uint w = 0u; w < 20u; ++w) {
    const float rv = red[w];
    if (!isfinite(rv)) nf = true;
    else if (rv > amax) amax = rv;
  }
  device uchar* dst_base = slot_buf + ulong(slot) * ulong(k) * 4ul;
  if (nf) {
    device half* dst_h = reinterpret_cast<device half*>(dst_base);
    for (uint it = 0u; it < 2u; ++it) {
      const uint base = (sg + it * 20u) * 128u;
      if (base < k) for (uint q = 0u; q < 4u; ++q) dst_h[base + lane + 32u * q] = hreg[it][q];
    }
    if (tid == 0u) {
      ex_buf[slot] = kTfOzMsNoEx;
      atomic_fetch_add_explicit(&cum_fixup[0], 1u, memory_order_relaxed);
    }
    return;
  }
  const int exr = tf_ozaki_ceil_log2_pos(amax);
  const float sv = exp2(float(30 - exr));
  device int* dst_i = reinterpret_cast<device int*>(dst_base);
  bool lane_lossy = false;
  for (uint it = 0u; it < 2u; ++it) {
    const uint base = (sg + it * 20u) * 128u;
    if (base < k) {
      for (uint q = 0u; q < 4u; ++q) {
        const float sc = float(hreg[it][q]) * sv;
        const bool lc = trunc(sc) != sc;
        lane_lossy = lane_lossy || lc;
        dst_i[base + lane + 32u * q] = int(round(sc));
      }
    }
  }
  const uint any_l = simd_any(lane_lossy) ? 1u : 0u;
  if (lane == 0u) bad_sg[sg] = any_l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint rb = 0u;
  for (uint w = 0u; w < 20u; ++w) rb |= bad_sg[w];
  if (rb != 0u) {
    device half* dst_h = reinterpret_cast<device half*>(dst_base);
    for (uint it = 0u; it < 2u; ++it) {
      const uint base = (sg + it * 20u) * 128u;
      if (base < k) for (uint q = 0u; q < 4u; ++q) dst_h[base + lane + 32u * q] = hreg[it][q];
    }
    if (tid == 0u) {
      ex_buf[slot] = kTfOzMsNoEx;
      atomic_fetch_add_explicit(&cum_fixup[0], 1u, memory_order_relaxed);
    }
  } else if (tid == 0u) {
    ex_buf[slot] = exr;
  }
}

// Singleton r=1 kernel: 32-col, W=8 (256 thr), 1-tile trellis prefetch, long2 accum, ALU mul1 decode.
template <uint H, bool Aligned4>
inline void tf_ozms_r1_loop(const device int* xbase, const device uchar* pA, const device uchar* pB,
                            ulong ks, uint b0, uint b1, TfOzMsWalk walk, thread long2& s, thread long2& t) {
  for (uint bb = b0; bb < b1; ++bb) {
    uint pa0, pa1, pb0, pb1;
    tf_ozms_load2<Aligned4>(pA, walk, pa0, pa1);
    tf_ozms_load2<Aligned4>(pB, walk, pb0, pb1);
    pA += ks;
    pB += ks;
    uint c0, c1, d0, d1;
    tf_ozms_funnel(pa0, pa1, walk, c0, c1);
    tf_ozms_funnel(pb0, pb1, walk, d0, d1);
    const device int* xr = xbase + (bb << 4u);
    const int2 xa = *reinterpret_cast<const device int2*>(xr);
    const int2 xb = *reinterpret_cast<const device int2*>(xr + 8u);
    s += long(xa.x) * long2(tf_ozaki_wint_alu(tf_ozms_state<H, 0u>(c0, c1), tf_ozms_state<H, 4u>(c0, c1)));
    s += long(xa.y) * long2(tf_ozaki_wint_alu(tf_ozms_state<H, 1u>(c0, c1), tf_ozms_state<H, 5u>(c0, c1)));
    s += long(xb.x) * long2(tf_ozaki_wint_alu(tf_ozms_state<H, 2u>(c0, c1), tf_ozms_state<H, 6u>(c0, c1)));
    s += long(xb.y) * long2(tf_ozaki_wint_alu(tf_ozms_state<H, 3u>(c0, c1), tf_ozms_state<H, 7u>(c0, c1)));
    t += long(xa.x) * long2(tf_ozaki_wint_alu(tf_ozms_state<H, 0u>(d0, d1), tf_ozms_state<H, 4u>(d0, d1)));
    t += long(xa.y) * long2(tf_ozaki_wint_alu(tf_ozms_state<H, 1u>(d0, d1), tf_ozms_state<H, 5u>(d0, d1)));
    t += long(xb.x) * long2(tf_ozaki_wint_alu(tf_ozms_state<H, 2u>(d0, d1), tf_ozms_state<H, 6u>(d0, d1)));
    t += long(xb.y) * long2(tf_ozaki_wint_alu(tf_ozms_state<H, 3u>(d0, d1), tf_ozms_state<H, 7u>(d0, d1)));
  }
}

template <uint H, uint BKT>
inline void tf_ozms_r1_impl(const device uchar* slot_buf, const device int* ex_buf,
                            const device uint* picks, const device TfOzMoeExpert* desc0,
                            const device TfOzMoeExpert* desc1, const device TfOzMoeSmallPlan* plan,
                            device float* sums, constant TfOzMoeSmallArgs& a,
                            threadgroup long* red_buf, uint lane, uint sg, uint3 tg) {
  constexpr uint W = 8u;
  uint slot, ex_id;
  if (a.direct != 0u) {
    slot = tg.y;
    const uint base_slots = a.rows * a.topk;
    const bool is_up = (a.fused_gu != 0u) && (slot >= base_slots);
    const uint raw_id = picks[is_up ? (slot - base_slots) : slot];
    if (raw_id >= a.experts) return;
    ex_id = is_up ? (a.experts + raw_id) : raw_id;
  } else {
    const TfOzMoeSmallJob job = plan->jobs[plan->off[BKT] + tg.y];
    slot = job.slots[0];
    ex_id = job.expert;
  }
  const int exr = ex_buf[slot];
  if (exr == kTfOzMsNoEx) return;
  const TfOzMoeExpert desc = tf_ozms_desc(desc0, desc1, ex_id, a.experts);
  const uint nb = tg.x * 32u, blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W, xoff = 2u * (lane & 3u);
  const TfOzMsWalk walk = tf_ozms_walk_init<H>(lane);
  const bool aligned4 = ((reinterpret_cast<ulong>(desc.trellis) & 3ul) == 0ul) &&
                        ((desc.tile_k_stride & 3ul) == 0ul) && ((desc.tile_n_stride & 3ul) == 0ul);
  const device uchar* pA = desc.trellis + ulong(nb >> 4u) * desc.tile_n_stride + ulong(b0) * desc.tile_k_stride;
  const device uchar* pB = pA + desc.tile_n_stride;
  const device int* xbase = reinterpret_cast<const device int*>(slot_buf) + ulong(slot) * a.k + xoff;
  long2 s = 0L, t = 0L;
  if (aligned4) tf_ozms_r1_loop<H, true>(xbase, pA, pB, desc.tile_k_stride, b0, b1, walk, s, t);
  else tf_ozms_r1_loop<H, false>(xbase, pA, pB, desc.tile_k_stride, b0, b1, walk, s, t);
  s.x += tf_ozms_shuf_long(s.x, ushort(1u)); s.y += tf_ozms_shuf_long(s.y, ushort(1u));
  s.x += tf_ozms_shuf_long(s.x, ushort(2u)); s.y += tf_ozms_shuf_long(s.y, ushort(2u));
  t.x += tf_ozms_shuf_long(t.x, ushort(1u)); t.y += tf_ozms_shuf_long(t.y, ushort(1u));
  t.x += tf_ozms_shuf_long(t.x, ushort(2u)); t.y += tf_ozms_shuf_long(t.y, ushort(2u));
  if ((lane & 3u) == 0u) {
    const uint c = lane >> 2u;
    red_buf[sg * 32u + c] = s.x;
    red_buf[sg * 32u + c + 8u] = s.y;
    red_buf[sg * 32u + c + 16u] = t.x;
    red_buf[sg * 32u + c + 24u] = t.y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 32u) {
    long tot = 0L;
    for (uint w = 0u; w < W; ++w) tot += red_buf[w * 32u + lane];
    sums[ulong(slot) * a.n + nb + lane] = ldexp(float(tot), exr - 47);
  }
}

#define TF_OZMS_R1_KERNEL(NAME, H, BKT)                                                                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                    \
      const device uchar* slot_buf [[buffer(0)]], const device int* ex_buf [[buffer(1)]],                          \
      const device uint* picks [[buffer(2)]], const device TfOzMoeExpert* desc0 [[buffer(3)]],                     \
      const device TfOzMoeExpert* desc1 [[buffer(4)]], const device TfOzMoeSmallPlan* plan [[buffer(5)]],          \
      device float* sums [[buffer(6)]], constant TfOzMoeSmallArgs& a [[buffer(7)]],                                \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                         \
      uint3 tg [[threadgroup_position_in_grid]]) {                                                                 \
    threadgroup long red_buf[8 * 32];                                                                              \
    tf_ozms_r1_impl<H, BKT>(slot_buf, ex_buf, picks, desc0, desc1, plan, sums, a, red_buf, lane, sg, tg);          \
  }
TF_OZMS_R1_KERNEL(tf_oz_moe_s_r1_h6, 6u, 0u)
TF_OZMS_R1_KERNEL(tf_oz_moe_s_r1_h5, 5u, 1u)
TF_OZMS_R1_KERNEL(tf_oz_moe_s_r1_h8, 8u, 2u)
#undef TF_OZMS_R1_KERNEL
