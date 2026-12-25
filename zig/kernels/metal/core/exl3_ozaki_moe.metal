// Ozaki-II routed MoE: plan-ordered rows, fused rotate/encode, indirect dispatch, and zero-sync int96 fixup.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define TF_OZAKI_MOE_TILES 1536u
#define TF_OZAKI_MOE_SLOTS 24576u
#define TF_OZAKI_MOE_BLOCKS 1920u

struct TfOzakiMoeTile {
  uint expert_id, slot_start, tile_rows, x_rot_tile_idx;
};

struct TfOzakiMoePlan {
  uint offsets[385];
  uint order[TF_OZAKI_MOE_SLOTS];
  TfOzakiMoeTile flat[TF_OZAKI_MOE_TILES];
  uint tile_of_block[TF_OZAKI_MOE_BLOCKS];
  uint counts[3];
  uint total_tiles;
  uint total_rows;
  uint ind_rot[4];
};

struct TfOzakiMoeDispatch {
  uint ind_fast[3][4];
  uint ind_high[3][4];
  uint fast_list[3u * TF_OZAKI_MOE_TILES];
  uint high_list[3u * TF_OZAKI_MOE_TILES];
};

struct TfOzakiMoePlanArgs {
  uint slots, experts, tile_m;
};

struct TfOzakiMoeRotArgs {
  uint k, x_stride, picks, per_slot_x, tile_m, rot_rows, save_xr, pad;
};
static_assert(sizeof(TfOzakiMoeRotArgs) == 32, "TfOzakiMoeRotArgs ABI mismatch");

struct TfOzakiMoeGemmArgs {
  uint k, n, xrot_rows, tile_m, pairs, row_offset;
  int bx, bw;
};

struct TfOzakiMoeTileNeedArgs {
  uint n64, k, xrot_rows;
};

struct TfOzakiMoeFixArgs {
  uint k, n, x_stride, picks, per_slot_x, row_offset, use_xr_save, tile_stride, epoch, pad;
};
static_assert(sizeof(TfOzakiMoeFixArgs) == 40, "TfOzakiMoeFixArgs ABI mismatch");

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_ozaki_moe_plan(
    const device uint* routes [[buffer(0)]], device TfOzakiMoePlan* plan [[buffer(1)]],
    constant TfOzakiMoePlanArgs& a [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[512];
  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < a.slots; s += 512u) {
    const uint ex = routes[s];
    if (ex < a.experts) atomic_fetch_add_explicit(&hist[ex], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint sum = 0u;
    for (uint e = 0u; e < a.experts; ++e) {
      plan->offsets[e] = sum;
      sum += atomic_load_explicit(&hist[e], memory_order_relaxed);
    }
    plan->offsets[a.experts] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.experts) atomic_store_explicit(&hist[tid], plan->offsets[tid], memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < a.slots; s += 512u) {
    const uint ex = routes[s];
    if (ex < a.experts) {
      const uint c = atomic_fetch_add_explicit(&hist[ex], 1u, memory_order_relaxed);
      plan->order[c] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0u) return;
  uint n64 = 0u, n32 = 0u, n16 = 0u;
  for (uint e = 0u; e < a.experts; ++e) {
    const uint count = plan->offsets[e + 1u] - plan->offsets[e];
    if (count == 0u) continue;
    const uint q = count / 32u, rem = count - q * 32u;
    n32 += q;
    if (rem > 16u) n32 += 1u;
    else if (rem > 0u) n16 += 1u;
  }
  plan->counts[0] = n64; plan->counts[1] = n32; plan->counts[2] = n16;
  const uint seg32 = n64, seg16 = n64 + n32;
  const uint a32base = n64 * 64u, a16base = a32base + n32 * 32u;
  uint c32 = 0u, c16 = 0u, a32 = 0u, a16 = 0u;
  for (uint e = 0u; e < a.experts; ++e) {
    const uint base = plan->offsets[e];
    const uint count = plan->offsets[e + 1u] - base;
    if (count == 0u) continue;
    const uint q = count / 32u, rem = count - q * 32u;
    for (uint t = 0u; t < q; ++t) {
      TfOzakiMoeTile t32;
      t32.expert_id = e; t32.slot_start = base + t * 32u; t32.tile_rows = 32u; t32.x_rot_tile_idx = a32base + a32;
      plan->flat[seg32 + c32] = t32;
      for (uint b = 0u; b < 2u; ++b) plan->tile_of_block[((a32base + a32) >> 4u) + b] = seg32 + c32;
      c32 += 1u; a32 += 32u;
    }
    if (rem > 16u) {
      TfOzakiMoeTile t32;
      t32.expert_id = e; t32.slot_start = base + q * 32u; t32.tile_rows = rem; t32.x_rot_tile_idx = a32base + a32;
      plan->flat[seg32 + c32] = t32;
      for (uint b = 0u; b < 2u; ++b) plan->tile_of_block[((a32base + a32) >> 4u) + b] = seg32 + c32;
      c32 += 1u; a32 += 32u;
    } else if (rem > 0u) {
      TfOzakiMoeTile t16;
      t16.expert_id = e; t16.slot_start = base + q * 32u; t16.tile_rows = rem; t16.x_rot_tile_idx = a16base + a16;
      plan->flat[seg16 + c16] = t16;
      plan->tile_of_block[(a16base + a16) >> 4u] = seg16 + c16;
      c16 += 1u; a16 += 16u;
    }
  }
  const uint total_tiles = n64 + n32 + n16;
  const uint total_rows = a16base + a16;
  plan->total_tiles = total_tiles;
  plan->total_rows = total_rows;
  plan->ind_rot[0] = total_rows;
  plan->ind_rot[1] = total_rows > 0u ? 1u : 0u;
  plan->ind_rot[2] = total_rows > 0u ? 1u : 0u;
  plan->ind_rot[3] = 0u;
}

template <uint B>
inline void tf_ozaki_moe_words(const device uchar* tile, uint lane, bool unaligned, thread uint (&ws)[B + 1u]) {
  const uint s = (lane & 7u) * B;
  if (!unaligned) {
    const device uint* q = reinterpret_cast<const device uint*>(tile);
    for (uint j = 0u; j < B; ++j) ws[1u + j] = q[s + j];
  } else {
    const device ushort* q = reinterpret_cast<const device ushort*>(tile);
    for (uint j = 0u; j < B; ++j) ws[1u + j] = uint(q[2u * (s + j)]) | (uint(q[2u * (s + j) + 1u]) << 16u);
  }
  const uint prev = (lane & ~7u) | ((lane - 1u) & 7u);
  ws[0] = simd_shuffle(ws[B], ushort(prev));
}

inline void tf_ozaki_moe_words5(const device uchar* tile, uint lane, bool unaligned, thread uint (&ws)[4]) {
  const uint q = (lane & 7u) >> 1u;
  const uint wbase = q * 5u + ((lane & 1u) ? 2u : 0u);
  uint w0, w1, w2;
  if (!unaligned) {
    const device uint* p = reinterpret_cast<const device uint*>(tile);
    w0 = p[wbase]; w1 = p[wbase + 1u]; w2 = p[wbase + 2u];
  } else {
    const device ushort* p = reinterpret_cast<const device ushort*>(tile);
    w0 = uint(p[2u * wbase]) | (uint(p[2u * wbase + 1u]) << 16u);
    w1 = uint(p[2u * (wbase + 1u)]) | (uint(p[2u * (wbase + 1u) + 1u]) << 16u);
    w2 = uint(p[2u * (wbase + 2u)]) | (uint(p[2u * (wbase + 2u) + 1u]) << 16u);
  }
  const uint prev = (lane & ~7u) | ((lane - 1u) & 7u);
  const uint prev_w2 = simd_shuffle(w2, ushort(prev));
  if ((lane & 1u) == 0u) {
    ws[0] = prev_w2; ws[1] = w0; ws[2] = w1; ws[3] = w2;
  } else {
    ws[0] = w0 >> 16u;
    ws[1] = (w0 << 16u) | (w1 >> 16u);
    ws[2] = (w1 << 16u) | (w2 >> 16u);
    ws[3] = w2 << 16u;
  }
}

template <uint H, uint M>
inline ushort tf_ozaki_moe_state(const thread uint (&ws)[(H == 5u ? 3u : (H / 2u)) + 1u]) {
  constexpr uint B = H == 5u ? 3u : H / 2u;
  constexpr uint bit = (H == 5u) ? (16u + ((5u * M + 4u + (M & 1u)) >> 1u)) : (16u + (M + 1u) * B);
  constexpr uint wi = bit >> 5u, off = bit & 31u;
  constexpr uint next = (off <= 16u) ? wi : (wi + 1u);
  constexpr uint left = (off <= 16u) ? 0u : (off - 16u);
  constexpr uint right = (off <= 16u) ? (16u - off) : (48u - off);
  return (off <= 16u) ? ushort(ws[wi] >> right) : ushort((ws[wi] << left) | (ws[next] >> right));
}

inline void tf_ozaki_moe_finish_row(const device TfOzakiMoePlan* plan, device int* ex, device uchar* need,
                                    device half* A_b2, device long* row_sum, device atomic_uint* lossy,
                                    constant TfOzakiMoeRotArgs& r, constant TfOzakiEncodeArgs& a,
                                    uint row, uint tid, uint sg, uint lane,
                                    threadgroup half* xr, threadgroup float* red,
                                    threadgroup float* red_lsb, threadgroup float* red_bad,
                                    threadgroup int* red_sum) {
  (void)plan;
  const uint k = r.k;
  const ulong plane = ulong(a.rows) * ulong(a.k), row_base = ulong(row) * ulong(a.k);
  float local = 0.0f, local_lsb = 100.0f;
  for (uint base = tid * 4u; base < k; base += 512u) {
    for (uint j = 0u; j < 4u; ++j) {
      const half h = xr[base + j];
      const float av = fabs(float(h));
      local = (av != av || av > local) ? av : local;
      if (h != half(0.0f)) local_lsb = min(local_lsb, float(tf_ozaki_half_lsb_exp(h)));
    }
  }
  const bool lane_bad = !isfinite(local);
  local = simd_max(local);
  const bool sg_bad = simd_any(lane_bad);
  if (sg_bad) local = NAN;
  local_lsb = simd_min(local_lsb);
  if (lane == 0u) { red[sg] = local; red_lsb[sg] = local_lsb; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool bad = !isfinite(red[0]) || !isfinite(red[1]) || !isfinite(red[2]) || !isfinite(red[3]);
  const float amax = bad ? NAN : max(max(red[0], red[1]), max(red[2], red[3]));
  if (!isfinite(amax)) {
    if (tid == 0u) {
      ex[row] = 0x7fffffff;
      need[row] = 2u;
      row_sum[row] = 0;
      atomic_store_explicit(&lossy[0], a.epoch, memory_order_relaxed);
      atomic_fetch_add_explicit(&lossy[1], 1u, memory_order_relaxed);
    }
    for (uint base = tid * 4u; base < k; base += 512u) {
      *reinterpret_cast<device half4*>(A_b2 + row_base + base) = half4(0.0f);
      *reinterpret_cast<device half4*>(A_b2 + plane + row_base + base) = half4(0.0f);
      *reinterpret_cast<device half4*>(A_b2 + 2ul * plane + row_base + base) = half4(0.0f);
      if (r.save_xr != 0u) {
        *reinterpret_cast<device half4*>(A_b2 + 3ul * plane + row_base + base) =
            half4(xr[base], xr[base + 1u], xr[base + 2u], xr[base + 3u]);
      }
    }
    return;
  }
  const int e = tf_ozaki_ceil_log2_pos(amax);
  const int min_lsb = int(min(min(red_lsb[0], red_lsb[1]), min(red_lsb[2], red_lsb[3])));
  const int raw_min_exact = (min_lsb >= 100) ? 0 : e - min_lsb;
  const int bx = min(max(raw_min_exact, 0), 30);
  const uint chunks = 2u + (bx > 21 ? 1u : 0u);
  const float sv = exp2(float(bx - e));
  long local_sum = 0;
  bool lane_lossy = false;
  for (uint base = tid * 4u; base < k; base += 512u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float s = float(xr[base + j]) * sv;
      const bool lossy_coord = (trunc(s) != s) || (raw_min_exact > 30);
      lane_lossy = lane_lossy || lossy_coord;
      const int X = int(round(s));
      local_sum += long(X);
    }
  }
  const bool any_lossy = simd_any(lane_lossy);
  int c0 = int(uint(local_sum) & 0xFFFFu);
  int c1 = int(uint(local_sum >> 16) & 0xFFFFu);
  int c2 = int(local_sum >> 32);
  c0 = simd_sum(c0);
  c1 = simd_sum(c1);
  c2 = simd_sum(c2);
  if (lane == 0u) {
    red_sum[sg * 3u + 0u] = c0;
    red_sum[sg * 3u + 1u] = c1;
    red_sum[sg * 3u + 2u] = c2;
    red_bad[sg] = any_lossy ? 1.0f : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool row_lossy = red_bad[0] != 0.0f || red_bad[1] != 0.0f || red_bad[2] != 0.0f || red_bad[3] != 0.0f;
  if (tid == 0u) {
    if (row_lossy) {
      need[row] = 2u;
      ex[row] = 0x7fffffff;
      row_sum[row] = 0;
      atomic_store_explicit(&lossy[0], a.epoch, memory_order_relaxed);
      atomic_fetch_add_explicit(&lossy[1], 1u, memory_order_relaxed);
    } else {
      long total = 0;
      for (uint s = 0u; s < 4u; ++s) {
        total += long(red_sum[s * 3u + 0u]) + (long(red_sum[s * 3u + 1u]) << 16) +
                 (long(red_sum[s * 3u + 2u]) << 32);
      }
      need[row] = uchar(chunks);
      ex[row] = e - (bx - 30);
      row_sum[row] = total;
    }
  }
  if (row_lossy) {
    for (uint base = tid * 4u; base < k; base += 512u) {
      *reinterpret_cast<device half4*>(A_b2 + row_base + base) = half4(0.0f);
      *reinterpret_cast<device half4*>(A_b2 + plane + row_base + base) = half4(0.0f);
      *reinterpret_cast<device half4*>(A_b2 + 2ul * plane + row_base + base) = half4(0.0f);
      if (r.save_xr != 0u) {
        *reinterpret_cast<device half4*>(A_b2 + 3ul * plane + row_base + base) =
            half4(xr[base], xr[base + 1u], xr[base + 2u], xr[base + 3u]);
      }
    }
    return;
  }
  for (uint base = tid * 4u; base < k; base += 512u) {
    int X[4];
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) X[j] = int(round(float(xr[base + j]) * sv));
    half p0[4], p1[4];
    int x1[4], p2[4];
    for (uint j = 0u; j < 4u; ++j) {
      const int q1 = (X[j] + 1024) >> 11;
      const int x0 = X[j] - (q1 << 11);
      x1[j] = q1;
      p0[j] = half(x0);
      if (chunks >= 3u) {
        const int q2 = (q1 + 1024) >> 11;
        x1[j] = q1 - (q2 << 11);
        p2[j] = q2;
      }
    }
    for (uint j = 0u; j < 4u; ++j) p1[j] = half(x1[j]);
    *reinterpret_cast<device half4*>(A_b2 + row_base + base) = half4(p0[0], p0[1], p0[2], p0[3]);
    if (chunks >= 3u) {
      *reinterpret_cast<device half4*>(A_b2 + 2ul * plane + row_base + base) =
          half4(half(p2[0]), half(p2[1]), half(p2[2]), half(p2[3]));
    }
    *reinterpret_cast<device half4*>(A_b2 + plane + row_base + base) = half4(p1[0], p1[1], p1[2], p1[3]);
  }
}

template <uint KMAX>
inline void tf_ozaki_moe_rot_enc_impl(const device ushort* x, const device TfExl3Expert* desc,
                                      const device TfOzakiMoePlan* plan, device int* ex,
                                      device uchar* need, device half* A_b2, device long* row_sum,
                                      device atomic_uint* lossy,
                                      constant TfOzakiMoeRotArgs& r, constant TfOzakiEncodeArgs& a,
                                      uint row, uint tid, uint sg, uint lane,
                                      threadgroup half* xr, threadgroup float* red,
                                      threadgroup float* red_lsb, threadgroup float* red_bad,
                                      threadgroup int* red_sum) {
  if (row >= plan->total_rows) return;
  const uint tile_idx = plan->tile_of_block[row >> 4u];
  const TfOzakiMoeTile tile = plan->flat[tile_idx];
  const uint rr = row - tile.x_rot_tile_idx;
  if (rr >= tile.tile_rows) return;
  const uint slot = plan->order[tile.slot_start + rr];
  const uint src = (r.per_slot_x != 0u) ? slot : (slot / r.picks);
  const TfExl3Expert d = desc[tile.expert_id];
  const uint k = r.k;
  for (uint base = sg * 128u; base < k; base += 4u * 128u) {
    float v[4];
    for (uint q = 0u; q < 4u; ++q) {
      const uint at = base + lane + 32u * q;
      const uint xb = uint(x[ulong(src) * ulong(r.x_stride) + at]) << 16u;
      v[q] = as_type<float>(xb) * tf_exl3_to_scale(d.su, at, d.su_signs);
    }
    tf_exl3_to_hadamard(v, lane);
    for (uint q = 0u; q < 4u; ++q) xr[base + lane + 32u * q] = half(v[q] * 0.08838834764831845f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_ozaki_moe_finish_row(plan, ex, need, A_b2, row_sum, lossy, r, a, row, tid, sg, lane, xr, red, red_lsb, red_bad, red_sum);
}

#define TF_OZAKI_MOE_ROT_ENC(NAME, KMAX)                                                                           \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device ushort* x [[buffer(0)]], const device TfExl3Expert* desc [[buffer(1)]],                         \
      const device TfOzakiMoePlan* plan [[buffer(2)]], device int* ex [[buffer(3)]],                               \
      device uchar* need [[buffer(4)]], device half* A_b2 [[buffer(5)]], device long* row_sum [[buffer(6)]],       \
      constant TfOzakiMoeRotArgs& r [[buffer(7)]], constant TfOzakiEncodeArgs& a [[buffer(8)]],                    \
      device atomic_uint* lossy [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],                          \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]]) {                                                                   \
    threadgroup half xr[KMAX];                                                                                     \
    threadgroup float red[4];                                                                                      \
    threadgroup float red_lsb[4];                                                                                  \
    threadgroup float red_bad[4];                                                                                  \
    threadgroup int red_sum[12];                                                                                   \
    tf_ozaki_moe_rot_enc_impl<KMAX>(x, desc, plan, ex, need, A_b2, row_sum, lossy, r, a, tg.x, tid, sg, lane,      \
                                    xr, red, red_lsb, red_bad, red_sum);                                           \
  }
TF_OZAKI_MOE_ROT_ENC(tf_ozaki_moe_rot_enc_x_5120, 5120u)
#undef TF_OZAKI_MOE_ROT_ENC

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ozaki_moe_tile_need(
    const device TfOzakiMoePlan* plan [[buffer(0)]], const device uchar* need [[buffer(1)]],
    device uchar* tile_need [[buffer(2)]], device TfOzakiMoeDispatch* disp [[buffer(3)]],
    device half* A_b2 [[buffer(4)]], constant TfOzakiMoeTileNeedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uchar tn_tg[TF_OZAKI_MOE_TILES];
  const uint total = plan->total_tiles;
  const ulong plane = ulong(a.xrot_rows) * ulong(a.k);
  for (uint ti = tid; ti < total; ti += 256u) {
    const TfOzakiMoeTile tile = plan->flat[ti];
    uint nv = 0u;
    for (uint r = 0u; r < tile.tile_rows; ++r) nv = max(nv, uint(need[tile.x_rot_tile_idx + r]));
    tn_tg[ti] = uchar(nv);
    tile_need[ti] = uchar(nv);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 3u) {
    const uint cls = tid;
    const uint start = (cls == 0u) ? 0u : (cls == 1u ? plan->counts[0] : (plan->counts[0] + plan->counts[1]));
    const uint cnt = plan->counts[cls];
    const uint base = cls * TF_OZAKI_MOE_TILES;
    uint fc = 0u, hc = 0u;
    for (uint i = 0u; i < cnt; ++i) {
      const uint ti = start + i;
      const uint nv = uint(tn_tg[ti]);
      if (nv == 2u) disp->fast_list[base + fc++] = ti;
      else if (nv == 3u) disp->high_list[base + hc++] = ti;
    }
    disp->ind_fast[cls][0] = fc > 0u ? a.n64 : 0u;
    disp->ind_fast[cls][1] = fc;
    disp->ind_fast[cls][2] = fc > 0u ? 1u : 0u;
    disp->ind_fast[cls][3] = 0u;
    disp->ind_high[cls][0] = hc > 0u ? a.n64 : 0u;
    disp->ind_high[cls][1] = hc;
    disp->ind_high[cls][2] = hc > 0u ? 1u : 0u;
    disp->ind_high[cls][3] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint cls = 0u; cls < 3u; ++cls) {
    const uint hc = disp->ind_high[cls][1];
    if (hc == 0u) continue;
    const uint base = cls * TF_OZAKI_MOE_TILES;
    for (uint i = 0u; i < hc; ++i) {
      const TfOzakiMoeTile tile = plan->flat[disp->high_list[base + i]];
      for (uint r = 0u; r < tile.tile_rows; ++r) {
        const uint row = tile.x_rot_tile_idx + r;
        if (uint(need[row]) < 3u) {
          const ulong rb = 2ul * plane + ulong(row) * ulong(a.k);
          for (uint kk = tid; kk < a.k; kk += 256u) A_b2[rb + kk] = half(0.0f);
        }
      }
    }
  }
}

// Zero-sync per-row GPU int96/non-finite fixup for B2 MoE (exits immediately when lossy[0] != epoch).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ozaki_moe_fixup_b2(
    const device ushort* x [[buffer(0)]], const device TfExl3Expert* desc [[buffer(1)]],
    const device TfOzakiMoePlan* plan [[buffer(2)]], const device int* ex [[buffer(3)]],
    const device half* A_b2 [[buffer(4)]], device float* sums [[buffer(5)]],
    const device uint* lossy [[buffer(6)]], const device int* mul1_w_int [[buffer(7)]],
    constant TfOzakiMoeFixArgs& f [[buffer(8)]], constant TfOzakiMoeGemmArgs& g [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  if (lossy[0] != f.epoch) return;
  threadgroup half xr[5120];
  threadgroup float red[4];
  const uint col = tg.x * 128u + tid;
  if (col >= f.n) return;
  const uint nc = col & 15u;
  const ulong plane = ulong(g.xrot_rows) * ulong(f.k);
  const uint total = plan->total_tiles;
  for (uint ti = tg.y; ti < total; ti += f.tile_stride) {
    const TfOzakiMoeTile tile = plan->flat[ti];
    const TfExl3Expert d = desc[tile.expert_id];
    const device uchar* col_tiles = d.trellis + ulong(col >> 4u) * d.tile_n_stride;
    for (uint rr = 0u; rr < tile.tile_rows; ++rr) {
      const uint row = tile.x_rot_tile_idx + rr;
      if (ex[row] != 0x7fffffff) continue;
      const uint slot = plan->order[tile.slot_start + rr];
      if (f.use_xr_save != 0u) {
        const ulong base_xr = 3ul * plane + ulong(row) * ulong(f.k);
        for (uint kk = tid; kk < f.k; kk += 128u) xr[kk] = A_b2[base_xr + kk];
      } else {
        const uint src = (f.per_slot_x != 0u) ? slot : (slot / f.picks);
        for (uint kb0 = sg * 128u; kb0 < f.k; kb0 += 4u * 128u) {
          float v[4];
          for (uint q = 0u; q < 4u; ++q) {
            const uint at = kb0 + lane + 32u * q;
            v[q] = as_type<float>(uint(x[ulong(src) * ulong(f.x_stride) + at]) << 16u) *
                   tf_exl3_to_scale(d.su, at, d.su_signs);
          }
          tf_exl3_to_hadamard(v, lane);
          for (uint q = 0u; q < 4u; ++q) xr[kb0 + lane + 32u * q] = half(v[q] * 0.08838834764831845f);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float local = 0.0f;
      for (uint kk = tid; kk < f.k; kk += 128u) {
        const float av = fabs(float(xr[kk]));
        local = (av != av || av > local) ? av : local;
      }
      const bool lane_bad = !isfinite(local);
      local = simd_max(local);
      const bool sg_bad = simd_any(lane_bad);
      if (sg_bad) local = NAN;
      if (lane == 0u) red[sg] = local;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const bool bad = !isfinite(red[0]) || !isfinite(red[1]) || !isfinite(red[2]) || !isfinite(red[3]);
      float out_s;
      if (!bad) {
        uint lo = 0u, mid = 0u;
        int hi = 0;
        for (uint kk = 0u; kk < f.k; ++kk) {
          const device uchar* ct = col_tiles + ulong(kk >> 4u) * d.tile_k_stride;
          const ushort st = tf_ozaki_state_at(ct, d.halves, kk & 15u, nc);
          const long xq = long(ldexp(float(xr[kk]), 24));
          tf_ozaki_int96_add(lo, mid, hi, xq * long(mul1_w_int[tf_ozaki_mul1_sum(st)]));
        }
        out_s = tf_ozaki_int96_to_f32_rne(lo, mid, hi);
      } else {
        float acc = 0.0f;
        for (uint kk = 0u; kk < f.k; ++kk) {
          const device uchar* ct = col_tiles + ulong(kk >> 4u) * d.tile_k_stride;
          const ushort st = tf_ozaki_state_at(ct, d.halves, kk & 15u, nc);
          acc = fma(float(xr[kk]), float(tf_ozaki_mul1_f16(st)), acc);
        }
        out_s = acc;
      }
      sums[ulong(f.row_offset + slot) * ulong(f.n) + ulong(col)] = out_s;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

#endif
