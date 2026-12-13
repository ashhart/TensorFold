// Exact 65,536-state factored 2-pass tail-biting Viterbi solver, codebook LUT builder, and EXL3 circular bit-packer.
#include <metal_stdlib>
using namespace metal;

struct TfExl3qViterbiArgs {
  uint n;               // Full matrix column count N (row stride of w_in and w_hat).
  uint strip_row;       // Strip start row in w_in, or 0xFFFFFFFFu for multi-strip linear indexing via trellis_base+tg.
  uint hat_row;         // Starting row offset in w_hat (ignored in multi-strip mode, where hat_row = tk * 16).
  uint tile_n_start;    // First 16-col tile index in single-strip mode (ignored in multi-strip mode).
  uint batch_tiles;     // Number of tiles in this dispatch (1 threadgroup per tile).
  uint halves;          // Width.halves in 2..16 (odd 3, 5, 7 for mul1 half-bit widths).
  uint q_stride;        // Unpacked predecessor count per step: 1u << (16u - min_k).
  uint trellis_base;    // Starting flat tile index in trellis_out (also linear tile base in multi-strip mode).
  uint write_deq;       // Non-zero to scatter dequantized FP32 values into w_hat.
  uint codebook;        // 0 = inst3, 1 = mcg, 2 = mul1.
  uint pred_pack_shift; // 2 = 2-bit (max_k <= 2), 1 = 4-bit (max_k <= 4), 0 = 8-bit (max_k > 4).
  uint flags;           // Bit 0 = use row_weights[row_base + p_row], pads struct to 48 bytes.
};

// Exact EXL3 codebook arithmetic with a single FP16 round per state, bit-identical to exl3_format.zig.
template <uint Cb>
inline half tf_exl3q_value_cb(ushort state) {
  uint x = uint(state) * (Cb == 2u ? 0x83DCD12Du : Cb == 1u ? 0xCBAC1FEDu : 89226354u);
  if (Cb == 2u) {
    const uint h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
    return half(fma(float(h), float(as_type<half>(ushort(0x1EEEu))), float(as_type<half>(ushort(0xC931u)))));
  }
  if (Cb == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16))));
}

inline half tf_exl3q_value(ushort state, uint codebook) {
  if (codebook == 2u) return tf_exl3q_value_cb<2u>(state);
  if (codebook == 1u) return tf_exl3q_value_cb<1u>(state);
  return tf_exl3q_value_cb<0u>(state);
}

inline uint tf_exl3q_step_bits(uint halves, uint p) {
  return (halves & 1u) ? (((halves - 1u) >> 1) + (p & 1u)) : (halves >> 1);
}

// Builds the 65,536-entry FP32 codebook LUT (0 = inst3, 1 = mcg, 2 = mul1). Grid: (256, 1, 1), TG: (256, 1, 1).
kernel void tf_exl3q_build_lut(device float* lut [[buffer(0)]],
                               constant uint& codebook [[buffer(1)]],
                               uint tid [[thread_position_in_grid]]) {
  if (tid < 65536u) {
    lut[tid] = float(tf_exl3q_value(ushort(tid), codebook));
  }
}

// Packs per-lane best_u into sub-byte or byte pred_row across the simdgroup.
inline void tf_exl3q_store_pred(device uchar* pred_row, uint q_base, uint lane, uint best_u, uint pred_pack_shift) {
  if (pred_pack_shift == 2u) {
    const uint u1 = simd_shuffle_down(best_u, 1u);
    const uint u2 = simd_shuffle_down(best_u, 2u);
    const uint u3 = simd_shuffle_down(best_u, 3u);
    if ((lane & 3u) == 0u) {
      const uint packed = (best_u & 3u) | ((u1 & 3u) << 2) | ((u2 & 3u) << 4) | ((u3 & 3u) << 6);
      pred_row[(q_base + lane) >> 2] = uchar(packed);
    }
  } else if (pred_pack_shift == 1u) {
    const uint u1 = simd_shuffle_down(best_u, 1u);
    if ((lane & 1u) == 0u) {
      pred_row[(q_base + lane) >> 1] = uchar((best_u & 0xFu) | ((u1 & 0xFu) << 4));
    }
  } else {
    pred_row[q_base + lane] = uchar(best_u);
  }
}

// One factored O(2^16) Viterbi step templated on DP cost storage type (half or float) and codebook.
template <typename CostT, bool RecordPred, uint Cb>
inline float tf_exl3q_dp_step_cb(const device CostT* cur,
                                 device CostT* nxt,
                                 device uchar* pred_row,
                                 float target,
                                 float sqrt_w,
                                 float prev_min,
                                 uint k,
                                 uint pred_pack_shift,
                                 uint sg,
                                 uint lane) {
  const uint q_count = 1u << (16u - k);
  const uint branch = 1u << k;
  const float abs_t = fabs(target);
  const float ob = (sizeof(CostT) == 2 && abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f) * sqrt_w * sqrt_w) : 0.0f;
  const float neg_sw = -sqrt_w;
  const float sw_t = target * sqrt_w;
  float local_min = INFINITY;

  for (uint q_group = 0u; q_group < q_count; q_group += 256u) {
    const uint q_base = q_group + sg * 32u;
    const uint q = q_base + lane;
    CostT best_raw = CostT(INFINITY);
    float best_cost;
    if (RecordPred) {
      uint best_u = 0u;
      for (uint u = 0u; u < branch; ++u) {
        const CostT c = cur[q + u * q_count];
        if (c < best_raw) {
          best_raw = c;
          best_u = u;
        }
      }
      tf_exl3q_store_pred(pred_row, q_base, lane, best_u, pred_pack_shift);
      best_cost = float(best_raw);
      if (best_cost < INFINITY) best_cost -= prev_min;
    } else {
      for (uint u = 0u; u < branch; ++u) {
        best_raw = fmin(best_raw, cur[q + u * q_count]);
      }
      best_cost = float(best_raw) - prev_min;
    }

    const uint s_base = q_base << k;
    for (uint m = 0u; m < branch; ++m) {
      const uint offset = (m << 5) + lane;
      const uint s = s_base + offset;
      const uint src_lane = offset >> k;
      const float bc = simd_shuffle(best_cost, ushort(src_lane));
      const float diff = fma(float(tf_exl3q_value_cb<Cb>(ushort(s))), neg_sw, sw_t);
      const float total = fma(diff, diff, bc) - ob;
      if (sizeof(CostT) == 2) {
        const half h_stored = (total < INFINITY) ? half(fmin(total, 60000.0f)) : half(INFINITY);
        nxt[s] = CostT(h_stored);
        local_min = fmin(local_min, float(h_stored));
      } else {
        nxt[s] = CostT(total);
        local_min = fmin(local_min, total);
      }
    }
  }
  return local_min;
}

template <typename CostT, bool RecordPred>
inline float tf_exl3q_dp_step(const device CostT* cur,
                              device CostT* nxt,
                              device uchar* pred_row,
                              float target,
                              float sqrt_w,
                              float prev_min,
                              uint k,
                              uint codebook,
                              uint pred_pack_shift,
                              uint sg,
                              uint lane) {
  if (codebook == 2u) {
    return tf_exl3q_dp_step_cb<CostT, RecordPred, 2u>(
        cur, nxt, pred_row, target, sqrt_w, prev_min, k, pred_pack_shift, sg, lane);
  }
  if (codebook == 1u) {
    return tf_exl3q_dp_step_cb<CostT, RecordPred, 1u>(
        cur, nxt, pred_row, target, sqrt_w, prev_min, k, pred_pack_shift, sg, lane);
  }
  return tf_exl3q_dp_step_cb<CostT, RecordPred, 0u>(
      cur, nxt, pred_row, target, sqrt_w, prev_min, k, pred_pack_shift, sg, lane);
}

// Shared 2-pass tail-biting 65,536-state Viterbi implementation parameterized by DP cost type (half or float).
template <typename CostT>
inline void tf_exl3q_viterbi_impl(const device float* w_in,
                                  device float* w_hat,
                                  device short* trellis_out,
                                  device CostT* cost_a_buf,
                                  device CostT* cost_b_buf,
                                  device uchar* pred_buf,
                                  constant TfExl3qViterbiArgs& a,
                                  const device float* row_weights,
                                  uint tid,
                                  uint lane,
                                  uint sg,
                                  uint tg,
                                  threadgroup float* tg_target,
                                  threadgroup float* tg_row_sw,
                                  threadgroup float* tg_sg_min,
                                  threadgroup float* tg_val,
                                  threadgroup uint* tg_idx,
                                  threadgroup ushort* tg_emitted,
                                  threadgroup uint* tg_words32) {
  if (tg >= a.batch_tiles) return;

  // Resolve tile coordinates: single-strip LDLQ mode or multi-strip linear batching (strip_row == 0xFFFFFFFFu).
  const uint trellis_idx = a.trellis_base + tg;
  uint row_base;
  uint hat_row_base;
  uint col_base;
  if (a.strip_row == 0xFFFFFFFFu) {
    const uint tiles_n = a.n >> 4;
    const uint tk = trellis_idx / tiles_n;
    const uint tn = trellis_idx - tk * tiles_n;
    row_base = tk << 4;
    hat_row_base = row_base;
    col_base = tn << 4;
  } else {
    row_base = a.strip_row;
    hat_row_base = a.hat_row;
    col_base = (a.tile_n_start + tg) << 4;
  }

  // Gather this tile's 256 targets into EXL3 stream order using exact tilePlacement.
  const uint pl = tid >> 3;
  const uint pj = tid & 7u;
  const uint p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
  const uint p_col = (pl >> 2) + 8u * (pj >> 2);
  tg_target[tid] = w_in[ulong(row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)];
  if (tid < 16u) {
    tg_row_sw[tid] = (a.flags & 1u) ? sqrt(clamp(row_weights[row_base + tid], 0.25f, 4.0f)) : 1.0f;
  }

  const uint q_stride_bytes = a.q_stride >> a.pred_pack_shift;
  device CostT* cost_a = cost_a_buf + ulong(tg) * 65536ul;
  device CostT* cost_b = cost_b_buf + ulong(tg) * 65536ul;
  device uchar* pred_tile = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);

  // Pass 1 warm-tail: 128 steps (p=128..255) for FP16 <=4b, 64 steps (p=192..255) for FP32 >4b.
  for (uint s = tid; s < 65536u; s += 256u) {
    cost_a[s] = CostT(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  device CostT* cur = cost_a;
  device CostT* nxt = cost_b;
  float prev_min = 0.0f;
  const uint p_start = (sizeof(CostT) == 2) ? 128u : 192u;
  for (uint p = p_start; p < 256u; ++p) {
    const uint k = tf_exl3q_step_bits(a.halves, p);
    const uint pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
    const float lmin = tf_exl3q_dp_step<CostT, false>(
        cur, nxt, pred_tile, tg_target[p], tg_row_sw[pr], prev_min, k, a.codebook, a.pred_pack_shift, sg, lane);
    const float smin = simd_min(lmin);
    const uint slot = (p & 1u) * 8u;
    if (lane == 0u) tg_sg_min[slot + sg] = smin;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float step_min = tg_sg_min[slot];
    for (uint i = 1u; i < 8u; ++i) step_min = fmin(step_min, tg_sg_min[slot + i]);
    prev_min = isfinite(step_min) ? step_min : 0.0f;
    device CostT* tmp = cur;
    cur = nxt;
    nxt = tmp;
  }

  // Deterministic argmin over final Pass 1 costs (smallest state index wins ties).
  CostT t_best = CostT(INFINITY);
  uint t_arg = 0u;
  for (uint s = tid; s < 65536u; s += 256u) {
    const CostT c = cur[s];
    if (c < t_best) {
      t_best = c;
      t_arg = s;
    }
  }
  tg_val[tid] = float(t_best);
  tg_idx[tid] = t_arg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128u; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const float ov = tg_val[tid + stride];
      const uint oi = tg_idx[tid + stride];
      if (ov < tg_val[tid] || (ov == tg_val[tid] && oi < tg_idx[tid])) {
        tg_val[tid] = ov;
        tg_idx[tid] = oi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint anchor = tg_idx[0];

  // Pass 2 (tail-biting): pin s_init = anchor and record packed predecessor indices for exact cyclic closure.
  for (uint s = tid; s < 65536u; s += 256u) {
    cost_a[s] = (s == anchor) ? CostT(0.0f) : CostT(INFINITY);
  }
  threadgroup_barrier(mem_flags::mem_device);

  cur = cost_a;
  nxt = cost_b;
  prev_min = 0.0f;
  for (uint p = 0u; p < 256u; ++p) {
    const uint k = tf_exl3q_step_bits(a.halves, p);
    device uchar* pred_row = pred_tile + ulong(p) * ulong(q_stride_bytes);
    const uint pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
    const float lmin = tf_exl3q_dp_step<CostT, true>(
        cur, nxt, pred_row, tg_target[p], tg_row_sw[pr], prev_min, k, a.codebook, a.pred_pack_shift, sg, lane);
    const float smin = simd_min(lmin);
    const uint slot = (p & 1u) * 8u;
    if (lane == 0u) tg_sg_min[slot + sg] = smin;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float step_min = tg_sg_min[slot];
    for (uint i = 1u; i < 8u; ++i) step_min = fmin(step_min, tg_sg_min[slot + i]);
    prev_min = isfinite(step_min) ? step_min : 0.0f;
    device CostT* tmp = cur;
    cur = nxt;
    nxt = tmp;
  }

  // Thread 0 traces back from anchor and packs emitted bit chunks into circular MSB-first int16 words.
  if (tid == 0u) {
    uint state = anchor;
    for (uint rev = 0u; rev < 256u; ++rev) {
      const uint step = 255u - rev;
      const uint k = tf_exl3q_step_bits(a.halves, step);
      const uint mask = (1u << k) - 1u;
      const uint q = state >> k;
      tg_emitted[step] = ushort(state & mask);
      if (a.write_deq != 0u) tg_val[step] = float(tf_exl3q_value(ushort(state), a.codebook));
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (q >> a.pred_pack_shift)];
      uint u;
      if (a.pred_pack_shift == 2u) {
        u = uint((pb >> ((q & 3u) << 1)) & 3u);
      } else if (a.pred_pack_shift == 1u) {
        u = uint((pb >> ((q & 1u) << 2)) & 0xFu);
      } else {
        u = uint(pb);
      }
      state = q | (u << (16u - k));
    }

    const uint n_u32 = a.halves * 4u;
    for (uint i = 0u; i < n_u32; ++i) tg_words32[i] = 0u;
    uint bit_pos = 0u;
    for (uint p = 0u; p < 256u; ++p) {
      const uint k = tf_exl3q_step_bits(a.halves, p);
      const uint chunk = uint(tg_emitted[p]) & ((1u << k) - 1u);
      for (uint b = 0u; b < k; ++b) {
        const uint bit = (chunk >> (k - 1u - b)) & 1u;
        const uint wi = bit_pos >> 5;
        const uint shift = 31u - (bit_pos & 31u);
        tg_words32[wi] |= bit << shift;
        bit_pos += 1u;
      }
    }
    const ulong out_base = ulong(trellis_idx) * ulong(a.halves * 8u);
    for (uint i = 0u; i < n_u32; ++i) {
      const uint w32 = tg_words32[i];
      trellis_out[out_base + 2ul * i] = as_type<short>(ushort(w32 & 0xFFFFu));
      trellis_out[out_base + 2ul * i + 1ul] = as_type<short>(ushort(w32 >> 16));
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.write_deq != 0u) {
    w_hat[ulong(hat_row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)] = tg_val[tid];
  }
}

// Fast FP16 DP cost entry point (<= 4 bpw; 128 KiB/tile per cost buffer). Grid: (batch_tiles, 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_viterbi_tiles(
    const device float* w_in [[buffer(0)]],
    device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]],
    const device float* lut [[buffer(3)]],
    device half* cost_a_buf [[buffer(4)]],
    device half* cost_b_buf [[buffer(5)]],
    device uchar* pred_buf [[buffer(6)]],
    constant TfExl3qViterbiArgs& a [[buffer(7)]],
    const device float* row_weights [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  (void)lut;
  threadgroup float tg_target[256];
  threadgroup float tg_row_sw[16];
  threadgroup float tg_sg_min[16];
  threadgroup float tg_val[256];
  threadgroup uint tg_idx[256];
  threadgroup ushort tg_emitted[256];
  threadgroup uint tg_words32[64];
  tf_exl3q_viterbi_impl<half>(
      w_in, w_hat, trellis_out, cost_a_buf, cost_b_buf, pred_buf, a, row_weights, tid, lane, sg, tg,
      tg_target, tg_row_sw, tg_sg_min, tg_val, tg_idx, tg_emitted, tg_words32);
}

// Exact FP32 DP cost entry point (> 4 bpw; 256 KiB/tile per cost buffer). Grid: (batch_tiles, 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_viterbi_tiles_f32(
    const device float* w_in [[buffer(0)]],
    device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]],
    const device float* lut [[buffer(3)]],
    device float* cost_a_buf [[buffer(4)]],
    device float* cost_b_buf [[buffer(5)]],
    device uchar* pred_buf [[buffer(6)]],
    constant TfExl3qViterbiArgs& a [[buffer(7)]],
    const device float* row_weights [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  (void)lut;
  threadgroup float tg_target[256];
  threadgroup float tg_row_sw[16];
  threadgroup float tg_sg_min[16];
  threadgroup float tg_val[256];
  threadgroup uint tg_idx[256];
  threadgroup ushort tg_emitted[256];
  threadgroup uint tg_words32[64];
  tf_exl3q_viterbi_impl<float>(
      w_in, w_hat, trellis_out, cost_a_buf, cost_b_buf, pred_buf, a, row_weights, tid, lane, sg, tg,
      tg_target, tg_row_sw, tg_sg_min, tg_val, tg_idx, tg_emitted, tg_words32);
}
