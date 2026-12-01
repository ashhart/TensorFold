// GLM-5.3's expert jobs written on the GPU from the route: each picked expert over its rows, the shared one last.
#include <metal_stdlib>
#if __METAL_VERSION__ >= 310
#include <metal_simdgroup_matrix>
#endif
using namespace metal;

constant constexpr uint MAXH = 16, MAXR = 16, SHARED = 256;

// The trellis kernels' job (core/exlr8_job.zig's Job).
struct Job {
  uint k, blocks, base, in_scale;
  uint out_scale, out_sign, out_block, x_col;
  uint y_col, raw, members, count;
};

// One expert's tables on this Mac: per local half its width, first tile-run offset, channel and block scales.
struct ExpertDesc {
  uint gate_k[MAXH], gate_base[MAXH], gate_chan[MAXH], gate_block[MAXH];
  uint up_k[MAXH], up_base[MAXH], up_chan[MAXH], up_block[MAXH];
  uint down_k, down_base, down_suh, down_block;
};

struct JobsArgs {
  uint rows, halves, topk, slots;
  uint gu_cap, pad0, pad1, pad2;
};

// Jobs, member lists, per-slot tables and the two dispatches' threadgroup counts for one window.
kernel void glm_moe_jobs(const device int* lids [[buffer(0)]], const device int* lmem [[buffer(1)]],
                         const device int* lcount [[buffer(2)]], const device int* pick [[buffer(3)]],
                         const device float* wts [[buffer(4)]], const device ExpertDesc* ex [[buffer(5)]],
                         constant JobsArgs& a [[buffer(6)]], device Job* jobs [[buffer(7)]],
                         device uint* members [[buffer(8)]], device float* wts9 [[buffer(9)]],
                         device uint* sv9 [[buffer(10)]], device uint* suh9 [[buffer(11)]],
                         device uint* dispatch [[buffer(12)]], uint t [[thread_index_in_threadgroup]]) {
  const uint n = uint(lcount[0]), total = n + 1, loc = 128 * a.halves;
  for (uint p = t; p < a.rows * a.slots; p += 256) {
    const uint r = p / a.slots, k = p % a.slots;
    const uint e = k < a.topk ? uint(pick[r * a.topk + k]) : SHARED;
    wts9[p] = k < a.topk ? wts[r * a.topk + k] : 1.0f;
    sv9[p] = ex[e].down_block;
    suh9[p] = ex[e].down_suh;
  }
  for (uint i = t; i < total; i += 256) {
    const bool shared = i == n;
    const uint e = shared ? SHARED : uint(lids[i]);
    const device ExpertDesc& d = ex[e];
    // gate/up members read row r and write slot r * slots + k; down's read and write that slot
    const uint gm = i * 2 * MAXR, dm = gm + MAXR;
    uint cnt = 0;
    for (uint j = 0; j < (shared ? a.rows : MAXR); ++j) {
      uint r, p9;
      if (shared) {
        r = j;
        p9 = j * a.slots + a.slots - 1;
      } else {
        const int m = lmem[i * MAXR + j];
        if (m < 0) break;
        r = uint(m) / a.topk;
        p9 = r * a.slots + uint(m) % a.topk;
      }
      members[gm + cnt] = (r << 16) | p9;
      members[dm + cnt] = (p9 << 16) | p9;
      ++cnt;
    }
    for (uint h = 0; h < a.halves; ++h) {
      const uint c = 128 * h;
      jobs[i * 2 * a.halves + 2 * h] = Job{d.gate_k[h], 48, d.gate_base[h], d.gate_block[h], d.gate_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, c, 0, gm, cnt};
      jobs[i * 2 * a.halves + 2 * h + 1] = Job{d.up_k[h], 48, d.up_base[h], d.up_block[h], d.up_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, loc + c, 0, gm, cnt};
    }
    for (uint ob = 0; ob < 48; ++ob)
      jobs[a.gu_cap + i * 48 + ob] = Job{d.down_k, a.halves, d.down_base + ob * a.halves, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0, 128 * ob, 1, dm, cnt};
  }
  if (t == 0) {
    dispatch[0] = total * 2 * a.halves, dispatch[1] = 1, dispatch[2] = 1;
    dispatch[4] = total * 48, dispatch[5] = 1, dispatch[6] = 1;
  }
}

struct PromptJobsArgs {
  uint rows, halves, topk, slots;
  uint gu_cap, experts, pad0, pad1;
};

// A prompt window's expert jobs: each expert's rows in row order, tiles of 32 rows with their jobs and member lists.
kernel void glm_moe_jobs_prompt(const device int* pick [[buffer(0)]], const device float* wts [[buffer(1)]],
                                const device ExpertDesc* ex [[buffer(2)]], constant PromptJobsArgs& a [[buffer(3)]],
                                device Job* jobs [[buffer(4)]], device uint* members [[buffer(5)]],
                                device float* wts9 [[buffer(6)]], device uint* sv9 [[buffer(7)]],
                                device uint* suh9 [[buffer(8)]], device uint* dispatch [[buffer(9)]],
                                uint t [[thread_index_in_threadgroup]]) {
  threadgroup uint first[SHARED + 2];
  const uint loc = 128 * a.halves;
  for (uint p = t; p < a.rows * a.slots; p += 1024) {
    const uint r = p / a.slots, k = p % a.slots;
    const uint e = k < a.topk ? uint(pick[r * a.topk + k]) : SHARED;
    wts9[p] = k < a.topk ? wts[r * a.topk + k] : 1.0f;
    sv9[p] = ex[e].down_block;
    suh9[p] = ex[e].down_suh;
  }
  // each expert's rows, then the tiles before it
  for (uint e = t; e <= SHARED; e += 1024) {
    uint n = 0;
    if (e == SHARED) n = a.rows;
    else
      for (uint i = 0; i < a.rows * a.topk; ++i) n += uint(pick[i]) == e ? 1u : 0u;
    first[e + 1] = (n + 31) / 32;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    first[0] = 0;
    for (uint e = 0; e <= SHARED; ++e) first[e + 1] += first[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = t; e <= SHARED; e += 1024) {
    const uint tiles = first[e + 1] - first[e];
    if (tiles == 0) continue;
    uint n = 0;
    for (uint r = 0; r < a.rows; ++r) {
      uint k = a.slots - 1;
      if (e != SHARED) {
        k = a.topk;
        for (uint q = 0; q < a.topk; ++q)
          if (uint(pick[r * a.topk + q]) == e) k = q;
        if (k == a.topk) continue;
      }
      const uint p9 = r * a.slots + k, m = (first[e] + n / 32) * 64 + n % 32;
      members[m] = (r << 16) | p9;
      members[m + 32] = (p9 << 16) | p9;
      ++n;
    }
    const device ExpertDesc& d = ex[e];
    for (uint i = 0; i < tiles; ++i) {
      const uint tile = first[e] + i, cnt = min(32u, n - 32 * i), gm = tile * 64, dm = gm + 32;
      for (uint h = 0; h < a.halves; ++h) {
        const uint c = 128 * h;
        jobs[tile * 2 * a.halves + 2 * h] = Job{d.gate_k[h], 48, d.gate_base[h], d.gate_block[h], d.gate_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, c, 0, gm, cnt};
        jobs[tile * 2 * a.halves + 2 * h + 1] = Job{d.up_k[h], 48, d.up_base[h], d.up_block[h], d.up_chan[h], 0xFFFFFFFFu, 0xFFFFFFFFu, 0, loc + c, 0, gm, cnt};
      }
      for (uint ob = 0; ob < 48; ++ob)
        jobs[a.gu_cap + tile * 48 + ob] = Job{d.down_k, a.halves, d.down_base + ob * a.halves, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0, 128 * ob, 1, dm, cnt};
    }
  }
  if (t == 0) {
    const uint tiles = first[SHARED + 1];
    dispatch[0] = tiles * 2 * a.halves, dispatch[1] = 1, dispatch[2] = 1;
    dispatch[4] = tiles * 48, dispatch[5] = 1, dispatch[6] = 1;
  }
}

#if __METAL_VERSION__ >= 320
#define SP_COH_U1 const coherent(device) device uint*
#else
#define SP_COH_U1 const device uint*
#endif
constant constexpr uint SP_FLAG_STRIDE_U32 = 16u;

inline void sp_post_wait_peer(device atomic_uint* sync, device atomic_uint* flags, uint p, uint x, uint t) {
  if (t == 0u) {
    if (atomic_load_explicit(&sync[0], memory_order_relaxed) != x)
      atomic_store_explicit(&sync[0], x, memory_order_relaxed);
    uint polls = 0u;
    while (int(atomic_load_explicit(&flags[p * SP_FLAG_STRIDE_U32], memory_order_relaxed) - x) < 0)
      if (++polls > 400000000u) { atomic_fetch_add_explicit(&sync[16], 1u, memory_order_relaxed); break; }
  }
  threadgroup_barrier(mem_flags::mem_device);
}
inline uint sp_load_u1(SP_COH_U1 r_coh, device atomic_uint* r_at, ulong idx) {
#if __METAL_VERSION__ >= 320
  (void)r_at; return r_coh[idx];
#else
  (void)r_coh; return atomic_load_explicit(&r_at[idx], memory_order_relaxed);
#endif
}

struct SpAttnArgs {
  uint rows, slice, rank, tp_size;
  uint x, send_stride_u32, recv_slot_u32, slot_keys;
  uint slot, pos0, q_lora, proj_stride;
  uint wp_col, has_idx, need_idx, pad0;
};

// SP pack: rank's owned rows [rank*slice..) of (q_resid f16, cache bf16, idx_cache bf16, wp f32) -> peer send slots.
kernel void glm_sp_pack_attn(const device float2* q_resid [[buffer(0)]], const device uint* cache [[buffer(1)]],
                             const device uint* idx_cache [[buffer(2)]], const device uint* proj [[buffer(3)]],
                             device uint* send_base [[buffer(4)]], constant SpAttnArgs& a [[buffer(5)]],
                             uint lr [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint gr = a.rank * a.slice + lr;
  if (gr >= a.rows) return;
  const uint q_u = a.q_lora >> 1, c_u = 288u, i_u = a.has_idx ? 64u : 0u, w_u = a.need_idx ? 32u : 0u;
  const uint row_u = q_u + c_u + i_u + w_u;
  const ulong dst0 = ulong(lr) * row_u;
  const ulong pos = ulong(a.slot) * a.slot_keys + a.pos0 + gr;
  for (uint j = t; j < row_u; j += 256u) {
    uint v = 0u;
    if (j < q_u) {
      const float2 f = q_resid[ulong(gr) * q_u + j];
      v = as_type<uint>(half2(f));
    } else if (j < q_u + c_u) {
      v = cache[pos * 288ul + (j - q_u)];
    } else if (j < q_u + c_u + i_u) {
      v = idx_cache[pos * 64ul + (j - q_u - c_u)];
    } else {
      v = proj[ulong(gr) * a.proj_stride + a.wp_col + (j - q_u - c_u - i_u)];
    }
    for (uint p = 0u; p < a.tp_size; ++p) if (p != a.rank) send_base[ulong(p) * a.send_stride_u32 + dst0 + j] = v;
  }
}

// SP unpack: fused wait + unpack peers' attn inputs into global q_resid, cache, idx_cache, proj[wp_col] (grid.y=tp-1).
kernel void glm_sp_unpack_attn(device atomic_uint* sync [[buffer(0)]], device atomic_uint* flags [[buffer(1)]],
                               SP_COH_U1 recv_base [[buffer(2)]], device float2* q_resid [[buffer(3)]],
                               device uint* cache [[buffer(4)]], device uint* idx_cache [[buffer(5)]],
                               device uint* proj [[buffer(6)]], constant SpAttnArgs& a [[buffer(7)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  if (tg.y + 1u >= a.tp_size) return;
  const uint p = (a.rank + 1u + tg.y) % a.tp_size, lr = tg.x;
  sp_post_wait_peer(sync, flags, p, a.x, t);
  const uint gr = p * a.slice + lr;
  if (gr >= a.rows) return;
  device atomic_uint* r_at = nullptr;
#if __METAL_VERSION__ < 320
  r_at = reinterpret_cast<device atomic_uint*>(const_cast<device uint*>(recv_base));
#endif
  const uint q_u = a.q_lora >> 1, c_u = 288u, i_u = a.has_idx ? 64u : 0u, w_u = a.need_idx ? 32u : 0u;
  const uint row_u = q_u + c_u + i_u + w_u;
  const ulong src0 = ulong(p) * a.recv_slot_u32 + ulong(lr) * row_u;
  const ulong pos = ulong(a.slot) * a.slot_keys + a.pos0 + gr;
  device uint* q_resid_h = (a.pad0 != 0u) ? (reinterpret_cast<device uint*>(q_resid) + ulong(a.pad0) * 2ul) : nullptr;
  for (uint j = t; j < row_u; j += 256u) {
    const uint v = sp_load_u1(recv_base, r_at, src0 + j);
    if (j < q_u) {
      q_resid[ulong(gr) * q_u + j] = float2(as_type<half2>(v));
      if (q_resid_h) q_resid_h[ulong(gr) * q_u + j] = v;
    } else if (j < q_u + c_u) cache[pos * 288ul + (j - q_u)] = v;
    else if (j < q_u + c_u + i_u) idx_cache[pos * 64ul + (j - q_u - c_u)] = v;
    else proj[ulong(gr) * a.proj_stride + a.wp_col + (j - q_u - c_u - i_u)] = v;
  }
}

struct SpSliceArgs {
  uint rows, slice, rank, tp_size;
  uint x, send_stride_u32, recv_slot_u32, width_u32;
  uint row0, pad0, pad1, pad2;
};

// SP route pack: packs rank's owned rows of pick[topk] + wts8[topk] (16 u32/row) into peer send slots.
kernel void glm_sp_pack_route(const device uint* pick [[buffer(0)]], const device uint* wts8 [[buffer(1)]],
                              device uint* send_base [[buffer(2)]], constant SpSliceArgs& a [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
  const uint total = a.slice * a.width_u32;
  if (gid >= total) return;
  const uint lr = gid / a.width_u32, j = gid - lr * a.width_u32, gr = a.rank * a.slice + lr;
  if (gr >= a.rows) return;
  const uint half_w = a.width_u32 >> 1;
  const uint v = (j < half_w) ? pick[ulong(gr) * half_w + j] : wts8[ulong(gr) * half_w + (j - half_w)];
  for (uint p = 0u; p < a.tp_size; ++p) if (p != a.rank) send_base[ulong(p) * a.send_stride_u32 + gid] = v;
}

kernel void glm_sp_unpack_route(device atomic_uint* sync [[buffer(0)]], device atomic_uint* flags [[buffer(1)]],
                                SP_COH_U1 recv_base [[buffer(2)]], device uint* pick [[buffer(3)]],
                                device uint* wts8 [[buffer(4)]], constant SpSliceArgs& a [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  if (tg.y + 1u >= a.tp_size) return;
  const uint p = (a.rank + 1u + tg.y) % a.tp_size;
  sp_post_wait_peer(sync, flags, p, a.x, t);
  const uint total = a.slice * a.width_u32, gid = tg.x * 256u + t;
  if (gid >= total) return;
  const uint lr = gid / a.width_u32, j = gid - lr * a.width_u32, gr = p * a.slice + lr;
  if (gr >= a.rows) return;
  device atomic_uint* r_at = nullptr;
#if __METAL_VERSION__ < 320
  r_at = reinterpret_cast<device atomic_uint*>(const_cast<device uint*>(recv_base));
#endif
  const uint v = sp_load_u1(recv_base, r_at, ulong(p) * a.recv_slot_u32 + gid);
  const uint half_w = a.width_u32 >> 1;
  if (j < half_w) pick[ulong(gr) * half_w + j] = v;
  else wts8[ulong(gr) * half_w + (j - half_w)] = v;
}

// SP keys pack/unpack for pos >= 2048 indexer rows (u16-packed when pad0==1 else u32).
kernel void glm_sp_pack_keys(const device uint* keys [[buffer(0)]], device uint* send_base [[buffer(1)]],
                             constant SpSliceArgs& a [[buffer(2)]], uint lr [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]]) {
  const uint loc_r = a.rank * a.slice + lr;
  if (loc_r >= a.rows) return;
  const uint gr = a.row0 + loc_r;
  const uint row_u = a.pad0 ? (a.width_u32 >> 1) : a.width_u32;
  const ulong dst0 = ulong(lr) * row_u, src0 = ulong(gr) * a.width_u32;
  for (uint j = t; j < row_u; j += 256u) {
    const uint v = a.pad0 ? ((keys[src0 + 2u * j] & 0xFFFFu) | ((keys[src0 + 2u * j + 1u] & 0xFFFFu) << 16))
                          : keys[src0 + j];
    for (uint p = 0u; p < a.tp_size; ++p) if (p != a.rank) send_base[ulong(p) * a.send_stride_u32 + dst0 + j] = v;
  }
}

kernel void glm_sp_unpack_keys(device atomic_uint* sync [[buffer(0)]], device atomic_uint* flags [[buffer(1)]],
                               SP_COH_U1 recv_base [[buffer(2)]], device uint* keys [[buffer(3)]],
                               device uint4* rows_tab [[buffer(4)]], constant SpSliceArgs& a [[buffer(5)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  if (tg.y + 1u >= a.tp_size) return;
  const uint p = (a.rank + 1u + tg.y) % a.tp_size, lr = tg.x;
  sp_post_wait_peer(sync, flags, p, a.x, t);
  const uint loc_r = p * a.slice + lr;
  if (loc_r >= a.rows) return;
  const uint gr = a.row0 + loc_r;
  device atomic_uint* r_at = nullptr;
#if __METAL_VERSION__ < 320
  r_at = reinterpret_cast<device atomic_uint*>(const_cast<device uint*>(recv_base));
#endif
  const uint row_u = a.pad0 ? (a.width_u32 >> 1) : a.width_u32;
  const ulong src0 = ulong(p) * a.recv_slot_u32 + ulong(lr) * row_u, dst0 = ulong(gr) * a.width_u32;
  for (uint j = t; j < row_u; j += 256u) {
    const uint v = sp_load_u1(recv_base, r_at, src0 + j);
    if (a.pad0) { keys[dst0 + 2u * j] = v & 0xFFFFu; keys[dst0 + 2u * j + 1u] = v >> 16; }
    else keys[dst0 + j] = v;
  }
  if (t == 0u) rows_tab[gr].w = a.width_u32;
}

// SP residual AllGather (BF16) used ONLY on the 6 DFlash2 tap layers so d.tap sees complete q.h.
kernel void glm_sp_pack_h_bf16(const device float2* h [[buffer(0)]], device uint* send_base [[buffer(1)]],
                               constant SpSliceArgs& a [[buffer(2)]], uint lr [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]]) {
  const uint gr = a.rank * a.slice + lr;
  if (gr >= a.rows) return;
  const uint w2 = a.width_u32;
  const ulong dst0 = ulong(lr) * w2, src0 = ulong(gr) * w2;
  for (uint j = t; j < w2; j += 256u) {
    const float2 f = h[src0 + j];
    const uint v = uint(as_type<ushort>(bfloat(f.x))) | (uint(as_type<ushort>(bfloat(f.y))) << 16);
    for (uint p = 0u; p < a.tp_size; ++p) if (p != a.rank) send_base[ulong(p) * a.send_stride_u32 + dst0 + j] = v;
  }
}

kernel void glm_sp_unpack_h_bf16(device atomic_uint* sync [[buffer(0)]], device atomic_uint* flags [[buffer(1)]],
                                 SP_COH_U1 recv_base [[buffer(2)]], device float2* h [[buffer(3)]],
                                 constant SpSliceArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                 uint t [[thread_index_in_threadgroup]]) {
  if (tg.y + 1u >= a.tp_size) return;
  const uint p = (a.rank + 1u + tg.y) % a.tp_size, lr = tg.x;
  sp_post_wait_peer(sync, flags, p, a.x, t);
  const uint gr = p * a.slice + lr;
  if (gr >= a.rows) return;
  device atomic_uint* r_at = nullptr;
#if __METAL_VERSION__ < 320
  r_at = reinterpret_cast<device atomic_uint*>(const_cast<device uint*>(recv_base));
#endif
  const uint w2 = a.width_u32;
  const ulong src0 = ulong(p) * a.recv_slot_u32 + ulong(lr) * w2, dst0 = ulong(gr) * w2;
  for (uint j = t; j < w2; j += 256u) {
    const uint v = sp_load_u1(recv_base, r_at, src0 + j);
    h[dst0 + j] = float2(as_type<float>(v << 16), as_type<float>(v & 0xFFFF0000u));
  }
}

#if __METAL_VERSION__ >= 310
struct SpMlaRow { uint slot, pos, list, nkeys; };
struct SpMlaArgs {
  uint rows, heads, head0, slot_keys, proj_stride, q_stride, pad2, kvb_in_blocks;
  float eps, scale, pad0, pad1;
  ulong kvb, kvb_scale;
  uint tree_base, tree_p0, tree_p1, tree_p2, tree_anc[8];
};

// Direct-load BK=32 2-barrier Flash-MLA for contiguous pos < 2048 rows (19 KB TG, 0 KV copy, -20.4% on M3 Ultra!).
kernel void glm_mla_attend_flash_16h_direct(const device float* qlat [[buffer(0)]], const device float* qrope [[buffer(1)]],
                                            const device SpMlaRow* rows [[buffer(2)]], const device uint* keys [[buffer(3)]],
                                            const device bfloat* cache [[buffer(4)]], constant SpMlaArgs& a [[buffer(5)]],
                                            device float* olat [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
  (void)keys;
  constexpr uint LAT = 512u, ROPE = 64u, KEY = 576u, PLD = 40u;
  constexpr float LOG2E = 1.4426950408889634f;
  threadgroup float sm[8u * 16u * 32u];
  threadgroup bfloat p_bf[2][16u * PLD];
  threadgroup float m_tg[16u], l_tg[16u], corr_tg[2][16u];
  threadgroup bfloat* q_tmp = reinterpret_cast<threadgroup bfloat*>(sm);
  const uint r = (tg.y < a.rows && (a.heads == 16u || a.rows >= 1024u)) ? (a.rows - 1u - tg.y) : tg.y;
  const uint h0 = tg.x * 16u;
  if (r >= a.rows || h0 + 16u > a.heads) return;
  const SpMlaRow row = rows[r];
  const uint nkeys = row.pos + 1u;
  const device bfloat* base = cache + ulong(row.slot) * a.slot_keys * KEY;
  const float scale2 = a.scale * LOG2E;
  if (tid < 16u) { m_tg[tid] = -INFINITY; l_tg[tid] = 0.0f; corr_tg[0][tid] = 0.0f; corr_tg[1][tid] = 0.0f; }
  const uint d_lat0 = sg * 64u, d_rop0 = sg * 8u;
  simdgroup_matrix<bfloat, 8, 8> ql0[8], ql1[8], qr0, qr1;
  for (uint idx = tid; idx < 16u * 128u; idx += 256u) {
    const uint hh = idx >> 7, cc4 = idx & 127u;
    const float4 v = *reinterpret_cast<const device float4*>(qlat + (ulong(r) * a.heads + h0 + hh) * LAT + cc4 * 4u);
    q_tmp[hh * LAT + cc4 * 4u + 0u] = bfloat(v.x); q_tmp[hh * LAT + cc4 * 4u + 1u] = bfloat(v.y);
    q_tmp[hh * LAT + cc4 * 4u + 2u] = bfloat(v.z); q_tmp[hh * LAT + cc4 * 4u + 3u] = bfloat(v.w);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 8u; ++i) {
    simdgroup_load(ql0[i], q_tmp + d_lat0 + i * 8u, LAT, ulong2(0, 0), false);
    simdgroup_load(ql1[i], q_tmp + 8u * LAT + d_lat0 + i * 8u, LAT, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    const uint hh = tid >> 4, cc4 = tid & 15u;
    const float4 v = *reinterpret_cast<const device float4*>(qrope + (ulong(r) * a.heads + h0 + hh) * ROPE + cc4 * 4u);
    q_tmp[hh * ROPE + cc4 * 4u + 0u] = bfloat(v.x); q_tmp[hh * ROPE + cc4 * 4u + 1u] = bfloat(v.y);
    q_tmp[hh * ROPE + cc4 * 4u + 2u] = bfloat(v.z); q_tmp[hh * ROPE + cc4 * 4u + 3u] = bfloat(v.w);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_load(qr0, q_tmp + d_rop0, ROPE, ulong2(0, 0), false);
  simdgroup_load(qr1, q_tmp + 8u * ROPE + d_rop0, ROPE, ulong2(0, 0), false);
  const uint hx = ((lane & 8u) >> 1) | ((lane & 1u) << 1);
  const uint hy = ((lane & 16u) >> 2) | ((lane >> 1) & 3u);
  simdgroup_matrix<float, 8, 8> o[2][8];
  #pragma clang loop unroll(full)
  for (uint hb = 0u; hb < 2u; ++hb) for (uint i = 0u; i < 8u; ++i) o[hb][i] = simdgroup_matrix<float, 8, 8>(0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint full_end = nkeys & ~31u;
  uint buf = 0u;
  for (uint k0 = 0u; k0 < full_end; k0 += 32u, buf ^= 1u) {
    const device bfloat* kb_base = base + ulong(k0) * KEY;
    for (uint kb = 0u; kb < 2u; ++kb) {
      const device bfloat* kbp = kb_base + ulong(kb * 16u) * KEY;
      simdgroup_matrix<float, 8, 8> s00(0.0f), s01(0.0f), s10(0.0f), s11(0.0f);
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        simdgroup_matrix<bfloat, 8, 8> kb0, kb1;
        simdgroup_load(kb0, kbp + d_lat0 + i * 8u, KEY, ulong2(0, 0), true);
        simdgroup_load(kb1, kbp + 8u * KEY + d_lat0 + i * 8u, KEY, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s00, ql0[i], kb0, s00); simdgroup_multiply_accumulate(s01, ql0[i], kb1, s01);
        simdgroup_multiply_accumulate(s10, ql1[i], kb0, s10); simdgroup_multiply_accumulate(s11, ql1[i], kb1, s11);
      }
      {
        simdgroup_matrix<bfloat, 8, 8> kb0, kb1;
        simdgroup_load(kb0, kbp + LAT + d_rop0, KEY, ulong2(0, 0), true);
        simdgroup_load(kb1, kbp + 8u * KEY + LAT + d_rop0, KEY, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s00, qr0, kb0, s00); simdgroup_multiply_accumulate(s01, qr0, kb1, s01);
        simdgroup_multiply_accumulate(s10, qr1, kb0, s10); simdgroup_multiply_accumulate(s11, qr1, kb1, s11);
      }
      simdgroup_store(s00, sm + sg * 512u + kb * 16u, 32u, ulong2(0, 0), false);
      simdgroup_store(s01, sm + sg * 512u + kb * 16u + 8u, 32u, ulong2(0, 0), false);
      simdgroup_store(s10, sm + sg * 512u + 256u + kb * 16u, 32u, ulong2(0, 0), false);
      simdgroup_store(s11, sm + sg * 512u + 256u + kb * 16u + 8u, 32u, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint hh = 0u; hh < 2u; ++hh) {
      const uint h = sg * 2u + hh, bs = h * 32u + lane;
      const float sv = ((sm[bs] + sm[512u + bs]) + (sm[1024u + bs] + sm[1536u + bs]) +
                        (sm[2048u + bs] + sm[2560u + bs]) + (sm[3072u + bs] + sm[3584u + bs])) * scale2;
      const float vmax = simd_max(sv);
      const float m_old = m_tg[h], m_new = max(m_old, vmax);
      const float corr = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
      const float ev = exp2(sv - m_new);
      const float ls = simd_sum(ev);
      p_bf[buf][h * PLD + lane] = bfloat(ev);
      if (lane == 0u) { m_tg[h] = m_new; l_tg[h] = fma(l_tg[h], corr, ls); corr_tg[buf][h] = corr; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 > 0u) {
      const float cr0 = corr_tg[buf][hy], cr1 = corr_tg[buf][8u + hy];
      if (!simd_all(cr0 == 1.0f && cr1 == 1.0f)) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          o[0][i].thread_elements()[0] *= cr0; o[0][i].thread_elements()[1] *= cr0;
          o[1][i].thread_elements()[0] *= cr1; o[1][i].thread_elements()[1] *= cr1;
        }
      }
    }
    const uint v_col0 = sg * 64u;
    #pragma clang loop unroll(full)
    for (uint kd = 0u; kd < 32u; kd += 8u) {
      simdgroup_matrix<bfloat, 8, 8> pa0, pa1;
      simdgroup_load(pa0, p_bf[buf] + kd, PLD, ulong2(0, 0), false);
      simdgroup_load(pa1, p_bf[buf] + 8u * PLD + kd, PLD, ulong2(0, 0), false);
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        simdgroup_matrix<bfloat, 8, 8> vv;
        simdgroup_load(vv, kb_base + kd * KEY + v_col0 + i * 8u, KEY, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(o[0][i], pa0, vv, o[0][i]); simdgroup_multiply_accumulate(o[1][i], pa1, vv, o[1][i]);
      }
    }
  }
  if (full_end < nkeys) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint4* k_tmp_u4 = reinterpret_cast<threadgroup uint4*>(sm);
    threadgroup bfloat* k_tmp = reinterpret_cast<threadgroup bfloat*>(sm);
    threadgroup float* sm_t = sm + 2048u;
    threadgroup uint4* kr_tmp_u4 = reinterpret_cast<threadgroup uint4*>(p_bf[1u - buf]);
    threadgroup bfloat* kr_tmp = p_bf[1u - buf];
    for (uint k0 = full_end; k0 < nkeys; k0 += 8u) {
      const uint nk = min(8u, nkeys - k0);
      for (uint pass = 0u; pass < 2u; ++pass) {
        const uint idx = pass * 256u + tid, kk = idx >> 6, c8 = idx & 63u;
        k_tmp_u4[kk * 64u + c8] = (kk < nk) ? *reinterpret_cast<const device uint4*>(base + ulong(k0 + kk) * KEY + c8 * 8u) : uint4(0u);
      }
      if (tid < 64u) {
        const uint kk = tid >> 3, c8 = tid & 7u;
        kr_tmp_u4[kk * 8u + c8] = (kk < nk) ? *reinterpret_cast<const device uint4*>(base + ulong(k0 + kk) * KEY + LAT + c8 * 8u) : uint4(0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_matrix<float, 8, 8> s00(0.0f), s10(0.0f);
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        simdgroup_matrix<bfloat, 8, 8> kb0;
        simdgroup_load(kb0, k_tmp + d_lat0 + i * 8u, LAT, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s00, ql0[i], kb0, s00); simdgroup_multiply_accumulate(s10, ql1[i], kb0, s10);
      }
      {
        simdgroup_matrix<bfloat, 8, 8> kb0;
        simdgroup_load(kb0, kr_tmp + d_rop0, ROPE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s00, qr0, kb0, s00); simdgroup_multiply_accumulate(s10, qr1, kb0, s10);
      }
      simdgroup_store(s00, sm_t + sg * 128u, 8u, ulong2(0, 0), false);
      simdgroup_store(s10, sm_t + sg * 128u + 64u, 8u, ulong2(0, 0), false);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < 4u) {
        const uint h = sg * 4u + (lane >> 3), lk = lane & 7u, bs = h * 8u + lk;
        const float sv = (lk < nk) ? (((sm_t[bs] + sm_t[128u + bs]) + (sm_t[256u + bs] + sm_t[384u + bs]) +
                                       (sm_t[512u + bs] + sm_t[640u + bs]) + (sm_t[768u + bs] + sm_t[896u + bs])) * scale2) : -INFINITY;
        float vmax = sv;
        for (ushort d = 4; d > 0; d >>= 1) vmax = max(vmax, simd_shuffle_xor(vmax, d));
        const float m_old = m_tg[h], m_new = max(m_old, vmax);
        const float corr = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
        const float ev = (lk < nk) ? exp2(sv - m_new) : 0.0f;
        float ls = ev;
        for (ushort d = 4; d > 0; d >>= 1) ls += simd_shuffle_xor(ls, d);
        p_bf[buf][h * 8u + lk] = bfloat(ev);
        if (lk == 0u) { m_tg[h] = m_new; l_tg[h] = fma(l_tg[h], corr, ls); corr_tg[buf][h] = corr; }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (k0 > 0u) {
        const float cr0 = corr_tg[buf][hy], cr1 = corr_tg[buf][8u + hy];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          o[0][i].thread_elements()[0] *= cr0; o[0][i].thread_elements()[1] *= cr0;
          o[1][i].thread_elements()[0] *= cr1; o[1][i].thread_elements()[1] *= cr1;
        }
      }
      simdgroup_matrix<bfloat, 8, 8> pa0, pa1;
      simdgroup_load(pa0, p_bf[buf], 8u, ulong2(0, 0), false);
      simdgroup_load(pa1, p_bf[buf] + 64u, 8u, ulong2(0, 0), false);
      const uint v_col0 = sg * 64u;
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        simdgroup_matrix<bfloat, 8, 8> vv;
        simdgroup_load(vv, k_tmp + v_col0 + i * 8u, LAT, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(o[0][i], pa0, vv, o[0][i]); simdgroup_multiply_accumulate(o[1][i], pa1, vv, o[1][i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  const float inv0 = (l_tg[hy] > 0.0f) ? precise::divide(1.0f, l_tg[hy]) : 0.0f;
  const float inv1 = (l_tg[8u + hy] > 0.0f) ? precise::divide(1.0f, l_tg[8u + hy]) : 0.0f;
  device float* d0 = olat + (ulong(r) * a.heads + h0 + hy) * LAT + sg * 64u + hx;
  device float* d1 = olat + (ulong(r) * a.heads + h0 + 8u + hy) * LAT + sg * 64u + hx;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 8u; ++i) {
    d0[i * 8u] = o[0][i].thread_elements()[0] * inv0; d0[i * 8u + 1u] = o[0][i].thread_elements()[1] * inv0;
    d1[i * 8u] = o[1][i].thread_elements()[0] * inv1; d1[i * 8u + 1u] = o[1][i].thread_elements()[1] * inv1;
  }
}
#endif
