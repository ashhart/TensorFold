// Muse Glimmer 1.5 DFlash-2 drafter Metal kernels:
// taps, raw block embed, weighted QK-norm+RoPE+KV, dynamic conv prep/finish,
// non-causal sliding GQA attention, softcap+top-16, CandidateSelector walk,
// and Q4_g64 Metal 4 NAX quantized drafter GEMM / fused SwiGLU.
#include "mg_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

struct DfTapArgs {
  uint rows;
  uint hidden;
  uint ntaps;
  uint tap_idx;
};

struct DfEmbedArgs {
  uint hidden;
  uint block;
  uint anchor_tok;
  uint mask_tok;
};

struct DfQkRopeArgs {
  uint rows;
  uint n_heads;
  uint n_kv;
  uint head_dim;
  uint ring_size;
  uint ring_mask;
  uint slot;     // used when mode == 1 (draft block)
  uint pos0;     // used when mode == 1 (draft block)
  uint mode;     // 0 = context K/V only (uses mrows), 1 = draft block Q+K+V (uses slot, pos0+r)
  float eps;
  float theta;
};

struct DfConvArgs {
  uint rows;
  uint width;
  uint block;
  uint groups;
  uint taps; // conv_kernel_size (2)
};

struct DfAttnArgs {
  uint rows;      // block (16)
  uint n_heads;   // 32
  uint n_kv;      // 8
  uint slot;
  uint pos0;      // anchor position (block spans pos0 .. pos0 + rows - 1)
  uint window;    // 2048
  uint ring_size; // 4096
  uint ring_mask; // 4095
  uint splits;    // 1 (direct write) or 8 (Split-K -> mg_df_attn_reduce)
  float sm_scale; // 1 / sqrt(128)
};

struct DfTopkP1Args {
  uint vocab;
  uint rows;
  uint chunks;
  float out_mult;
  float softcap;
};

struct DfTopkP2Args {
  uint rows;
  uint n; // chunks * 16
  uint k; // 16
};

struct DfWalkArgs {
  uint slots; // block - 1 (15)
  uint rank;  // 256
  uint top;   // 16
  uint vocab;
  uint anchor_tok;
};

// 1. Copy target hidden [rows, H] into taps_buf[rows, ntaps, H] at tap_idx.
[[kernel]] void mg_df_tap(
    device const bfloat* h [[buffer(0)]],
    device bfloat* taps [[buffer(1)]],
    constant DfTapArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = gid.x;
  const uint r = gid.y;
  const uint H4 = a.hidden >> 2;
  if (d4 >= H4 || r >= a.rows) return;
  device const uint2* src = reinterpret_cast<device const uint2*>(h + ulong(r) * a.hidden);
  device uint2* dst = reinterpret_cast<device uint2*>(taps + (ulong(r) * a.ntaps + a.tap_idx) * a.hidden);
  dst[d4] = src[d4];
}

// 2. Raw block embedding: row 0 = embed[anchor_tok], rows 1..block-1 = embed[mask_tok].
[[kernel]] void mg_df_block_embed(
    device const bfloat* embed [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant DfEmbedArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = gid.x;
  const uint r = gid.y;
  const uint H4 = a.hidden >> 2;
  if (d4 >= H4 || r >= a.block) return;
  const uint tok = (r == 0u) ? a.anchor_tok : a.mask_tok;
  device const uint2* src = reinterpret_cast<device const uint2*>(embed + ulong(tok) * a.hidden);
  device uint2* dst = reinterpret_cast<device uint2*>(out + ulong(r) * a.hidden);
  dst[d4] = src[d4];
}

// 3. Weighted per-head QK RMSNorm (plain w, no +1) + NeoX RoPE + ring KV write.
// Grid: (units, rows, 1), TG: (64, 1, 1) where units = (mode==0 ? n_kv : n_heads + n_kv).
[[kernel, max_total_threads_per_threadgroup(64)]] void mg_df_qk_norm_rope_kv(
    device bfloat* q [[buffer(0)]],
    device const bfloat* k_in [[buffer(1)]],
    device const bfloat* v_in [[buffer(2)]],
    device const bfloat* qw [[buffer(3)]],
    device const bfloat* kw [[buffer(4)]],
    device bfloat* k_cache [[buffer(5)]],
    device bfloat* v_cache [[buffer(6)]],
    device const RowMeta* mrows [[buffer(7)]],
    constant DfQkRopeArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2];
  const uint unit = tg.x;
  const uint r = tg.y;
  const uint half_d = a.head_dim >> 1; // 64
  if (r >= a.rows || tid >= half_d) return;

  const bool is_q = (a.mode == 1u) && (unit < a.n_heads);
  const uint head = (a.mode == 0u) ? unit : (is_q ? unit : (unit - a.n_heads));
  if (is_q && head >= a.n_heads) return;
  if (!is_q && head >= a.n_kv) return;

  const uint slot = (a.mode == 0u) ? mrows[r].slot : a.slot;
  const uint pos = (a.mode == 0u) ? mrows[r].pos : (a.pos0 + r);

  float x0, x1;
  if (is_q) {
    device bfloat* qp = q + (ulong(r) * a.n_heads + head) * a.head_dim;
    x0 = float(qp[tid]);
    x1 = float(qp[tid + half_d]);
  } else {
    device const bfloat* kp = k_in + (ulong(r) * a.n_kv + head) * a.head_dim;
    x0 = float(kp[tid]);
    x1 = float(kp[tid + half_d]);
  }

  float ss = x0 * x0 + x1 * x1;
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = rsqrt((part[0] + part[1]) / float(a.head_dim) + a.eps);

  device const bfloat* w = is_q ? qw : kw;
  const float y0 = float(bfloat(float(w[tid]) * float(bfloat(x0 * rstd))));
  const float y1 = float(bfloat(float(w[tid + half_d]) * float(bfloat(x1 * rstd))));

  const float inv_freq = exp2((-float(2u * tid) / float(a.head_dim)) * log2(a.theta));
  const float ang = float(pos) * inv_freq;
  const float c = precise::cos(ang);
  const float s = precise::sin(ang);
  const float ry0 = y0 * c - y1 * s;
  const float ry1 = y1 * c + y0 * s;

  if (is_q) {
    device bfloat* qp = q + (ulong(r) * a.n_heads + head) * a.head_dim;
    qp[tid] = bfloat(ry0);
    qp[tid + half_d] = bfloat(ry1);
  } else {
    const uint cpos = pos & a.ring_mask;
    const ulong dst_off = ((ulong(slot) * a.ring_size + cpos) * a.n_kv + head) * a.head_dim;
    k_cache[dst_off + tid] = bfloat(ry0);
    k_cache[dst_off + tid + half_d] = bfloat(ry1);
    device const bfloat* vp = v_in + (ulong(r) * a.n_kv + head) * a.head_dim;
    v_cache[dst_off + tid] = vp[tid];
    v_cache[dst_off + tid + half_d] = vp[tid + half_d];
  }
}

// 4. Side-0 dynamic causal conv within block: c16 = conv0(h, dyn, base[0]).
// dyn layout: [rows, 2 * taps * groups]; base layout: [2, taps, width].
[[kernel]] void mg_df_conv_prep(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* dyn [[buffer(1)]],
    device const bfloat* base [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant DfConvArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint ch = gid.x;
  const uint r = gid.y;
  if (ch >= a.width || r >= a.rows) return;
  const uint gsize = a.width / a.groups;
  const uint g = ch / gsize;
  device const bfloat* dr = dyn + ulong(r) * (2u * a.taps * a.groups);
  const uint pos_in_blk = r % a.block;

  float acc = 0.0f;
  for (uint t = 0u; t < a.taps; ++t) {
    if (pos_in_blk < t) break;
    const float xv = float(x[ulong(r - t) * a.width + ch]);
    const float bv = float(base[ulong(t) * a.width + ch]);
    const float dv = float(dr[t * a.groups + g]);
    acc += (bv + dv) * xv;
  }
  y[ulong(r) * a.width + ch] = bfloat(acc);
}

// 5. Side-1 dynamic causal conv within block + residual add into res: res += conv1(upd, dyn, base[1]).
[[kernel]] void mg_df_conv_finish_add(
    device bfloat* res [[buffer(0)]],
    device const bfloat* upd [[buffer(1)]],
    device const bfloat* dyn [[buffer(2)]],
    device const bfloat* base [[buffer(3)]],
    constant DfConvArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint ch = gid.x;
  const uint r = gid.y;
  if (ch >= a.width || r >= a.rows) return;
  const uint gsize = a.width / a.groups;
  const uint g = ch / gsize;
  device const bfloat* dr = dyn + ulong(r) * (2u * a.taps * a.groups) + a.taps * a.groups;
  device const bfloat* bs = base + ulong(a.taps) * a.width;
  const uint pos_in_blk = r % a.block;

  float acc = 0.0f;
  for (uint t = 0u; t < a.taps; ++t) {
    if (pos_in_blk < t) break;
    const float uv = float(upd[ulong(r - t) * a.width + ch]);
    const float bv = float(bs[ulong(t) * a.width + ch]);
    const float dv = float(dr[t * a.groups + g]);
    acc += (bv + dv) * uv;
  }
  const ulong idx = ulong(r) * a.width + ch;
  res[idx] = bfloat(float(res[idx]) + float(bfloat(acc)));
}

// 6. Non-causal sliding-window GQA attention over context [max(0, p+1-window), pos0+rows).
// Grid: (n_heads, rows, 1), TG: (128, 1, 1) — 4 SIMDgroups split keys and merge in TG mem.
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_df_attn(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant DfAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sm[4];
  threadgroup float sl[4];
  threadgroup float so[4][128];

  const uint h = tg.x;
  const uint r = tg.y;
  if (h >= a.n_heads || r >= a.rows) return;

  const uint kvh = h / (a.n_heads / a.n_kv);
  const uint p = a.pos0 + r;
  const uint lo = (p + 1u > a.window) ? (p + 1u - a.window) : 0u;
  const uint hi = a.pos0 + a.rows;

  device const uint2* qp = reinterpret_cast<device const uint2*>(q + (ulong(r) * a.n_heads + h) * 128u);
  const float4 qv = mg_bf16x4(qp[lane]) * a.sm_scale;

  float4 acc = float4(0.0f);
  float top = -INFINITY;
  float mass = 0.0f;

  const ulong slot_base = ulong(a.slot) * a.ring_size * a.n_kv * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;

  for (uint i = lo + sg; i < hi; i += 4u) {
    const uint cpos = i & a.ring_mask;
    const ulong kv_off = slot_base + ulong(cpos) * step_stride + kvh_off;
    device const uint2* kp = reinterpret_cast<device const uint2*>(k_cache + kv_off);
    device const uint2* vp = reinterpret_cast<device const uint2*>(v_cache + kv_off);
    const float4 kv = mg_bf16x4(kp[lane]);
    const float4 vv = mg_bf16x4(vp[lane]);

    const float sc = simd_sum(dot(qv, kv));
    const float pk = max(top, sc);
    const float rs = (top == -INFINITY) ? 0.0f : precise::exp(top - pk);
    const float w = precise::exp(sc - pk);
    mass = mass * rs + w;
    acc = acc * rs + vv * w;
    top = pk;
  }

  if (lane == 0u) {
    sm[sg] = top;
    sl[sg] = mass;
  }
  const uint d0 = lane * 4u;
  so[sg][d0 + 0u] = acc.x;
  so[sg][d0 + 1u] = acc.y;
  so[sg][d0 + 2u] = acc.z;
  so[sg][d0 + 3u] = acc.w;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float peak = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
    float denom = 0.0f;
    float4 tot = float4(0.0f);
    if (isfinite(peak)) {
      for (uint s = 0u; s < 4u; ++s) {
        if (!isfinite(sm[s]) || sl[s] <= 0.0f) continue;
        const float w = precise::exp(sm[s] - peak);
        denom += w * sl[s];
        tot += w * float4(so[s][d0], so[s][d0 + 1u], so[s][d0 + 2u], so[s][d0 + 3u]);
      }
    }
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    device uint2* op = reinterpret_cast<device uint2*>(out + (ulong(r) * a.n_heads + h) * 128u);
    op[lane] = mg_pack_bf4(tot * inv_d);
  }
}

// 7. Softcap logits + parallel chunk Top-16 (Pass 1).
// Grid: (chunks, rows, 1), TG: (256, 1, 1) -> each chunk produces top-16 winners into p1_v/p1_i.
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_softcap_topk_p1(
    device const float* logits [[buffer(0)]],
    device float* p1_v [[buffer(1)]],
    device uint* p1_i [[buffer(2)]],
    constant DfTopkP1Args& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_v[8];
  threadgroup uint sg_i[8];
  const uint chunk = tg.x;
  const uint r = tg.y;
  if (chunk >= a.chunks || r >= a.rows) return;

  const uint per = (a.vocab + a.chunks - 1u) / a.chunks;
  const uint v0 = chunk * per;
  const uint v1 = min(a.vocab, v0 + per);
  device const float* row = logits + ulong(r) * a.vocab;
  const bool do_cap = (a.softcap > 0.0f);
  const float inv_cap = do_cap ? (1.0f / a.softcap) : 0.0f;

  // Each thread keeps its own top-16 over its slice (or simple iterative max over local regs <= 16 items/thread!).
  // With chunks=64 and vocab=202048: per=3157 -> 3157 / 256 = 13 items per thread!
  float lv[16];
  uint li[16];
  uint cnt = 0u;
  for (uint v = v0 + tid; v < v1 && cnt < 16u; v += 256u) {
    float val = row[v] * a.out_mult;
    if (do_cap) val = a.softcap * precise::tanh(val * inv_cap);
    lv[cnt] = val;
    li[cnt] = v;
    cnt++;
  }

  const ulong out_base = (ulong(r) * a.chunks + chunk) * 16u;
  for (uint m = 0u; m < 16u; ++m) {
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    uint bp = 0u;
    for (uint c = 0u; c < cnt; ++c) {
      if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) {
        bv = lv[c];
        bi = li[c];
        bp = c;
      }
    }
    const float sm = simd_max(bv);
    const uint si = simd_min(bv == sm ? bi : 0xffffffffu);
    if (lane == 0u) {
      sg_v[sg] = sm;
      sg_i[sg] = si;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
      const uint id = (lane < 8u) ? sg_i[lane] : 0xffffffffu;
      const float gm = simd_max(v);
      const uint gi = simd_min(v == gm ? id : 0xffffffffu);
      if (lane == 0u) {
        sg_v[0] = gm;
        sg_i[0] = gi;
        p1_v[out_base + m] = gm;
        p1_i[out_base + m] = gi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (cnt > 0u && bi == sg_i[0]) lv[bp] = -INFINITY;
  }
}

// 8. Merge chunk Top-16 winners into exact row Top-16 (Pass 2).
// Grid: (rows, 1, 1), TG: (256, 1, 1). n = chunks * 16 <= 1024 (<= 4 items/thread).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_topk_p2(
    device const float* vin [[buffer(0)]],
    device const uint* iin [[buffer(1)]],
    device float* vout [[buffer(2)]],
    device uint* iout [[buffer(3)]],
    constant DfTopkP2Args& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_v[8];
  threadgroup uint sg_i[8];
  if (r >= a.rows) return;
  const ulong base = ulong(r) * a.n;
  float lv[16];
  uint li[16];
  uint cnt = 0u;
  for (uint idx = tid; idx < a.n && cnt < 16u; idx += 256u) {
    lv[cnt] = vin[base + idx];
    li[cnt] = iin[base + idx];
    cnt++;
  }
  for (uint m = 0u; m < a.k; ++m) {
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    uint bp = 0u;
    for (uint c = 0u; c < cnt; ++c) {
      if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) {
        bv = lv[c];
        bi = li[c];
        bp = c;
      }
    }
    const float sm = simd_max(bv);
    const uint si = simd_min(bv == sm ? bi : 0xffffffffu);
    if (lane == 0u) {
      sg_v[sg] = sm;
      sg_i[sg] = si;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
      const uint id = (lane < 8u) ? sg_i[lane] : 0xffffffffu;
      const float gm = simd_max(v);
      const uint gi = simd_min(v == gm ? id : 0xffffffffu);
      if (lane == 0u) {
        sg_v[0] = gm;
        sg_i[0] = gi;
        vout[ulong(r) * a.k + m] = gm;
        iout[ulong(r) * a.k + m] = gi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (cnt > 0u && bi == sg_i[0]) lv[bp] = -INFINITY;
  }
}

// 9. DFlash-2 CandidateSelector greedy walk (rank=256, top<=16).
// Grid: (1, 1, 1), TG: (256, 1, 1). Writes `slots` (15) selected draft tokens into `out_drafts`.
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_walk(
    device const float* uv [[buffer(0)]],
    device const uint* ui [[buffer(1)]],
    device const bfloat* sg_h [[buffer(2)]],
    device const bfloat* pred_cb [[buffer(3)]],
    device const bfloat* succ_cb [[buffer(4)]],
    device uint* out_drafts [[buffer(5)]],
    constant DfWalkArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ah_tg[256];
  threadgroup float scores[16];
  threadgroup uint prev;

  if (tid == 0u) prev = a.anchor_tok;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = 0u; e < a.slots; ++e) {
    ah_tg[tid] = float(bfloat(float(pred_cb[ulong(prev) * 256u + tid]) * float(sg_h[ulong(e) * 256u + tid])));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong row_off = ulong(e) * a.top;
    #pragma unroll
    for (uint ci = 0u; ci < 2u; ++ci) {
      const uint c = sg * 2u + ci;
      if (c < a.top) {
        const uint cand = min(ui[row_off + c], a.vocab - 1u);
        device const bfloat* brow = succ_cb + ulong(cand) * 256u + lane * 8u;
        const float4 b0 = mg_load_bf16x4(brow);
        const float4 b1 = mg_load_bf16x4(brow + 4u);
        const float4 a0 = float4(ah_tg[lane * 8u], ah_tg[lane * 8u + 1u], ah_tg[lane * 8u + 2u], ah_tg[lane * 8u + 3u]);
        const float4 a1 = float4(ah_tg[lane * 8u + 4u], ah_tg[lane * 8u + 5u], ah_tg[lane * 8u + 6u], ah_tg[lane * 8u + 7u]);
        const float pair = simd_sum(dot(a0, b0) + dot(a1, b1));
        if (lane == 0u) scores[c] = uv[row_off + c] + pair;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const bool valid = (lane < a.top) && (ui[row_off + lane] < a.vocab);
      const float s = valid ? scores[lane] : -INFINITY;
      const float best = simd_max(s);
      const uint bi = simd_min((valid && s == best) ? lane : 0xffffffffu);
      if (lane == 0u) {
        prev = ui[row_off + bi];
        out_drafts[e] = prev;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// 9. On-the-Fly Q8_g64 Tile-Coalesced Packer + Metal 4 NAX K-Split=4 Kernels
// ============================================================================

struct Q8SetupArgs {
  uint N;
  uint K;
};

// Pack row-major BF16 W[N, K] into tile-coalesced 16x64 symmetric Q8_g64 (8.25 bpw: uint4 Wp + half Sp).
// Safe on 8-byte aligned mmap'd safetensors. Grid: (K / 64, N / 16, 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_q8g64_quant_packed(
    device const bfloat* W [[buffer(0)]],
    device uint4* Wp [[buffer(1)]],
    device half* Sp [[buffer(2)]],
    constant Q8SetupArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tg.x, n_tile = tg.y, groups = a.K >> 6;
  const uint n0 = n_tile * 16u;
  if (g >= groups || n0 >= a.N) return;
  threadgroup uint w_tmp[16][16];
  device half* sp_dst = Sp + (ulong(n_tile) * groups + g) * 16u;
  for (uint rr = sg; rr < 16u; rr += 4u) {
    const uint row = n0 + rr;
    const ulong base = ulong(row) * a.K + ulong(g) * 64u + 2u * lane;
    const float w0 = float(W[base]), w1 = float(W[base + 1u]);
    const float amax = simd_max(max(fabs(w0), fabs(w1)));
    const half h_sc_raw = half(amax > 0.0f ? (amax / 127.0f) : 0.0f);
    const float sc = float(h_sc_raw);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    const int q0 = int(clamp(rint(w0 * inv), -127.0f, 127.0f));
    const int q1 = int(clamp(rint(w1 * inv), -127.0f, 127.0f));
    const uint p2 = (uint(q0) & 0xffu) | ((uint(q1) & 0xffu) << 8);
    const uint p4 = p2 | (simd_shuffle_down(p2, 1u) << 16);
    if ((lane & 1u) == 0u) w_tmp[rr][lane >> 1] = p4;
    if (lane == 0u) sp_dst[rr] = h_sc_raw;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 2u) {
    const uint hx = (lane & 8u) + ((lane & 1u) << 2);
    const uint hy = ((lane & 16u) >> 2) | ((lane >> 1) & 3u);
    const uint u0 = (sg << 3) + (hx >> 2);
    const uint u1 = u0 + 4u;
    Wp[((ulong(n_tile) * groups + g) * 2u + sg) * 32u + lane] = uint4(
        w_tmp[hy][u0],
        w_tmp[hy][u1],
        w_tmp[hy + 8u][u0],
        w_tmp[hy + 8u][u1]);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 mg_df_ks4_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline bfloat4 mg_dec_s8x4(uint word, float sc) {
  const char4 q = as_type<char4>(word);
  return bfloat4(float4(q) * sc);
}

// K-split=8 Metal 4 NAX BM=16, BN=16, K=32 Q8_g64 GEMM (K % 512 == 0, N % 16 == 0, any rows >= 1).
// Grid: (N / 16, ceil(rows / 16), 1), TG: (256, 1, 1).
template <typename OutT, uint NSG>
static inline void mg_q8g64_nax_ks_impl(
    device const bfloat* X,
    device const uint4* Wp,
    device const half* Sp,
    device OutT* Y,
    constant DenseArgs& a,
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup float (&part)[NSG][16][16]) {
  const uint n0 = tg.x * 16u;
  const uint m0 = tg.y * 16u;
  if (m0 >= a.rows || n0 >= a.N) return;
  const uint m_rem = min(16u, a.rows - m0);
  const short2 hm = mg_df_ks4_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
  const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
  const uint groups = a.K >> 6;
  const uint g_per = groups / NSG;
  const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
  device const bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.x_stride + hx;
  device const bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.x_stride + hx;
  device const uint4* wp = Wp + (ulong(tg.x) * groups + g0) * 64u + uint(lane);
  device const half* sp = Sp + (ulong(tg.x) * groups + g0) * 16u;

  using namespace mpp::tensor_ops;
  constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> op;
  auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc   = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  for (uint g = g0; g < g1; ++g) {
    const float sc0 = float(sp[hy]), sc1 = float(sp[hy + 8u]);
    sp += 16u;
    const uint kb = g << 6;
    #pragma unroll
    for (uint sub = 0u; sub < 2u; ++sub) {
      const uint k0 = kb + (sub << 5);
      const uint4 ws = *wp; wp += 32u;
      const bfloat4 lx0a = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k0) : z4;
      const bfloat4 lx1a = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k0) : z4;
      const bfloat4 lx0b = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k0 + 16u) : z4;
      const bfloat4 lx1b = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k0 + 16u) : z4;
      left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
      left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
      left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
      left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
      const bfloat4 rw0a = mg_dec_s8x4(ws.x, sc0), rw0b = mg_dec_s8x4(ws.y, sc0);
      const bfloat4 rw1a = mg_dec_s8x4(ws.z, sc1), rw1b = mg_dec_s8x4(ws.w, sc1);
      right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
      right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
      right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
      right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
      if (g == g0 && sub == 0u) op0.run(left, right, acc);
      else op.run(left, right, acc);
    }
  }
  #pragma unroll
  for (short e = 0; e < 4; ++e) {
    part[sg][hy][hx + e] = acc[e];
    part[sg][hy + 8u][hx + e] = acc[4 + e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
  for (uint r = rr; r < m_rem; r += NSG * 2u) {
    float v = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < NSG; ++s) v += part[s][r][cc];
    Y[ulong(m0 + r) * a.y_stride + n0 + cc] = OutT(v);
  }
}

template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_q8g64_nax_ks4(
    device const bfloat* X [[buffer(0)]], device const uint4* Wp [[buffer(1)]],
    device const half* Sp [[buffer(2)]], device OutT* Y [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4][16][16];
  mg_q8g64_nax_ks_impl<OutT, 4u>(X, Wp, Sp, Y, a, tg, sg, lane, part);
}

template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_q8g64_nax_ks8(
    device const bfloat* X [[buffer(0)]], device const uint4* Wp [[buffer(1)]],
    device const half* Sp [[buffer(2)]], device OutT* Y [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8][16][16];
  mg_q8g64_nax_ks_impl<OutT, 8u>(X, Wp, Sp, Y, a, tg, sg, lane, part);
}

template [[host_name("mg_q8g64_nax_ks4_bf16")]] kernel void mg_q8g64_nax_ks4<bfloat>(device const bfloat*, device const uint4*, device const half*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_q8g64_nax_ks4_f32")]]  kernel void mg_q8g64_nax_ks4<float>(device const bfloat*, device const uint4*, device const half*, device float*,  constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_q8g64_nax_ks8_bf16")]] kernel void mg_q8g64_nax_ks8<bfloat>(device const bfloat*, device const uint4*, device const half*, device bfloat*, constant DenseArgs&, uint2, ushort, ushort);
template [[host_name("mg_q8g64_nax_ks8_f32")]]  kernel void mg_q8g64_nax_ks8<float>(device const bfloat*, device const uint4*, device const half*, device float*,  constant DenseArgs&, uint2, ushort, ushort);

// Fused K-split=8 Metal 4 NAX Q8_g64 Gate + Up + SwiGLU (BM=16, BN=16, K=32).
// Grid: (N / 16, ceil(rows / 16), 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_q8g64_nax_ks8_gu_swiglu(
    device const bfloat* X [[buffer(0)]],
    device const uint4* Wgp [[buffer(1)]],
    device const half* Sgp [[buffer(2)]],
    device const uint4* Wup [[buffer(3)]],
    device const half* Sup [[buffer(4)]],
    device bfloat* ACT [[buffer(5)]],
    constant DenseArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint n0 = tg.x * 16u;
  const uint m0 = tg.y * 16u;
  if (m0 >= a.rows || n0 >= a.N) return;
  const uint m_rem = min(16u, a.rows - m0);
  const short2 hm = mg_df_ks4_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
  const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
  const uint groups = a.K >> 6;
  const uint g_per = groups >> 3;
  const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
  device const bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.x_stride + hx;
  device const bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.x_stride + hx;
  device const uint4* wgp = Wgp + (ulong(tg.x) * groups + g0) * 64u + uint(lane);
  device const half* sgp = Sgp + (ulong(tg.x) * groups + g0) * 16u;
  device const uint4* wup = Wup + (ulong(tg.x) * groups + g0) * 64u + uint(lane);
  device const half* sup = Sup + (ulong(tg.x) * groups + g0) * 16u;

  using namespace mpp::tensor_ops;
  constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> op;
  auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc_g = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc_u = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  for (uint g = g0; g < g1; ++g) {
    const float scg0 = float(sgp[hy]), scg1 = float(sgp[hy + 8u]); sgp += 16u;
    const float scu0 = float(sup[hy]), scu1 = float(sup[hy + 8u]); sup += 16u;
    const uint kb = g << 6;
    #pragma unroll
    for (uint sub = 0u; sub < 2u; ++sub) {
      const uint k0 = kb + (sub << 5);
      const bfloat4 lx0a = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k0) : z4;
      const bfloat4 lx1a = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k0) : z4;
      const bfloat4 lx0b = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k0 + 16u) : z4;
      const bfloat4 lx1b = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k0 + 16u) : z4;
      left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
      left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
      left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
      left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
      {
        const uint4 ws = *wgp; wgp += 32u;
        const bfloat4 rw0a = mg_dec_s8x4(ws.x, scg0), rw0b = mg_dec_s8x4(ws.y, scg0);
        const bfloat4 rw1a = mg_dec_s8x4(ws.z, scg1), rw1b = mg_dec_s8x4(ws.w, scg1);
        right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
        right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
        right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
        right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
        if (g == g0 && sub == 0u) op0.run(left, right, acc_g);
        else op.run(left, right, acc_g);
      }
      {
        const uint4 ws = *wup; wup += 32u;
        const bfloat4 rw0a = mg_dec_s8x4(ws.x, scu0), rw0b = mg_dec_s8x4(ws.y, scu0);
        const bfloat4 rw1a = mg_dec_s8x4(ws.z, scu1), rw1b = mg_dec_s8x4(ws.w, scu1);
        right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
        right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
        right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
        right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
        if (g == g0 && sub == 0u) op0.run(left, right, acc_u);
        else op.run(left, right, acc_u);
      }
    }
  }
  threadgroup float part_g[8][16][16];
  threadgroup float part_u[8][16][16];
  #pragma unroll
  for (short e = 0; e < 4; ++e) {
    part_g[sg][hy][hx + e] = acc_g[e];
    part_g[sg][hy + 8u][hx + e] = acc_g[4 + e];
    part_u[sg][hy][hx + e] = acc_u[e];
    part_u[sg][hy + 8u][hx + e] = acc_u[4 + e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
  for (uint r = rr; r < m_rem; r += 16u) {
    float sgv = 0.0f, suv = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) { sgv += part_g[s][r][cc]; suv += part_u[s][r][cc]; }
    const float gv = float(bfloat(sgv));
    const float uv = float(bfloat(suv));
    ACT[ulong(m0 + r) * a.y_stride + n0 + cc] = bfloat(mg_silu(gv) * uv);
  }
}

// 10. On-the-Fly Q4_g64 Packer + K-Split=8 Metal 4 NAX LM Head (0.75 GB, 0 acceptance loss on drafter lm_head!).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_q4g64_quant_packed(
    device const bfloat* W [[buffer(0)]],
    device uint4* Wp [[buffer(1)]],
    device half2* Sp [[buffer(2)]],
    constant Q8SetupArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tg.x, n_tile = tg.y, groups = a.K >> 6;
  const uint n0 = n_tile * 16u;
  if (g >= groups || n0 >= a.N) return;
  threadgroup uint w_tmp[16][8];
  device half2* sp_dst = Sp + (ulong(n_tile) * groups + g) * 16u;
  for (uint rr = sg; rr < 16u; rr += 4u) {
    const uint row = n0 + rr;
    const ulong base = ulong(row) * a.K + ulong(g) * 64u + 2u * lane;
    const float w0 = float(W[base]), w1 = float(W[base + 1u]);
    const float wmin = simd_min(min(w0, w1));
    const float wmax = simd_max(max(w0, w1));
    const half h_min_raw = half(wmin);
    const float h_min = float(h_min_raw);
    const float span = max(0.0f, wmax - h_min);
    const half h_sc_raw = half(span > 0.0f ? (span / 15.0f) : 0.0f);
    const float h_sc = float(h_sc_raw);
    const float inv = h_sc > 0.0f ? (1.0f / h_sc) : 0.0f;
    const uint q0 = uint(clamp(rint((w0 - h_min) * inv), 0.0f, 15.0f));
    const uint q1 = uint(clamp(rint((w1 - h_min) * inv), 0.0f, 15.0f));
    const uint p2 = q0 | (q1 << 4);
    const uint p4 = p2 | (simd_shuffle_down(p2, 1u) << 8);
    const uint p8 = p4 | (simd_shuffle_down(p4, 2u) << 16);
    if ((lane & 3u) == 0u) w_tmp[rr][lane >> 2] = p8;
    if (lane == 0u) sp_dst[rr] = half2(h_sc_raw, h_min_raw);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint hx = (lane & 8u) + ((lane & 1u) << 2);
    const uint hy = ((lane & 16u) >> 2) | ((lane >> 1) & 3u);
    const uint w_off = hx >> 3;
    const uint sub_w = (lane & 1u) << 2;
    Wp[(ulong(n_tile) * groups + g) * 32u + lane] = uint4(
        w_tmp[hy][sub_w + w_off],
        w_tmp[hy][sub_w + w_off + 2u],
        w_tmp[hy + 8u][sub_w + w_off],
        w_tmp[hy + 8u][sub_w + w_off + 2u]);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void mg_q4g64_nax_ks8_f32(
    device const bfloat* X [[buffer(0)]],
    device const uint4* Wp [[buffer(1)]],
    device const half2* Sp [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint n0 = tg.x * 16u;
  const uint m0 = tg.y * 16u;
  if (m0 >= a.rows || n0 >= a.N) return;
  const uint m_rem = min(16u, a.rows - m0);
  const short2 hm = mg_df_ks4_home(lane);
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
  const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
  const uint groups = a.K >> 6;
  const uint g_per = groups >> 3;
  const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
  const uint nib_shift = (hx & 4u) << 2;
  device const bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.x_stride + hx;
  device const bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.x_stride + hx;
  device const uint4* wp = Wp + (ulong(tg.x) * groups + g0) * 32u + uint(lane);
  device const half2* sp = Sp + (ulong(tg.x) * groups + g0) * 16u;

  using namespace mpp::tensor_ops;
  constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> op;
  auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc   = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  auto dec4 = [&](uint word, float2 sm) -> bfloat4 {
    const uint p = word >> nib_shift;
    return bfloat4(float4(float(p & 15u), float((p >> 4) & 15u), float((p >> 8) & 15u), float((p >> 12) & 15u)) * sm.x + sm.y);
  };
  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  const bool odd = (lane & 1u) != 0u;
  for (uint g = g0; g < g1; ++g) {
    const float2 sm0 = float2(sp[hy]), sm1 = float2(sp[hy + 8u]);
    sp += 16u;
    const uint4 w_my = *wp; wp += 32u;
    const uint kb = g << 6;
    #pragma unroll
    for (uint sub = 0u; sub < 2u; ++sub) {
      const uint k0 = kb + (sub << 5);
      const uint4 ws = ((sub == 0u) == !odd) ? w_my : simd_shuffle_xor(w_my, 1u);
      const bfloat4 lx0a = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k0) : z4;
      const bfloat4 lx1a = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k0) : z4;
      const bfloat4 lx0b = ok0 ? *reinterpret_cast<device const bfloat4*>(x0 + k0 + 16u) : z4;
      const bfloat4 lx1b = ok1 ? *reinterpret_cast<device const bfloat4*>(x1 + k0 + 16u) : z4;
      left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
      left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
      left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
      left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
      const bfloat4 rw0a = dec4(ws.x, sm0), rw0b = dec4(ws.y, sm0);
      const bfloat4 rw1a = dec4(ws.z, sm1), rw1b = dec4(ws.w, sm1);
      right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
      right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
      right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
      right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
      if (g == g0 && sub == 0u) op0.run(left, right, acc);
      else op.run(left, right, acc);
    }
  }
  threadgroup float part[8][16][16];
  #pragma unroll
  for (short e = 0; e < 4; ++e) {
    part[sg][hy][hx + e] = acc[e];
    part[sg][hy + 8u][hx + e] = acc[4 + e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
  for (uint r = rr; r < m_rem; r += 16u) {
    float v = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) v += part[s][r][cc];
    Y[ulong(m0 + r) * a.y_stride + n0 + cc] = v;
  }
}

// 13. Split-K Metal 4 NAX 16-row Non-Causal Sliding-Window GQA Attention for DFlash-2.
// Grid: (n_heads, splits, 1), TG: (128, 1, 1). Direct write when splits==1; writes part_o/m/l when splits>1.
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_df_attn_nax(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device float* part_o [[buffer(4)]],
    device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]],
    constant DfAttnArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  const uint h = tg.x;
  const uint sp = tg.y;
  if (h >= a.n_heads || sp >= a.splits || a.rows != 16u) return;
  const uint kvh = h / (a.n_heads / a.n_kv);

  const uint lo_min = (a.pos0 + 1u > a.window) ? (a.pos0 + 1u - a.window) : 0u;
  const uint hi = a.pos0 + 16u;
  const uint kb_start = lo_min + sp * 32u;
  const uint kb_step = a.splits * 32u;

  if (a.splits > 1u && kb_start >= hi) {
    if (lane == 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        const uint r = sg * 4u + i;
        const ulong idx = (ulong(r) * a.n_heads + h) * a.splits + sp;
        part_m[idx] = -INFINITY;
        part_l[idx] = 0.0f;
      }
    }
    return;
  }

  threadgroup bfloat sm_q[16u * 128u];
  threadgroup bfloat sm_kv[32u * 128u];
  threadgroup float sm_s[16u * 32u];
  threadgroup bfloat sm_p[16u * 32u];
  threadgroup float sm_a[16u];

  const uint t_row = tid >> 5;
  const uint t_col = tid & 31u;
  #pragma clang loop unroll(full)
  for (uint step = 0u; step < 4u; ++step) {
    const uint r = step * 4u + t_row;
    device const uint2* qp = reinterpret_cast<device const uint2*>(q + (ulong(r) * a.n_heads + h) * 128u);
    threadgroup uint2* sq = reinterpret_cast<threadgroup uint2*>(sm_q + r * 128u);
    sq[t_col] = qp[t_col];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(
      16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

  tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline> tq(sm_q, extents<int32_t, 128, 16>());
  tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> tkv(sm_kv, extents<int32_t, 128, 32>());
  tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline> ts(sm_s, extents<int32_t, 32, 16>());
  tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tp(sm_p, extents<int32_t, 32, 16>());

  auto ps = tp.slice(0, 0);
  auto vs = tkv.slice(0, 0);
  auto acc_lo = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ps)>, metal::remove_addrspace_t<decltype(vs)>, float>();
  auto acc_hi = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ps)>, metal::remove_addrspace_t<decltype(vs)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc_lo.get_capacity(); ++i) {
    acc_lo[i] = 0.0f;
    acc_hi[i] = 0.0f;
  }

  float m[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
  float l[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  uint row_lo[4];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    const uint p = a.pos0 + sg * 4u + i;
    row_lo[i] = (p + 1u > a.window) ? (p + 1u - a.window) : 0u;
  }

  const ulong slot_base = ulong(a.slot) * a.ring_size * a.n_kv * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;

  auto load_kv32 = [&](device const bfloat* cache, uint kb, uint bk) {
    #pragma clang loop unroll(full)
    for (uint step = 0u; step < 8u; ++step) {
      const uint j = step * 4u + t_row;
      threadgroup uint2* dst = reinterpret_cast<threadgroup uint2*>(sm_kv + j * 128u);
      if (j < bk) {
        const uint cpos = (kb + j) & a.ring_mask;
        device const uint2* src = reinterpret_cast<device const uint2*>(cache + slot_base + ulong(cpos) * step_stride + kvh_off);
        dst[t_col] = src[t_col];
      } else {
        dst[t_col] = uint2(0u, 0u);
      }
    }
  };

  for (uint kb = kb_start; kb < hi; kb += kb_step) {
    const uint bk = min(32u, hi - kb);
    load_kv32(k_cache, kb, bk);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      auto qa = tq.slice(0, 0);
      auto qb = tq.slice(64, 0);
      auto ka = tkv.slice(0, 0);
      auto kb_s = tkv.slice(64, 0);
      auto s = op_qk.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(ka)>, float>();
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < s.get_capacity(); ++i) s[i] = 0.0f;
      op_qk.run(qa, ka, s);
      op_qk.run(qb, kb_s, s);
      s.store(ts);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_pos = kb + lane;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      const uint r = sg * 4u + i;
      const bool ok_k = (lane < bk) && (k_pos >= row_lo[i]);
      const float sc = ok_k ? (sm_s[r * 32u + lane] * a.sm_scale) : -INFINITY;
      const float tm = simd_max(sc);
      const float nm = max(m[i], tm);
      const float alpha = (m[i] == -INFINITY) ? 0.0f : precise::exp(m[i] - nm);
      const float p = (ok_k && nm > -INFINITY) ? precise::exp(sc - nm) : 0.0f;
      l[i] = l[i] * alpha + simd_sum(p);
      m[i] = nm;
      sm_p[r * 32u + lane] = bfloat(p);
      if (lane == 0u) sm_a[r] = alpha;
    }
    load_kv32(v_cache, kb, bk);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc_lo.get_capacity(); ++i) {
      if (acc_lo.is_valid_element(i)) {
        const uint r = uint(acc_lo.get_multidimensional_index(i)[1]);
        acc_lo[i] *= sm_a[r];
        acc_hi[i] *= sm_a[r];
      }
    }
    {
      auto p_s = tp.slice(0, 0);
      auto va = tkv.slice(0, 0);
      auto vb = tkv.slice(64, 0);
      op_pv.run(p_s, va, acc_lo);
      op_pv.run(p_s, vb, acc_hi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (a.splits == 1u) {
    if (lane == 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        const uint r = sg * 4u + i;
        sm_a[r] = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc_lo.get_capacity(); ++i) {
      if (acc_lo.is_valid_element(i)) {
        const auto idx = acc_lo.get_multidimensional_index(i);
        const uint r = uint(idx[1]), d = uint(idx[0]);
        const float inv = sm_a[r];
        device bfloat* op = out + (ulong(r) * a.n_heads + h) * 128u;
        op[d] = bfloat(acc_lo[i] * inv);
        op[d + 64u] = bfloat(acc_hi[i] * inv);
      }
    }
  } else {
    if (lane == 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        const uint r = sg * 4u + i;
        const ulong idx = (ulong(r) * a.n_heads + h) * a.splits + sp;
        part_m[idx] = m[i];
        part_l[idx] = l[i];
      }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc_lo.get_capacity(); ++i) {
      if (acc_lo.is_valid_element(i)) {
        const auto idx = acc_lo.get_multidimensional_index(i);
        const uint r = uint(idx[1]), d = uint(idx[0]);
        const ulong base = ((ulong(r) * a.n_heads + h) * a.splits + sp) * 128u;
        part_o[base + d] = acc_lo[i];
        part_o[base + d + 64u] = acc_hi[i];
      }
    }
  }
}

// 14. Reduce Split-K DFlash-2 NAX attention partials -> final bf16 out.
// Grid: (n_heads / 4, rows, 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_df_attn_reduce(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant DfAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  if (r >= a.rows || h >= a.n_heads) return;
  const ulong base = (ulong(r) * a.n_heads + h) * a.splits;
  const uint d0 = lane * 4u;
  float m_max = -INFINITY;
  for (uint sp = 0u; sp < a.splits; ++sp) m_max = max(m_max, part_m[base + sp]);
  float4 acc = float4(0.0f);
  float l_tot = 0.0f;
  for (uint sp = 0u; sp < a.splits; ++sp) {
    const float ms = part_m[base + sp];
    const float ls = part_l[base + sp];
    if (ls > 0.0f && ms > -INFINITY) {
      const float w = precise::exp(ms - m_max);
      device const float* po = part_o + (base + sp) * 128u + d0;
      acc += float4(po[0], po[1], po[2], po[3]) * w;
      l_tot += ls * w;
    }
  }
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  device uint2* op = reinterpret_cast<device uint2*>(out + (ulong(r) * a.n_heads + h) * 128u);
  op[lane] = mg_pack_bf4(acc * inv_l);
}
#endif
