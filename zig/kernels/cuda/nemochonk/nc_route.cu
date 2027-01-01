// NemoChonk Wide Residual (3 streams), vectorized single-pass RMSNorm/LayerNorm, barrierless 32-thread Router
#include "nc_common.cuh"

struct WideArgs {
  uint32_t D;
  uint32_t rows;
  float eps;
  float max_forget;
  uint32_t has_extra;
  uint32_t has_read2;
};

struct NormArgs {
  uint32_t D;
  uint32_t x_stride;
  uint32_t y_stride;
  float eps;
};

struct RouteArgs {
  uint32_t experts;
  uint32_t topk;
  float routed_scale;
};

// Barrierless 32-thread top-k router (float4 coalesced fast path for E=512, bias preload + PDL).
extern "C" __global__ void __launch_bounds__(32) nc_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    RouteArgs a) {
  qmm_frag::grid_launch();
  const uint32_t r = blockIdx.x;
  const uint32_t lane = threadIdx.x;
  const float* lr = logits + static_cast<uint64_t>(r) * a.experts;
  const bool vec512 = (a.experts == 512u) && (((reinterpret_cast<uintptr_t>(lr) | reinterpret_cast<uintptr_t>(bias)) & 15u) == 0u);
  float keys[16], scores[16];
  if (vec512) {
    float4 bv4[4];
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) bv4[c] = __ldg(reinterpret_cast<const float4*>(bias) + c * 32u + lane);
    qmm_frag::grid_wait();
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
      const float4 lv = reinterpret_cast<const float4*>(lr)[c * 32u + lane];
      const float la[4] = { lv.x, lv.y, lv.z, lv.w };
      const float ba[4] = { bv4[c].x, bv4[c].y, bv4[c].z, bv4[c].w };
#pragma unroll
      for (uint32_t u = 0u; u < 4u; ++u) {
        const float sc = nc_sigmoid(la[u]);
        float ky = sc + ba[u];
        if (isnan(ky)) ky = INFINITY;
        keys[c * 4u + u] = ky;
        scores[c * 4u + u] = sc;
      }
    }
  } else {
    qmm_frag::grid_wait();
#pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
      const uint32_t id = lane + (j << 5);
      if (id < a.experts) {
        const float sc = nc_sigmoid(lr[id]);
        float ky = sc + __ldg(bias + id);
        if (isnan(ky)) ky = INFINITY;
        keys[j] = ky;
        scores[j] = sc;
      } else {
        keys[j] = -INFINITY;
        scores[j] = 0.0f;
      }
    }
  }

  float picked_scores[16];
  uint32_t picked_ids[16];
  for (uint32_t k = 0; k < a.topk; ++k) {
    float bv = -INFINITY;
    uint32_t bid = 0xFFFFFFFFu;
    float bsc = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
      const float kv = keys[j];
      const uint32_t id = vec512 ? (((j >> 2) * 32u + lane) * 4u + (j & 3u)) : (lane + (j << 5));
      if (kv > bv || (kv == bv && id < bid)) {
        bv = kv; bid = id; bsc = scores[j];
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const uint32_t oid = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
      const float osc = __shfl_xor_sync(0xFFFFFFFFu, bsc, off);
      if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; bsc = osc; }
    }
    if (vec512) {
      if (((bid >> 2) & 31u) == lane) keys[(((bid >> 7) & 3u) << 2) | (bid & 3u)] = -INFINITY;
    } else {
      if ((bid & 31u) == lane) keys[bid >> 5] = -INFINITY;
    }
    if (lane == 0u) {
      picked_ids[k] = bid;
      picked_scores[k] = bsc;
    }
  }
  if (lane == 0u) {
    float sum = 0.0f;
    for (uint32_t k = 0; k < a.topk; ++k) sum += picked_scores[k];
    const float inv = (sum > 0.0f) ? (a.routed_scale / sum) : 0.0f;
    for (uint32_t k = 0; k < a.topk; ++k) {
      topk_ids[static_cast<uint64_t>(r) * a.topk + k] = picked_ids[k];
      topk_w[static_cast<uint64_t>(r) * a.topk + k] = picked_scores[k] * inv;
    }
  }
}

// 2-stage 128-block parallel FP32 argmax over V = 262144 (lower id wins tie, NaN ignored). Grid: (128, rows, 1)
extern "C" __global__ void __launch_bounds__(256) nc_argmax_f32_part(
    const float* __restrict__ logits,
    uint2* __restrict__ parts,
    uint32_t V) {
  qmm_frag::grid_launch();
  __shared__ float sg_val[8];
  __shared__ uint32_t sg_id[8];
  const uint32_t p = blockIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t chunk = (V + 127u) / 128u;
  const uint32_t lo = p * chunk;
  const uint32_t hi = (lo + chunk < V) ? (lo + chunk) : V;
  const float* row = logits + static_cast<uint64_t>(r) * V;
  qmm_frag::grid_wait();
  float bv = -INFINITY;
  uint32_t bid = 0xFFFFFFFFu;
  for (uint32_t i = lo + t; i < hi; i += 256u) {
    const float v = row[i];
    if (v > bv || (v == bv && i < bid)) { bv = v; bid = i; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oid = __shfl_down_sync(0xFFFFFFFFu, bid, off);
    if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) { sg_val[sg] = bv; sg_id[sg] = bid; }
  __syncthreads();
  if (t == 0u) {
    float v = -INFINITY;
    uint32_t id = 0xFFFFFFFFu;
#pragma unroll
    for (uint32_t g = 0; g < 8u; ++g) {
      if (sg_val[g] > v || (sg_val[g] == v && sg_id[g] < id)) { v = sg_val[g]; id = sg_id[g]; }
    }
    parts[static_cast<uint64_t>(r) * 128u + p] = make_uint2(__float_as_uint(v), id);
  }
}

// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) nc_argmax_f32_join(
    const uint2* __restrict__ parts,
    uint32_t* __restrict__ out) {
  qmm_frag::grid_launch();
  __shared__ float sg_val[4];
  __shared__ uint32_t sg_id[4];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  qmm_frag::grid_wait();
  const uint2 pr = parts[static_cast<uint64_t>(r) * 128u + t];
  float bv = __uint_as_float(pr.x);
  uint32_t bid = pr.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oid = __shfl_down_sync(0xFFFFFFFFu, bid, off);
    if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) { sg_val[sg] = bv; sg_id[sg] = bid; }
  __syncthreads();
  if (t == 0u) {
    float v = -INFINITY;
    uint32_t id = 0u;
#pragma unroll
    for (uint32_t g = 0; g < 4u; ++g) {
      if (sg_val[g] > v || (sg_val[g] == v && sg_id[g] < id)) { v = sg_val[g]; id = sg_id[g]; }
    }
    out[r] = id;
  }
}

// Fused MTP input prep: embed(ids) + rms_norm(e, norm_e) + rms_norm(h, norm_h) -> concat [e_n, h_n]. Grid: (rows, 1
extern "C" __global__ void __launch_bounds__(256) nc_mtp_prep(
    const uint32_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ tok_emb_lo,
    const __nv_bfloat16* __restrict__ tok_emb_hi,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ cat_out,
    NormArgs a,
    uint32_t half_v) {
  qmm_frag::grid_launch();
  __shared__ float pe[8], ph[8];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t D = a.D, D4 = D >> 2;
  qmm_frag::grid_wait();
  const uint32_t tok = ids[r];
  const __nv_bfloat16* e_row = (tok < half_v)
      ? (tok_emb_lo + static_cast<uint64_t>(tok) * D)
      : (tok_emb_hi + static_cast<uint64_t>(tok - half_v) * D);
  const uint2* h_row = reinterpret_cast<const uint2*>(h_in + static_cast<uint64_t>(r) * D);
  float4 ev[4], hv[4];
  float sse = 0.0f, ssh = 0.0f;
  uint32_t cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 e4 = nc_load_bf16x4(e_row + d4 * 4u);
    const float4 h4 = nc_bf16x4(h_row[d4]);
    ev[cnt] = e4; hv[cnt] = h4;
    sse += nc_dot4(e4, e4);
    ssh += nc_dot4(h4, h4);
    cnt++;
  }
  sse = nc_warp_sum(sse);
  ssh = nc_warp_sum(ssh);
  if (lane == 0u) { pe[sg] = sse; ph[sg] = ssh; }
  __syncthreads();
  float tote = 0.0f, toth = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) { tote += pe[i]; toth += ph[i]; }
  const float rstde = rsqrtf(tote / static_cast<float>(D) + a.eps);
  const float rstdh = rsqrtf(toth / static_cast<float>(D) + a.eps);
  uint2* dst = reinterpret_cast<uint2*>(cat_out + static_cast<uint64_t>(r) * (2u * D));
  cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 nwe = nc_load_bf16x4(norm_e + d4 * 4u);
    const float4 nwh = nc_load_bf16x4(norm_h + d4 * 4u);
    dst[d4] = nc_pack_bf4(make_float4(
        ev[cnt].x * rstde * nwe.x, ev[cnt].y * rstde * nwe.y,
        ev[cnt].z * rstde * nwe.z, ev[cnt].w * rstde * nwe.w));
    dst[D4 + d4] = nc_pack_bf4(make_float4(
        hv[cnt].x * rstdh * nwh.x, hv[cnt].y * rstdh * nwh.y,
        hv[cnt].z * rstdh * nwh.z, hv[cnt].w * rstdh * nwh.w));
    cnt++;
  }
}

// Compact accepted non-contiguous speculative tree path rows in exact BF16 DSA KV + FP8 IX caches. Grid: 1, Block: 256.
extern "C" __global__ void __launch_bounds__(256) nc_dsa_compact_path(
    __nv_bfloat16* __restrict__ kv_cache,
    uint8_t* __restrict__ ix_cache,
    uint32_t slot,
    uint32_t slot_keys,
    uint32_t base_pos,
    uint32_t kept,
    uint64_t keep_path,
    uint32_t has_ix) {
  const uint32_t t = threadIdx.x;
  const uint64_t sbase = static_cast<uint64_t>(slot) * slot_keys + base_pos;
  for (uint32_t k = 1u; k < kept; ++k) {
    const uint32_t src = static_cast<uint32_t>((keep_path >> (k * 4u)) & 0xFu);
    if (src != k) {
      const __nv_bfloat16* ks = kv_cache + (sbase + src) * 512u;
      __nv_bfloat16* kd = kv_cache + (sbase + k) * 512u;
      kd[t] = ks[t];
      kd[256u + t] = ks[256u + t];
      if (has_ix != 0u && t < 132u) {
        ix_cache[(sbase + k) * 132u + t] = ix_cache[(sbase + src) * 132u + t];
      }
    }
    __syncthreads();
  }
}

struct Df2TreeWalkArgs {
  uint32_t slots, rank, top, vocab, max_nodes, root_branch, deep_branch;
  float softcap, inv_t, min_prob;
};

// GPU best-first CandidateSelector tree builder (32 warps, parent[m] < m, cum_p desc); parents_out[15] = count.
extern "C" __global__ void __launch_bounds__(1024) nc_df2_tree_walk(
    const float* __restrict__ UV,
    const uint32_t* __restrict__ UI,
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    Df2TreeWalkArgs a,
    uint32_t* __restrict__ seq,
    float* __restrict__ probs_out,
    int32_t* __restrict__ parents_out) {
  constexpr uint32_t FMAX = 64u;
  __shared__ float ah[256], cscore[32], cprob[32], f_cp[FMAX];
  __shared__ uint32_t f_tok[FMAX], f_dep[FMAX], f_used[FMAX];
  __shared__ int32_t f_par[FMAX];
  __shared__ uint32_t f_len, emitted, exp_tok, exp_slot, done_flag;
  __shared__ int32_t exp_idx;
  __shared__ float exp_cp;
  const uint32_t t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (t == 0u) {
    exp_tok = seq[0]; exp_idx = -1; exp_slot = 0u; exp_cp = 1.0f;
    f_len = 0u; emitted = 0u;
    done_flag = (exp_tok >= a.vocab || a.max_nodes == 0u || a.slots == 0u) ? 1u : 0u;
  }
  if (t < FMAX) f_used[t] = 0u;
  __syncthreads();
  const uint32_t max_n = (a.max_nodes < 15u) ? a.max_nodes : 15u;
  for (uint32_t step = 0u; step < max_n; ++step) {
    if (done_flag != 0u) break;
    if (exp_tok < a.vocab && exp_slot < a.slots) {
      if (t < a.rank) {
        ah[t] = nc_bf16_round(__bfloat162float(A[static_cast<uint64_t>(exp_tok) * a.rank + t]) *
                              __bfloat162float(H[static_cast<uint64_t>(exp_slot) * a.rank + t]));
      }
      __syncthreads();
      if (sg < a.top) {
        const uint32_t cand = UI[exp_slot * a.top + sg];
        float acc = 0.0f;
        if (cand < a.vocab) {
          const __nv_bfloat16* br = B + static_cast<uint64_t>(cand) * a.rank;
          if (a.rank == 256u) {
            const uint32_t off = lane * 8u;
            const float4 a0 = *reinterpret_cast<const float4*>(ah + off);
            const float4 a1 = *reinterpret_cast<const float4*>(ah + off + 4u);
            acc = nc_dot4(a0, nc_load_bf16x4(br + off)) + nc_dot4(a1, nc_load_bf16x4(br + off + 4u));
          } else {
            for (uint32_t j = lane; j < a.rank; j += 32u) acc = fmaf(ah[j], __bfloat162float(br[j]), acc);
          }
        }
        const float pair = nc_warp_sum(acc);
        if (lane == 0u) {
          float s = -INFINITY;
          if (cand < a.vocab) {
            s = nc_bf16_round(UV[exp_slot * a.top + sg] + nc_bf16_round(pair));
            if (a.softcap > 0.0f) s = a.softcap * tanhf(s / a.softcap);
          }
          cscore[sg] = isfinite(s) ? s : -INFINITY;
        }
      }
      __syncthreads();
      if (sg == 0u) {
        const float my_s = (lane < a.top) ? cscore[lane] : -INFINITY;
        const float best = nc_warp_max(my_s);
        const float p_num = (lane < a.top && isfinite(my_s) && isfinite(best))
            ? expf((my_s - best) * a.inv_t) : 0.0f;
        const float p_den = nc_warp_sum(p_num);
        if (lane < a.top) cprob[lane] = (p_den > 0.0f && isfinite(my_s)) ? (p_num / p_den) : 0.0f;
      }
      __syncthreads();
      if (t == 0u) {
        const uint32_t rb = (exp_idx < 0) ? a.root_branch : a.deep_branch;
        const uint32_t bcap = (rb < a.top) ? rb : a.top;
        uint32_t picked_mask = 0u;
        for (uint32_t rk = 0u; rk < bcap; ++rk) {
          float best_p = -1.0f;
          uint32_t best_c = 32u;
          for (uint32_t c = 0u; c < a.top; ++c) {
            if ((picked_mask & (1u << c)) != 0u) continue;
            const float pc = cprob[c];
            if (pc > best_p && UI[exp_slot * a.top + c] < a.vocab) { best_p = pc; best_c = c; }
          }
          if (best_c >= a.top || best_p <= 0.0f) break;
          picked_mask |= (1u << best_c);
          const float cp = exp_cp * best_p;
          if (cp < a.min_prob && !(emitted == 0u && f_len == 0u && rk == 0u)) break;
          uint32_t ins = FMAX;
          for (uint32_t j = 0u; j < f_len; ++j) if (f_used[j] == 0u) { ins = j; break; }
          if (ins == FMAX && f_len < FMAX) ins = f_len++;
          if (ins == FMAX) {
            float worst_p = cp;
            for (uint32_t j = 0u; j < FMAX; ++j) if (f_used[j] != 0u && f_cp[j] < worst_p) { worst_p = f_cp[j]; ins = j; }
          }
          if (ins < FMAX) {
            f_tok[ins] = UI[exp_slot * a.top + best_c];
            f_par[ins] = exp_idx; f_dep[ins] = exp_slot; f_cp[ins] = cp; f_used[ins] = 1u;
          }
        }
      }
      __syncthreads();
    }
    if (t == 0u) {
      uint32_t best_j = FMAX;
      float best_cp = -1.0f;
      uint32_t best_dep = 99u;
      for (uint32_t j = 0u; j < f_len; ++j) {
        if (f_used[j] == 0u) continue;
        const float cp = f_cp[j];
        if (cp > best_cp || (cp == best_cp && f_dep[j] < best_dep)) {
          best_cp = cp; best_dep = f_dep[j]; best_j = j;
        }
      }
      if (best_j >= FMAX) {
        done_flag = 1u;
      } else {
        f_used[best_j] = 0u;
        const uint32_t m = emitted;
        seq[1u + m] = f_tok[best_j]; parents_out[m] = f_par[best_j]; probs_out[m] = f_cp[best_j];
        emitted = m + 1u;
        exp_tok = f_tok[best_j]; exp_idx = static_cast<int32_t>(m);
        exp_slot = f_dep[best_j] + 1u; exp_cp = f_cp[best_j];
      }
    }
    __syncthreads();
  }
  if (t == 0u) parents_out[15] = static_cast<int32_t>(emitted);
}

// Adaptive top-k after nc_router_topk: folded slots ride pick 0 at weight 0 (nc_route_adaptive.cuh).
#include "nc_route_adaptive.cuh"
extern "C" __global__ void __launch_bounds__(32) nc_router_topk_adaptive(
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    nc_adaptive::Args a) {
  qmm_frag::grid_launch();
  const uint64_t r = blockIdx.x;
  if (threadIdx.x != 0u) return;
  qmm_frag::grid_wait();
  nc_adaptive::fold(topk_ids + r * a.topk, topk_w + r * a.topk, a);
}
