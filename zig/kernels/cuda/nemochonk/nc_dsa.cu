// NemoChonk NoPE DSA Sparse MQA (16 Q heads, 1 KV head, head_dim=256, topk=2048, exact BF16 KV + BF16 MMA prefill).
#include "nc_common.cuh"

static constexpr uint32_t HEAD_DIM = 256;
static constexpr uint32_t IDX_HEADS = 4;
static constexpr uint32_t IDX_DIM = 128;
static constexpr uint32_t FP8_IX_ROW = 132;
static constexpr float MQA_SCALE = 0.0625f;
static constexpr float IDX_W_SCALE = 0.04419417382415922f;

struct DsaRow { uint32_t slot, pos, anc_mask, base_pos; };

struct DsaArgs { uint32_t rows, slot_keys, topk, use_sparse, splits, qkv_stride, has_ix, row_base, n_heads; };

// Fused exact BF16 KV cache write + optional checkpoint-native FP8 Indexer K write in 1 launch.
extern "C" __global__ void __launch_bounds__(256) nc_dsa_kv_ix_write(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ kv_cache,
    const __nv_bfloat16* __restrict__ ln_w,
    const __nv_bfloat16* __restrict__ ln_b,
    uint8_t* __restrict__ ix_cache,
    const DsaRow* __restrict__ mrows,
    DsaArgs a) {
  // One shared array per reduction (sum, variance, amax): no warp overwrites a partial another warp may read.
  __shared__ float part_sum[4], part_var[4], part_max[4];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  if (r >= a.rows) return;
  const DsaRow mr = mrows[r];
  const uint64_t entry = static_cast<uint64_t>(mr.slot) * a.slot_keys + mr.pos;
  const __nv_bfloat16* qkv_row = qkv + static_cast<uint64_t>(r) * a.qkv_stride;
  const uint32_t q_dim = a.n_heads * HEAD_DIM;
  const __nv_bfloat16* k_src = qkv_row + q_dim;
  const __nv_bfloat16* v_src = k_src + 256;

  __nv_bfloat16* dst = kv_cache + entry * 512u;
  dst[t] = k_src[t];
  dst[256u + t] = v_src[t];

  if (a.has_ix) {
    float x = 0.0f;
    if (t < IDX_DIM) {
      x = __bfloat162float(qkv_row[q_dim + 512u + t]);
      const float s = nc_warp_sum(x);
      if (lane == 0u) part_sum[sg] = s;
    }
    __syncthreads();
    float diff = 0.0f;
    if (t < IDX_DIM) {
      const float mean = (part_sum[0] + part_sum[1] + part_sum[2] + part_sum[3]) * (1.0f / 128.0f);
      diff = x - mean;
      const float v = nc_warp_sum(diff * diff);
      if (lane == 0u) part_var[sg] = v;
    }
    __syncthreads();
    float normed = 0.0f;
    if (t < IDX_DIM) {
      const float var = (part_var[0] + part_var[1] + part_var[2] + part_var[3]) * (1.0f / 128.0f);
      normed = nc_bf16_round(fmaf(diff * rsqrtf(var + 1e-6f), __bfloat162float(ln_w[t]), __bfloat162float(ln_b[t])));
      const float am = nc_warp_max(fabsf(normed));
      if (lane == 0u) part_max[sg] = am;
    }
    __syncthreads();
    if (t < IDX_DIM) {
      const float amax = fmaxf(fmaxf(part_max[0], part_max[1]), fmaxf(part_max[2], part_max[3]));
      const uint8_t e8 = nc_amax_to_e8m0(fmaxf(amax, 1e-10f));
      const float sc = nc_e8m0(e8);
      const float inv = (e8 == 0u || sc == 0.0f) ? 0.0f : (1.0f / sc);
      uint8_t* idst = ix_cache + entry * FP8_IX_ROW;
      idst[t] = nc_fp8_quant(normed * inv);
      if (t == 0u) *reinterpret_cast<float*>(idst + 128) = (e8 == 0u ? 0.0f : sc);
    }
  }
}

// Compute indexer scores for sub-batch row r_loc (global row = a.row_base + r_loc).
extern "C" __global__ void __launch_bounds__(128) nc_dsa_ix_scores(
    const __nv_bfloat16* __restrict__ q_ix,
    const __nv_bfloat16* __restrict__ w_ix,
    const uint8_t* __restrict__ ix_cache,
    const DsaRow* __restrict__ mrows,
    float* __restrict__ scores,
    DsaArgs a) {
  __shared__ float sq[IDX_HEADS * IDX_DIM];
  __shared__ float sw[IDX_HEADS];
  const uint32_t r_loc = blockIdx.y;
  if (r_loc >= a.rows) return;
  const uint32_t r = a.row_base + r_loc;
  const DsaRow mr = mrows[r];
  const uint32_t c_end = mr.pos + 1u;
  if (c_end <= a.topk) return;
  const uint32_t j_base = blockIdx.x * 4u;
  if (j_base >= c_end) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;

  for (uint32_t i = tid; i < IDX_HEADS * IDX_DIM; i += 128u) {
    sq[i] = __bfloat162float(q_ix[static_cast<uint64_t>(r) * (IDX_HEADS * IDX_DIM) + i]);
  }
  if (tid < IDX_HEADS) sw[tid] = __bfloat162float(w_ix[static_cast<uint64_t>(r) * IDX_HEADS + tid]) * IDX_W_SCALE;
  __syncthreads();

  const uint32_t j = j_base + sg;
  if (j >= c_end) return;
  if (mr.anc_mask != 0u && j >= mr.base_pos) {
    const uint32_t bit = j - mr.base_pos;
    if (bit >= 32u || ((mr.anc_mask >> bit) & 1u) == 0u) {
      if (lane == 0u) scores[static_cast<uint64_t>(r_loc) * a.slot_keys + j] = -INFINITY;
      return;
    }
  }
  const uint8_t* kp = ix_cache + (static_cast<uint64_t>(mr.slot) * a.slot_keys + j) * FP8_IX_ROW;
  const float ksc256 = (*reinterpret_cast<const float*>(kp + 128)) * 256.0f;
  const uint32_t kw = *reinterpret_cast<const uint32_t*>(kp + lane * 4u);
  const float4 kv = nc_e4m3x4(kw, ksc256);

  float total = 0.0f;
#pragma unroll
  for (uint32_t h = 0; h < IDX_HEADS; ++h) {
    const float* qp = sq + h * IDX_DIM + lane * 4u;
    float d = qp[0] * kv.x + qp[1] * kv.y + qp[2] * kv.z + qp[3] * kv.w;
    d = nc_warp_sum(d);
    if (d > 0.0f) total = fmaf(sw[h], d, total);
  }
  if (lane == 0u) scores[static_cast<uint64_t>(r_loc) * a.slot_keys + j] = total;
}

// Exact top-2048 selection using 256-bin IEEE float radix threshold.
extern "C" __global__ void __launch_bounds__(256) nc_dsa_ix_topk(
    const float* __restrict__ scores,
    const DsaRow* __restrict__ mrows,
    uint32_t* __restrict__ topk_idx,
    DsaArgs a) {
  __shared__ uint32_t hist[256], w_cnt[8], eq_quota, thresh_prefix;
  const uint32_t r_loc = blockIdx.x;
  const uint32_t t = threadIdx.x;
  if (r_loc >= a.rows) return;
  const uint32_t r = a.row_base + r_loc;
  const uint32_t c_end = mrows[r].pos + 1u;
  uint32_t* dst = topk_idx + static_cast<uint64_t>(r) * a.topk;
  if (c_end <= a.topk) {
    for (uint32_t j = t; j < c_end; j += 256u) dst[j] = j;
    return;
  }
  const float* sr = scores + static_cast<uint64_t>(r_loc) * a.slot_keys;
  if (t == 0u) thresh_prefix = 0u;
  uint32_t target = a.topk;
  uint32_t matched_prefix = 0u;
  uint32_t matched_mask = 0u;

  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[t] = 0u;
    __syncthreads();
    for (uint32_t j = t; j < c_end; j += 256u) {
      const uint32_t fb = __float_as_uint(sr[j]);
      const uint32_t ord = (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
      if ((ord & matched_mask) == matched_prefix) {
        const uint32_t bin = (ord >> static_cast<uint32_t>(shift)) & 0xFFu;
        atomicAdd(&hist[bin], 1u);
      }
    }
    __syncthreads();
    if (t == 0u) {
      uint32_t acc = 0u;
      uint32_t chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (acc + c >= target) { chosen = static_cast<uint32_t>(b); target -= acc; break; }
        acc += c;
      }
      thresh_prefix = chosen;
    }
    __syncthreads();
    matched_prefix |= (thresh_prefix << static_cast<uint32_t>(shift));
    matched_mask |= (0xFFu << static_cast<uint32_t>(shift));
  }
  const uint32_t kth = matched_prefix;
  if (t == 0u) eq_quota = target;
  __syncthreads();
  const uint32_t sg = t >> 5, lane = t & 31u, lmask = (1u << lane) - 1u;
  uint32_t out_em = 0u, eq_em = 0u;
  for (uint32_t j0 = 0u; j0 < c_end && out_em < a.topk; j0 += 256u) {
    const uint32_t j = j0 + t;
    bool is_gt = false, is_eq = false;
    if (j < c_end) {
      const uint32_t fb = __float_as_uint(sr[j]);
      const uint32_t ord = (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
      is_gt = (ord > kth);
      is_eq = (ord == kth);
    }
    const uint32_t eq_m = __ballot_sync(0xFFFFFFFFu, is_eq);
    if (lane == 0u) w_cnt[sg] = __popc(eq_m);
    __syncthreads();
    uint32_t eq_pre = 0u, eq_tot = 0u;
    for (uint32_t w = 0u; w < 8u; ++w) { if (w < sg) eq_pre += w_cnt[w]; eq_tot += w_cnt[w]; }
    const bool take = is_gt || (is_eq && (eq_em + eq_pre + __popc(eq_m & lmask)) < eq_quota);
    __syncthreads();
    const uint32_t tk_m = __ballot_sync(0xFFFFFFFFu, take);
    if (lane == 0u) w_cnt[sg] = __popc(tk_m);
    __syncthreads();
    uint32_t tk_pre = 0u, tk_tot = 0u;
    for (uint32_t w = 0u; w < 8u; ++w) { if (w < sg) tk_pre += w_cnt[w]; tk_tot += w_cnt[w]; }
    const uint32_t pos = out_em + tk_pre + __popc(tk_m & lmask);
    if (take && pos < a.topk) dst[pos] = j;
    out_em += tk_tot;
    eq_em += eq_tot;
    __syncthreads();
  }
}

// Tiled BF16 Tensor Core MMA MQA prefill attention (16 Q heads x BK=32 keys/tile, unioned smem ~30 KiB).
extern "C" __global__ void __launch_bounds__(128) nc_dsa_mqa_prefill_mma(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ kv_cache,
    const DsaRow* __restrict__ mrows,
    const uint32_t* __restrict__ topk_idx,
    __nv_bfloat16* __restrict__ out,
    DsaArgs a) {
  constexpr uint32_t LD_Q = 264u;
  constexpr uint32_t LD_VT = 36u;
  constexpr uint32_t LD_P = 40u;
  __shared__ __nv_bfloat16 sm_q[16 * LD_Q];
  __shared__ union {
    __nv_bfloat16 k[32 * LD_Q];
    __nv_bfloat16 vt[256 * LD_VT];
  } sm_kv;
  __shared__ float sm_s[16 * 32];
  __shared__ __nv_bfloat16 sm_p[16 * LD_P];
  __shared__ float sm_eold[16];
  __shared__ float sm_l[16];

  const uint32_t r = blockIdx.x, h_base = blockIdx.y * 16u;
  if (r >= a.rows || h_base >= a.n_heads) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;

  const DsaRow mr = mrows[r];
  const uint32_t c_end = (mr.anc_mask != 0u) ? (mr.base_pos + static_cast<uint32_t>(__popc(mr.anc_mask))) : (mr.pos + 1u);
  const bool sparse = (a.use_sparse != 0u && c_end > a.topk);
  const uint32_t n_keys = sparse ? a.topk : c_end;
  const uint64_t slot_base = static_cast<uint64_t>(mr.slot) * a.slot_keys;
  const uint32_t* idx_row = topk_idx + static_cast<uint64_t>(r) * a.topk;
  const __nv_bfloat16* q_base = qkv + static_cast<uint64_t>(r) * a.qkv_stride;

  for (uint32_t i = tid; i < 512u; i += 128u) {
    const uint32_t h = i >> 5, c = (i & 31u) << 3;
    *reinterpret_cast<uint4*>(sm_q + h * LD_Q + c) = (h_base + h < a.n_heads)
        ? __ldg(reinterpret_cast<const uint4*>(q_base + (h_base + h) * HEAD_DIM + c)) : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  float m_row[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
  float l_row[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float o_acc[8][4];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    o_acc[dt][0] = 0.0f;
    o_acc[dt][1] = 0.0f;
    o_acc[dt][2] = 0.0f;
    o_acc[dt][3] = 0.0f;
  }

  for (uint32_t tile = 0u; tile < n_keys; tile += 32u) {
    for (uint32_t i = tid; i < 1024u; i += 128u) {
      const uint32_t j = i >> 5;
      const uint32_t c = (i & 31u) << 3;
      uint4* dst = reinterpret_cast<uint4*>(sm_kv.k + j * LD_Q + c);
      if (tile + j < n_keys) {
        const uint32_t kp = sparse ? idx_row[tile + j] : (tile + j);
        *dst = __ldg(reinterpret_cast<const uint4*>(kv_cache + (slot_base + kp) * 512u + c));
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    float s_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const uint32_t k_row = sg * 8u + gq;
#pragma unroll
    for (uint32_t kk = 0u; kk < HEAD_DIM; kk += 16u) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_q + gq * LD_Q + kk + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_q + (gq + 8u) * LD_Q + kk + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_q + gq * LD_Q + kk + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_q + (gq + 8u) * LD_Q + kk + 8u + 2u * tl);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_kv.k + k_row * LD_Q + kk + 2u * tl);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_kv.k + k_row * LD_Q + kk + 8u + 2u * tl);
      nc_mma_m16n8k16_bf16(s_acc, a0, a1, a2, a3, b0, b1);
    }
    sm_s[gq * 32u + sg * 8u + 2u * tl + 0u] = s_acc[0];
    sm_s[gq * 32u + sg * 8u + 2u * tl + 1u] = s_acc[1];
    sm_s[(gq + 8u) * 32u + sg * 8u + 2u * tl + 0u] = s_acc[2];
    sm_s[(gq + 8u) * 32u + sg * 8u + 2u * tl + 1u] = s_acc[3];
    __syncthreads();

    const bool valid = (tile + lane < n_keys);
#pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
      const uint32_t h = sg * 4u + hi;
      const float sv = valid ? (sm_s[h * 32u + lane] * MQA_SCALE) : -INFINITY;
      const float m_tile = nc_warp_max(sv);
      const float m_new = fmaxf(m_row[hi], m_tile);
      const float e_old = (m_row[hi] == -INFINITY) ? 0.0f : expf(m_row[hi] - m_new);
      const float p = valid ? expf(sv - m_new) : 0.0f;
      l_row[hi] = fmaf(l_row[hi], e_old, nc_warp_sum(p));
      m_row[hi] = m_new;
      sm_p[h * LD_P + lane] = __float2bfloat16(p);
      if (lane == 0u) sm_eold[h] = e_old;
    }

    for (uint32_t i = tid; i < 1024u; i += 128u) {
      const uint32_t j = i >> 5;
      const uint32_t c = (i & 31u) << 3;
      uint4 vq = make_uint4(0u, 0u, 0u, 0u);
      if (tile + j < n_keys) {
        const uint32_t kp = sparse ? idx_row[tile + j] : (tile + j);
        vq = __ldg(reinterpret_cast<const uint4*>(kv_cache + (slot_base + kp) * 512u + 256u + c));
      }
      const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vq);
#pragma unroll
      for (uint32_t e = 0u; e < 8u; ++e) sm_kv.vt[(c + e) * LD_VT + j] = vb[e];
    }
    __syncthreads();

    const float eo0 = sm_eold[gq];
    const float eo1 = sm_eold[gq + 8u];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      o_acc[dt][0] *= eo0;
      o_acc[dt][1] *= eo0;
      o_acc[dt][2] *= eo1;
      o_acc[dt][3] *= eo1;
    }
#pragma unroll
    for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_p + gq * LD_P + kk + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_p + (gq + 8u) * LD_P + kk + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_p + gq * LD_P + kk + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_p + (gq + 8u) * LD_P + kk + 8u + 2u * tl);
#pragma unroll
      for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d_row = sg * 64u + dt * 8u + gq;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_kv.vt + d_row * LD_VT + kk + 2u * tl);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_kv.vt + d_row * LD_VT + kk + 8u + 2u * tl);
        nc_mma_m16n8k16_bf16(o_acc[dt], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  if (lane == 0u) {
#pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) sm_l[sg * 4u + hi] = l_row[hi];
  }
  __syncthreads();

  const float inv0 = (sm_l[gq] > 0.0f) ? (1.0f / sm_l[gq]) : 0.0f;
  const float inv1 = (sm_l[gq + 8u] > 0.0f) ? (1.0f / sm_l[gq + 8u]) : 0.0f;
  __nv_bfloat16* y_base = out + (static_cast<uint64_t>(r) * a.n_heads + h_base) * HEAD_DIM;
#pragma unroll
  for (uint32_t dt = 0u; dt < 8u; ++dt) {
    const uint32_t d0 = sg * 64u + dt * 8u + 2u * tl;
    if (h_base + gq < a.n_heads) {
      y_base[gq * HEAD_DIM + d0 + 0u] = __float2bfloat16(o_acc[dt][0] * inv0);
      y_base[gq * HEAD_DIM + d0 + 1u] = __float2bfloat16(o_acc[dt][1] * inv0);
    }
    if (h_base + gq + 8u < a.n_heads) {
      y_base[(gq + 8u) * HEAD_DIM + d0 + 0u] = __float2bfloat16(o_acc[dt][2] * inv1);
      y_base[(gq + 8u) * HEAD_DIM + d0 + 1u] = __float2bfloat16(o_acc[dt][3] * inv1);
    }
  }
}

// Map logical key index to physical KV slot for exact bit-identical split-K boundaries on trees.
__device__ __forceinline__ uint32_t nc_tree_key(DsaRow mr, uint32_t idx) {
  if (mr.anc_mask == 0u || idx < mr.base_pos) return idx;
  uint32_t m = mr.anc_mask;
  for (uint32_t k = idx - mr.base_pos; k > 0u; --k) m &= (m - 1u);
  return mr.base_pos + static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
}

// Direct single-pass exact BF16 MQA attention (splits == 1, small rows).
extern "C" __global__ void __launch_bounds__(256) nc_dsa_mqa_direct(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ kv_cache,
    const DsaRow* __restrict__ mrows,
    const uint32_t* __restrict__ topk_idx,
    __nv_bfloat16* __restrict__ out,
    DsaArgs a) {
  __shared__ float sk[HEAD_DIM];
  __shared__ float sv[HEAD_DIM];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  if (r >= a.rows) return;
  const DsaRow mr = mrows[r];
  const uint32_t c_end = (mr.anc_mask != 0u) ? (mr.base_pos + static_cast<uint32_t>(__popc(mr.anc_mask))) : (mr.pos + 1u);
  const bool sparse = (a.use_sparse != 0u && c_end > a.topk);
  const uint32_t n_keys = sparse ? a.topk : c_end;

  const uint32_t h0 = blockIdx.z * 16u + sg * 2u, h1 = h0 + 1u;
  const bool v0 = (h0 < a.n_heads), v1 = (h1 < a.n_heads);
  const __nv_bfloat16* q_base = qkv + static_cast<uint64_t>(r) * a.qkv_stride;
  float q0[8], q1[8], acc0[8], acc1[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t d = lane * 8u + i;
    q0[i] = v0 ? (__bfloat162float(q_base[h0 * HEAD_DIM + d]) * MQA_SCALE) : 0.0f;
    q1[i] = v1 ? (__bfloat162float(q_base[h1 * HEAD_DIM + d]) * MQA_SCALE) : 0.0f;
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }
  float m0 = -INFINITY, l0 = 0.0f;
  float m1 = -INFINITY, l1 = 0.0f;
  const uint64_t slot_base = static_cast<uint64_t>(mr.slot) * a.slot_keys;
  const uint32_t* idx_row = topk_idx + static_cast<uint64_t>(r) * a.topk;

  for (uint32_t idx = 0; idx < n_keys; ++idx) {
    const uint32_t key_pos = sparse ? idx_row[idx] : nc_tree_key(mr, idx);
    const __nv_bfloat16* kvp = kv_cache + (slot_base + key_pos) * 512u;
    sk[t] = __bfloat162float(__ldg(kvp + t));
    sv[t] = __bfloat162float(__ldg(kvp + 256u + t));
    __syncthreads();

    float s0 = 0.0f, s1 = 0.0f;
    float vv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t d = lane * 8u + i;
      const float kd = sk[d];
      vv[i] = sv[d];
      s0 = fmaf(q0[i], kd, s0);
      s1 = fmaf(q1[i], kd, s1);
    }
    s0 = nc_warp_sum(s0);
    s1 = nc_warp_sum(s1);

    const float nm0 = fmaxf(m0, s0);
    const float e_old0 = (m0 == -INFINITY) ? 0.0f : expf(m0 - nm0);
    const float e_new0 = expf(s0 - nm0);
    l0 = fmaf(l0, e_old0, e_new0);
    m0 = nm0;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc0[i] = fmaf(acc0[i], e_old0, e_new0 * vv[i]);

    const float nm1 = fmaxf(m1, s1);
    const float e_old1 = (m1 == -INFINITY) ? 0.0f : expf(m1 - nm1);
    const float e_new1 = expf(s1 - nm1);
    l1 = fmaf(l1, e_old1, e_new1);
    m1 = nm1;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc1[i] = fmaf(acc1[i], e_old1, e_new1 * vv[i]);
    __syncthreads();
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  __nv_bfloat16* y0 = out + (static_cast<uint64_t>(r) * a.n_heads + h0) * HEAD_DIM + lane * 8u;
  __nv_bfloat16* y1 = out + (static_cast<uint64_t>(r) * a.n_heads + h1) * HEAD_DIM + lane * 8u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (v0) y0[i] = __float2bfloat16(acc0[i] * inv0);
    if (v1) y1[i] = __float2bfloat16(acc1[i] * inv1);
  }
}

// Split-K exact BF16 MQA attention (splits > 1): long-context decode & CUDA-graph friendly.
extern "C" __global__ void __launch_bounds__(256) nc_dsa_mqa_attend(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ kv_cache,
    const DsaRow* __restrict__ mrows,
    const uint32_t* __restrict__ topk_idx,
    float* __restrict__ partial,
    DsaArgs a) {
  __shared__ float sk[HEAD_DIM];
  __shared__ float sv[HEAD_DIM];
  const uint32_t split = blockIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  if (r >= a.rows || split >= a.splits) return;
  const DsaRow mr = mrows[r];
  const uint32_t c_end = (mr.anc_mask != 0u) ? (mr.base_pos + static_cast<uint32_t>(__popc(mr.anc_mask))) : (mr.pos + 1u);
  const bool sparse = (a.use_sparse != 0u && c_end > a.topk);
  const uint32_t n_keys = sparse ? a.topk : c_end;

  const uint32_t h0 = blockIdx.z * 16u + sg * 2u, h1 = h0 + 1u;
  const bool v0 = (h0 < a.n_heads), v1 = (h1 < a.n_heads);
  const __nv_bfloat16* q_base = qkv + static_cast<uint64_t>(r) * a.qkv_stride;
  float q0[8], q1[8], acc0[8], acc1[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t d = lane * 8u + i;
    q0[i] = v0 ? (__bfloat162float(q_base[h0 * HEAD_DIM + d]) * MQA_SCALE) : 0.0f;
    q1[i] = v1 ? (__bfloat162float(q_base[h1 * HEAD_DIM + d]) * MQA_SCALE) : 0.0f;
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }
  float m0 = -INFINITY, l0 = 0.0f;
  float m1 = -INFINITY, l1 = 0.0f;

  const uint32_t chunk = (n_keys + a.splits - 1u) / a.splits;
  const uint32_t k_beg = split * chunk;
  const uint32_t k_end = (k_beg + chunk < n_keys) ? (k_beg + chunk) : n_keys;
  const uint64_t slot_base = static_cast<uint64_t>(mr.slot) * a.slot_keys;
  const uint32_t* idx_row = topk_idx + static_cast<uint64_t>(r) * a.topk;

  for (uint32_t idx = k_beg; idx < k_end; ++idx) {
    const uint32_t key_pos = sparse ? idx_row[idx] : nc_tree_key(mr, idx);
    const __nv_bfloat16* kvp = kv_cache + (slot_base + key_pos) * 512u;
    sk[t] = __bfloat162float(__ldg(kvp + t));
    sv[t] = __bfloat162float(__ldg(kvp + 256u + t));
    __syncthreads();

    float s0 = 0.0f, s1 = 0.0f;
    float vv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t d = lane * 8u + i;
      const float kd = sk[d];
      vv[i] = sv[d];
      s0 = fmaf(q0[i], kd, s0);
      s1 = fmaf(q1[i], kd, s1);
    }
    s0 = nc_warp_sum(s0);
    s1 = nc_warp_sum(s1);

    const float nm0 = fmaxf(m0, s0);
    const float e_old0 = (m0 == -INFINITY) ? 0.0f : expf(m0 - nm0);
    const float e_new0 = expf(s0 - nm0);
    l0 = fmaf(l0, e_old0, e_new0);
    m0 = nm0;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc0[i] = fmaf(acc0[i], e_old0, e_new0 * vv[i]);

    const float nm1 = fmaxf(m1, s1);
    const float e_old1 = (m1 == -INFINITY) ? 0.0f : expf(m1 - nm1);
    const float e_new1 = expf(s1 - nm1);
    l1 = fmaf(l1, e_old1, e_new1);
    m1 = nm1;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc1[i] = fmaf(acc1[i], e_old1, e_new1 * vv[i]);
    __syncthreads();
  }

  const uint64_t p_stride = HEAD_DIM + 2u;
  float* p0 = partial + ((static_cast<uint64_t>(r) * a.n_heads + h0) * a.splits + split) * p_stride;
  float* p1 = partial + ((static_cast<uint64_t>(r) * a.n_heads + h1) * a.splits + split) * p_stride;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (v0) p0[lane * 8u + i] = acc0[i];
    if (v1) p1[lane * 8u + i] = acc1[i];
  }
  if (lane == 0u) {
    if (v0) { p0[HEAD_DIM + 0u] = m0; p0[HEAD_DIM + 1u] = l0; }
    if (v1) { p1[HEAD_DIM + 0u] = m1; p1[HEAD_DIM + 1u] = l1; }
  }
}

// Merge split-K partials into output [rows, n_heads * 256] bf16.
extern "C" __global__ void __launch_bounds__(256) nc_dsa_mqa_merge(
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ out,
    DsaArgs a) {
  const uint32_t h = blockIdx.x, r = blockIdx.y;
  const uint32_t t = threadIdx.x;
  if (h >= a.n_heads || r >= a.rows) return;
  const uint64_t p_stride = HEAD_DIM + 2u;
  const float* base = partial + (static_cast<uint64_t>(r) * a.n_heads + h) * a.splits * p_stride;
  float mmax = -INFINITY;
  for (uint32_t s = 0; s < a.splits; ++s) {
    const float ms = base[s * p_stride + HEAD_DIM + 0u];
    if (ms > mmax) mmax = ms;
  }
  float ltot = 0.0f;
  float acc = 0.0f;
  for (uint32_t s = 0; s < a.splits; ++s) {
    const float ms = base[s * p_stride + HEAD_DIM + 0u];
    const float ls = base[s * p_stride + HEAD_DIM + 1u];
    if (ls > 0.0f) {
      const float w = expf(ms - mmax);
      ltot = fmaf(ls, w, ltot);
      acc = fmaf(base[s * p_stride + t], w, acc);
    }
  }
  out[static_cast<uint64_t>(r) * (a.n_heads * HEAD_DIM) + h * HEAD_DIM + t] =
      __float2bfloat16(ltot > 0.0f ? (acc / ltot) : 0.0f);
}
