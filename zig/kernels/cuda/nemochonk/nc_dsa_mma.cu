// NemoChonk SM12.1 Sparse DSA: MMA 64x64 indexer, 2-pass 11-bit radix top-2048, and 256-th sparse MQA prefill.
#include "nc_common.cuh"

static constexpr uint32_t N_HEADS = 16;
static constexpr uint32_t HEAD_DIM = 256;
static constexpr uint32_t IDX_HEADS = 4;
static constexpr uint32_t IDX_DIM = 128;
static constexpr uint32_t FP8_IX_ROW = 132;
static constexpr float MQA_SCALE = 0.0625f;
static constexpr float IDX_W_SCALE = 0.04419417382415922f;

struct DsaRow {
  uint32_t slot;
  uint32_t pos;
  uint32_t anc_mask;
  uint32_t base_pos;
};

struct DsaArgs {
  uint32_t rows;
  uint32_t slot_keys;
  uint32_t topk;
  uint32_t use_sparse;
  uint32_t splits;
  uint32_t qkv_stride;
  uint32_t has_ix;
  uint32_t row_base;
};

__device__ __forceinline__ uint32_t nc_f32_ord(float v) {
  const uint32_t fb = __float_as_uint(v);
  return (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
}

// SM12.1 BF16 MMA 64x64 indexer scoring (4 heads fused, causal/non-sparse skip); grid ((len+63)/64, (rows+63)/64).
extern "C" __global__ void __launch_bounds__(256) nc_dsa_ix_scores_mma(
    const __nv_bfloat16* __restrict__ q_ix,
    const __nv_bfloat16* __restrict__ w_ix,
    const uint8_t* __restrict__ ix_cache,
    const DsaRow* __restrict__ mrows,
    float* __restrict__ scores,
    DsaArgs a) {
  constexpr uint32_t LD = 136u;
  __shared__ __nv_bfloat16 sm_k[64 * LD];
  __shared__ __nv_bfloat16 sm_q[64 * LD];
  __shared__ uint32_t sm_cend[64];
  __shared__ float sm_w[64][4];
  __shared__ uint32_t sm_max[8];
  __shared__ uint32_t sm_min[8];

  const uint32_t j0 = blockIdx.x * 64u;
  const uint32_t r0 = blockIdx.y * 64u;
  if (r0 >= a.rows) return;
  const uint32_t q_rem = (a.rows - r0 < 64u) ? (a.rows - r0) : 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;

  uint32_t c_val = 0u;
  uint32_t c_min_v = 0xFFFFFFFFu;
  if (tid < q_rem) {
    const uint32_t r = a.row_base + r0 + tid;
    c_val = mrows[r].pos + 1u;
    c_min_v = c_val;
    sm_cend[tid] = c_val;
    const __nv_bfloat16* wr = w_ix + static_cast<uint64_t>(r) * IDX_HEADS;
    sm_w[tid][0] = __bfloat162float(wr[0]) * IDX_W_SCALE;
    sm_w[tid][1] = __bfloat162float(wr[1]) * IDX_W_SCALE;
    sm_w[tid][2] = __bfloat162float(wr[2]) * IDX_W_SCALE;
    sm_w[tid][3] = __bfloat162float(wr[3]) * IDX_W_SCALE;
  }
  const uint32_t wmax = nc_warp_max_u32(c_val);
  const uint32_t wmin = nc_warp_min_u32(c_min_v);
  if (lane == 0u) { sm_max[sg] = wmax; sm_min[sg] = wmin; }
  __syncthreads();

  uint32_t max_cend = sm_max[0], min_cend = sm_min[0];
#pragma unroll
  for (uint32_t g = 1u; g < 8u; ++g) {
    if (sm_max[g] > max_cend) max_cend = sm_max[g];
    if (sm_min[g] < min_cend) min_cend = sm_min[g];
  }
  if (max_cend <= a.topk || j0 >= max_cend) return;

  const uint32_t k_rem = (max_cend - j0 < 64u) ? (max_cend - j0) : 64u;
  const uint64_t slot_off = static_cast<uint64_t>(mrows[a.row_base + r0].slot) * a.slot_keys;

  // Dequant 64 FP8 keys [64, 128] -> exact BF16 sm_k once (4 th/key, 32 elems/th; 0-ULP exact in BF16).
  {
    const uint32_t key = tid >> 2;
    const uint32_t sub = tid & 3u;
    const uint32_t c_base = sub * 32u;
    uint2* dst2 = reinterpret_cast<uint2*>(sm_k + key * LD + c_base);
    if (key < k_rem) {
      const uint8_t* kp = ix_cache + (slot_off + j0 + key) * FP8_IX_ROW;
      const float ksc256 = (*reinterpret_cast<const float*>(kp + 128)) * 256.0f;
      const uint32_t* kw = reinterpret_cast<const uint32_t*>(kp + c_base);
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        dst2[i] = nc_pack_bf4(nc_e4m3x4(__ldg(kw + i), ksc256));
      }
    } else {
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) dst2[i] = make_uint2(0u, 0u);
    }
  }

  float tot[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;

  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;
  const uint32_t wm = (sg >> 1) * 16u;
  const uint32_t wn = (sg & 1u) * 32u;
  const uint32_t ra = wm + gq, rb = ra + 8u;
  const uint32_t q_row = tid >> 2;
  const uint32_t q_sub = (tid & 3u) * 32u;

  for (uint32_t h = 0u; h < IDX_HEADS; ++h) {
    uint4* qdst = reinterpret_cast<uint4*>(sm_q + q_row * LD + q_sub);
    if (q_row < q_rem) {
      const uint64_t r_glob = static_cast<uint64_t>(a.row_base + r0 + q_row);
      const uint4* qsrc = reinterpret_cast<const uint4*>(
          q_ix + r_glob * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + q_sub);
      qdst[0] = __ldg(qsrc + 0);
      qdst[1] = __ldg(qsrc + 1);
      qdst[2] = __ldg(qsrc + 2);
      qdst[3] = __ldg(qsrc + 3);
    } else {
      qdst[0] = make_uint4(0u, 0u, 0u, 0u); qdst[1] = make_uint4(0u, 0u, 0u, 0u);
      qdst[2] = make_uint4(0u, 0u, 0u, 0u); qdst[3] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float d[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.0f;

#pragma unroll
    for (uint32_t kk = 0u; kk < IDX_DIM; kk += 16u) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_q + ra * LD + kk + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_q + rb * LD + kk + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_q + ra * LD + kk + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_q + rb * LD + kk + 8u + 2u * tl);
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t kr = wn + nt * 8u + gq;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_k + kr * LD + kk + 2u * tl);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_k + kr * LD + kk + 8u + 2u * tl);
        nc_mma_m16n8k16_bf16(d[nt], a0, a1, a2, a3, b0, b1);
      }
    }

    const float wa = (ra < q_rem) ? sm_w[ra][h] : 0.0f;
    const float wb = (rb < q_rem) ? sm_w[rb][h] : 0.0f;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      if (d[nt][0] > 0.0f) tot[nt][0] = fmaf(wa, d[nt][0], tot[nt][0]);
      if (d[nt][1] > 0.0f) tot[nt][1] = fmaf(wa, d[nt][1], tot[nt][1]);
      if (d[nt][2] > 0.0f) tot[nt][2] = fmaf(wb, d[nt][2], tot[nt][2]);
      if (d[nt][3] > 0.0f) tot[nt][3] = fmaf(wb, d[nt][3], tot[nt][3]);
    }
    if (h + 1u < IDX_HEADS) __syncthreads();
  }

  float* dst = scores + static_cast<uint64_t>(r0) * a.slot_keys + j0;
  if (q_rem == 64u && k_rem == 64u && (j0 + 64u) <= min_cend && min_cend > a.topk && ((a.slot_keys & 1u) == 0u)) {
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t c0 = wn + nt * 8u + 2u * tl;
      *reinterpret_cast<float2*>(dst + static_cast<uint64_t>(ra) * a.slot_keys + c0) = make_float2(tot[nt][0], tot[nt][1]);
      *reinterpret_cast<float2*>(dst + static_cast<uint64_t>(rb) * a.slot_keys + c0) = make_float2(tot[nt][2], tot[nt][3]);
    }
  } else {
    const uint32_t cea = (ra < q_rem) ? sm_cend[ra] : 0u;
    const uint32_t ceb = (rb < q_rem) ? sm_cend[rb] : 0u;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t c0 = wn + nt * 8u + 2u * tl;
      if (ra < q_rem && cea > a.topk) {
        if (j0 + c0 + 0u < cea) dst[static_cast<uint64_t>(ra) * a.slot_keys + c0 + 0u] = tot[nt][0];
        if (j0 + c0 + 1u < cea) dst[static_cast<uint64_t>(ra) * a.slot_keys + c0 + 1u] = tot[nt][1];
      }
      if (rb < q_rem && ceb > a.topk) {
        if (j0 + c0 + 0u < ceb) dst[static_cast<uint64_t>(rb) * a.slot_keys + c0 + 0u] = tot[nt][2];
        if (j0 + c0 + 1u < ceb) dst[static_cast<uint64_t>(rb) * a.slot_keys + c0 + 1u] = tot[nt][3];
      }
    }
  }
}

// Fast exact top-2048 selection: 2-pass 11-bit radix (optional 10-bit tie pass) + float4 + 1-pass extract.
extern "C" __global__ void __launch_bounds__(256) nc_dsa_ix_topk_fast(
    const float* __restrict__ scores,
    const DsaRow* __restrict__ mrows,
    uint32_t* __restrict__ topk_idx,
    DsaArgs a) {
  __shared__ uint32_t hist[2048];
  __shared__ uint32_t sg_tot[8];
  __shared__ uint32_t out_cnt;
  __shared__ uint32_t eq_cnt;
  __shared__ uint32_t sm_chosen;
  __shared__ uint32_t sm_cnt;
  __shared__ uint32_t sm_target;

  const uint32_t r_loc = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  if (r_loc >= a.rows) return;

  const uint32_t r = a.row_base + r_loc;
  const uint32_t c_end = mrows[r].pos + 1u;
  uint32_t* dst = topk_idx + static_cast<uint64_t>(r) * a.topk;
  if (c_end <= a.topk) {
    for (uint32_t j = t; j < c_end; j += 256u) dst[j] = j;
    return;
  }

  const float* sr = scores + static_cast<uint64_t>(r_loc) * a.slot_keys;
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(sr) & 15u) == 0u);
  const float4* sr4 = reinterpret_cast<const float4*>(sr);
  const uint32_t n4 = aligned4 ? (c_end >> 2) : 0u;
  const uint32_t tail_base = n4 << 2;

  auto find_bin_desc = [&](uint32_t nbins, uint32_t cur_target) {
    const uint32_t per_t = nbins >> 8;
    const uint32_t hi_bin = nbins - 1u - t * per_t;
    uint32_t my_sum = 0u;
    for (uint32_t k = 0u; k < per_t; ++k) my_sum += hist[hi_bin - k];
    const uint32_t excl = nc_warp_excl_scan_u32(my_sum, lane);
    if (lane == 31u) sg_tot[sg] = excl + my_sum;
    __syncthreads();
    uint32_t sg_off = 0u;
    for (uint32_t g = 0u; g < sg; ++g) sg_off += sg_tot[g];
    const uint32_t base = sg_off + excl;
    if (base < cur_target && base + my_sum >= cur_target) {
      uint32_t acc = base;
      for (uint32_t k = 0u; k < per_t; ++k) {
        const uint32_t b = hi_bin - k;
        const uint32_t c = hist[b];
        if (acc + c >= cur_target) {
          sm_chosen = b;
          sm_cnt = c;
          sm_target = cur_target - acc;
          break;
        }
        acc += c;
      }
    }
    __syncthreads();
  };

  uint32_t target = a.topk;
  uint32_t matched_prefix = 0u;
  uint32_t matched_mask = 0u;

  // Pass 1: top 11 bits [31:21] (2048 bins).
  for (uint32_t b = t; b < 2048u; b += 256u) hist[b] = 0u;
  __syncthreads();
  for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
    const float4 fv = __ldg(sr4 + j4);
    atomicAdd(&hist[nc_f32_ord(fv.x) >> 21u], 1u);
    atomicAdd(&hist[nc_f32_ord(fv.y) >> 21u], 1u);
    atomicAdd(&hist[nc_f32_ord(fv.z) >> 21u], 1u);
    atomicAdd(&hist[nc_f32_ord(fv.w) >> 21u], 1u);
  }
  for (uint32_t j = tail_base + t; j < c_end; j += 256u) {
    atomicAdd(&hist[nc_f32_ord(__ldg(sr + j)) >> 21u], 1u);
  }
  __syncthreads();
  find_bin_desc(2048u, target);
  matched_prefix = sm_chosen << 21u;
  matched_mask = 0xFFE00000u;
  target = sm_target;

  // Pass 2: middle 11 bits [20:10] (2048 bins) unless Pass 1 already exact.
  if (sm_cnt > 1u && target < sm_cnt) {
    for (uint32_t b = t; b < 2048u; b += 256u) hist[b] = 0u;
    __syncthreads();
    for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
      const float4 fv = __ldg(sr4 + j4);
      const uint32_t o0 = nc_f32_ord(fv.x), o1 = nc_f32_ord(fv.y);
      const uint32_t o2 = nc_f32_ord(fv.z), o3 = nc_f32_ord(fv.w);
      if ((o0 & matched_mask) == matched_prefix) atomicAdd(&hist[(o0 >> 10u) & 0x7FFu], 1u);
      if ((o1 & matched_mask) == matched_prefix) atomicAdd(&hist[(o1 >> 10u) & 0x7FFu], 1u);
      if ((o2 & matched_mask) == matched_prefix) atomicAdd(&hist[(o2 >> 10u) & 0x7FFu], 1u);
      if ((o3 & matched_mask) == matched_prefix) atomicAdd(&hist[(o3 >> 10u) & 0x7FFu], 1u);
    }
    for (uint32_t j = tail_base + t; j < c_end; j += 256u) {
      const uint32_t o = nc_f32_ord(__ldg(sr + j));
      if ((o & matched_mask) == matched_prefix) atomicAdd(&hist[(o >> 10u) & 0x7FFu], 1u);
    }
    __syncthreads();
    find_bin_desc(2048u, target);
    matched_prefix |= (sm_chosen << 10u);
    matched_mask |= (0x7FFu << 10u);
    target = sm_target;
  }

  // Pass 3: low 10 bits [9:0] (1024 bins) ONLY on rare 22-bit boundary tie.
  if (sm_cnt > 1u && target < sm_cnt) {
    for (uint32_t b = t; b < 1024u; b += 256u) hist[b] = 0u;
    __syncthreads();
    for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
      const float4 fv = __ldg(sr4 + j4);
      const uint32_t o0 = nc_f32_ord(fv.x), o1 = nc_f32_ord(fv.y);
      const uint32_t o2 = nc_f32_ord(fv.z), o3 = nc_f32_ord(fv.w);
      if ((o0 & matched_mask) == matched_prefix) atomicAdd(&hist[o0 & 0x3FFu], 1u);
      if ((o1 & matched_mask) == matched_prefix) atomicAdd(&hist[o1 & 0x3FFu], 1u);
      if ((o2 & matched_mask) == matched_prefix) atomicAdd(&hist[o2 & 0x3FFu], 1u);
      if ((o3 & matched_mask) == matched_prefix) atomicAdd(&hist[o3 & 0x3FFu], 1u);
    }
    for (uint32_t j = tail_base + t; j < c_end; j += 256u) {
      const uint32_t o = nc_f32_ord(__ldg(sr + j));
      if ((o & matched_mask) == matched_prefix) atomicAdd(&hist[o & 0x3FFu], 1u);
    }
    __syncthreads();
    find_bin_desc(1024u, target);
    matched_prefix |= sm_chosen;
    matched_mask = 0xFFFFFFFFu;
    target = sm_target;
  }

  // Single-pass extraction: strictly greater directly to dst; boundary ties stashed in hist[] if needed.
  const bool take_all_eq = (target >= sm_cnt);
  if (t == 0u) { out_cnt = 0u; eq_cnt = 0u; }
  __syncthreads();

  auto emit_one = [&](uint32_t ord, uint32_t j) {
    const uint32_t key = ord & matched_mask;
    if (key > matched_prefix || (take_all_eq && key == matched_prefix)) {
      const uint32_t pos = atomicAdd(&out_cnt, 1u);
      if (pos < a.topk) dst[pos] = j;
    } else if (!take_all_eq && key == matched_prefix) {
      const uint32_t ep = atomicAdd(&eq_cnt, 1u);
      if (ep < target && ep < 2048u) hist[ep] = j;
    }
  };

  for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
    const float4 fv = __ldg(sr4 + j4);
    const uint32_t j0 = j4 << 2;
    emit_one(nc_f32_ord(fv.x), j0 + 0u);
    emit_one(nc_f32_ord(fv.y), j0 + 1u);
    emit_one(nc_f32_ord(fv.z), j0 + 2u);
    emit_one(nc_f32_ord(fv.w), j0 + 3u);
  }
  for (uint32_t j = tail_base + t; j < c_end; j += 256u) {
    emit_one(nc_f32_ord(__ldg(sr + j)), j);
  }

  if (!take_all_eq) {
    __syncthreads();
    const uint32_t base = out_cnt;
    const uint32_t rem = (base < a.topk) ? (a.topk - base) : 0u;
    const uint32_t need = (target < rem) ? target : rem;
    for (uint32_t i = t; i < need; i += 256u) dst[base + i] = hist[i];
  }
}

// 256-thread (8-warp) BF16 Tensor Core MMA MQA prefill with cached sm_idx[32] & half registers (2x occupancy!).
extern "C" __global__ void __launch_bounds__(256) nc_dsa_mqa_prefill_sparse(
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
  __shared__ float sm_s[2][16 * 32];
  __shared__ __nv_bfloat16 sm_p[16 * LD_P];
  __shared__ float sm_eold[16];
  __shared__ float sm_l[16];
  __shared__ uint32_t sm_idx[32];

  const uint32_t r = blockIdx.x;
  if (r >= a.rows) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;

  const DsaRow mr = mrows[r];
  const uint32_t c_end = (mr.anc_mask != 0u) ? (mr.base_pos + static_cast<uint32_t>(__popc(mr.anc_mask))) : (mr.pos + 1u);
  const bool sparse = (a.use_sparse != 0u && (mr.pos + 1u) > a.topk);
  const uint32_t n_keys = sparse ? a.topk : c_end;
  const uint64_t slot_base = static_cast<uint64_t>(mr.slot) * a.slot_keys;
  const uint32_t* idx_row = topk_idx + static_cast<uint64_t>(r) * a.topk;
  const __nv_bfloat16* q_base = qkv + static_cast<uint64_t>(r) * a.qkv_stride;

  for (uint32_t i = tid; i < 512u; i += 256u) {
    const uint32_t h = i >> 5;
    const uint32_t c = (i & 31u) << 3;
    *reinterpret_cast<uint4*>(sm_q + h * LD_Q + c) = __ldg(reinterpret_cast<const uint4*>(q_base + h * HEAD_DIM + c));
  }
  if (sparse && tid < 32u) sm_idx[tid] = (tid < n_keys) ? __ldg(idx_row + tid) : 0u;
  __syncthreads();

  float m_row[2] = { -INFINITY, -INFINITY };
  float l_row[2] = { 0.0f, 0.0f };
  float o_acc[4][4];
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;

  const uint32_t sg_n = sg & 3u;
  const uint32_t sg_k = sg >> 2;
  const uint32_t k_beg = sg_k * 128u;
  const uint32_t k_row = sg_n * 8u + gq;

  for (uint32_t tile = 0u; tile < n_keys; tile += 32u) {
    for (uint32_t i = tid; i < 1024u; i += 256u) {
      const uint32_t j = i >> 5;
      const uint32_t c = (i & 31u) << 3;
      uint4* dst = reinterpret_cast<uint4*>(sm_kv.k + j * LD_Q + c);
      if (tile + j < n_keys) {
        const uint32_t kp = sparse ? sm_idx[j] : (tile + j);
        *dst = __ldg(reinterpret_cast<const uint4*>(kv_cache + (slot_base + kp) * 512u + c));
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    float s_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
      const uint32_t kcol = k_beg + kk;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_q + gq * LD_Q + kcol + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_q + (gq + 8u) * LD_Q + kcol + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_q + gq * LD_Q + kcol + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_q + (gq + 8u) * LD_Q + kcol + 8u + 2u * tl);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_kv.k + k_row * LD_Q + kcol + 2u * tl);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_kv.k + k_row * LD_Q + kcol + 8u + 2u * tl);
      nc_mma_m16n8k16_bf16(s_acc, a0, a1, a2, a3, b0, b1);
    }
    sm_s[sg_k][gq * 32u + sg_n * 8u + 2u * tl + 0u] = s_acc[0];
    sm_s[sg_k][gq * 32u + sg_n * 8u + 2u * tl + 1u] = s_acc[1];
    sm_s[sg_k][(gq + 8u) * 32u + sg_n * 8u + 2u * tl + 0u] = s_acc[2];
    sm_s[sg_k][(gq + 8u) * 32u + sg_n * 8u + 2u * tl + 1u] = s_acc[3];
    __syncthreads();

    const bool valid = (tile + lane < n_keys);
#pragma unroll
    for (uint32_t hi = 0u; hi < 2u; ++hi) {
      const uint32_t h = sg * 2u + hi;
      const float raw_s = sm_s[0][h * 32u + lane] + sm_s[1][h * 32u + lane];
      const float sv = valid ? (raw_s * MQA_SCALE) : -INFINITY;
      const float m_tile = nc_warp_max(sv);
      const float m_new = fmaxf(m_row[hi], m_tile);
      const float e_old = (m_row[hi] == -INFINITY) ? 0.0f : expf(m_row[hi] - m_new);
      const float p = valid ? expf(sv - m_new) : 0.0f;
      l_row[hi] = fmaf(l_row[hi], e_old, nc_warp_sum(p));
      m_row[hi] = m_new;
      sm_p[h * LD_P + lane] = __float2bfloat16(p);
      if (lane == 0u) sm_eold[h] = e_old;
    }

    for (uint32_t i = tid; i < 1024u; i += 256u) {
      const uint32_t j = i >> 5;
      const uint32_t c = (i & 31u) << 3;
      uint4 vq = make_uint4(0u, 0u, 0u, 0u);
      if (tile + j < n_keys) {
        const uint32_t kp = sparse ? sm_idx[j] : (tile + j);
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
    for (int dt = 0; dt < 4; ++dt) {
      o_acc[dt][0] *= eo0; o_acc[dt][1] *= eo0;
      o_acc[dt][2] *= eo1; o_acc[dt][3] *= eo1;
    }
#pragma unroll
    for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_p + gq * LD_P + kk + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_p + (gq + 8u) * LD_P + kk + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_p + gq * LD_P + kk + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_p + (gq + 8u) * LD_P + kk + 8u + 2u * tl);
#pragma unroll
      for (uint32_t dt = 0u; dt < 4u; ++dt) {
        const uint32_t d_row = sg * 32u + dt * 8u + gq;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_kv.vt + d_row * LD_VT + kk + 2u * tl);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_kv.vt + d_row * LD_VT + kk + 8u + 2u * tl);
        nc_mma_m16n8k16_bf16(o_acc[dt], a0, a1, a2, a3, b0, b1);
      }
    }
    if (tile + 32u < n_keys) {
      if (sparse && tid < 32u) sm_idx[tid] = (tile + 32u + tid < n_keys) ? __ldg(idx_row + tile + 32u + tid) : 0u;
      __syncthreads();
    }
  }

  if (lane == 0u) {
    sm_l[sg * 2u + 0u] = l_row[0];
    sm_l[sg * 2u + 1u] = l_row[1];
  }
  __syncthreads();

  const float inv0 = (sm_l[gq] > 0.0f) ? (1.0f / sm_l[gq]) : 0.0f;
  const float inv1 = (sm_l[gq + 8u] > 0.0f) ? (1.0f / sm_l[gq + 8u]) : 0.0f;
  __nv_bfloat16* y_base = out + static_cast<uint64_t>(r) * (N_HEADS * HEAD_DIM);
#pragma unroll
  for (uint32_t dt = 0u; dt < 4u; ++dt) {
    const uint32_t d0 = sg * 32u + dt * 8u + 2u * tl;
    *reinterpret_cast<uint32_t*>(y_base + gq * HEAD_DIM + d0) = nc_pack_bf2_u32(o_acc[dt][0] * inv0, o_acc[dt][1] * inv0);
    *reinterpret_cast<uint32_t*>(y_base + (gq + 8u) * HEAD_DIM + d0) = nc_pack_bf2_u32(o_acc[dt][2] * inv1, o_acc[dt][3] * inv1);
  }
}
