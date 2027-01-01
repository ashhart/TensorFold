// NemoChonk SM12.1 Sparse DSA: swizzled ldmatrix indexer, 0-spill radix top-2048, pipelined MQA prefill.
#include "nc_common.cuh"

static constexpr uint32_t HEAD_DIM = 256;
static constexpr uint32_t IDX_HEADS = 4;
static constexpr uint32_t IDX_DIM = 128;
static constexpr uint32_t FP8_IX_ROW = 132;
static constexpr float MQA_SCALE = 0.0625f;
static constexpr float IDX_W_SCALE = 0.04419417382415922f;

struct DsaRow { uint32_t slot, pos, anc_mask, base_pos; };
struct DsaArgs { uint32_t rows, slot_keys, topk, use_sparse, splits, qkv_stride, has_ix, row_base, n_heads; };

__device__ __forceinline__ uint32_t nc_f32_ord(float v) {
  const uint32_t fb = __float_as_uint(v);
  return (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
}
__device__ __forceinline__ uint32_t nc_dsa_swiz128(uint32_t r, uint32_t c8) { return (r << 4) | (c8 ^ (r & 7u)); }
__device__ __forceinline__ uint32_t nc_dsa_swiz256(uint32_t r, uint32_t c8) { return (r << 5) | (c8 ^ (r & 7u)); }
__device__ __forceinline__ uint32_t nc_dsa_swiz32(uint32_t r, uint32_t c8)  { return (r << 2) | (c8 ^ ((r >> 1) & 3u)); }

// 1. SM12.1 BF16 MMA 64x64 indexer scoring with cp.async sm_q + XOR-swizzled ldmatrix (33.7 KiB -> 3 CTAs/SM!).
extern "C" __global__ void __launch_bounds__(256, 3) nc_dsa_ix_scores_mma(
    const __nv_bfloat16* q_ix,
    const __nv_bfloat16* w_ix,
    const uint8_t* ix_cache,
    const DsaRow* mrows,
    float* __restrict__ scores,
    DsaArgs a) {
  __shared__ uint4 sm_k[64u * 16u];  // 16 KiB
  __shared__ uint4 sm_q[64u * 16u];  // 16 KiB
  __shared__ uint32_t sm_cend[64];
  __shared__ float sm_w[64][4];
  __shared__ uint32_t sm_max[8];
  __shared__ uint32_t sm_min[8];
  qmm_frag::grid_launch();

  const uint32_t j0 = blockIdx.x * 64u, r0 = blockIdx.y * 64u;
  if (r0 >= a.rows) return;
  const uint32_t q_rem = (a.rows - r0 < 64u) ? (a.rows - r0) : 64u;
  const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
  qmm_frag::grid_wait();

  uint32_t c_val = 0u, c_min_v = 0xFFFFFFFFu;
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
  const uint32_t wmax = nc_warp_max_u32(c_val), wmin = nc_warp_min_u32(c_min_v);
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
  const uint32_t q_row = tid >> 2, q_c8_base = (tid & 3u) << 2;
  const uint64_t q_r_glob = static_cast<uint64_t>(a.row_base + r0 + ((q_row < q_rem) ? q_row : 0u));

  // Kick off cp.async for head 0 sm_q overlapped with FP8 -> BF16 dequant of sm_k!
  {
    const bool live = (q_row < q_rem);
    const __nv_bfloat16* qsrc = q_ix + q_r_glob * (IDX_HEADS * IDX_DIM) + (q_c8_base << 3);
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      nc_cp_async_cg_16_z(&sm_q[nc_dsa_swiz128(q_row, q_c8_base + i)], qsrc + (i << 3), live);
    }
    nc_cp_async_commit();
  }

  // Dequant 64 FP8 keys [64, 128] -> exact BF16 swizzled sm_k once (0-ULP exact!).
  {
    const uint32_t key = tid >> 2, c8_base = (tid & 3u) << 2;
    if (key < k_rem) {
      const uint8_t* kp = ix_cache + (slot_off + j0 + key) * FP8_IX_ROW;
      const float ksc256 = (*reinterpret_cast<const float*>(kp + 128)) * 256.0f;
      const uint32_t* kw = reinterpret_cast<const uint32_t*>(kp + (c8_base << 3));
#pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        const uint2 p0 = nc_pack_bf4(nc_e4m3x4(kw[i * 2u + 0u], ksc256));
        const uint2 p1 = nc_pack_bf4(nc_e4m3x4(kw[i * 2u + 1u], ksc256));
        sm_k[nc_dsa_swiz128(key, c8_base + i)] = make_uint4(p0.x, p0.y, p1.x, p1.y);
      }
    } else {
#pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) sm_k[nc_dsa_swiz128(key, c8_base + i)] = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  float tot[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;

  const uint32_t gq = lane >> 2, tl = lane & 3u;
  const uint32_t wm = (sg >> 1) * 16u, wn = (sg & 1u) * 32u;
  const uint32_t ra = wm + gq, rb = ra + 8u;
  const uint32_t a_r = wm + (lane & 15u), a_c = lane >> 4;
  const uint32_t b_r = wn + (lane & 7u), b_c = (lane >> 3) & 1u;

  for (uint32_t h = 0u; h < IDX_HEADS; ++h) {
    if (h > 0u) {
      const bool live = (q_row < q_rem);
      const __nv_bfloat16* qsrc = q_ix + q_r_glob * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + (q_c8_base << 3);
#pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        nc_cp_async_cg_16_z(&sm_q[nc_dsa_swiz128(q_row, q_c8_base + i)], qsrc + (i << 3), live);
      }
      nc_cp_async_commit();
    }
    nc_cp_async_wait<0>();
    __syncthreads();

    float d[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.0f;

#pragma unroll
    for (uint32_t k8 = 0u; k8 < 16u; k8 += 2u) {
      uint32_t a0, a1, a2, a3;
      nc_ldmatrix_x4(a0, a1, a2, a3, &sm_q[nc_dsa_swiz128(a_r, k8 ^ a_c)]);
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        uint32_t b0, b1;
        nc_ldmatrix_x2(b0, b1, &sm_k[nc_dsa_swiz128(b_r + nt * 8u, k8 ^ b_c)]);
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

// 2. Fast exact top-2048 selection: 0-spill 2-pass 11-bit radix, then index-ordered emission (deterministic).
extern "C" __global__ void __launch_bounds__(256, 4) nc_dsa_ix_topk_fast(
    const float* scores,
    const DsaRow* mrows,
    uint32_t* __restrict__ topk_idx,
    DsaArgs a) {
  __shared__ uint32_t hist[2048];
  __shared__ uint32_t sg_tot[8], sg_g[8], sg_e[8];
  __shared__ uint32_t sm_chosen, sm_cnt, sm_target;
  qmm_frag::grid_launch();

  const uint32_t r_loc = blockIdx.x, t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (r_loc >= a.rows) return;
  for (uint32_t b = t; b < 2048u; b += 256u) hist[b] = 0u;
  qmm_frag::grid_wait();
  const uint32_t r = a.row_base + r_loc;
  const uint32_t c_end = mrows[r].pos + 1u;
  uint32_t* dst = topk_idx + static_cast<uint64_t>(r) * a.topk;
  if (c_end <= a.topk) {
    for (uint32_t j = t; j < c_end; j += 256u) dst[j] = j;
    return;
  }

  const float* sr = scores + static_cast<uint64_t>(r_loc) * a.slot_keys;
  const uint32_t n4 = ((reinterpret_cast<uintptr_t>(sr) & 15u) == 0u) ? (c_end >> 2) : 0u;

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
        const uint32_t b = hi_bin - k, c = hist[b];
        if (acc + c >= cur_target) { sm_chosen = b; sm_cnt = c; sm_target = cur_target - acc; break; }
        acc += c;
      }
    }
    __syncthreads();
  };

  uint32_t target = a.topk, matched_prefix = 0u, matched_mask = 0u;

  __syncthreads();
  for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
    const float4 fv = reinterpret_cast<const float4*>(sr)[j4];
    const uint32_t b0 = nc_f32_ord(fv.x) >> 21u, b1 = nc_f32_ord(fv.y) >> 21u;
    const uint32_t b2 = nc_f32_ord(fv.z) >> 21u, b3 = nc_f32_ord(fv.w) >> 21u;
    if (b0 == b1 && b1 == b2 && b2 == b3) {
      atomicAdd(&hist[b0], 4u);
    } else {
      atomicAdd(&hist[b0], 1u); atomicAdd(&hist[b1], 1u);
      atomicAdd(&hist[b2], 1u); atomicAdd(&hist[b3], 1u);
    }
  }
  for (uint32_t j = (n4 << 2) + t; j < c_end; j += 256u) atomicAdd(&hist[nc_f32_ord(sr[j]) >> 21u], 1u);
  __syncthreads();
  find_bin_desc(2048u, target);
  matched_prefix = sm_chosen << 21u; matched_mask = 0xFFE00000u; target = sm_target;

  if (sm_cnt > 1u && target < sm_cnt) {
    for (uint32_t b = t; b < 2048u; b += 256u) hist[b] = 0u;
    __syncthreads();
    for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
      const float4 fv = reinterpret_cast<const float4*>(sr)[j4];
      const uint32_t o0 = nc_f32_ord(fv.x), o1 = nc_f32_ord(fv.y), o2 = nc_f32_ord(fv.z), o3 = nc_f32_ord(fv.w);
      if ((o0 & matched_mask) == matched_prefix) atomicAdd(&hist[(o0 >> 10u) & 0x7FFu], 1u);
      if ((o1 & matched_mask) == matched_prefix) atomicAdd(&hist[(o1 >> 10u) & 0x7FFu], 1u);
      if ((o2 & matched_mask) == matched_prefix) atomicAdd(&hist[(o2 >> 10u) & 0x7FFu], 1u);
      if ((o3 & matched_mask) == matched_prefix) atomicAdd(&hist[(o3 >> 10u) & 0x7FFu], 1u);
    }
    for (uint32_t j = (n4 << 2) + t; j < c_end; j += 256u) {
      const uint32_t o = nc_f32_ord(sr[j]);
      if ((o & matched_mask) == matched_prefix) atomicAdd(&hist[(o >> 10u) & 0x7FFu], 1u);
    }
    __syncthreads();
    find_bin_desc(2048u, target);
    matched_prefix |= (sm_chosen << 10u); matched_mask |= (0x7FFu << 10u); target = sm_target;
  }

  if (sm_cnt > 1u && target < sm_cnt) {
    for (uint32_t b = t; b < 1024u; b += 256u) hist[b] = 0u;
    __syncthreads();
    for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
      const float4 fv = reinterpret_cast<const float4*>(sr)[j4];
      const uint32_t o0 = nc_f32_ord(fv.x), o1 = nc_f32_ord(fv.y), o2 = nc_f32_ord(fv.z), o3 = nc_f32_ord(fv.w);
      if ((o0 & matched_mask) == matched_prefix) atomicAdd(&hist[o0 & 0x3FFu], 1u);
      if ((o1 & matched_mask) == matched_prefix) atomicAdd(&hist[o1 & 0x3FFu], 1u);
      if ((o2 & matched_mask) == matched_prefix) atomicAdd(&hist[o2 & 0x3FFu], 1u);
      if ((o3 & matched_mask) == matched_prefix) atomicAdd(&hist[o3 & 0x3FFu], 1u);
    }
    for (uint32_t j = (n4 << 2) + t; j < c_end; j += 256u) {
      const uint32_t o = nc_f32_ord(sr[j]);
      if ((o & matched_mask) == matched_prefix) atomicAdd(&hist[o & 0x3FFu], 1u);
    }
    __syncthreads();
    find_bin_desc(1024u, target);
    matched_prefix |= sm_chosen; matched_mask = 0xFFFFFFFFu; target = sm_target;
  }

  // Index-ordered emission: a warp owns a run of 128-key tiles, read coalesced; ties by index win up to `target`.
  const uint32_t ntile = (c_end + 127u) >> 7;
  const uint32_t t_lo = (sg * ntile) >> 3, t_hi = ((sg + 1u) * ntile) >> 3;
  auto classify = [&](uint32_t j, uint32_t& gm, uint32_t& em) {  // bit k: key j+k above / equal to the threshold
    float v[4];
    if (n4 != 0u && j + 4u <= c_end) {
      const float4 f = *reinterpret_cast<const float4*>(sr + j);
      v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    } else {
      for (uint32_t k = 0u; k < 4u; ++k) v[k] = (j + k < c_end) ? sr[j + k] : 0.0f;
    }
    gm = 0u; em = 0u;
    for (uint32_t k = 0u; k < 4u; ++k) {
      const uint32_t key = nc_f32_ord(v[k]) & matched_mask;
      gm |= ((j + k < c_end && key > matched_prefix) ? 1u : 0u) << k;
      em |= ((j + k < c_end && key == matched_prefix) ? 1u : 0u) << k;
    }
  };
  uint32_t g_cnt = 0u, e_cnt = 0u;
  for (uint32_t tl = t_lo; tl < t_hi; ++tl) {
    uint32_t gm, em;
    classify((tl << 7) + lane * 4u, gm, em);
    g_cnt += __popc(gm); e_cnt += __popc(em);
  }
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    g_cnt += __shfl_xor_sync(0xFFFFFFFFu, g_cnt, off); e_cnt += __shfl_xor_sync(0xFFFFFFFFu, e_cnt, off);
  }
  if (lane == 0u) { sg_g[sg] = g_cnt; sg_e[sg] = e_cnt; }
  __syncthreads();
  uint32_t g_run = 0u, e_run = 0u;
  for (uint32_t w = 0u; w < sg; ++w) { g_run += sg_g[w]; e_run += sg_e[w]; }
  for (uint32_t tl = t_lo; tl < t_hi; ++tl) {
    const uint32_t j0 = (tl << 7) + lane * 4u;
    uint32_t gm, em;
    classify(j0, gm, em);
    const uint32_t pc = (static_cast<uint32_t>(__popc(gm)) << 16) | static_cast<uint32_t>(__popc(em));
    const uint32_t ex = nc_warp_excl_scan_u32(pc, lane), tot = __shfl_sync(0xFFFFFFFFu, ex + pc, 31);
    uint32_t gl = g_run + (ex >> 16), el = e_run + (ex & 0xFFFFu);
    for (uint32_t k = 0u; k < 4u; ++k) {
      if ((gm >> k) & 1u) {
        const uint32_t pos = gl + ((el < target) ? el : target);
        ++gl;
        if (pos < a.topk) dst[pos] = j0 + k;
      } else if ((em >> k) & 1u) {
        const uint32_t rank = el++;
        if (rank < target && gl + rank < a.topk) dst[gl + rank] = j0 + k;
      }
    }
    g_run += tot >> 16; e_run += tot & 0xFFFFu;
  }
}

// 3. 256-th Pipelined cp.async + zero-transpose ldmatrix.x4.trans MQA prefill (0-ULP bit-exact!).
extern "C" __global__ void __launch_bounds__(256) nc_dsa_mqa_prefill_sparse(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* kv_cache,
    const DsaRow* mrows,
    const uint32_t* topk_idx,
    __nv_bfloat16* __restrict__ out,
    DsaArgs a) {
  __shared__ uint4 sm_q[16u * 32u];   //  8 KiB: [16, 256] swizzled
  __shared__ uint4 sm_k[32u * 32u];   // 16 KiB: K[32, 256] swizzled
  __shared__ uint4 sm_v[32u * 32u];   // 16 KiB: V[32, 256] swizzled -> 45.5 KiB total (2 CTAs/SM, full K/V overlap!)
  __shared__ float sm_s[2][16 * 32];  //  4 KiB
  __shared__ uint4 sm_p[16u * 4u];    //  1 KiB: [16, 32] swizzled (nc_dsa_swiz32)
  __shared__ float sm_eold[16];
  __shared__ float sm_l[16];
  __shared__ uint32_t sm_idx[2][32];
  qmm_frag::grid_launch();

  const uint32_t r = blockIdx.x, h_base = blockIdx.y * 16u;
  if (r >= a.rows || h_base >= a.n_heads) return;
  const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, gq = lane >> 2, tl = lane & 3u;
  qmm_frag::grid_wait();

  const DsaRow mr = mrows[r];
  const uint32_t c_end = (mr.anc_mask != 0u) ? (mr.base_pos + static_cast<uint32_t>(__popc(mr.anc_mask))) : (mr.pos + 1u);
  const bool sparse = (a.use_sparse != 0u && (mr.pos + 1u) > a.topk);
  const uint32_t n_keys = sparse ? a.topk : c_end;
  const uint64_t slot_base = static_cast<uint64_t>(mr.slot) * a.slot_keys;
  const uint32_t* idx_row = topk_idx + static_cast<uint64_t>(r) * a.topk;
  const __nv_bfloat16* q_base = qkv + static_cast<uint64_t>(r) * a.qkv_stride;

  // Stage Q[16, 256] via cp.async + load initial sm_idx[0]!
#pragma unroll
  for (uint32_t it = 0u; it < 2u; ++it) {
    const uint32_t i = tid + it * 256u;
    const uint32_t h = i >> 5, c8 = i & 31u;
    nc_cp_async_cg_16_z(&sm_q[nc_dsa_swiz256(h, c8)], q_base + (h_base + h) * HEAD_DIM + (c8 << 3), h_base + h < a.n_heads);
  }
  nc_cp_async_commit();
  if (sparse && tid < 32u) sm_idx[0][tid] = (tid < n_keys) ? idx_row[tid] : 0u;
  __syncthreads();

  auto issue_kv = [&](uint4* dst_buf, uint32_t tile_pos, uint32_t idx_buf, uint32_t kv_off) {
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
      const uint32_t i = tid + it * 256u;
      const uint32_t j = i >> 5, c8 = i & 31u;
      const bool live = (tile_pos + j < n_keys);
      const uint32_t kp = live ? (sparse ? sm_idx[idx_buf][j] : (tile_pos + j)) : 0u;
      nc_cp_async_cg_16_z(&dst_buf[nc_dsa_swiz256(j, c8)], kv_cache + (slot_base + kp) * 512u + kv_off + (c8 << 3), live);
    }
    nc_cp_async_commit();
  };

  if (n_keys > 0u) issue_kv(sm_k, 0u, 0u, 0u);

  float m_row[2] = { -INFINITY, -INFINITY };
  float l_row[2] = { 0.0f, 0.0f };
  float o_acc[4][4];
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;

  const uint32_t sg_n = sg & 3u, sg_k = sg >> 2;
  const uint32_t k8_beg = sg_k * 16u;
  const uint32_t q_a_r = lane & 15u, q_a_c = lane >> 4;
  const uint32_t k_b_r = sg_n * 8u + (lane & 7u), k_b_c = (lane >> 3) & 1u;
  const uint32_t v_kr_off = (((lane >> 3) & 1u) << 3) + (lane & 7u), v_nc_off = lane >> 4;
  const uint32_t v_c8_base = sg * 4u;
  __nv_bfloat16* sm_p_bf = reinterpret_cast<__nv_bfloat16*>(sm_p);

  uint32_t cur_ib = 0u;
  for (uint32_t tile = 0u; tile < n_keys; tile += 32u) {
    const bool has_next = (tile + 32u < n_keys);
    const uint32_t nxt_ib = cur_ib ^ 1u;
    nc_cp_async_wait<0>();
    __syncthreads();
    // Immediately kick off V[tile] -> sm_v AND load sm_idx[nxt] while QK MMA runs!
    issue_kv(sm_v, tile, cur_ib, 256u);
    if (has_next && sparse && tid < 32u) {
      sm_idx[nxt_ib][tid] = (tile + 32u + tid < n_keys) ? idx_row[tile + 32u + tid] : 0u;
    }
    const uint4* k_ptr = sm_k;

    float s_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (uint32_t k8 = 0u; k8 < 16u; k8 += 2u) {
      uint32_t a0, a1, a2, a3, b0, b1;
      nc_ldmatrix_x4(a0, a1, a2, a3, &sm_q[nc_dsa_swiz256(q_a_r, (k8_beg + k8) ^ q_a_c)]);
      nc_ldmatrix_x2(b0, b1, &k_ptr[nc_dsa_swiz256(k_b_r, (k8_beg + k8) ^ k_b_c)]);
      nc_mma_m16n8k16_bf16(s_acc, a0, a1, a2, a3, b0, b1);
    }
    sm_s[sg_k][gq * 32u + sg_n * 8u + 2u * tl + 0u] = s_acc[0];
    sm_s[sg_k][gq * 32u + sg_n * 8u + 2u * tl + 1u] = s_acc[1];
    sm_s[sg_k][(gq + 8u) * 32u + sg_n * 8u + 2u * tl + 0u] = s_acc[2];
    sm_s[sg_k][(gq + 8u) * 32u + sg_n * 8u + 2u * tl + 1u] = s_acc[3];
    __syncthreads();

    // All warps done reading sm_k -> immediately kick off K[tile+32] -> sm_k (overlaps softmax + PV MMA)!
    if (has_next) issue_kv(sm_k, tile + 32u, nxt_ib, 0u);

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
      sm_p_bf[nc_dsa_swiz32(h, lane >> 3) * 8u + (lane & 7u)] = __float2bfloat16(p);
      if (lane == 0u) sm_eold[h] = e_old;
    }

    if (has_next) nc_cp_async_wait<1>(); else nc_cp_async_wait<0>();
    const uint4* v_ptr = sm_v;
    __syncthreads();

    const float eo0 = sm_eold[gq], eo1 = sm_eold[gq + 8u];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      o_acc[dt][0] *= eo0; o_acc[dt][1] *= eo0;
      o_acc[dt][2] *= eo1; o_acc[dt][3] *= eo1;
    }
#pragma unroll
    for (uint32_t k8 = 0u; k8 < 4u; k8 += 2u) {
      uint32_t a0, a1, a2, a3;
      nc_ldmatrix_x4(a0, a1, a2, a3, &sm_p[nc_dsa_swiz32(q_a_r, k8 ^ q_a_c)]);
      const uint32_t vk = (k8 << 3) + v_kr_off;
#pragma unroll
      for (uint32_t dp = 0u; dp < 2u; ++dp) {
        uint32_t b0, b1, b2, b3;
        nc_ldmatrix_x4_trans(b0, b1, b2, b3, &v_ptr[nc_dsa_swiz256(vk, v_c8_base + dp * 2u + v_nc_off)]);
        nc_mma_m16n8k16_bf16(o_acc[dp * 2u + 0u], a0, a1, a2, a3, b0, b1);
        nc_mma_m16n8k16_bf16(o_acc[dp * 2u + 1u], a0, a1, a2, a3, b2, b3);
      }
    }
    cur_ib = nxt_ib;
    if (has_next) __syncthreads();
  }

  if (lane == 0u) { sm_l[sg * 2u + 0u] = l_row[0]; sm_l[sg * 2u + 1u] = l_row[1]; }
  __syncthreads();
  const float inv0 = (sm_l[gq] > 0.0f) ? (1.0f / sm_l[gq]) : 0.0f;
  const float inv1 = (sm_l[gq + 8u] > 0.0f) ? (1.0f / sm_l[gq + 8u]) : 0.0f;
  __nv_bfloat16* y_base = out + (static_cast<uint64_t>(r) * a.n_heads + h_base) * HEAD_DIM;
#pragma unroll
  for (uint32_t dt = 0u; dt < 4u; ++dt) {
    const uint32_t d0 = sg * 32u + dt * 8u + 2u * tl;
    if (h_base + gq < a.n_heads) *reinterpret_cast<uint32_t*>(y_base + gq * HEAD_DIM + d0) = nc_pack_bf2_u32(o_acc[dt][0] * inv0, o_acc[dt][1] * inv0);
    if (h_base + gq + 8u < a.n_heads) *reinterpret_cast<uint32_t*>(y_base + (gq + 8u) * HEAD_DIM + d0) = nc_pack_bf2_u32(o_acc[dt][2] * inv1, o_acc[dt][3] * inv1);
  }
}
