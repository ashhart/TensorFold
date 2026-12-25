// NemoChonk CUDA chunk-parallel 0-ULP exact Top-K DSA Pass-2 (DSMEM-free, CUDA-Graph-safe, sm_80..sm_121).
#include "nc_common.cuh"

static constexpr uint32_t NC_TOPK_PAR_CHUNKS = 64u;
static constexpr uint32_t NC_TOPK_PAR_THRESH = 8192u;
static constexpr uint32_t NC_TOPK_PAR_ROW_BYTES = 9216u;

struct DsaRow { uint32_t slot, pos, anc_mask, base_pos; };
struct DsaArgs { uint32_t rows, slot_keys, topk, use_sparse, splits, qkv_stride, has_ix, row_base, n_heads; };

struct TopkParRow {
  uint32_t hist[2048];
  uint32_t chunk_gt[NC_TOPK_PAR_CHUNKS];
  uint32_t chunk_eq[NC_TOPK_PAR_CHUNKS];
  uint32_t arrived[4];
  uint32_t matched_prefix;
  uint32_t matched_mask;
  uint32_t target;
  uint32_t done;
  uint32_t pass_done;
  uint32_t _pad[119];
};

static_assert(sizeof(TopkParRow) == NC_TOPK_PAR_ROW_BYTES, "TopkParRow size mismatch");

__device__ __forceinline__ uint32_t nc_topk_f32_ord(float v) {
  const uint32_t fb = __float_as_uint(v);
  return (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
}

__device__ __forceinline__ uint32_t nc_topk_atom_acqrel_add(uint32_t* addr, uint32_t val) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ uint32_t nc_topk_ld_acq(const uint32_t* addr) {
  uint32_t val;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
  return val;
}

__device__ __forceinline__ void nc_topk_find_bin_desc(
    const uint32_t* __restrict__ hist,
    uint32_t* __restrict__ sg_tot,
    uint32_t& sm_chosen,
    uint32_t& sm_cnt,
    uint32_t& sm_target,
    uint32_t nbins,
    uint32_t cur_target,
    uint32_t t,
    uint32_t sg,
    uint32_t lane) {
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
}

__device__ __forceinline__ void nc_topk_classify4(
    const float* __restrict__ sr,
    uint32_t j,
    uint32_t c_end,
    bool vec_ok,
    uint32_t matched_mask,
    uint32_t matched_prefix,
    uint32_t& gm,
    uint32_t& em) {
  float v[4];
  if (vec_ok && j + 4u <= c_end) {
    const float4 f = __ldg(reinterpret_cast<const float4*>(sr + j));
    v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
  } else {
    for (uint32_t k = 0u; k < 4u; ++k) v[k] = (j + k < c_end) ? __ldg(sr + j + k) : 0.0f;
  }
  gm = 0u;
  em = 0u;
#pragma unroll
  for (uint32_t k = 0u; k < 4u; ++k) {
    const uint32_t key = nc_topk_f32_ord(v[k]) & matched_mask;
    gm |= ((j + k < c_end && key > matched_prefix) ? 1u : 0u) << k;
    em |= ((j + k < c_end && key == matched_prefix) ? 1u : 0u) << k;
  }
}

__device__ __forceinline__ void nc_topk_emit_tiles(
    const float* __restrict__ sr,
    uint32_t* __restrict__ dst,
    uint32_t* __restrict__ sg_g,
    uint32_t* __restrict__ sg_e,
    uint32_t tile_lo,
    uint32_t tile_hi,
    uint32_t c_end,
    uint32_t topk,
    bool vec_ok,
    uint32_t matched_mask,
    uint32_t matched_prefix,
    uint32_t target,
    uint32_t g_base,
    uint32_t e_base,
    uint32_t sg,
    uint32_t lane) {
  const uint32_t c_tiles = tile_hi - tile_lo;
  const uint32_t wt_lo = tile_lo + ((sg * c_tiles) >> 3);
  const uint32_t wt_hi = tile_lo + (((sg + 1u) * c_tiles) >> 3);
  uint32_t g_cnt = 0u, e_cnt = 0u;
  for (uint32_t tl = wt_lo; tl < wt_hi; ++tl) {
    uint32_t gm, em;
    nc_topk_classify4(sr, (tl << 7) + lane * 4u, c_end, vec_ok, matched_mask, matched_prefix, gm, em);
    g_cnt += __popc(gm);
    e_cnt += __popc(em);
  }
#pragma unroll
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    g_cnt += __shfl_xor_sync(0xFFFFFFFFu, g_cnt, off);
    e_cnt += __shfl_xor_sync(0xFFFFFFFFu, e_cnt, off);
  }
  if (lane == 0u) { sg_g[sg] = g_cnt; sg_e[sg] = e_cnt; }
  __syncthreads();
  uint32_t g_run = g_base, e_run = e_base;
  for (uint32_t w = 0u; w < sg; ++w) { g_run += sg_g[w]; e_run += sg_e[w]; }
  for (uint32_t tl = wt_lo; tl < wt_hi; ++tl) {
    const uint32_t j0 = (tl << 7) + lane * 4u;
    uint32_t gm, em;
    nc_topk_classify4(sr, j0, c_end, vec_ok, matched_mask, matched_prefix, gm, em);
    const uint32_t pc = (static_cast<uint32_t>(__popc(gm)) << 16) | static_cast<uint32_t>(__popc(em));
    const uint32_t ex = nc_warp_excl_scan_u32(pc, lane);
    const uint32_t tot = __shfl_sync(0xFFFFFFFFu, ex + pc, 31);
    uint32_t gl = g_run + (ex >> 16);
    uint32_t el = e_run + (ex & 0xFFFFu);
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
      if ((gm >> k) & 1u) {
        const uint32_t pos = gl + ((el < target) ? el : target);
        ++gl;
        if (pos < topk) dst[pos] = j0 + k;
      } else if ((em >> k) & 1u) {
        const uint32_t rank = el++;
        if (rank < target && gl + rank < topk) dst[gl + rank] = j0 + k;
      }
    }
    g_run += tot >> 16;
    e_run += tot & 0xFFFFu;
  }
}

// 1. Init per-row state, or solve directly in 1 CTA when c_end <= NC_TOPK_PAR_THRESH.
extern "C" __global__ void __launch_bounds__(256, 4) nc_dsa_ix_topk_par_init(
    const float* __restrict__ scores,
    const DsaRow* __restrict__ mrows,
    uint32_t* __restrict__ topk_idx,
    TopkParRow* __restrict__ scr,
    DsaArgs a) {
  __shared__ uint32_t hist[2048];
  __shared__ uint32_t sg_tot[8], sg_g[8], sg_e[8];
  __shared__ uint32_t sm_chosen, sm_cnt, sm_target;

  const uint32_t r_loc = blockIdx.x, t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (r_loc >= a.rows) return;
  TopkParRow* row = scr + r_loc;
  if (a.topk == 0u) {
    if (t == 0u) row->done = 1u;
    return;
  }
  const uint32_t r = a.row_base + r_loc;
  const uint32_t c_end = mrows[r].pos + 1u;
  uint32_t* dst = topk_idx + static_cast<uint64_t>(r) * a.topk;
  if (c_end <= a.topk) {
    for (uint32_t j = t; j < c_end; j += 256u) dst[j] = j;
    if (t == 0u) row->done = 1u;
    return;
  }
  if (c_end > NC_TOPK_PAR_THRESH) {
    for (uint32_t b = t; b < 2048u; b += 256u) row->hist[b] = 0u;
    if (t < 4u) row->arrived[t] = 0u;
    if (t == 0u) {
      row->matched_prefix = 0u;
      row->matched_mask = 0u;
      row->target = a.topk;
      row->done = 0u;
      row->pass_done = 0u;
    }
    return;
  }

  const float* sr = scores + static_cast<uint64_t>(r_loc) * a.slot_keys;
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(sr) & 15u) == 0u);
  const uint32_t n4 = vec_ok ? (c_end >> 2) : 0u;
  uint32_t target = a.topk, matched_prefix = 0u, matched_mask = 0u;

  for (uint32_t b = t; b < 2048u; b += 256u) hist[b] = 0u;
  __syncthreads();
  for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
    const float4 fv = __ldg(reinterpret_cast<const float4*>(sr) + j4);
    const uint32_t b0 = nc_topk_f32_ord(fv.x) >> 21u, b1 = nc_topk_f32_ord(fv.y) >> 21u;
    const uint32_t b2 = nc_topk_f32_ord(fv.z) >> 21u, b3 = nc_topk_f32_ord(fv.w) >> 21u;
    if (b0 == b1 && b1 == b2 && b2 == b3) {
      atomicAdd(&hist[b0], 4u);
    } else {
      atomicAdd(&hist[b0], 1u); atomicAdd(&hist[b1], 1u);
      atomicAdd(&hist[b2], 1u); atomicAdd(&hist[b3], 1u);
    }
  }
  for (uint32_t j = (n4 << 2) + t; j < c_end; j += 256u) {
    atomicAdd(&hist[nc_topk_f32_ord(__ldg(sr + j)) >> 21u], 1u);
  }
  __syncthreads();
  nc_topk_find_bin_desc(hist, sg_tot, sm_chosen, sm_cnt, sm_target, 2048u, target, t, sg, lane);
  matched_prefix = sm_chosen << 21u;
  matched_mask = 0xFFE00000u;
  target = sm_target;

  if (sm_cnt > 1u && target < sm_cnt) {
    for (uint32_t b = t; b < 2048u; b += 256u) hist[b] = 0u;
    __syncthreads();
    for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
      const float4 fv = __ldg(reinterpret_cast<const float4*>(sr) + j4);
      const uint32_t o0 = nc_topk_f32_ord(fv.x), o1 = nc_topk_f32_ord(fv.y);
      const uint32_t o2 = nc_topk_f32_ord(fv.z), o3 = nc_topk_f32_ord(fv.w);
      if ((o0 & matched_mask) == matched_prefix) atomicAdd(&hist[(o0 >> 10u) & 0x7FFu], 1u);
      if ((o1 & matched_mask) == matched_prefix) atomicAdd(&hist[(o1 >> 10u) & 0x7FFu], 1u);
      if ((o2 & matched_mask) == matched_prefix) atomicAdd(&hist[(o2 >> 10u) & 0x7FFu], 1u);
      if ((o3 & matched_mask) == matched_prefix) atomicAdd(&hist[(o3 >> 10u) & 0x7FFu], 1u);
    }
    for (uint32_t j = (n4 << 2) + t; j < c_end; j += 256u) {
      const uint32_t o = nc_topk_f32_ord(__ldg(sr + j));
      if ((o & matched_mask) == matched_prefix) atomicAdd(&hist[(o >> 10u) & 0x7FFu], 1u);
    }
    __syncthreads();
    nc_topk_find_bin_desc(hist, sg_tot, sm_chosen, sm_cnt, sm_target, 2048u, target, t, sg, lane);
    matched_prefix |= (sm_chosen << 10u);
    matched_mask |= (0x7FFu << 10u);
    target = sm_target;
  }

  if (sm_cnt > 1u && target < sm_cnt) {
    for (uint32_t b = t; b < 1024u; b += 256u) hist[b] = 0u;
    __syncthreads();
    for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
      const float4 fv = __ldg(reinterpret_cast<const float4*>(sr) + j4);
      const uint32_t o0 = nc_topk_f32_ord(fv.x), o1 = nc_topk_f32_ord(fv.y);
      const uint32_t o2 = nc_topk_f32_ord(fv.z), o3 = nc_topk_f32_ord(fv.w);
      if ((o0 & matched_mask) == matched_prefix) atomicAdd(&hist[o0 & 0x3FFu], 1u);
      if ((o1 & matched_mask) == matched_prefix) atomicAdd(&hist[o1 & 0x3FFu], 1u);
      if ((o2 & matched_mask) == matched_prefix) atomicAdd(&hist[o2 & 0x3FFu], 1u);
      if ((o3 & matched_mask) == matched_prefix) atomicAdd(&hist[o3 & 0x3FFu], 1u);
    }
    for (uint32_t j = (n4 << 2) + t; j < c_end; j += 256u) {
      const uint32_t o = nc_topk_f32_ord(__ldg(sr + j));
      if ((o & matched_mask) == matched_prefix) atomicAdd(&hist[o & 0x3FFu], 1u);
    }
    __syncthreads();
    nc_topk_find_bin_desc(hist, sg_tot, sm_chosen, sm_cnt, sm_target, 1024u, target, t, sg, lane);
    matched_prefix |= sm_chosen;
    matched_mask = 0xFFFFFFFFu;
    target = sm_target;
  }

  const uint32_t ntile = (c_end + 127u) >> 7;
  nc_topk_emit_tiles(sr, dst, sg_g, sg_e, 0u, ntile, c_end, a.topk, vec_ok, matched_mask, matched_prefix, target,
                     0u, 0u, sg, lane);
  if (t == 0u) row->done = 1u;
}

// 2. Chunk-parallel radix histogram + last-CTA bin selection for pass in {0 (11b), 1 (11b), 2 (10b)}.
extern "C" __global__ void __launch_bounds__(256, 4) nc_dsa_ix_topk_par_hist(
    const float* __restrict__ scores,
    const DsaRow* __restrict__ mrows,
    TopkParRow* __restrict__ scr,
    DsaArgs a,
    uint32_t pass) {
  __shared__ uint32_t hist[2048];
  __shared__ uint32_t sg_tot[8];
  __shared__ uint32_t sm_chosen, sm_cnt, sm_target, sm_last;

  const uint32_t p = blockIdx.x, r_loc = blockIdx.y, t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (r_loc >= a.rows || p >= NC_TOPK_PAR_CHUNKS || pass > 2u) return;
  TopkParRow* row = scr + r_loc;
  if (row->done || row->pass_done) return;

  const uint32_t r = a.row_base + r_loc;
  const uint32_t c_end = mrows[r].pos + 1u;
  const uint32_t nbins = (pass == 2u) ? 1024u : 2048u;
  const uint32_t shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
  const uint32_t bmask = nbins - 1u;
  const uint32_t mpref = row->matched_prefix;
  const uint32_t mmask = row->matched_mask;

  for (uint32_t b = t; b < nbins; b += 256u) hist[b] = 0u;
  __syncthreads();

  const uint32_t ntile = (c_end + 127u) >> 7;
  const uint32_t tile_lo = static_cast<uint32_t>((static_cast<uint64_t>(p) * ntile) >> 6);
  const uint32_t tile_hi = static_cast<uint32_t>((static_cast<uint64_t>(p + 1u) * ntile) >> 6);
  const uint32_t j_lo = tile_lo << 7;
  const uint32_t j_hi_raw = tile_hi << 7;
  const uint32_t j_hi = (j_hi_raw < c_end) ? j_hi_raw : c_end;
  const uint32_t len = (j_hi > j_lo) ? (j_hi - j_lo) : 0u;

  const float* sr = scores + static_cast<uint64_t>(r_loc) * a.slot_keys;
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(sr) & 15u) == 0u);
  const uint32_t n4 = vec_ok ? (len >> 2) : 0u;
  const float4* sr4 = reinterpret_cast<const float4*>(sr + j_lo);

  if (pass == 0u) {
    for (uint32_t i4 = t; i4 < n4; i4 += 256u) {
      const float4 fv = __ldg(sr4 + i4);
      const uint32_t b0 = nc_topk_f32_ord(fv.x) >> 21u, b1 = nc_topk_f32_ord(fv.y) >> 21u;
      const uint32_t b2 = nc_topk_f32_ord(fv.z) >> 21u, b3 = nc_topk_f32_ord(fv.w) >> 21u;
      if (b0 == b1 && b1 == b2 && b2 == b3) {
        atomicAdd(&hist[b0], 4u);
      } else {
        atomicAdd(&hist[b0], 1u); atomicAdd(&hist[b1], 1u);
        atomicAdd(&hist[b2], 1u); atomicAdd(&hist[b3], 1u);
      }
    }
    for (uint32_t j = j_lo + (n4 << 2) + t; j < j_hi; j += 256u) {
      atomicAdd(&hist[nc_topk_f32_ord(__ldg(sr + j)) >> 21u], 1u);
    }
  } else {
    for (uint32_t i4 = t; i4 < n4; i4 += 256u) {
      const float4 fv = __ldg(sr4 + i4);
      const uint32_t o0 = nc_topk_f32_ord(fv.x), o1 = nc_topk_f32_ord(fv.y);
      const uint32_t o2 = nc_topk_f32_ord(fv.z), o3 = nc_topk_f32_ord(fv.w);
      if ((o0 & mmask) == mpref) atomicAdd(&hist[(o0 >> shift) & bmask], 1u);
      if ((o1 & mmask) == mpref) atomicAdd(&hist[(o1 >> shift) & bmask], 1u);
      if ((o2 & mmask) == mpref) atomicAdd(&hist[(o2 >> shift) & bmask], 1u);
      if ((o3 & mmask) == mpref) atomicAdd(&hist[(o3 >> shift) & bmask], 1u);
    }
    for (uint32_t j = j_lo + (n4 << 2) + t; j < j_hi; j += 256u) {
      const uint32_t o = nc_topk_f32_ord(__ldg(sr + j));
      if ((o & mmask) == mpref) atomicAdd(&hist[(o >> shift) & bmask], 1u);
    }
  }
  __syncthreads();

  for (uint32_t b = t; b < nbins; b += 256u) {
    const uint32_t c = hist[b];
    if (c != 0u) atomicAdd(&row->hist[b], c);
  }
  __threadfence();
  __syncthreads();

  if (t == 0u) {
    sm_last = (nc_topk_atom_acqrel_add(&row->arrived[pass], 1u) == NC_TOPK_PAR_CHUNKS - 1u) ? 1u : 0u;
  }
  __syncthreads();
  if (!sm_last) return;

  for (uint32_t b = t; b < nbins; b += 256u) {
    hist[b] = nc_topk_ld_acq(&row->hist[b]);
    if (pass < 2u) row->hist[b] = 0u;
  }
  __syncthreads();

  nc_topk_find_bin_desc(hist, sg_tot, sm_chosen, sm_cnt, sm_target, nbins, row->target, t, sg, lane);
  if (t == 0u) {
    row->matched_prefix = mpref | (sm_chosen << shift);
    row->matched_mask = mmask | (bmask << shift);
    row->target = sm_target;
    if (pass == 2u || sm_cnt <= 1u || sm_target >= sm_cnt) row->pass_done = 1u;
  }
}

// 3. Chunk-parallel count of strictly-greater and equal keys per chunk.
extern "C" __global__ void __launch_bounds__(256, 4) nc_dsa_ix_topk_par_count(
    const float* __restrict__ scores,
    const DsaRow* __restrict__ mrows,
    TopkParRow* __restrict__ scr,
    DsaArgs a) {
  __shared__ uint32_t sg_g[8], sg_e[8];

  const uint32_t p = blockIdx.x, r_loc = blockIdx.y, t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (r_loc >= a.rows || p >= NC_TOPK_PAR_CHUNKS) return;
  TopkParRow* row = scr + r_loc;
  if (row->done) return;

  const uint32_t r = a.row_base + r_loc;
  const uint32_t c_end = mrows[r].pos + 1u;
  const uint32_t mpref = row->matched_prefix;
  const uint32_t mmask = row->matched_mask;

  const uint32_t ntile = (c_end + 127u) >> 7;
  const uint32_t tile_lo = static_cast<uint32_t>((static_cast<uint64_t>(p) * ntile) >> 6);
  const uint32_t tile_hi = static_cast<uint32_t>((static_cast<uint64_t>(p + 1u) * ntile) >> 6);
  const uint32_t j_lo = tile_lo << 7;
  const uint32_t j_hi_raw = tile_hi << 7;
  const uint32_t j_hi = (j_hi_raw < c_end) ? j_hi_raw : c_end;
  const uint32_t len = (j_hi > j_lo) ? (j_hi - j_lo) : 0u;

  const float* sr = scores + static_cast<uint64_t>(r_loc) * a.slot_keys;
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(sr) & 15u) == 0u);
  const uint32_t n4 = vec_ok ? (len >> 2) : 0u;
  const float4* sr4 = reinterpret_cast<const float4*>(sr + j_lo);

  uint32_t g_cnt = 0u, e_cnt = 0u;
  for (uint32_t i4 = t; i4 < n4; i4 += 256u) {
    const float4 fv = __ldg(sr4 + i4);
    const uint32_t k0 = nc_topk_f32_ord(fv.x) & mmask, k1 = nc_topk_f32_ord(fv.y) & mmask;
    const uint32_t k2 = nc_topk_f32_ord(fv.z) & mmask, k3 = nc_topk_f32_ord(fv.w) & mmask;
    g_cnt += (k0 > mpref) + (k1 > mpref) + (k2 > mpref) + (k3 > mpref);
    e_cnt += (k0 == mpref) + (k1 == mpref) + (k2 == mpref) + (k3 == mpref);
  }
  for (uint32_t j = j_lo + (n4 << 2) + t; j < j_hi; j += 256u) {
    const uint32_t key = nc_topk_f32_ord(__ldg(sr + j)) & mmask;
    g_cnt += (key > mpref);
    e_cnt += (key == mpref);
  }
#pragma unroll
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    g_cnt += __shfl_xor_sync(0xFFFFFFFFu, g_cnt, off);
    e_cnt += __shfl_xor_sync(0xFFFFFFFFu, e_cnt, off);
  }
  if (lane == 0u) { sg_g[sg] = g_cnt; sg_e[sg] = e_cnt; }
  __syncthreads();
  if (t == 0u) {
    uint32_t gt = 0u, eq = 0u;
    for (uint32_t w = 0u; w < 8u; ++w) { gt += sg_g[w]; eq += sg_e[w]; }
    row->chunk_gt[p] = gt;
    row->chunk_eq[p] = eq;
  }
}

// 4. Chunk-parallel exact ascending index-ordered emission matching nc_dsa_ix_topk_fast byte-for-byte.
extern "C" __global__ void __launch_bounds__(256, 4) nc_dsa_ix_topk_par_scatter(
    const float* __restrict__ scores,
    const DsaRow* __restrict__ mrows,
    uint32_t* __restrict__ topk_idx,
    const TopkParRow* __restrict__ scr,
    DsaArgs a) {
  __shared__ uint32_t sg_g[8], sg_e[8];
  __shared__ uint32_t sm_g_base, sm_e_base, sm_my_gt, sm_my_eq;

  const uint32_t p = blockIdx.x, r_loc = blockIdx.y, t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (r_loc >= a.rows || p >= NC_TOPK_PAR_CHUNKS) return;
  const TopkParRow* row = scr + r_loc;
  if (row->done) return;

  if (sg == 0u) {
    uint32_t g_sum = 0u, e_sum = 0u;
    if (lane < p) { g_sum += row->chunk_gt[lane]; e_sum += row->chunk_eq[lane]; }
    if (lane + 32u < p) { g_sum += row->chunk_gt[lane + 32u]; e_sum += row->chunk_eq[lane + 32u]; }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
      g_sum += __shfl_xor_sync(0xFFFFFFFFu, g_sum, off);
      e_sum += __shfl_xor_sync(0xFFFFFFFFu, e_sum, off);
    }
    if (lane == 0u) {
      sm_g_base = g_sum;
      sm_e_base = e_sum;
      sm_my_gt = row->chunk_gt[p];
      sm_my_eq = row->chunk_eq[p];
    }
  }
  __syncthreads();

  const uint32_t target = row->target;
  if (sm_my_gt == 0u && (sm_my_eq == 0u || sm_e_base >= target)) return;

  const uint32_t r = a.row_base + r_loc;
  const uint32_t c_end = mrows[r].pos + 1u;
  const uint32_t ntile = (c_end + 127u) >> 7;
  const uint32_t tile_lo = static_cast<uint32_t>((static_cast<uint64_t>(p) * ntile) >> 6);
  const uint32_t tile_hi = static_cast<uint32_t>((static_cast<uint64_t>(p + 1u) * ntile) >> 6);
  const float* sr = scores + static_cast<uint64_t>(r_loc) * a.slot_keys;
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(sr) & 15u) == 0u);
  uint32_t* dst = topk_idx + static_cast<uint64_t>(r) * a.topk;

  nc_topk_emit_tiles(sr, dst, sg_g, sg_e, tile_lo, tile_hi, c_end, a.topk, vec_ok,
                     row->matched_mask, row->matched_prefix, target, sm_g_base, sm_e_base, sg, lane);
}
