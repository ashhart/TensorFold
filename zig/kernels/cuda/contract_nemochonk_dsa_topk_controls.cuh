// Planted controls for NemoChonk CUDA chunk-parallel Top-K (nc_dsa_topk_par.cu): each breaks its target gate.
#pragma once

struct NcCtlDsaRow { uint32_t slot, pos, anc_mask, base_pos; };
struct NcCtlDsaArgs { uint32_t rows, slot_keys, topk, use_sparse, splits, qkv_stride, has_ix, row_base, n_heads; };

struct NcCtlTopkParRow {
  uint32_t hist[2048];
  uint32_t chunk_gt[64];
  uint32_t chunk_eq[64];
  uint32_t arrived[4];
  uint32_t matched_prefix;
  uint32_t matched_mask;
  uint32_t target;
  uint32_t done;
  uint32_t pass_done;
  uint32_t _pad[119];
};

static __device__ __forceinline__ uint32_t nc_ctl_f32_ord(float v) {
  const uint32_t fb = __float_as_uint(v);
  return (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
}

// Control (shapes): stops radix refinement after pass 1, leaving the low 10 mantissa bits unresolved.
extern "C" __global__ void __launch_bounds__(256) nc_ctl_dsa_ix_topk_par_drop_pass2(
    const float* __restrict__ scores,
    const NcCtlDsaRow* __restrict__ mrows,
    NcCtlTopkParRow* __restrict__ scr,
    NcCtlDsaArgs a,
    uint32_t pass) {
  (void)scores;
  (void)mrows;
  (void)pass;
  const uint32_t p = blockIdx.x, r_loc = blockIdx.y, t = threadIdx.x;
  if (r_loc >= a.rows || p != 0u || t != 0u) return;
  NcCtlTopkParRow* row = scr + r_loc;
  if (!row->done) row->pass_done = 1u;
}

// Control (shapes): omits the last equal-key tie in scatter (off-by-one tie quota).
extern "C" __global__ void __launch_bounds__(256) nc_ctl_dsa_ix_topk_par_bad_tie(
    const float* __restrict__ scores,
    const NcCtlDsaRow* __restrict__ mrows,
    uint32_t* __restrict__ topk_idx,
    const NcCtlTopkParRow* __restrict__ scr,
    NcCtlDsaArgs a) {
  (void)scores;
  const uint32_t p = blockIdx.x, r_loc = blockIdx.y, t = threadIdx.x;
  if (r_loc >= a.rows || p != 0u || t != 0u) return;
  const NcCtlTopkParRow* row = scr + r_loc;
  if (row->done || a.topk == 0u) return;
  const uint32_t r = a.row_base + r_loc;
  const uint32_t c_end = mrows[r].pos + 1u;
  if (c_end <= a.topk) return;
  uint32_t* dst = topk_idx + static_cast<uint64_t>(r) * a.topk;
  dst[a.topk - 1u] = 0xFFFFFFFFu;
}

// Control (values): writes one u32 past the output buffer end to trip the rig buffer guard.
extern "C" __global__ void __launch_bounds__(256) nc_ctl_dsa_ix_topk_par_oob(
    const float* __restrict__ scores,
    const NcCtlDsaRow* __restrict__ mrows,
    uint32_t* __restrict__ topk_idx,
    const NcCtlTopkParRow* __restrict__ scr,
    NcCtlDsaArgs a) {
  (void)scores;
  (void)mrows;
  (void)scr;
  if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && a.rows > 0u && a.topk > 0u) {
    const uint64_t total = static_cast<uint64_t>(a.row_base + a.rows) * a.topk;
    topk_idx[total] = 0xDEADBEEFu;
  }
}
