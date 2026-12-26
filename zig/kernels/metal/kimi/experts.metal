// Routed MXFP4 experts: a plan grouping a round's (row, rank) pairs by expert, then each expert's weights read once.
#include "kimi_common.h"

#define TF_MXFP4_ROUTE_PLAN k3_route_plan
#define TF_MXFP4_XP_COMBINE k3_xp_combine
#define TF_MXFP4_XP_COMBINE_NAME "k3_xp_combine"
#define TF_MXFP4_XP_COMBINE_F32_NAME "k3_xp_combine_f32"
#include "../core/mxfp4_experts.h"

// Gate and up of RP pair rows from r0, SiTU: a FULL tile (r0 + RP <= count) drops the row masks a tail keeps.
template <int RP, bool FULL>
inline void k3_up_tile(threadgroup bfloat* xs, device const bfloat* X, device const uint* pairs, device bfloat* act,
                       constant XpArgs& a, uint first, uint count, uint r0, uint n, uint c, uint t, uint nt,
                       device const uchar* const thread (&wp)[2], device const uchar* const thread (&ws)[2]) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rn = k3_stage<RP, FULL>(xs, X, pairs, first, count, r0, a.K, a.topk, true, t, nt);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc[2][RP];
  k3_xp_chains<RP, 2, FULL>(acc, xs, a.K, rn, wp, ws, c);
  for (int r = 0; r < RP; ++r) {
    const float gv = float(bfloat(k3_xtree8(acc[0][r]))), uv = float(bfloat(k3_xtree8(acc[1][r])));
    if (c == 0 && (FULL || uint(r) < rn)) act[(first + r0 + r) * a.N + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
  }
}

// Down of RP pair rows from r0: a FULL tile (r0 + RP <= count) drops the row masks a tail keeps.
template <int RP, bool FULL>
inline void k3_down_tile(threadgroup bfloat* xs, device const bfloat* act, device const uint* pairs, device bfloat* out,
                         constant XpArgs& a, uint first, uint count, uint r0, uint n, uint c, uint t, uint nt,
                         device const uchar* const thread (&wp)[1], device const uchar* const thread (&ws)[1]) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rn = k3_stage<RP, FULL>(xs, act, pairs, first, count, r0, a.K, a.topk, false, t, nt);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc[1][RP];
  k3_xp_chains<RP, 1, FULL>(acc, xs, a.K, rn, wp, ws, c);
  for (int r = 0; r < RP; ++r) {
    const float v = k3_xtree8(acc[0][r]);
    if (c == 0 && (FULL || uint(r) < rn)) out[(first + r0 + r) * a.N + n] = bfloat(v);
  }
}

// Gate and up (w1, w3) for every pair of the slot's expert, SiTU, bf16 activations by pair position.
template <int RP>
kernel void k3_xp_up(device const bfloat* X [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
                     device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
                     device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]],
                     constant XpArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[RP * 3584];
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  const ExpertPtrs w = table[e];
  const uint n = (tg.x * nsg + sg) * 4 + (lane >> 3), c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp[2] = {w.w1p + n * rowb, w.w3p + n * rowb};
  device const uchar* const ws[2] = {w.w1s + n * groups, w.w3s + n * groups};
  const uint whole = count / RP * RP;
  for (uint r0 = 0; r0 < whole; r0 += RP)
    k3_up_tile<RP, true>(xs, X, pairs, act, a, first, count, r0, n, c, t, nsg * 32, wp, ws);
  if (whole < count) k3_up_tile<RP, false>(xs, X, pairs, act, a, first, count, whole, n, c, t, nsg * 32, wp, ws);
}

// Down (w2) for every pair of the slot's expert: bf16 outputs by pair position.
template <int RP>
kernel void k3_xp_down(device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
                       device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
                       device const uint* pairs [[buffer(4)]], device bfloat* out [[buffer(5)]],
                       constant XpArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[RP * 3072];
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  const ExpertPtrs w = table[e];
  const uint n = (tg.x * nsg + sg) * 4 + (lane >> 3), c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp[1] = {w.w2p + n * rowb};
  device const uchar* const ws[1] = {w.w2s + n * groups};
  const uint whole = count / RP * RP;
  for (uint r0 = 0; r0 < whole; r0 += RP)
    k3_down_tile<RP, true>(xs, act, pairs, out, a, first, count, r0, n, c, t, nsg * 32, wp, ws);
  if (whole < count) k3_down_tile<RP, false>(xs, act, pairs, out, a, first, count, whole, n, c, t, nsg * 32, wp, ws);
}

#define K3_XP(KIND, RP) \
  template [[host_name("k3_xp_" #KIND "_r" #RP)]] kernel void k3_xp_##KIND<RP>(device const bfloat*, \
      device const ExpertPtrs*, device const uint*, device const uint*, device const uint*, device bfloat*, \
      constant XpArgs&, uint2, uint, uint, uint, uint);
K3_XP(up, 1)
K3_XP(up, 4)
K3_XP(down, 1)
K3_XP(down, 4)
