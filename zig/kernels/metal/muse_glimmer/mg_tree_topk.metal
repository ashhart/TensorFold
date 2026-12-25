// Fast 1-pass top_k (1..64) sampler: mg_tree_topk_slices_f32 -> mg_tree_topk_race_f32.
#include "mg_tree_sample.h"

constant constexpr uint MG_S_PG = 32u;
constant constexpr uint MG_S_PT = 512u;
constant constexpr uint MG_S_PSG = MG_S_PT / 32u;
constant constexpr uint MG_S_EMAX = 16u;
constant constexpr uint MG_S_KMAX = 64u;

[[kernel, max_total_threads_per_threadgroup(512)]] void mg_tree_topk_slices_f32(
    device const float* L [[buffer(0)]],
    device const float* cfg [[buffer(1)]],
    device const uint* kcap [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    device uint* CK [[buffer(4)]],
    device uint* CI [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tpos [[thread_position_in_threadgroup]],
    uint3 gpos [[threadgroup_position_in_grid]]) {
  threadgroup uint lbk[MG_S_PSG * 32u], lbi[MG_S_PSG * 32u];
  threadgroup uint cck[MG_S_EMAX * MG_S_KMAX], cci[MG_S_EMAX * MG_S_KMAX];
  threadgroup atomic_uint count;
  threadgroup uint bound[2];
  const uint t = tpos.x, g = gpos.x, row = gpos.y;
  const uint V = dims.x;
  const uint stride = dims.y;
  const uint kc = kcap[row];
  const uint span = (V + MG_S_PG - 1u) / MG_S_PG;
  const uint b = min(g * span, V), e = min(b + span, V);
  const size_t out = (size_t(row) * MG_S_PG + g) * MG_S_KMAX;
  if (b >= e) {
    for (uint j = t; j < kc; j += MG_S_PT) {
      CK[out + j] = MG_S_END.key;
      CI[out + j] = MG_S_END.id;
    }
    return;
  }
  const float inv_t = cfg[4u * row];
  const size_t base = size_t(row) * stride;
  float raw[MG_S_EMAX];
  for (uint q = 0u; q < MG_S_EMAX; ++q) raw[q] = L[base + min(b + t + MG_S_PT * q, e - 1u)];
  uint keys[MG_S_EMAX];
  uint sk = MG_S_END.key, si = MG_S_END.id;
  for (uint q = 0u; q < MG_S_EMAX; ++q) {
    const uint i = b + t + MG_S_PT * q;
    keys[q] = i < e ? mg_s_key(raw[q] * inv_t) : MG_S_END.key;
    if (i < e && mg_s_first_of(keys[q], i, sk, si)) {
      sk = keys[q];
      si = i;
    }
  }
  for (uint size = 2u; size <= 32u; size <<= 1u) {
    for (uint st_step = size >> 1u; st_step > 0u; st_step >>= 1u) {
      const uint ok = simd_shuffle_xor(sk, ushort(st_step)), oi = simd_shuffle_xor(si, ushort(st_step));
      const bool mine = mg_s_first_of(sk, si, ok, oi);
      if ((((lane & st_step) == 0u) == ((lane & size) == 0u)) != mine) {
        sk = ok;
        si = oi;
      }
    }
  }
  lbk[sg * 32u + lane] = sk;
  lbi[sg * 32u + lane] = si;
  if (t == 0u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    uint p = 0u;
    uint hk = lane < MG_S_PSG ? lbk[lane * 32u] : MG_S_END.key;
    uint hi = lane < MG_S_PSG ? lbi[lane * 32u] : MG_S_END.id;
    uint nk = lane < MG_S_PSG ? lbk[lane * 32u + 1u] : MG_S_END.key;
    uint ni = lane < MG_S_PSG ? lbi[lane * 32u + 1u] : MG_S_END.id;
    for (uint n = 0u; n < kc; ++n) {
      const uint mk = simd_max(hi == MG_S_END.id ? MG_S_END.key : hk);
      const uint mi = simd_min(hi != MG_S_END.id && hk == mk ? hi : MG_S_END.id);
      if (n + 1u == kc && lane == 0u) {
        bound[0] = mk;
        bound[1] = mi;
      }
      if (hi == mi && hi != MG_S_END.id) {
        p++;
        hk = nk;
        hi = ni;
        nk = p + 1u < 32u ? lbk[lane * 32u + p + 1u] : MG_S_END.key;
        ni = p + 1u < 32u ? lbi[lane * 32u + p + 1u] : MG_S_END.id;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tk = bound[0], ti = bound[1];
  for (uint q = 0u; q < MG_S_EMAX; ++q) {
    const uint i = b + t + MG_S_PT * q;
    if (i < e && !mg_s_first_of(tk, ti, keys[q], i)) {
      const uint at = atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed);
      cck[at] = keys[q];
      cci[at] = i;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint nc = atomic_load_explicit(&count, memory_order_relaxed);
  for (uint x = t; x < nc; x += MG_S_PT) {
    const uint k = cck[x], i = cci[x];
    uint rank = 0u;
    for (uint y = 0u; y < nc; ++y) rank += mg_s_first_of(cck[y], cci[y], k, i) ? 1u : 0u;
    if (rank < kc) {
      CK[out + rank] = k;
      CI[out + rank] = i;
    }
  }
  for (uint j = min(kc, nc) + t; j < kc; j += MG_S_PT) {
    CK[out + j] = MG_S_END.key;
    CI[out + j] = MG_S_END.id;
  }
}

[[kernel, max_total_threads_per_threadgroup(1024)]] void mg_tree_topk_race_f32(
    device const float* L [[buffer(0)]],
    device const uint* seeds [[buffer(1)]],
    device const uint* positions [[buffer(2)]],
    device const float* cfg [[buffer(3)]],
    device const uint* kcap [[buffer(4)]],
    device uint* TOK [[buffer(5)]],
    constant uint2& dims [[buffer(6)]],
    device const uint* CK [[buffer(7)]],
    device const uint* CI [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tpos [[thread_position_in_threadgroup]],
    uint3 gpos [[threadgroup_position_in_grid]]) {
  threadgroup float fsh[MG_S_NSG], fsh2[MG_S_NSG];
  threadgroup uint ush[MG_S_NSG], ush2[MG_S_NSG];
  threadgroup uint st[4];
  threadgroup uint ck[MG_S_KMAX], ci[MG_S_KMAX];
  threadgroup uint sk[MG_S_PG * MG_S_KMAX], si[MG_S_PG * MG_S_KMAX];
  const MgSShared s = {fsh, fsh2, ush, ush2, nullptr, st, ck, ci, nullptr};
  const uint row = gpos.x, t = tpos.x;
  const uint V = dims.x;
  const uint stride = dims.y;
  const MgSRow r = {L, size_t(row) * stride, V, cfg[4u * row], t, lane, sg};
  const float top_p = cfg[4u * row + 1u];
  const float min_log = cfg[4u * row + 3u];
  const uint kc = kcap[row];
  const ulong seed = ulong(seeds[2u * row]) | (ulong(seeds[2u * row + 1u]) << 32);
  const uint position = positions[row];
  for (uint x = t; x < MG_S_PG * kc; x += MG_S_TG) {
    const uint at = (x / kc) * MG_S_KMAX + x % kc;
    const size_t from = size_t(row) * MG_S_PG * MG_S_KMAX + at;
    sk[at] = CK[from];
    si[at] = CI[from];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    uint p = 0u;
    uint hk = sk[lane * MG_S_KMAX], hi = si[lane * MG_S_KMAX];
    uint nk = kc > 1u ? sk[lane * MG_S_KMAX + 1u] : MG_S_END.key;
    uint ni = kc > 1u ? si[lane * MG_S_KMAX + 1u] : MG_S_END.id;
    for (uint n = 0u; n < kc; ++n) {
      const uint mk = simd_max(hi == MG_S_END.id ? MG_S_END.key : hk);
      const uint mi = simd_min(hi != MG_S_END.id && hk == mk ? hi : MG_S_END.id);
      if (hi == mi && hi != MG_S_END.id) {
        ck[n] = hk;
        ci[n] = hi;
        p++;
        hk = nk;
        hi = ni;
        nk = p + 1u < kc ? sk[lane * MG_S_KMAX + p + 1u] : MG_S_END.key;
        ni = p + 1u < kc ? si[lane * MG_S_KMAX + p + 1u] : MG_S_END.id;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = -INFINITY;
  for (uint j = 0u; j < kc; ++j) {
    const float v = mg_s_val(ck[j]);
    if (!isnan(v)) {
      m = v;
      break;
    }
  }
  const float lo = max(m + min_log, m - MG_S_NEVER);
  uint n_race = kc;
  if (top_p > 0.0f && top_p < 1.0f) {
    threadgroup float* part = reinterpret_cast<threadgroup float*>(sk);
    part[t] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < kc) {
      const uint cls = ci[t] % MG_S_TG;
      bool least = true;
      for (uint j = 0u; j < kc; ++j) if (ci[j] % MG_S_TG == cls && ci[j] < ci[t]) least = false;
      if (least) {
        float x = 0.0f;
        uint prev = 0u;
        bool any = false;
        while (true) {
          uint i = MG_S_END.id;
          for (uint j = 0u; j < kc; ++j) {
            const uint c = ci[j];
            if (c % MG_S_TG == cls && (!any || c > prev) && c < i) i = c;
          }
          if (i == MG_S_END.id) break;
          prev = i;
          any = true;
          const float v = r.v(i);
          if (!(v >= -INFINITY)) continue;
          x += precise::exp(v - m);
        }
        part[cls] = x;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float norm = mg_s_group_sum(part[t], r, s);
    if (t == 0u) {
      float cum = 0.0f;
      uint keep = 0u;
      for (uint j = 0u; j < kc; ++j) {
        cum += precise::exp(mg_s_val(ck[j]) - m) / norm;
        if (cum >= top_p) {
          keep = j + 1u;
          break;
        }
      }
      st[0] = keep;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (st[0] > 0u) n_race = st[0];
  }
  float bs = -INFINITY;
  uint bk = 0u, bi = 0xFFFFFFFFu;
  for (uint j = t; j < n_race; j += MG_S_TG) {
    const uint i = ci[j];
    const float v = r.v(i);
    if (!(v >= lo)) continue;
    const uint k = mg_s_key(v);
    const float score = v - precise::log(-precise::log(mg_s_race_uniform(seed, position, i)));
    if (mg_s_beats(score, k, i, bs, bk, bi)) {
      bs = score;
      bk = k;
      bi = i;
    }
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float os = simd_shuffle_xor(bs, off);
    const uint ok = simd_shuffle_xor(bk, off), oi = simd_shuffle_xor(bi, off);
    if (mg_s_beats(os, ok, oi, bs, bk, bi)) {
      bs = os;
      bk = ok;
      bi = oi;
    }
  }
  if (lane == 0u) {
    fsh[sg] = bs;
    ush[sg] = bk;
    ush2[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint g = 0u; g < MG_S_NSG; ++g) {
      if (mg_s_beats(fsh[g], ush[g], ush2[g], bs, bk, bi)) {
        bs = fsh[g];
        bk = ush[g];
        bi = ush2[g];
      }
    }
    TOK[row] = min(bi, V - 1u);
  }
}
