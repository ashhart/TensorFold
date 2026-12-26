#pragma once
#include "mg_common.h"

constant constexpr uint MG_S_TG = 1024u;
constant constexpr uint MG_S_NSG = MG_S_TG / 32u;
constant constexpr uint MG_S_C = 1024u;
constant constexpr float MG_S_NEVER = 24.0f;

inline uint mg_s_key(float v) {
  const uint b = as_type<uint>(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

inline float mg_s_val(uint k) {
  const uint b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
  return as_type<float>(b);
}

inline ulong mg_s_mix(ulong x) {
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9UL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBUL;
  return x ^ (x >> 31);
}

inline float mg_s_uniform(ulong seed, uint pos, uint id) {
  ulong x = mg_s_mix(seed + 0x9E3779B97F4A7C15UL);
  x = mg_s_mix(x ^ (ulong(pos) * 0xD1B54A32D192ED03UL));
  x = mg_s_mix(x ^ ulong(id));
  return (float(uint(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
}

inline float mg_s_race_uniform(ulong seed, uint pos, uint id) {
  return min(mg_s_uniform(seed, pos, id), as_type<float>(0x3F7FFFFFu));
}

struct MgSMark {
  uint key;
  uint id;
};
constant constexpr MgSMark MG_S_END = {0u, 0xFFFFFFFFu};

inline bool mg_s_at_or_before(uint k, uint i, MgSMark m) {
  return k > m.key || (k == m.key && i <= m.id);
}

inline bool mg_s_after(uint k, uint i, MgSMark m) {
  return k < m.key || (k == m.key && i > m.id);
}

inline bool mg_s_beats(float s, uint k, uint i, float bs, uint bk, uint bi) {
  return s > bs || (s == bs && (k > bk || (k == bk && i < bi)));
}

inline bool mg_s_first_of(uint ka, uint ia, uint kb, uint ib) {
  return ka > kb || (ka == kb && ia < ib);
}


struct MgSRow {
  device const float* L;
  size_t base;
  uint V;
  float inv_t;
  uint t, lane, sg;
  float v(uint i) const { return L[base + i] * inv_t; }
};

struct MgSShared {
  threadgroup float* fsh;
  threadgroup float* fsh2;
  threadgroup uint* ush;
  threadgroup uint* ush2;
  threadgroup atomic_uint* hist;
  threadgroup uint* st;
  threadgroup uint* ck;
  threadgroup uint* ci;
  threadgroup atomic_uint* fill;
};

inline float mg_s_group_sum(float x, thread const MgSRow& r, thread const MgSShared& s) {
  x = simd_sum(x);
  if (r.lane == 0u) s.fsh[r.sg] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f;
  for (uint i = 0u; i < MG_S_NSG; ++i) z += s.fsh[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return z;
}
