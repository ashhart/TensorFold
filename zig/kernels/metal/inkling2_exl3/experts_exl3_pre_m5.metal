// Pre-M5 Metal 3 simdgroup_matrix grouped EXL3 experts (M1-M4, applegpu family 7+): after exl3_projection.metal.
#include <metal_simdgroup_matrix>
#pragma METAL fp contract(off)

struct Exl3UnitsArgs { uint k, n, cap, experts; };
struct Exl3CompactArgs { uint experts, gu_tiles, down_tiles; };

#define EXL3_ACTIVE_WORDS 4u
#define EXL3_DOWN_ARG 136u
#define EXL3_GU2_ARG 140u

inline uint exl3_pm5_x_row(uint pair, uint x_div) {
  return (x_div <= 1u) ? pair : ((x_div == 8u) ? (pair >> 3) : (pair / x_div));
}

#ifdef TF_INK_UNITS_CODEBOOK
inline half exl3_pm5_lutv(device const half* lut, uint cb, uint s) {
  (void)lut; (void)cb;
#if TF_INK_UNITS_CODEBOOK == 2u
  const uint x = s * 0x83DCD12Du;
  const uint h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
  return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
#else
  uint x = s * (TF_INK_UNITS_CODEBOOK == 1u ? 0xCBAC1FEDu : 89226354u);
  if (TF_INK_UNITS_CODEBOOK == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
#endif
}
#else
inline half exl3_pm5_lutv(device const half* lut, uint cb, uint s) { return lut[cb + s]; }
#endif

// Precompute the 8 stream-window maps for lane = (k_half * 16 + nl), covering kl = k_half*8 + (0..7).
inline void exl3_pm5_maps(uint halves, uint lane, thread uint* maps) {
  const uint nl = lane & 15u;
  const uint kl_base = (lane >> 4) << 3;
  const uint ring = 128u * halves;
  #pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    const uint kl = kl_base + i;
    const uint lp = 4u * (nl & 7u) + ((kl & 7u) >> 1);
    const uint jj = 4u * (nl >> 3) + 2u * (kl >> 3) + (kl & 1u);
    const uint p = lp * 8u + jj;
    const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) / 2u;
    const uint start = (end + ring - 16u) % ring;
    const uint wi = start / 32u, off = start % 32u;
    const uint next = (wi + 1u == 4u * halves) ? 0u : (wi + 1u);
    maps[i] = wi | (off << 6) | (next << 11);
  }
}

// 4 simdgroups (128 threads) per (active expert, 32-col tile), 6.27 KB TG, 16-row bands, deterministic K-split.
inline void exl3_pm5_body(
    device const half* X, device const half* lut,
    const device TfExl3Expert* descriptors,
    device const uint* counts, device const uint* members,
    device const uint* active, device float* sums,
    constant Exl3UnitsArgs& a,
    uint2 tg, uint sg, uint lane,
    threadgroup uint* shared_mem, threadgroup half* x_tg,
    threadgroup uint* band_pairs, threadgroup uint* band_xr) {
  const uint experts_n = a.experts & 0xffffu;
  const uint x_div = a.experts >> 16;
  const uint expert = active[tg.y];
  if (expert >= experts_n) return;
  const uint w0 = 32u * tg.x;
  const uint count = counts[expert];
  if (count == 0u || w0 >= a.n) return;
  const uint K = a.k;
  const uint k_tiles = K >> 4;
  device const TfExl3Expert* d = descriptors + expert;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint tn0 = w0 >> 4;
  const uint halves = d->halves;
#ifdef TF_INK_UNITS_CODEBOOK
  const uint cb = 0u;
#else
  const uint cb = d->codebook * 65536u;
#endif
  uint maps[8];
  exl3_pm5_maps(halves, lane, maps);
  const uint nl = lane & 15u;
  const uint kl_base = (lane >> 4) << 3;
  const uint r0 = lane >> 2;
  const uint c4 = (lane & 3u) << 2;
  const ulong mbase = ulong(expert) * a.cap;
  device const uchar* col_base = d->trellis + ulong(tn0) * ns;
  threadgroup half* w_base = reinterpret_cast<threadgroup half*>(shared_mem) + sg * 512u;
  threadgroup float* part = reinterpret_cast<threadgroup float*>(shared_mem);
  threadgroup half* x_base = x_tg + sg * 256u;

  for (uint m_base = 0u; m_base < count; m_base += 16u) {
    const uint m_rows = min(16u, count - m_base);
    if (sg == 0u && lane < m_rows) {
      const uint p = members[mbase + m_base + lane];
      band_pairs[lane] = p;
      band_xr[lane] = exl3_pm5_x_row(p, x_div);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc0[4];
    simdgroup_matrix<float, 8, 8> acc1[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      acc0[j] = simdgroup_matrix<float, 8, 8>(0.0f);
      acc1[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint kt = sg; kt < k_tiles; kt += 4u) {
      const uint kb = kt << 4;
      device const uint* t0 = reinterpret_cast<device const uint*>(col_base + ulong(kt) * ks);
      device const uint* t1 = reinterpret_cast<device const uint*>(col_base + ulong(kt) * ks + ns);
      #pragma unroll
      for (uint i = 0u; i < 8u; ++i) {
        const uint row_off = (kl_base + i) * 32u + nl;
        w_base[row_off] = exl3_pm5_lutv(lut, cb, uint(tf_exl3_mapped_state_u32(t0, maps[i])));
        w_base[row_off + 16u] = exl3_pm5_lutv(lut, cb, uint(tf_exl3_mapped_state_u32(t1, maps[i])));
      }
      *(threadgroup half4*)(x_base + r0 * 16u + c4) =
          (r0 < m_rows) ? *(device const half4*)(X + ulong(band_xr[r0]) * K + kb + c4) : half4(half(0.0));
      if (m_rows > 8u) {
        const uint r1 = 8u + r0;
        *(threadgroup half4*)(x_base + r1 * 16u + c4) =
            (r1 < m_rows) ? *(device const half4*)(X + ulong(band_xr[r1]) * K + kb + c4) : half4(half(0.0));
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      simdgroup_matrix<half, 8, 8> a0_lo, a1_lo, a0_hi, a1_hi;
      simdgroup_load(a0_lo, x_base, 16u);
      simdgroup_load(a1_lo, x_base + 8u, 16u);
      if (m_rows > 8u) {
        simdgroup_load(a0_hi, x_base + 128u, 16u);
        simdgroup_load(a1_hi, x_base + 136u, 16u);
      }
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        simdgroup_matrix<half, 8, 8> b0, b1;
        simdgroup_load(b0, w_base + j * 8u, 32u);
        simdgroup_load(b1, w_base + 256u + j * 8u, 32u);
        simdgroup_multiply_accumulate(acc0[j], a0_lo, b0, acc0[j]);
        simdgroup_multiply_accumulate(acc0[j], a1_lo, b1, acc0[j]);
        if (m_rows > 8u) {
          simdgroup_multiply_accumulate(acc1[j], a0_hi, b0, acc1[j]);
          simdgroup_multiply_accumulate(acc1[j], a1_hi, b1, acc1[j]);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc0[j], part + sg * 256u + j * 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lo_rows = min(8u, m_rows);
    for (uint r = sg; r < lo_rows; r += 4u) {
      const uint off = r * 32u + lane;
      const float v = ((part[off] + part[256u + off]) + part[512u + off]) + part[768u + off];
      sums[ulong(band_pairs[r]) * a.n + w0 + lane] = v;
    }
    if (m_rows > 8u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc1[j], part + sg * 256u + j * 8u, 32u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint hi_rows = m_rows - 8u;
      for (uint r = sg; r < hi_rows; r += 4u) {
        const uint off = r * 32u + lane;
        const float v = ((part[off] + part[256u + off]) + part[512u + off]) + part[768u + off];
        sums[ulong(band_pairs[8u + r]) * a.n + w0 + lane] = v;
      }
    }
    if (m_base + 16u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_pre_m5_matmul(
    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    const device TfExl3Expert* descriptors [[buffer(2)]],
    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]],
    device const uint* active [[buffer(5)]], device float* sums [[buffer(6)]],
    constant Exl3UnitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup uint shared_mem[1024];
  alignas(8) threadgroup half x_tg[1024];
  threadgroup uint band_pairs[16];
  threadgroup uint band_xr[16];
  exl3_pm5_body(X, lut, descriptors, counts, members, active, sums, a, tg, sg, lane,
                shared_mem, x_tg, band_pairs, band_xr);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_pre_m5_gu(
    device const half* X_g [[buffer(0)]], device const half* X_u [[buffer(1)]],
    device const half* lut [[buffer(2)]],
    const device TfExl3Expert* desc_g [[buffer(3)]], const device TfExl3Expert* desc_u [[buffer(4)]],
    device const uint* counts [[buffer(5)]], device const uint* members [[buffer(6)]],
    device const uint* active [[buffer(7)]],
    device float* sums_g [[buffer(8)]], device float* sums_u [[buffer(9)]],
    constant Exl3UnitsArgs& a [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup uint shared_mem[1024];
  alignas(8) threadgroup half x_tg[1024];
  threadgroup uint band_pairs[16];
  threadgroup uint band_xr[16];
  const bool is_up = tg.z != 0u;
  exl3_pm5_body(is_up ? X_u : X_g, lut, is_up ? desc_u : desc_g, counts, members, active,
                is_up ? sums_u : sums_g, a, uint2(tg.x, tg.y), sg, lane,
                shared_mem, x_tg, band_pairs, band_xr);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3_units_compact(
    device const uint* counts [[buffer(0)]], device uint* meta [[buffer(1)]],
    constant Exl3CompactArgs& a [[buffer(2)]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  (void)lane;
  const uint chunk = (a.experts + 31u) / 32u;
  const uint e0 = t * chunk;
  const uint e1 = min(e0 + chunk, a.experts);
  uint nh = 0u;
  for (uint e = e0; e < e1; ++e) nh += uint(counts[e] != 0u);
  const uint base = simd_prefix_exclusive_sum(nh);
  const uint nactive = simd_sum(nh);
  if (t == 0u) {
    meta[0] = a.gu_tiles; meta[1] = nactive; meta[2] = 1u;
    meta[EXL3_DOWN_ARG] = a.down_tiles;
    meta[EXL3_DOWN_ARG + 1u] = nactive;
    meta[EXL3_DOWN_ARG + 2u] = 1u;
    meta[EXL3_GU2_ARG] = a.gu_tiles;
    meta[EXL3_GU2_ARG + 1u] = nactive;
    meta[EXL3_GU2_ARG + 2u] = 2u;
  }
  uint pos = base;
  for (uint e = e0; e < e1; ++e)
    if (counts[e] != 0u) {
      meta[EXL3_ACTIVE_WORDS + pos] = e;
      ++pos;
    }
}

#pragma METAL fp contract(fast)
inline float exl3_epi_term(float v, const device ushort* sv, uint n, uint signs,
                           const device half* bias, uint has_bias) {
  float out = (v * 0.08838834764831845f) * tf_exl3_scale(sv, n, signs);
  if (has_bias != 0u) out += float(bias[n]);
  return out;
}
#pragma METAL fp contract(off)

inline float exl3_epi_swiglu(float gate, float up, float gate_cap, float up_cap) {
  const float sigmoid = precise::divide(1.0f, 1.0f + precise::exp(-gate));
  gate = precise::tanh(precise::divide(gate, gate_cap)) * gate_cap;
  up = precise::tanh(precise::divide(up, up_cap)) * up_cap;
  return (gate * sigmoid) * up;
}

inline uint exl3_epi_route_order(const device uint* ids, uint topk, uint experts) {
  uint order = 0xffffffffu;
  uint remaining = (1u << topk) - 1u;
  uint shift = 0u;
  while (remaining != 0u) {
    uint expert = experts;
    uint slot = 0u;
    for (uint slots = remaining; slots != 0u; slots &= slots - 1u) {
      const uint j = ctz(slots);
      const uint id = ids[j];
      if (id < expert) { expert = id; slot = j; }
    }
    if (expert == experts) break;
    order ^= (0xfu ^ slot) << shift;
    shift += 4u;
    remaining &= ~(1u << slot);
  }
  return order;
}

struct Exl3EpiSwigluArgs { uint pairs, inter; float gate_cap, up_cap; };
struct Exl3EpiCombineArgs { uint rows, topk, hidden, experts; };

[[kernel, max_total_threads_per_threadgroup(64)]] void tf_exl3_units_swiglu(
    device const float* sums_g [[buffer(0)]], device const float* sums_u [[buffer(1)]],
    const device TfExl3Expert* desc_g [[buffer(2)]], const device TfExl3Expert* desc_u [[buffer(3)]],
    const device uint* ids [[buffer(4)]], device bfloat* act [[buffer(5)]],
    constant Exl3EpiSwigluArgs& a [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pair = tg.y, base = tg.x * 128u;
  const device TfExl3Expert* d = (sg == 0u ? desc_g : desc_u) + ids[pair];
  const device float* sums = sg == 0u ? sums_g : sums_u;
  threadgroup float rot[2][128];
  float v[4];
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[ulong(pair) * a.inter + base + lane + 32u * j];
  tf_exl3_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    rot[sg][lane + 32u * j] = exl3_epi_term(v[j], d->sv, n, d->sv_signs, d->bias, d->has_bias);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = t; c < 128u; c += 64u)
    act[ulong(pair) * a.inter + base + c] =
        bfloat(exl3_epi_swiglu(float(bfloat(rot[0][c])), float(bfloat(rot[1][c])), a.gate_cap, a.up_cap));
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_units_combine(
    device const float* sums [[buffer(0)]], const device TfExl3Expert* desc [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* gammas [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant Exl3EpiCombineArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  const ulong routes = ulong(row) * a.topk;
  const uint order = simd_broadcast(lane == 0u ? exl3_epi_route_order(ids + routes, a.topk, a.experts) : 0u, 0u);
  threadgroup float prod[8][128];
  if (sg < a.topk) {
    const uint slot = (order >> (4u * sg)) & 0xfu;
    if (slot != 0xfu) {
      const ulong pair = routes + slot;
      const device TfExl3Expert* d = desc + ids[pair];
      float v[4];
      for (uint j = 0u; j < 4u; ++j) v[j] = sums[pair * a.hidden + base + lane + 32u * j];
      tf_exl3_hadamard(v, lane);
      const float w = gammas[pair];
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        const float o = exl3_epi_term(v[j], d->sv, n, d->sv_signs, d->bias, d->has_bias);
        prod[sg][lane + 32u * j] = float(bfloat(o)) * w;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint rank = 0u; rank < a.topk && rank < 8u; ++rank) {
    const uint slot = (order >> (4u * rank)) & 0xfu;
    if (slot == 0xfu) break;
    for (uint j = 0u; j < 4u; ++j) acc[j] += prod[rank][lane + 32u * j];
  }
  for (uint j = 0u; j < 4u; ++j) out[ulong(row) * a.hidden + base + lane + 32u * j] = bfloat(acc[j]);
}
