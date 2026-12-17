// Ling-3.2-flash Metal ops: clamped SwiGLU, block-128 FP8 E4M3 dequant, BF16 MoE, and EXL3 MoE (NAX-compatible).
#include <metal_stdlib>
using namespace metal;

// Clamped SwiGLU on bf16 gate & up projections: matches inclusionAI SwigluStepAndMul and ling/cpu_forward.zig.
kernel void tf_ling_swiglu(device const bfloat* gate [[buffer(0)]], device const bfloat* up [[buffer(1)]],
                           device bfloat* out [[buffer(2)]], constant uint& count [[buffer(3)]],
                           constant float& limit [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= count) return;
  const float g = float(gate[gid]);
  float u = float(up[gid]);
  const float e = precise::exp(-abs(g));
  float silu = float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e)));
  if (limit > 0.0f) {
    silu = min(silu, limit);
    u = clamp(u, -limit, limit);
  }
  out[gid] = bfloat(silu * u);
}

inline float ling_e4m3_to_f32(uchar b) {
  const uint sign = (uint(b) & 0x80u) << 24;
  const uint exp4 = (uint(b) >> 3) & 0xFu;
  const uint man3 = uint(b) & 0x7u;
  if (exp4 == 0u) {
    if (man3 == 0u) return as_type<float>(sign);
    const float mag = float(man3) * 0.001953125f;
    return sign ? -mag : mag;
  }
  if (exp4 == 15u && man3 == 7u) return NAN;
  const uint exp8 = exp4 + 120u;
  return as_type<float>(sign | (exp8 << 23) | (man3 << 20));
}

struct Fp8DequantArgs {
  uint rows, cols, scale_cols;
};

// Block-128x128 FP8 E4M3 -> BF16 row-major dequantization at load time.
kernel void tf_ling_fp8_dequant(device const uchar* w [[buffer(0)]], device const float* s [[buffer(1)]],
                                device bfloat* out [[buffer(2)]], constant Fp8DequantArgs& a [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x, row = gid.y;
  if (row >= a.rows || col >= a.cols) return;
  const float sc = s[(row >> 7) * a.scale_cols + (col >> 7)];
  out[ulong(row) * a.cols + col] = bfloat(ling_e4m3_to_f32(w[ulong(row) * a.cols + col]) * sc);
}

// BF16 routed expert descriptors (for synthetic / BF16 parity tests).
struct LingBf16Expert {
  const device bfloat* gate;
  const device bfloat* up;
  const device bfloat* down;
};

struct LingBf16MoeArgs {
  uint rows, hidden, inter, num_experts, top_k, has_shared;
  float limit;
};

// BF16 routed expert gate/up + clamped SwiGLU: one threadgroup (32 lanes) per (pair, 4 output cols).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_moe_gu(
    const device bfloat* x [[buffer(0)]],
    const device LingBf16Expert* desc [[buffer(1)]],
    const device int* picks [[buffer(2)]],
    device bfloat* act [[buffer(3)]],
    constant LingBf16MoeArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
  const uint pair = tg.y;
  const uint col = tg.x * 4u + sg;
  if (pair >= a.rows * a.top_k || col >= a.inter) return;
  const int eid = picks[pair];
  if (eid < 0 || uint(eid) >= a.num_experts) {
    if (lane == 0u) act[ulong(pair) * a.inter + col] = bfloat(0.0f);
    return;
  }
  const uint row = pair / a.top_k;
  const device bfloat* xr = x + ulong(row) * a.hidden;
  const device bfloat* wg = desc[uint(eid)].gate + ulong(col) * a.hidden;
  const device bfloat* wu = desc[uint(eid)].up + ulong(col) * a.hidden;
  float ag = 0.0f, au = 0.0f;
  for (uint k = lane; k < a.hidden; k += 32u) {
    const float xv = float(xr[k]);
    ag = fma(xv, float(wg[k]), ag);
    au = fma(xv, float(wu[k]), au);
  }
  ag = simd_sum(ag);
  au = simd_sum(au);
  if (lane == 0u) {
    const float gv = float(bfloat(ag));
    float uv = float(bfloat(au));
    const float e = precise::exp(-abs(gv));
    float silu = float(bfloat((gv < 0.0f ? gv * e : gv) / (1.0f + e)));
    if (a.limit > 0.0f) {
      silu = min(silu, a.limit);
      uv = clamp(uv, -a.limit, a.limit);
    }
    act[ulong(pair) * a.inter + col] = bfloat(silu * uv);
  }
}

// BF16 routed expert down + weighted sum + ungated shared add.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_moe_down_combine(
    const device bfloat* act [[buffer(0)]],
    const device LingBf16Expert* desc [[buffer(1)]],
    const device int* picks [[buffer(2)]],
    const device float* weights [[buffer(3)]],
    const device bfloat* shared_out [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant LingBf16MoeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
  const uint row = tg.y;
  const uint col = tg.x * 4u + sg;
  if (row >= a.rows || col >= a.hidden) return;
  float sum = 0.0f;
  const ulong pair_base = ulong(row) * a.top_k;
  for (uint s = 0u; s < a.top_k; ++s) {
    const ulong pair = pair_base + s;
    const int eid = picks[pair];
    if (eid < 0 || uint(eid) >= a.num_experts) continue;
    const device bfloat* ar = act + pair * a.inter;
    const device bfloat* wd = desc[uint(eid)].down + ulong(col) * a.inter;
    float acc = 0.0f;
    for (uint k = lane; k < a.inter; k += 32u) acc = fma(float(ar[k]), float(wd[k]), acc);
    acc = simd_sum(acc);
    if (lane == 0u) sum += float(bfloat(acc)) * weights[pair];
  }
  if (lane == 0u) {
    bfloat y = bfloat(sum);
    if (a.has_shared != 0u) y = bfloat(float(y) + float(shared_out[ulong(row) * a.hidden + col]));
    out[ulong(row) * a.hidden + col] = y;
  }
}

// --- EXL3 MoE (72-byte ExpertDesc ABI matching qwen4/moe_exl3_nax.metal verbatim) ---
struct LingExl3Args {
  uint rows;
  uint hidden;
  uint num_experts;
  uint top_k;
  uint moe_inter;
  uint flags; // bit 0: has_shared, bit 1: sorted_buckets
  float limit;
  uint pad;
};

struct LingExl3Expert {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride;
  ulong tile_n_stride;
  uint halves;
  uint codebook;
  uint su_signs;
  uint sv_signs;
  uint has_bias;
  uint reserved;
};

inline float ling_exl3_scale(const device ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline float4 ling_exl3_scale4(const device ushort* p, uint k0, uint signs) {
  if (signs) {
    const uint bits = (uint(p[k0 >> 4]) >> (k0 & 15u)) & 15u;
    return float4(
        (bits & 1u) ? -1.0f : 1.0f,
        (bits & 2u) ? -1.0f : 1.0f,
        (bits & 4u) ? -1.0f : 1.0f,
        (bits & 8u) ? -1.0f : 1.0f
    );
  }
  return float4(*(const device half4*)(p + k0));
}

inline half ling_exl3_val(ushort state, uint codebook) {
  uint x = uint(state) * (codebook == 2u ? 0x83DCD12Du : codebook == 1u ? 0xCBAC1FEDu : 89226354u);
  if (codebook == 2u) {
    const uint h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
    return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
  }
  if (codebook == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16))));
}

inline uint ling_exl3_word_u16(const device ushort* tile, uint i) {
  return uint(tile[2u * i]) | (uint(tile[2u * i + 1u]) << 16);
}

inline ushort ling_exl3_mapped_u16(const device ushort* tile, uint map) {
  const uint wi = map & 63u;
  const uint off = (map >> 6) & 31u;
  const uint lo = ling_exl3_word_u16(tile, wi);
  const uint hi = ling_exl3_word_u16(tile, map >> 11);
  const uint carry = (hi >> ((32u - off) & 31u)) & (0u - uint(off != 0u));
  return ushort(((lo << off) | carry) >> 16);
}

inline void ling_exl3_hadamard(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

template <uint CB>
inline half2 ling_exl3_val_h2(uint sa, uint sb) {
  const uint s0 = sa & 0xFFFFu, s1 = sb & 0xFFFFu;
  if constexpr (CB == 2u) {
    const uint x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
    const uint t0 = (x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu);
    const uint t1 = (x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu);
    const uint h0 = (t0 + (t0 >> 16)) & 0xFFFFu, h1 = (t1 + (t1 >> 16)) & 0xFFFFu;
    return fma(as_type<half2>(0x64006400u | h0 | (h1 << 16)),
               half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
  } else if constexpr (CB == 1u) {
    const half2 a = as_type<half2>(((s0 * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u);
    const half2 b = as_type<half2>(((s1 * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u);
    return half2(a.x + a.y, b.x + b.y);
  } else {
    const half2 a = as_type<half2>(((s0 * 89226354u + 64248484u) & 0x8FFF8FFFu) ^ 0x3B603B60u);
    const half2 b = as_type<half2>(((s1 * 89226354u + 64248484u) & 0x8FFF8FFFu) ^ 0x3B603B60u);
    return half2(a.x + a.y, b.x + b.y);
  }
}

template <uint CB>
inline float ling_exl3_tile_4bpw_t(const device uint* tile, const device half* x_ptr, uint cc, ushort src_cur, ushort src_prev) {
  const float4 fx0 = float4(*(const device half4*)(x_ptr + 0u));
  const float4 fx1 = float4(*(const device half4*)(x_ptr + 4u));
  const float4 fx2 = float4(*(const device half4*)(x_ptr + 8u));
  const float4 fx3 = float4(*(const device half4*)(x_ptr + 12u));
  const uint4 tv = (cc >= 8u) ? *(const device uint4*)(tile + 4u * (cc & 7u)) : uint4(0u);
  const uint w1 = simd_shuffle(tv.x, src_cur);
  const uint w2 = simd_shuffle(tv.y, src_cur);
  const uint w3 = simd_shuffle(tv.z, src_cur);
  const uint w4 = simd_shuffle(tv.w, src_cur);
  const uint w0 = simd_shuffle(tv.w, src_prev);
  const uint p0 = (cc >= 8u) ? w1 : ((w0 << 16) | (w1 >> 16));
  const uint p1 = (cc >= 8u) ? w2 : ((w1 << 16) | (w2 >> 16));
  const uint p2 = (cc >= 8u) ? w3 : ((w2 << 16) | (w3 >> 16));
  const uint p3 = (cc >= 8u) ? w4 : ((w3 << 16) | (w4 >> 16));
  float acc = 0.0f;
  float2 v;
  v = float2(ling_exl3_val_h2<CB>(p0 >> 12, p0 >> 8)); acc = fma(fx0[0], v.x, fma(fx0[1], v.y, acc));
  v = float2(ling_exl3_val_h2<CB>(p0 >> 4,  p0));      acc = fma(fx2[0], v.x, fma(fx2[1], v.y, acc));
  v = float2(ling_exl3_val_h2<CB>(p1 >> 12, p1 >> 8)); acc = fma(fx0[2], v.x, fma(fx0[3], v.y, acc));
  v = float2(ling_exl3_val_h2<CB>(p1 >> 4,  p1));      acc = fma(fx2[2], v.x, fma(fx2[3], v.y, acc));
  v = float2(ling_exl3_val_h2<CB>(p2 >> 12, p2 >> 8)); acc = fma(fx1[0], v.x, fma(fx1[1], v.y, acc));
  v = float2(ling_exl3_val_h2<CB>(p2 >> 4,  p2));      acc = fma(fx3[0], v.x, fma(fx3[1], v.y, acc));
  v = float2(ling_exl3_val_h2<CB>(p3 >> 12, p3 >> 8)); acc = fma(fx1[2], v.x, fma(fx1[3], v.y, acc));
  v = float2(ling_exl3_val_h2<CB>(p3 >> 4,  p3));      acc = fma(fx3[2], v.x, fma(fx3[3], v.y, acc));
  return acc;
}

template <uint CB>
inline float ling_exl3_loop_4bpw(const device uchar* col_base, ulong ks, const device half* xr, uint kt0, uint kt1, uint cc, ushort src_cur, ushort src_prev) {
  float acc = 0.0f;
  for (uint kt = kt0; kt < kt1; ++kt) {
    const device uint* tile = reinterpret_cast<const device uint*>(col_base + ulong(kt) * ks);
    acc += ling_exl3_tile_4bpw_t<CB>(tile, xr + (kt << 4), cc, src_cur, src_prev);
  }
  return acc;
}

template <uint SG_COUNT>
inline void ling_exl3_matmul_ksplit(
    const device half* x_rot,
    const device LingExl3Expert* desc,
    const device int* picks,
    device half* sums,
    uint k_dim,
    uint n_dim,
    uint num_experts,
    uint pair,
    uint nb,
    uint sg,
    uint lane,
    threadgroup float (&part)[SG_COUNT][32]
) {
  const int expert_i = picks[pair];
  if (expert_i < 0 || uint(expert_i) >= num_experts) {
    if (sg == 0u) sums[ulong(pair) * n_dim + nb + lane] = half(0.0);
    return;
  }
  const device LingExl3Expert* d = desc + uint(expert_i);
  const device uchar* data = d->trellis;
  const ulong ks = d->tile_k_stride;
  const ulong ns = d->tile_n_stride;
  const uint halves = d->halves;
  const uint codebook = d->codebook;
  const uint cc = lane & 15u;
  const ulong tile_col = ulong(nb >> 4) + ulong(lane >> 4);
  const uint k_tiles = k_dim >> 4;
  const uint k_per = (k_tiles + SG_COUNT - 1u) / SG_COUNT;
  const uint kt0 = sg * k_per;
  const uint kt1 = min(k_tiles, kt0 + k_per);
  const device half* xr = x_rot + ulong(pair) * k_dim;
  float acc = 0.0f;
  const device uchar* col_base = (d->reserved != 0u)
      ? (data + ulong(nb >> 5) * ns + ulong(lane >> 4) * (ks >> 1))
      : (data + tile_col * ns);
  if (halves == 8u && ((ulong(data) | ks | ns) & 15u) == 0u) {
    const ushort src_cur = ushort((lane & 16u) | 8u | (cc & 7u));
    const ushort src_prev = ushort((lane & 16u) | 8u | ((cc + 7u) & 7u));
    if (codebook == 1u) acc = ling_exl3_loop_4bpw<1u>(col_base, ks, xr, kt0, kt1, cc, src_cur, src_prev);
    else if (codebook == 2u) acc = ling_exl3_loop_4bpw<2u>(col_base, ks, xr, kt0, kt1, cc, src_cur, src_prev);
    else acc = ling_exl3_loop_4bpw<0u>(col_base, ks, xr, kt0, kt1, cc, src_cur, src_prev);
  } else {
    const uint ring = 128u * halves;
    uint maps[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      const uint m = (i & 7u) >> 1;
      const uint n = (i & 1u) + 2u * ((i >> 3) & 1u);
      const uint p = (4u * (cc & 7u) + m) * 8u + 4u * (cc >> 3) + n;
      const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1;
      const uint start = (end + ring - 16u) % ring;
      const uint wi = start >> 5;
      const uint off = start & 31u;
      const uint next = wi + 1u == 4u * halves ? 0u : wi + 1u;
      maps[i] = wi | (off << 6) | (next << 11);
    }
    for (uint kt = kt0; kt < kt1; ++kt) {
      const device ushort* tile = reinterpret_cast<const device ushort*>(col_base + ulong(kt) * ks);
      const device half* xp = xr + (kt << 4);
      #pragma unroll
      for (uint i = 0u; i < 16u; ++i) {
        const ushort st = ling_exl3_mapped_u16(tile, maps[i]);
        acc = fma(float(xp[i]), float(ling_exl3_val(st, codebook)), acc);
      }
    }
  }
  part[sg][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float total = part[0][lane];
    #pragma unroll
    for (uint s = 1u; s < SG_COUNT; ++s) total += part[s][lane];
    sums[ulong(pair) * n_dim + nb + lane] = half(total);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_exl3_rot_gu_in(
    const device ushort* x [[buffer(0)]],
    const device LingExl3Expert* desc_g [[buffer(1)]],
    const device LingExl3Expert* desc_u [[buffer(2)]],
    const device int* picks [[buffer(3)]],
    device half* x_rot_g [[buffer(4)]],
    device half* x_rot_u [[buffer(5)]],
    constant LingExl3Args& a [[buffer(6)]],
    const device uint* bucket_pairs [[buffer(7)]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
  const uint dst_slot = tg.y, pairs = a.rows * a.top_k;
  const uint base = (tg.x * sgs + sg) * 128u;
  if (dst_slot >= pairs || base >= a.hidden) return;
  const uint pair = ((a.flags & 2u) != 0u) ? bucket_pairs[dst_slot] : dst_slot;
  const int expert_i = picks[pair];
  if (expert_i < 0 || uint(expert_i) >= a.num_experts) return;
  const uint expert = uint(expert_i), row = pair / a.top_k;
  const device LingExl3Expert* dg = desc_g + expert, *du = desc_u + expert;
  const uint k0 = base + lane * 4u;
  const ushort4 xr = *(const device ushort4*)(x + ulong(row) * a.hidden + k0);
  const float4 xv = float4(
      as_type<float>(uint(xr.x) << 16),
      as_type<float>(uint(xr.y) << 16),
      as_type<float>(uint(xr.z) << 16),
      as_type<float>(uint(xr.w) << 16)
  );
  const float4 sg4 = xv * ling_exl3_scale4(dg->su, k0, dg->su_signs);
  const float4 su4 = xv * ling_exl3_scale4(du->su, k0, du->su_signs);
  float vg[4] = { sg4.x, sg4.y, sg4.z, sg4.w };
  float vu[4] = { su4.x, su4.y, su4.z, su4.w };
  ling_exl3_hadamard(vg, lane);
  ling_exl3_hadamard(vu, lane);
  device half* out_g = x_rot_g + ulong(dst_slot) * a.hidden;
  device half* out_u = x_rot_u + ulong(dst_slot) * a.hidden;
  const float inv_s = 0.08838834764831845f;
  *(device half4*)(out_g + k0) = half4(half(vg[0] * inv_s), half(vg[1] * inv_s), half(vg[2] * inv_s), half(vg[3] * inv_s));
  *(device half4*)(out_u + k0) = half4(half(vu[0] * inv_s), half(vu[1] * inv_s), half(vu[2] * inv_s), half(vu[3] * inv_s));
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_exl3_gu_matmul(
    const device half* x_rot_g [[buffer(0)]],
    const device half* x_rot_u [[buffer(1)]],
    const device LingExl3Expert* desc_g [[buffer(2)]],
    const device LingExl3Expert* desc_u [[buffer(3)]],
    const device int* picks [[buffer(4)]],
    device half* sums_g [[buffer(5)]],
    device half* sums_u [[buffer(6)]],
    constant LingExl3Args& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
  const uint pairs = a.rows * a.top_k;
  if (tg.y >= pairs) return;
  threadgroup float part[8][32];
  if (tg.z == 0u) {
    ling_exl3_matmul_ksplit<8u>(x_rot_g, desc_g, picks, sums_g, a.hidden, a.moe_inter, a.num_experts, tg.y, tg.x * 32u, sg, lane, part);
  } else {
    ling_exl3_matmul_ksplit<8u>(x_rot_u, desc_u, picks, sums_u, a.hidden, a.moe_inter, a.num_experts, tg.y, tg.x * 32u, sg, lane, part);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_exl3_swiglu_rot_in(
    const device half* sums_g [[buffer(0)]], const device half* sums_u [[buffer(1)]],
    const device LingExl3Expert* desc_g [[buffer(2)]], const device LingExl3Expert* desc_u [[buffer(3)]],
    const device LingExl3Expert* desc_d [[buffer(4)]], const device int* picks [[buffer(5)]],
    device half* act_rot [[buffer(6)]], constant LingExl3Args& a [[buffer(7)]],
    const device uint* bucket_pairs [[buffer(8)]],
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
  const uint slot = tg.y, pairs = a.rows * a.top_k;
  const uint base = (tg.x * sgs + sg) * 128u;
  if (slot >= pairs || base >= a.moe_inter) return;
  const uint pair = ((a.flags & 2u) != 0u) ? bucket_pairs[slot] : slot;
  const int expert_i = picks[pair];
  if (expert_i < 0 || uint(expert_i) >= a.num_experts) return;
  const uint expert = uint(expert_i);
  const device LingExl3Expert* dg = desc_g + expert;
  const device LingExl3Expert* du = desc_u + expert;
  const device LingExl3Expert* dd = desc_d + expert;
  const device half* pg = sums_g + ulong(slot) * a.moe_inter;
  const device half* pu = sums_u + ulong(slot) * a.moe_inter;
  const uint k0 = base + lane * 4u;
  const float4 pg4 = float4(*(const device half4*)(pg + k0));
  const float4 pu4 = float4(*(const device half4*)(pu + k0));
  float vg[4] = { pg4.x, pg4.y, pg4.z, pg4.w };
  float vu[4] = { pu4.x, pu4.y, pu4.z, pu4.w };
  ling_exl3_hadamard(vg, lane);
  ling_exl3_hadamard(vu, lane);
  const float4 svg = ling_exl3_scale4(dg->sv, k0, dg->sv_signs);
  const float4 svu = ling_exl3_scale4(du->sv, k0, du->sv_signs);
  const float4 sud = ling_exl3_scale4(dd->su, k0, dd->su_signs);
  const float4 bg = dg->has_bias ? float4(*(const device half4*)(dg->bias + k0)) : float4(0.0f);
  const float4 bu = du->has_bias ? float4(*(const device half4*)(du->bias + k0)) : float4(0.0f);
  const float inv_s = 0.08838834764831845f;
  #pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const float og = (vg[j] * inv_s) * svg[j] + bg[j];
    const float ou = (vu[j] * inv_s) * svu[j] + bu[j];
    const float gv = float(bfloat(og));
    float uv = float(bfloat(ou));
    const float e = precise::exp(-abs(gv));
    float silu = float(bfloat((gv < 0.0f ? gv * e : gv) / (1.0f + e)));
    if (a.limit > 0.0f) {
      silu = min(silu, a.limit);
      uv = clamp(uv, -a.limit, a.limit);
    }
    vg[j] = float(bfloat(silu * uv)) * sud[j];
  }
  ling_exl3_hadamard(vg, lane);
  device half* dst = act_rot + ulong(slot) * a.moe_inter;
  *(device half4*)(dst + k0) = half4(half(vg[0] * inv_s), half(vg[1] * inv_s), half(vg[2] * inv_s), half(vg[3] * inv_s));
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_exl3_down_matmul(
    const device half* act_rot [[buffer(0)]],
    const device LingExl3Expert* desc_d [[buffer(1)]],
    const device int* picks [[buffer(2)]],
    device half* sums_d [[buffer(3)]],
    constant LingExl3Args& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
  const uint pairs = a.rows * a.top_k;
  if (tg.y >= pairs) return;
  threadgroup float part[4][32];
  ling_exl3_matmul_ksplit<4u>(act_rot, desc_d, picks, sums_d, a.moe_inter, a.hidden, a.num_experts, tg.y, tg.x * 32u, sg, lane, part);
}

// Parallel 8-SG down rotate_out + FP32 weighted top-k combine + ungated shared expert add into final BF16 y.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_exl3_rot_out_combine(
    const device half* sums_d [[buffer(0)]],
    const device LingExl3Expert* desc_d [[buffer(1)]],
    const device int* picks [[buffer(2)]],
    const device float* weights [[buffer(3)]],
    const device bfloat* shared_out [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant LingExl3Args& a [[buffer(6)]],
    const device uint* pair_to_slot [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
  const uint row = tg.y;
  if (row >= a.rows) return;
  const uint base = tg.x * 128u;
  const ulong pair_base = ulong(row) * a.top_k;
  threadgroup float slot_vals[8][128];
  const uint chunks = (a.top_k + 7u) >> 3;
  float acc_s = 0.0f;
  const uint k0 = base + lane * 4u;
  for (uint ch = 0u; ch < chunks; ++ch) {
    const uint s = ch * 8u + sg;
    if (s < a.top_k) {
      const ulong pair = pair_base + s;
      const int expert_i = picks[pair];
      if (expert_i >= 0 && uint(expert_i) < a.num_experts) {
        const device LingExl3Expert* dd = desc_d + uint(expert_i);
        const ulong src_slot = ((a.flags & 2u) != 0u) ? ulong(pair_to_slot[pair]) : pair;
        const device half* sr = sums_d + src_slot * a.hidden;
        const float4 sr4 = float4(*(const device half4*)(sr + k0));
        float v[4] = { sr4.x, sr4.y, sr4.z, sr4.w };
        ling_exl3_hadamard(v, lane);
        const float w = weights[pair];
        const float4 sv4 = ling_exl3_scale4(dd->sv, k0, dd->sv_signs);
        const float4 bd4 = dd->has_bias ? float4(*(const device half4*)(dd->bias + k0)) : float4(0.0f);
        const float inv_s = 0.08838834764831845f;
        float4 out4;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          const float val = (v[j] * inv_s) * sv4[j] + bd4[j];
          out4[j] = float(bfloat(val)) * w;
        }
        *(threadgroup float4*)(&slot_vals[sg][lane * 4u]) = out4;
      } else {
        *(threadgroup float4*)(&slot_vals[sg][lane * 4u]) = float4(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
      const uint take = min(8u, a.top_k - ch * 8u);
      float acc = (ch == 0u) ? 0.0f : acc_s;
      for (uint i = 0u; i < take; ++i) acc += slot_vals[i][tid];
      acc_s = acc;
    }
    if (ch + 1u < chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid < 128u) {
    const ulong off = ulong(row) * a.hidden + base + tid;
    if ((a.flags & 1u) != 0u) {
      out[off] = bfloat(float(bfloat(acc_s)) + float(shared_out[off]));
    } else {
      out[off] = bfloat(acc_s);
    }
  }
}
