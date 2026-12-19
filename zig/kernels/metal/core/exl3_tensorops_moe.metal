// Disk-native grouped EXL3 MoE on Metal 4 tensor units: a GPU plan, tiled rotations, six buckets, fused act.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define TF_EXL3_TO_MOE_MUL1 0x83DCD12Du
#define TF_EXL3_TO_MOE_SLOTS 24576u
#define TF_EXL3_TO_MOE_TILES 1264u

struct TfExl3Expert {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};

struct TfExl3ToMoeTile {
  uint expert_id, slot_start, tile_rows, x_rot_tile_idx;
};

struct TfExl3ToMoePlan {
  uint offsets[513];
  uint order[TF_EXL3_TO_MOE_SLOTS];
  TfExl3ToMoeTile flat[3][TF_EXL3_TO_MOE_TILES];
  TfExl3ToMoeTile buckets[18][TF_EXL3_TO_MOE_TILES];
  uint ind[21][4];
  uint total_tiles;
  uint flat_counts[3];
  uint bucket_tiles[18];
};

struct TfExl3ToMoePlanArgs {
  uint slots, experts, k, n, tile_m;
};

struct TfExl3ToMoeRotArgs {
  uint slots, picks, per_slot_x, k;
  ulong x_stride;
  uint tile_m, pad;
};

struct TfExl3ToMoeGemmArgs {
  uint k, n, y_stride, x_rot_rows;
};

struct TfExl3ToMoeSwigluArgs {
  uint rows, width, weighted, has_y;
  float limit;
};

struct TfExl3ToMoeCombineArgs {
  uint rows, n, picks, experts, has_shared;
};

static_assert(sizeof(TfExl3Expert) == 72, "TfExl3Expert ABI mismatch");
static_assert(sizeof(TfExl3ToMoeTile) == 16, "MoE tile ABI mismatch");
static_assert(sizeof(TfExl3ToMoePlan) == 525484, "MoE plan ABI mismatch");
static_assert(sizeof(TfExl3ToMoePlanArgs) == 20, "MoE plan args ABI mismatch");
static_assert(sizeof(TfExl3ToMoeRotArgs) == 32, "MoE rot args ABI mismatch");
static_assert(sizeof(TfExl3ToMoeGemmArgs) == 16, "MoE gemm args ABI mismatch");

inline float tf_exl3_to_moe_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i / 16u] >> (i % 16u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void tf_exl3_to_moe_hadamard(thread float (&v)[4], uint lane) {
  for (uint d = 1; d < 32; d *= 2) {
    for (uint j = 0; j < 4; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

// tf_fast_mul1's register-only four-instruction decode; a control changes the final hex digit.
inline half tf_exl3_to_moe_mul1(ushort state) {
  const uint x = uint(state) * TF_EXL3_TO_MOE_MUL1;
  const uint bs = (x & 0x00FF00FFu) + ((x >> 8u) & 0x00FF00FFu);
  const half hs = as_type<half>(ushort((bs * 0x00010001u + 0x64000000u) >> 16u));
  return fma(hs, as_type<half>(ushort(0x1EEEu)), as_type<half>(ushort(0xC931u)));
}

inline half tf_exl3_to_moe_value(ushort state, uint codebook) {
  if (codebook == 2u) return tf_exl3_to_moe_mul1(state);
  uint x = uint(state) * (codebook == 1u ? 0xCBAC1FEDu : 89226354u);
  if (codebook == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16))));
}

inline uint tf_exl3_to_moe_bucket(uint halves) {
  if (halves == 4u) return 0u;
  if (halves == 6u) return 1u;
  if (halves == 8u) return 2u;
  if (halves == 10u) return 3u;
  if (halves == 12u) return 4u;
  if (halves == 5u) return 5u;
  return 6u;
}

// Emit one tile into its height section and width bucket; `HC` is the height class, `H` the tile height.
#define TF_EXL3_TO_MOE_EMIT(HC, H, B, E, SLOT, ROWS)                                                              \
  do {                                                                                                           \
    TfExl3ToMoeTile tile;                                                                                        \
    tile.expert_id = (E);                                                                                        \
    tile.slot_start = (SLOT);                                                                                    \
    tile.tile_rows = (ROWS);                                                                                     \
    tile.x_rot_tile_idx = xrot;                                                                                  \
    plan->flat[(HC)][flat_counts[(HC)]] = tile;                                                                  \
    plan->buckets[(HC) * 6u + (B)][bucket_counts[(HC) * 6u + (B)]] = tile;                                       \
    flat_counts[(HC)] += 1u;                                                                                     \
    bucket_counts[(HC) * 6u + (B)] += 1u;                                                                        \
    xrot += (H) / 16u;                                                                                           \
  } while (0)

// A 512-thread histogram orders the slots; thread 0 alone writes order, tiles, buckets and ind for determinism.
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_exl3_to_moe_plan(
    const device uint* routes [[buffer(0)]], const device TfExl3Expert* descriptors [[buffer(1)]],
    device TfExl3ToMoePlan* plan [[buffer(2)]], constant TfExl3ToMoePlanArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[512];
  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < a.slots; s += 512u) {
    const uint ex = routes[s];
    if (ex < a.experts) atomic_fetch_add_explicit(&hist[ex], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0u) return;
  for (uint e = 0u; e <= a.experts; ++e) plan->offsets[e] = 0u;
  for (uint e = 0u; e < a.experts; ++e) plan->offsets[e + 1u] = atomic_load_explicit(&hist[e], memory_order_relaxed);
  uint sum = 0u;
  for (uint e = 0u; e < a.experts; ++e) {
    const uint count = plan->offsets[e + 1u];
    plan->offsets[e] = sum;
    sum += count;
  }
  plan->offsets[a.experts] = sum;
  for (uint e = 0u; e < a.experts; ++e) atomic_store_explicit(&hist[e], plan->offsets[e], memory_order_relaxed);
  for (uint s = 0u; s < a.slots; ++s) {
    const uint ex = routes[s];
    if (ex < a.experts) {
      const uint c = atomic_load_explicit(&hist[ex], memory_order_relaxed);
      plan->order[c] = s;
      atomic_store_explicit(&hist[ex], c + 1u, memory_order_relaxed);
    }
  }
  const uint tm = a.tile_m;
  uint flat_counts[3] = { 0u, 0u, 0u };
  uint bucket_counts[18] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
  uint xrot = 0u;
  const bool greedy = tm == 64u;
  for (uint e = 0u; e < a.experts; ++e) {
    const uint count = plan->offsets[e + 1u] - plan->offsets[e];
    if (count == 0u) continue;
    const uint b = tf_exl3_to_moe_bucket(descriptors[e].halves);
    if (b >= 6u) continue;
    const uint start = plan->offsets[e];
    const bool mhalf = b == 1u || b == 2u || b == 5u;
    if (greedy && mhalf) {
      const uint full = count / 64u;
      const uint rem = count % 64u;
      uint slot = start;
      for (uint t = 0u; t < full; ++t) {
        TF_EXL3_TO_MOE_EMIT(2u, 64u, b, e, slot, 64u);
        slot += 64u;
      }
      if (rem > 48u) {
        TF_EXL3_TO_MOE_EMIT(2u, 64u, b, e, slot, rem);
      } else if (rem > 32u) {
        TF_EXL3_TO_MOE_EMIT(1u, 32u, b, e, slot, 32u);
        slot += 32u;
        TF_EXL3_TO_MOE_EMIT(0u, 16u, b, e, slot, rem - 32u);
      } else if (rem > 16u) {
        TF_EXL3_TO_MOE_EMIT(1u, 32u, b, e, slot, rem);
      } else if (rem > 0u) {
        TF_EXL3_TO_MOE_EMIT(0u, 16u, b, e, slot, rem);
      }
    } else if (tm == 64u) {
      const uint full = count / 32u;
      const uint rem = count % 32u;
      uint slot = start;
      for (uint t = 0u; t < full; ++t) {
        TF_EXL3_TO_MOE_EMIT(1u, 32u, b, e, slot, 32u);
        slot += 32u;
      }
      if (rem > 0u) TF_EXL3_TO_MOE_EMIT(1u, 32u, b, e, slot, rem);
    } else if (tm == 16u) {
      const uint tiles = (count + 15u) / 16u;
      uint slot = start;
      for (uint t = 0u; t < tiles; ++t) {
        TF_EXL3_TO_MOE_EMIT(0u, 16u, b, e, slot, min(16u, count - t * 16u));
        slot += 16u;
      }
    } else {
      const uint tiles = (count + 31u) / 32u;
      uint slot = start;
      for (uint t = 0u; t < tiles; ++t) {
        TF_EXL3_TO_MOE_EMIT(1u, 32u, b, e, slot, min(32u, count - t * 32u));
        slot += 32u;
      }
    }
  }
  plan->total_tiles = flat_counts[0] + flat_counts[1] + flat_counts[2];
  plan->flat_counts[0] = flat_counts[0];
  plan->flat_counts[1] = flat_counts[1];
  plan->flat_counts[2] = flat_counts[2];
  for (uint i = 0u; i < 18u; ++i) plan->bucket_tiles[i] = bucket_counts[i];
  for (uint h = 0u; h < 3u; ++h) {
    const uint height = (h == 0u) ? 16u : (h == 1u ? 32u : 64u);
    for (uint b = 0u; b < 6u; ++b) {
      const uint idx = h * 6u + b;
      plan->ind[idx][0] = a.n / 128u;
      plan->ind[idx][1] = bucket_counts[idx];
      plan->ind[idx][2] = 1u;
      plan->ind[idx][3] = 0u;
    }
    plan->ind[18u + h][0] = a.k / 128u;
    plan->ind[18u + h][1] = flat_counts[h] * (height / 4u);
    plan->ind[18u + h][2] = 1u;
    plan->ind[18u + h][3] = 0u;
  }
}
#undef TF_EXL3_TO_MOE_EMIT

// Indirect rotation: each flat tile's tile_m rows, four a threadgroup, using the tile's own su.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_to_moe_rot_in(
    const device ushort* x [[buffer(0)]], const device TfExl3Expert* descriptors [[buffer(1)]],
    const device TfExl3ToMoeTile* tiles [[buffer(2)]], const device uint* order [[buffer(3)]],
    device half* x_rot [[buffer(4)]], constant TfExl3ToMoeRotArgs& a [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint shift = (a.tile_m == 64u) ? 4u : (a.tile_m == 32u ? 3u : 2u);
  const uint mask = (a.tile_m == 64u) ? 15u : (a.tile_m == 32u ? 7u : 3u);
  const uint tile_idx = tg.y >> shift;
  const uint r = (tg.y & mask) * 4u + sg;
  const TfExl3ToMoeTile tile = tiles[tile_idx];
  const uint base = tg.x * 128u;
  device half* dst = x_rot + (ulong(tile.x_rot_tile_idx) * 16u + r) * a.k + base;
  if (r >= tile.tile_rows) {
    for (uint q = 0u; q < 4u; ++q) dst[lane + 32u * q] = half(0.0f);
    return;
  }
  const uint slot = order[tile.slot_start + r];
  const uint src = a.per_slot_x != 0u ? slot : slot / a.picks;
  const device TfExl3Expert& d = descriptors[tile.expert_id];
  float v[4];
  for (uint q = 0u; q < 4u; ++q) {
    const uint at = base + lane + 32u * q;
    v[q] = as_type<float>(uint(x[ulong(src) * a.x_stride + at]) << 16) * tf_exl3_to_moe_scale(d.su, at, d.su_signs);
  }
  tf_exl3_to_moe_hadamard(v, lane);
  for (uint q = 0u; q < 4u; ++q) dst[lane + 32u * q] = half(v[q] * 0.08838834764831845f);
}

template <uint B, bool Aligned4>
inline void tf_exl3_to_moe_words(const device uchar* tile, uint lane, thread uint (&ws)[B + 1u]) {
  const uint s = (lane & 7u) * B;
  if (Aligned4) {
    const device uint* q = reinterpret_cast<const device uint*>(tile);
    for (uint j = 0u; j < B; ++j) ws[1u + j] = q[s + j];
  } else {
    const device ushort* q = reinterpret_cast<const device ushort*>(tile);
    for (uint j = 0u; j < B; ++j) ws[1u + j] = uint(q[2u * (s + j)]) | (uint(q[2u * (s + j) + 1u]) << 16u);
  }
  const uint prev = (lane & ~7u) | ((lane - 1u) & 7u);
  ws[0] = simd_shuffle(ws[B], ushort(prev));
}

template <bool Aligned4>
inline void tf_exl3_to_moe_words5(const device uchar* tile, uint lane, thread uint (&ws)[4]) {
  const uint b32 = ((lane & 7u) >> 1u) * 5u;
  uint w0, w1, w2;
  if (Aligned4) {
    const device uint* q = reinterpret_cast<const device uint*>(tile);
    const uint idx = b32 + ((lane & 1u) != 0u ? 2u : 0u);
    w0 = q[idx];
    w1 = q[idx + 1u];
    w2 = q[idx + 2u];
  } else {
    const device ushort* q = reinterpret_cast<const device ushort*>(tile);
    const uint u = (b32 + ((lane & 1u) != 0u ? 2u : 0u)) * 2u;
    w0 = uint(q[u]) | (uint(q[u + 1u]) << 16u);
    w1 = uint(q[u + 2u]) | (uint(q[u + 3u]) << 16u);
    w2 = uint(q[u + 4u]) | (uint(q[u + 5u]) << 16u);
  }
  const uint prev = (lane & ~7u) | ((lane - 1u) & 7u);
  const uint prev_w2 = simd_shuffle(w2, ushort(prev));
  if ((lane & 1u) == 0u) {
    ws[0] = prev_w2; ws[1] = w0; ws[2] = w1; ws[3] = w2;
  } else {
    ws[0] = w0 >> 16u;
    ws[1] = (w0 << 16u) | (w1 >> 16u);
    ws[2] = (w1 << 16u) | (w2 >> 16u);
    ws[3] = w2 << 16u;
  }
}

template <uint H, uint M>
inline ushort tf_exl3_to_moe_state(const thread uint (&ws)[(H == 5u ? 3u : (H / 2u)) + 1u]) {
  constexpr uint B = H / 2u;
  constexpr uint bit = (H == 5u) ? (16u + ((5u * M + 4u + (M & 1u)) >> 1u)) : (16u + (M + 1u) * B);
  constexpr uint wi = bit >> 5, off = bit & 31u;
  constexpr uint next = (off <= 16u) ? wi : (wi + 1u);
  constexpr uint left = (off <= 16u) ? 0u : (off - 16u);
  constexpr uint right = (off <= 16u) ? (16u - off) : (48u - off);
  return (off <= 16u) ? ushort(ws[wi] >> right) : ushort((ws[wi] << left) | (ws[next] >> right));
}

inline void tf_exl3_to_moe_put4(threadgroup half* p, half a, half b, half c, half d) {
  *reinterpret_cast<threadgroup half4*>(p) = half4(a, b, c, d);
}

template <uint H, bool Fast>
inline void tf_exl3_to_moe_unpack(const device uchar* tile, uint lane, uint aligned4, uint codebook,
                                  threadgroup half* r0, threadgroup half* r8) {
  uint ws[(H == 5u ? 3u : (H / 2u)) + 1u];
  if constexpr (H == 5u) {
    if (Fast) tf_exl3_to_moe_words5<true>(tile, lane, ws);
    else if (aligned4 != 0u) tf_exl3_to_moe_words5<true>(tile, lane, ws);
    else tf_exl3_to_moe_words5<false>(tile, lane, ws);
  } else {
    if (Fast) tf_exl3_to_moe_words<H / 2u, true>(tile, lane, ws);
    else if (aligned4 != 0u) tf_exl3_to_moe_words<H / 2u, true>(tile, lane, ws);
    else tf_exl3_to_moe_words<H / 2u, false>(tile, lane, ws);
  }
#define TF_EXL3_TO_MOE_W(M) (Fast ? tf_exl3_to_moe_mul1(tf_exl3_to_moe_state<H, M>(ws)) : tf_exl3_to_moe_value(tf_exl3_to_moe_state<H, M>(ws), codebook))
#define TF_EXL3_TO_MOE_PUT(P, M0, M1, M2, M3) tf_exl3_to_moe_put4(P, TF_EXL3_TO_MOE_W(M0), TF_EXL3_TO_MOE_W(M1), TF_EXL3_TO_MOE_W(M2), TF_EXL3_TO_MOE_W(M3))
  TF_EXL3_TO_MOE_PUT(r0 + 0u, 0u, 1u, 8u, 9u);
  TF_EXL3_TO_MOE_PUT(r0 + 8u, 2u, 3u, 10u, 11u);
  TF_EXL3_TO_MOE_PUT(r8 + 0u, 4u, 5u, 12u, 13u);
  TF_EXL3_TO_MOE_PUT(r8 + 8u, 6u, 7u, 14u, 15u);
  TF_EXL3_TO_MOE_PUT(r0 + 4u, 16u, 17u, 24u, 25u);
  TF_EXL3_TO_MOE_PUT(r0 + 12u, 18u, 19u, 26u, 27u);
  TF_EXL3_TO_MOE_PUT(r8 + 4u, 20u, 21u, 28u, 29u);
  TF_EXL3_TO_MOE_PUT(r8 + 12u, 22u, 23u, 30u, 31u);
#undef TF_EXL3_TO_MOE_PUT
#undef TF_EXL3_TO_MOE_W
}

// wt dies after the last op.run, so the epilogue's red reuses the same threadgroup bytes.
template <int BM>
union TfExl3ToMoeSmem {
  half wt[4096];
  float red[2 * BM * 64];
};

// A concrete 16xBM slice per tile height: the lint resolves slice only with literal extents.
template <int BM>
struct TfExl3ToMoeSlice;

template <>
struct TfExl3ToMoeSlice<16> {
  static inline auto run(tensor<device half, dextents<int32_t, 2>, tensor_inline> tA, int k_off, int m0) {
    return tA.slice<16, 16>(k_off, m0);
  }
};

template <>
struct TfExl3ToMoeSlice<32> {
  static inline auto run(tensor<device half, dextents<int32_t, 2>, tensor_inline> tA, int k_off, int m0) {
    return tA.slice<16, 32>(k_off, m0);
  }
};

// The K-loop alone is duplicated for Fast and the general decode; the tensor setup and epilogue compile once.
template <uint H, int BM, bool Fast, typename Op, typename CT>
inline void tf_exl3_to_moe_kloop(const device TfExl3Expert& d, constant TfExl3ToMoeGemmArgs& a,
                                 uint aligned4, threadgroup half* r0, threadgroup half* r8,
                                 uint bn, uint n_half, uint k_half, uint x_base, uint lane,
                                 tensor<device half, dextents<int32_t, 2>, tensor_inline> tA,
                                 tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline> tB,
                                 thread Op& op, thread CT& cT) {
  const uint tile_n = bn * 8u + n_half * 4u + (lane >> 3);
  const device uchar* tb = d.trellis + ulong(k_half * 4u) * d.tile_k_stride + ulong(tile_n) * d.tile_n_stride;
  int k_off = int(k_half * 64u);
  for (uint bk = 0u; bk < a.k / 128u; ++bk) {
    for (uint kt = 0u; kt < 4u; ++kt) {
      tf_exl3_to_moe_unpack<H, Fast>(tb, lane, aligned4, d.codebook, r0, r8);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto sA = TfExl3ToMoeSlice<BM>::run(tA, k_off, int(x_base));
      op.run(sA, tB, cT);
      tb += d.tile_k_stride;
      k_off += 16;
    }
    tb += 4ul * d.tile_k_stride;
    k_off += 64;
  }
}

template <uint H, int BM>
inline void tf_exl3_to_moe_gemm_impl(const device TfExl3Expert* descriptors, const device TfExl3ToMoeTile* tiles,
                                     const device uint* order, device half* x_rot, device bfloat* y,
                                     constant TfExl3ToMoeGemmArgs& a, threadgroup half* wt,
                                     threadgroup float* red, uint sg, uint lane, uint2 tg) {
  using namespace mpp::tensor_ops;
  constexpr uint half_elems = uint(BM) * 64u, rows_per_sg = uint(BM) / 4u;
  const TfExl3ToMoeTile tile = tiles[tg.y];
  const device TfExl3Expert& d = descriptors[tile.expert_id];
  const uint bn = tg.x, n_half = sg >> 1, k_half = sg & 1u;
  const uint x_base = tile.x_rot_tile_idx * 16u;
  threadgroup half* wt_sg = wt + sg * 1024u;
  threadgroup half* r0 = wt_sg + ((lane >> 3) * 16u + (lane & 7u)) * 16u;
  threadgroup half* r8 = r0 + 128u;
  constexpr auto desc = matmul2d_descriptor(BM, 64, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(x_rot, dextents<int32_t, 2>(int(a.k), int(a.x_rot_rows)));
  tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline> tB((threadgroup half*)wt_sg, extents<int32_t, 16, 64>());
  auto sA0 = tA.slice<16, BM>(0, int(x_base));
  auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB), float>();
  for (ushort e = 0; e < 2u * uint(BM); ++e) cT[e] = 0.0f;
  const uint aligned4 = ((ulong(d.trellis) | d.tile_k_stride | d.tile_n_stride) & 3ul) == 0ul ? 1u : 0u;
  if (aligned4 != 0u && d.codebook == 2u)
    tf_exl3_to_moe_kloop<H, BM, true>(d, a, aligned4, r0, r8, bn, n_half, k_half, x_base, lane, tA, tB, op, cT);
  else
    tf_exl3_to_moe_kloop<H, BM, false>(d, a, aligned4, r0, r8, bn, n_half, k_half, x_base, lane, tA, tB, op, cT);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_half == 0u) {
    tensor<threadgroup float, extents<int32_t, 64, BM>, tensor_inline> tOut((threadgroup float*)(red + n_half * half_elems), extents<int32_t, 64, BM>());
    cT.store(tOut);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc[rows_per_sg][4];
  for (uint ri = 0u; ri < rows_per_sg; ++ri) {
    const uint r = sg + ri * 4u;
    acc[ri][0] = red[r * 64u + lane];
    acc[ri][1] = red[r * 64u + lane + 32u];
    acc[ri][2] = red[half_elems + r * 64u + lane];
    acc[ri][3] = red[half_elems + r * 64u + lane + 32u];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_half == 1u) {
    tensor<threadgroup float, extents<int32_t, 64, BM>, tensor_inline> tOut((threadgroup float*)(red + n_half * half_elems), extents<int32_t, 64, BM>());
    cT.store(tOut);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint ri = 0u; ri < rows_per_sg; ++ri) {
    const uint r = sg + ri * 4u;
    if (r >= tile.tile_rows) continue;
    const uint slot = order[tile.slot_start + r];
    float out_v[4];
    out_v[0] = acc[ri][0] + red[r * 64u + lane];
    out_v[1] = acc[ri][1] + red[r * 64u + lane + 32u];
    out_v[2] = acc[ri][2] + red[half_elems + r * 64u + lane];
    out_v[3] = acc[ri][3] + red[half_elems + r * 64u + lane + 32u];
    tf_exl3_to_moe_hadamard(out_v, lane);
    for (uint q = 0u; q < 4u; ++q) {
      const uint n = bn * 128u + lane + 32u * q;
      float out = (out_v[q] * 0.08838834764831845f) * tf_exl3_to_moe_scale(d.sv, n, d.sv_signs);
      if (d.has_bias != 0u) out += float(d.bias[n]);
      y[ulong(slot) * a.y_stride + n] = bfloat(out);
    }
  }
}

#define TF_EXL3_TO_MOE_GEMM(NAME, H, BM)                                                                           \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device TfExl3Expert* descriptors [[buffer(0)]], const device TfExl3ToMoeTile* tiles [[buffer(1)]],     \
      const device uint* order [[buffer(2)]], device half* x_rot [[buffer(3)]], device bfloat* y [[buffer(4)]],    \
      constant TfExl3ToMoeGemmArgs& a [[buffer(5)]], uint sg [[simdgroup_index_in_threadgroup]],                   \
      uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {                         \
    threadgroup TfExl3ToMoeSmem<BM> smem;                                                                          \
    tf_exl3_to_moe_gemm_impl<H, BM>(descriptors, tiles, order, x_rot, y, a, smem.wt, smem.red, sg, lane, tg);      \
  }

TF_EXL3_TO_MOE_GEMM(tf_exl3_to_moe_h4_bm16, 4u, 16)
TF_EXL3_TO_MOE_GEMM(tf_exl3_to_moe_h4_bm32, 4u, 32)
TF_EXL3_TO_MOE_GEMM(tf_exl3_to_moe_h5_bm16, 5u, 16)
TF_EXL3_TO_MOE_GEMM(tf_exl3_to_moe_h5_bm32, 5u, 32)
TF_EXL3_TO_MOE_GEMM(tf_exl3_to_moe_h6_bm16, 6u, 16)
TF_EXL3_TO_MOE_GEMM(tf_exl3_to_moe_h6_bm32, 6u, 32)
TF_EXL3_TO_MOE_GEMM(tf_exl3_to_moe_h8_bm16, 8u, 16)
TF_EXL3_TO_MOE_GEMM(tf_exl3_to_moe_h8_bm32, 8u, 32)
TF_EXL3_TO_MOE_GEMM(tf_exl3_to_moe_h10_bm16, 10u, 16)
TF_EXL3_TO_MOE_GEMM(tf_exl3_to_moe_h10_bm32, 10u, 32)
TF_EXL3_TO_MOE_GEMM(tf_exl3_to_moe_h12_bm16, 12u, 16)
TF_EXL3_TO_MOE_GEMM(tf_exl3_to_moe_h12_bm32, 12u, 32)

#undef TF_EXL3_TO_MOE_GEMM

inline ushort tf_exl3_to_moe_round_bf16(float x) {
  uint u = as_type<uint>(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16u) | 0x40u);
  return ushort((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

inline float tf_exl3_to_moe_bf(ushort x) { return as_type<float>(uint(x) << 16u); }
inline float tf_exl3_to_moe_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }

inline int tf_exl3_to_moe_e4m3_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23u) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline float tf_exl3_to_moe_pow2(int e) { return as_type<float>(uint(e + 127) << 23u); }

inline uint tf_exl3_to_moe_e4m3_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20u) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23u) - 120u) << 3u) | ((b >> 20u) & 7u);
  return neg ? (c | 0x80u) : c;
}

inline float tf_exl3_to_moe_e4m3_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7u) | ((c & 0x80u) << 8u)))) * 256.0f;
}

// Clamped SwiGLU, optional route weighting, optional BF16 y, and the exact per-32 E4M3 act_quant value in yq.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_to_swiglu_actq(
    const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
    const device float* weights [[buffer(2)]], device bfloat* y [[buffer(3)]], device bfloat* yq [[buffer(4)]],
    constant TfExl3ToMoeSwigluArgs& a [[buffer(5)]], uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, col = tg.x * 128u + tid;
  if (row >= a.rows || col >= a.width) return;
  const ulong at = ulong(row) * a.width + col;
  const float g = tf_exl3_to_moe_clip(float(gate[at]), -INFINITY, a.limit);
  const float u = tf_exl3_to_moe_clip(float(up[at]), -a.limit, a.limit);
  float s = (g / (1.0f + precise::exp(-g))) * u;
  if (a.weighted != 0u) s *= weights[row];
  const float bf = float(bfloat(s));
  if (a.has_y != 0u) y[at] = bfloat(s);
  const float vq = bf;
  const float amax = simd_max(isfinite(vq) ? fabs(vq) : 0.0f);
  const float bad = simd_max(isfinite(vq) ? 0.0f : 1.0f);
  const int e = tf_exl3_to_moe_e4m3_exp(amax);
  const float q = tf_exl3_to_moe_e4m3_val(tf_exl3_to_moe_e4m3_code(min(fabs(vq) * tf_exl3_to_moe_pow2(-e), 448.0f), signbit(vq))) * tf_exl3_to_moe_pow2(e);
  yq[at] = bfloat(tf_exl3_to_moe_bf(tf_exl3_to_moe_round_bf16(bad != 0.0f ? NAN : q)));
}

// Combine BF16 down outputs in ascending expert order, then add the BF16 shared down when present.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_to_moe_combine(
    const device bfloat* eout [[buffer(0)]], const device bfloat* shared_down [[buffer(1)]],
    const device uint* route_ids [[buffer(2)]], device bfloat* y [[buffer(3)]],
    constant TfExl3ToMoeCombineArgs& d [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= d.rows || base >= d.n) return;
  threadgroup float tmp[8][128];
  threadgroup uint slots[8];
  threadgroup uint bad_flag;
  const ulong id_base = ulong(row) * d.picks;
  if (sg == 0u && lane == 0u) {
    uint exs[8];
    uint bad = 0u;
    for (uint a = 0u; a < d.picks; ++a) {
      slots[a] = a;
      exs[a] = route_ids[id_base + a];
      if (exs[a] >= d.experts) bad = 1u;
    }
    bad_flag = bad;
    if (!bad) {
      for (uint a = 1u; a < d.picks; ++a) {
        const uint s_cur = slots[a], e_cur = exs[a];
        uint j = a;
        while (j > 0u && exs[j - 1u] > e_cur) {
          slots[j] = slots[j - 1u];
          exs[j] = exs[j - 1u];
          --j;
        }
        slots[j] = s_cur;
        exs[j] = e_cur;
      }
    }
  }
  if (sg < d.picks) {
    const uint ex = route_ids[id_base + sg];
    if (ex < d.experts) {
      const ulong s_base = (ulong(row) * d.picks + sg) * d.n + base + lane;
      for (uint j = 0u; j < 4u; ++j) tmp[sg][lane + 32u * j] = float(eout[s_base + 32u * j]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  const ulong y_base = ulong(row) * d.n + base + lane;
  if (bad_flag != 0u) {
    for (uint j = 0u; j < 4u; ++j) y[y_base + 32u * j] = bfloat(NAN);
    return;
  }
  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint rank = 0u; rank < d.picks; ++rank) {
    const uint slot = slots[rank];
    for (uint j = 0u; j < 4u; ++j) acc[j] += tmp[slot][lane + 32u * j];
  }
  if (d.has_shared != 0u) {
    const ulong sh_base = ulong(row) * d.n + base + lane;
    for (uint j = 0u; j < 4u; ++j) acc[j] += float(shared_down[sh_base + 32u * j]);
  }
  for (uint j = 0u; j < 4u; ++j) y[y_base + 32u * j] = bfloat(acc[j]);
}
#endif
