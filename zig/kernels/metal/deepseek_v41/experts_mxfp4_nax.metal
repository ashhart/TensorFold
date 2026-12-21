// DeepSeek V4.1 native MXFP4 grouped MoE prefill on M5+ Metal 4 NAX (V3: MT=128, 8-SG, 16 KiB TGSM, direct-act down).
#include <metal_stdlib>
using namespace metal;

#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant constexpr uint XNAX_MT = 128u;
constant constexpr uint XNAX_BN = 64u;

struct XnaxExpertPtrs {
  device const uchar* w1p;
  device const uchar* w1s;
  device const uchar* w3p;
  device const uchar* w3s;
  device const uchar* w2p;
  device const uchar* w2s;
};

struct XnaxTileArgs {
  uint gx_up, gx_dn, max_tiles;
};

struct XnaxArgs {
  uint K, N, topk, pairs;
  float limit;
};

inline float2 xnax_fp4_pair(uint b) {
  const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
  const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
  return float2(as_type<half2>(mags | signs));
}

inline void xnax_stage32(threadgroup bfloat* dst, uint4 raw, uchar scode) {
  if (scode > 240u) {
    if (scode == 255u) {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j)
        *(threadgroup bfloat4*)(dst + 4u * j) = bfloat4(bfloat(NAN));
      return;
    }
    const int d = int(scode) - 127, d1 = d / 2;
    const float f1 = 16384.0f * as_type<float>(uint(d1 + 127) << 23);
    const float f2 = as_type<float>(uint(d - d1 + 127) << 23);
    _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 4u; ++w) {
      const uint v = raw[w];
      _Pragma("clang loop unroll(full)") for (uint b = 0u; b < 4u; ++b) {
        const float2 p = xnax_fp4_pair((v >> (8u * b)) & 0xFFu);
        *(threadgroup bfloat2*)(dst + 8u * w + 2u * b) = bfloat2((p * f1) * f2);
      }
    }
    return;
  }
  const float sc = as_type<float>((uint(scode) + 14u) << 23);
  _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 4u; ++w) {
    const uint v = raw[w];
    const float2 p0 = xnax_fp4_pair(v & 0xFFu) * sc;
    const float2 p1 = xnax_fp4_pair((v >> 8u) & 0xFFu) * sc;
    const float2 p2 = xnax_fp4_pair((v >> 16u) & 0xFFu) * sc;
    const float2 p3 = xnax_fp4_pair((v >> 24u) & 0xFFu) * sc;
    *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p0.x, p0.y, p1.x, p1.y));
    *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p2.x, p2.y, p3.x, p3.y));
  }
}

inline void xnax_stage16(threadgroup bfloat* dst, uint2 raw, uchar scode) {
  if (scode > 240u) {
    if (scode == 255u) {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j)
        *(threadgroup bfloat4*)(dst + 4u * j) = bfloat4(bfloat(NAN));
      return;
    }
    const int d = int(scode) - 127, d1 = d / 2;
    const float f1 = 16384.0f * as_type<float>(uint(d1 + 127) << 23);
    const float f2 = as_type<float>(uint(d - d1 + 127) << 23);
    _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 2u; ++w) {
      const uint v = raw[w];
      _Pragma("clang loop unroll(full)") for (uint b = 0u; b < 4u; ++b) {
        const float2 p = xnax_fp4_pair((v >> (8u * b)) & 0xFFu);
        *(threadgroup bfloat2*)(dst + 8u * w + 2u * b) = bfloat2((p * f1) * f2);
      }
    }
    return;
  }
  const float sc = as_type<float>((uint(scode) + 14u) << 23);
  _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 2u; ++w) {
    const uint v = raw[w];
    const float2 p0 = xnax_fp4_pair(v & 0xFFu) * sc;
    const float2 p1 = xnax_fp4_pair((v >> 8u) & 0xFFu) * sc;
    const float2 p2 = xnax_fp4_pair((v >> 16u) & 0xFFu) * sc;
    const float2 p3 = xnax_fp4_pair((v >> 24u) & 0xFFu) * sc;
    *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p0.x, p0.y, p1.x, p1.y));
    *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p2.x, p2.y, p3.x, p3.y));
  }
}

inline void xnax_zero16(threadgroup bfloat* dst) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j)
    *(threadgroup bfloat4*)(dst + 4u * j) = bfloat4(0);
}

inline void xnax_zero32(threadgroup bfloat* dst) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j)
    *(threadgroup bfloat4*)(dst + 4u * j) = bfloat4(0);
}

inline int xnax_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}
inline float xnax_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }
inline uint xnax_e4m3_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
  return neg ? (c | 0x80u) : c;
}
inline float xnax_e4m3_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8)))) * 256.0f;
}
inline float xnax_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }

// Build MT=128 tiles from route plan slots and populate indirect dispatch grids for up and down.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_xnax_tiles(
    device const uint* slots [[buffer(0)]], device const uint* nslots [[buffer(1)]],
    device uint4* tiles [[buffer(2)]], device uint4* ind [[buffer(3)]],
    constant XnaxTileArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]]) {
  if (t != 0u) return;
  uint n = 0u;
  const uint ns = nslots[0];
  for (uint s = 0u; s < ns; ++s) {
    const uint e = slots[3u * s];
    const uint start = slots[3u * s + 1u];
    const uint cnt = slots[3u * s + 2u];
    for (uint r = 0u; r < cnt; r += XNAX_MT) {
      if (n < a.max_tiles) tiles[1u + n] = uint4(e, start + r, min(XNAX_MT, cnt - r), 0u);
      ++n;
    }
  }
  const uint clamped = min(n, a.max_tiles);
  tiles[0] = uint4(clamped, 0u, 0u, 0u);
  ind[0] = uint4(clamped > 0u ? a.gx_up : 0u, clamped, 1u, 0u);
  ind[1] = uint4(clamped > 0u ? a.gx_dn : 0u, clamped, 1u, 0u);
}

// Run one MT-row fused gate+up+SwiGLU+act_quant tile with BK=32 on 8 simdgroups (256 threads, exactly 16 KiB TGSM).
template <int MT>
inline void xnax_up_body(device const bfloat* X, XnaxExpertPtrs w, device const uint* pairs,
                         device const float* rweights, uint n0, uint first, uint nr,
                         threadgroup bfloat* tg_mem, device bfloat* act, constant XnaxArgs& a, uint tid) {
  using namespace mpp::tensor_ops;
  threadgroup bfloat* sm_x = tg_mem;               // MT<=128 x 32 bf16 (up to 8 KiB)
  threadgroup bfloat* sm_w1 = tg_mem + 128u * 32u; // 64 x 32 bf16 (4 KiB)
  threadgroup bfloat* sm_w3 = tg_mem + 192u * 32u; // 64 x 32 bf16 (4 KiB)

  const uint G = a.K / 32u;
  const uint rowb = a.K / 2u;

  // Each thread keeps its own pointer/row index in registers (zero extra TGSM -> stays at 16.0 KiB = 2 TGs/core).
  const bool is_w1 = tid < 64u;
  const bool is_w3 = (tid >= 64u) && (tid < 128u);
  const uint wcol = tid & 63u;
  const bool wlive = n0 + wcol < a.N;
  const device uchar* wp = is_w1 ? (w.w1p + ulong(n0 + wcol) * rowb) : (w.w3p + ulong(n0 + wcol) * rowb);
  const device uchar* ws = is_w1 ? (w.w1s + ulong(n0 + wcol) * G) : (w.w3s + ulong(n0 + wcol) * G);

  uint x_row0 = 0u, x_half = 0u;
  bool x_live = false;
  if (tid >= 128u) {
    const uint xid = tid - 128u;
    if constexpr (MT <= 64) {
      x_row0 = xid >> 1u;
      x_half = (xid & 1u) * 16u;
      x_live = x_row0 < nr;
    } else {
      x_row0 = xid;
      x_live = x_row0 < nr;
    }
  }
  const uint x_src_row = x_live ? (pairs[first + x_row0] / a.topk) : 0u;
  const device bfloat* x_ptr = X + ulong(x_src_row) * a.K;

  constexpr auto d_mul = matmul2d_descriptor(MT, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac =
      matmul2d_descriptor(MT, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<8>> op_mul;
  matmul2d<d_mac, execution_simdgroups<8>> op_mac;

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tX(sm_x, dextents<int32_t, 2>(32, MT));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW1(sm_w1, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW3(sm_w3, dextents<int32_t, 2>(32, 64));
  auto acc1 = op_mac.template get_destination_cooperative_tensor<decltype(tX), decltype(tW1), float>();
  auto acc3 = op_mac.template get_destination_cooperative_tensor<decltype(tX), decltype(tW3), float>();

  uint4 w_reg = ((is_w1 || is_w3) && wlive) ? *(const device uint4*)(wp) : uint4(0);
  uchar s_reg = ((is_w1 || is_w3) && wlive) ? ws[0] : 127u;
  uint4 x_r0 = uint4(0), x_r1 = uint4(0), x_r2 = uint4(0), x_r3 = uint4(0);
  if (!is_w1 && !is_w3 && x_live) {
    if constexpr (MT <= 64) {
      const device uint4* src = (const device uint4*)(x_ptr + x_half);
      x_r0 = src[0]; x_r1 = src[1];
    } else {
      const device uint4* src = (const device uint4*)(x_ptr);
      x_r0 = src[0]; x_r1 = src[1]; x_r2 = src[2]; x_r3 = src[3];
    }
  }
  for (uint g = 0u; g < G; ++g) {
    if (is_w1) {
      if (wlive) xnax_stage32(sm_w1 + wcol * 32u, w_reg, s_reg);
      else xnax_zero32(sm_w1 + wcol * 32u);
    } else if (is_w3) {
      if (wlive) xnax_stage32(sm_w3 + wcol * 32u, w_reg, s_reg);
      else xnax_zero32(sm_w3 + wcol * 32u);
    } else {
      if constexpr (MT <= 64) {
        threadgroup uint4* dst = (threadgroup uint4*)(sm_x + x_row0 * 32u + x_half);
        dst[0] = x_r0; dst[1] = x_r1;
      } else {
        threadgroup uint4* dst = (threadgroup uint4*)(sm_x + x_row0 * 32u);
        dst[0] = x_r0; dst[1] = x_r1; dst[2] = x_r2; dst[3] = x_r3;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool more = (g + 1u) < G;
    if (more) {
      if ((is_w1 || is_w3) && wlive) {
        w_reg = *(const device uint4*)(wp + (g + 1u) * 16u);
        s_reg = ws[g + 1u];
      } else if (!is_w1 && !is_w3 && x_live) {
        if constexpr (MT <= 64) {
          const device uint4* src = (const device uint4*)(x_ptr + (g + 1u) * 32u + x_half);
          x_r0 = src[0]; x_r1 = src[1];
        } else {
          const device uint4* src = (const device uint4*)(x_ptr + (g + 1u) * 32u);
          x_r0 = src[0]; x_r1 = src[1]; x_r2 = src[2]; x_r3 = src[3];
        }
      }
    }
    if (g == 0u) {
      op_mul.run(tX, tW1, acc1);
      op_mul.run(tX, tW3, acc3);
    } else {
      op_mac.run(tX, tW1, acc1);
      op_mac.run(tX, tW3, acc3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Reuse all 16 KiB TGSM as float[64][64] for clamped SwiGLU + 32-element act_quant (1 pass for MT<=64, 2 for MT=128).
  threadgroup float* sm_out = (threadgroup float*)tg_mem;
  constexpr uint PASSES = (MT > 64) ? 2u : 1u;
  for (uint pass = 0u; pass < PASSES; ++pass) {
    const uint base_r = pass * 64u;
    if (base_r >= nr) break;
    const uint pass_nr = min(64u, nr - base_r);
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc1.get_capacity(); ++i) {
      if (!acc1.is_valid_element(i)) continue;
      auto idx = acc1.get_multidimensional_index(i);
      const uint col = uint(idx[0]), row = uint(idx[1]);
      if (row >= base_r && row < base_r + pass_nr) {
        const float g_bf = float(bfloat(acc1[i]));
        const float g_v = g_bf != g_bf ? g_bf : min(g_bf, a.limit);
        const float u_v = xnax_clip(float(bfloat(acc3[i])), -a.limit, a.limit);
        const float sw = (g_v / (1.0f + precise::exp(-g_v))) * u_v;
        sm_out[(row - base_r) * 64u + col] = float(bfloat(sw * rweights[pairs[first + row]]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 128 threads = 64 rows x 2 32-col blocks (each thread quantises one 32-element block and writes 4 x uint4).
    if (tid < pass_nr * 2u) {
      const uint rl = tid >> 1u;
      const uint half_n = tid & 1u;
      const uint col0 = half_n * 32u;
      if (n0 + col0 < a.N) {
        threadgroup const float* src = sm_out + rl * 64u + col0;
        float amax = 0.0f;
        bool bad = false;
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 32u; ++j) {
          const float v = src[j];
          bad |= !isfinite(v);
          amax = max(amax, fabs(v));
        }
        const int e = xnax_exp(amax);
        const float inv = xnax_pow2(-e), sc = xnax_pow2(e);
        device bfloat* dst = act + ulong(first + base_r + rl) * a.N + n0 + col0;
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 32u; j += 4u) {
          bfloat4 out4;
          _Pragma("clang loop unroll(full)") for (uint k = 0u; k < 4u; ++k) {
            const float v = src[j + k];
            const float qv = bad ? NAN : xnax_e4m3_val(xnax_e4m3_code(min(fabs(v) * inv, 448.0f), signbit(v))) * sc;
            out4[k] = bfloat(qv);
          }
          *(device bfloat4*)(dst + j) = out4;
        }
      }
    }
    if (pass + 1u < PASSES) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xnax_up(
    device const bfloat* X [[buffer(0)]], device const XnaxExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device const uint* pairs [[buffer(3)]],
    device const float* rweights [[buffer(4)]], device bfloat* act [[buffer(5)]],
    constant XnaxArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1u + tg.y];
  const uint e = tile.x, first = tile.y, nr = tile.z;
  const uint n0 = tg.x * XNAX_BN;
  if (n0 >= a.N) return;
  const XnaxExpertPtrs w = table[e];

  // Exactly 16,384 B TGSM -> 2 threadgroups/core on M5.
  threadgroup bfloat tg_mem[256u * 32u];
  if (nr <= 32u) xnax_up_body<32>(X, w, pairs, rweights, n0, first, nr, tg_mem, act, a, tid);
  else if (nr <= 64u) xnax_up_body<64>(X, w, pairs, rweights, n0, first, nr, tg_mem, act, a, tid);
  else xnax_up_body<128>(X, w, pairs, rweights, n0, first, nr, tg_mem, act, a, tid);
}

// Run one MT-row MXFP4 down projection reading contiguous act directly from device memory (ZERO sm_x!),
template <int MT>
inline void xnax_down_body(device const bfloat* act, XnaxExpertPtrs w, uint n0, uint first, uint nr,
                           threadgroup bfloat (&sm_w)[2][64 * 64], device bfloat* out, constant XnaxArgs& a, uint tid) {
  using namespace mpp::tensor_ops;
  const uint G = a.K / 32u;
  const uint S = (G + 1u) / 2u;
  const uint rowb = a.K / 2u;

  // 256 threads = 64 cols x 4 half-groups (16 weights = uint2 per thread across BK=64).
  const uint col = tid >> 2u;
  const uint hg = tid & 3u;
  const uint wg = hg >> 1u;
  const uint half_off = (hg & 1u) * 8u;
  const bool wlive = n0 + col < a.N;
  const device uchar* wp = w.w2p + ulong(n0 + col) * rowb;
  const device uchar* ws = w.w2s + ulong(n0 + col) * G;
  const uint dst_off = col * 64u + hg * 16u;

  uint2 wnx = (wlive && wg < G) ? *(const device uint2*)(wp + wg * 16u + half_off) : uint2(0);
  uchar snx = (wlive && wg < G) ? ws[wg] : 127u;
  if (wlive && wg < G) xnax_stage16(sm_w[0] + dst_off, wnx, snx);
  else xnax_zero16(sm_w[0] + dst_off);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_mul = matmul2d_descriptor(MT, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac =
      matmul2d_descriptor(MT, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<8>> op_mul;
  matmul2d<d_mac, execution_simdgroups<8>> op_mac;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tAct((device bfloat*)(act + ulong(first) * a.K),
                                                                  dextents<int32_t, 2>(int(a.K), int(nr)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW0(sm_w[0], dextents<int32_t, 2>(64, 64));
  auto acc = op_mac.template get_destination_cooperative_tensor<decltype(tAct), decltype(tW0), float>();

  for (uint s = 0u; s < S; ++s) {
    const uint cur = s & 1u, nxt = cur ^ 1u;
    const bool more = (s + 1u) < S;
    const uint gnext = (s + 1u) * 2u;
    if (more && wlive && gnext + wg < G) {
      wnx = *(const device uint2*)(wp + (gnext + wg) * 16u + half_off);
      snx = ws[gnext + wg];
    }
    auto tA = tAct.slice<64, dynamic_extent>(int(s * 64u), 0);
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW(sm_w[cur], dextents<int32_t, 2>(64, 64));
    if (s == 0u) op_mul.run(tA, tW, acc);
    else op_mac.run(tA, tW, acc);
    if (more) {
      if (wlive && gnext + wg < G) xnax_stage16(sm_w[nxt] + dst_off, wnx, snx);
      else xnax_zero16(sm_w[nxt] + dst_off);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (nr == uint(MT) && n0 + 64u <= a.N) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tOut(out + ulong(first) * a.N + n0,
                                                                    dextents<int32_t, 2>(int(a.N), MT));
    auto out_bf = op_mac.template get_destination_cooperative_tensor<decltype(tAct), decltype(tW0), bfloat>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) out_bf[i] = bfloat(acc[i]);
    out_bf.store(tOut);
  } else {
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i);
      const uint col_o = uint(idx[0]), row_o = uint(idx[1]);
      if (row_o < nr && n0 + col_o < a.N) out[ulong(first + row_o) * a.N + n0 + col_o] = bfloat(acc[i]);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xnax_down(
    device const bfloat* act [[buffer(0)]], device const XnaxExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant XnaxArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1u + tg.y];
  const uint e = tile.x, first = tile.y, nr = tile.z;
  const uint n0 = tg.x * XNAX_BN;
  if (n0 >= a.N) return;
  const XnaxExpertPtrs w = table[e];

  // Exactly 16,384 B TGSM -> 2 threadgroups/core on M5.
  threadgroup bfloat sm_w[2][64 * 64];
  if (nr <= 32u) xnax_down_body<32>(act, w, n0, first, nr, sm_w, out, a, tid);
  else if (nr <= 64u) xnax_down_body<64>(act, w, n0, first, nr, sm_w, out, a, tid);
  else xnax_down_body<128>(act, w, n0, first, nr, sm_w, out, a, tid);
}
#endif
