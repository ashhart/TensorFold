// Metal 4 NAX tile-major Q6 (group-64 symmetric) quantization and fused head+topk for DFlash2.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Qwen4DfQ6QuantArgs { uint n, k; };
struct Qwen4DfQ6HeadArgs { uint rows, n, k, chunks, top, pad0; };

// Fast vectorized BF16 -> FP16 activation conversion for NAX Q6 head inputs.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_df_bf16_to_f16(
    const device bfloat4* X [[buffer(0)]], device half4* Y [[buffer(1)]],
    constant uint& count4 [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  if (gid < count4) Y[gid] = half4(float4(X[gid]));
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 df_q6_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Quantize BF16 [N, K] into NAX tile-major Q6 (32x64 tiles: 32B/lane Wlo + 16B/lane Whi + 8 half4 Sc).
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_df_quant_q6_nax(
    const device bfloat* W [[buffer(0)]], device uint4* Wlo [[buffer(1)]], device uint4* Whi [[buffer(2)]],
    device half4* Sc [[buffer(3)]], constant Qwen4DfQ6QuantArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint kg = tg.x, nt = tg.y, k_groups = a.k >> 6, n0 = nt * 32u, k0 = kg * 64u;
  threadgroup float tg_inv[32];
  threadgroup half tg_sc[32];
  if (n0 + lane < a.n) {
    const device bfloat* wr = W + ulong(n0 + lane) * a.k + k0;
    float am = 0.0f;
    for (uint c = 0u; c < 64u; c += 4u) {
      const float4 v = fabs(float4(*(const device bfloat4*)(wr + c)));
      am = max(am, max(max(v.x, v.y), max(v.z, v.w)));
    }
    tg_sc[lane] = half(am > 0.0f ? (am / 31.0f) : 0.0f);
    tg_inv[lane] = am > 0.0f ? (31.0f / am) : 0.0f;
  } else {
    tg_sc[lane] = half(0.0h);
    tg_inv[lane] = 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const short2 home = df_q6_frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  if (lane < 8u) {
    Sc[(ulong(nt) * k_groups + kg) * 8u + lane] = half4(tg_sc[lane], tg_sc[lane + 8u], tg_sc[lane + 16u], tg_sc[lane + 24u]);
  }
  uint lo_w[8], hi_w[4];
  const uint cols[4] = { hy, hy + 8u, hy + 16u, hy + 24u };
  const float invs[4] = { tg_inv[cols[0]], tg_inv[cols[1]], tg_inv[cols[2]], tg_inv[cols[3]] };
  #pragma unroll
  for (uint st = 0u; st < 4u; ++st) {
    uint u0 = 0u, u1 = 0u, h = 0u;
    const uint kb = k0 + st * 16u + hx;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
      const uint row = n0 + cols[g];
      float4 v = (row < a.n) ? float4(*(const device bfloat4*)(W + ulong(row) * a.k + kb)) : float4(0.0f);
      v = clamp(rint(v * invs[g]), -31.0f, 31.0f) + 31.0f;
      const uint q0 = uint(v.x), q1 = uint(v.y), q2 = uint(v.z), q3 = uint(v.w);
      const uint lo4 = (q0 & 15u) | ((q1 & 15u) << 4) | ((q2 & 15u) << 8) | ((q3 & 15u) << 12);
      const uint hi2 = ((q0 >> 4) & 3u) | (((q1 >> 4) & 3u) << 2) | (((q2 >> 4) & 3u) << 4) | (((q3 >> 4) & 3u) << 6);
      if (g == 0u) u0 |= lo4; else if (g == 1u) u0 |= (lo4 << 16); else if (g == 2u) u1 |= lo4; else u1 |= (lo4 << 16);
      h |= (hi2 << (g * 8u));
    }
    lo_w[st * 2u] = u0; lo_w[st * 2u + 1u] = u1; hi_w[st] = h;
  }
  const ulong tb = ulong(nt) * k_groups + kg;
  Wlo[tb * 64u + lane] = uint4(lo_w[0], lo_w[1], lo_w[2], lo_w[3]);
  Wlo[tb * 64u + 32u + lane] = uint4(lo_w[4], lo_w[5], lo_w[6], lo_w[7]);
  Whi[tb * 32u + lane] = uint4(hi_w[0], hi_w[1], hi_w[2], hi_w[3]);
}

template <typename R>
inline void df_q6_unpack_step(uint u0, uint u1, uint h, half4 s4, half4 b4, thread R& right) {
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) { right[e] = fma(half((u0 & 15u) | ((h & 3u) << 4)), s4.x, b4.x); u0 >>= 4; h >>= 2; }
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) { right[4 + e] = fma(half((u0 & 15u) | ((h & 3u) << 4)), s4.y, b4.y); u0 >>= 4; h >>= 2; }
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) { right[8 + e] = fma(half((u1 & 15u) | ((h & 3u) << 4)), s4.z, b4.z); u1 >>= 4; h >>= 2; }
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) { right[12 + e] = fma(half((u1 & 15u) | ((h & 3u) << 4)), s4.w, b4.w); u1 >>= 4; h >>= 2; }
}

// Fused NAX Q6 draft lm_head + per-TG top-16: 128t (4 SGs/TG), 3.6 KB TG SRAM, scalar cur_min/cur_pos.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_df_q6_nax_head_topk(
    const device half* Xh [[buffer(0)]], const device uint4* Wlo [[buffer(1)]],
    const device uint4* Whi [[buffer(2)]], const device half4* Sc [[buffer(3)]],
    device float* VOUT [[buffer(4)]], device uint* IOUT [[buffer(5)]],
    constant Qwen4DfQ6HeadArgs& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  if (tg >= a.chunks || a.rows == 0u) return;
  threadgroup float sv[4][7][16];
  threadgroup uint si[4][7][16];
  if (lane < 16u) {
    #pragma unroll
    for (uint r = 0u; r < 7u; ++r) { sv[sg][r][lane] = -INFINITY; si[sg][r][lane] = 0xffffffffu; }
  }
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  const short2 home = df_q6_frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint hy_base = ((hy & 4u) << 2) | ((hy & 3u) << 1);
  const bool live = hy < a.rows;
  const uint n_tiles = (a.n + 31u) >> 5, k_groups = a.k >> 6;
  const uint chunk_t = (n_tiles + a.chunks - 1u) / a.chunks;
  const uint t_beg = tg * chunk_t, t_end = min(t_beg + chunk_t, n_tiles);
  left[4] = half(0); left[5] = half(0); left[6] = half(0); left[7] = half(0);
  float cur_min = -INFINITY;
  uint cur_pos = 0u;
  const device half* xp = Xh + ulong(live ? hy : 0u) * a.k + hx;
  for (uint nt = t_beg + sg; nt < t_end; nt += 4u) {
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    const device uint4* wlo = Wlo + ulong(nt) * k_groups * 64u + lane;
    const device uint4* whi = Whi + ulong(nt) * k_groups * 32u + lane;
    const device half4* sp = Sc + ulong(nt) * k_groups * 8u + hy;
    for (uint kg = 0u; kg < k_groups; ++kg) {
      const uint4 lo0 = wlo[kg * 64u], lo1 = wlo[kg * 64u + 32u], hi = whi[kg * 32u];
      const half4 s4 = sp[kg * 8u], b4 = half4(-31.0h) * s4;
      uint los[4][2] = { { lo0.x, lo0.y }, { lo0.z, lo0.w }, { lo1.x, lo1.y }, { lo1.z, lo1.w } };
      uint his[4] = { hi.x, hi.y, hi.z, hi.w };
      #pragma clang loop unroll(full)
      for (uint st = 0u; st < 4u; ++st) {
        const half4 lx = live ? *(const device half4*)(xp + kg * 64u + st * 16u) : half4(0);
        left[0] = lx[0]; left[1] = lx[1]; left[2] = lx[2]; left[3] = lx[3];
        df_q6_unpack_step(los[st][0], los[st][1], his[st], s4, b4, right);
        op.run(left, right, acc);
      }
    }
    const float lmx = live ? max(max(max(acc[0], acc[1]), max(acc[2], acc[3])), max(max(acc[8], acc[9]), max(acc[10], acc[11]))) : -INFINITY;
    if (simd_any(live && lmx > cur_min)) {
      #pragma unroll
      for (uint pass = 0u; pass < 4u; ++pass) {
        if (live && (hx == pass * 4u) && lmx > cur_min) {
          const uint base_c = nt * 32u + hx;
          for (short e = 0; e < 4; ++e) {
            const uint j = base_c + uint(e);
            if (j < a.n && acc[e] > cur_min) {
              sv[sg][hy][cur_pos] = acc[e]; si[sg][hy][cur_pos] = j;
              float mn = sv[sg][hy][0]; uint mp = 0u;
              for (uint m = 1u; m < 16u; ++m) if (sv[sg][hy][m] < mn) { mn = sv[sg][hy][m]; mp = m; }
              cur_min = mn; cur_pos = mp;
            }
            const uint j2 = base_c + 16u + uint(e);
            if (j2 < a.n && acc[8 + e] > cur_min) {
              sv[sg][hy][cur_pos] = acc[8 + e]; si[sg][hy][cur_pos] = j2;
              float mn = sv[sg][hy][0]; uint mp = 0u;
              for (uint m = 1u; m < 16u; ++m) if (sv[sg][hy][m] < mn) { mn = sv[sg][hy][m]; mp = m; }
              cur_min = mn; cur_pos = mp;
            }
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const ushort src = ushort(hy_base | ((pass & 2u) << 2) | (pass & 1u));
        cur_min = simd_shuffle(cur_min, src);
        cur_pos = simd_shuffle(cur_pos, src);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < a.rows; r += 4u) {
    float lv0 = sv[lane >> 4][r][lane & 15u], lv1 = sv[2u + (lane >> 4)][r][lane & 15u];
    uint li0 = si[lane >> 4][r][lane & 15u], li1 = si[2u + (lane >> 4)][r][lane & 15u];
    const size_t out_base = ((size_t)r * a.chunks + tg) * a.top;
    for (uint m = 0u; m < a.top; ++m) {
      const bool p1 = lv1 > lv0 || (lv1 == lv0 && li1 < li0);
      const float bv = p1 ? lv1 : lv0;
      const uint bi = p1 ? li1 : li0;
      const float gm = simd_max(bv);
      const uint gi = simd_min(bv == gm ? bi : 0xffffffffu);
      if (bi == gi) { if (p1) lv1 = -INFINITY; else lv0 = -INFINITY; }
      if (lane == 0u) { VOUT[out_base + m] = gm; IOUT[out_base + m] = gi; }
    }
  }
}
#endif
