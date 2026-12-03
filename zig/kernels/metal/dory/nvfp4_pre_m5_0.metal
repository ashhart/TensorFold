// Dory 1.0 2DSD-DFlash ModelOpt NVFP4 (g=16, E2M1 + E4M3 scale + F32 global) Metal 3 kernels.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#pragma METAL fp contract(off)

using namespace metal;

struct DoryFp4M3Args {
  uint rows, n, k, ldy;
  float global;
  uint sk;
};

struct DoryFp4M3PairArgs {
  uint rows, k, n0, n1, ldy0, ldy1;
  float g0, g1;
};

struct DoryFp4M3QkvArgs {
  uint rows, k, nq, nk, nv, ldyq, ldyk, ldyv;
  float gq, gk, gv;
  uint pad;
};

constant half k_dory_e2m1_h[16] = {
   0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
  -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

inline half4 dory_m3_e2m1_h4(uint p16) {
  return half4(k_dory_e2m1_h[p16 & 15u], k_dory_e2m1_h[(p16 >> 4u) & 15u],
               k_dory_e2m1_h[(p16 >> 8u) & 15u], k_dory_e2m1_h[(p16 >> 12u) & 15u]);
}

inline uint dory_fp4_hx(uint lane) { return ((lane & 8u) >> 1u) | ((lane & 1u) << 1u); }
inline uint dory_fp4_hy(uint lane) { return ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u); }

// Pure ALU unsigned E4M3 scale decode to FP16 (exact across all 0x00..0x7E: max 448.0, min subnormal 2^-9).
inline half dory_m3_e4m3_h(uchar raw) {
  const uint sc = uint(raw) & 0x7Fu;
  if (sc == 0x7Fu) return half(NAN);
  if (sc < 8u) return half(sc) * half(0.001953125h);
  return as_type<half>(ushort((sc + 64u) << 7u));
}

// Fast register-direct matvec for rows=1..4 (16 cols/TG, 8 lanes/col = 128 thr, 0 B TG mem, optional Split-K).
template <bool SK_MODE>
inline void dory_nvfp4_m3_u4_tile(
    const device bfloat* X,
    const device uint* W32,
    const device uchar* S,
    device bfloat* Y_bf16,
    device float* Y_sk,
    uint rows,
    uint n,
    uint K,
    uint ldy,
    float global,
    uint sk,
    uint w0,
    uint split_id,
    uint tid) {
  const uint col = w0 + (tid >> 3u);
  const uint kl = tid & 7u;
  if (col >= n) return;
  const uint kb = K >> 4u;
  const ulong rwb = ulong(col) * kb;
  const uint n_sk = SK_MODE ? max(sk, 1u) : 1u;
  const uint b_per = kb / n_sk;
  const uint b0 = SK_MODE ? (split_id * b_per) : 0u;
  const uint b1 = SK_MODE ? ((split_id + 1u == n_sk) ? kb : (b0 + b_per)) : kb;

  if (rows == 1u) {
    float acc = 0.0f;
    for (uint b = b0 + kl * 2u; b < b1; b += 16u) {
      const device uint* wp = W32 + (rwb + b) * 2u;
      const uint4 q = uint4(wp[0], wp[1], wp[2], wp[3]);
      const half s0 = dory_m3_e4m3_h(S[rwb + b]);
      const half s1 = dory_m3_e4m3_h(S[rwb + b + 1u]);
      const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(X + (b << 4u));
      acc += dot(float4(dory_m3_e2m1_h4(q.x) * s0), float4(xp[0]))
           + dot(float4(dory_m3_e2m1_h4(q.x >> 16u) * s0), float4(xp[1]))
           + dot(float4(dory_m3_e2m1_h4(q.y) * s0), float4(xp[2]))
           + dot(float4(dory_m3_e2m1_h4(q.y >> 16u) * s0), float4(xp[3]))
           + dot(float4(dory_m3_e2m1_h4(q.z) * s1), float4(xp[4]))
           + dot(float4(dory_m3_e2m1_h4(q.z >> 16u) * s1), float4(xp[5]))
           + dot(float4(dory_m3_e2m1_h4(q.w) * s1), float4(xp[6]))
           + dot(float4(dory_m3_e2m1_h4(q.w >> 16u) * s1), float4(xp[7]));
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    if (kl == 0u) {
      if (SK_MODE) Y_sk[ulong(split_id) * ldy + col] = acc;
      else Y_bf16[col] = bfloat(acc * global);
    }
    return;
  }

  const uint r1 = min(1u, rows - 1u);
  const uint r2 = min(2u, rows - 1u);
  const uint r3 = min(3u, rows - 1u);
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint b = b0 + kl * 2u; b < b1; b += 16u) {
    const device uint* wp = W32 + (rwb + b) * 2u;
    const uint4 q = uint4(wp[0], wp[1], wp[2], wp[3]);
    const uint k0 = b << 4u;
    {
      const half s0 = dory_m3_e4m3_h(S[rwb + b]);
      const float4 w0f = float4(dory_m3_e2m1_h4(q.x) * s0);
      const float4 w1f = float4(dory_m3_e2m1_h4(q.x >> 16u) * s0);
      const float4 w2f = float4(dory_m3_e2m1_h4(q.y) * s0);
      const float4 w3f = float4(dory_m3_e2m1_h4(q.y >> 16u) * s0);
      const device bfloat4* x0 = reinterpret_cast<const device bfloat4*>(X + k0);
      acc0 += dot(w0f, float4(x0[0])) + dot(w1f, float4(x0[1])) + dot(w2f, float4(x0[2])) + dot(w3f, float4(x0[3]));
      const device bfloat4* x1 = reinterpret_cast<const device bfloat4*>(X + ulong(r1) * K + k0);
      acc1 += dot(w0f, float4(x1[0])) + dot(w1f, float4(x1[1])) + dot(w2f, float4(x1[2])) + dot(w3f, float4(x1[3]));
      if (rows > 2u) {
        const device bfloat4* x2 = reinterpret_cast<const device bfloat4*>(X + ulong(r2) * K + k0);
        acc2 += dot(w0f, float4(x2[0])) + dot(w1f, float4(x2[1])) + dot(w2f, float4(x2[2])) + dot(w3f, float4(x2[3]));
        const device bfloat4* x3 = reinterpret_cast<const device bfloat4*>(X + ulong(r3) * K + k0);
        acc3 += dot(w0f, float4(x3[0])) + dot(w1f, float4(x3[1])) + dot(w2f, float4(x3[2])) + dot(w3f, float4(x3[3]));
      }
    }
    {
      const half s1 = dory_m3_e4m3_h(S[rwb + b + 1u]);
      const float4 w4f = float4(dory_m3_e2m1_h4(q.z) * s1);
      const float4 w5f = float4(dory_m3_e2m1_h4(q.z >> 16u) * s1);
      const float4 w6f = float4(dory_m3_e2m1_h4(q.w) * s1);
      const float4 w7f = float4(dory_m3_e2m1_h4(q.w >> 16u) * s1);
      const device bfloat4* x0 = reinterpret_cast<const device bfloat4*>(X + k0 + 16u);
      acc0 += dot(w4f, float4(x0[0])) + dot(w5f, float4(x0[1])) + dot(w6f, float4(x0[2])) + dot(w7f, float4(x0[3]));
      const device bfloat4* x1 = reinterpret_cast<const device bfloat4*>(X + ulong(r1) * K + k0 + 16u);
      acc1 += dot(w4f, float4(x1[0])) + dot(w5f, float4(x1[1])) + dot(w6f, float4(x1[2])) + dot(w7f, float4(x1[3]));
      if (rows > 2u) {
        const device bfloat4* x2 = reinterpret_cast<const device bfloat4*>(X + ulong(r2) * K + k0 + 16u);
        acc2 += dot(w4f, float4(x2[0])) + dot(w5f, float4(x2[1])) + dot(w6f, float4(x2[2])) + dot(w7f, float4(x2[3]));
        const device bfloat4* x3 = reinterpret_cast<const device bfloat4*>(X + ulong(r3) * K + k0 + 16u);
        acc3 += dot(w4f, float4(x3[0])) + dot(w5f, float4(x3[1])) + dot(w6f, float4(x3[2])) + dot(w7f, float4(x3[3]));
      }
    }
  }
  acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 2); acc0 += simd_shuffle_xor(acc0, 4);
  acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 2); acc1 += simd_shuffle_xor(acc1, 4);
  if (rows > 2u) {
    acc2 += simd_shuffle_xor(acc2, 1); acc2 += simd_shuffle_xor(acc2, 2); acc2 += simd_shuffle_xor(acc2, 4);
    acc3 += simd_shuffle_xor(acc3, 1); acc3 += simd_shuffle_xor(acc3, 2); acc3 += simd_shuffle_xor(acc3, 4);
  }
  if (kl == 0u) {
    if (SK_MODE) {
      const ulong base = ulong(split_id) * rows;
      Y_sk[(base + 0u) * ldy + col] = acc0;
      if (rows > 1u) Y_sk[(base + 1u) * ldy + col] = acc1;
      if (rows > 2u) Y_sk[(base + 2u) * ldy + col] = acc2;
      if (rows > 3u) Y_sk[(base + 3u) * ldy + col] = acc3;
    } else {
      Y_bf16[col] = bfloat(acc0 * global);
      if (rows > 1u) Y_bf16[ulong(ldy) + col] = bfloat(acc1 * global);
      if (rows > 2u) Y_bf16[2ul * ldy + col] = bfloat(acc2 * global);
      if (rows > 3u) Y_bf16[3ul * ldy + col] = bfloat(acc3 * global);
    }
  }
}

// Coalesced HalfX + WS=36 tile for rows=5..16 (16 cols/TG, 4-SG K-split, ZERO TG barrier in K-loop).
template <uint MAX_M, bool SK_MODE>
inline void dory_nvfp4_m3_halfx(
    const device bfloat* X,
    const device uint* W32,
    const device uchar* S,
    device bfloat* Y_bf16,
    device float* Y_sk,
    uint rows,
    uint n,
    uint K,
    uint ldy,
    float global,
    uint sk,
    uint w0,
    uint r_base,
    uint split_id,
    uint sg,
    uint lane,
    threadgroup half* xs_all,
    threadgroup half* ws_all) {
  constexpr uint WS = 36u;
  if (w0 >= n || r_base >= rows) return;
  const uint kb = K >> 4u;
  const uint n_sk = SK_MODE ? max(sk, 1u) : 1u;
  threadgroup half* xs = xs_all + sg * (8u * 32u);
  threadgroup half* ws = ws_all + sg * (16u * WS);
  const uint ro = lane >> 1u;
  const uint kg = lane & 1u;
  const uint xr = lane >> 2u;
  const uint xc = (lane & 3u) << 3u;
  const bool live_w = (w0 + ro) < n;
  const ulong rwb = ulong(w0 + ro) * kb;

  simdgroup_matrix<float, 8, 8> acc00(0.0f), acc01(0.0f);
  simdgroup_matrix<float, 8, 8> acc10(0.0f), acc11(0.0f);

  for (uint k0 = (SK_MODE ? (split_id * 4u + sg) : sg) * 32u; k0 < K; k0 += n_sk * 128u) {
    threadgroup half4* wd = reinterpret_cast<threadgroup half4*>(ws + ro * WS + kg * 16u);
    if (live_w) {
      const ulong blk = rwb + (k0 >> 4u) + kg;
      const uint qx = W32[blk * 2u];
      const uint qy = W32[blk * 2u + 1u];
      const half sc = dory_m3_e4m3_h(S[blk]);
      wd[0] = dory_m3_e2m1_h4(qx) * sc;
      wd[1] = dory_m3_e2m1_h4(qx >> 16u) * sc;
      wd[2] = dory_m3_e2m1_h4(qy) * sc;
      wd[3] = dory_m3_e2m1_h4(qy >> 16u) * sc;
    } else {
      wd[0] = 0.0h; wd[1] = 0.0h; wd[2] = 0.0h; wd[3] = 0.0h;
    }

    if (r_base + xr < rows) {
      const device bfloat* xp0 = X + ulong(r_base + xr) * K + k0 + xc;
      *reinterpret_cast<threadgroup half4*>(xs + xr * 32u + xc) = half4(float4(*reinterpret_cast<const device bfloat4*>(xp0)));
      *reinterpret_cast<threadgroup half4*>(xs + xr * 32u + xc + 4u) = half4(float4(*reinterpret_cast<const device bfloat4*>(xp0 + 4u)));
    } else {
      *reinterpret_cast<threadgroup half4*>(xs + xr * 32u + xc) = 0.0h;
      *reinterpret_cast<threadgroup half4*>(xs + xr * 32u + xc + 4u) = 0.0h;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < 4u; ++kk) {
      simdgroup_matrix<half, 8, 8> a0, b0, b1;
      simdgroup_load(a0, xs + kk * 8u, 32);
      simdgroup_load(b0, ws + kk * 8u, WS, ulong2(0, 0), true);
      simdgroup_load(b1, ws + 8u * WS + kk * 8u, WS, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
    }

    if (MAX_M >= 16u) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (r_base + 8u + xr < rows) {
        const device bfloat* xp1 = X + ulong(r_base + 8u + xr) * K + k0 + xc;
        *reinterpret_cast<threadgroup half4*>(xs + xr * 32u + xc) = half4(float4(*reinterpret_cast<const device bfloat4*>(xp1)));
        *reinterpret_cast<threadgroup half4*>(xs + xr * 32u + xc + 4u) = half4(float4(*reinterpret_cast<const device bfloat4*>(xp1 + 4u)));
      } else {
        *reinterpret_cast<threadgroup half4*>(xs + xr * 32u + xc) = 0.0h;
        *reinterpret_cast<threadgroup half4*>(xs + xr * 32u + xc + 4u) = 0.0h;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (uint kk = 0u; kk < 4u; ++kk) {
        simdgroup_matrix<half, 8, 8> a1, b0, b1;
        simdgroup_load(a1, xs + kk * 8u, 32);
        simdgroup_load(b0, ws + kk * 8u, WS, ulong2(0, 0), true);
        simdgroup_load(b1, ws + 8u * WS + kk * 8u, WS, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint hx = dory_fp4_hx(lane);
  const uint hy = dory_fp4_hy(lane);
  const uint c = lane & 15u;
  const bool col_ok = (w0 + c) < n;
  const ulong sk_base = SK_MODE ? (ulong(split_id) * rows) : 0ul;
  threadgroup float* part = reinterpret_cast<threadgroup float*>(ws_all); // 4608 B >= 4*16*16*4 (4096 B)
  threadgroup_barrier(mem_flags::mem_threadgroup);
  part[sg * 256u + hy * 16u + hx] = acc00.thread_elements()[0];
  part[sg * 256u + hy * 16u + hx + 1u] = acc00.thread_elements()[1];
  part[sg * 256u + hy * 16u + 8u + hx] = acc01.thread_elements()[0];
  part[sg * 256u + hy * 16u + 9u + hx] = acc01.thread_elements()[1];
  if (MAX_M >= 16u) {
    part[sg * 256u + (8u + hy) * 16u + hx] = acc10.thread_elements()[0];
    part[sg * 256u + (8u + hy) * 16u + hx + 1u] = acc10.thread_elements()[1];
    part[sg * 256u + (8u + hy) * 16u + 8u + hx] = acc11.thread_elements()[0];
    part[sg * 256u + (8u + hy) * 16u + 9u + hx] = acc11.thread_elements()[1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (col_ok) {
    if (MAX_M == 8u) {
      const uint r = sg * 2u + (lane >> 4u);
      if (r_base + r < rows) {
        const uint off = r * 16u + c;
        const float v = ((part[off] + part[256u + off]) + part[512u + off]) + part[768u + off];
        if (SK_MODE) Y_sk[(sk_base + r_base + r) * ldy + w0 + c] = v;
        else Y_bf16[ulong(r_base + r) * ldy + w0 + c] = bfloat(v * global);
      }
    } else {
      const uint r0 = sg * 4u + (lane >> 4u);
      for (uint dr = 0u; dr < 4u; dr += 2u) {
        const uint r = r0 + dr;
        if (r_base + r < rows) {
          const uint off = r * 16u + c;
          const float v = ((part[off] + part[256u + off]) + part[512u + off]) + part[768u + off];
          if (SK_MODE) Y_sk[(sk_base + r_base + r) * ldy + w0 + c] = v;
          else Y_bf16[ulong(r_base + r) * ldy + w0 + c] = bfloat(v * global);
        }
      }
    }
  }
}

// Coalesced Shared-X 64-col 16-row tile for rows=9..16 (n=1 2DSD draft block, 64 cols/TG, optional Split-K).
template <bool SK_MODE>
inline void dory_nvfp4_m3_shx64_m16(
    const device bfloat* X,
    const device uint* W32,
    const device uchar* S,
    device bfloat* Y_bf16,
    device float* Y_sk,
    uint rows,
    uint n,
    uint K,
    uint ldy,
    float global,
    uint sk,
    uint w0_tg,
    uint split_id,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half* xs,
    threadgroup half* ws_all) {
  constexpr uint XS = 32u, WS = 36u;
  if (w0_tg >= n) return;
  const uint w0 = w0_tg + sg * 16u;
  const uint kb = K >> 4u;
  const uint n_sk = SK_MODE ? max(sk, 1u) : 1u;
  threadgroup half* ws = ws_all + sg * (16u * WS);
  const uint ro = lane >> 1u;
  const uint kg = lane & 1u;
  const bool live_w = (w0 + ro) < n;
  const ulong rwb = ulong(w0 + ro) * kb;
  const uint xr = tid >> 3u;        // 0..15
  const uint xc = (tid & 7u) << 2u; // 0,4,...,28
  const bool x_ok = xr < rows;

  simdgroup_matrix<float, 8, 8> acc00(0.0f), acc01(0.0f);
  simdgroup_matrix<float, 8, 8> acc10(0.0f), acc11(0.0f);

  for (uint k0 = SK_MODE ? (split_id * 32u) : 0u; k0 < K; k0 += n_sk * 32u) {
    *reinterpret_cast<threadgroup half4*>(xs + xr * XS + xc) =
        x_ok ? half4(float4(*reinterpret_cast<const device bfloat4*>(X + ulong(xr) * K + k0 + xc))) : half4(0.0h);

    threadgroup half4* wd = reinterpret_cast<threadgroup half4*>(ws + ro * WS + kg * 16u);
    if (live_w) {
      const ulong blk = rwb + (k0 >> 4u) + kg;
      const uint qx = W32[blk * 2u];
      const uint qy = W32[blk * 2u + 1u];
      const half sc = dory_m3_e4m3_h(S[blk]);
      wd[0] = dory_m3_e2m1_h4(qx) * sc;
      wd[1] = dory_m3_e2m1_h4(qx >> 16u) * sc;
      wd[2] = dory_m3_e2m1_h4(qy) * sc;
      wd[3] = dory_m3_e2m1_h4(qy >> 16u) * sc;
    } else {
      wd[0] = 0.0h; wd[1] = 0.0h; wd[2] = 0.0h; wd[3] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < 4u; ++kk) {
      simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
      simdgroup_load(b0, ws + kk * 8u, WS, ulong2(0, 0), true);
      simdgroup_load(b1, ws + 8u * WS + kk * 8u, WS, ulong2(0, 0), true);
      simdgroup_load(a0, xs + kk * 8u, XS);
      simdgroup_load(a1, xs + 8u * XS + kk * 8u, XS);
      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
      simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
      simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint hx = dory_fp4_hx(lane);
  const uint hy = dory_fp4_hy(lane);
  const ulong sk_base = SK_MODE ? (ulong(split_id) * rows) : 0ul;
  auto store8 = [&](simdgroup_matrix<float, 8, 8> c0, simdgroup_matrix<float, 8, 8> c1, uint roff) {
    if (roff + hy < rows) {
      if (w0 + hx + 1u < n) {
        const ulong dst = (sk_base + roff + hy) * ldy + w0 + hx;
        if (SK_MODE) {
          Y_sk[dst] = c0.thread_elements()[0];
          Y_sk[dst + 1u] = c0.thread_elements()[1];
        } else {
          Y_bf16[dst] = bfloat(c0.thread_elements()[0] * global);
          Y_bf16[dst + 1u] = bfloat(c0.thread_elements()[1] * global);
        }
      }
      if (w0 + 9u + hx < n) {
        const ulong dst = (sk_base + roff + hy) * ldy + w0 + 8u + hx;
        if (SK_MODE) {
          Y_sk[dst] = c1.thread_elements()[0];
          Y_sk[dst + 1u] = c1.thread_elements()[1];
        } else {
          Y_bf16[dst] = bfloat(c1.thread_elements()[0] * global);
          Y_bf16[dst + 1u] = bfloat(c1.thread_elements()[1] * global);
        }
      }
    }
  };
  store8(acc00, acc01, 0u);
  store8(acc10, acc11, 8u);
}

// Coalesced Shared-X 64-col 32-row prefill/absorb tile (64 cols/TG, 32 rows/TG, optional Split-K).
template <bool SK_MODE>
inline void dory_nvfp4_m3_shx64_pf32(
    const device bfloat* X,
    const device uint* W32,
    const device uchar* S,
    device bfloat* Y_bf16,
    device float* Y_sk,
    uint rows,
    uint n,
    uint K,
    uint ldy,
    float global,
    uint sk,
    uint w0_tg,
    uint r_base,
    uint split_id,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half* xs,
    threadgroup half* ws_all) {
  constexpr uint XS = 32u, WS = 36u;
  if (w0_tg >= n || r_base >= rows) return;
  const uint w0 = w0_tg + sg * 16u;
  const uint kb = K >> 4u;
  const uint n_sk = SK_MODE ? max(sk, 1u) : 1u;
  threadgroup half* ws = ws_all + sg * (16u * WS);
  const uint ro = lane >> 1u;
  const uint kg = lane & 1u;
  const bool live_w = (w0 + ro) < n;
  const ulong rwb = ulong(w0 + ro) * kb;
  const uint xr = tid >> 3u;        // 0..15
  const uint xc = (tid & 7u) << 2u; // 0,4,...,28
  const bool x_ok0 = (r_base + xr) < rows;
  const bool x_ok1 = (r_base + 16u + xr) < rows;

  simdgroup_matrix<float, 8, 8> acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);
  simdgroup_matrix<float, 8, 8> acc20(0.0f), acc21(0.0f), acc30(0.0f), acc31(0.0f);

  for (uint k0 = SK_MODE ? (split_id * 32u) : 0u; k0 < K; k0 += n_sk * 32u) {
    *reinterpret_cast<threadgroup half4*>(xs + xr * XS + xc) =
        x_ok0 ? half4(float4(*reinterpret_cast<const device bfloat4*>(X + ulong(r_base + xr) * K + k0 + xc))) : half4(0.0h);
    *reinterpret_cast<threadgroup half4*>(xs + (16u + xr) * XS + xc) =
        x_ok1 ? half4(float4(*reinterpret_cast<const device bfloat4*>(X + ulong(r_base + 16u + xr) * K + k0 + xc))) : half4(0.0h);

    threadgroup half4* wd = reinterpret_cast<threadgroup half4*>(ws + ro * WS + kg * 16u);
    if (live_w) {
      const ulong blk = rwb + (k0 >> 4u) + kg;
      const uint qx = W32[blk * 2u];
      const uint qy = W32[blk * 2u + 1u];
      const half sc = dory_m3_e4m3_h(S[blk]);
      wd[0] = dory_m3_e2m1_h4(qx) * sc;
      wd[1] = dory_m3_e2m1_h4(qx >> 16u) * sc;
      wd[2] = dory_m3_e2m1_h4(qy) * sc;
      wd[3] = dory_m3_e2m1_h4(qy >> 16u) * sc;
    } else {
      wd[0] = 0.0h; wd[1] = 0.0h; wd[2] = 0.0h; wd[3] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < 4u; ++kk) {
      simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
      simdgroup_load(b0, ws + kk * 8u, WS, ulong2(0, 0), true);
      simdgroup_load(b1, ws + 8u * WS + kk * 8u, WS, ulong2(0, 0), true);
      simdgroup_load(a0, xs + kk * 8u, XS);
      simdgroup_load(a1, xs + 8u * XS + kk * 8u, XS);
      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
      simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
      simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
      simdgroup_load(a0, xs + 16u * XS + kk * 8u, XS);
      simdgroup_load(a1, xs + 24u * XS + kk * 8u, XS);
      simdgroup_multiply_accumulate(acc20, a0, b0, acc20);
      simdgroup_multiply_accumulate(acc21, a0, b1, acc21);
      simdgroup_multiply_accumulate(acc30, a1, b0, acc30);
      simdgroup_multiply_accumulate(acc31, a1, b1, acc31);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint hx = dory_fp4_hx(lane);
  const uint hy = dory_fp4_hy(lane);
  const ulong sk_base = SK_MODE ? (ulong(split_id) * rows) : 0ul;
  auto store8 = [&](simdgroup_matrix<float, 8, 8> c0, simdgroup_matrix<float, 8, 8> c1, uint roff) {
    if (roff + hy < rows) {
      if (w0 + hx + 1u < n) {
        const ulong dst = (sk_base + roff + hy) * ldy + w0 + hx;
        if (SK_MODE) {
          Y_sk[dst] = c0.thread_elements()[0];
          Y_sk[dst + 1u] = c0.thread_elements()[1];
        } else {
          Y_bf16[dst] = bfloat(c0.thread_elements()[0] * global);
          Y_bf16[dst + 1u] = bfloat(c0.thread_elements()[1] * global);
        }
      }
      if (w0 + 9u + hx < n) {
        const ulong dst = (sk_base + roff + hy) * ldy + w0 + 8u + hx;
        if (SK_MODE) {
          Y_sk[dst] = c1.thread_elements()[0];
          Y_sk[dst + 1u] = c1.thread_elements()[1];
        } else {
          Y_bf16[dst] = bfloat(c1.thread_elements()[0] * global);
          Y_bf16[dst + 1u] = bfloat(c1.thread_elements()[1] * global);
        }
      }
    }
  };
  store8(acc00, acc01, r_base);
  store8(acc10, acc11, r_base + 8u);
  store8(acc20, acc21, r_base + 16u);
  store8(acc30, acc31, r_base + 24u);
}

// Single-matrix entrypoints (fc, o, down, fallbacks).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4M3Args& a [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  dory_nvfp4_m3_u4_tile<false>(X, W, S, Y, nullptr, a.rows, a.n, a.k, a.ldy, a.global, 1u, 16u * tg.x, 0u, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_m8(
    const device bfloat* X [[buffer(0)]],
    const device uint* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4M3Args& a [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[4 * 8 * 32];
  alignas(8) threadgroup half ws[4 * 16 * 36];
  dory_nvfp4_m3_halfx<8u, false>(X, W, S, Y, nullptr, a.rows, a.n, a.k, a.ldy, a.global, 1u,
                                 16u * tg.x, 0u, 0u, sg, lane, xs, ws);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_m3_m16(
    const device bfloat* X [[buffer(0)]],
    const device uint* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4M3Args& a [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[16 * 32];
  alignas(8) threadgroup half ws[4 * 16 * 36];
  dory_nvfp4_m3_shx64_m16<false>(X, W, S, Y, nullptr, a.rows, a.n, a.k, a.ldy, a.global, 1u,
                                 64u * tg.x, 0u, tid, sg, lane, xs, ws);
}
