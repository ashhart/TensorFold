// Mini routed experts on prompt chunks (included by modelopt.cu after body): staged inputs, branch-free decode.
#pragma once

namespace ink2o {

// A block's 4 warps share one item: its rows' inputs staged once a step; fragments, mma order, epilogue are body's.
constexpr int kXStages = 3;   // input steps in flight; kXStages - 1 <= a weight tile's steps
constexpr int kWRow = 80;     // a staged code row: 64 bytes + 16, distinct banks for the 8 rows a read touches

// Byte offset of input chunk c (16 bytes) of staged row lr: rows 2 and 3 of every 4 swap chunk pairs.
__device__ __forceinline__ int xslot(int lr, int c) { return lr * 64 + ((c ^ (((lr >> 1) & 1) << 1)) << 4); }

// Eight input bytes to shared memory, zeros when !read: rows not 16-byte aligned stage in two halves.
__device__ __forceinline__ void cp8z(void* dst, const void* src, bool read) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(tf_common::smem(dst)), "l"(src),
               "r"(read ? 8 : 0));
}

__device__ __forceinline__ void tile_codes(const Weight& w, long long e, int cb, int g0, int steps, int lane,
                                           uint8_t* dst) {
  const int bytes = steps * (w.format ? 32 : 16);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int q = lane + 32 * i, lr = q >> 2, chunk = q & 3;
    if (chunk * 16 >= bytes) continue;
    const long long row = w.row0 + w.row_step * (cb * COLS + lr);
    const long long z = (e * w.N + row) * w.K + 32LL * g0;
    tf_common::cp16(dst + lr * kWRow + chunk * 16, w.codes + (w.format ? z : z / 2) + chunk * 16);
  }
}

__device__ __forceinline__ uint2 tile_scales(const Weight& w, long long e, int cb, int g0, int steps, int lane) {
  const long long row = w.row0 + w.row_step * (cb * COLS + lane);
  const long long z = (e * w.N + row) * w.K + 32LL * g0;
  const int n = w.format ? steps : 2 * steps;
  const uint8_t* src = w.scales + z / w.G;
  if (((reinterpret_cast<uintptr_t>(src) | n) & 3) == 0)
  {
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
    return make_uint2(__ldg(s4), n > 4 ? __ldg(s4 + 1) : 0u);
  }
  return make_uint2(scale_word(src, n), n > 4 ? scale_word(src + 4, n - 4) : 0u);
}

__device__ __forceinline__ Raw staged_prompt(const Weight& w, const uint8_t* codes, const uint8_t* scales, int gg,
                                             int lane, int j) {
  const int lr = 8 * j + (lane >> 2), t = lane & 3;
  const uint8_t* c = codes + lr * kWRow;
  Raw r;
  if (w.format) {
    r.lo = *reinterpret_cast<const uint32_t*>(c + gg * 32 + 4 * t);
    r.hi = *reinterpret_cast<const uint32_t*>(c + gg * 32 + 4 * t + 16);
    r.sc = scales[lr * 8 + gg] * 0x101u;
  } else {
    r.lo = *reinterpret_cast<const uint16_t*>(c + gg * 16 + 2 * t);
    r.hi = *reinterpret_cast<const uint16_t*>(c + gg * 16 + 2 * t + 8);
    r.sc = scales[lr * 8 + 2 * gg] | (uint32_t)scales[lr * 8 + 2 * gg + 1] << 8;
  }
  return r;
}

// e2m1, e4m3 and decode without branches: the same values, for the prompt loop where branches cost most issue slots.
__device__ __forceinline__ float e2m1_p(uint32_t n) {
  const uint32_t e = (n >> 1) & 3, m = n & 1;
  const uint32_t v = e ? ((e + 126) << 23 | m << 22) : (m ? 0x3f000000u : 0u);
  return __uint_as_float((n & 8) << 28 | v);
}

__device__ __forceinline__ float e4m3_p(uint32_t n) {
  const uint32_t mag = n & 127;
  const uint32_t sub = __float_as_uint(__fmul_rn((float)(n & 7), 0.001953125f));
  uint32_t v = (mag >> 3) ? (mag << 20) + 0x3c000000u : sub;
  v = mag == 127 ? 0x7fc00000u : v;
  return __uint_as_float((n & 128) << 24 | v);
}

__device__ __forceinline__ uint4 decode_p(const Weight& w, const Raw& r, float outer) {
  float v[8];
  if (w.format) {
    const float s0 = e8m0(r.sc & 255), s1 = e8m0(r.sc >> 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __fmul_rn(e4m3_p((r.lo >> (8 * i)) & 255), s0);
      v[4 + i] = __fmul_rn(e4m3_p((r.hi >> (8 * i)) & 255), s1);
    }
  } else {
    const float s0 = e4m3_p(r.sc & 255), s1 = e4m3_p(r.sc >> 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __fmul_rn(__fmul_rn(e2m1_p((r.lo >> (4 * i)) & 15), s0), outer);
      v[4 + i] = __fmul_rn(__fmul_rn(e2m1_p((r.hi >> (4 * i)) & 15), s1), outer);
    }
  }
  uint4 o;
  o.x = pair(v[0], v[1]);
  o.y = pair(v[2], v[3]);
  o.z = pair(v[4], v[5]);
  o.w = pair(v[6], v[7]);
  return o;
}

__device__ __forceinline__ void body_prompt(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, Weight w,
                                            int KG, int NB, const int* __restrict__ items,
                                            const int* __restrict__ item_count, const int* __restrict__ members,
                                            void* __restrict__ out, int N, int skip) {
  constexpr int RT = 4;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gq = lane >> 2, t = lane & 3;
  const int nb4 = (NB + 3) / 4, units = __ldg(item_count) * nb4;
  const int tw = w.format ? 2 : 4;  // steps a weight tile
  const bool a16 = ((reinterpret_cast<uintptr_t>(X) | (uintptr_t)x_stride * 2) & 15) == 0;
  __shared__ __align__(16) uint8_t xs[kXStages][16 * RT * 64];
  __shared__ __align__(16) uint8_t wc[4][2][32 * kWRow];
  __shared__ __align__(16) uint8_t wsc[4][2][32 * 8];
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / nb4, cb = 4 * (unit - it * nb4) + warp;
    const bool live = cb < NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const float outer = outer_of(w, e);
    for (int r0 = 0; r0 < cnt; r0 += 16 * RT) {
      const __nv_bfloat16* src[2];
      bool rd[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = r0 + ((tid + 128 * i) >> 2);
        rd[i] = idx < cnt;
        const int pr = rd[i] ? __ldg(members + first + idx) : 0;
        src[i] = rd[i] ? X + (size_t)(slots ? pr / slots : pr) * x_stride + 8 * (tid & 3) : X;
      }
      auto stage = [&](int g) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int lr = (tid + 128 * i) >> 2;
          uint8_t* d = &xs[g % kXStages][xslot(lr, tid & 3)];
          const __nv_bfloat16* p = src[i] + (rd[i] ? 32 * g : 0);
          if (a16) {
            tf_common::cp16z(d, p, rd[i]);
          } else {
            cp8z(d, p, rd[i]);
            cp8z(d + 8, p + (rd[i] ? 4 : 0), rd[i]);
          }
        }
      };
      bool v[RT][2];
      int pr[RT][2];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + 16 * r + gq + 8 * h;
          v[r][h] = i < cnt;
          pr[r][h] = v[r][h] ? __ldg(members + first + i) : 0;
        }
      float acc[1][RT][NTW][4];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[0][r][j][0] = acc[0][r][j][1] = acc[0][r][j][2] = acc[0][r][j][3] = 0.f;
      uint2 sc = live ? tile_scales(w, e, cb, 0, KG < tw ? KG : tw, lane) : make_uint2(0u, 0u);
      if (live) tile_codes(w, e, cb, 0, KG < tw ? KG : tw, lane, wc[warp][0]);
#pragma unroll
      for (int s = 0; s < kXStages - 1; ++s) {
        if (s < KG) stage(s);
        tf_common::cp_commit();
      }
      for (int g = 0; g < KG; ++g) {
        const int tile = g / tw, gg = g - tile * tw;
        tf_common::cp_wait<kXStages - 2>();
        __syncthreads();
        if (g + kXStages - 1 < KG) stage(g + kXStages - 1);
        if (live && gg == 0) {
          const int g1 = g + tw;
          if (g1 < KG) tile_codes(w, e, cb, g1, KG - g1 < tw ? KG - g1 : tw, lane, wc[warp][(tile + 1) & 1]);
          reinterpret_cast<uint2*>(wsc[warp][tile & 1])[lane] = sc;
          if (g1 < KG) sc = tile_scales(w, e, cb, g1, KG - g1 < tw ? KG - g1 : tw, lane);
          __syncwarp();
        }
        tf_common::cp_commit();
        if (!live) continue;
        const uint8_t* xb0 = xs[g % kXStages];
        uint4 ww[NTW];
#pragma unroll
        for (int j = 0; j < NTW; ++j)
          ww[j] = decode_p(w, staged_prompt(w, wc[warp][tile & 1], wsc[warp][tile & 1], gg, lane, j), outer);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          uint2 xa[2], xb[2];
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int c = (t >> 1) + 2 * q, o = 8 * (t & 1);
            xa[q] = *reinterpret_cast<const uint2*>(xb0 + xslot(16 * r + gq, c) + o);
            xb[q] = *reinterpret_cast<const uint2*>(xb0 + xslot(16 * r + gq + 8, c) + o);
          }
#pragma unroll
          for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
              mma(acc[0][r][j], xa[q].x, xb[q].x, xa[q].y, xb[q].y, q ? ww[j].z : ww[j].x, q ? ww[j].w : ww[j].y);
        }
      }
      tf_common::cp_wait<0>();
      __syncthreads();
      if (live)
#pragma unroll
        for (int r = 0; r < RT; ++r)
          epilogue<3, 1, RT>(acc, r, out, N, cb * COLS + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1], 0.f);
    }
  }
}

} // namespace ink2o
