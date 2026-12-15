// Interleaved 8-group single-cache-line Q4_sym (144B), Q5_sym (176B), and Q4_asym (160B, scale+min) with bfloat4!
#include <metal_stdlib>
using namespace metal;

struct TfDsv41QWArgs {
  uint K, N, R, groups, tiles, blocks;
  long xs, ws, ss, ys;
  ulong h_off;
  long hs;
};

inline float4 tf_q4_f4(uint q16) {
  const uint4 u = uint4(
      (q16 & 0xFu) | 0x4B400000u,
      ((q16 >> 4u) & 0xFu) | 0x4B400000u,
      ((q16 >> 8u) & 0xFu) | 0x4B400000u,
      ((q16 >> 12u) & 0xFu) | 0x4B400000u);
  return as_type<float4>(u) - float4(12582920.0f);
}

inline float4 tf_q4a_f4(uint q16) {
  const uint4 u = uint4(
      (q16 & 0xFu) | 0x4B400000u,
      ((q16 >> 4u) & 0xFu) | 0x4B400000u,
      ((q16 >> 8u) & 0xFu) | 0x4B400000u,
      ((q16 >> 12u) & 0xFu) | 0x4B400000u);
  return as_type<float4>(u) - float4(12582912.0f);
}

inline float4 tf_q5_f4(uint q16, uint h4) {
  const uint4 u = uint4(
      ((q16 & 0xFu) | ((h4 & 1u) << 4u)) | 0x4B400000u,
      (((q16 >> 4u) & 0xFu) | ((h4 & 2u) << 3u)) | 0x4B400000u,
      (((q16 >> 8u) & 0xFu) | ((h4 & 4u) << 2u)) | 0x4B400000u,
      (((q16 >> 12u) & 0xFu) | ((h4 & 8u) << 1u)) | 0x4B400000u);
  return as_type<float4>(u) - float4(12582928.0f);
}

// MODE: 0 = Q4_sym (144B), 1 = Q5_sym (176B), 2 = Q4_asym (160B: 128B ql + 32B half2(scale, min))
template <uint RT, uint NB, uint CL, uint MODE, typename T>
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_dsv41_q_whole(
    const device uchar* X0 [[buffer(0)]],
    const device uchar* Q0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    device uchar*       Y0 [[buffer(3)]],
    constant TfDsv41QWArgs& a [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tile  [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
  (void)S0;
  constexpr uint BW = CL * NB;
  threadgroup float roots[32 * BW * RT];

  const device bfloat4* X4 = reinterpret_cast<const device bfloat4*>(X0 + long(tg.y) * a.xs);
  const device uchar* Wbase = Q0 + long(tg.y) * a.ws;
  device T*           Y  = reinterpret_cast<device T*>(Y0 + long(tg.y) * a.ys);

  const uint GL = 32u / CL;
  const uint c = lane / GL, gl = lane % GL;
  const uint g = tile * GL + gl;
  const uint blk = tg.x;
  const ulong row_bytes = a.h_off;
  constexpr ulong sb_bytes = (MODE == 1u) ? 176ul : ((MODE == 2u) ? 160ul : 144ul);

  float acc[NB][RT];
  for (uint nb = 0; nb < NB; ++nb)
    for (uint r = 0; r < RT; ++r) acc[nb][r] = 0.0f;

  const uint gs = min(g, a.groups - 1u);
  const uint sb = gs >> 3u;
  const uint gi = gs & 7u;
  uint4 ql[NB];
  uint  qh[NB];
  float sc[NB];
  float mn[NB];
  for (uint nb = 0; nb < NB; ++nb) {
    const uint n = blk * BW + c * NB + nb;
    const device uchar* sbp = Wbase + ulong(n) * row_bytes + ulong(sb) * sb_bytes;
    ql[nb] = reinterpret_cast<const device uint4*>(sbp)[gi];
    if (MODE == 1u) {
      qh[nb] = reinterpret_cast<const device uint*>(sbp + 128ul)[gi];
      sc[nb] = float(reinterpret_cast<const device half*>(sbp + 160ul)[gi]);
      mn[nb] = 0.0f;
    } else if (MODE == 2u) {
      const half2 sm = reinterpret_cast<const device half2*>(sbp + 128ul)[gi];
      sc[nb] = float(sm.x);
      mn[nb] = float(sm.y);
      qh[nb] = 0u;
    } else {
      sc[nb] = float(reinterpret_cast<const device half*>(sbp + 128ul)[gi]);
      mn[nb] = 0.0f;
      qh[nb] = 0u;
    }
  }

  if (g < a.groups) {
    const uint k4 = a.K >> 2u;
    float xsum[RT];
    if (MODE == 2u) {
      for (uint r = 0; r < RT; ++r) xsum[r] = 0.0f;
    }
    for (uint w = 0; w < 4u; ++w) {
      for (uint h = 0; h < 2u; ++h) {
        const uint qshift = h * 16u;
        const uint hshift = w * 8u + h * 4u;
        float4 wf[NB];
        for (uint nb = 0; nb < NB; ++nb) {
          if (MODE == 1u) wf[nb] = tf_q5_f4(ql[nb][w] >> qshift, qh[nb] >> hshift);
          else if (MODE == 2u) wf[nb] = tf_q4a_f4(ql[nb][w] >> qshift);
          else wf[nb] = tf_q4_f4(ql[nb][w] >> qshift);
        }
        const uint x_at = 8u * g + 2u * w + h;
        for (uint r = 0; r < RT; ++r) {
          const float4 x4 = float4(X4[ulong(min(r, a.R - 1u)) * k4 + x_at]);
          if (MODE == 2u) xsum[r] += (x4.x + x4.y) + (x4.z + x4.w);
          for (uint nb = 0; nb < NB; ++nb) {
            acc[nb][r] += dot(x4, wf[nb]);
          }
        }
      }
    }
    for (uint nb = 0; nb < NB; ++nb) {
      for (uint r = 0; r < RT; ++r) {
        if (MODE == 2u) acc[nb][r] = fma(acc[nb][r], sc[nb], mn[nb] * xsum[r]);
        else acc[nb][r] *= sc[nb];
      }
    }
  }

  for (uint nb = 0; nb < NB; ++nb) {
    for (uint r = 0; r < RT; ++r) {
      float v = acc[nb][r];
      for (uint m = 1; m < GL; m <<= 1) v += simd_shuffle_xor(v, m);
      if (gl == 0u) roots[(tile * BW + c * NB + nb) * RT + r] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint o = tile; o < BW * RT; o += nsg) {
    const uint col = o / RT, r = o % RT;
    if (r >= a.R) continue;
    float v = lane < a.tiles ? roots[(lane * BW + col) * RT + r] : 0.0f;
    for (uint m = 1; m < 32; m <<= 1) v += simd_shuffle_xor(v, m);
    if (lane == 0u) Y[ulong(r) * a.N + blk * BW + col] = T(v);
  }
}

#define TF_QW(PFX, MODE, KND, RT, NB, CL, T, TN)   template [[host_name("tf_dsv41_" PFX "_w" KND "_r" #RT "_" TN)]] [[kernel]] decltype(tf_dsv41_q_whole<RT, NB, CL, MODE, T>)       tf_dsv41_q_whole<RT, NB, CL, MODE, T>;

#define TF_QW_OUT(PFX, MODE, KND, RT, NB, CL)   TF_QW(PFX, MODE, KND, RT, NB, CL, float, "f32")   TF_QW(PFX, MODE, KND, RT, NB, CL, bfloat, "bf16")

#define TF_QW_ROWS(PFX, MODE, KND, NB, CL)   TF_QW_OUT(PFX, MODE, KND, 1, NB, CL)       TF_QW_OUT(PFX, MODE, KND, 2, NB, CL)       TF_QW_OUT(PFX, MODE, KND, 3, NB, CL)       TF_QW_OUT(PFX, MODE, KND, 4, NB, CL)       TF_QW_OUT(PFX, MODE, KND, 5, NB, CL)       TF_QW_OUT(PFX, MODE, KND, 6, NB, CL)       TF_QW_OUT(PFX, MODE, KND, 8, NB, CL)       TF_QW_OUT(PFX, MODE, KND, 16, NB, CL)

#define TF_QW_FAMILY(PFX, MODE)   TF_QW_ROWS(PFX, MODE, "a", 4, 1)   TF_QW_ROWS(PFX, MODE, "d", 1, 1)   TF_QW_ROWS(PFX, MODE, "e", 2, 1)   TF_QW_ROWS(PFX, MODE, "f", 1, 4)   TF_QW_ROWS(PFX, MODE, "g", 2, 2)   TF_QW_ROWS(PFX, MODE, "h", 4, 2)

TF_QW_FAMILY("q4", 0u)
TF_QW_FAMILY("q5", 1u)
TF_QW_FAMILY("q4a", 2u)

// Streaming half4 K-loops (V3, V6 with NB=4) and the qh_j2_8 direct-register-X MMA tile.
inline half4 tf_q4_h4(uint q16) {
  const ushort4 u = ushort4(
      ushort(q16 & 0xFu) | 0x5400u,
      ushort((q16 >> 4u) & 0xFu) | 0x5400u,
      ushort((q16 >> 8u) & 0xFu) | 0x5400u,
      ushort((q16 >> 12u) & 0xFu) | 0x5400u);
  return as_type<half4>(u) - half4(64.5h);
}

inline half4 tf_q4a_h4(uint q16) {
  const ushort4 u = ushort4(
      ushort(q16 & 0xFu) | 0x5400u,
      ushort((q16 >> 4u) & 0xFu) | 0x5400u,
      ushort((q16 >> 8u) & 0xFu) | 0x5400u,
      ushort((q16 >> 12u) & 0xFu) | 0x5400u);
  return as_type<half4>(u) - half4(64.0h);
}

inline half4 tf_q5_h4(uint q16, uint h4) {
  const ushort4 u = ushort4(
      ushort((q16 & 0xFu) | ((h4 & 1u) << 4u)) | 0x5800u,
      ushort(((q16 >> 4u) & 0xFu) | ((h4 & 2u) << 3u)) | 0x5800u,
      ushort(((q16 >> 8u) & 0xFu) | ((h4 & 4u) << 2u)) | 0x5800u,
      ushort(((q16 >> 12u) & 0xFu) | ((h4 & 8u) << 1u)) | 0x5800u);
  return as_type<half4>(u) - half4(130.0h);
}

// V3: Zero-TGSM Zero-Barrier K-looping streaming half4 (4 SGs/TG)
template <uint RT, uint NB, uint CL, uint MODE, typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_q_v3(
    const device uchar* X0 [[buffer(0)]],
    const device uchar* Q0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    device uchar*       Y0 [[buffer(3)]],
    constant TfDsv41QWArgs& a [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
  (void)S0;
  constexpr uint BW = CL * NB;
  constexpr ulong sb_bytes = (MODE == 1u) ? 176ul : ((MODE == 2u) ? 160ul : 144ul);
  const uint col_base = (tg.x * nsg + sg) * BW;
  if (col_base >= a.N) return;

  const device bfloat4* X4 = reinterpret_cast<const device bfloat4*>(X0 + long(tg.y) * a.xs);
  const device uchar* Wbase = Q0 + long(tg.y) * a.ws;
  device T* Y = reinterpret_cast<device T*>(Y0 + long(tg.y) * a.ys);

  const uint GL = 32u / CL;
  const uint c = lane / GL, gl = lane % GL;
  const uint k4 = a.K >> 2u;
  const ulong row_bytes = a.h_off;

  float acc[NB][RT];
  for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) acc[nb][r] = 0.0f;

  for (uint g = gl; g < a.groups; g += GL) {
    const uint sb = g >> 3u, gi = g & 7u;
    uint4 ql[NB]; uint qh[NB]; float sc[NB], mn[NB];
    for (uint nb = 0; nb < NB; ++nb) {
      const uint n = col_base + c * NB + nb;
      const device uchar* sbp = Wbase + ulong(min(n, a.N - 1u)) * row_bytes + ulong(sb) * sb_bytes;
      ql[nb] = reinterpret_cast<const device uint4*>(sbp)[gi];
      if (MODE == 1u) {
        qh[nb] = reinterpret_cast<const device uint*>(sbp + 128ul)[gi];
        sc[nb] = float(reinterpret_cast<const device half*>(sbp + 160ul)[gi]) * 8.0f;
        mn[nb] = 0.0f;
      } else if (MODE == 2u) {
        const half2 sm = reinterpret_cast<const device half2*>(sbp + 128ul)[gi];
        sc[nb] = float(sm.x) * 16.0f; mn[nb] = float(sm.y); qh[nb] = 0u;
      } else {
        sc[nb] = float(reinterpret_cast<const device half*>(sbp + 128ul)[gi]) * 16.0f;
        mn[nb] = 0.0f; qh[nb] = 0u;
      }
    }
    half4 hd[NB][RT];
    for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) hd[nb][r] = half4(0.0h);
    half4 hx[RT];
    if (MODE == 2u) for (uint r = 0; r < RT; ++r) hx[r] = half4(0.0h);
    for (uint w = 0; w < 4u; ++w) {
      for (uint h = 0; h < 2u; ++h) {
        const uint qshift = h * 16u, hshift = w * 8u + h * 4u;
        half4 wh[NB];
        for (uint nb = 0; nb < NB; ++nb) {
          if (MODE == 1u) wh[nb] = tf_q5_h4(ql[nb][w] >> qshift, qh[nb] >> hshift);
          else if (MODE == 2u) wh[nb] = tf_q4a_h4(ql[nb][w] >> qshift);
          else wh[nb] = tf_q4_h4(ql[nb][w] >> qshift);
        }
        const uint x_at = 8u * g + 2u * w + h;
        for (uint r = 0; r < RT; ++r) {
          const half4 xh = half4(X4[ulong(min(r, a.R - 1u)) * k4 + x_at]);
          if (MODE == 2u) hx[r] += xh;
          for (uint nb = 0; nb < NB; ++nb) hd[nb][r] = fma(xh, wh[nb], hd[nb][r]);
        }
      }
    }
    for (uint r = 0; r < RT; ++r) {
      float xs = (MODE == 2u) ? (float(hx[r].x + hx[r].y) + float(hx[r].z + hx[r].w)) : 0.0f;
      for (uint nb = 0; nb < NB; ++nb) {
        float d = float(hd[nb][r].x + hd[nb][r].y) + float(hd[nb][r].z + hd[nb][r].w);
        acc[nb][r] = (MODE == 2u) ? fma(d, sc[nb], fma(mn[nb], xs, acc[nb][r])) : fma(d, sc[nb], acc[nb][r]);
      }
    }
  }
  for (uint nb = 0; nb < NB; ++nb) {
    const uint col = col_base + c * NB + nb;
    if (col >= a.N) continue;
    for (uint r = 0; r < RT; ++r) {
      float v = acc[nb][r];
      for (uint m = 1; m < GL; m <<= 1) v += simd_shuffle_xor(v, m);
      if (gl == 0u && r < a.R) Y[ulong(r) * a.N + col] = T(v);
    }
  }
}

// V6: NB=4 streaming half4 K-loop without threadgroup memory (wo_b at 4 rows, wo_a at 1).
template <uint RT, uint MODE, typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_q_v6_nb4(
    const device uchar* X0 [[buffer(0)]],
    const device uchar* Q0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    device uchar*       Y0 [[buffer(3)]],
    constant TfDsv41QWArgs& a [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]) {
  (void)S0;
  constexpr uint NB = 4u;
  constexpr ulong sb_bytes = (MODE == 1u) ? 176ul : ((MODE == 2u) ? 160ul : 144ul);
  const uint col0 = tg.x * 16u;
  if (col0 >= a.N) return;

  const device bfloat4* X4 = reinterpret_cast<const device bfloat4*>(X0 + long(tg.y) * a.xs);
  const device uchar* Wbase = Q0 + long(tg.y) * a.ws;
  device T* Y = reinterpret_cast<device T*>(Y0 + long(tg.y) * a.ys);
  const uint k4 = a.K >> 2u;
  const ulong row_bytes = a.h_off;

  float acc[NB][RT];
  for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) acc[nb][r] = 0.0f;

  for (uint g = lane; g < a.groups; g += 32u) {
    const uint sb = g >> 3u, gi = g & 7u;
    half4 hd[NB][RT];
    for (uint nb = 0; nb < NB; ++nb) for (uint r = 0; r < RT; ++r) hd[nb][r] = half4(0.0h);
    half4 hx[RT];
    if (MODE == 2u) for (uint r = 0; r < RT; ++r) hx[r] = half4(0.0h);

    const device uchar* sbp[NB];
    for (uint nb = 0; nb < NB; ++nb) {
      const uint n = col0 + sg * NB + nb;
      sbp[nb] = Wbase + ulong(min(n, a.N - 1u)) * row_bytes + ulong(sb) * sb_bytes;
    }
    for (uint w = 0; w < 4u; ++w) {
      uint q32[NB]; uint qh8[NB];
      for (uint nb = 0; nb < NB; ++nb) {
        q32[nb] = reinterpret_cast<const device uint*>(sbp[nb] + ulong(gi) * 16ul)[w];
        qh8[nb] = (MODE == 1u) ? (reinterpret_cast<const device uint*>(sbp[nb] + 128ul)[gi] >> (w * 8u)) : 0u;
      }
      for (uint h = 0; h < 2u; ++h) {
        const uint qshift = h * 16u, hshift = h * 4u;
        half4 wh[NB];
        for (uint nb = 0; nb < NB; ++nb) {
          if (MODE == 1u) wh[nb] = tf_q5_h4(q32[nb] >> qshift, qh8[nb] >> hshift);
          else if (MODE == 2u) wh[nb] = tf_q4a_h4(q32[nb] >> qshift);
          else wh[nb] = tf_q4_h4(q32[nb] >> qshift);
        }
        const uint x_at = 8u * g + 2u * w + h;
        for (uint r = 0; r < RT; ++r) {
          const half4 xh = half4(X4[ulong(min(r, a.R - 1u)) * k4 + x_at]);
          if (MODE == 2u) hx[r] += xh;
          for (uint nb = 0; nb < NB; ++nb) hd[nb][r] = fma(xh, wh[nb], hd[nb][r]);
        }
      }
    }
    for (uint nb = 0; nb < NB; ++nb) {
      float sc, mn = 0.0f;
      if (MODE == 1u) sc = float(reinterpret_cast<const device half*>(sbp[nb] + 160ul)[gi]) * 8.0f;
      else if (MODE == 2u) { const half2 sm = reinterpret_cast<const device half2*>(sbp[nb] + 128ul)[gi]; sc = float(sm.x) * 16.0f; mn = float(sm.y); }
      else sc = float(reinterpret_cast<const device half*>(sbp[nb] + 128ul)[gi]) * 16.0f;
      for (uint r = 0; r < RT; ++r) {
        float xs = (MODE == 2u) ? (float(hx[r].x + hx[r].y) + float(hx[r].z + hx[r].w)) : 0.0f;
        float d = float(hd[nb][r].x + hd[nb][r].y) + float(hd[nb][r].z + hd[nb][r].w);
        acc[nb][r] = (MODE == 2u) ? fma(d, sc, fma(mn, xs, acc[nb][r])) : fma(d, sc, acc[nb][r]);
      }
    }
  }
  for (uint nb = 0; nb < NB; ++nb) {
    const uint col = col0 + sg * NB + nb;
    if (col >= a.N) continue;
    for (uint r = 0; r < RT; ++r) {
      float v = acc[nb][r];
      for (uint m = 1; m < 32u; m <<= 1) v += simd_shuffle_xor(v, m);
      if (lane == 0u && r < a.R) Y[ulong(r) * a.N + col] = T(v);
    }
  }
}

// QTileH (qh_j2_8): half 8x8 MMA on register X, NJ=2, 8 SGs; a.tiles = sgs, a.blocks = per, a.h_off = row_bytes.
#define TF_QT_LD 36
template <uint MODE, typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_q_tile_h16(
    const device uchar* X0 [[buffer(0)]],
    const device uchar* Q0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    device uchar*       Y0 [[buffer(3)]],
    constant TfDsv41QWArgs& a [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint tid   [[thread_index_in_threadgroup]]) {
  (void)S0;
  constexpr uint NJ = 2u;
  constexpr uint CB = 16u;
  constexpr uint LQ = 2u;
  constexpr ulong sb_bytes = (MODE == 1u) ? 176ul : ((MODE == 2u) ? 160ul : 144ul);
  threadgroup half tgm_h[8u * CB * TF_QT_LD];
  threadgroup float* roots = reinterpret_cast<threadgroup float*>(tgm_h);

  const device bfloat* X = reinterpret_cast<const device bfloat*>(X0 + long(tg.y) * a.xs);
  const device uchar* Wbase = Q0 + long(tg.y) * a.ws;
  device T* Y = reinterpret_cast<device T*>(Y0 + long(tg.y) * a.ys);

  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
  const uint n0 = tg.x * CB;
  if (n0 >= a.N) return;

  const uint col_local = lane >> 1u;
  const uint sub_lane = lane & 1u;
  const uint col_abs = min(n0 + col_local, a.N - 1u);
  const device uchar* Wrow = Wbase + ulong(col_abs) * a.h_off;

  threadgroup half* wt = tgm_h + sg * CB * TF_QT_LD;
  threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(wt + col_local * TF_QT_LD + sub_lane * 16u);

  const bool live = fm < a.R;
  const device bfloat* xr = X + ulong(min(fm, a.R - 1u)) * a.K + fn;

  simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint sgs = a.tiles;
  const uint per = a.blocks;
  const uint g0 = sg * per;
  const uint end = min(g0 + per, a.groups);

  uint q_cur0 = 0u, q_cur1 = 0u, qh_cur = 0u;
  half sc_cur = 0.0h, mn_cur = 0.0h;
  if (g0 < end) {
    const uint sb = g0 >> 3u, gi = g0 & 7u;
    const device uchar* sbp = Wrow + ulong(sb) * sb_bytes;
    const device uint* qp = reinterpret_cast<const device uint*>(sbp + ulong(gi) * 16ul);
    q_cur0 = qp[sub_lane * 2u];
    q_cur1 = qp[sub_lane * 2u + 1u];
    if (MODE == 1u) {
      qh_cur = reinterpret_cast<const device uint*>(sbp + 128ul)[gi];
      sc_cur = reinterpret_cast<const device half*>(sbp + 160ul)[gi] * 8.0h;
    } else if (MODE == 2u) {
      const half2 sm = reinterpret_cast<const device half2*>(sbp + 128ul)[gi];
      sc_cur = sm.x * 16.0h; mn_cur = sm.y;
    } else {
      sc_cur = reinterpret_cast<const device half*>(sbp + 128ul)[gi] * 16.0h;
    }
  }

  for (uint g = g0; g < end; ++g) {
    const uint w0 = sub_lane * 2u, w1 = w0 + 1u;
    half4 lo0, hi0, lo1, hi1;
    if (MODE == 1u) {
      lo0 = tf_q5_h4(q_cur0, qh_cur >> (w0 * 8u)) * sc_cur;
      hi0 = tf_q5_h4(q_cur0 >> 16u, qh_cur >> (w0 * 8u + 4u)) * sc_cur;
      lo1 = tf_q5_h4(q_cur1, qh_cur >> (w1 * 8u)) * sc_cur;
      hi1 = tf_q5_h4(q_cur1 >> 16u, qh_cur >> (w1 * 8u + 4u)) * sc_cur;
    } else if (MODE == 2u) {
      lo0 = fma(tf_q4a_h4(q_cur0), sc_cur, mn_cur);
      hi0 = fma(tf_q4a_h4(q_cur0 >> 16u), sc_cur, mn_cur);
      lo1 = fma(tf_q4a_h4(q_cur1), sc_cur, mn_cur);
      hi1 = fma(tf_q4a_h4(q_cur1 >> 16u), sc_cur, mn_cur);
    } else {
      lo0 = tf_q4_h4(q_cur0) * sc_cur;
      hi0 = tf_q4_h4(q_cur0 >> 16u) * sc_cur;
      lo1 = tf_q4_h4(q_cur1) * sc_cur;
      hi1 = tf_q4_h4(q_cur1 >> 16u) * sc_cur;
    }
    dst[0] = lo0; dst[1] = hi0; dst[2] = lo1; dst[3] = hi1;

    if (g + 1u < end) {
      const uint gn = g + 1u;
      const uint sb = gn >> 3u, gi = gn & 7u;
      const device uchar* sbp = Wrow + ulong(sb) * sb_bytes;
      const device uint* qp = reinterpret_cast<const device uint*>(sbp + ulong(gi) * 16ul);
      q_cur0 = qp[sub_lane * 2u];
      q_cur1 = qp[sub_lane * 2u + 1u];
      if (MODE == 1u) {
        qh_cur = reinterpret_cast<const device uint*>(sbp + 128ul)[gi];
        sc_cur = reinterpret_cast<const device half*>(sbp + 160ul)[gi] * 8.0h;
      } else if (MODE == 2u) {
        const half2 sm = reinterpret_cast<const device half2*>(sbp + 128ul)[gi];
        sc_cur = sm.x * 16.0h; mn_cur = sm.y;
      } else {
        sc_cur = reinterpret_cast<const device half*>(sbp + 128ul)[gi] * 16.0h;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < 4u; ++s) {
      simdgroup_matrix<half, 8, 8> wb0, wb1;
      simdgroup_load(wb0, wt + 8u * s, TF_QT_LD, ulong2(0, 0), true);
      simdgroup_load(wb1, wt + 8u * TF_QT_LD + 8u * s, TF_QT_LD, ulong2(0, 0), true);
      const bfloat2 xb = live ? *reinterpret_cast<const device bfloat2*>(xr + g * 32u + 8u * s) : bfloat2(0.0bf);
      simdgroup_matrix<half, 8, 8> xa;
      xa.thread_elements()[0] = half(xb.x);
      xa.thread_elements()[1] = half(xb.y);
      simdgroup_multiply_accumulate(acc0, xa, wb0, acc0);
      simdgroup_multiply_accumulate(acc1, xa, wb1, acc1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  roots[(sg * CB + fn) * 8u + fm]          = acc0.thread_elements()[0];
  roots[(sg * CB + fn + 1u) * 8u + fm]     = acc0.thread_elements()[1];
  roots[(sg * CB + 8u + fn) * 8u + fm]     = acc1.thread_elements()[0];
  roots[(sg * CB + 8u + fn + 1u) * 8u + fm]= acc1.thread_elements()[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint o = tid; o < CB * 8u; o += 32u * sgs) {
    const uint col = o >> 3u, r = o & 7u;
    if (r >= a.R || n0 + col >= a.N) continue;
    float v = 0.0f;
    for (uint s = 0; s < sgs; ++s) v += roots[(s * CB + col) * 8u + r];
    Y[ulong(r) * a.N + n0 + col] = T(v);
  }
}

#define TF_QV3_INST(PFX, MODE, KND, RT, NB, CL, T, TN) template [[host_name("tf_dsv41_" PFX "_v3" KND "_r" #RT "_" TN)]] [[kernel]] decltype(tf_dsv41_q_v3<RT, NB, CL, MODE, T>) tf_dsv41_q_v3<RT, NB, CL, MODE, T>;
#define TF_QV3_BF_R(PFX, MODE, KND, NB, CL) \
  TF_QV3_INST(PFX, MODE, KND, 1, NB, CL, bfloat, "bf16") \
  TF_QV3_INST(PFX, MODE, KND, 2, NB, CL, bfloat, "bf16") \
  TF_QV3_INST(PFX, MODE, KND, 3, NB, CL, bfloat, "bf16") \
  TF_QV3_INST(PFX, MODE, KND, 4, NB, CL, bfloat, "bf16") \
  TF_QV3_INST(PFX, MODE, KND, 5, NB, CL, bfloat, "bf16") \
  TF_QV3_INST(PFX, MODE, KND, 6, NB, CL, bfloat, "bf16") \
  TF_QV3_INST(PFX, MODE, KND, 8, NB, CL, bfloat, "bf16")

TF_QV3_BF_R("q4",  0u, "e", 2, 1)
TF_QV3_BF_R("q5",  1u, "e", 2, 1)
TF_QV3_BF_R("q4a", 2u, "e", 2, 1)
TF_QV3_INST("q4a", 2u, "c", 2, 1, 2, bfloat, "bf16")

template [[host_name("tf_dsv41_q4a_v6nb4_r1_bf16")]] [[kernel]] decltype(tf_dsv41_q_v6_nb4<1, 2u, bfloat>) tf_dsv41_q_v6_nb4<1, 2u, bfloat>;
template [[host_name("tf_dsv41_q4a_v6nb4_r4_bf16")]] [[kernel]] decltype(tf_dsv41_q_v6_nb4<4, 2u, bfloat>) tf_dsv41_q_v6_nb4<4, 2u, bfloat>;

template [[host_name("tf_dsv41_q4_tileh_bf16")]]  [[kernel]] decltype(tf_dsv41_q_tile_h16<0u, bfloat>) tf_dsv41_q_tile_h16<0u, bfloat>;
template [[host_name("tf_dsv41_q5_tileh_bf16")]]  [[kernel]] decltype(tf_dsv41_q_tile_h16<1u, bfloat>) tf_dsv41_q_tile_h16<1u, bfloat>;
template [[host_name("tf_dsv41_q4a_tileh_bf16")]] [[kernel]] decltype(tf_dsv41_q_tile_h16<2u, bfloat>) tf_dsv41_q_tile_h16<2u, bfloat>;
