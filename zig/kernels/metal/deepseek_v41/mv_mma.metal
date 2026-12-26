// DeepSeek V4.1 prompt matvecs on simdgroup MMA: S=16 spatial-reuse chain split, 32 KiB shared, exact 5-step tree.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#define MV_UNR _Pragma("clang loop unroll(full)")

struct TfDsv41MvMmaArgs {
  uint k, n, rows;
};

inline float tf_dsv41_mv_mma_x(uint bits) {
  const float f = as_type<float>(bits);
  return (TF_CTL == 1 && !isfinite(f)) ? 0.0f : f;
}

inline float tf_dsv41_mv_mma_w(uint bits) {
  return as_type<float>(bits);
}

inline bfloat tf_dsv41_mv_mma_xb(uint bits) {
  return (TF_CTL == 1 && !isfinite(as_type<float>(bits << 16u))) ? bfloat(0.0f) : as_type<bfloat>(ushort(bits));
}

inline bfloat tf_dsv41_mv_mma_wb(uint bits) {
  return as_type<bfloat>(ushort(bits));
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_mv_mma(
    const device ushort* X [[buffer(0)]], const device ushort* Wt [[buffer(1)]], device T* Y [[buffer(2)]],
    constant TfDsv41MvMmaArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup ushort tg_x[32][4][8][8];
  threadgroup ushort tg_w[32][4][8][8];

  const uint n0 = tg.x * 32u;
  const uint r0 = tg.y * 32u;
  const uint c0 = sg * 2u;
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

  simdgroup_matrix<float, 8, 8> acc[32];
  MV_UNR for (uint i = 0; i < 32u; ++i) acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);

  const uint k_lim = (TF_CTL == 2) ? (a.k & ~31u) : a.k;
  const bool vec8 = ((a.k & 7u) == 0u) && (((ulong(X) | ulong(Wt)) & 15u) == 0u);
  const bool st_all = (r0 + 31u < a.rows) && (n0 + 31u < a.n);
  threadgroup ushort* tg_xp = &tg_x[0][0][0][0];
  threadgroup ushort* tg_wp = &tg_w[0][0][0][0];

  const uint xt_cg = tid & 3u;
  const uint xt_pp = (tid >> 2u) & 3u;
  const uint xt_row = tid >> 4u;
  const uint xt_cb = xt_cg * 8u;
  const uint xt_p = xt_pp * 2u;
  const uint xt_mr = xt_row >> 3u;
  const uint xt_m = xt_row & 7u;
  const ulong xt_off = ulong(r0 + xt_row) * a.k + xt_p * 32u + xt_cb;
  uint xt_sx[8];
  MV_UNR for (uint j = 0; j < 8u; ++j) {
    const uint c = xt_cb + j;
    xt_sx[j] = c * 256u + xt_mr * 64u + ((xt_m ^ (c >> 2u)) * 8u) + xt_p;
  }

  const uint wt_cg = tid & 3u;
  const uint wt_p = (tid >> 2u) & 7u;
  const uint wt_mr = (tid >> 5u) & 3u;
  const uint wt_mp = (tid >> 7u) & 3u;
  const uint wt_cb = wt_cg * 8u;
  const uint wt_m0 = wt_mp * 2u;
  const uint wt_col = wt_mr * 8u + wt_m0;
  const ulong wt_off = ulong(n0 + wt_col) * a.k + wt_p * 32u + wt_cb;
  uint wt_sw[8];
  MV_UNR for (uint j = 0; j < 8u; ++j) {
    const uint c = wt_cb + j;
    wt_sw[j] = c * 256u + wt_mr * 64u + ((wt_p ^ (c >> 2u)) * 8u) + wt_m0;
  }

  uint k0 = 0u;
  for (; k0 + 256u <= k_lim; k0 += 256u) {
    if (vec8) {
      const ulong xe = xt_off + ulong(k0);
      uint4 xv, ov;
      if (st_all) {
        xv = *(const device uint4*)(X + xe);
        ov = *(const device uint4*)(X + xe + 32ul);
      } else {
        const bool xok = (r0 + xt_row < a.rows);
        xv = xok ? *(const device uint4*)(X + xe) : uint4(0);
        ov = xok ? *(const device uint4*)(X + xe + 32ul) : uint4(0);
      }
      *(threadgroup uint*)(tg_xp + xt_sx[0]) = (xv.x & 0xFFFFu) | ((ov.x & 0xFFFFu) << 16u);
      *(threadgroup uint*)(tg_xp + xt_sx[1]) = (xv.x >> 16u) | (ov.x & 0xFFFF0000u);
      *(threadgroup uint*)(tg_xp + xt_sx[2]) = (xv.y & 0xFFFFu) | ((ov.y & 0xFFFFu) << 16u);
      *(threadgroup uint*)(tg_xp + xt_sx[3]) = (xv.y >> 16u) | (ov.y & 0xFFFF0000u);
      *(threadgroup uint*)(tg_xp + xt_sx[4]) = (xv.z & 0xFFFFu) | ((ov.z & 0xFFFFu) << 16u);
      *(threadgroup uint*)(tg_xp + xt_sx[5]) = (xv.z >> 16u) | (ov.z & 0xFFFF0000u);
      *(threadgroup uint*)(tg_xp + xt_sx[6]) = (xv.w & 0xFFFFu) | ((ov.w & 0xFFFFu) << 16u);
      *(threadgroup uint*)(tg_xp + xt_sx[7]) = (xv.w >> 16u) | (ov.w & 0xFFFF0000u);

      const ulong w0 = wt_off + ulong(k0);
      uint4 wv, zv;
      if (st_all) {
        wv = *(const device uint4*)(Wt + w0);
        zv = *(const device uint4*)(Wt + w0 + ulong(a.k));
      } else {
        wv = (n0 + wt_col < a.n) ? *(const device uint4*)(Wt + w0) : uint4(0);
        zv = (n0 + wt_col + 1u < a.n) ? *(const device uint4*)(Wt + w0 + ulong(a.k)) : uint4(0);
      }
      *(threadgroup uint*)(tg_wp + wt_sw[0]) = (wv.x & 0xFFFFu) | ((zv.x & 0xFFFFu) << 16u);
      *(threadgroup uint*)(tg_wp + wt_sw[1]) = (wv.x >> 16u) | (zv.x & 0xFFFF0000u);
      *(threadgroup uint*)(tg_wp + wt_sw[2]) = (wv.y & 0xFFFFu) | ((zv.y & 0xFFFFu) << 16u);
      *(threadgroup uint*)(tg_wp + wt_sw[3]) = (wv.y >> 16u) | (zv.y & 0xFFFF0000u);
      *(threadgroup uint*)(tg_wp + wt_sw[4]) = (wv.z & 0xFFFFu) | ((zv.z & 0xFFFFu) << 16u);
      *(threadgroup uint*)(tg_wp + wt_sw[5]) = (wv.z >> 16u) | (zv.z & 0xFFFF0000u);
      *(threadgroup uint*)(tg_wp + wt_sw[6]) = (wv.w & 0xFFFFu) | ((zv.w & 0xFFFFu) << 16u);
      *(threadgroup uint*)(tg_wp + wt_sw[7]) = (wv.w >> 16u) | (zv.w & 0xFFFF0000u);
    } else {
      for (uint u = 0; u < 16u; ++u) {
        const uint idx = u * 512u + tid;
        const uint m_full = idx >> 8u;
        const uint k_off = idx & 255u;
        const uint p = k_off >> 5u;
        const uint c = k_off & 31u;
        const uint mr = m_full >> 3u, m = m_full & 7u;

        const uint row = r0 + m_full;
        tg_x[c][mr][m ^ (c >> 2u)][p] = (row < a.rows) ? X[ulong(row) * a.k + k0 + k_off] : 0u;
        const uint col = n0 + m_full;
        tg_w[c][mr][p ^ (c >> 2u)][m] = (col < a.n) ? Wt[ulong(col) * a.k + k0 + k_off] : 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    MV_UNR for (uint ci = 0; ci < 2u; ++ci) {
      const uint c = c0 + ci;
      const uint csw = c >> 2u;
      simdgroup_matrix<bfloat, 8, 8> xa[4];
      MV_UNR for (uint mb = 0; mb < 4u; ++mb) {
        const uint xp = *(const threadgroup uint*)(&tg_x[c][mb][fm ^ csw][fn]);
        xa[mb].thread_elements()[0] = tf_dsv41_mv_mma_xb(xp & 0xFFFFu);
        xa[mb].thread_elements()[1] = tf_dsv41_mv_mma_xb(xp >> 16u);
      }
      MV_UNR for (uint nb = 0; nb < 4u; ++nb) {
        const uint wp = *(const threadgroup uint*)(&tg_w[c][nb][fm ^ csw][fn]);
        simdgroup_matrix<bfloat, 8, 8> wb;
        wb.thread_elements()[0] = tf_dsv41_mv_mma_wb(wp & 0xFFFFu);
        wb.thread_elements()[1] = tf_dsv41_mv_mma_wb(wp >> 16u);
        MV_UNR for (uint mb = 0; mb < 4u; ++mb) {
          const uint ai = ci * 16u + mb * 4u + nb;
          simdgroup_multiply_accumulate(acc[ai], xa[mb], wb, acc[ai]);
#if TF_CTL == 3
          acc[ai].thread_elements()[0] = float(half(acc[ai].thread_elements()[0]));
          acc[ai].thread_elements()[1] = float(half(acc[ai].thread_elements()[1]));
#endif
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (k0 < k_lim) {
    for (uint u = 0; u < 16u; ++u) {
      const uint idx = u * 512u + tid;
      const uint m_full = idx >> 8u;
      const uint k_off = idx & 255u;
      const uint p = k_off >> 5u;
      const uint c = k_off & 31u;
      const uint mr = m_full >> 3u, m = m_full & 7u;
      const bool k_ok = (k0 + k_off) < k_lim;

      const uint row = r0 + m_full;
      tg_x[c][mr][m][p] = (k_ok && row < a.rows) ? X[ulong(row) * a.k + k0 + k_off] : 0u;
      const uint col = n0 + m_full;
      tg_w[c][mr][p][m] = (k_ok && col < a.n) ? Wt[ulong(col) * a.k + k0 + k_off] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    MV_UNR for (uint ci = 0; ci < 2u; ++ci) {
      const uint c = c0 + ci;
      const uint cnt = (k_lim > k0 + c) ? min(8u, (k_lim - 1u - (k0 + c)) / 32u + 1u) : 0u;
      if (cnt == 8u) {
        simdgroup_matrix<bfloat, 8, 8> xa[4];
        MV_UNR for (uint mb = 0; mb < 4u; ++mb) {
          const uint xp = *(const threadgroup uint*)(&tg_x[c][mb][fm][fn]);
          xa[mb].thread_elements()[0] = tf_dsv41_mv_mma_xb(xp & 0xFFFFu);
          xa[mb].thread_elements()[1] = tf_dsv41_mv_mma_xb(xp >> 16u);
        }
        MV_UNR for (uint nb = 0; nb < 4u; ++nb) {
          const uint wp = *(const threadgroup uint*)(&tg_w[c][nb][fm][fn]);
          simdgroup_matrix<bfloat, 8, 8> wb;
          wb.thread_elements()[0] = tf_dsv41_mv_mma_wb(wp & 0xFFFFu);
          wb.thread_elements()[1] = tf_dsv41_mv_mma_wb(wp >> 16u);
          MV_UNR for (uint mb = 0; mb < 4u; ++mb) {
            const uint ai = ci * 16u + mb * 4u + nb;
            simdgroup_multiply_accumulate(acc[ai], xa[mb], wb, acc[ai]);
#if TF_CTL == 3
            acc[ai].thread_elements()[0] = float(half(acc[ai].thread_elements()[0]));
            acc[ai].thread_elements()[1] = float(half(acc[ai].thread_elements()[1]));
#endif
          }
        }
      } else if (cnt > 0u) {
        MV_UNR for (uint bi = 0; bi < 16u; ++bi) {
          const uint mb = bi >> 2u, nb = bi & 3u;
          const uint ai = ci * 16u + bi;
          float a0 = acc[ai].thread_elements()[0];
          float a1 = acc[ai].thread_elements()[1];
          for (uint p = 0; p < cnt; ++p) {
            const float xv = tf_dsv41_mv_mma_x(uint(tg_x[c][mb][fm][p]) << 16u);
            const float w0 = tf_dsv41_mv_mma_w(uint(tg_w[c][nb][p][fn]) << 16u);
            const float w1 = tf_dsv41_mv_mma_w(uint(tg_w[c][nb][p][fn + 1u]) << 16u);
            a0 = fma(xv, w0, a0);
            a1 = fma(xv, w1, a1);
#if TF_CTL == 3
            a0 = float(half(a0));
            a1 = float(half(a1));
#endif
          }
          acc[ai].thread_elements()[0] = a0;
          acc[ai].thread_elements()[1] = a1;
        }
      }
    }
  }

  float u[32];
  MV_UNR for (uint bi = 0; bi < 16u; ++bi)
    MV_UNR for (uint e = 0; e < 2u; ++e)
      u[bi * 2u + e] = acc[bi].thread_elements()[e] + acc[16u + bi].thread_elements()[e];

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = reinterpret_cast<threadgroup float*>(&tg_x[0][0][0][0]);
  MV_UNR for (uint part = 0; part < 2u; ++part) {
    MV_UNR for (uint r = 0; r < 4u; ++r) {
      const uint step = 1u << r;
      const uint period = step * 2u;
      if ((sg % period) == step) {
        const uint slot = sg / period;
        MV_UNR for (uint j = 0; j < 16u; ++j)
          red[(slot * 16u + j) * 32u + lane] = u[part * 16u + j];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if ((sg % period) == 0u) {
        const uint slot = sg / period;
        MV_UNR for (uint j = 0; j < 16u; ++j)
          u[part * 16u + j] = u[part * 16u + j] + red[(slot * 16u + j) * 32u + lane];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (sg == 0u) {
    MV_UNR for (uint bi = 0; bi < 16u; ++bi) {
      const uint mb = bi >> 2u, nb = bi & 3u;
      const uint row = r0 + mb * 8u + fm;
      if (row < a.rows) {
        MV_UNR for (uint e = 0; e < 2u; ++e) {
          const uint col = n0 + nb * 8u + fn + e;
          if (col < a.n) Y[ulong(row) * a.n + col] = T(u[bi * 2u + e]);
        }
      }
    }
  }
  if (TF_CTL == 4 && tid == 0u && tg.x == 0u && tg.y == 0u) Y[ulong(a.rows) * a.n] = T(1.0f);
}

template [[host_name("tf_dsv41_mv_mma_f32")]] [[kernel]] decltype(tf_dsv41_mv_mma<float>) tf_dsv41_mv_mma<float>;
template [[host_name("tf_dsv41_mv_mma_bf16")]] [[kernel]] decltype(tf_dsv41_mv_mma<bfloat>) tf_dsv41_mv_mma<bfloat>;
