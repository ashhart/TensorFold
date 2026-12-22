// A window's KDA step, each head on G threadgroups (D / G value columns each), then glm_kda_norm: kda_rows' values.
template <int H, int D, int TAPS, int TY, int FB, int GB, int RB, int G>
[[max_total_threads_per_threadgroup(32 * TY)]]
[[kernel]] void glm_kda_parts(const device bfloat16_t* P [[buffer(0)]], const constant int* P_shape [[buffer(1)]],
                              const device bfloat16_t* CS [[buffer(2)]], const device float* CW [[buffer(3)]],
                              const device uint32_t* FBW [[buffer(4)]], const device bfloat16_t* FBS [[buffer(5)]],
                              const device bfloat16_t* FBB [[buffer(6)]], const device uint32_t* GBW [[buffer(7)]],
                              const device bfloat16_t* GBS [[buffer(8)]], const device bfloat16_t* GBB [[buffer(9)]],
                              const device float* A [[buffer(10)]], const device float* DTB [[buffer(11)]],
                              const device float* ST [[buffer(12)]], device bfloat16_t* GATE [[buffer(13)]],
                              const constant float* LB [[buffer(14)]], device bfloat16_t* Y [[buffer(16)]],
                              device float* ST_OUT [[buffer(17)]], device bfloat16_t* CS_OUT [[buffer(18)]],
                              uint sgi [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]],
                              uint3 tpos [[thread_position_in_threadgroup]], uint3 tgpos [[threadgroup_position_in_grid]]) {
  const uint h = tgpos.z;
  const uint part = tgpos.y; // value columns [dv0, dv0 + DV): their v, gates, recurrence; decays, q and k whole
  const uint lane = tpos.x;
  const uint ty = tpos.y;
  constexpr int NT = 32 * TY;
  constexpr int DV = D / G;
  constexpr int NDK = D / 32;
  constexpr int NDV = DV / TY;
  constexpr uint W = (uint)(H * D);
  constexpr uint C3 = 3u * W;
  constexpr uint FA = C3;
  constexpr uint GA = C3 + (uint)D;
  constexpr uint BO = C3 + 2u * (uint)D;
  static_assert(DV % TY == 0 && NDV >= 1, "whole value columns a thread");
  const uint dv0 = part * (uint)DV;
  const int R = int(P_shape[0]);
  const uint PS = (uint)P_shape[1];

  threadgroup bfloat wq[RB][D];
  threadgroup bfloat wk[RB][D];
  threadgroup bfloat wv[RB][DV];
  threadgroup float wg[RB][D];
  threadgroup float wbeta[RB], wrq[RB], wrk[RB];

  device const float* si = ST + (size_t)h * D * D;
  float st[NDV][NDK];
  GLM_KDA_LOAD_STATE(st, si, NDV, NDK, D, TY, dv0, ty, lane)
  constexpr uint CSN = 3u * (uint)D * (uint)(TAPS - 1); // the conv window out (inputs only): a G-th each
  for (uint idx = part * CSN / G + tid; idx < (part + 1u) * CSN / G; idx += NT) {
    GLM_KDA_WRITE_CS_OUT(CS_OUT, CS, P, H, D, TAPS, h, R, PS, idx)
  }
  const float a_h = A[h];
  const float lb = LB[0];

  for (int r0 = 0; r0 < R; r0 += RB) {
    const int n = min(RB, R - r0);
    if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    { // every row's f_b (all D: the decays) and its columns' g_b, a quad an output (kda_rows' sums)
      constexpr uint PO = (uint)(D + DV); // outputs a row
      const uint q_id = tid / 4u, qlid = tid % 4u;
      for (uint t = q_id; t < PO * (uint)n; t += (uint)(NT / 4)) {
        const uint rl = t / PO;
        const uint tt = t - rl * PO;
        const uint proj = tt < (uint)D ? 0u : 1u;
        const uint d = proj == 0u ? tt : dv0 + tt - (uint)D;
        const uint row = h * (uint)D + d;
        device const bfloat* prow = P + (size_t)(r0 + (int)rl) * PS;
        GLM_KDA_PROJ_VAL(v, prow, D, FB, GB, FA, GA, row, proj, qlid, FBW, FBS, FBB, GBW, GBS, GBB);
        if (qlid == 0u) {
          if (proj == 0u) wg[rl][d] = GLM_KDA_DECAY(v, DTB[h * (uint)D + d], a_h, lb);
          else GATE[(size_t)(r0 + (int)rl) * W + h * (uint)D + d] = bfloat(v);
        }
      }
    }
    constexpr uint CO = 2u * (uint)D + (uint)DV; // q and k whole, this group's v
    for (uint idx = tid; idx < CO * (uint)n; idx += NT) { // the short convolutions, SiLU
      const uint rl = idx / CO;
      const uint rem = idx - rl * CO;
      const uint pp = rem < 2u * (uint)D ? rem / (uint)D : 2u;
      const uint d = pp < 2u ? rem - pp * (uint)D : dv0 + rem - 2u * (uint)D;
      const uint c = pp * W + h * (uint)D + d;
      GLM_KDA_CONV_SILU(sl, P, CS, CW, TAPS, PS, C3, c, r0 + (int)rl);
      if (pp == 0u) wq[rl][d] = sl;
      else if (pp == 1u) wk[rl][d] = sl;
      else wv[rl][d - dv0] = sl;
    }
    if (tid < (uint)n) wbeta[tid] = float(mlx_sigmoid_precise<bfloat>(P[(size_t)(r0 + (int)tid) * PS + BO + h]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rl = sgi; rl < (uint)n; rl += (uint)TY) GLM_KDA_NORM_QK_ROW(wq, wk, wrq, wrk, D, rl, lane)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    GLM_KDA_APPLY_QK_NORM(wq, wk, wrq, wrk, D, NT, n, tid)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int rl = 0; rl < n; ++rl) { // the recurrence on this group's columns; raw outputs straight out
      const float beta = wbeta[rl];
      for (int j = 0; j < NDV; ++j) {
        const uint dl = ty + (uint)TY * (uint)j;
        GLM_KDA_RECURRENCE_COL(o, st[j], wg[rl], wk[rl], wq[rl], NDK, float(wv[rl][dl]), beta, lane);
        if (lane == 0u) Y[(size_t)(r0 + rl) * W + h * (uint)D + dv0 + dl] = bfloat(o);
      }
    }
  }
  device float* so = ST_OUT + (size_t)h * D * D;
  GLM_KDA_STORE_STATE(so, st, NDV, NDK, D, TY, dv0, ty, lane)
}

// (H / 8, rows) of 256: a simdgroup a row's head, glm_kda_parts' raw outputs normed and gated in place (kda_rows').
template <int H, int D>
[[kernel]] void glm_kda_norm(device bfloat16_t* Y [[buffer(0)]], const device bfloat16_t* GATE [[buffer(1)]],
                             const device float* ONW [[buffer(2)]], const constant float* EPS [[buffer(3)]],
                             uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint2 tgpos [[threadgroup_position_in_grid]]) {
  static_assert(D == 128, "a lane's four outputs are its norm partial's four");
  constexpr uint W = (uint)(H * D);
  const uint h = tgpos.x * 8u + sgi;
  if (h >= (uint)H) return;
  device bfloat* y = Y + (size_t)tgpos.y * W + h * (uint)D;
  const device bfloat* g = GATE + (size_t)tgpos.y * W + h * (uint)D;
  float sy[4];
  float po = 0.0f;
  for (int i = 0; i < 4; ++i) {
    sy[i] = float(y[4u * lane + (uint)i]);
    po = sq_acc(po, sy[i]);
  }
  po = simd_sum(po);
  const float rn = metal::precise::rsqrt(po / (float)D + EPS[0]);
  for (int i = 0; i < 4; ++i) {
    const uint d = 4u * lane + (uint)i;
    GLM_KDA_OUT_GATE(y[d], sy[i], rn, ONW[d], g[d])
  }
}

template [[host_name("glm_kda_parts")]] [[kernel]] decltype(glm_kda_parts<64, 128, 4, 16, 4, 4, 8, 2>) glm_kda_parts<64, 128, 4, 16, 4, 4, 8, 2>;
template [[host_name("glm_kda_norm")]] [[kernel]] decltype(glm_kda_norm<64, 128>) glm_kda_norm<64, 128>;
