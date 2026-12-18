// Shared helpers for glm_kda_window.metal and glm_kda_parts.metal (appended to kda_rows).
#ifndef TF_GLM_KDA_COMMON_H
#define TF_GLM_KDA_COMMON_H

#define GLM_KDA_LOAD_STATE(ST_ARR, SI_PTR, NDV_N, NDK_N, D_N, TY_N, DV0_E, TY_V, LANE_V)   for (int j = 0; j < (NDV_N); ++j) {                                                        const uint dv = (DV0_E) + (TY_V) + (uint)(TY_N) * (uint)j;                               for (int i = 0; i < (NDK_N); ++i) (ST_ARR)[j][i] = (SI_PTR)[(size_t)dv * (D_N) + (NDK_N) * (LANE_V) + i];   }

#define GLM_KDA_STORE_STATE(SO_PTR, ST_ARR, NDV_N, NDK_N, D_N, TY_N, DV0_E, TY_V, LANE_V)   for (int j = 0; j < (NDV_N); ++j) {                                                         const uint dv = (DV0_E) + (TY_V) + (uint)(TY_N) * (uint)j;                                for (int i = 0; i < (NDK_N); ++i) (SO_PTR)[(size_t)dv * (D_N) + (NDK_N) * (LANE_V) + i] = (ST_ARR)[j][i];   }

#define GLM_KDA_WRITE_CS_OUT(CS_OUT_P, CS_P, P_P, H_N, D_N, TAPS_N, H_V, R_V, PS_V, IDX_V)   {                                                                                            constexpr uint _W = (uint)((H_N) * (D_N));                                                 constexpr uint _C3 = 3u * _W;                                                              const uint m = (IDX_V) / (3u * (uint)(D_N));                                               const uint rem = (IDX_V) - m * 3u * (uint)(D_N);                                           const uint pp = rem / (uint)(D_N);                                                         const uint d = rem - pp * (uint)(D_N);                                                     const uint c = pp * _W + (H_V) * (uint)(D_N) + d;                                          const int e = (R_V) + int(m);                                                              (CS_OUT_P)[(size_t)m * _C3 + c] =                                                              e < (TAPS_N) - 1 ? (CS_P)[(size_t)e * _C3 + c] : (P_P)[(size_t)(e - ((TAPS_N) - 1)) * (PS_V) + c];   }

#define GLM_KDA_PROJ_VAL(V_OUT, PROW_P, D_N, FB_N, GB_N, FA_C, GA_C, ROW_V, PROJ_V, QLID_V,                          FBW_P, FBS_P, FBB_P, GBW_P, GBS_P, GBB_P)                            constexpr int _PER = (D_N) / 4;                                                             constexpr int _KG = (D_N) / 64;                                                             constexpr int _FKB = (D_N) * (FB_N) / 8;                                                    constexpr int _GKB = (D_N) * (GB_N) / 8;                                                    device const bfloat* x = (PROW_P) + ((PROJ_V) == 0u ? (FA_C) : (GA_C)) + (QLID_V) * (uint)_PER;   const uint gi = (ROW_V) * (uint)_KG + (QLID_V) / (uint)(64 / _PER);                         const float s = float((PROJ_V) == 0u ? (FBS_P)[gi] : (GBS_P)[gi]);                          const float bb = float((PROJ_V) == 0u ? (FBB_P)[gi] : (GBB_P)[gi]);                         float result;                                                                               if ((PROJ_V) == 0u) {                                                                         device const uint8_t* wb = (device const uint8_t*)(FBW_P) + (size_t)(ROW_V) * _FKB + (QLID_V) * (_PER * (FB_N) / 8);     result = quad_dot<(FB_N), _PER>(x, wb, s, bb);                                            } else {                                                                                      device const uint8_t* wb = (device const uint8_t*)(GBW_P) + (size_t)(ROW_V) * _GKB + (QLID_V) * (_PER * (GB_N) / 8);     result = quad_dot<(GB_N), _PER>(x, wb, s, bb);                                            }                                                                                           const float V_OUT = quad_sum(result)

#define GLM_KDA_DECAY(V_VAL, DTB_EXPR, A_H, LB_V)   metal::precise::exp((LB_V) * mlx_sigmoid_precise<float>((A_H) * (float(bfloat(float(bfloat(V_VAL)))) + (DTB_EXPR))))

#define GLM_KDA_CONV_SILU(SL_OUT, P_P, CS_P, CW_P, TAPS_N, PS_V, C3_C, C_V, R_V)   float acc = 0.0f;                                                                 for (int j = 0; j < (TAPS_N); ++j) {                                                const int e = (R_V) + j;                                                          const bfloat xv =                                                                     e < (TAPS_N) - 1 ? (CS_P)[(size_t)e * (C3_C) + (C_V)] : (P_P)[(size_t)(e - ((TAPS_N) - 1)) * (PS_V) + (C_V)];     const float term = float(xv) * (CW_P)[(size_t)j * (C3_C) + (C_V)];                acc = j == 0 ? term : acc + term;                                               }                                                                                 const bfloat xb = bfloat(acc);                                                    const bfloat SL_OUT = xb * mlx_sigmoid_precise<bfloat>(xb)

#define GLM_KDA_NORM_QK_ROW(WQ_ARR, WK_ARR, WRQ_ARR, WRK_ARR, D_N, RL_V, LANE_V) \
  {                                                                               \
    constexpr int _RBLK = (D_N) / 128;                                            \
    constexpr int _REXTRA = (D_N) - _RBLK * 128;                                  \
    float pq = 0.0f, pk = 0.0f;                                                   \
    for (int blk = 0; blk < _RBLK; ++blk) {                                       \
      const uint base = (uint)(blk * 128) + 4u * (LANE_V);                        \
      for (int i = 0; i < 4; ++i) {                                               \
        pq = sq_acc(pq, float((WQ_ARR)[RL_V][base + i]));                         \
        pk = sq_acc(pk, float((WK_ARR)[RL_V][base + i]));                         \
      }                                                                           \
    }                                                                             \
    for (int i = 0; 4u * (LANE_V) + (uint)i < (uint)_REXTRA && i < 4; ++i) {      \
      const uint at = (uint)(_RBLK * 128) + 4u * (LANE_V) + (uint)i;              \
      pq = sq_acc(pq, float((WQ_ARR)[RL_V][at]));                                 \
      pk = sq_acc(pk, float((WK_ARR)[RL_V][at]));                                 \
    }                                                                             \
    pq = simd_sum(pq);                                                            \
    pk = simd_sum(pk);                                                            \
    if ((LANE_V) == 0u) {                                                         \
      (WRQ_ARR)[RL_V] = metal::precise::rsqrt(pq + 1.0e-6f);                      \
      (WRK_ARR)[RL_V] = metal::precise::rsqrt(pk + 1.0e-6f);                      \
    }                                                                             \
  }

#define GLM_KDA_APPLY_QK_NORM(WQ_ARR, WK_ARR, WRQ_ARR, WRK_ARR, D_N, NT_N, N_V, TID_V) \
  {                                                                                     \
    const float qscale = metal::precise::rsqrt(float(D_N));                             \
    for (uint idx = (TID_V); idx < (uint)(D_N) * (uint)(N_V); idx += (NT_N)) {          \
      const uint rl = idx / (uint)(D_N), d = idx - rl * (uint)(D_N);                    \
      (WQ_ARR)[rl][d] = bfloat((float((WQ_ARR)[rl][d]) * (WRQ_ARR)[rl]) * qscale);      \
      (WK_ARR)[rl][d] = bfloat(float((WK_ARR)[rl][d]) * (WRK_ARR)[rl]);                 \
    }                                                                                   \
  }

#define GLM_KDA_RECURRENCE_COL(OUT_VAR, ST_ROW, WG_ROW, WK_ROW, WQ_ROW, NDK_N, V_EXPR, BETA_V, LANE_V)   float kv = 0.0f;                                                                                        for (int i = 0; i < (NDK_N); ++i) {                                                                       const uint s = (NDK_N) * (LANE_V) + i;                                                                  (ST_ROW)[i] = (ST_ROW)[i] * (WG_ROW)[s];                                                                kv += (ST_ROW)[i] * float((WK_ROW)[s]);                                                               }                                                                                                       kv = simd_sum(kv);                                                                                      const float delta = ((V_EXPR) - kv) * (BETA_V);                                                         float OUT_VAR = 0.0f;                                                                                   for (int i = 0; i < (NDK_N); ++i) {                                                                       const uint s = (NDK_N) * (LANE_V) + i;                                                                  (ST_ROW)[i] = (ST_ROW)[i] + float((WK_ROW)[s]) * delta;                                                 OUT_VAR += (ST_ROW)[i] * float((WQ_ROW)[s]);                                                          }                                                                                                       OUT_VAR = simd_sum(OUT_VAR)

#define GLM_KDA_OUT_GATE(DST_EXPR, Y_EXPR, RN_EXPR, ONW_EXPR, GATE_EXPR) \
  {                                                                      \
    float x = (Y_EXPR) * (RN_EXPR);                                      \
    x = (ONW_EXPR) * x;                                                  \
    x = x * mlx_sigmoid_precise<float>(float(bfloat(float(GATE_EXPR)))); \
    (DST_EXPR) = bfloat(x);                                              \
  }

#endif
