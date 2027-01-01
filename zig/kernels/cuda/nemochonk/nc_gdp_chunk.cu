#include "nc_gdp_common.cuh"

// Bank-conflict-free swizzles for 128-wide (16 uint4/row) and 32-wide (4 uint4/row) BF16 shared tiles.
__device__ __forceinline__ uint32_t nc_swiz128(uint32_t row, uint32_t c8) { return (row << 4) | (c8 ^ (row & 7u)); }
__device__ __forceinline__ uint32_t nc_swiz32_t(uint32_t row, uint32_t c8) { return (row << 2) | (c8 ^ ((row >> 1) & 3u)); }

template <uint32_t IT>
__device__ __forceinline__ void nc_cp128(uint4* dst, const __nv_bfloat16* src, uint32_t tid) {
#pragma unroll
  for (uint32_t it = 0u; it < IT; ++it) {
    const uint32_t idx = tid + it * 128u;
    nc_cp_async_cg_16(&dst[nc_swiz128(idx >> 4, idx & 15u)], src + (idx >> 4) * DK + ((idx & 15u) << 3));
  }
}

template <uint32_t IT>
__device__ __forceinline__ void nc_cp64(uint4* dst, const __nv_bfloat16* src, uint32_t tid) {
#pragma unroll
  for (uint32_t it = 0u; it < IT; ++it) {
    const uint32_t idx = tid + it * 128u;
    nc_cp_async_cg_16(&dst[nc_swiz64(idx >> 3, idx & 7u)], src + (idx >> 3) * C_STEP + ((idx & 7u) << 3));
  }
}

// Kernel 4B: Parallel WY prep per (head, chunk) with cp.async + XOR-swizzled ldmatrix + zero-reread Q/KdT. Grid: (...
extern "C" __global__ void __launch_bounds__(128, 4) nc_gdp_chunk_wy(
    uint8_t* SCR,
    GdpChunkArgs a) {
  constexpr uint32_t C = C_STEP;
  qmm_frag::grid_launch();
  const uint32_t h = blockIdx.x, ch = blockIdx.y;
  if (h >= H_NUM || ch >= a.nc) return;
  const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, gq = lane >> 2, tl = lane & 3u;
  const uint64_t k_base = static_cast<uint64_t>(h) * (a.nc * C) + static_cast<uint64_t>(ch) * C;
  const uint64_t q_base = static_cast<uint64_t>(h) * (a.nc * C_QT) + static_cast<uint64_t>(ch) * C_QT;

  __nv_bfloat16* Q_c = reinterpret_cast<__nv_bfloat16*>(SCR + a.off_q) + q_base * DK;
  const __nv_bfloat16* K_c = reinterpret_cast<const __nv_bfloat16*>(SCR + a.off_k) + k_base * DK;
  const __nv_bfloat16* V_c = reinterpret_cast<const __nv_bfloat16*>(SCR + a.off_v) + k_base * DV;
  __nv_bfloat16* W_c = reinterpret_cast<__nv_bfloat16*>(SCR + a.off_w) + k_base * DK;
  __nv_bfloat16* U_c = reinterpret_cast<__nv_bfloat16*>(SCR + a.off_u) + k_base * DV;
  __nv_bfloat16* KdT_c = reinterpret_cast<__nv_bfloat16*>(SCR + a.off_kdt) + (static_cast<uint64_t>(h) * a.nc + ch) * DK * C;
  __nv_bfloat16* M_c = reinterpret_cast<__nv_bfloat16*>(SCR + a.off_m) + (static_cast<uint64_t>(h) * a.nc + ch) * C_QT * C;
  const float* LG_c = reinterpret_cast<const float*>(SCR + a.off_lg) + k_base;
  const float* BT_c = reinterpret_cast<const float*>(SCR + a.off_bt) + k_base;
  float* Gend_buf = reinterpret_cast<float*>(SCR + a.off_gend);

  __shared__ union {
    struct { uint4 k[C * 16u]; uint4 q[C_QT * 16u]; } s1;
    struct { float tm[C * C]; float tmp[32u * 32u]; } s2;
    struct { uint4 t_bf[C * 8u]; uint4 b_sm[C * 8u]; } s3;
  } sm;
  __shared__ float Gp[C], Bt[C], ExpG[C];

  qmm_frag::grid_wait();
  nc_cp128<8>(sm.s1.k, K_c, tid);
  nc_cp128<4>(sm.s1.q, Q_c, tid);
  nc_cp_async_commit();

  if (tid < C) { Gp[tid] = LG_c[tid]; Bt[tid] = BT_c[tid]; }
  __syncthreads();
  if (tid == 0u) {
    float acc = 0.0f;
    for (uint32_t i = 0u; i < C; ++i) { acc += Gp[i]; Gp[i] = acc; }
    Gend_buf[static_cast<uint64_t>(h) * a.nc + ch] = expf(acc);
  }
  __syncthreads();
  if (tid < C) ExpG[tid] = expf(Gp[tid]);
  nc_cp_async_wait<0>();
  __syncthreads();

  // 1A. QK = Q @ K^T [32, 64] -> M_c, then scale Q_c straight from sm.s1.q (zero Q_c reread!).
  {
    const uint32_t rq = (sg & 1u) * 16u, cq = (sg >> 1) * 32u;
    float qk[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qk[j][0] = qk[j][1] = qk[j][2] = qk[j][3] = 0.0f;
    const uint32_t qa_r = rq + (lane & 15u), qa_c = lane >> 4, kb_r = lane & 7u, kb_c = (lane >> 3) & 1u;
    for (uint32_t k8 = 0u; k8 < 16u; k8 += 2u) {
      uint32_t qa0, qa1, qa2, qa3;
      nc_ldmatrix_x4(qa0, qa1, qa2, qa3, &sm.s1.q[nc_swiz128(qa_r, k8 ^ qa_c)]);
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        uint32_t b0, b1;
        nc_ldmatrix_x2(b0, b1, &sm.s1.k[nc_swiz128(cq + nt * 8u + kb_r, k8 ^ kb_c)]);
        nc_mma_m16n8k16_bf16(qk[nt], qa0, qa1, qa2, qa3, b0, b1);
      }
    }
    const uint32_t qra = rq + gq, qrb = qra + 8u;
    const uint32_t pa = (qra < C_TOK) ? (3u * qra + 2u) : 0u, pb = (qrb < C_TOK) ? (3u * qrb + 2u) : 0u;
    const float qga = (qra < C_TOK) ? Gp[pa] : 0.0f, qgb = (qrb < C_TOK) ? Gp[pb] : 0.0f;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t j0 = cq + nt * 8u + 2u * tl, j1 = j0 + 1u;
      *reinterpret_cast<uint32_t*>(M_c + qra * C + j0) = nc_pack_bf2(
          (qra < C_TOK && j0 <= pa) ? (expf(qga - Gp[j0]) * qk[nt][0]) : 0.0f,
          (qra < C_TOK && j1 <= pa) ? (expf(qga - Gp[j1]) * qk[nt][1]) : 0.0f);
      *reinterpret_cast<uint32_t*>(M_c + qrb * C + j0) = nc_pack_bf2(
          (qrb < C_TOK && j0 <= pb) ? (expf(qgb - Gp[j0]) * qk[nt][2]) : 0.0f,
          (qrb < C_TOK && j1 <= pb) ? (expf(qgb - Gp[j1]) * qk[nt][3]) : 0.0f);
    }
    const uint32_t q_r = tid >> 4, q_c8 = tid & 15u;
#pragma unroll
    for (uint32_t ti = 0u; ti < 3u; ++ti) {
      const uint32_t tc = q_r + ti * 8u;
      if (tc < C_TOK) {
        const float eq = ExpG[3u * tc + 2u];
        const uint4 qv4 = sm.s1.q[nc_swiz128(tc, q_c8)];
        const float4 f0 = nc_bf16x4(make_uint2(qv4.x, qv4.y)), f1 = nc_bf16x4(make_uint2(qv4.z, qv4.w));
        const uint2 p0 = nc_pack_bf4(make_float4(f0.x * eq, f0.y * eq, f0.z * eq, f0.w * eq));
        const uint2 p1 = nc_pack_bf4(make_float4(f1.x * eq, f1.y * eq, f1.z * eq, f1.w * eq));
        *reinterpret_cast<uint4*>(Q_c + static_cast<uint64_t>(tc) * DK + (q_c8 << 3)) = make_uint4(p0.x, p0.y, p1.x, p1.y);
      }
    }
  }

  // 1B. Write KdT_c[128, 64] straight from sm.s1.k (zero K_c reread!) + compute KK = K @ K^T [64, 64] -> sm.s2.tm!
  {
    const float g_end = Gp[C - 1u];
    const uint32_t d_st = tid >> 4, t_st = (tid & 15u) << 2;
    const float ek0 = expf(g_end - Gp[t_st + 0u]), ek1 = expf(g_end - Gp[t_st + 1u]);
    const float ek2 = expf(g_end - Gp[t_st + 2u]), ek3 = expf(g_end - Gp[t_st + 3u]);
    const __nv_bfloat16* k_bf = reinterpret_cast<const __nv_bfloat16*>(sm.s1.k);
#pragma unroll
    for (uint32_t di = 0u; di < 16u; ++di) {
      const uint32_t d = d_st + di * 8u, dc8 = d >> 3, din = d & 7u;
      *reinterpret_cast<uint2*>(KdT_c + static_cast<uint64_t>(d) * C + t_st) = nc_pack_bf4(make_float4(
          __bfloat162float(k_bf[nc_swiz128(t_st + 0u, dc8) * 8u + din]) * ek0,
          __bfloat162float(k_bf[nc_swiz128(t_st + 1u, dc8) * 8u + din]) * ek1,
          __bfloat162float(k_bf[nc_swiz128(t_st + 2u, dc8) * 8u + din]) * ek2,
          __bfloat162float(k_bf[nc_swiz128(t_st + 3u, dc8) * 8u + din]) * ek3));
    }
  }
  {
    const uint32_t r0 = sg * 16u;
    float kk[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) kk[j][0] = kk[j][1] = kk[j][2] = kk[j][3] = 0.0f;
    const uint32_t ka_r = r0 + (lane & 15u), ka_c = lane >> 4, kb_r = lane & 7u, kb_c = (lane >> 3) & 1u;
    for (uint32_t k8 = 0u; k8 < 16u; k8 += 2u) {
      uint32_t ka0, ka1, ka2, ka3;
      nc_ldmatrix_x4(ka0, ka1, ka2, ka3, &sm.s1.k[nc_swiz128(ka_r, k8 ^ ka_c)]);
#pragma unroll
      for (uint32_t nt = 0u; nt < 8u; ++nt) {
        uint32_t b0, b1;
        nc_ldmatrix_x2(b0, b1, &sm.s1.k[nc_swiz128(nt * 8u + kb_r, k8 ^ kb_c)]);
        nc_mma_m16n8k16_bf16(kk[nt], ka0, ka1, ka2, ka3, b0, b1);
      }
    }
    __syncthreads();
    const uint32_t ra = r0 + gq, rb = ra + 8u;
    const float ga = Gp[ra], gb = Gp[rb], ba = Bt[ra], bb = Bt[rb];
#pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
      const uint32_t j0 = nt * 8u + 2u * tl, j1 = j0 + 1u;
      sm.s2.tm[ra * C + j0] = (j0 < ra) ? (ba * expf(ga - Gp[j0]) * kk[nt][0]) : ((j0 == ra) ? 1.0f : 0.0f);
      sm.s2.tm[ra * C + j1] = (j1 < ra) ? (ba * expf(ga - Gp[j1]) * kk[nt][1]) : ((j1 == ra) ? 1.0f : 0.0f);
      sm.s2.tm[rb * C + j0] = (j0 < rb) ? (bb * expf(gb - Gp[j0]) * kk[nt][2]) : ((j0 == rb) ? 1.0f : 0.0f);
      sm.s2.tm[rb * C + j1] = (j1 < rb) ? (bb * expf(gb - Gp[j1]) * kk[nt][3]) : ((j1 == rb) ? 1.0f : 0.0f);
    }
  }
  __syncthreads();

  // 2. Exact FP32 block-16 inversion T = (I + A)^-1 in sm.s2.tm[64][64].
  {
    const uint32_t b0 = sg * 16u;
    for (uint32_t i = 1u; i < 16u; ++i) {
      float val = 0.0f;
      if (lane < i) {
        float acc = 0.0f;
        for (uint32_t m = lane; m < i; ++m) acc = fmaf(sm.s2.tm[(b0 + i) * C + (b0 + m)], sm.s2.tm[(b0 + m) * C + (b0 + lane)], acc);
        val = -acc;
      }
      __syncwarp();
      if (lane < i) sm.s2.tm[(b0 + i) * C + (b0 + lane)] = val;
      __syncwarp();
    }
  }
  __syncthreads();
  {
    const uint32_t pair_id = sg >> 1, r_hi = (pair_id * 2u + 1u) * 16u, c_lo = (pair_id * 2u) * 16u;
    const uint32_t local_tid = (sg & 1u) * 32u + lane;
    float* Bsub = sm.s2.tmp + pair_id * 256u;
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
      const uint32_t idx = local_tid + k * 64u, ri = idx >> 4, ci = idx & 15u;
      float acc = 0.0f;
      for (uint32_t m = ci; m < 16u; ++m) acc = fmaf(sm.s2.tm[(r_hi + ri) * C + (c_lo + m)], sm.s2.tm[(c_lo + m) * C + (c_lo + ci)], acc);
      Bsub[idx] = acc;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
      const uint32_t idx = local_tid + k * 64u, ri = idx >> 4, ci = idx & 15u;
      float acc = 0.0f;
      for (uint32_t m = 0u; m <= ri; ++m) acc = fmaf(sm.s2.tm[(r_hi + ri) * C + (r_hi + m)], Bsub[m * 16u + ci], acc);
      sm.s2.tm[(r_hi + ri) * C + (c_lo + ci)] = -acc;
    }
  }
  __syncthreads();
  {
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
      const uint32_t idx = tid + k * 128u, ri = idx >> 5, ci = idx & 31u;
      float acc = 0.0f;
      for (uint32_t m = ci; m < 32u; ++m) acc = fmaf(sm.s2.tm[(32u + ri) * C + m], sm.s2.tm[m * C + ci], acc);
      sm.s2.tmp[idx] = acc;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
      const uint32_t idx = tid + k * 128u, ri = idx >> 5, ci = idx & 31u;
      float acc = 0.0f;
      for (uint32_t m = 0u; m <= ri; ++m) acc = fmaf(sm.s2.tm[(32u + ri) * C + (32u + m)], sm.s2.tmp[m * 32u + ci], acc);
      sm.s2.tm[(32u + ri) * C + ci] = -acc;
    }
  }
  __syncthreads();

  // 3. Stage T_bf ONCE into sm.s3.t_bf (swizzled), then 3 cooperative passes for W[:,0:64], W[:,64:128], U[:,0:64]!
  {
    uint4 t_pack[4];
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
      const uint32_t idx = tid + it * 128u, tr = idx >> 3, tc8 = idx & 7u;
      const float* tp = &sm.s2.tm[tr * C + (tc8 << 3)];
      const uint2 p0 = nc_pack_bf4(make_float4(tp[0], tp[1], tp[2], tp[3]));
      const uint2 p1 = nc_pack_bf4(make_float4(tp[4], tp[5], tp[6], tp[7]));
      t_pack[it] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
      const uint32_t idx = tid + it * 128u;
      sm.s3.t_bf[nc_swiz64(idx >> 3, idx & 7u)] = t_pack[it];
    }

    const uint32_t r0 = sg * 16u, ra = r0 + gq, rb = ra + 8u;
    const uint32_t a_r = r0 + (lane & 15u), a_c = lane >> 4;
    const uint32_t b_kr_off = (((lane >> 3) & 1u) << 3) + (lane & 7u), b_nc_off = lane >> 4;
#pragma unroll 1
    for (uint32_t pass = 0u; pass < 3u; ++pass) {
      const __nv_bfloat16* src = (pass == 0u) ? K_c : ((pass == 1u) ? (K_c + 64u) : V_c);
      const uint32_t src_ld = (pass < 2u) ? DK : DV;
      __nv_bfloat16* dst = (pass == 0u) ? W_c : ((pass == 1u) ? (W_c + 64u) : U_c);
#pragma unroll
      for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t idx = tid + it * 128u, br = idx >> 3, bc8 = idx & 7u;
        const float sc = (pass < 2u) ? (Bt[br] * ExpG[br]) : Bt[br];
        const uint4 v4 = *reinterpret_cast<const uint4*>(src + br * src_ld + (bc8 << 3));
        const float4 f0 = nc_bf16x4(make_uint2(v4.x, v4.y)), f1 = nc_bf16x4(make_uint2(v4.z, v4.w));
        const uint2 p0 = nc_pack_bf4(make_float4(f0.x * sc, f0.y * sc, f0.z * sc, f0.w * sc));
        const uint2 p1 = nc_pack_bf4(make_float4(f1.x * sc, f1.y * sc, f1.z * sc, f1.w * sc));
        sm.s3.b_sm[nc_swiz64(br, bc8)] = make_uint4(p0.x, p0.y, p1.x, p1.y);
      }
      __syncthreads();

      float acc[8][4];
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
      for (uint32_t k0 = 0u; k0 <= r0; k0 += 16u) {
        uint32_t a0, a1, a2, a3;
        nc_ldmatrix_x4(a0, a1, a2, a3, &sm.s3.t_bf[nc_swiz64(a_r, (k0 >> 3) ^ a_c)]);
        const uint32_t bk = k0 + b_kr_off;
#pragma unroll
        for (uint32_t np = 0u; np < 4u; ++np) {
          uint32_t b0, b1, b2, b3;
          nc_ldmatrix_x4_trans(b0, b1, b2, b3, &sm.s3.b_sm[nc_swiz64(bk, np * 2u + b_nc_off)]);
          nc_mma_m16n8k16_bf16(acc[np * 2u + 0u], a0, a1, a2, a3, b0, b1);
          nc_mma_m16n8k16_bf16(acc[np * 2u + 1u], a0, a1, a2, a3, b2, b3);
        }
      }
#pragma unroll
      for (uint32_t nt = 0u; nt < 8u; ++nt) {
        const uint32_t c0 = nt * 8u + 2u * tl;
        *reinterpret_cast<uint32_t*>(dst + ra * src_ld + c0) = nc_pack_bf2(acc[nt][0], acc[nt][1]);
        *reinterpret_cast<uint32_t*>(dst + rb * src_ld + c0) = nc_pack_bf2(acc[nt][2], acc[nt][3]);
      }
      if (pass < 2u) __syncthreads();
    }
  }
}

// Kernel 4C: Inter-chunk recurrence + gated output with FULL 48 KiB pipelined cp.async overlap + ldmatrix.x4.trans...
extern "C" __global__ void __launch_bounds__(128) nc_gdp_chunk_recur_mma(
    const __nv_bfloat16* qkvg,
    const uint8_t* SCR,
    float* __restrict__ gdp_u,
    GdpState base,
    GdpChunkArgs a) {
  constexpr uint32_t C = C_STEP;
  qmm_frag::grid_launch();
  const uint32_t sub = blockIdx.x, h = blockIdx.y;
  if (h >= H_NUM || sub >= 2u) return;
  const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, gq = lane >> 2, tl = lane & 3u;
  const uint32_t v0 = sub * 32u, q_pad = a.nc * C_QT, k_pad = a.nc * C;

  const __nv_bfloat16* Qd_h = reinterpret_cast<const __nv_bfloat16*>(SCR + a.off_q) + static_cast<uint64_t>(h) * q_pad * DK;
  const __nv_bfloat16* W_h = reinterpret_cast<const __nv_bfloat16*>(SCR + a.off_w) + static_cast<uint64_t>(h) * k_pad * DK;
  const __nv_bfloat16* U_h = reinterpret_cast<const __nv_bfloat16*>(SCR + a.off_u) + static_cast<uint64_t>(h) * k_pad * DV;
  const __nv_bfloat16* KdT_h = reinterpret_cast<const __nv_bfloat16*>(SCR + a.off_kdt) + static_cast<uint64_t>(h) * a.nc * DK * C;
  const __nv_bfloat16* M_h = reinterpret_cast<const __nv_bfloat16*>(SCR + a.off_m) + static_cast<uint64_t>(h) * a.nc * C_QT * C;
  const float* Gend_h = reinterpret_cast<const float*>(SCR + a.off_gend) + static_cast<uint64_t>(h) * a.nc;

  __shared__ union { uint4 Hb[DK * 4u]; uint4 Unet[C * 4u]; } hu;         //  8 KiB
  __shared__ uint4 sm_w[C * 16u];                                         // 16 KiB
  __shared__ uint4 sm_kdt[DK * 8u];                                       // 16 KiB
  __shared__ union { uint4 qd[C_QT * 16u]; uint4 m[C_QT * 8u]; } sm_qm;   //  8 KiB -> 48 KiB exact!
  uint32_t* Hb_bf2 = reinterpret_cast<uint32_t*>(hu.Hb);
  uint32_t* Unet_bf2 = reinterpret_cast<uint32_t*>(hu.Unet);

  float h_reg[2][4][4];
  const uint32_t dk0 = sg * 32u;
  float* S_head = base.S + (static_cast<uint64_t>(a.slot) * H_NUM + h) * (DV * DK);
  qmm_frag::grid_wait();
#pragma unroll
  for (uint32_t mt = 0u; mt < 2u; ++mt) {
    const uint32_t ka = dk0 + mt * 16u + gq, kb = ka + 8u;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t va = v0 + nt * 8u + 2u * tl;
      h_reg[mt][nt][0] = S_head[static_cast<uint64_t>(va + 0u) * DK + ka];
      h_reg[mt][nt][1] = S_head[static_cast<uint64_t>(va + 1u) * DK + ka];
      h_reg[mt][nt][2] = S_head[static_cast<uint64_t>(va + 0u) * DK + kb];
      h_reg[mt][nt][3] = S_head[static_cast<uint64_t>(va + 1u) * DK + kb];
    }
  }

  if (a.nc > 0u) {
    nc_cp128<8>(sm_w, W_h, tid);
    nc_cp128<4>(sm_qm.qd, Qd_h, tid);
    nc_cp_async_commit();
  }

  const uint32_t r_sg = sg * 16u, a_r_off = lane & 15u, a_c_off = lane >> 4;
  const uint32_t b_kr_off = (((lane >> 3) & 1u) << 3) + (lane & 7u), b_nc_off = lane >> 4;

  for (uint32_t ch = 0u; ch < a.nc; ++ch) {
    const __nv_bfloat16* U_c = U_h + static_cast<uint64_t>(ch) * C * DV;
    const __nv_bfloat16* KdT_c = KdT_h + static_cast<uint64_t>(ch) * DK * C;
    const __nv_bfloat16* M_c = M_h + static_cast<uint64_t>(ch) * C_QT * C;

#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
      const uint32_t ka = dk0 + mt * 16u + gq, kb = ka + 8u;
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        Hb_bf2[nc_swiz32_t(ka, nt) * 4u + tl] = nc_pack_bf2(h_reg[mt][nt][0], h_reg[mt][nt][1]);
        Hb_bf2[nc_swiz32_t(kb, nt) * 4u + tl] = nc_pack_bf2(h_reg[mt][nt][2], h_reg[mt][nt][3]);
      }
    }
    nc_cp_async_wait<0>();
    __syncthreads();

    nc_cp64<8>(sm_kdt, KdT_c, tid);
    nc_cp_async_commit();

    float u_acc[4][4], o_acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      u_acc[nt][0] = u_acc[nt][1] = u_acc[nt][2] = u_acc[nt][3] = 0.0f;
      o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }
    for (uint32_t k8 = 0u; k8 < 16u; k8 += 2u) {
      uint32_t wa0, wa1, wa2, wa3, qa0 = 0u, qa1 = 0u, qa2 = 0u, qa3 = 0u;
      nc_ldmatrix_x4(wa0, wa1, wa2, wa3, &sm_w[nc_swiz128(r_sg + a_r_off, k8 ^ a_c_off)]);
      if (sg < 2u) nc_ldmatrix_x4(qa0, qa1, qa2, qa3, &sm_qm.qd[nc_swiz128(r_sg + a_r_off, k8 ^ a_c_off)]);
      const uint32_t bk = (k8 << 3) + b_kr_off;
#pragma unroll
      for (uint32_t np = 0u; np < 2u; ++np) {
        uint32_t b0, b1, b2, b3;
        nc_ldmatrix_x4_trans(b0, b1, b2, b3, &hu.Hb[nc_swiz32_t(bk, np * 2u + b_nc_off)]);
        nc_mma_m16n8k16_bf16(u_acc[np * 2u + 0u], wa0, wa1, wa2, wa3, b0, b1);
        nc_mma_m16n8k16_bf16(u_acc[np * 2u + 1u], wa0, wa1, wa2, wa3, b2, b3);
        if (sg < 2u) {
          nc_mma_m16n8k16_bf16(o_acc[np * 2u + 0u], qa0, qa1, qa2, qa3, b0, b1);
          nc_mma_m16n8k16_bf16(o_acc[np * 2u + 1u], qa0, qa1, qa2, qa3, b2, b3);
        }
      }
    }
    __syncthreads();

    nc_cp64<2>(sm_qm.m, M_c, tid);
    nc_cp_async_commit();
    const bool has_next = (ch + 1u < a.nc);
    if (has_next) {
      nc_cp128<8>(sm_w, W_h + static_cast<uint64_t>(ch + 1u) * C * DK, tid);
      nc_cp_async_commit();
    }

    {
      const uint32_t ra = r_sg + gq, rb = ra + 8u;
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t c0 = nt * 8u + 2u * tl;
        const uint32_t ua = *reinterpret_cast<const uint32_t*>(U_c + ra * DV + v0 + c0);
        const uint32_t ub = *reinterpret_cast<const uint32_t*>(U_c + rb * DV + v0 + c0);
        const __nv_bfloat162 va = *reinterpret_cast<const __nv_bfloat162*>(&ua);
        const __nv_bfloat162 vb = *reinterpret_cast<const __nv_bfloat162*>(&ub);
        Unet_bf2[nc_swiz32_t(ra, nt) * 4u + tl] = nc_pack_bf2(__bfloat162float(va.x) - u_acc[nt][0], __bfloat162float(va.y) - u_acc[nt][1]);
        Unet_bf2[nc_swiz32_t(rb, nt) * 4u + tl] = nc_pack_bf2(__bfloat162float(vb.x) - u_acc[nt][2], __bfloat162float(vb.y) - u_acc[nt][3]);
      }
    }
    if (has_next) nc_cp_async_wait<1>(); else nc_cp_async_wait<0>();
    __syncthreads();

    if (sg < 2u) {
      const uint32_t t8_lim = (sg == 0u) ? 6u : 8u;
      for (uint32_t t8 = 0u; t8 < t8_lim; t8 += 2u) {
        uint32_t ma0, ma1, ma2, ma3;
        nc_ldmatrix_x4(ma0, ma1, ma2, ma3, &sm_qm.m[nc_swiz64(r_sg + a_r_off, t8 ^ a_c_off)]);
        const uint32_t bt = (t8 << 3) + b_kr_off;
#pragma unroll
        for (uint32_t np = 0u; np < 2u; ++np) {
          uint32_t b0, b1, b2, b3;
          nc_ldmatrix_x4_trans(b0, b1, b2, b3, &hu.Unet[nc_swiz32_t(bt, np * 2u + b_nc_off)]);
          nc_mma_m16n8k16_bf16(o_acc[np * 2u + 0u], ma0, ma1, ma2, ma3, b0, b1);
          nc_mma_m16n8k16_bf16(o_acc[np * 2u + 1u], ma0, ma1, ma2, ma3, b2, b3);
        }
      }
      auto store_u = [&](uint32_t rr, uint32_t oi) {
        if (rr < C_TOK) {
          const uint32_t tok = ch * C_TOK + rr;
          if (tok < a.rows) {
            const __nv_bfloat16* gp = qkvg + static_cast<uint64_t>(tok) * QKVG_STRIDE + G_OFF + h * DV + v0;
            float* up = gdp_u + static_cast<uint64_t>(tok) * (H_NUM * DV) + h * DV + v0;
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
              const uint32_t c0 = nt * 8u + 2u * tl;
              const uint32_t g2 = *reinterpret_cast<const uint32_t*>(gp + c0);
              const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(&g2);
              *reinterpret_cast<float2*>(up + c0) = make_float2(
                  nc_bf16_round(o_acc[nt][oi]) * nc_silu(__bfloat162float(gv.x)),
                  nc_bf16_round(o_acc[nt][oi + 1u]) * nc_silu(__bfloat162float(gv.y)));
            }
          }
        }
      };
      store_u(r_sg + gq, 0u);
      store_u(r_sg + gq + 8u, 2u);
    }

    const float g_end = Gend_h[ch];
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        h_reg[mt][nt][0] *= g_end; h_reg[mt][nt][1] *= g_end;
        h_reg[mt][nt][2] *= g_end; h_reg[mt][nt][3] *= g_end;
      }
    }
    for (uint32_t t8 = 0u; t8 < 8u; t8 += 2u) {
      uint32_t k0a0, k0a1, k0a2, k0a3, k1a0, k1a1, k1a2, k1a3;
      nc_ldmatrix_x4(k0a0, k0a1, k0a2, k0a3, &sm_kdt[nc_swiz64(dk0 + a_r_off, t8 ^ a_c_off)]);
      nc_ldmatrix_x4(k1a0, k1a1, k1a2, k1a3, &sm_kdt[nc_swiz64(dk0 + 16u + a_r_off, t8 ^ a_c_off)]);
      const uint32_t bt = (t8 << 3) + b_kr_off;
#pragma unroll
      for (uint32_t np = 0u; np < 2u; ++np) {
        uint32_t b0, b1, b2, b3;
        nc_ldmatrix_x4_trans(b0, b1, b2, b3, &hu.Unet[nc_swiz32_t(bt, np * 2u + b_nc_off)]);
        nc_mma_m16n8k16_bf16(h_reg[0][np * 2u + 0u], k0a0, k0a1, k0a2, k0a3, b0, b1);
        nc_mma_m16n8k16_bf16(h_reg[1][np * 2u + 0u], k1a0, k1a1, k1a2, k1a3, b0, b1);
        nc_mma_m16n8k16_bf16(h_reg[0][np * 2u + 1u], k0a0, k0a1, k0a2, k0a3, b2, b3);
        nc_mma_m16n8k16_bf16(h_reg[1][np * 2u + 1u], k1a0, k1a1, k1a2, k1a3, b2, b3);
      }
    }
    __syncthreads();
    if (has_next) {
      nc_cp128<4>(sm_qm.qd, Qd_h + static_cast<uint64_t>(ch + 1u) * C_QT * DK, tid);
      nc_cp_async_commit();
    }
  }

#pragma unroll
  for (uint32_t mt = 0u; mt < 2u; ++mt) {
    const uint32_t ka = dk0 + mt * 16u + gq, kb = ka + 8u;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t va = v0 + nt * 8u + 2u * tl;
      S_head[static_cast<uint64_t>(va + 0u) * DK + ka] = h_reg[mt][nt][0];
      S_head[static_cast<uint64_t>(va + 1u) * DK + ka] = h_reg[mt][nt][1];
      S_head[static_cast<uint64_t>(va + 0u) * DK + kb] = h_reg[mt][nt][2];
      S_head[static_cast<uint64_t>(va + 1u) * DK + kb] = h_reg[mt][nt][3];
    }
  }
  if (sub == 0u) {
    __nv_bfloat16* conv_head = base.conv + (static_cast<uint64_t>(a.slot) * H_NUM + h) * (3u * HEAD_CH);
    for (uint32_t lc = tid; lc < HEAD_CH; lc += 128u) {
      uint32_t cq;
      if (lc < DK) cq = Q_OFF + h * DK + lc;
      else if (lc < DK + NH * DK) cq = K_OFF + h * (NH * DK) + (lc - DK);
      else cq = V_OFF + h * (NH * DV) + (lc - DK - NH * DK);
      conv_head[0u * HEAD_CH + lc] = qkvg[static_cast<uint64_t>(a.rows - 3u) * QKVG_STRIDE + cq];
      conv_head[1u * HEAD_CH + lc] = qkvg[static_cast<uint64_t>(a.rows - 2u) * QKVG_STRIDE + cq];
      conv_head[2u * HEAD_CH + lc] = qkvg[static_cast<uint64_t>(a.rows - 1u) * QKVG_STRIDE + cq];
    }
  }
}
