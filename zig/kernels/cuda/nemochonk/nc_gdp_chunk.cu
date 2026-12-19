#include "nc_gdp_common.cuh"

extern "C" __global__ void __launch_bounds__(128) nc_gdp_chunk_wy(
    uint8_t* __restrict__ SCR,
    GdpChunkArgs a) {
  constexpr uint32_t C = C_STEP;
  const uint32_t h = blockIdx.x, ch = blockIdx.y;
  if (h >= H_NUM || ch >= a.nc) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;

  const uint32_t q_pad = a.nc * C_QT;
  const uint32_t k_pad = a.nc * C;
  const uint64_t k_base = static_cast<uint64_t>(h) * k_pad + static_cast<uint64_t>(ch) * C;
  const uint64_t q_base = static_cast<uint64_t>(h) * q_pad + static_cast<uint64_t>(ch) * C_QT;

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

  __shared__ float Tm[C * C];      // 16 KB
  __shared__ float Tmp[32u * 32u]; // 4 KB
  __shared__ float Gp[C];
  __shared__ float Bt[C];
  __shared__ float ExpG[C];

  if (tid < C) { Gp[tid] = LG_c[tid]; Bt[tid] = BT_c[tid]; }
  __syncthreads();
  if (tid == 0u) {
    float acc = 0.0f;
    for (uint32_t i = 0u; i < C; ++i) { acc += Gp[i]; Gp[i] = acc; }
    Gend_buf[static_cast<uint64_t>(h) * a.nc + ch] = expf(acc);
  }
  __syncthreads();
  if (tid < C) ExpG[tid] = expf(Gp[tid]);
  __syncthreads();

  // 1. KK = K @ K^T [64, 64] and QK = Q @ K^T [32, 64] via MMA m16n8k16!
  {
    const uint32_t r0 = sg * 16u;
    const uint32_t rq = (sg & 1u) * 16u;
    const uint32_t cq = (sg >> 1) * 32u;
    float kk[8][4];
    float qk[4][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) kk[j][0] = kk[j][1] = kk[j][2] = kk[j][3] = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) qk[j][0] = qk[j][1] = qk[j][2] = qk[j][3] = 0.0f;

    for (uint32_t k0 = 0u; k0 < DK; k0 += 16u) {
      const uint32_t ka0 = *reinterpret_cast<const uint32_t*>(K_c + (r0 + gq) * DK + k0 + 2u * tl);
      const uint32_t ka1 = *reinterpret_cast<const uint32_t*>(K_c + (r0 + gq + 8u) * DK + k0 + 2u * tl);
      const uint32_t ka2 = *reinterpret_cast<const uint32_t*>(K_c + (r0 + gq) * DK + k0 + 8u + 2u * tl);
      const uint32_t ka3 = *reinterpret_cast<const uint32_t*>(K_c + (r0 + gq + 8u) * DK + k0 + 8u + 2u * tl);
      const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(Q_c + (rq + gq) * DK + k0 + 2u * tl);
      const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(Q_c + (rq + gq + 8u) * DK + k0 + 2u * tl);
      const uint32_t qa2 = *reinterpret_cast<const uint32_t*>(Q_c + (rq + gq) * DK + k0 + 8u + 2u * tl);
      const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(Q_c + (rq + gq + 8u) * DK + k0 + 8u + 2u * tl);
#pragma unroll
      for (uint32_t nt = 0u; nt < 8u; ++nt) {
        const uint32_t c_row = nt * 8u + gq;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(K_c + c_row * DK + k0 + 2u * tl);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(K_c + c_row * DK + k0 + 8u + 2u * tl);
        nc_mma_m16n8k16_bf16(kk[nt], ka0, ka1, ka2, ka3, b0, b1);
        if ((sg < 2u && nt < 4u) || (sg >= 2u && nt >= 4u)) {
          nc_mma_m16n8k16_bf16(qk[nt & 3u], qa0, qa1, qa2, qa3, b0, b1);
        }
      }
    }

    const uint32_t ra = r0 + gq, rb = ra + 8u;
    const float ga = Gp[ra], gb = Gp[rb], ba = Bt[ra], bb = Bt[rb];
#pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
      const uint32_t j0 = nt * 8u + 2u * tl;
      const uint32_t j1 = j0 + 1u;
      Tm[ra * C + j0] = (j0 < ra) ? (ba * expf(ga - Gp[j0]) * kk[nt][0]) : ((j0 == ra) ? 1.0f : 0.0f);
      Tm[ra * C + j1] = (j1 < ra) ? (ba * expf(ga - Gp[j1]) * kk[nt][1]) : ((j1 == ra) ? 1.0f : 0.0f);
      Tm[rb * C + j0] = (j0 < rb) ? (bb * expf(gb - Gp[j0]) * kk[nt][2]) : ((j0 == rb) ? 1.0f : 0.0f);
      Tm[rb * C + j1] = (j1 < rb) ? (bb * expf(gb - Gp[j1]) * kk[nt][3]) : ((j1 == rb) ? 1.0f : 0.0f);
    }

    // Write M_c[32, 64] with 3-Householder causal mask j <= 3*tc + 2!
    const uint32_t qra = rq + gq, qrb = qra + 8u;
    const uint32_t pa = (qra < C_TOK) ? (3u * qra + 2u) : 0u;
    const uint32_t pb = (qrb < C_TOK) ? (3u * qrb + 2u) : 0u;
    const float qga = (qra < C_TOK) ? Gp[pa] : 0.0f;
    const float qgb = (qrb < C_TOK) ? Gp[pb] : 0.0f;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t j0 = cq + nt * 8u + 2u * tl;
      const uint32_t j1 = j0 + 1u;
      M_c[qra * C + j0] = __float2bfloat16((qra < C_TOK && j0 <= pa) ? (expf(qga - Gp[j0]) * qk[nt][0]) : 0.0f);
      M_c[qra * C + j1] = __float2bfloat16((qra < C_TOK && j1 <= pa) ? (expf(qga - Gp[j1]) * qk[nt][1]) : 0.0f);
      M_c[qrb * C + j0] = __float2bfloat16((qrb < C_TOK && j0 <= pb) ? (expf(qgb - Gp[j0]) * qk[nt][2]) : 0.0f);
      M_c[qrb * C + j1] = __float2bfloat16((qrb < C_TOK && j1 <= pb) ? (expf(qgb - Gp[j1]) * qk[nt][3]) : 0.0f);
    }
  }
  __syncthreads();

  // 2. Exact FP32 block-16 inversion T = (I + A)^-1 in Tm[64][64].
  {
    const uint32_t b0 = sg * 16u;
    for (uint32_t i = 1u; i < 16u; ++i) {
      float val = 0.0f;
      if (lane < i) {
        float acc = 0.0f;
        for (uint32_t m = lane; m < i; ++m) acc = fmaf(Tm[(b0 + i) * C + (b0 + m)], Tm[(b0 + m) * C + (b0 + lane)], acc);
        val = -acc;
      }
      __syncwarp();
      if (lane < i) Tm[(b0 + i) * C + (b0 + lane)] = val;
      __syncwarp();
    }
  }
  __syncthreads();
  {
    const uint32_t pair_id = sg >> 1;
    const uint32_t r_hi = (pair_id * 2u + 1u) * 16u;
    const uint32_t c_lo = (pair_id * 2u) * 16u;
    const uint32_t local_tid = (sg & 1u) * 32u + lane;
    float* Bsub = Tmp + pair_id * 256u;
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
      const uint32_t idx = local_tid + k * 64u;
      const uint32_t ri = idx >> 4, ci = idx & 15u;
      float acc = 0.0f;
      for (uint32_t m = ci; m < 16u; ++m) acc = fmaf(Tm[(r_hi + ri) * C + (c_lo + m)], Tm[(c_lo + m) * C + (c_lo + ci)], acc);
      Bsub[idx] = acc;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
      const uint32_t idx = local_tid + k * 64u;
      const uint32_t ri = idx >> 4, ci = idx & 15u;
      float acc = 0.0f;
      for (uint32_t m = 0u; m <= ri; ++m) acc = fmaf(Tm[(r_hi + ri) * C + (r_hi + m)], Bsub[m * 16u + ci], acc);
      Tm[(r_hi + ri) * C + (c_lo + ci)] = -acc;
    }
  }
  __syncthreads();
  {
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
      const uint32_t idx = tid + k * 128u;
      const uint32_t ri = idx >> 5, ci = idx & 31u;
      float acc = 0.0f;
      for (uint32_t m = ci; m < 32u; ++m) acc = fmaf(Tm[(32u + ri) * C + m], Tm[m * C + ci], acc);
      Tmp[idx] = acc;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
      const uint32_t idx = tid + k * 128u;
      const uint32_t ri = idx >> 5, ci = idx & 31u;
      float acc = 0.0f;
      for (uint32_t m = 0u; m <= ri; ++m) acc = fmaf(Tm[(32u + ri) * C + (32u + m)], Tmp[m * 32u + ci], acc);
      Tm[(32u + ri) * C + ci] = -acc;
    }
  }
  __syncthreads();

  // 3. W = T @ (beta * exp(G) * K) [64, 128] and U = T @ (beta * V) [64, 64] via MMA m16n8k16!
  {
    const uint32_t r0 = sg * 16u;
    const uint32_t ra = r0 + gq, rb = ra + 8u;
    for (uint32_t n0 = 0u; n0 < DK; n0 += 32u) {
      float acc_w[4][4];
      float acc_u[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc_w[j][0] = acc_w[j][1] = acc_w[j][2] = acc_w[j][3] = 0.0f;
        acc_u[j][0] = acc_u[j][1] = acc_u[j][2] = acc_u[j][3] = 0.0f;
      }

      for (uint32_t k0 = 0u; k0 <= r0; k0 += 16u) {
        const uint32_t a0 = nc_pack_bf2(Tm[ra * C + k0 + 2u * tl], Tm[ra * C + k0 + 2u * tl + 1u]);
        const uint32_t a1 = nc_pack_bf2(Tm[rb * C + k0 + 2u * tl], Tm[rb * C + k0 + 2u * tl + 1u]);
        const uint32_t a2 = nc_pack_bf2(Tm[ra * C + k0 + 8u + 2u * tl], Tm[ra * C + k0 + 8u + 2u * tl + 1u]);
        const uint32_t a3 = nc_pack_bf2(Tm[rb * C + k0 + 8u + 2u * tl], Tm[rb * C + k0 + 8u + 2u * tl + 1u]);

        const uint32_t kr0 = k0 + 2u * tl, kr1 = kr0 + 1u;
        const uint32_t kr2 = kr0 + 8u, kr3 = kr2 + 1u;
        const float bw0 = Bt[kr0] * ExpG[kr0], bw1 = Bt[kr1] * ExpG[kr1];
        const float bw2 = Bt[kr2] * ExpG[kr2], bw3 = Bt[kr3] * ExpG[kr3];
#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
          const uint32_t col = n0 + nt * 8u + gq;
          const uint32_t b0 = nc_pack_bf2(__bfloat162float(K_c[kr0 * DK + col]) * bw0,
                                          __bfloat162float(K_c[kr1 * DK + col]) * bw1);
          const uint32_t b1 = nc_pack_bf2(__bfloat162float(K_c[kr2 * DK + col]) * bw2,
                                          __bfloat162float(K_c[kr3 * DK + col]) * bw3);
          nc_mma_m16n8k16_bf16(acc_w[nt], a0, a1, a2, a3, b0, b1);
        }
        if (n0 < DV) {
          const float bu0 = Bt[kr0], bu1 = Bt[kr1], bu2 = Bt[kr2], bu3 = Bt[kr3];
#pragma unroll
          for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t col = n0 + nt * 8u + gq;
            const uint32_t b0 = nc_pack_bf2(__bfloat162float(V_c[kr0 * DV + col]) * bu0,
                                            __bfloat162float(V_c[kr1 * DV + col]) * bu1);
            const uint32_t b1 = nc_pack_bf2(__bfloat162float(V_c[kr2 * DV + col]) * bu2,
                                            __bfloat162float(V_c[kr3 * DV + col]) * bu3);
            nc_mma_m16n8k16_bf16(acc_u[nt], a0, a1, a2, a3, b0, b1);
          }
        }
      }

#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t c0 = n0 + nt * 8u + 2u * tl;
        W_c[ra * DK + c0 + 0u] = __float2bfloat16(acc_w[nt][0]);
        W_c[ra * DK + c0 + 1u] = __float2bfloat16(acc_w[nt][1]);
        W_c[rb * DK + c0 + 0u] = __float2bfloat16(acc_w[nt][2]);
        W_c[rb * DK + c0 + 1u] = __float2bfloat16(acc_w[nt][3]);
        if (n0 < DV) {
          U_c[ra * DV + c0 + 0u] = __float2bfloat16(acc_u[nt][0]);
          U_c[ra * DV + c0 + 1u] = __float2bfloat16(acc_u[nt][1]);
          U_c[rb * DV + c0 + 0u] = __float2bfloat16(acc_u[nt][2]);
          U_c[rb * DV + c0 + 1u] = __float2bfloat16(acc_u[nt][3]);
        }
      }
    }
  }

  // 4. Scale Q_c[tc] by ExpG[3*tc+2] in-place, and write transposed KdT_c[128, 64] = exp(g_end - G[p]) * K[p]^T.
  const float g_end = Gp[C - 1u];
  __syncthreads();
  __nv_bfloat16* Ktg = reinterpret_cast<__nv_bfloat16*>(Tm);
  const uint32_t q_r = tid >> 5;
  const uint32_t q_c = (tid & 31u) << 2;
#pragma unroll
  for (uint32_t ti = 0u; ti < 8u; ++ti) {
    const uint32_t tc = q_r + ti * 4u;
    if (tc < C_TOK) {
      const float eq = ExpG[3u * tc + 2u];
      uint2* qp = reinterpret_cast<uint2*>(Q_c + static_cast<uint64_t>(tc) * DK + q_c);
      const float4 qv = nc_bf16x4(*qp);
      *qp = nc_pack_bf4(make_float4(qv.x * eq, qv.y * eq, qv.z * eq, qv.w * eq));
    }
  }
#pragma unroll
  for (uint32_t half_d = 0u; half_d < 2u; ++half_d) {
    const uint32_t d0 = half_d * 64u;
    const uint32_t r_ld = tid >> 4;
    const uint32_t c_ld = (tid & 15u) << 2;
#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
      const uint32_t p = r_ld + ti * 8u;
      const float ek = expf(g_end - Gp[p]);
      const float4 kv = nc_bf16x4(*reinterpret_cast<const uint2*>(K_c + static_cast<uint64_t>(p) * DK + d0 + c_ld));
      *reinterpret_cast<uint2*>(Ktg + p * 68u + c_ld) = nc_pack_bf4(make_float4(kv.x * ek, kv.y * ek, kv.z * ek, kv.w * ek));
    }
    __syncthreads();
    const uint32_t d_st = tid >> 4;
    const uint32_t t_st = (tid & 15u) << 2;
#pragma unroll
    for (uint32_t di = 0u; di < 8u; ++di) {
      const uint32_t d = d_st + di * 8u;
      __nv_bfloat16* dst = KdT_c + static_cast<uint64_t>(d0 + d) * C + t_st;
      dst[0] = Ktg[(t_st + 0u) * 68u + d];
      dst[1] = Ktg[(t_st + 1u) * 68u + d];
      dst[2] = Ktg[(t_st + 2u) * 68u + d];
      dst[3] = Ktg[(t_st + 3u) * 68u + d];
    }
    __syncthreads();
  }
}

// Kernel 4C: Inter-chunk recurrence + gated output on Blackwell Tensor Cores + race-free conv tail update! Grid: (2
extern "C" __global__ void __launch_bounds__(128) nc_gdp_chunk_recur_mma(
    const __nv_bfloat16* __restrict__ qkvg,
    const uint8_t* __restrict__ SCR,
    float* __restrict__ gdp_u,
    GdpState base,
    GdpChunkArgs a) {
  constexpr uint32_t C = C_STEP, LD = 36u;
  const uint32_t sub = blockIdx.x, h = blockIdx.y;
  if (h >= H_NUM || sub >= 2u) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;
  const uint32_t v0 = sub * 32u;
  const uint32_t q_pad = a.nc * C_QT;
  const uint32_t k_pad = a.nc * C;

  const __nv_bfloat16* Qd_h = reinterpret_cast<const __nv_bfloat16*>(SCR + a.off_q) + static_cast<uint64_t>(h) * q_pad * DK;
  const __nv_bfloat16* W_h = reinterpret_cast<const __nv_bfloat16*>(SCR + a.off_w) + static_cast<uint64_t>(h) * k_pad * DK;
  const __nv_bfloat16* U_h = reinterpret_cast<const __nv_bfloat16*>(SCR + a.off_u) + static_cast<uint64_t>(h) * k_pad * DV;
  const __nv_bfloat16* KdT_h = reinterpret_cast<const __nv_bfloat16*>(SCR + a.off_kdt) + static_cast<uint64_t>(h) * a.nc * DK * C;
  const __nv_bfloat16* M_h = reinterpret_cast<const __nv_bfloat16*>(SCR + a.off_m) + static_cast<uint64_t>(h) * a.nc * C_QT * C;
  const float* Gend_h = reinterpret_cast<const float*>(SCR + a.off_gend) + static_cast<uint64_t>(h) * a.nc;

  __shared__ __nv_bfloat16 Hb[DK * LD];  // 9.2 KB
  __shared__ __nv_bfloat16 Unet[C * LD]; // 4.6 KB

  // Each warp owns 32 K-rows (dk0 = sg*32, 2 MMA M-tiles) x 32 V-cols (4 MMA N-tiles).
  float h_reg[2][4][4];
  const uint32_t dk0 = sg * 32u;
  float* S_head = base.S + (static_cast<uint64_t>(a.slot) * H_NUM + h) * (DV * DK);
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

  const uint32_t r_sg = sg * 16u;
  for (uint32_t ch = 0u; ch < a.nc; ++ch) {
    // Stage H_sub[128, 32] into shared memory Hb.
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
      const uint32_t ka = dk0 + mt * 16u + gq, kb = ka + 8u;
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t va = nt * 8u + 2u * tl;
        Hb[ka * LD + va + 0u] = __float2bfloat16(h_reg[mt][nt][0]);
        Hb[ka * LD + va + 1u] = __float2bfloat16(h_reg[mt][nt][1]);
        Hb[kb * LD + va + 0u] = __float2bfloat16(h_reg[mt][nt][2]);
        Hb[kb * LD + va + 1u] = __float2bfloat16(h_reg[mt][nt][3]);
      }
    }
    __syncthreads();

    const __nv_bfloat16* W_c = W_h + static_cast<uint64_t>(ch) * C * DK;
    const __nv_bfloat16* U_c = U_h + static_cast<uint64_t>(ch) * C * DV;
    const __nv_bfloat16* Qd_c = Qd_h + static_cast<uint64_t>(ch) * C_QT * DK;
    const __nv_bfloat16* KdT_c = KdT_h + static_cast<uint64_t>(ch) * DK * C;
    const __nv_bfloat16* M_c = M_h + static_cast<uint64_t>(ch) * C_QT * C;

    float u_acc[4][4], o_acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      u_acc[nt][0] = u_acc[nt][1] = u_acc[nt][2] = u_acc[nt][3] = 0.0f;
      o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < DK; k0 += 16u) {
      const uint32_t wa0 = *reinterpret_cast<const uint32_t*>(W_c + (r_sg + gq) * DK + k0 + 2u * tl);
      const uint32_t wa1 = *reinterpret_cast<const uint32_t*>(W_c + (r_sg + gq + 8u) * DK + k0 + 2u * tl);
      const uint32_t wa2 = *reinterpret_cast<const uint32_t*>(W_c + (r_sg + gq) * DK + k0 + 8u + 2u * tl);
      const uint32_t wa3 = *reinterpret_cast<const uint32_t*>(W_c + (r_sg + gq + 8u) * DK + k0 + 8u + 2u * tl);
      uint32_t qa0 = 0u, qa1 = 0u, qa2 = 0u, qa3 = 0u;
      if (sg < 2u) {
        qa0 = *reinterpret_cast<const uint32_t*>(Qd_c + (r_sg + gq) * DK + k0 + 2u * tl);
        qa1 = *reinterpret_cast<const uint32_t*>(Qd_c + (r_sg + gq + 8u) * DK + k0 + 2u * tl);
        qa2 = *reinterpret_cast<const uint32_t*>(Qd_c + (r_sg + gq) * DK + k0 + 8u + 2u * tl);
        qa3 = *reinterpret_cast<const uint32_t*>(Qd_c + (r_sg + gq + 8u) * DK + k0 + 8u + 2u * tl);
      }
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t col = nt * 8u + gq;
        const uint32_t kr0 = k0 + 2u * tl;
        const uint32_t b0 = nc_pack_bf2_raw(Hb[kr0 * LD + col], Hb[(kr0 + 1u) * LD + col]);
        const uint32_t b1 = nc_pack_bf2_raw(Hb[(kr0 + 8u) * LD + col], Hb[(kr0 + 9u) * LD + col]);
        nc_mma_m16n8k16_bf16(u_acc[nt], wa0, wa1, wa2, wa3, b0, b1);
        if (sg < 2u) nc_mma_m16n8k16_bf16(o_acc[nt], qa0, qa1, qa2, qa3, b0, b1);
      }
    }

    // Store Unet = U_c - W_c @ Hb into shared memory.
    {
      const uint32_t ra = r_sg + gq, rb = ra + 8u;
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t c0 = nt * 8u + 2u * tl;
        Unet[ra * LD + c0 + 0u] = __float2bfloat16(__bfloat162float(U_c[ra * DV + v0 + c0 + 0u]) - u_acc[nt][0]);
        Unet[ra * LD + c0 + 1u] = __float2bfloat16(__bfloat162float(U_c[ra * DV + v0 + c0 + 1u]) - u_acc[nt][1]);
        Unet[rb * LD + c0 + 0u] = __float2bfloat16(__bfloat162float(U_c[rb * DV + v0 + c0 + 0u]) - u_acc[nt][2]);
        Unet[rb * LD + c0 + 1u] = __float2bfloat16(__bfloat162float(U_c[rb * DV + v0 + c0 + 1u]) - u_acc[nt][3]);
      }
    }
    __syncthreads();

    // O_sub += M_c @ Unet (for SG 0, 1), then apply SiLU output gate -> gdp_u.
    if (sg < 2u) {
      const uint32_t t_lim = (sg == 0u) ? 48u : 64u;
      for (uint32_t t0 = 0u; t0 < t_lim; t0 += 16u) {
        const uint32_t ma0 = *reinterpret_cast<const uint32_t*>(M_c + (r_sg + gq) * C + t0 + 2u * tl);
        const uint32_t ma1 = *reinterpret_cast<const uint32_t*>(M_c + (r_sg + gq + 8u) * C + t0 + 2u * tl);
        const uint32_t ma2 = *reinterpret_cast<const uint32_t*>(M_c + (r_sg + gq) * C + t0 + 8u + 2u * tl);
        const uint32_t ma3 = *reinterpret_cast<const uint32_t*>(M_c + (r_sg + gq + 8u) * C + t0 + 8u + 2u * tl);
#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
          const uint32_t col = nt * 8u + gq;
          const uint32_t tr0 = t0 + 2u * tl;
          const uint32_t b0 = nc_pack_bf2_raw(Unet[tr0 * LD + col], Unet[(tr0 + 1u) * LD + col]);
          const uint32_t b1 = nc_pack_bf2_raw(Unet[(tr0 + 8u) * LD + col], Unet[(tr0 + 9u) * LD + col]);
          nc_mma_m16n8k16_bf16(o_acc[nt], ma0, ma1, ma2, ma3, b0, b1);
        }
      }
      const uint32_t ra = r_sg + gq, rb = ra + 8u;
      if (ra < C_TOK) {
        const uint32_t tok = ch * C_TOK + ra;
        if (tok < a.rows) {
          const __nv_bfloat16* gp = qkvg + static_cast<uint64_t>(tok) * QKVG_STRIDE + G_OFF + h * DV;
          float* up = gdp_u + static_cast<uint64_t>(tok) * (H_NUM * DV) + h * DV;
#pragma unroll
          for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t c0 = v0 + nt * 8u + 2u * tl;
            up[c0 + 0u] = nc_bf16_round(o_acc[nt][0]) * nc_silu(__bfloat162float(gp[c0 + 0u]));
            up[c0 + 1u] = nc_bf16_round(o_acc[nt][1]) * nc_silu(__bfloat162float(gp[c0 + 1u]));
          }
        }
      }
      if (rb < C_TOK) {
        const uint32_t tok = ch * C_TOK + rb;
        if (tok < a.rows) {
          const __nv_bfloat16* gp = qkvg + static_cast<uint64_t>(tok) * QKVG_STRIDE + G_OFF + h * DV;
          float* up = gdp_u + static_cast<uint64_t>(tok) * (H_NUM * DV) + h * DV;
#pragma unroll
          for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t c0 = v0 + nt * 8u + 2u * tl;
            up[c0 + 0u] = nc_bf16_round(o_acc[nt][2]) * nc_silu(__bfloat162float(gp[c0 + 0u]));
            up[c0 + 1u] = nc_bf16_round(o_acc[nt][3]) * nc_silu(__bfloat162float(gp[c0 + 1u]));
          }
        }
      }
    }

    // H_sub = g_end * H_sub + KdT_c @ Unet ([128, 32] in FP32 registers).
    const float g_end = Gend_h[ch];
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        h_reg[mt][nt][0] *= g_end; h_reg[mt][nt][1] *= g_end;
        h_reg[mt][nt][2] *= g_end; h_reg[mt][nt][3] *= g_end;
      }
    }
    for (uint32_t t0 = 0u; t0 < C; t0 += 16u) {
      uint32_t k0a0 = *reinterpret_cast<const uint32_t*>(KdT_c + (dk0 + gq) * C + t0 + 2u * tl);
      uint32_t k0a1 = *reinterpret_cast<const uint32_t*>(KdT_c + (dk0 + gq + 8u) * C + t0 + 2u * tl);
      uint32_t k0a2 = *reinterpret_cast<const uint32_t*>(KdT_c + (dk0 + gq) * C + t0 + 8u + 2u * tl);
      uint32_t k0a3 = *reinterpret_cast<const uint32_t*>(KdT_c + (dk0 + gq + 8u) * C + t0 + 8u + 2u * tl);
      uint32_t k1a0 = *reinterpret_cast<const uint32_t*>(KdT_c + (dk0 + 16u + gq) * C + t0 + 2u * tl);
      uint32_t k1a1 = *reinterpret_cast<const uint32_t*>(KdT_c + (dk0 + 16u + gq + 8u) * C + t0 + 2u * tl);
      uint32_t k1a2 = *reinterpret_cast<const uint32_t*>(KdT_c + (dk0 + 16u + gq) * C + t0 + 8u + 2u * tl);
      uint32_t k1a3 = *reinterpret_cast<const uint32_t*>(KdT_c + (dk0 + 16u + gq + 8u) * C + t0 + 8u + 2u * tl);
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t col = nt * 8u + gq;
        const uint32_t tr0 = t0 + 2u * tl;
        const uint32_t b0 = nc_pack_bf2_raw(Unet[tr0 * LD + col], Unet[(tr0 + 1u) * LD + col]);
        const uint32_t b1 = nc_pack_bf2_raw(Unet[(tr0 + 8u) * LD + col], Unet[(tr0 + 9u) * LD + col]);
        nc_mma_m16n8k16_bf16(h_reg[0][nt], k0a0, k0a1, k0a2, k0a3, b0, b1);
        nc_mma_m16n8k16_bf16(h_reg[1][nt], k1a0, k1a1, k1a2, k1a3, b0, b1);
      }
    }
    __syncthreads();
  }

  // Store final FP32 state back to S_head[dv, dk].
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

  // Race-free conv_head update (rows >= 32 -> last 3 tokens guaranteed in qkvg[rows-3..rows-1]).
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
