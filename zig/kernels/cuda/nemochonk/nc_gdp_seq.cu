#include "nc_gdp_common.cuh"


extern "C" __global__ void __launch_bounds__(512) nc_gdp_state(
    const __nv_bfloat16* qkvg,
    const float* gdp_gb,
    float* __restrict__ gdp_u,
    const GdpSeg* segs,
    GdpState base,
    GdpArgs a) {
  qmm_frag::grid_launch();
  const uint32_t h = blockIdx.x;
  const uint32_t tile = threadIdx.x >> 7;
  const uint32_t v_base = tile * 16u;
  qmm_frag::grid_wait();
  const GdpSeg seg = segs[blockIdx.y];
  const uint32_t t = threadIdx.x & 127u;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint64_t slot = seg.slot;
  const uint64_t lr = a.log_rows;
  const bool commit = (seg.flags & SEG_COMMIT) != 0u;

  float* S_head = base.S + (slot * H_NUM + h) * (DV * DK);
  float* lg_slot = base.log_g + slot * lr * H_NUM;
  float* lk_slot = base.log_k + slot * lr * H_NUM * NH * DK;
  float* lu_slot = base.log_u + slot * lr * H_NUM * NH * DV;

  float4 st[4];
#pragma unroll
  for (uint32_t j = 0; j < 4u; ++j) {
    st[j] = *reinterpret_cast<const float4*>(S_head + (v_base + sg * 4u + j) * DK + 4u * lane);
  }

  for (uint32_t k = 0; k < seg.kept; ++k) {
    const uint32_t ri = static_cast<uint32_t>((seg.keep_path >> (k * 4u)) & 0xFu);
    const float ge = lg_slot[ri * H_NUM + h];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) { st[j].x *= ge; st[j].y *= ge; st[j].z *= ge; st[j].w *= ge; }
#pragma unroll
    for (uint32_t m = 0; m < NH; ++m) {
      const float4 km = *reinterpret_cast<const float4*>(lk_slot + ((ri * H_NUM + h) * NH + m) * DK + 4u * lane);
      const float* up = lu_slot + ((ri * H_NUM + h) * NH + m) * DV + v_base + sg * 4u;
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        const float u = up[j];
        st[j].x = fmaf(u, km.x, st[j].x); st[j].y = fmaf(u, km.y, st[j].y);
        st[j].z = fmaf(u, km.z, st[j].z); st[j].w = fmaf(u, km.w, st[j].w);
      }
    }
  }
  if (seg.kept > 0u && !commit) {
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      *reinterpret_cast<float4*>(S_head + (v_base + sg * 4u + j) * DK + 4u * lane) = st[j];
    }
    // The four tiles of a head share lg/lk rows: every replay read must finish before any main-loop log write below.
    __syncthreads();
  }

  for (uint32_t r = 0; r < seg.rows; ++r) {
    const uint32_t row = seg.first + r;
    const __nv_bfloat16* qkvg_row = qkvg + static_cast<uint64_t>(row) * QKVG_STRIDE;
    const float* gbr = gdp_gb + (static_cast<uint64_t>(row) * H_NUM + h) * 4u;
    const float ge = gbr[0];
    if (!commit && tile == 0u && t == 0u) lg_slot[r * H_NUM + h] = ge;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) { st[j].x *= ge; st[j].y *= ge; st[j].z *= ge; st[j].w *= ge; }

#pragma unroll
    for (uint32_t m = 0; m < NH; ++m) {
      const float bm = gbr[1u + m];
      const __nv_bfloat16* k_ptr = qkvg_row + K_OFF + h * (NH * DK) + m * DK + 4u * lane;
      float4 km = nc_bf16x4(*reinterpret_cast<const uint2*>(k_ptr));
      const float ik = rsqrtf(nc_warp_sum(nc_dot4(km, km)) + 1e-6f);
      km.x *= ik; km.y *= ik; km.z *= ik; km.w *= ik;
      if (!commit && tile == 0u && sg == 0u) {
        *reinterpret_cast<float4*>(lk_slot + ((r * H_NUM + h) * NH + m) * DK + 4u * lane) = km;
      }
      const __nv_bfloat16* v_ptr = qkvg_row + V_OFF + h * (NH * DV) + m * DV + v_base + sg * 4u;
      const float4 vv = nc_bf16x4(*reinterpret_cast<const uint2*>(v_ptr));
      const float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
      float* up = lu_slot + ((r * H_NUM + h) * NH + m) * DV + v_base + sg * 4u;
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        const float kv_mem = nc_warp_sum(nc_dot4(st[j], km));
        const float delta = (v_arr[j] - kv_mem) * bm;
        st[j].x = fmaf(delta, km.x, st[j].x); st[j].y = fmaf(delta, km.y, st[j].y);
        st[j].z = fmaf(delta, km.z, st[j].z); st[j].w = fmaf(delta, km.w, st[j].w);
        if (!commit && lane == 0u) up[j] = delta;
      }
    }

    const __nv_bfloat16* q_ptr = qkvg_row + Q_OFF + h * DK + 4u * lane;
    float4 qn = nc_bf16x4(*reinterpret_cast<const uint2*>(q_ptr));
    const float iq = rsqrtf(nc_warp_sum(nc_dot4(qn, qn)) + 1e-6f) * Q_SCALE;
    qn.x *= iq; qn.y *= iq; qn.z *= iq; qn.w *= iq;

    const __nv_bfloat16* g_ptr = qkvg_row + G_OFF + h * DV + v_base + sg * 4u;
    float* u_dst = gdp_u + static_cast<uint64_t>(row) * (H_NUM * DV) + h * DV + v_base + sg * 4u;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      const float oj = nc_bf16_round(nc_warp_sum(nc_dot4(st[j], qn)));
      if (lane == 0u) u_dst[j] = oj * nc_silu(__bfloat162float(g_ptr[j]));
    }
  }

  if (commit) {
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      *reinterpret_cast<float4*>(S_head + (v_base + sg * 4u + j) * DK + 4u * lane) = st[j];
    }
  }
}


// Grid: ((h_num + 3) / 4, rows, 1), Block: (128, 1, 1) -> 4 heads/block.
extern "C" __global__ void __launch_bounds__(128) nc_gdp_onorm(
    const float* gdp_u,
    const __nv_bfloat16* __restrict__ o_norm,
    __nv_bfloat16* __restrict__ y,
    float eps,
    uint32_t h_num) {
  qmm_frag::grid_launch();
  const uint32_t sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t h = blockIdx.x * 4u + sg, row = blockIdx.y;
  if (h >= h_num) return;
  const float nw0 = __bfloat162float(__ldg(o_norm + h * DV + lane));
  const float nw1 = __bfloat162float(__ldg(o_norm + h * DV + 32u + lane));
  const float* ur = gdp_u + static_cast<uint64_t>(row) * (h_num * DV) + h * DV;
  qmm_frag::grid_wait();
  const float u0 = ur[lane], u1 = ur[32u + lane];
  const float tot = nc_warp_sum(fmaf(u0, u0, u1 * u1));
  const float rstd = rsqrtf(tot / static_cast<float>(DV) + eps);
  __nv_bfloat16* yr = y + static_cast<uint64_t>(row) * (h_num * DV) + h * DV;
  yr[lane] = __float2bfloat16(u0 * rstd * nw0);
  yr[32u + lane] = __float2bfloat16(u1 * rstd * nw1);
}

// Kernel 4A: Parallel sliding Conv1d + SiLU + L2-norm + decay/beta across (24 heads, nc chunks). Stages conv weigh...
extern "C" __global__ void __launch_bounds__(128) nc_gdp_chunk_qkv(
    const __nv_bfloat16* qkvg,
    uint8_t* __restrict__ SCR,
    GdpState base,
    GdpWeights w,
    GdpChunkArgs a) {
  qmm_frag::grid_launch();
  const uint32_t h = blockIdx.x, ch = blockIdx.y;
  if (h >= H_NUM || ch >= a.nc) return;
  const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
  const uint32_t r_base = ch * C_TOK, q_pad = a.nc * C_QT, k_pad = a.nc * C_STEP;

  __nv_bfloat16* Q_c = reinterpret_cast<__nv_bfloat16*>(SCR + a.off_q) + (static_cast<uint64_t>(h) * q_pad + static_cast<uint64_t>(ch) * C_QT) * DK;
  __nv_bfloat16* K_c = reinterpret_cast<__nv_bfloat16*>(SCR + a.off_k) + (static_cast<uint64_t>(h) * k_pad + static_cast<uint64_t>(ch) * C_STEP) * DK;
  __nv_bfloat16* V_c = reinterpret_cast<__nv_bfloat16*>(SCR + a.off_v) + (static_cast<uint64_t>(h) * k_pad + static_cast<uint64_t>(ch) * C_STEP) * DV;
  float* LG_c = reinterpret_cast<float*>(SCR + a.off_lg) + static_cast<uint64_t>(h) * k_pad + static_cast<uint64_t>(ch) * C_STEP;
  float* BT_c = reinterpret_cast<float*>(SCR + a.off_bt) + static_cast<uint64_t>(h) * k_pad + static_cast<uint64_t>(ch) * C_STEP;
  const __nv_bfloat16* conv_head = base.conv + (static_cast<uint64_t>(a.slot) * H_NUM + h) * (3u * HEAD_CH);

  __shared__ uint2 sm_cw_q[DK];
  __shared__ uint2 sm_cw_k[NH][DK];
  __shared__ uint2 sm_cw_v[NH][DV];
  __shared__ __nv_bfloat16 sm_vh[NH][3][DV];
  __shared__ float ss_sg[2][4][4];

  const uint32_t cq = Q_OFF + h * DK + tid;
  sm_cw_q[tid] = __ldg(reinterpret_cast<const uint2*>(w.conv_q + (h * DK + tid) * TAPS));
  const uint32_t ck0 = K_OFF + (h * NH + 0u) * DK + tid;
  const uint32_t cv0 = V_OFF + (h * NH + 0u) * DV + tid;
#pragma unroll
  for (uint32_t m = 0; m < NH; ++m) {
    sm_cw_k[m][tid] = __ldg(reinterpret_cast<const uint2*>(w.conv_k + ((h * NH + m) * DK + tid) * TAPS));
    if (tid < DV) sm_cw_v[m][tid] = __ldg(reinterpret_cast<const uint2*>(w.conv_v + ((h * NH + m) * DV + tid) * TAPS));
  }
  const float neg_A = -expf(__bfloat162float(__ldg(w.A_log + h)));
  const float dt_b = __bfloat162float(__ldg(w.dt_bias + h));
  qmm_frag::grid_wait();

  auto load_hist_bf = [&](uint32_t c_qkv, uint32_t c_lc, uint32_t row_m3) -> __nv_bfloat16 {
    return (row_m3 < 3u) ? conv_head[row_m3 * HEAD_CH + c_lc]
                         : qkvg[static_cast<uint64_t>(row_m3 - 3u) * QKVG_STRIDE + c_qkv];
  };

  __nv_bfloat16 q0 = load_hist_bf(cq, tid, r_base + 0u);
  __nv_bfloat16 q1 = load_hist_bf(cq, tid, r_base + 1u);
  __nv_bfloat16 q2 = load_hist_bf(cq, tid, r_base + 2u);
  __nv_bfloat16 k0[3], k1[3], k2[3];
#pragma unroll
  for (uint32_t m = 0; m < NH; ++m) {
    const uint32_t klc = DK + m * DK + tid;
    k0[m] = load_hist_bf(ck0 + m * DK, klc, r_base + 0u);
    k1[m] = load_hist_bf(ck0 + m * DK, klc, r_base + 1u);
    k2[m] = load_hist_bf(ck0 + m * DK, klc, r_base + 2u);
    if (tid < DV) {
      const uint32_t vlc = DK + NH * DK + m * DV + tid;
      sm_vh[m][0][tid] = load_hist_bf(cv0 + m * DV, vlc, r_base + 0u);
      sm_vh[m][1][tid] = load_hist_bf(cv0 + m * DV, vlc, r_base + 1u);
      sm_vh[m][2][tid] = load_hist_bf(cv0 + m * DV, vlc, r_base + 2u);
    }
  }

  for (uint32_t tc = 0; tc < C_TOK; ++tc) {
    const uint32_t r = r_base + tc, p0 = tc * 3u;
    if (r >= a.rows) {
      Q_c[tc * DK + tid] = __float2bfloat16(0.0f);
#pragma unroll
      for (uint32_t m = 0; m < NH; ++m) {
        K_c[(p0 + m) * DK + tid] = __float2bfloat16(0.0f);
        if (tid < DV) V_c[(p0 + m) * DV + tid] = __float2bfloat16(0.0f);
      }
      if (tid == 0u) {
        LG_c[p0 + 0u] = 0.0f; LG_c[p0 + 1u] = 0.0f; LG_c[p0 + 2u] = 0.0f;
        BT_c[p0 + 0u] = 0.0f; BT_c[p0 + 1u] = 0.0f; BT_c[p0 + 2u] = 0.0f;
      }
      continue;
    }

    const __nv_bfloat16* qkvg_row = qkvg + static_cast<uint64_t>(r) * QKVG_STRIDE;
    const __nv_bfloat16 q3 = qkvg_row[cq];
    const float4 cw_q = nc_bf16x4(sm_cw_q[tid]);
    const float q_act = nc_bf16_round(nc_silu(fmaf(cw_q.w, __bfloat162float(q3),
        fmaf(cw_q.z, __bfloat162float(q2), fmaf(cw_q.y, __bfloat162float(q1), cw_q.x * __bfloat162float(q0))))));
    q0 = q1; q1 = q2; q2 = q3;

    float k_act[3];
#pragma unroll
    for (uint32_t m = 0; m < NH; ++m) {
      const __nv_bfloat16 k3 = qkvg_row[ck0 + m * DK];
      const float4 cw_k = nc_bf16x4(sm_cw_k[m][tid]);
      k_act[m] = nc_bf16_round(nc_silu(fmaf(cw_k.w, __bfloat162float(k3),
          fmaf(cw_k.z, __bfloat162float(k2[m]), fmaf(cw_k.y, __bfloat162float(k1[m]), cw_k.x * __bfloat162float(k0[m]))))));
      k0[m] = k1[m]; k1[m] = k2[m]; k2[m] = k3;
      if (tid < DV) {
        const __nv_bfloat16 v3 = qkvg_row[cv0 + m * DV];
        const float4 cw_v = nc_bf16x4(sm_cw_v[m][tid]);
        const __nv_bfloat16 v0 = sm_vh[m][0][tid], v1 = sm_vh[m][1][tid], v2 = sm_vh[m][2][tid];
        const float v_act = nc_silu(fmaf(cw_v.w, __bfloat162float(v3),
            fmaf(cw_v.z, __bfloat162float(v2), fmaf(cw_v.y, __bfloat162float(v1), cw_v.x * __bfloat162float(v0)))));
        V_c[(p0 + m) * DV + tid] = __float2bfloat16(v_act);
        sm_vh[m][0][tid] = v1; sm_vh[m][1][tid] = v2; sm_vh[m][2][tid] = v3;
      }
    }

    const uint32_t buf = tc & 1u;
    const float sq = nc_warp_sum(q_act * q_act);
    const float sk0 = nc_warp_sum(k_act[0] * k_act[0]);
    const float sk1 = nc_warp_sum(k_act[1] * k_act[1]);
    const float sk2 = nc_warp_sum(k_act[2] * k_act[2]);
    if (lane == 0u) {
      ss_sg[buf][0][sg] = sq; ss_sg[buf][1][sg] = sk0; ss_sg[buf][2][sg] = sk1; ss_sg[buf][3][sg] = sk2;
    }
    __syncthreads();
    const float iq = rsqrtf(ss_sg[buf][0][0] + ss_sg[buf][0][1] + ss_sg[buf][0][2] + ss_sg[buf][0][3] + 1e-6f) * Q_SCALE;
    const float ik0 = rsqrtf(ss_sg[buf][1][0] + ss_sg[buf][1][1] + ss_sg[buf][1][2] + ss_sg[buf][1][3] + 1e-6f);
    const float ik1 = rsqrtf(ss_sg[buf][2][0] + ss_sg[buf][2][1] + ss_sg[buf][2][2] + ss_sg[buf][2][3] + 1e-6f);
    const float ik2 = rsqrtf(ss_sg[buf][3][0] + ss_sg[buf][3][1] + ss_sg[buf][3][2] + ss_sg[buf][3][3] + 1e-6f);

    Q_c[tc * DK + tid] = __float2bfloat16(q_act * iq);
    K_c[(p0 + 0u) * DK + tid] = __float2bfloat16(k_act[0] * ik0);
    K_c[(p0 + 1u) * DK + tid] = __float2bfloat16(k_act[1] * ik1);
    K_c[(p0 + 2u) * DK + tid] = __float2bfloat16(k_act[2] * ik2);

    if (tid == 0u) {
      LG_c[p0 + 0u] = neg_A * nc_softplus(__bfloat162float(qkvg_row[D_OFF + h]) + dt_b);
      LG_c[p0 + 1u] = 0.0f;
      LG_c[p0 + 2u] = 0.0f;
      BT_c[p0 + 0u] = nc_sigmoid(__bfloat162float(qkvg_row[B_OFF + h * NH + 0u]));
      BT_c[p0 + 1u] = nc_sigmoid(__bfloat162float(qkvg_row[B_OFF + h * NH + 1u]));
      BT_c[p0 + 2u] = nc_sigmoid(__bfloat162float(qkvg_row[B_OFF + h * NH + 2u]));
    }
  }

  for (uint32_t tc = C_TOK; tc < C_QT; ++tc) Q_c[tc * DK + tid] = __float2bfloat16(0.0f);
  K_c[63u * DK + tid] = __float2bfloat16(0.0f);
  if (tid < DV) V_c[63u * DV + tid] = __float2bfloat16(0.0f);
  if (tid == 0u) { LG_c[63u] = 0.0f; BT_c[63u] = 0.0f; }
}
