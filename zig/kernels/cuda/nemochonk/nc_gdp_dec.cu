#include "nc_gdp_common.cuh"

// 1. SINGLE-DISPATCH FUSED DECODE KERNEL (conv1d + SiLU + 3-Householder state + gate + o_norm) Grid: (24 heads
extern "C" __global__ void __launch_bounds__(512) nc_gdp_dec(
    const __nv_bfloat16* __restrict__ qkvg,
    __nv_bfloat16* __restrict__ y,
    const GdpSeg* __restrict__ segs,
    GdpState base,
    GdpWeights w,
    GdpArgs a) {
  qmm_frag::grid_launch();
  __shared__ __nv_bfloat16 t_qkv[HEAD_CH]; // 1408 B
  __shared__ float t_u[DV];                // 256 B
  __shared__ float t_gb[4];                // 16 B

  const uint32_t h = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;

  uint32_t ch_qkv[2], ch_lc[2];
  float cw[2][TAPS], win[2][TAPS - 1];
  const uint32_t nch = (t < HEAD_CH - 512u) ? 2u : 1u;
  for (uint32_t c = 0; c < nch; ++c) {
    const uint32_t lc = t + 512u * c;
    ch_lc[c] = lc;
    const __nv_bfloat16* cwp;
    if (lc < DK) {
      ch_qkv[c] = Q_OFF + h * DK + lc;
      cwp = w.conv_q + (h * DK + lc) * TAPS;
    } else if (lc < DK + NH * DK) {
      const uint32_t ko = lc - DK;
      ch_qkv[c] = K_OFF + h * (NH * DK) + ko;
      cwp = w.conv_k + (h * (NH * DK) + ko) * TAPS;
    } else {
      const uint32_t vo = lc - (DK + NH * DK);
      ch_qkv[c] = V_OFF + h * (NH * DV) + vo;
      cwp = w.conv_v + (h * (NH * DV) + vo) * TAPS;
    }
    const float4 cwf = nc_load_bf16x4(cwp);
    cw[c][0] = cwf.x; cw[c][1] = cwf.y; cw[c][2] = cwf.z; cw[c][3] = cwf.w;
  }
  const float neg_A = -expf(__bfloat162float(__ldg(w.A_log + h)));
  const float dt_b = __bfloat162float(__ldg(w.dt_bias + h));
  const float on0 = (sg == 0u) ? __bfloat162float(__ldg(w.o_norm + h * DV + lane)) : 0.0f;
  const float on1 = (sg == 0u) ? __bfloat162float(__ldg(w.o_norm + h * DV + 32u + lane)) : 0.0f;

  qmm_frag::grid_wait();
  const GdpSeg seg = segs[blockIdx.y];
  const uint64_t slot = seg.slot;
  const uint64_t lr = a.log_rows;
  const bool commit = (seg.flags & SEG_COMMIT) != 0u;
  const bool is_tree = (seg.flags & SEG_TREE) != 0u;

  float* S_head = base.S + (slot * H_NUM + h) * (DV * DK);
  __nv_bfloat16* conv_head = base.conv + (slot * H_NUM + h) * (3u * HEAD_CH);
  float* lg_slot = base.log_g + slot * lr * H_NUM;
  float* lk_slot = base.log_k + slot * lr * H_NUM * NH * DK;
  float* lu_slot = base.log_u + slot * lr * H_NUM * NH * DV;
  __nv_bfloat16* lx_slot = base.log_x + slot * lr * H_NUM * HEAD_CH;

  for (uint32_t c = 0; c < nch; ++c) {
    const uint32_t lc = ch_lc[c];
    win[c][0] = __bfloat162float(conv_head[0u * HEAD_CH + lc]);
    win[c][1] = __bfloat162float(conv_head[1u * HEAD_CH + lc]);
    win[c][2] = __bfloat162float(conv_head[2u * HEAD_CH + lc]);
  }

  float4 st[4];
#pragma unroll
  for (uint32_t j = 0; j < 4u; ++j) {
    st[j] = *reinterpret_cast<const float4*>(S_head + (sg * 4u + j) * DK + 4u * lane);
  }

  if (seg.kept > 0u) {
    for (uint32_t k = 0; k < seg.kept; ++k) {
      const uint32_t ri = static_cast<uint32_t>((seg.keep_path >> (k * 4u)) & 0xFu);
      const __nv_bfloat16* lxr = lx_slot + (ri * H_NUM + h) * HEAD_CH;
      for (uint32_t c = 0; c < nch; ++c) {
        win[c][0] = win[c][1];
        win[c][1] = win[c][2];
        win[c][2] = __bfloat162float(lxr[ch_lc[c]]);
      }
      const float ge = lg_slot[ri * H_NUM + h];
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        st[j].x *= ge; st[j].y *= ge; st[j].z *= ge; st[j].w *= ge;
      }
#pragma unroll
      for (uint32_t m = 0; m < NH; ++m) {
        const float4 km = *reinterpret_cast<const float4*>(lk_slot + ((ri * H_NUM + h) * NH + m) * DK + 4u * lane);
        const float* up = lu_slot + ((ri * H_NUM + h) * NH + m) * DV + sg * 4u;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
          const float u = up[j];
          st[j].x = fmaf(u, km.x, st[j].x);
          st[j].y = fmaf(u, km.y, st[j].y);
          st[j].z = fmaf(u, km.z, st[j].z);
          st[j].w = fmaf(u, km.w, st[j].w);
        }
      }
    }
    if (!commit) {
      for (uint32_t c = 0; c < nch; ++c) {
        conv_head[0u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][0]);
        conv_head[1u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][1]);
        conv_head[2u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][2]);
      }
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        *reinterpret_cast<float4*>(S_head + (sg * 4u + j) * DK + 4u * lane) = st[j];
      }
    }
    // Replay reads log rows ri that the main loop rewrites from r = 0 (thread 0, warp 0, lane 0): order them.
    __syncthreads();
  }

  for (uint32_t r = 0; r < seg.rows; ++r) {
    if (is_tree && r > 0u) {
      const uint32_t par = static_cast<uint32_t>((seg.parent_nibbles >> (r * 4u)) & 0xFu);
      if (par != r - 1u) {
        const uint32_t ps = static_cast<uint32_t>((seg.save_nibbles >> (par * 4u)) & 0xFu);
        const float* s_src = base.tree_S + (static_cast<uint64_t>(ps) * H_NUM + h) * (DV * DK);
        const __nv_bfloat16* c_src = base.tree_conv + (static_cast<uint64_t>(ps) * H_NUM + h) * (3u * HEAD_CH);
        for (uint32_t c = 0; c < nch; ++c) {
          win[c][0] = __bfloat162float(c_src[0u * HEAD_CH + ch_lc[c]]);
          win[c][1] = __bfloat162float(c_src[1u * HEAD_CH + ch_lc[c]]);
          win[c][2] = __bfloat162float(c_src[2u * HEAD_CH + ch_lc[c]]);
        }
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
          st[j] = *reinterpret_cast<const float4*>(s_src + (sg * 4u + j) * DK + 4u * lane);
        }
      }
    }
    const uint32_t row = seg.first + r;
    const __nv_bfloat16* qkvg_row = qkvg + static_cast<uint64_t>(row) * QKVG_STRIDE;
    __nv_bfloat16* lxr = lx_slot + (r * H_NUM + h) * HEAD_CH;

    for (uint32_t c = 0; c < nch; ++c) {
      const float x = __bfloat162float(qkvg_row[ch_qkv[c]]);
      float acc = win[c][0] * cw[c][0];
      acc = fmaf(win[c][1], cw[c][1], acc);
      acc = fmaf(win[c][2], cw[c][2], acc);
      acc = fmaf(x, cw[c][3], acc);
      t_qkv[ch_lc[c]] = __float2bfloat16(nc_silu(acc));
      win[c][0] = win[c][1];
      win[c][1] = win[c][2];
      win[c][2] = x;
      if (!commit) lxr[ch_lc[c]] = __float2bfloat16(x);
    }
    if (t == 0u) {
      const float ge = expf(neg_A * nc_softplus(__bfloat162float(qkvg_row[D_OFF + h]) + dt_b));
      t_gb[0] = ge;
      t_gb[1] = nc_sigmoid(__bfloat162float(qkvg_row[B_OFF + h * NH + 0u]));
      t_gb[2] = nc_sigmoid(__bfloat162float(qkvg_row[B_OFF + h * NH + 1u]));
      t_gb[3] = nc_sigmoid(__bfloat162float(qkvg_row[B_OFF + h * NH + 2u]));
      if (!commit) lg_slot[r * H_NUM + h] = ge;
    }
    __syncthreads();

    const float ge = t_gb[0];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      st[j].x *= ge; st[j].y *= ge; st[j].z *= ge; st[j].w *= ge;
    }

#pragma unroll
    for (uint32_t m = 0; m < NH; ++m) {
      const float bm = t_gb[1u + m];
      const uint2 kp2 = *reinterpret_cast<const uint2*>(t_qkv + DK + m * DK + 4u * lane);
      float4 km = nc_bf16x4(kp2);
      const float ik = rsqrtf(nc_warp_sum(nc_dot4(km, km)) + 1e-6f);
      km.x *= ik; km.y *= ik; km.z *= ik; km.w *= ik;
      if (!commit && sg == 0u) {
        *reinterpret_cast<float4*>(lk_slot + ((r * H_NUM + h) * NH + m) * DK + 4u * lane) = km;
      }
      const uint2 vp2 = *reinterpret_cast<const uint2*>(t_qkv + DK + NH * DK + m * DV + sg * 4u);
      const float4 vv = nc_bf16x4(vp2);
      const float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
      float* up = lu_slot + ((r * H_NUM + h) * NH + m) * DV + sg * 4u;
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        const float kv_mem = nc_warp_sum(nc_dot4(st[j], km));
        const float delta = (v_arr[j] - kv_mem) * bm;
        st[j].x = fmaf(delta, km.x, st[j].x);
        st[j].y = fmaf(delta, km.y, st[j].y);
        st[j].z = fmaf(delta, km.z, st[j].z);
        st[j].w = fmaf(delta, km.w, st[j].w);
        if (!commit && lane == 0u) up[j] = delta;
      }
    }

    const uint2 qp2 = *reinterpret_cast<const uint2*>(t_qkv + 4u * lane);
    float4 qn = nc_bf16x4(qp2);
    const float iq = rsqrtf(nc_warp_sum(nc_dot4(qn, qn)) + 1e-6f) * Q_SCALE;
    qn.x *= iq; qn.y *= iq; qn.z *= iq; qn.w *= iq;

    const __nv_bfloat16* g_ptr = qkvg_row + G_OFF + h * DV + sg * 4u;
    float gv_arr[4];
    if (lane == 0u) {
      const float4 gv4 = ((reinterpret_cast<uintptr_t>(g_ptr) & 7u) == 0u)
          ? nc_bf16x4(*reinterpret_cast<const uint2*>(g_ptr))
          : make_float4(__bfloat162float(g_ptr[0]), __bfloat162float(g_ptr[1]),
                        __bfloat162float(g_ptr[2]), __bfloat162float(g_ptr[3]));
      gv_arr[0] = gv4.x; gv_arr[1] = gv4.y; gv_arr[2] = gv4.z; gv_arr[3] = gv4.w;
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      const float oj = nc_bf16_round(nc_warp_sum(nc_dot4(st[j], qn)));
      if (lane == 0u) t_u[sg * 4u + j] = oj * nc_silu(gv_arr[j]);
    }
    __syncthreads();

    if (sg == 0u) {
      const float u0 = t_u[lane];
      const float u1 = t_u[32u + lane];
      const float tot = nc_warp_sum(fmaf(u0, u0, u1 * u1));
      const float rstd = rsqrtf(tot / static_cast<float>(DV) + a.eps);
      __nv_bfloat16* yr = y + static_cast<uint64_t>(row) * (H_NUM * DV) + h * DV;
      yr[lane] = __float2bfloat16(u0 * rstd * on0);
      yr[32u + lane] = __float2bfloat16(u1 * rstd * on1);
    }
    if (is_tree) {
      const uint32_t ms = static_cast<uint32_t>((seg.save_nibbles >> (r * 4u)) & 0xFu);
      if (ms != 0xFu) {
        float* s_dst = base.tree_S + (static_cast<uint64_t>(ms) * H_NUM + h) * (DV * DK);
        __nv_bfloat16* c_dst = base.tree_conv + (static_cast<uint64_t>(ms) * H_NUM + h) * (3u * HEAD_CH);
        for (uint32_t c = 0; c < nch; ++c) {
          c_dst[0u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][0]);
          c_dst[1u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][1]);
          c_dst[2u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][2]);
        }
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
          *reinterpret_cast<float4*>(s_dst + (sg * 4u + j) * DK + 4u * lane) = st[j];
        }
      }
    }
  }

  if (commit) {
    for (uint32_t c = 0; c < nch; ++c) {
      conv_head[0u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][0]);
      conv_head[1u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][1]);
      conv_head[2u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][2]);
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      *reinterpret_cast<float4*>(S_head + (sg * 4u + j) * DK + 4u * lane) = st[j];
    }
  }
}

// 2. 96-BLOCK (48-SM SATURATED) COMMITTED DECODE (nseg == 1, commit, kept == 0, rows <= 4)! Stage A
extern "C" __global__ void __launch_bounds__(128) nc_gdp_dec4_commit(
    const __nv_bfloat16* __restrict__ qkvg,
    float* __restrict__ gdp_u,
    const GdpSeg* __restrict__ segs,
    GdpState base,
    GdpWeights w,
    GdpArgs a) {
  qmm_frag::grid_launch();
  __shared__ __nv_bfloat16 t_qkv[4u * HEAD_CH]; // 5632 B
  __shared__ float t_gb[16u];                   // 64 B

  const uint32_t h = blockIdx.x >> 2;
  const uint32_t tile = blockIdx.x & 3u;
  const uint32_t v_base = tile * 16u;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const float neg_A = (t < 4u) ? -expf(__bfloat162float(__ldg(w.A_log + h))) : 0.0f;
  const float dt_b = (t < 4u) ? __bfloat162float(__ldg(w.dt_bias + h)) : 0.0f;

  qmm_frag::grid_wait();
  const GdpSeg seg = segs[blockIdx.y];
  const uint64_t slot = seg.slot;
  const __nv_bfloat16* conv_head = base.conv + (slot * H_NUM + h) * (3u * HEAD_CH);

  for (uint32_t lc = t; lc < HEAD_CH; lc += 128u) {
    uint32_t ch_qkv;
    const __nv_bfloat16* cwp;
    if (lc < DK) {
      ch_qkv = Q_OFF + h * DK + lc;
      cwp = w.conv_q + (h * DK + lc) * TAPS;
    } else if (lc < DK + NH * DK) {
      const uint32_t ko = lc - DK;
      ch_qkv = K_OFF + h * (NH * DK) + ko;
      cwp = w.conv_k + (h * (NH * DK) + ko) * TAPS;
    } else {
      const uint32_t vo = lc - (DK + NH * DK);
      ch_qkv = V_OFF + h * (NH * DV) + vo;
      cwp = w.conv_v + (h * (NH * DV) + vo) * TAPS;
    }
    const float4 cwf = nc_load_bf16x4(cwp);
    float w0 = __bfloat162float(conv_head[0u * HEAD_CH + lc]);
    float w1 = __bfloat162float(conv_head[1u * HEAD_CH + lc]);
    float w2 = __bfloat162float(conv_head[2u * HEAD_CH + lc]);
    for (uint32_t r = 0; r < seg.rows; ++r) {
      const float x = __bfloat162float(qkvg[static_cast<uint64_t>(seg.first + r) * QKVG_STRIDE + ch_qkv]);
      const float acc = fmaf(x, cwf.w, fmaf(w2, cwf.z, fmaf(w1, cwf.y, w0 * cwf.x)));
      t_qkv[r * HEAD_CH + lc] = __float2bfloat16(nc_silu(acc));
      w0 = w1; w1 = w2; w2 = x;
    }
  }

  if (t < seg.rows) {
    const __nv_bfloat16* qkvg_row = qkvg + static_cast<uint64_t>(seg.first + t) * QKVG_STRIDE;
    t_gb[t * 4u + 0u] = expf(neg_A * nc_softplus(__bfloat162float(qkvg_row[D_OFF + h]) + dt_b));
    t_gb[t * 4u + 1u] = nc_sigmoid(__bfloat162float(qkvg_row[B_OFF + h * NH + 0u]));
    t_gb[t * 4u + 2u] = nc_sigmoid(__bfloat162float(qkvg_row[B_OFF + h * NH + 1u]));
    t_gb[t * 4u + 3u] = nc_sigmoid(__bfloat162float(qkvg_row[B_OFF + h * NH + 2u]));
  }
  __syncthreads();

  float* S_head = base.S + (slot * H_NUM + h) * (DV * DK);
  float4 st[4];
#pragma unroll
  for (uint32_t j = 0; j < 4u; ++j) {
    st[j] = *reinterpret_cast<const float4*>(S_head + (v_base + sg * 4u + j) * DK + 4u * lane);
  }

  for (uint32_t r = 0; r < seg.rows; ++r) {
    const uint32_t row = seg.first + r;
    const __nv_bfloat16* tqr = t_qkv + r * HEAD_CH;
    const float ge = t_gb[r * 4u + 0u];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      st[j].x *= ge; st[j].y *= ge; st[j].z *= ge; st[j].w *= ge;
    }

#pragma unroll
    for (uint32_t m = 0; m < NH; ++m) {
      const float bm = t_gb[r * 4u + 1u + m];
      const uint2 kp2 = *reinterpret_cast<const uint2*>(tqr + DK + m * DK + 4u * lane);
      float4 km = nc_bf16x4(kp2);
      const float ik = rsqrtf(nc_warp_sum(nc_dot4(km, km)) + 1e-6f);
      km.x *= ik; km.y *= ik; km.z *= ik; km.w *= ik;
      const uint2 vp2 = *reinterpret_cast<const uint2*>(tqr + DK + NH * DK + m * DV + v_base + sg * 4u);
      const float4 vv = nc_bf16x4(vp2);
      const float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        const float kv_mem = nc_warp_sum(nc_dot4(st[j], km));
        const float delta = (v_arr[j] - kv_mem) * bm;
        st[j].x = fmaf(delta, km.x, st[j].x);
        st[j].y = fmaf(delta, km.y, st[j].y);
        st[j].z = fmaf(delta, km.z, st[j].z);
        st[j].w = fmaf(delta, km.w, st[j].w);
      }
    }

    const uint2 qp2 = *reinterpret_cast<const uint2*>(tqr + 4u * lane);
    float4 qn = nc_bf16x4(qp2);
    const float iq = rsqrtf(nc_warp_sum(nc_dot4(qn, qn)) + 1e-6f) * Q_SCALE;
    qn.x *= iq; qn.y *= iq; qn.z *= iq; qn.w *= iq;

    const __nv_bfloat16* g_ptr = qkvg + static_cast<uint64_t>(row) * QKVG_STRIDE + G_OFF + h * DV + v_base + sg * 4u;
    float* u_dst = gdp_u + static_cast<uint64_t>(row) * (H_NUM * DV) + h * DV + v_base + sg * 4u;
    float4 gv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane == 0u) {
      gv4 = ((reinterpret_cast<uintptr_t>(g_ptr) & 7u) == 0u)
          ? nc_bf16x4(*reinterpret_cast<const uint2*>(g_ptr))
          : make_float4(__bfloat162float(g_ptr[0]), __bfloat162float(g_ptr[1]),
                        __bfloat162float(g_ptr[2]), __bfloat162float(g_ptr[3]));
    }
    const float o0 = nc_bf16_round(nc_warp_sum(nc_dot4(st[0], qn)));
    const float o1 = nc_bf16_round(nc_warp_sum(nc_dot4(st[1], qn)));
    const float o2 = nc_bf16_round(nc_warp_sum(nc_dot4(st[2], qn)));
    const float o3 = nc_bf16_round(nc_warp_sum(nc_dot4(st[3], qn)));
    if (lane == 0u) {
      const float4 u4 = make_float4(o0 * nc_silu(gv4.x), o1 * nc_silu(gv4.y), o2 * nc_silu(gv4.z), o3 * nc_silu(gv4.w));
      if ((reinterpret_cast<uintptr_t>(u_dst) & 15u) == 0u) {
        *reinterpret_cast<float4*>(u_dst) = u4;
      } else {
        u_dst[0] = u4.x; u_dst[1] = u4.y; u_dst[2] = u4.z; u_dst[3] = u4.w;
      }
    }
  }

#pragma unroll
  for (uint32_t j = 0; j < 4u; ++j) {
    *reinterpret_cast<float4*>(S_head + (v_base + sg * 4u + j) * DK + 4u * lane) = st[j];
  }
}

// Grid: (96, 1, 1), Block: (64, 1, 1).
extern "C" __global__ void __launch_bounds__(64) nc_gdp_onorm_tail(
    const __nv_bfloat16* __restrict__ qkvg,
    const float* __restrict__ gdp_u,
    const __nv_bfloat16* __restrict__ o_norm,
    __nv_bfloat16* __restrict__ y,
    const GdpSeg* __restrict__ segs,
    GdpState base,
    GdpArgs a) {
  qmm_frag::grid_launch();
  const uint32_t h = blockIdx.x >> 2;
  const uint32_t tile = blockIdx.x & 3u;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const float on0 = (tile == 0u && sg == 0u) ? __bfloat162float(__ldg(o_norm + h * DV + lane)) : 0.0f;
  const float on1 = (tile == 0u && sg == 0u) ? __bfloat162float(__ldg(o_norm + h * DV + 32u + lane)) : 0.0f;
  qmm_frag::grid_wait();
  const GdpSeg seg = segs[0];
  if (tile == 0u && sg == 0u) {
    for (uint32_t r = 0; r < seg.rows; ++r) {
      const uint32_t row = seg.first + r;
      const float* ur = gdp_u + static_cast<uint64_t>(row) * (H_NUM * DV) + h * DV;
      const float u0 = ur[lane];
      const float u1 = ur[32u + lane];
      const float tot = nc_warp_sum(fmaf(u0, u0, u1 * u1));
      const float rstd = rsqrtf(tot / static_cast<float>(DV) + a.eps);
      __nv_bfloat16* yr = y + static_cast<uint64_t>(row) * (H_NUM * DV) + h * DV;
      yr[lane] = __float2bfloat16(u0 * rstd * on0);
      yr[32u + lane] = __float2bfloat16(u1 * rstd * on1);
    }
  }
  if (t < 44u) {
    const uint32_t lc = tile * 176u + t * 4u;
    uint32_t ch_qkv;
    if (lc < DK) ch_qkv = Q_OFF + h * DK + lc;
    else if (lc < DK + NH * DK) ch_qkv = K_OFF + h * (NH * DK) + (lc - DK);
    else ch_qkv = V_OFF + h * (NH * DV) + (lc - DK - NH * DK);
    __nv_bfloat16* conv_head = base.conv + (static_cast<uint64_t>(seg.slot) * H_NUM + h) * (3u * HEAD_CH);
    uint2 w0 = *reinterpret_cast<const uint2*>(conv_head + 0u * HEAD_CH + lc);
    uint2 w1 = *reinterpret_cast<const uint2*>(conv_head + 1u * HEAD_CH + lc);
    uint2 w2 = *reinterpret_cast<const uint2*>(conv_head + 2u * HEAD_CH + lc);
    for (uint32_t r = 0; r < seg.rows; ++r) {
      w0 = w1; w1 = w2;
      w2 = *reinterpret_cast<const uint2*>(qkvg + static_cast<uint64_t>(seg.first + r) * QKVG_STRIDE + ch_qkv);
    }
    *reinterpret_cast<uint2*>(conv_head + 0u * HEAD_CH + lc) = w0;
    *reinterpret_cast<uint2*>(conv_head + 1u * HEAD_CH + lc) = w1;
    *reinterpret_cast<uint2*>(conv_head + 2u * HEAD_CH + lc) = w2;
  }
}

// 3. GENERIC 3-STAGE FALLBACK (also nc_gdp_onorm is reused after Chunkwise MMA!)
extern "C" __global__ void __launch_bounds__(256) nc_gdp_conv(
    __nv_bfloat16* __restrict__ qkvg,
    float* __restrict__ gdp_gb,
    const GdpSeg* __restrict__ segs,
    GdpState base,
    GdpWeights w,
    GdpArgs a) {
  qmm_frag::grid_launch();
  const uint32_t h = blockIdx.x;
  const uint32_t t = threadIdx.x;

  uint32_t ch_qkv[3], ch_lc[3];
  float cw[3][TAPS], win[3][TAPS - 1];
  const uint32_t nch = (t < HEAD_CH - 512u) ? 3u : 2u;
  for (uint32_t c = 0; c < nch; ++c) {
    const uint32_t lc = t + 256u * c;
    ch_lc[c] = lc;
    const __nv_bfloat16* cwp;
    if (lc < DK) {
      ch_qkv[c] = Q_OFF + h * DK + lc;
      cwp = w.conv_q + (h * DK + lc) * TAPS;
    } else if (lc < DK + NH * DK) {
      const uint32_t ko = lc - DK;
      ch_qkv[c] = K_OFF + h * (NH * DK) + ko;
      cwp = w.conv_k + (h * (NH * DK) + ko) * TAPS;
    } else {
      const uint32_t vo = lc - (DK + NH * DK);
      ch_qkv[c] = V_OFF + h * (NH * DV) + vo;
      cwp = w.conv_v + (h * (NH * DV) + vo) * TAPS;
    }
    const float4 cwf = nc_load_bf16x4(cwp);
    cw[c][0] = cwf.x; cw[c][1] = cwf.y; cw[c][2] = cwf.z; cw[c][3] = cwf.w;
  }
  const float neg_A = -expf(__bfloat162float(__ldg(w.A_log + h)));
  const float dt_b = __bfloat162float(__ldg(w.dt_bias + h));

  qmm_frag::grid_wait();
  const GdpSeg seg = segs[blockIdx.y];
  const uint64_t slot = seg.slot;
  const uint64_t lr = a.log_rows;
  const bool commit = (seg.flags & SEG_COMMIT) != 0u;
  __nv_bfloat16* conv_head = base.conv + (slot * H_NUM + h) * (3u * HEAD_CH);
  __nv_bfloat16* lx_slot = base.log_x + slot * lr * H_NUM * HEAD_CH;
  for (uint32_t c = 0; c < nch; ++c) {
    const uint32_t lc = ch_lc[c];
    win[c][0] = __bfloat162float(conv_head[0u * HEAD_CH + lc]);
    win[c][1] = __bfloat162float(conv_head[1u * HEAD_CH + lc]);
    win[c][2] = __bfloat162float(conv_head[2u * HEAD_CH + lc]);
  }

  for (uint32_t k = 0; k < seg.kept; ++k) {
    const uint32_t ri = static_cast<uint32_t>((seg.keep_path >> (k * 4u)) & 0xFu);
    const __nv_bfloat16* lxr = lx_slot + (ri * H_NUM + h) * HEAD_CH;
    for (uint32_t c = 0; c < nch; ++c) {
      win[c][0] = win[c][1]; win[c][1] = win[c][2]; win[c][2] = __bfloat162float(lxr[ch_lc[c]]);
    }
  }
  if (seg.kept > 0u && !commit) {
    for (uint32_t c = 0; c < nch; ++c) {
      conv_head[0u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][0]);
      conv_head[1u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][1]);
      conv_head[2u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][2]);
    }
  }

  for (uint32_t r = 0; r < seg.rows; ++r) {
    const uint32_t row = seg.first + r;
    __nv_bfloat16* qkvg_row = qkvg + static_cast<uint64_t>(row) * QKVG_STRIDE;
    __nv_bfloat16* lxr = lx_slot + (r * H_NUM + h) * HEAD_CH;
    for (uint32_t c = 0; c < nch; ++c) {
      const float x = __bfloat162float(qkvg_row[ch_qkv[c]]);
      float acc = win[c][0] * cw[c][0];
      acc = fmaf(win[c][1], cw[c][1], acc);
      acc = fmaf(win[c][2], cw[c][2], acc);
      acc = fmaf(x, cw[c][3], acc);
      qkvg_row[ch_qkv[c]] = __float2bfloat16(nc_silu(acc));
      win[c][0] = win[c][1]; win[c][1] = win[c][2]; win[c][2] = x;
      if (!commit) lxr[ch_lc[c]] = __float2bfloat16(x);
    }
    if (t == 0u) {
      float* gbr = gdp_gb + (static_cast<uint64_t>(row) * H_NUM + h) * 4u;
      gbr[0] = expf(neg_A * nc_softplus(__bfloat162float(qkvg_row[D_OFF + h]) + dt_b));
      gbr[1] = nc_sigmoid(__bfloat162float(qkvg_row[B_OFF + h * NH + 0u]));
      gbr[2] = nc_sigmoid(__bfloat162float(qkvg_row[B_OFF + h * NH + 1u]));
      gbr[3] = nc_sigmoid(__bfloat162float(qkvg_row[B_OFF + h * NH + 2u]));
    }
  }

  if (commit) {
    for (uint32_t c = 0; c < nch; ++c) {
      conv_head[0u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][0]);
      conv_head[1u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][1]);
      conv_head[2u * HEAD_CH + ch_lc[c]] = __float2bfloat16(win[c][2]);
    }
  }
}
