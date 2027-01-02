// NemoChonk Metal 4 NAX chunkwise 3-Householder GDP recurrence kernel.
#include "gdp_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
constant constexpr uint C_TOK = 21u;
constant constexpr uint C_STEP = 64u;
constant constexpr uint C_QT = 32u;
inline short2 nc_nax_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}
// Grid: (2 V-tiles, 24 heads, 1), TG: (128, 1, 1) = 4 SGs.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_gdp_chunk_recur_nax(
    device const bfloat* qkvg [[buffer(0)]],
    device const uchar* SCR [[buffer(1)]],
    device float* gdp_u [[buffer(2)]],
    constant GdpState& base [[buffer(3)]],
    constant GdpChunkArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint C = C_STEP, LD = 36u;
  const uint sub = tg.x, h = tg.y;
  if (h >= H_NUM || sub >= 2u) return;
  const uint v0 = sub * 32u;
  const uint q_pad = a.nc * C_QT;
  const uint k_pad = a.nc * C;
  const short2 hm = nc_nax_home(ushort(lane));

  device const bfloat* Qd_h = reinterpret_cast<device const bfloat*>(SCR + a.off_q) + ulong(h) * q_pad * DK;
  device const bfloat* W_h = reinterpret_cast<device const bfloat*>(SCR + a.off_w) + ulong(h) * k_pad * DK;
  device const bfloat* U_h = reinterpret_cast<device const bfloat*>(SCR + a.off_u) + ulong(h) * k_pad * DV;
  device const bfloat* KdT_h = reinterpret_cast<device const bfloat*>(SCR + a.off_kdt) + ulong(h) * a.nc * DK * C;
  device const bfloat* M_h = reinterpret_cast<device const bfloat*>(SCR + a.off_m) + ulong(h) * a.nc * C_QT * C;
  device const float* Gend_h = reinterpret_cast<device const float*>(SCR + a.off_gend) + ulong(h) * a.nc;

  threadgroup bfloat Hb[DK * LD];  // 9.2 KB
  threadgroup bfloat Unet[C * LD]; // 4.6 KB

  using namespace mpp::tensor_ops;
  constexpr auto shape_nn = matmul2d_descriptor(
      16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_nn, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto h0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto h1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const uint dk0 = sg * 32u;
  device float* S_head = base.S + (ulong(a.slot) * H_NUM + h) * (DV * DK);
  auto load_h = [&](thread metal::remove_addrspace_t<decltype(h0)>& hh, uint dkb) {
    const uint k_a = dkb + uint(hm.y), k_b = k_a + 8u;
    const uint v_a = v0 + uint(hm.x), v_b = v_a + 16u;
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
      hh[e] = S_head[ulong(v_a + uint(e)) * DK + k_a];
      hh[4 + e] = S_head[ulong(v_a + uint(e)) * DK + k_b];
      hh[8 + e] = S_head[ulong(v_b + uint(e)) * DK + k_a];
      hh[12 + e] = S_head[ulong(v_b + uint(e)) * DK + k_b];
    }
  };
  load_h(h0, dk0);
  load_h(h1, dk0 + 16u);

  auto load_tg_r = [&](thread metal::remove_addrspace_t<decltype(right)>& dst_r, threadgroup const bfloat* bp, uint k0) {
    threadgroup const bfloat* q0 = bp + (k0 + uint(hm.y)) * LD + uint(hm.x);
    threadgroup const bfloat* q1 = q0 + 16u;
    const bfloat4 a0 = *(threadgroup const bfloat4*)q0;
    const bfloat4 a1 = *(threadgroup const bfloat4*)(q0 + 8u * LD);
    const bfloat4 b0 = *(threadgroup const bfloat4*)q1;
    const bfloat4 b1 = *(threadgroup const bfloat4*)(q1 + 8u * LD);
    dst_r[0] = a0[0]; dst_r[1] = a0[1]; dst_r[2] = a0[2]; dst_r[3] = a0[3];
    dst_r[4] = a1[0]; dst_r[5] = a1[1]; dst_r[6] = a1[2]; dst_r[7] = a1[3];
    dst_r[8] = b0[0]; dst_r[9] = b0[1]; dst_r[10] = b0[2]; dst_r[11] = b0[3];
    dst_r[12] = b1[0]; dst_r[13] = b1[1]; dst_r[14] = b1[2]; dst_r[15] = b1[3];
  };
  auto load_dev_l = [&](thread metal::remove_addrspace_t<decltype(left)>& dst_l, device const bfloat* mat, uint ld, uint r0, uint k0) {
    device const bfloat* p0 = mat + ulong(r0 + uint(hm.y)) * ld + k0 + uint(hm.x);
    const bfloat4 v0b = *(device const bfloat4*)p0;
    const bfloat4 v1b = *(device const bfloat4*)(p0 + 8u * ld);
    dst_l[0] = v0b[0]; dst_l[1] = v0b[1]; dst_l[2] = v0b[2]; dst_l[3] = v0b[3];
    dst_l[4] = v1b[0]; dst_l[5] = v1b[1]; dst_l[6] = v1b[2]; dst_l[7] = v1b[3];
  };

  const uint r_sg = sg * 16u;
  for (uint ch = 0u; ch < a.nc; ++ch) {
    auto stage_h = [&](const thread metal::remove_addrspace_t<decltype(h0)>& hh, uint dkb) {
      threadgroup bfloat* qa = Hb + (dkb + uint(hm.y)) * LD + uint(hm.x);
      threadgroup bfloat* qb = qa + 8u * LD;
      *(threadgroup bfloat4*)qa = bfloat4(bfloat(hh[0]), bfloat(hh[1]), bfloat(hh[2]), bfloat(hh[3]));
      *(threadgroup bfloat4*)(qa + 16u) = bfloat4(bfloat(hh[8]), bfloat(hh[9]), bfloat(hh[10]), bfloat(hh[11]));
      *(threadgroup bfloat4*)qb = bfloat4(bfloat(hh[4]), bfloat(hh[5]), bfloat(hh[6]), bfloat(hh[7]));
      *(threadgroup bfloat4*)(qb + 16u) = bfloat4(bfloat(hh[12]), bfloat(hh[13]), bfloat(hh[14]), bfloat(hh[15]));
    };
    stage_h(h0, dk0);
    stage_h(h1, dk0 + 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat* W_c = W_h + ulong(ch) * C * DK;
    device const bfloat* U_c = U_h + ulong(ch) * C * DV;
    device const bfloat* Qd_c = Qd_h + ulong(ch) * C_QT * DK;
    device const bfloat* KdT_c = KdT_h + ulong(ch) * DK * C;
    device const bfloat* M_c = M_h + ulong(ch) * C_QT * C;

    auto u_acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto o_acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { u_acc[e] = 0.0f; o_acc[e] = 0.0f; }

    for (uint k0 = 0u; k0 < DK; k0 += 16u) {
      load_tg_r(right, Hb, k0);
      load_dev_l(left, W_c, DK, r_sg, k0);
      op.run(left, right, u_acc);
      if (sg < 2u) {
        load_dev_l(left, Qd_c, DK, r_sg, k0);
        op.run(left, right, o_acc);
      }
    }
    {
      const uint ra = r_sg + uint(hm.y), rb = ra + 8u;
      const uint ca = uint(hm.x), cb = ca + 16u;
      device const bfloat* ua = U_c + ulong(ra) * DV + v0;
      device const bfloat* ub = U_c + ulong(rb) * DV + v0;
      threadgroup bfloat* da = Unet + ra * LD;
      threadgroup bfloat* db = Unet + rb * LD;
      *(threadgroup bfloat4*)(da + ca) = bfloat4(float4(*(device const bfloat4*)(ua + ca)) - float4(u_acc[0], u_acc[1], u_acc[2], u_acc[3]));
      *(threadgroup bfloat4*)(da + cb) = bfloat4(float4(*(device const bfloat4*)(ua + cb)) - float4(u_acc[8], u_acc[9], u_acc[10], u_acc[11]));
      *(threadgroup bfloat4*)(db + ca) = bfloat4(float4(*(device const bfloat4*)(ub + ca)) - float4(u_acc[4], u_acc[5], u_acc[6], u_acc[7]));
      *(threadgroup bfloat4*)(db + cb) = bfloat4(float4(*(device const bfloat4*)(ub + cb)) - float4(u_acc[12], u_acc[13], u_acc[14], u_acc[15]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // O_sub += M_c @ Unet for the 21 active tokens (only SG 0, 1!), then apply SiLU output gate -> gdp_u.
    if (sg < 2u) {
      const uint t_lim = (sg == 0u) ? 48u : 64u;
      for (uint t0 = 0u; t0 < t_lim; t0 += 16u) {
        load_dev_l(left, M_c, C, r_sg, t0);
        load_tg_r(right, Unet, t0);
        op.run(left, right, o_acc);
      }
      const uint ra = r_sg + uint(hm.y), rb = ra + 8u;
      const uint ca = v0 + uint(hm.x), cb = ca + 16u;
      if (ra < C_TOK) {
        const uint tok = ch * C_TOK + ra;
        if (tok < a.rows) {
          device const bfloat* gp = qkvg + ulong(tok) * QKVG_STRIDE + G_OFF + h * DV;
          device float* up = gdp_u + ulong(tok) * (H_NUM * DV) + h * DV;
          #pragma unroll
          for (short e = 0; e < 4; ++e) {
            up[ca + uint(e)] = float(bfloat(o_acc[e])) * nc_silu(float(gp[ca + uint(e)]));
            up[cb + uint(e)] = float(bfloat(o_acc[8 + e])) * nc_silu(float(gp[cb + uint(e)]));
          }
        }
      }
      if (rb < C_TOK) {
        const uint tok = ch * C_TOK + rb;
        if (tok < a.rows) {
          device const bfloat* gp = qkvg + ulong(tok) * QKVG_STRIDE + G_OFF + h * DV;
          device float* up = gdp_u + ulong(tok) * (H_NUM * DV) + h * DV;
          #pragma unroll
          for (short e = 0; e < 4; ++e) {
            up[ca + uint(e)] = float(bfloat(o_acc[4 + e])) * nc_silu(float(gp[ca + uint(e)]));
            up[cb + uint(e)] = float(bfloat(o_acc[12 + e])) * nc_silu(float(gp[cb + uint(e)]));
          }
        }
      }
    }

    // H_sub = g_end * H_sub + KdT_c @ Unet ([128, 32] in FP32 registers).
    const float g_end = Gend_h[ch];
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { h0[e] *= g_end; h1[e] *= g_end; }
    for (uint t0 = 0u; t0 < C; t0 += 16u) {
      load_tg_r(right, Unet, t0);
      load_dev_l(left, KdT_c, C, dk0, t0);
      op.run(left, right, h0);
      load_dev_l(left, KdT_c, C, dk0 + 16u, t0);
      op.run(left, right, h1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Store final FP32 state back to S_head[dv, dk].
  auto store_h = [&](const thread metal::remove_addrspace_t<decltype(h0)>& hh, uint dkb) {
    const uint k_a = dkb + uint(hm.y), k_b = k_a + 8u;
    const uint v_a = v0 + uint(hm.x), v_b = v_a + 16u;
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
      S_head[ulong(v_a + uint(e)) * DK + k_a] = hh[e];
      S_head[ulong(v_a + uint(e)) * DK + k_b] = hh[4 + e];
      S_head[ulong(v_b + uint(e)) * DK + k_a] = hh[8 + e];
      S_head[ulong(v_b + uint(e)) * DK + k_b] = hh[12 + e];
    }
  };
  store_h(h0, dk0);
  store_h(h1, dk0 + 16u);

  // Race-free conv_head update (rows >= 32, so last 3 tokens are guaranteed in qkvg[rows-3..rows-1]!).
  if (sub == 0u) {
    device bfloat* conv_head = base.conv + (ulong(a.slot) * H_NUM + h) * (3 * HEAD_CH);
    for (uint lc = tid; lc < HEAD_CH; lc += 128u) {
      uint cq;
      if (lc < DK) cq = Q_OFF + h * DK + lc;
      else if (lc < DK + NH * DK) cq = K_OFF + h * (NH * DK) + (lc - DK);
      else cq = V_OFF + h * (NH * DV) + (lc - DK - NH * DK);
      conv_head[0u * HEAD_CH + lc] = qkvg[ulong(a.rows - 3u) * QKVG_STRIDE + cq];
      conv_head[1u * HEAD_CH + lc] = qkvg[ulong(a.rows - 2u) * QKVG_STRIDE + cq];
      conv_head[2u * HEAD_CH + lc] = qkvg[ulong(a.rows - 1u) * QKVG_STRIDE + cq];
    }
  }
}

#endif
