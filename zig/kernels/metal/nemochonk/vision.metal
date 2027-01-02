// NemoChonk Pixtral 30-layer ViT Vision Encoder Metal 4 NAX kernels + wide residual vision scatter.
#include "nc_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

struct NcScatterVisArgs {
  uint count;
  uint D;
  uint dst_off;
  uint src_off;
};

kernel void nc_scatter_vis_wide(
    device const uint4* vis [[buffer(0)]],
    device uint4* streams [[buffer(1)]],
    constant NcScatterVisArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d8 = a.D >> 3u;
  const uint c = gid.x, r = gid.y;
  if (c >= d8 || r >= a.count) return;
  const uint4 v = vis[uint64_t(a.src_off + r) * d8 + c];
  const uint64_t base = uint64_t(a.dst_off + r) * 3u * d8;
  streams[base + c] = v;
  streams[base + d8 + c] = v;
  streams[base + 2u * d8 + c] = v;
}

struct NcVisNormArgs {
  uint rows;
  uint D;
  float eps;
};

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_vis_rmsnorm(
    device const bfloat4* x [[buffer(0)]],
    device const bfloat4* w [[buffer(1)]],
    device bfloat4* y [[buffer(2)]],
    constant NcVisNormArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const uint d4 = a.D >> 2u;
  device const bfloat4* xr = x + uint64_t(r) * d4;
  float4 buf[8];
  float sum2 = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    float4 v = float4(xr[d]);
    buf[n_it++] = v;
    sum2 += dot(v, v);
  }
  threadgroup float tgs[8];
  float ss = simd_sum(sum2);
  if (lane == 0u) tgs[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
  const float inv = metal::rsqrt(total / float(a.D) + a.eps);
  device bfloat4* yr = y + uint64_t(r) * d4;
  uint it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    yr[d] = bfloat4(buf[it++] * inv * float4(w[d]));
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_vis_add_rmsnorm(
    device bfloat4* x [[buffer(0)]],
    device const bfloat4* upd [[buffer(1)]],
    device const bfloat4* w [[buffer(2)]],
    device bfloat4* y [[buffer(3)]],
    constant NcVisNormArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const uint d4 = a.D >> 2u;
  const uint64_t base = uint64_t(r) * d4;
  device bfloat4* xr = x + base;
  device const bfloat4* ur = upd + base;
  float4 buf[8];
  float sum2 = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    bfloat4 vb = bfloat4(float4(xr[d]) + float4(ur[d]));
    xr[d] = vb;
    float4 vf = float4(vb);
    buf[n_it++] = vf;
    sum2 += dot(vf, vf);
  }
  threadgroup float tgs[8];
  float ss = simd_sum(sum2);
  if (lane == 0u) tgs[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
  const float inv = metal::rsqrt(total / float(a.D) + a.eps);
  device bfloat4* yr = y + base;
  uint it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    yr[d] = bfloat4(buf[it++] * inv * float4(w[d]));
  }
}

struct NcVisAddArgs {
  uint rows;
  uint D;
};

kernel void nc_vis_add_inplace(
    device bfloat4* x [[buffer(0)]],
    device const bfloat4* upd [[buffer(1)]],
    constant NcVisAddArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = a.D >> 2u;
  if (gid.x >= d4 || gid.y >= a.rows) return;
  const uint64_t idx = uint64_t(gid.y) * d4 + gid.x;
  x[idx] = bfloat4(float4(x[idx]) + float4(upd[idx]));
}

struct NcVisRopeArgs {
  uint N;
  uint H;
  uint gw;
  uint half_mode;
  float theta;
};

// Pixtral 2D RoPE + pack Q/K/V from [N, 3*H*128] into head-major [H, N, 128]. Grid: (N, H, 1), threads: (64, 1, 1).
kernel void nc_vis_rope2d_pack(
    device const bfloat* qkv [[buffer(0)]],
    device bfloat* qh [[buffer(1)]],
    device bfloat* kh [[buffer(2)]],
    device bfloat* vh [[buffer(3)]],
    constant NcVisRopeArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint j [[thread_index_in_threadgroup]]) {
  const uint r = tg.x, h = tg.y;
  if (r >= a.N || h >= a.H || j >= 64u) return;
  const uint y = r / a.gw;
  const uint x = r % a.gw;
  const bool is_h = (j < 32u);
  const float exp_v = is_h ? (-float(4u * j) / 128.0f) : (-float(4u * (j - 32u) + 2u) / 128.0f);
  const float angle = float(is_h ? y : x) * metal::pow(a.theta, exp_v);
  float cs;
  const float sn = metal::sincos(angle, cs);
  const uint hd = a.H * 128u;
  const uint64_t row_base = uint64_t(r) * (3u * hd) + uint64_t(h) * 128u;
  const uint64_t dst = (uint64_t(h) * a.N + r) * 128u;
  const uint i0 = (a.half_mode == 0u) ? (2u * j) : j;
  const uint i1 = (a.half_mode == 0u) ? (2u * j + 1u) : (j + 64u);
  const float q0 = float(qkv[row_base + i0]);
  const float q1 = float(qkv[row_base + i1]);
  qh[dst + i0] = bfloat(q0 * cs - q1 * sn);
  qh[dst + i1] = bfloat(q0 * sn + q1 * cs);
  const float k0 = float(qkv[row_base + hd + i0]);
  const float k1 = float(qkv[row_base + hd + i1]);
  kh[dst + i0] = bfloat(k0 * cs - k1 * sn);
  kh[dst + i1] = bfloat(k0 * sn + k1 * cs);
  vh[dst + i0] = qkv[row_base + 2u * hd + i0];
  vh[dst + i1] = qkv[row_base + 2u * hd + i1];
}

struct NcVisAttnArgs {
  uint N;
  uint H;
  float scale;
};

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_vis_attn(
    device const bfloat4* qh [[buffer(0)]],
    device const bfloat4* kh [[buffer(1)]],
    device const bfloat4* vh [[buffer(2)]],
    device bfloat4* out [[buffer(3)]],
    constant NcVisAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  if (h >= a.H || r >= a.N) return;
  const uint64_t hbase = uint64_t(h) * a.N * 32u;
  const float4 q = float4(qh[hbase + uint64_t(r) * 32u + lane]) * a.scale;
  float m = -INFINITY;
  float l = 0.0f;
  float4 acc = float4(0.0f);
  for (uint j = 0u; j < a.N; ++j) {
    const uint64_t off = hbase + uint64_t(j) * 32u + lane;
    const float sc = simd_sum(dot(q, float4(kh[off])));
    const float nm = max(m, sc);
    const float al = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
    const float pv = metal::exp(sc - nm);
    l = fma(l, al, pv);
    acc = fma(pv, float4(vh[off]), acc * al);
    m = nm;
  }
  out[(uint64_t(r) * a.H + h) * 32u + lane] = bfloat4(acc * (l > 0.0f ? (1.0f / l) : 0.0f));
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 nc_vis_nax_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Metal 4 NAX FlashAttention for Pixtral vision (D=128, bidirectional, shared TG K/V staging). 4 SGs/TG (64 Q rows).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_vis_attn_nax(
    device const bfloat* qh [[buffer(0)]],
    device const bfloat* kh [[buffer(1)]],
    device const bfloat* vh [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant NcVisAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u, BK = 32u, KVS = 136u, KVS4 = 17u;
  const uint h = tg.y;
  if (tg.x * 64u >= a.N || h >= a.H) return;
  const uint q0 = tg.x * 64u + sg * 16u;
  const bool q_active = q0 < a.N;
  const uint tid = sg * 32u + lane, c_u4 = tid & 15u, r_base = tid >> 4u;
  const short2 hm = nc_vis_nax_home(ushort(lane));
  const uint hy = uint(hm.y), hx = uint(hm.x);
  const uint qr0 = q0 + hy, qr1 = q0 + hy + 8u;
  const bool qok0 = qr0 < a.N, qok1 = qr1 < a.N;
  const uint64_t hbase = uint64_t(h) * a.N * D;
  const bfloat4 zbf = bfloat4(bfloat(0.0f));
  device const uint4* kh_u4 = (device const uint4*)(kh + hbase);
  device const uint4* vh_u4 = (device const uint4*)(vh + hbase);
  device const bfloat* qp0 = qh + hbase + uint64_t(qok0 ? qr0 : 0u) * D + hx;
  device const bfloat* qp1 = qh + hbase + uint64_t(qok1 ? qr1 : 0u) * D + hx;
  bfloat4 q_lo[8], q_hi[8];
  if (q_active) {
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < 8u; ++qi) {
      q_lo[qi] = qok0 ? *(device const bfloat4*)(qp0 + qi * 16u) : zbf;
      q_hi[qi] = qok1 ? *(device const bfloat4*)(qp1 + qi * 16u) : zbf;
    }
  }

  using namespace mpp::tensor_ops;
  constexpr auto shape_qk = matmul2d_descriptor(
      16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto shape_pv = matmul2d_descriptor(
      16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_qk, execution_simdgroup> op_qk;
  matmul2d<shape_pv, execution_simdgroup> op_pv;
  auto lq = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rk = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto lp = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rv = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o0 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o2 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o3 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

  threadgroup float Sf_all[4u * 16u * 32u];
  threadgroup bfloat Ps_all[4u * 16u * 32u];
  threadgroup float Al_all[4u * 16u];
  threadgroup uint4 kv_u4[BK * KVS4];
  threadgroup float* sf = Sf_all + sg * 512u;
  threadgroup bfloat* ps = Ps_all + sg * 512u;
  threadgroup float* al_tg = Al_all + sg * 16u;
  threadgroup bfloat* kv_tg = (threadgroup bfloat*)kv_u4;
  threadgroup const bfloat* kp0 = kv_tg + hy * KVS + hx;
  threadgroup const bfloat* kp1 = kp0 + 8u * KVS;
  threadgroup const bfloat* kp2 = kp0 + 16u * KVS;
  threadgroup const bfloat* kp3 = kp0 + 24u * KVS;
  float m_r[16], l_r[16];
  #pragma clang loop unroll(full)
  for (uint ri = 0u; ri < 16u; ++ri) { m_r[ri] = -INFINITY; l_r[ri] = 0.0f; }

  #define NC_VIS_LD1(SRC, S) { const uint r = r_base + (S), j = k0 + r; \
    kv_u4[r * KVS4 + c_u4] = (j < a.N) ? (SRC)[uint64_t(j) * 16u + c_u4] : uint4(0u); }
  #define NC_VIS_LOAD_KV(SRC) do { NC_VIS_LD1(SRC, 0u); NC_VIS_LD1(SRC, 8u); NC_VIS_LD1(SRC, 16u); NC_VIS_LD1(SRC, 24u); } while (0)
  for (uint k0 = 0u; k0 < a.N; k0 += BK) {
    NC_VIS_LOAD_KV(kh_u4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q_active) {
      auto s_acc = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
      #pragma clang loop unroll(full)
      for (short e = 0; e < 16; ++e) s_acc[e] = 0.0f;
      #pragma clang loop unroll(full)
      for (uint qi = 0u; qi < 8u; ++qi) {
        const uint dk = qi * 16u;
        const bfloat4 qa = q_lo[qi], qb = q_hi[qi];
        lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
        lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];
        const bfloat4 r0 = *(threadgroup const bfloat4*)(kp0 + dk), r1 = *(threadgroup const bfloat4*)(kp1 + dk);
        const bfloat4 r2 = *(threadgroup const bfloat4*)(kp2 + dk), r3 = *(threadgroup const bfloat4*)(kp3 + dk);
        rk[0] = r0[0]; rk[1] = r0[1]; rk[2] = r0[2]; rk[3] = r0[3];
        rk[4] = r1[0]; rk[5] = r1[1]; rk[6] = r1[2]; rk[7] = r1[3];
        rk[8] = r2[0]; rk[9] = r2[1]; rk[10] = r2[2]; rk[11] = r2[3];
        rk[12] = r3[0]; rk[13] = r3[1]; rk[14] = r3[2]; rk[15] = r3[3];
        op_qk.run(lq, rk, s_acc);
      }
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        sf[hy * 32u + hx + uint(e)] = s_acc[e];
        sf[(hy + 8u) * 32u + hx + uint(e)] = s_acc[4 + e];
        sf[hy * 32u + 16u + hx + uint(e)] = s_acc[8 + e];
        sf[(hy + 8u) * 32u + 16u + hx + uint(e)] = s_acc[12 + e];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const bool col_ok = (k0 + lane) < a.N;
      #pragma clang loop unroll(full)
      for (uint ri = 0u; ri < 16u; ++ri) {
        const float sc = col_ok ? (sf[ri * 32u + lane] * a.scale) : -INFINITY;
        const float mx = simd_max(sc);
        const float mn = max(m_r[ri], mx);
        const float al = (m_r[ri] == -INFINITY) ? 0.0f : metal::exp(m_r[ri] - mn);
        const float pv = col_ok ? metal::exp(sc - mn) : 0.0f;
        l_r[ri] = fma(l_r[ri], al, simd_sum(pv));
        m_r[ri] = mn;
        ps[ri * 32u + lane] = bfloat(pv);
        if (lane == 0u) al_tg[ri] = al;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    NC_VIS_LOAD_KV(vh_u4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q_active) {
      const float sc0 = al_tg[hy], sc1 = al_tg[hy + 8u];
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        o0[e] *= sc0; o0[8 + e] *= sc0; o0[4 + e] *= sc1; o0[12 + e] *= sc1;
        o1[e] *= sc0; o1[8 + e] *= sc0; o1[4 + e] *= sc1; o1[12 + e] *= sc1;
        o2[e] *= sc0; o2[8 + e] *= sc0; o2[4 + e] *= sc1; o2[12 + e] *= sc1;
        o3[e] *= sc0; o3[8 + e] *= sc0; o3[4 + e] *= sc1; o3[12 + e] *= sc1;
      }
      #define NC_VIS_PV_ONE(DOFF, OD, VA, VB) do { \
        const bfloat4 a0 = *(threadgroup const bfloat4*)((VA) + (DOFF)), a1 = *(threadgroup const bfloat4*)((VB) + (DOFF)); \
        const bfloat4 b0 = *(threadgroup const bfloat4*)((VA) + (DOFF) + 16u), b1 = *(threadgroup const bfloat4*)((VB) + (DOFF) + 16u); \
        rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3]; \
        rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3]; \
        rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3]; \
        rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3]; \
        op_pv.run(lp, rv, (OD)); \
      } while (0)
      #define NC_VIS_PV(PK, VA, VB) do { \
        const bfloat4 pa = *(threadgroup const bfloat4*)(ps + hy * 32u + (PK) + hx); \
        const bfloat4 pb = *(threadgroup const bfloat4*)(ps + (hy + 8u) * 32u + (PK) + hx); \
        lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3]; \
        lp[4] = pb[0]; lp[5] = pb[1]; lp[6] = pb[2]; lp[7] = pb[3]; \
        NC_VIS_PV_ONE(0u, o0, VA, VB); \
        NC_VIS_PV_ONE(32u, o1, VA, VB); \
        NC_VIS_PV_ONE(64u, o2, VA, VB); \
        NC_VIS_PV_ONE(96u, o3, VA, VB); \
      } while (0)
      NC_VIS_PV(0u, kp0, kp1);
      NC_VIS_PV(16u, kp2, kp3);
      #undef NC_VIS_PV
      #undef NC_VIS_PV_ONE
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #undef NC_VIS_LOAD_KV
  #undef NC_VIS_LD1

  if (!q_active) return;
  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 16u; ++ri) al_tg[ri] = l_r[ri] > 0.0f ? (1.0f / l_r[ri]) : 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const float il0 = al_tg[hy], il1 = al_tg[hy + 8u];
  if (qok0) {
    device bfloat* y0 = out + (uint64_t(qr0) * a.H + h) * D + hx;
    *(device bfloat4*)(y0 + 0u) = bfloat4(float4(o0[0], o0[1], o0[2], o0[3]) * il0);
    *(device bfloat4*)(y0 + 16u) = bfloat4(float4(o0[8], o0[9], o0[10], o0[11]) * il0);
    *(device bfloat4*)(y0 + 32u) = bfloat4(float4(o1[0], o1[1], o1[2], o1[3]) * il0);
    *(device bfloat4*)(y0 + 48u) = bfloat4(float4(o1[8], o1[9], o1[10], o1[11]) * il0);
    *(device bfloat4*)(y0 + 64u) = bfloat4(float4(o2[0], o2[1], o2[2], o2[3]) * il0);
    *(device bfloat4*)(y0 + 80u) = bfloat4(float4(o2[8], o2[9], o2[10], o2[11]) * il0);
    *(device bfloat4*)(y0 + 96u) = bfloat4(float4(o3[0], o3[1], o3[2], o3[3]) * il0);
    *(device bfloat4*)(y0 + 112u) = bfloat4(float4(o3[8], o3[9], o3[10], o3[11]) * il0);
  }
  if (qok1) {
    device bfloat* y1 = out + (uint64_t(qr1) * a.H + h) * D + hx;
    *(device bfloat4*)(y1 + 0u) = bfloat4(float4(o0[4], o0[5], o0[6], o0[7]) * il1);
    *(device bfloat4*)(y1 + 16u) = bfloat4(float4(o0[12], o0[13], o0[14], o0[15]) * il1);
    *(device bfloat4*)(y1 + 32u) = bfloat4(float4(o1[4], o1[5], o1[6], o1[7]) * il1);
    *(device bfloat4*)(y1 + 48u) = bfloat4(float4(o1[12], o1[13], o1[14], o1[15]) * il1);
    *(device bfloat4*)(y1 + 64u) = bfloat4(float4(o2[4], o2[5], o2[6], o2[7]) * il1);
    *(device bfloat4*)(y1 + 80u) = bfloat4(float4(o2[12], o2[13], o2[14], o2[15]) * il1);
    *(device bfloat4*)(y1 + 96u) = bfloat4(float4(o3[4], o3[5], o3[6], o3[7]) * il1);
    *(device bfloat4*)(y1 + 112u) = bfloat4(float4(o3[12], o3[13], o3[14], o3[15]) * il1);
  }
}
#endif

struct NcVisSwigluArgs {
  uint N;
  uint I;
};

kernel void nc_vis_swiglu(
    device const bfloat4* gate_up [[buffer(0)]],
    device bfloat4* out [[buffer(1)]],
    constant NcVisSwigluArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint i4 = a.I >> 2u;
  if (gid.x >= i4 || gid.y >= a.N) return;
  const uint64_t sb = uint64_t(gid.y) * (2u * i4);
  const float4 g = float4(gate_up[sb + gid.x]);
  const float4 u = float4(gate_up[sb + i4 + gid.x]);
  const float4 s = g / (1.0f + metal::exp(-g));
  out[uint64_t(gid.y) * i4 + gid.x] = bfloat4(s * u);
}

struct NcVisMergeArgs {
  uint gh;
  uint gw;
  uint D;
};

kernel void nc_vis_patch_merge(
    device const bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant NcVisMergeArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint mh = a.gh >> 1u;
  const uint mw = a.gw >> 1u;
  const uint tokens = mh * mw;
  const uint per = a.D * 4u;
  const uint within = gid.x;
  const uint tok = gid.y;
  if (within >= per || tok >= tokens) return;
  const uint ch = within >> 2u;
  const uint lane = within & 3u;
  const uint row = (tok / mw) * 2u + (lane >> 1u);
  const uint col = (tok % mw) * 2u + (lane & 1u);
  out[uint64_t(tok) * per + within] = x[(uint64_t(row) * a.gw + col) * a.D + ch];
}

struct NcVisGeluArgs {
  uint total4;
};

kernel void nc_vis_gelu_tanh(
    device bfloat4* x [[buffer(0)]],
    constant NcVisGeluArgs& a [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= a.total4) return;
  const float4 v = float4(x[i]);
  const float4 inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  x[i] = bfloat4(0.5f * v * (1.0f + metal::tanh(inner)));
}
