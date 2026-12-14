// DeepSeek V4.1 CSA2 sparse attention on Metal 4 NAX (16 heads x 32 keys, direct L1 KV, 7.7 KiB TG SRAM).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
#pragma clang fp contract(off)

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

#define TF_NAX_D 512u
#define TF_NAX_WIN 128u
#define TF_NAX_SEL 512u
#define TF_NAX_GRP 16u
#define TF_NAX_BLK 32u
#define TF_NAX_SLICE 128u
#define TF_NAX_LD_P 36u
#define TF_NAX_PART_STRIDE 514u
#define TF_NAX_NEG (-1e30f)

struct TfAttnNaxArgs {
  uint rows, heads;
  float scale;
  uint splits;
};

struct TfAttnNaxMeta {
  int pos, wofs, wbase, cofs, ncomp, rope, wlo, p2;
};

struct TfAttnNaxScratch {
  float spart[3][TF_NAX_GRP * TF_NAX_BLK];
  bfloat ps_hi[TF_NAX_GRP * TF_NAX_LD_P];
  bfloat ps_lo[TF_NAX_GRP * TF_NAX_LD_P];
  ulong kptr[TF_NAX_BLK];
  float m[TF_NAX_GRP];
  float l[TF_NAX_GRP];
  float alpha[TF_NAX_GRP];
  uint any_valid;
};

static_assert(sizeof(TfAttnNaxArgs) == 16u, "TfAttnNaxArgs ABI mismatch");
static_assert(sizeof(TfAttnNaxMeta) == 32u, "TfAttnNaxMeta ABI mismatch");

inline float tf_nax_max(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : max(a, b);
}

inline short2 tf_csa2_nax_home(ushort l) {
  return short2(short((l & 8u) + ((l & 1u) << 2u)), short(((l & 16u) >> 2u) | ((l >> 1u) & 3u)));
}

template <typename T, bool SPLIT>
inline void tf_attn_nax_row(const device bfloat* Q, const device bfloat* W, const device bfloat* C,
                            const device int* I, const device TfAttnNaxMeta* M, const device float* SK,
                            const device float* CS, device T* O, device float* PARTS, constant TfAttnNaxArgs& a,
                            uint3 tg, uint sg, uint lane, threadgroup TfAttnNaxScratch& sh) {
  const uint r = tg.x;
  const uint h0 = tg.y * TF_NAX_GRP;
  if (r >= a.rows || h0 >= a.heads) return;
  const uint nh = min(TF_NAX_GRP, a.heads - h0);
  const uint d0 = sg * TF_NAX_SLICE;

  const TfAttnNaxMeta m = M[r];
  const int win_lo = max(max(m.pos - int(TF_NAX_WIN) + 1, 0), m.wlo);
  const uint win_cnt = m.pos >= win_lo ? uint(m.pos - win_lo + 1) : 0u;
  const uint ncomp = m.ncomp > 0 ? uint(m.ncomp) : 0u;
  const uint total = win_cnt + ncomp;
  const uint splits = SPLIT ? max(a.splits, 1u) : 1u;
  const uint split = SPLIT ? tg.z : 0u;
  const uint per = (total + splits - 1u) / splits;
  const uint j_begin = split * per;
  const uint j_end = min(total, j_begin + per);

  const short2 hm = tf_csa2_nax_home(ushort(lane));
  const uint hy = uint(hm.y), hx = uint(hm.x);
  const bool h0_ok = hy < nh, h1_ok = (hy + 8u) < nh;

  if (sg == 0u && lane < TF_NAX_GRP) {
    sh.m[lane] = TF_NAX_NEG;
    sh.l[lane] = 0.0f;
    sh.alpha[lane] = 1.0f;
  }

  // Keep this simdgroup's 16 x 128 BF16 Q slice resident in registers across the entire key loop.
  const device bfloat* qp0 = Q + (ulong(r) * a.heads + h0 + (h0_ok ? hy : 0u)) * TF_NAX_D + d0 + hx;
  const device bfloat* qp1 = Q + (ulong(r) * a.heads + h0 + (h1_ok ? (hy + 8u) : 0u)) * TF_NAX_D + d0 + hx;
  bfloat4 q_lo[8], q_hi[8];
  #pragma clang loop unroll(full)
  for (uint dk = 0u; dk < 8u; ++dk) {
    q_lo[dk] = h0_ok ? *(const device bfloat4*)(qp0 + dk * 16u) : bfloat4(bfloat(0.0f));
    q_hi[dk] = h1_ok ? *(const device bfloat4*)(qp1 + dk * 16u) : bfloat4(bfloat(0.0f));
  }

  using namespace mpp::tensor_ops;
  constexpr auto shape_qk = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto shape_pv = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_qk, execution_simdgroup> op_qk;
  matmul2d<shape_pv, execution_simdgroup> op_pv;
  auto lq = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rk = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto lp = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto lp_lo = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rv = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o0 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o2 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o3 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

  const ulong w_addr = ulong(W);
  const ulong c_addr = ulong(C);
  uint split_valid = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint j0 = j_begin; j0 < j_end; j0 += TF_NAX_BLK) {
    // 1. Warp 0 resolves up to 32 key row pointers (0 = masked/invalid).
    if (sg == 0u) {
      ulong ptr = 0ul;
      const uint slot = j0 + lane;
      if (slot < j_end) {
        if (slot < win_cnt) {
          const int t = win_lo + int(slot);
          const uint wrow = uint(m.wofs + (m.wbase < 0 ? (t & int(TF_NAX_WIN - 1u)) : (t - m.wbase)));
          ptr = w_addr + ulong(wrow) * (TF_NAX_D * 2ul);
        } else {
          const int idx = I[ulong(r) * TF_NAX_SEL + (slot - win_cnt)];
          if (idx >= 0) ptr = c_addr + ulong(uint(m.cofs + idx)) * (TF_NAX_D * 2ul);
        }
      }
      sh.kptr[lane] = ptr;
      const bool any = simd_any(ptr != 0ul);
      if (lane == 0u) sh.any_valid = any ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sh.any_valid == 0u) continue;
    split_valid = 1u;

    // 2. Partial S = Q(16x128) @ K(32x128)^T via 8 Metal 4 NAX 16x32x16 ops directly from L1-cached K rows.
    const ulong kp0 = sh.kptr[hy], kp1 = sh.kptr[hy + 8u];
    const ulong kp2 = sh.kptr[hy + 16u], kp3 = sh.kptr[hy + 24u];
    const device bfloat* ka0 = kp0 ? ((const device bfloat*)kp0 + d0 + hx) : nullptr;
    const device bfloat* ka1 = kp1 ? ((const device bfloat*)kp1 + d0 + hx) : nullptr;
    const device bfloat* ka2 = kp2 ? ((const device bfloat*)kp2 + d0 + hx) : nullptr;
    const device bfloat* ka3 = kp3 ? ((const device bfloat*)kp3 + d0 + hx) : nullptr;

    auto s_acc = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) s_acc[e] = 0.0f;

    #pragma clang loop unroll(full)
    for (uint dk = 0u; dk < 8u; ++dk) {
      const uint doff = dk * 16u;
      const bfloat4 qa = q_lo[dk], qb = q_hi[dk];
      lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
      lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];
      const bfloat4 r0 = ka0 ? *(const device bfloat4*)(ka0 + doff) : bfloat4(bfloat(0.0f));
      const bfloat4 r1 = ka1 ? *(const device bfloat4*)(ka1 + doff) : bfloat4(bfloat(0.0f));
      const bfloat4 r2 = ka2 ? *(const device bfloat4*)(ka2 + doff) : bfloat4(bfloat(0.0f));
      const bfloat4 r3 = ka3 ? *(const device bfloat4*)(ka3 + doff) : bfloat4(bfloat(0.0f));
      rk[0] = r0[0]; rk[1] = r0[1]; rk[2] = r0[2]; rk[3] = r0[3];
      rk[4] = r1[0]; rk[5] = r1[1]; rk[6] = r1[2]; rk[7] = r1[3];
      rk[8] = r2[0]; rk[9] = r2[1]; rk[10] = r2[2]; rk[11] = r2[3];
      rk[12] = r3[0]; rk[13] = r3[1]; rk[14] = r3[2]; rk[15] = r3[3];
      op_qk.run(lq, rk, s_acc);
    }

    if (sg > 0u) {
      threadgroup float* sp = sh.spart[sg - 1u];
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        sp[hy * 32u + hx + uint(e)] = s_acc[e];
        sp[hy * 32u + 16u + hx + uint(e)] = s_acc[8 + e];
        sp[(hy + 8u) * 32u + hx + uint(e)] = s_acc[4 + e];
        sp[(hy + 8u) * 32u + 16u + hx + uint(e)] = s_acc[12 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Online fp32 softmax on sg == 0 (all 16 heads x 32 keys in 2 shuffles, NaN-preserving).
    if (sg == 0u) {
      float sl0[4], sl1[4], sh0[4], sh1[4];
      bool ok_a[4], ok_b[4];
      float mx0 = -INFINITY, mx1 = -INFINITY;
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        const uint ka_idx = hx + uint(e), kb_idx = 16u + ka_idx;
        ok_a[e] = sh.kptr[ka_idx] != 0ul;
        ok_b[e] = sh.kptr[kb_idx] != 0ul;
        const uint ia0 = hy * 32u + ka_idx, ib0 = hy * 32u + kb_idx;
        const uint ia1 = (hy + 8u) * 32u + ka_idx, ib1 = (hy + 8u) * 32u + kb_idx;
        const float va0 = (s_acc[e] + sh.spart[0][ia0]) + (sh.spart[1][ia0] + sh.spart[2][ia0]);
        const float vb0 = (s_acc[8 + e] + sh.spart[0][ib0]) + (sh.spart[1][ib0] + sh.spart[2][ib0]);
        const float va1 = (s_acc[4 + e] + sh.spart[0][ia1]) + (sh.spart[1][ia1] + sh.spart[2][ia1]);
        const float vb1 = (s_acc[12 + e] + sh.spart[0][ib1]) + (sh.spart[1][ib1] + sh.spart[2][ib1]);
        sl0[e] = ok_a[e] ? (va0 * a.scale) : -INFINITY;
        sl1[e] = ok_b[e] ? (vb0 * a.scale) : -INFINITY;
        sh0[e] = ok_a[e] ? (va1 * a.scale) : -INFINITY;
        sh1[e] = ok_b[e] ? (vb1 * a.scale) : -INFINITY;
        mx0 = tf_nax_max(mx0, tf_nax_max(sl0[e], sl1[e]));
        mx1 = tf_nax_max(mx1, tf_nax_max(sh0[e], sh1[e]));
      }
      mx0 = tf_nax_max(mx0, simd_shuffle_xor(mx0, ushort(1)));
      mx0 = tf_nax_max(mx0, simd_shuffle_xor(mx0, ushort(8)));
      mx1 = tf_nax_max(mx1, simd_shuffle_xor(mx1, ushort(1)));
      mx1 = tf_nax_max(mx1, simd_shuffle_xor(mx1, ushort(8)));

      const float old_m0 = sh.m[hy], old_m1 = sh.m[hy + 8u];
      const float mn0 = tf_nax_max(old_m0, mx0), mn1 = tf_nax_max(old_m1, mx1);
      const float c0 = isnan(mn0) ? NAN : (mn0 > old_m0 ? precise::exp(old_m0 - mn0) : 1.0f);
      const float c1 = isnan(mn1) ? NAN : (mn1 > old_m1 ? precise::exp(old_m1 - mn1) : 1.0f);

      float sum0 = 0.0f, sum1 = 0.0f;
      bfloat4 p0a, p0b, p1a, p1b, q0a, q0b, q1a, q1b;
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        const float ea0 = ok_a[e] ? precise::exp(sl0[e] - mn0) : 0.0f;
        const float eb0 = ok_b[e] ? precise::exp(sl1[e] - mn0) : 0.0f;
        const float ea1 = ok_a[e] ? precise::exp(sh0[e] - mn1) : 0.0f;
        const float eb1 = ok_b[e] ? precise::exp(sh1[e] - mn1) : 0.0f;
        sum0 += ea0 + eb0;
        sum1 += ea1 + eb1;
        p0a[e] = bfloat(ea0); q0a[e] = bfloat(ea0 - float(p0a[e]));
        p0b[e] = bfloat(eb0); q0b[e] = bfloat(eb0 - float(p0b[e]));
        p1a[e] = bfloat(ea1); q1a[e] = bfloat(ea1 - float(p1a[e]));
        p1b[e] = bfloat(eb1); q1b[e] = bfloat(eb1 - float(p1b[e]));
      }
      sum0 += simd_shuffle_xor(sum0, ushort(1));
      sum0 += simd_shuffle_xor(sum0, ushort(8));
      sum1 += simd_shuffle_xor(sum1, ushort(1));
      sum1 += simd_shuffle_xor(sum1, ushort(8));
      *(threadgroup bfloat4*)(sh.ps_hi + hy * TF_NAX_LD_P + hx) = p0a;
      *(threadgroup bfloat4*)(sh.ps_hi + hy * TF_NAX_LD_P + 16u + hx) = p0b;
      *(threadgroup bfloat4*)(sh.ps_hi + (hy + 8u) * TF_NAX_LD_P + hx) = p1a;
      *(threadgroup bfloat4*)(sh.ps_hi + (hy + 8u) * TF_NAX_LD_P + 16u + hx) = p1b;
      *(threadgroup bfloat4*)(sh.ps_lo + hy * TF_NAX_LD_P + hx) = q0a;
      *(threadgroup bfloat4*)(sh.ps_lo + hy * TF_NAX_LD_P + 16u + hx) = q0b;
      *(threadgroup bfloat4*)(sh.ps_lo + (hy + 8u) * TF_NAX_LD_P + hx) = q1a;
      *(threadgroup bfloat4*)(sh.ps_lo + (hy + 8u) * TF_NAX_LD_P + 16u + hx) = q1b;
      if (hx == 0u) {
        sh.m[hy] = mn0;
        sh.m[hy + 8u] = mn1;
        sh.l[hy] = sh.l[hy] * c0 + sum0;
        sh.l[hy + 8u] = sh.l[hy + 8u] * c1 + sum1;
        sh.alpha[hy] = c0;
        sh.alpha[hy + 8u] = c1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Per-head accumulator rescaling + O(16x128) += P(16x32) @ V(32x128) from L1-hot K/V rows.
    const float sc0 = sh.alpha[hy], sc1 = sh.alpha[hy + 8u];
    if (simd_any(sc0 != 1.0f || sc1 != 1.0f)) {
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        o0[e] *= sc0; o0[8 + e] *= sc0; o0[4 + e] *= sc1; o0[12 + e] *= sc1;
        o1[e] *= sc0; o1[8 + e] *= sc0; o1[4 + e] *= sc1; o1[12 + e] *= sc1;
        o2[e] *= sc0; o2[8 + e] *= sc0; o2[4 + e] *= sc1; o2[12 + e] *= sc1;
        o3[e] *= sc0; o3[8 + e] *= sc0; o3[4 + e] *= sc1; o3[12 + e] *= sc1;
      }
    }

#define TF_CSA2_NAX_PV_TILE(OO, DC, VP0, VP1) \
    do { \
      const bfloat4 a0 = (VP0) ? *(const device bfloat4*)((VP0) + (DC)) : bfloat4(bfloat(0.0f)); \
      const bfloat4 a1 = (VP1) ? *(const device bfloat4*)((VP1) + (DC)) : bfloat4(bfloat(0.0f)); \
      const bfloat4 b0 = (VP0) ? *(const device bfloat4*)((VP0) + (DC) + 16u) : bfloat4(bfloat(0.0f)); \
      const bfloat4 b1 = (VP1) ? *(const device bfloat4*)((VP1) + (DC) + 16u) : bfloat4(bfloat(0.0f)); \
      rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3]; \
      rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3]; \
      rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3]; \
      rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3]; \
      op_pv.run(lp, rv, OO); \
      op_pv.run(lp_lo, rv, OO); \
    } while (0)

    // pk = 0..15 (ka0, ka1) then pk = 16..31 (ka2, ka3)
    {
      const bfloat4 pa = *(const threadgroup bfloat4*)(sh.ps_hi + hy * TF_NAX_LD_P + hx);
      const bfloat4 pb = *(const threadgroup bfloat4*)(sh.ps_hi + (hy + 8u) * TF_NAX_LD_P + hx);
      const bfloat4 la = *(const threadgroup bfloat4*)(sh.ps_lo + hy * TF_NAX_LD_P + hx);
      const bfloat4 lb = *(const threadgroup bfloat4*)(sh.ps_lo + (hy + 8u) * TF_NAX_LD_P + hx);
      lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3];
      lp[4] = pb[0]; lp[5] = pb[1]; lp[6] = pb[2]; lp[7] = pb[3];
      lp_lo[0] = la[0]; lp_lo[1] = la[1]; lp_lo[2] = la[2]; lp_lo[3] = la[3];
      lp_lo[4] = lb[0]; lp_lo[5] = lb[1]; lp_lo[6] = lb[2]; lp_lo[7] = lb[3];
      TF_CSA2_NAX_PV_TILE(o0, 0u, ka0, ka1);
      TF_CSA2_NAX_PV_TILE(o1, 32u, ka0, ka1);
      TF_CSA2_NAX_PV_TILE(o2, 64u, ka0, ka1);
      TF_CSA2_NAX_PV_TILE(o3, 96u, ka0, ka1);
    }
    {
      const bfloat4 pa = *(const threadgroup bfloat4*)(sh.ps_hi + hy * TF_NAX_LD_P + 16u + hx);
      const bfloat4 pb = *(const threadgroup bfloat4*)(sh.ps_hi + (hy + 8u) * TF_NAX_LD_P + 16u + hx);
      const bfloat4 la = *(const threadgroup bfloat4*)(sh.ps_lo + hy * TF_NAX_LD_P + 16u + hx);
      const bfloat4 lb = *(const threadgroup bfloat4*)(sh.ps_lo + (hy + 8u) * TF_NAX_LD_P + 16u + hx);
      lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3];
      lp[4] = pb[0]; lp[5] = pb[1]; lp[6] = pb[2]; lp[7] = pb[3];
      lp_lo[0] = la[0]; lp_lo[1] = la[1]; lp_lo[2] = la[2]; lp_lo[3] = la[3];
      lp_lo[4] = lb[0]; lp_lo[5] = lb[1]; lp_lo[6] = lb[2]; lp_lo[7] = lb[3];
      TF_CSA2_NAX_PV_TILE(o0, 0u, ka2, ka3);
      TF_CSA2_NAX_PV_TILE(o1, 32u, ka2, ka3);
      TF_CSA2_NAX_PV_TILE(o2, 64u, ka2, ka3);
      TF_CSA2_NAX_PV_TILE(o3, 96u, ka2, ka3);
    }
#undef TF_CSA2_NAX_PV_TILE
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (SPLIT) {
    const ulong base_head = (ulong(r) * splits + split) * a.heads + h0;
    if (sg == 0u && lane < nh) {
      device float* hp = PARTS + (base_head + lane) * TF_NAX_PART_STRIDE;
      hp[0] = split_valid != 0u ? sh.m[lane] : -INFINITY;
      hp[1] = split_valid != 0u ? sh.l[lane] : 0.0f;
    }
    if (split_valid != 0u) {
#define TF_CSA2_NAX_STORE_PART(OO, DC) \
      do { \
        if (h0_ok) { \
          device float* dst = PARTS + (base_head + hy) * TF_NAX_PART_STRIDE + 2ul + d0 + (DC); \
          for (short e = 0; e < 4; ++e) { dst[hx + uint(e)] = OO[e]; dst[16u + hx + uint(e)] = OO[8 + e]; } \
        } \
        if (h1_ok) { \
          device float* dst = PARTS + (base_head + hy + 8u) * TF_NAX_PART_STRIDE + 2ul + d0 + (DC); \
          for (short e = 0; e < 4; ++e) { dst[hx + uint(e)] = OO[4 + e]; dst[16u + hx + uint(e)] = OO[12 + e]; } \
        } \
      } while (0)
      TF_CSA2_NAX_STORE_PART(o0, 0u);
      TF_CSA2_NAX_STORE_PART(o1, 32u);
      TF_CSA2_NAX_STORE_PART(o2, 64u);
      TF_CSA2_NAX_STORE_PART(o3, 96u);
#undef TF_CSA2_NAX_STORE_PART
    }
    return;
  }

  // Single-split direct store: sink normalization and inverse RoPE on dims 448..511 (sg == 3, dc >= 64).
  const device float* cs_row = CS + ulong(m.pos + m.rope) * 64ul;
  auto store_pair = [&](device T* obase, uint col, float v0, float v1, float af, float den, bool do_rope) {
    float x0 = (v0 * af) / den;
    float x1 = (v1 * af) / den;
    if (do_rope) {
      const uint pr = (d0 + col - 448u) >> 1u;
      const float cc = cs_row[pr], sn = cs_row[32u + pr];
      const float ne = fma(x0, cc, x1 * sn);
      const float no = fma(x1, cc, -(x0 * sn));
      x0 = ne;
      x1 = no;
    }
    obase[col] = T(x0);
    obase[col + 1u] = T(x1);
  };

#define TF_CSA2_NAX_STORE_OUT(OO, DC, ROPE) \
  do { \
    if (h0_ok) { \
      const uint h = h0 + hy; \
      const float mh = sh.m[hy], sink = SK[h], top = sink > mh ? sink : mh; \
      const float af = precise::exp(mh - top), den = fma(sh.l[hy], af, precise::exp(sink - top)); \
      device T* ob = O + (ulong(r) * a.heads + h) * TF_NAX_D + d0; \
      store_pair(ob, (DC) + hx, OO[0], OO[1], af, den, ROPE); \
      store_pair(ob, (DC) + hx + 2u, OO[2], OO[3], af, den, ROPE); \
      store_pair(ob, (DC) + 16u + hx, OO[8], OO[9], af, den, ROPE); \
      store_pair(ob, (DC) + 16u + hx + 2u, OO[10], OO[11], af, den, ROPE); \
    } \
    if (h1_ok) { \
      const uint h = h0 + hy + 8u; \
      const float mh = sh.m[hy + 8u], sink = SK[h], top = sink > mh ? sink : mh; \
      const float af = precise::exp(mh - top), den = fma(sh.l[hy + 8u], af, precise::exp(sink - top)); \
      device T* ob = O + (ulong(r) * a.heads + h) * TF_NAX_D + d0; \
      store_pair(ob, (DC) + hx, OO[4], OO[5], af, den, ROPE); \
      store_pair(ob, (DC) + hx + 2u, OO[6], OO[7], af, den, ROPE); \
      store_pair(ob, (DC) + 16u + hx, OO[12], OO[13], af, den, ROPE); \
      store_pair(ob, (DC) + 16u + hx + 2u, OO[14], OO[15], af, den, ROPE); \
    } \
  } while (0)
  TF_CSA2_NAX_STORE_OUT(o0, 0u, false);
  TF_CSA2_NAX_STORE_OUT(o1, 32u, false);
  TF_CSA2_NAX_STORE_OUT(o2, 64u, sg == 3u);
  TF_CSA2_NAX_STORE_OUT(o3, 96u, sg == 3u);
#undef TF_CSA2_NAX_STORE_OUT
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_nax(
    const device bfloat* Q [[buffer(0)]], const device bfloat* W [[buffer(1)]], const device bfloat* C [[buffer(2)]],
    const device int* I [[buffer(3)]], const device TfAttnNaxMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnNaxArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnNaxScratch sh;
  tf_attn_nax_row<T, false>(Q, W, C, I, M, SK, CS, O, nullptr, a, tg, sg, lane, sh);
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_nax_segs(
    const device bfloat* Q [[buffer(0)]], const device int* I [[buffer(3)]],
    const device TfAttnNaxMeta* M [[buffer(4)]], const device float* SK [[buffer(5)]],
    const device float* CS [[buffer(6)]], device T* O [[buffer(7)]], constant TfAttnNaxArgs& a [[buffer(8)]],
    const device TfDsv41Seg* SG [[buffer(9)]], const device int* RS [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnNaxScratch sh;
  const TfDsv41Seg s = SG[tg.x >= a.rows ? 0 : RS[tg.x]];
  tf_attn_nax_row<T, false>(Q, (const device bfloat*)s.window, (const device bfloat*)s.comp, I, M, SK, CS, O,
                            nullptr, a, tg, sg, lane, sh);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_nax_part(
    const device bfloat* Q [[buffer(0)]], const device bfloat* W [[buffer(1)]], const device bfloat* C [[buffer(2)]],
    const device int* I [[buffer(3)]], const device TfAttnNaxMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device float* PARTS [[buffer(7)]],
    constant TfAttnNaxArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnNaxScratch sh;
  tf_attn_nax_row<float, true>(Q, W, C, I, M, SK, CS, nullptr, PARTS, a, tg, sg, lane, sh);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_nax_part_segs(
    const device bfloat* Q [[buffer(0)]], const device int* I [[buffer(3)]],
    const device TfAttnNaxMeta* M [[buffer(4)]], const device float* SK [[buffer(5)]],
    const device float* CS [[buffer(6)]], device float* PARTS [[buffer(7)]], constant TfAttnNaxArgs& a [[buffer(8)]],
    const device TfDsv41Seg* SG [[buffer(9)]], const device int* RS [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnNaxScratch sh;
  const TfDsv41Seg s = SG[tg.x >= a.rows ? 0 : RS[tg.x]];
  tf_attn_nax_row<float, true>(Q, (const device bfloat*)s.window, (const device bfloat*)s.comp, I, M, SK, CS,
                               nullptr, PARTS, a, tg, sg, lane, sh);
}

template [[host_name("tf_dsv41_attn_nax_f32")]] [[kernel]] decltype(tf_dsv41_attn_nax<float>) tf_dsv41_attn_nax<float>;
template [[host_name("tf_dsv41_attn_nax_bf16")]] [[kernel]] decltype(tf_dsv41_attn_nax<bfloat>) tf_dsv41_attn_nax<bfloat>;
template [[host_name("tf_dsv41_attn_nax_segs_bf16")]] [[kernel]] decltype(tf_dsv41_attn_nax_segs<bfloat>) tf_dsv41_attn_nax_segs<bfloat>;
#endif
