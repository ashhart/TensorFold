// Clean-room Metal 4.1 (M5/M6) hardware tensor-unit FlashAttention-2 prefill for HD=256 and HD=128.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define UNROLL _Pragma("clang loop unroll(full)")

struct AttnFlashParamsQk {
  uint rows;
  uint num_heads;
  uint num_kv_heads;
  uint qkv_stride;
  uint sums_stride;
  float scale;
  uint splits;
  uint base_pos;
  uint is_tree;
  uint sliding_window;
  float softcap;
};

// NAX FlashAttention prefill, HD=256 gated GQA, BK=64; grid ((rows + 15) / 16, num_heads, 1) of 128 threads.
kernel void attn_nax_hd256_prefill(const device bfloat* q_in [[buffer(0)]],
                                   const device bfloat* qkv_buf [[buffer(1)]],
                                   const device bfloat* k_cache [[buffer(2)]],
                                   const device bfloat* v_cache [[buffer(3)]],
                                   const device uint* seq_lens [[buffer(4)]],
                                   device bfloat* out [[buffer(5)]],
                                   device float* sums [[buffer(6)]],
                                   constant AttnFlashParamsQk& p [[buffer(7)]],
                                   uint2 grp [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint HD = 256;
  const uint q_tile = grp.x * 16;
  const uint head = grp.y;
  if (q_tile >= p.rows || head >= p.num_heads) return;

  const uint tid = sg * 32 + lane;
  const uint kv_head = head / (p.num_heads / p.num_kv_heads);
  const int kv_stride = (int)(p.num_kv_heads * HD);
  const int kh_off = (int)(kv_head * HD);

  threadgroup bfloat tg_q[16][HD];
  threadgroup float tg_s[16][64];
  threadgroup bfloat tg_p[16][64];
  threadgroup float tg_m[16];
  threadgroup float tg_l[16];
  threadgroup float tg_alpha[16];
  threadgroup uint tg_seq[16];

  const uint v_row = tid >> 6;
  const uint v_col = (tid & 63u) * 4;
  UNROLL for (uint r0 = 0; r0 < 16; r0 += 2) {
    const uint r = r0 + v_row;
    const uint qr = q_tile + r;
    vec<bfloat, 4> qv = vec<bfloat, 4>(bfloat(0.0f));
    if (qr < p.rows) {
      const float4 f = float4(*(const device vec<bfloat, 4>*)(q_in + (size_t)(qr * p.num_heads + head) * HD + v_col));
      qv = vec<bfloat, 4>(f * p.scale);
    }
    *(threadgroup vec<bfloat, 4>*)(&tg_q[r][v_col]) = qv;
  }
  if (tid < 16) {
    tg_m[tid] = -INFINITY;
    tg_l[tid] = 0.0f;
    tg_seq[tid] = (q_tile + tid < p.rows) ? seq_lens[q_tile + tid] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint last_q = min(p.rows - 1, q_tile + 15);
  const uint max_kv = seq_lens[last_q];
  const uint first_seq = seq_lens[q_tile];
  const uint k_start = (p.sliding_window != 0 && first_seq > p.sliding_window)
                           ? ((first_seq - p.sliding_window) & ~63u)
                           : 0u;

  constexpr auto desc_qk = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroup> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(16, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tq(&tg_q[0][0], dextents<int32_t, 2>(HD, 16));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk_dev((device bfloat*)k_cache, dextents<int32_t, 2>(kv_stride, (int)max_kv));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tv_dev((device bfloat*)v_cache, dextents<int32_t, 2>(kv_stride, (int)max_kv));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tp(&tg_p[0][0], dextents<int32_t, 2>(64, 16));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> ts_out(&tg_s[0][0], dextents<int32_t, 2>(64, 16));

  auto LX_qk = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto S_acc = op_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX_qk)>, decltype(tk_dev), float>();
  auto LX_pv = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto PV_dst = op_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX_pv)>, decltype(tv_dev), float>();

  const auto pv_home = PV_dst.get_multidimensional_index(ushort(0));
  const int pv_c0 = pv_home[0];
  const int pv_r0 = pv_home[1];

  float4 o0_00 = 0.0f, o0_01 = 0.0f, o0_10 = 0.0f, o0_11 = 0.0f;
  float4 o1_00 = 0.0f, o1_01 = 0.0f, o1_10 = 0.0f, o1_11 = 0.0f;

  for (uint k0 = k_start; k0 < max_kv; k0 += 64) {
    UNROLL for (ushort i = 0; i < S_acc.get_capacity(); i++) S_acc[i] = 0.0f;
    const int k_row = (int)(k0 + sg * 16);
    if (k_row < (int)max_kv) {
      UNROLL for (int d = 0; d < (int)HD; d += 64) {
        auto sq = tq.slice(d, 0);
        auto sk = tk_dev.slice(kh_off + d, k_row);
        LX_qk.load(sq);
        op_qk.run(LX_qk, sk, S_acc);
      }
    }
    auto ts_slice = ts_out.slice((int)sg * 16, 0);
    S_acc.store(ts_slice);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    UNROLL for (uint rr = 0; rr < 4; rr++) {
      const uint r = sg * 4 + rr;
      const uint my_len = tg_seq[r];
      const uint sw_lo = (p.sliding_window != 0 && my_len > p.sliding_window) ? (my_len - p.sliding_window) : 0u;
      const uint k_pos0 = k0 + lane;
      const uint k_pos1 = k0 + 32 + lane;
      float sc0 = (k_pos0 < my_len && k_pos0 >= sw_lo) ? tg_s[r][lane] : -INFINITY;
      float sc1 = (k_pos1 < my_len && k_pos1 >= sw_lo) ? tg_s[r][32 + lane] : -INFINITY;
      if (p.softcap > 0.0f) {
        if (sc0 > -INFINITY) sc0 = p.softcap * tanh(sc0 / p.softcap);
        if (sc1 > -INFINITY) sc1 = p.softcap * tanh(sc1 / p.softcap);
      }
      const float rmax = simd_max(max(sc0, sc1));
      const float old_m = tg_m[r];
      float alpha = 1.0f;
      float pr0 = 0.0f, pr1 = 0.0f;
      if (rmax > -INFINITY) {
        const float new_m = max(old_m, rmax);
        alpha = (old_m == -INFINITY) ? 0.0f : exp(old_m - new_m);
        pr0 = (sc0 > -INFINITY) ? exp(sc0 - new_m) : 0.0f;
        pr1 = (sc1 > -INFINITY) ? exp(sc1 - new_m) : 0.0f;
        const float rsum = simd_sum(pr0 + pr1);
        if (lane == 0) {
          tg_l[r] = fma(tg_l[r], alpha, rsum);
          tg_m[r] = new_m;
          tg_alpha[r] = alpha;
        }
      } else if (lane == 0) {
        tg_alpha[r] = 1.0f;
      }
      tg_p[r][lane] = bfloat(pr0);
      tg_p[r][32 + lane] = bfloat(pr1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float a0 = tg_alpha[pv_r0];
    const float a1 = tg_alpha[pv_r0 + 8];
    auto sp = tp.slice(0, 0);
    LX_pv.load(sp);
    {
      auto sv0 = tv_dev.slice(kh_off + (int)sg * 64, (int)k0);
      op_pv.run(LX_pv, sv0, PV_dst);
      o0_00 = fma(o0_00, float4(a0), float4(PV_dst[0],  PV_dst[1],  PV_dst[2],  PV_dst[3]));
      o0_01 = fma(o0_01, float4(a1), float4(PV_dst[4],  PV_dst[5],  PV_dst[6],  PV_dst[7]));
      o0_10 = fma(o0_10, float4(a0), float4(PV_dst[8],  PV_dst[9],  PV_dst[10], PV_dst[11]));
      o0_11 = fma(o0_11, float4(a1), float4(PV_dst[12], PV_dst[13], PV_dst[14], PV_dst[15]));
    }
    {
      auto sv1 = tv_dev.slice(kh_off + (int)sg * 64 + 32, (int)k0);
      op_pv.run(LX_pv, sv1, PV_dst);
      o1_00 = fma(o1_00, float4(a0), float4(PV_dst[0],  PV_dst[1],  PV_dst[2],  PV_dst[3]));
      o1_01 = fma(o1_01, float4(a1), float4(PV_dst[4],  PV_dst[5],  PV_dst[6],  PV_dst[7]));
      o1_10 = fma(o1_10, float4(a0), float4(PV_dst[8],  PV_dst[9],  PV_dst[10], PV_dst[11]));
      o1_11 = fma(o1_11, float4(a1), float4(PV_dst[12], PV_dst[13], PV_dst[14], PV_dst[15]));
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv0 = (tg_l[pv_r0] > 0.0f) ? (1.0f / tg_l[pv_r0]) : 0.0f;
  const float inv1 = (tg_l[pv_r0 + 8] > 0.0f) ? (1.0f / tg_l[pv_r0 + 8]) : 0.0f;
  const int col_base = (int)sg * 64 + pv_c0;
  auto apply_gate_store = [&](uint qr, uint r_loc, float inv_l, float4 v0, float4 v1, float4 v2, float4 v3) {
    if (qr >= p.rows) return;
    const device bfloat* gptr = qkv_buf + (size_t)qr * p.qkv_stride + (size_t)(head * 2 + 1) * HD + col_base;
    device bfloat* optr = out + (size_t)(qr * p.num_heads + head) * HD + col_base;
    auto sig4 = [](float4 x) { return 1.0f / (1.0f + exp(-x)); };
    const vec<bfloat, 4> y0 = vec<bfloat, 4>(v0 * inv_l * sig4(float4(*(const device vec<bfloat, 4>*)(gptr))));
    const vec<bfloat, 4> y1 = vec<bfloat, 4>(v1 * inv_l * sig4(float4(*(const device vec<bfloat, 4>*)(gptr + 16))));
    const vec<bfloat, 4> y2 = vec<bfloat, 4>(v2 * inv_l * sig4(float4(*(const device vec<bfloat, 4>*)(gptr + 32))));
    const vec<bfloat, 4> y3 = vec<bfloat, 4>(v3 * inv_l * sig4(float4(*(const device vec<bfloat, 4>*)(gptr + 48))));
    *(device vec<bfloat, 4>*)(optr)      = y0;
    *(device vec<bfloat, 4>*)(optr + 16) = y1;
    *(device vec<bfloat, 4>*)(optr + 32) = y2;
    *(device vec<bfloat, 4>*)(optr + 48) = y3;
    *(threadgroup vec<bfloat, 4>*)(&tg_q[r_loc][col_base])      = y0;
    *(threadgroup vec<bfloat, 4>*)(&tg_q[r_loc][col_base + 16]) = y1;
    *(threadgroup vec<bfloat, 4>*)(&tg_q[r_loc][col_base + 32]) = y2;
    *(threadgroup vec<bfloat, 4>*)(&tg_q[r_loc][col_base + 48]) = y3;
  };
  apply_gate_store(q_tile + pv_r0,     pv_r0,     inv0, o0_00, o0_10, o1_00, o1_10);
  apply_gate_store(q_tile + pv_r0 + 8, pv_r0 + 8, inv1, o0_01, o0_11, o1_01, o1_11);
  if (p.sums_stride != 0) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint g_off = sg * 64;
    for (uint r = 0; r < 16; r++) {
      const uint qr = q_tile + r;
      if (qr >= p.rows) break;
      const float gs = simd_sum(float(tg_q[r][g_off + lane]) + float(tg_q[r][g_off + 32 + lane]));
      if (lane == 0) sums[(size_t)(head * 4 + sg) * p.sums_stride + qr] = gs;
    }
  }
}

// NAX FlashAttention prefill, HD=128, BK=64; grid ((rows + 15) / 16, num_heads, 1) of 128 threads.
kernel void attn_nax_hd128_prefill(const device bfloat* q_in [[buffer(0)]],
                                   const device bfloat* k_cache [[buffer(1)]],
                                   const device bfloat* v_cache [[buffer(2)]],
                                   const device uint* seq_lens [[buffer(3)]],
                                   device bfloat* out [[buffer(4)]],
                                   device float* sums [[buffer(5)]],
                                   constant AttnFlashParamsQk& p [[buffer(6)]],
                                   uint2 grp [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint H128 = 128;
  const uint q_tile = grp.x * 16;
  const uint head = grp.y;
  if (q_tile >= p.rows || head >= p.num_heads) return;

  const uint tid = sg * 32 + lane;
  const uint kv_head = head / (p.num_heads / p.num_kv_heads);
  const int kv_stride = (int)(p.num_kv_heads * H128);
  const int kh_off = (int)(kv_head * H128);

  threadgroup bfloat tg_q[16][H128];
  threadgroup float tg_s[16][64];
  threadgroup bfloat tg_p[16][64];
  threadgroup float tg_m[16];
  threadgroup float tg_l[16];
  threadgroup float tg_alpha[16];
  threadgroup uint tg_seq[16];

  const uint v_row = tid >> 5;
  const uint v_col = (tid & 31u) * 4;
  UNROLL for (uint r0 = 0; r0 < 16; r0 += 4) {
    const uint r = r0 + v_row;
    const uint qr = q_tile + r;
    vec<bfloat, 4> qv = vec<bfloat, 4>(bfloat(0.0f));
    if (qr < p.rows) {
      const float4 f = float4(*(const device vec<bfloat, 4>*)(q_in + (size_t)(qr * p.num_heads + head) * H128 + v_col));
      qv = vec<bfloat, 4>(f * p.scale);
    }
    *(threadgroup vec<bfloat, 4>*)(&tg_q[r][v_col]) = qv;
  }
  if (tid < 16) {
    tg_m[tid] = -INFINITY;
    tg_l[tid] = 0.0f;
    tg_seq[tid] = (q_tile + tid < p.rows) ? seq_lens[q_tile + tid] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint last_q = min(p.rows - 1, q_tile + 15);
  const uint max_kv = seq_lens[last_q];
  const uint first_seq = seq_lens[q_tile];
  const uint k_start = (p.sliding_window != 0 && first_seq > p.sliding_window)
                           ? ((first_seq - p.sliding_window) & ~63u)
                           : 0u;

  constexpr auto desc_qk = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroup> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(16, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tq(&tg_q[0][0], dextents<int32_t, 2>(H128, 16));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk_dev((device bfloat*)k_cache, dextents<int32_t, 2>(kv_stride, (int)max_kv));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tv_dev((device bfloat*)v_cache, dextents<int32_t, 2>(kv_stride, (int)max_kv));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tp(&tg_p[0][0], dextents<int32_t, 2>(64, 16));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> ts_out(&tg_s[0][0], dextents<int32_t, 2>(64, 16));

  auto LX_qk = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto S_acc = op_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX_qk)>, decltype(tk_dev), float>();
  auto LX_pv = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto PV_dst = op_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX_pv)>, decltype(tv_dev), float>();

  const auto pv_home = PV_dst.get_multidimensional_index(ushort(0));
  const int pv_c0 = pv_home[0];
  const int pv_r0 = pv_home[1];

  float4 o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;

  for (uint k0 = k_start; k0 < max_kv; k0 += 64) {
    UNROLL for (ushort i = 0; i < S_acc.get_capacity(); i++) S_acc[i] = 0.0f;
    const int k_row = (int)(k0 + sg * 16);
    if (k_row < (int)max_kv) {
      UNROLL for (int d = 0; d < (int)H128; d += 64) {
        auto sq = tq.slice(d, 0);
        auto sk = tk_dev.slice(kh_off + d, k_row);
        LX_qk.load(sq);
        op_qk.run(LX_qk, sk, S_acc);
      }
    }
    auto ts_slice = ts_out.slice((int)sg * 16, 0);
    S_acc.store(ts_slice);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    UNROLL for (uint rr = 0; rr < 4; rr++) {
      const uint r = sg * 4 + rr;
      const uint my_len = tg_seq[r];
      const uint sw_lo = (p.sliding_window != 0 && my_len > p.sliding_window) ? (my_len - p.sliding_window) : 0u;
      const uint k_pos0 = k0 + lane;
      const uint k_pos1 = k0 + 32 + lane;
      float sc0 = (k_pos0 < my_len && k_pos0 >= sw_lo) ? tg_s[r][lane] : -INFINITY;
      float sc1 = (k_pos1 < my_len && k_pos1 >= sw_lo) ? tg_s[r][32 + lane] : -INFINITY;
      if (p.softcap > 0.0f) {
        if (sc0 > -INFINITY) sc0 = p.softcap * tanh(sc0 / p.softcap);
        if (sc1 > -INFINITY) sc1 = p.softcap * tanh(sc1 / p.softcap);
      }
      const float rmax = simd_max(max(sc0, sc1));
      const float old_m = tg_m[r];
      float alpha = 1.0f;
      float pr0 = 0.0f, pr1 = 0.0f;
      if (rmax > -INFINITY) {
        const float new_m = max(old_m, rmax);
        alpha = (old_m == -INFINITY) ? 0.0f : exp(old_m - new_m);
        pr0 = (sc0 > -INFINITY) ? exp(sc0 - new_m) : 0.0f;
        pr1 = (sc1 > -INFINITY) ? exp(sc1 - new_m) : 0.0f;
        const float rsum = simd_sum(pr0 + pr1);
        if (lane == 0) {
          tg_l[r] = fma(tg_l[r], alpha, rsum);
          tg_m[r] = new_m;
          tg_alpha[r] = alpha;
        }
      } else if (lane == 0) {
        tg_alpha[r] = 1.0f;
      }
      tg_p[r][lane] = bfloat(pr0);
      tg_p[r][32 + lane] = bfloat(pr1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float a0 = tg_alpha[pv_r0];
    const float a1 = tg_alpha[pv_r0 + 8];
    auto sp = tp.slice(0, 0);
    auto sv = tv_dev.slice(kh_off + (int)sg * 32, (int)k0);
    LX_pv.load(sp);
    op_pv.run(LX_pv, sv, PV_dst);
    o00 = fma(o00, float4(a0), float4(PV_dst[0],  PV_dst[1],  PV_dst[2],  PV_dst[3]));
    o01 = fma(o01, float4(a1), float4(PV_dst[4],  PV_dst[5],  PV_dst[6],  PV_dst[7]));
    o10 = fma(o10, float4(a0), float4(PV_dst[8],  PV_dst[9],  PV_dst[10], PV_dst[11]));
    o11 = fma(o11, float4(a1), float4(PV_dst[12], PV_dst[13], PV_dst[14], PV_dst[15]));
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv0 = (tg_l[pv_r0] > 0.0f) ? (1.0f / tg_l[pv_r0]) : 0.0f;
  const float inv1 = (tg_l[pv_r0 + 8] > 0.0f) ? (1.0f / tg_l[pv_r0 + 8]) : 0.0f;
  const int col_base = (int)sg * 32 + pv_c0;
  auto store_out = [&](uint qr, uint r_loc, float inv_l, float4 v0, float4 v1) {
    if (qr >= p.rows) return;
    device bfloat* optr = out + (size_t)(qr * p.num_heads + head) * H128 + col_base;
    const vec<bfloat, 4> y0 = vec<bfloat, 4>(v0 * inv_l);
    const vec<bfloat, 4> y1 = vec<bfloat, 4>(v1 * inv_l);
    *(device vec<bfloat, 4>*)(optr)      = y0;
    *(device vec<bfloat, 4>*)(optr + 16) = y1;
    *(threadgroup vec<bfloat, 4>*)(&tg_q[r_loc][col_base])      = y0;
    *(threadgroup vec<bfloat, 4>*)(&tg_q[r_loc][col_base + 16]) = y1;
  };
  store_out(q_tile + pv_r0,     pv_r0,     inv0, o00, o10);
  store_out(q_tile + pv_r0 + 8, pv_r0 + 8, inv1, o01, o11);
  if (p.sums_stride != 0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {
      const uint g_off = sg * 64;
      for (uint r = 0; r < 16; r++) {
        const uint qr = q_tile + r;
        if (qr >= p.rows) break;
        const float gs = simd_sum(float(tg_q[r][g_off + lane]) + float(tg_q[r][g_off + 32 + lane]));
        if (lane == 0) sums[(size_t)(head * 2 + sg) * p.sums_stride + qr] = gs;
      }
    }
  }
}
