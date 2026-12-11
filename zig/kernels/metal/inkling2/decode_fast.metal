// Bit-exact 128-thread per-Q-head decode attention matching tf_ink2_attn_scalar to 0 ULP.
inline void ink_attn_decode_fast_impl(const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
    const device bfloat* rel, const device bfloat* proj, const device bfloat* cached, const device InkSeg* segs,
    device float* part_o, device float2* part_ml, const device int* rpos, const device int* rseg,
    constant InkAttnArgs& a, threadgroup float* tg_dot, threadgroup float* tg_bias, threadgroup size_t* tg_at,
    uint2 tg, uint tid, uint sg, uint lane, bool use_cached) {
  const uint rh = tg.x, row = rh / a.heads, h = rh % a.heads, kvh = h / (a.heads / a.kv_heads);
  const uint pos = uint(rpos[row]), lo = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
  const uint c = (a.window ? lo / a.chunk : a.c0) + tg.y;
  if (c > pos / a.chunk || (a.window && c < lo / a.chunk)) return;
  const uint from = max(lo, c * a.chunk), to = min(pos + 1, (c + 1) * a.chunk);
  const size_t head = segs[rseg[row]].off + size_t(kvh) * a.ring * D, prow = rh;
  const float4 qv = float4(*(const device bfloat4*)(q + prow * D + lane * 4));
  const bool has_rel = from < to && (pos - (to - 1)) < EXTENT;
  const float r_lane = (has_rel && lane < REL) ? float(rel[prow * REL + lane]) : 0.0f;
  float acc = 0.0f, top = -INFINITY, total = 0.0f;
  for (uint k0 = from; k0 < to; k0 += 32) {
    const uint tile_to = min(k0 + 32, to), tlen = tile_to - k0;
    const bool tile_bias = has_rel && (pos - (tile_to - 1)) < EXTENT;
    if (sg == 0) {
      float df_bias = 0.0f;
      if (tile_bias) {
        const uint kp_lane = k0 + lane;
        const bool need_b = kp_lane < tile_to && (pos - kp_lane) < EXTENT;
        const uint d_safe = need_b ? (pos - kp_lane) : 0;
        if (use_cached) df_bias = need_b ? float(cached[prow * EXTENT + d_safe]) : 0.0f;
        else {
          float df_b = 0.0f;
          for (uint j = 0; j < REL; ++j)
            df_b += simd_shuffle(r_lane, ushort(j)) * (need_b ? float(proj[j * EXTENT + d_safe]) : 0.0f);
          df_bias = need_b ? float(bfloat(df_b)) : 0.0f;
        }
      }
      tg_bias[lane] = df_bias;
    }
    for (uint t = sg; t < tlen; t += 4) {
      const size_t at = head + size_t((k0 + t) % a.ring) * D;
      const float ds = ink_warp_sum(dot(qv, float4(*(const device bfloat4*)(kc + at + lane * 4))));
      if (lane == 0) { tg_dot[t] = ds; tg_at[t] = at; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0; t < tlen; ++t) {
      const float df_sc = (tg_dot[t] * a.scale + tg_bias[t]) * LOG2E;
      const float next = max(top, df_sc), a0 = precise::exp2(top - next), b0 = precise::exp2(df_sc - next);
      const bfloat dp = bfloat(b0);
      total = total * a0 + float(dp);
      acc = acc * a0 + float(dp) * float(vc[tg_at[t] + tid]);
      top = next;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const size_t slot = size_t(prow) * a.chunks + tg.y;
  if (tid == 0) part_ml[slot] = float2(top, total);
  part_o[slot * D + tid] = acc;
}
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_decode_fast(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* rel [[buffer(3)]], const device bfloat* proj [[buffer(4)]],
    const device InkSeg* segs [[buffer(5)]], device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    const device int* rpos [[buffer(8)]], const device int* rseg [[buffer(9)]], constant InkAttnArgs& a [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_dot[32], tg_bias[32];
  threadgroup size_t tg_at[32];
  ink_attn_decode_fast_impl(q, kc, vc, rel, proj, nullptr, segs, part_o, part_ml, rpos, rseg, a, tg_dot, tg_bias, tg_at, tg, tid, sg, lane, false);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_decode_fast_cached(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* rel [[buffer(3)]], const device bfloat* proj [[buffer(4)]],
    const device InkSeg* segs [[buffer(5)]], device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    const device int* rpos [[buffer(8)]], const device int* rseg [[buffer(9)]], const device bfloat* cached [[buffer(10)]],
    constant InkAttnArgs& a [[buffer(11)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_dot[32], tg_bias[32];
  threadgroup size_t tg_at[32];
  ink_attn_decode_fast_impl(q, kc, vc, rel, proj, cached, segs, part_o, part_ml, rpos, rseg, a, tg_dot, tg_bias, tg_at, tg, tid, sg, lane, true);
}
