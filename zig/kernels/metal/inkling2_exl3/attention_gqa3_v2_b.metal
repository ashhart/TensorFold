inline bfloat v2_merge_elem_core(const device float* part_o, const device float2* part_ml,
                                 const device bfloat* sink, const device bfloat* gate,
                                 const device int* rpos, uint heads, uint window, uint chunk_in,
                                 uint c0, uint chunks, uint subs, uint chunk_max, uint rh, uint d,
                                 threadgroup float2* chk_xy, threadgroup float* final_scale) {
  const uint row = rh / heads, pos = uint(rpos[row]);
  const uint chunk = chunk_in ? chunk_in : v2_decode_chunk(pos, chunks, chunk_max);
  const uint lo = window && pos + 1u > window ? pos + 1u - window : 0u;
  const uint c_first = lo / chunk, c_last = pos / chunk;
  const uint c_base = window ? c_first : c0;
  const uint n_chk = c_last - c_first + 1u;
  if (subs == 1u && n_chk <= 64u) {
    if (d == 0u) {
      float mm = -INFINITY, ll = 0.0f;
      for (uint ci = 0u; ci < n_chk; ++ci) {
        const size_t at = size_t(rh) * chunks + (c_first + ci - c_base);
        const float2 ml = part_ml[at];
        const float mn = max(mm, ml.x);
        const float x = precise::exp2(mm - mn), y = precise::exp2(ml.x - mn);
        ll = ll * x + ml.y * y;
        mm = mn;
        chk_xy[ci] = float2(x, y);
      }
      const float sk = float(sink[rh]) * V2_LOG2E;
      const float mf = max(mm, sk);
      const float a0 = precise::exp2(mm - mf);
      final_scale[0] = a0;
      final_scale[1] = ll * a0 + precise::exp2(sk - mf);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = 0.0f;
    for (uint ci = 0u; ci < n_chk; ++ci) {
      const size_t at = size_t(rh) * chunks + (c_first + ci - c_base);
      const float2 xy = chk_xy[ci];
      o = o * xy.x + part_o[at * V2_D + d] * xy.y;
    }
    const float y = o * final_scale[0] / final_scale[1];
    const float gv = float(gate[size_t(rh) * V2_D + d]);
    return bfloat(y * (1.0f / (1.0f + precise::exp(-gv))));
  }
  float mm = -INFINITY, ll = 0.0f, o = 0.0f;
  for (uint c = c_first; c <= c_last; ++c) {
    float cm, cl, co;
    if (subs > 1u) {
      float sm = -INFINITY, sl = 0.0f, so = 0.0f;
      const uint last = min(subs - 1u, (pos - c * chunk) / 1024u);
      for (uint u = 0u; u <= last; ++u) {
        const size_t at = size_t(rh) * chunks + (c - c0) * subs + u;
        const float2 ml = part_ml[at];
        const float mn = max(sm, ml.x);
        const float x = precise::exp2(sm - mn), y = precise::exp2(ml.x - mn);
        sl = sl * x + ml.y * y;
        so = so * x + part_o[at * V2_D + d] * y;
        sm = mn;
      }
      cm = sm;
      cl = sl;
      co = so;
    } else {
      const size_t at = size_t(rh) * chunks + (c - c_base);
      const float2 ml = part_ml[at];
      cm = ml.x;
      cl = ml.y;
      co = part_o[at * V2_D + d];
    }
    const float mn = max(mm, cm), x = precise::exp2(mm - mn), y = precise::exp2(cm - mn);
    ll = ll * x + cl * y;
    o = o * x + co * y;
    mm = mn;
  }
  const float sk = float(sink[rh]) * V2_LOG2E, mf = max(mm, sk), a0 = precise::exp2(mm - mf);
  const float y = o * a0 / (ll * a0 + precise::exp2(sk - mf));
  const float gv = float(gate[size_t(rh) * V2_D + d]);
  return bfloat(y * (1.0f / (1.0f + precise::exp(-gv))));
}

// 1-lane-SFU decode merge (128 threads, 528 B TG, 0-ULP match to tf_ink2_merge).
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_merge_w7_dec(const device float* part_o [[buffer(0)]], const device float2* part_ml [[buffer(1)]],
    const device bfloat* sink [[buffer(2)]], const device bfloat* gate [[buffer(3)]], const device int* rpos [[buffer(4)]],
    device bfloat* out [[buffer(5)]], constant InkV2MergeArgs& a [[buffer(6)]], uint rh [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]) {
  threadgroup float2 chk_xy[64];
  threadgroup float final_scale[2];
  out[size_t(rh) * V2_D + d] = v2_merge_elem_core(part_o, part_ml, sink, gate, rpos, a.heads, a.window, a.chunk,
      a.c0, a.chunks, a.subs, a.chunk_max, rh, d, chk_xy, final_scale);
}
