// Fused EXL3-K5 (mcg) lm_head m=1 matvec + 128-pt FWHT + svh + logit_eff + TG argmax (128 cols/TG, 8-way K-split...
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dory_exl3_m3_k5_head_m1_argmax(
    const device half* X [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    const device half* svh [[buffer(2)]],
    const device float* logit_eff [[buffer(3)]],
    device DoryArgmaxPair* partial [[buffer(4)]],
    constant DoryExl3M3HeadArgmaxArgs& a [[buffer(5)]],
    const device half* lut [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint col0 = tg_x * 128u;
  if (col0 >= a.n) return;
  const uint g = tid & 7u;
  const uint tile_n = (tid >> 3u) & 7u;
  const uint ks_id = tid >> 6u;
  const uint steps = (a.k >> 4u) >> 3u;
  const uint kt0 = ks_id * steps, kt1 = kt0 + steps;
  const device uchar* c0 = trellis + ulong((col0 >> 4u) + tile_n) * a.ns;
  const ushort prev_shuf = ushort((lane & 24u) | ((lane + 7u) & 7u));

  float alo = 0.0f, ahi = 0.0f;
  for (uint kt = kt0; kt < kt1; ++kt) {
    const device uint* tp = reinterpret_cast<const device uint*>(c0 + ulong(kt) * a.ks);
    const uint bw = g * 5u;
    const uint w0 = tp[bw], w1 = tp[bw + 1u], w2 = tp[bw + 2u], w3 = tp[bw + 3u], w4 = tp[bw + 4u];
    const uint wp = simd_shuffle(w4, prev_shuf);
    const device half4* xp = reinterpret_cast<const device half4*>(X + (kt << 4u));
    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);

    const float4 lo0 = float4(half4(dory_m3_head_w((wp << 5u) | (w0 >> 27u), lut), dory_m3_head_w((wp << 10u) | (w0 >> 22u), lut),
                                    dory_m3_head_w((w0 << 13u) | (w1 >> 19u), lut), dory_m3_head_w(w1 >> 14u, lut)));
    const float4 lo1 = float4(half4(dory_m3_head_w(w2 >> 11u, lut), dory_m3_head_w(w2 >> 6u, lut),
                                    dory_m3_head_w(w3 >> 3u, lut), dory_m3_head_w((w3 << 2u) | (w4 >> 30u), lut)));
    const float4 lo2 = float4(half4(dory_m3_head_w((wp << 15u) | (w0 >> 17u), lut), dory_m3_head_w(w0 >> 12u, lut),
                                    dory_m3_head_w(w1 >> 9u, lut), dory_m3_head_w(w1 >> 4u, lut)));
    const float4 lo3 = float4(half4(dory_m3_head_w(w2 >> 1u, lut), dory_m3_head_w((w2 << 4u) | (w3 >> 28u), lut),
                                    dory_m3_head_w((w3 << 7u) | (w4 >> 25u), lut), dory_m3_head_w((w3 << 12u) | (w4 >> 20u), lut)));

    const float4 hi0 = float4(half4(dory_m3_head_w(w0 >> 7u, lut), dory_m3_head_w(w0 >> 2u, lut),
                                    dory_m3_head_w((w1 << 1u) | (w2 >> 31u), lut), dory_m3_head_w((w1 << 6u) | (w2 >> 26u), lut)));
    const float4 hi1 = float4(half4(dory_m3_head_w((w2 << 9u) | (w3 >> 23u), lut), dory_m3_head_w((w2 << 14u) | (w3 >> 18u), lut),
                                    dory_m3_head_w(w4 >> 15u, lut), dory_m3_head_w(w4 >> 10u, lut)));
    const float4 hi2 = float4(half4(dory_m3_head_w((w0 << 3u) | (w1 >> 29u), lut), dory_m3_head_w((w0 << 8u) | (w1 >> 24u), lut),
                                    dory_m3_head_w((w1 << 11u) | (w2 >> 21u), lut), dory_m3_head_w(w2 >> 16u, lut)));
    const float4 hi3 = float4(half4(dory_m3_head_w(w3 >> 13u, lut), dory_m3_head_w(w3 >> 8u, lut),
                                    dory_m3_head_w(w4 >> 5u, lut), dory_m3_head_w(w4, lut)));

    alo += dot(lo0, x0) + dot(lo1, x1) + dot(lo2, x2) + dot(lo3, x3);
    ahi += dot(hi0, x0) + dot(hi1, x1) + dot(hi2, x2) + dot(hi3, x3);
  }

  alignas(8) threadgroup float red[8 * 128];
  red[ks_id * 128u + tile_n * 16u + g] = alo;
  red[ks_id * 128u + tile_n * 16u + g + 8u] = ahi;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 32u) {
    float v[4];
    for (uint j = 0u; j < 4u; ++j) {
      const uint c = tid + 32u * j;
      v[j] = ((red[c] + red[128u + c]) + (red[256u + c] + red[384u + c])) +
             ((red[512u + c] + red[640u + c]) + (red[768u + c] + red[896u + c]));
    }
    dory_m3_fwht128(v, tid);
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = col0 + tid + 32u * j;
      const float sc = float(bfloat((v[j] * 0.08838834764831845f) * float(svh[col]))) * logit_eff[col];
      if (sc > bv || (sc == bv && col < bi)) { bv = sc; bi = col; }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
      const float ov = simd_shuffle_xor(bv, off);
      const uint oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (tid == 0u) partial[tg_x] = { bv, bi };
  }
}

// Fused 0-ULP EXL3-K5 (mcg) lm_head m=1 matvec + 128-pt FWHT + svh -> bf16 raw_logits (512 thr, 4 KB TG <= 8 KB).
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dory_exl3_m3_k5_head_m1_raw(
    const device half* X [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    const device half* svh [[buffer(2)]],
    device bfloat* out_raw [[buffer(3)]],
    constant DoryExl3M3HeadArgmaxArgs& a [[buffer(4)]],
    const device half* lut [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint col0 = tg_x * 128u;
  if (col0 >= a.n) return;
  const uint g = tid & 7u;
  const uint tile_n = (tid >> 3u) & 7u;
  const uint ks_id = tid >> 6u;
  const uint steps = (a.k >> 4u) >> 3u;
  const uint kt0 = ks_id * steps, kt1 = kt0 + steps;
  const device uchar* c0 = trellis + ulong((col0 >> 4u) + tile_n) * a.ns;
  const ushort prev_sh = ushort((lane & 24u) | ((lane + 7u) & 7u));

  float alo = 0.0f, ahi = 0.0f;
  for (uint kt = kt0; kt < kt1; ++kt) {
    const device uint* tp = reinterpret_cast<const device uint*>(c0 + ulong(kt) * a.ks);
    const device half4* xp4 = reinterpret_cast<const device half4*>(X + (kt << 4u));
    const float4 xa = float4(xp4[0]), xb = float4(xp4[1]), xc = float4(xp4[2]), xd = float4(xp4[3]);
    const uint bw = g * 5u;
    const uint w0w = tp[bw], w1w = tp[bw + 1u], w2w = tp[bw + 2u], w3w = tp[bw + 3u], w4w = tp[bw + 4u];
    const uint wp = simd_shuffle(w4w, prev_sh);
    alo = fma(xa.x, float(dory_m3_w(((wp << 5u) | (w0w >> 27u)) & 0xFFFFu, lut)), alo);
    ahi = fma(xa.x, float(dory_m3_w((w0w >> 7u) & 0xFFFFu, lut)), ahi);
    alo = fma(xa.y, float(dory_m3_w(((wp << 10u) | (w0w >> 22u)) & 0xFFFFu, lut)), alo);
    ahi = fma(xa.y, float(dory_m3_w((w0w >> 2u) & 0xFFFFu, lut)), ahi);
    alo = fma(xa.z, float(dory_m3_w(((w0w << 13u) | (w1w >> 19u)) & 0xFFFFu, lut)), alo);
    ahi = fma(xa.z, float(dory_m3_w(((w1w << 1u) | (w2w >> 31u)) & 0xFFFFu, lut)), ahi);
    alo = fma(xa.w, float(dory_m3_w((w1w >> 14u) & 0xFFFFu, lut)), alo);
    ahi = fma(xa.w, float(dory_m3_w(((w1w << 6u) | (w2w >> 26u)) & 0xFFFFu, lut)), ahi);
    alo = fma(xb.x, float(dory_m3_w((w2w >> 11u) & 0xFFFFu, lut)), alo);
    ahi = fma(xb.x, float(dory_m3_w(((w2w << 9u) | (w3w >> 23u)) & 0xFFFFu, lut)), ahi);
    alo = fma(xb.y, float(dory_m3_w((w2w >> 6u) & 0xFFFFu, lut)), alo);
    ahi = fma(xb.y, float(dory_m3_w(((w2w << 14u) | (w3w >> 18u)) & 0xFFFFu, lut)), ahi);
    alo = fma(xb.z, float(dory_m3_w((w3w >> 3u) & 0xFFFFu, lut)), alo);
    ahi = fma(xb.z, float(dory_m3_w((w4w >> 15u) & 0xFFFFu, lut)), ahi);
    alo = fma(xb.w, float(dory_m3_w(((w3w << 2u) | (w4w >> 30u)) & 0xFFFFu, lut)), alo);
    ahi = fma(xb.w, float(dory_m3_w((w4w >> 10u) & 0xFFFFu, lut)), ahi);
    alo = fma(xc.x, float(dory_m3_w(((wp << 15u) | (w0w >> 17u)) & 0xFFFFu, lut)), alo);
    ahi = fma(xc.x, float(dory_m3_w(((w0w << 3u) | (w1w >> 29u)) & 0xFFFFu, lut)), ahi);
    alo = fma(xc.y, float(dory_m3_w((w0w >> 12u) & 0xFFFFu, lut)), alo);
    ahi = fma(xc.y, float(dory_m3_w(((w0w << 8u) | (w1w >> 24u)) & 0xFFFFu, lut)), ahi);
    alo = fma(xc.z, float(dory_m3_w((w1w >> 9u) & 0xFFFFu, lut)), alo);
    ahi = fma(xc.z, float(dory_m3_w(((w1w << 11u) | (w2w >> 21u)) & 0xFFFFu, lut)), ahi);
    alo = fma(xc.w, float(dory_m3_w((w1w >> 4u) & 0xFFFFu, lut)), alo);
    ahi = fma(xc.w, float(dory_m3_w(w2w >> 16u, lut)), ahi);
    alo = fma(xd.x, float(dory_m3_w((w2w >> 1u) & 0xFFFFu, lut)), alo);
    ahi = fma(xd.x, float(dory_m3_w((w3w >> 13u) & 0xFFFFu, lut)), ahi);
    alo = fma(xd.y, float(dory_m3_w(((w2w << 4u) | (w3w >> 28u)) & 0xFFFFu, lut)), alo);
    ahi = fma(xd.y, float(dory_m3_w((w3w >> 8u) & 0xFFFFu, lut)), ahi);
    alo = fma(xd.z, float(dory_m3_w(((w3w << 7u) | (w4w >> 25u)) & 0xFFFFu, lut)), alo);
    ahi = fma(xd.z, float(dory_m3_w((w4w >> 5u) & 0xFFFFu, lut)), ahi);
    alo = fma(xd.w, float(dory_m3_w(((w3w << 12u) | (w4w >> 20u)) & 0xFFFFu, lut)), alo);
    ahi = fma(xd.w, float(dory_m3_w(w4w & 0xFFFFu, lut)), ahi);
  }

  alignas(8) threadgroup float red[8 * 128];
  red[ks_id * 128u + tile_n * 16u + g] = alo;
  red[ks_id * 128u + tile_n * 16u + g + 8u] = ahi;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 32u) {
    float v[4];
    for (uint j = 0u; j < 4u; ++j) {
      const uint c = tid + 32u * j;
      v[j] = ((red[c] + red[128u + c]) + (red[256u + c] + red[384u + c])) +
             ((red[512u + c] + red[640u + c]) + (red[768u + c] + red[896u + c]));
    }
    dory_m3_fwht128(v, tid);
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = col0 + tid + 32u * j;
      out_raw[col] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_m3_argmax_reduce(
    const device DoryArgmaxPair* partial [[buffer(0)]],
    device uint* out_idx [[buffer(1)]],
    constant DoryArgmaxReduceArgs& a [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const device DoryArgmaxPair* src = partial + ulong(row) * a.count;
  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  for (uint i = tid; i < a.count; i += 256u) {
    const DoryArgmaxPair p = src[i];
    if (p.val > bv || (p.val == bv && p.idx < bi)) { bv = p.val; bi = p.idx; }
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_xor(bv, off);
    const uint oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  threadgroup float sv[8];
  threadgroup uint si[8];
  if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fv = sv[0];
    uint fi = si[0];
    for (uint s = 1u; s < 8u; ++s) {
      if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
    }
    out_idx[row] = fi;
  }
}

// 0-ULP bit-exact m=1 direct LUT matvec (32 cols/TG, 8-way K-split = 128 thr, 1 KB TG mem <= 8 KB).
template <uint MODE, bool SK_MODE>
inline void dory_exl3_m3_mv1(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    const device half* lut,
    uint n,
    uint K,
    uint meta,
    ulong ks,
    ulong ns,
    uint w0,
    uint split_id,
    uint tid,
    uint lane,
    threadgroup float* red) {
  if (w0 >= n) return;
  const uint c = tid & 7u;
  const uint tn = (tid >> 3u) & 1u;
  const uint ks_id = tid >> 4u; // 0..7
  const uint k_tiles = K >> 4u;
  const uint sk_enc = meta >> 16u;
  const uint n_sk = SK_MODE ? ((sk_enc != 0u) ? sk_enc : 4u) : 1u;
  const uint steps = (k_tiles >> 3u) / n_sk;
  const uint kt0 = (SK_MODE ? (split_id * 8u + ks_id) : ks_id) * steps;
  const uint kt1 = kt0 + steps;
  const device uchar* c0 = trellis + ulong((w0 >> 4u) + tn) * ns;
  const ushort prev_sh = ushort((lane & 24u) | ((lane + 7u) & 7u));
  float alo = 0.0f, ahi = 0.0f;

  for (uint kt = kt0; kt < kt1; ++kt) {
    const device uint* tp = reinterpret_cast<const device uint*>(c0 + ulong(kt) * ks);
    const device half4* xp4 = reinterpret_cast<const device half4*>(X + (kt << 4u));
    const float4 xa = float4(xp4[0]), xb = float4(xp4[1]), xc = float4(xp4[2]), xd = float4(xp4[3]);
    if (MODE == 4u) {
      const uint4 w = *reinterpret_cast<const device uint4*>(tp + c * 4u);
      const uint wp = simd_shuffle(w.w, prev_sh);
      alo = fma(xa.x, float(dory_m3_w(((wp << 4u) | (w.x >> 28u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xa.x, float(dory_m3_w((w.x >> 12u) & 0xFFFFu, lut)), ahi);
      alo = fma(xa.y, float(dory_m3_w(((wp << 8u) | (w.x >> 24u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xa.y, float(dory_m3_w((w.x >> 8u) & 0xFFFFu, lut)), ahi);
      alo = fma(xa.z, float(dory_m3_w(((w.x << 4u) | (w.y >> 28u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xa.z, float(dory_m3_w((w.y >> 12u) & 0xFFFFu, lut)), ahi);
      alo = fma(xa.w, float(dory_m3_w(((w.x << 8u) | (w.y >> 24u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xa.w, float(dory_m3_w((w.y >> 8u) & 0xFFFFu, lut)), ahi);
      alo = fma(xb.x, float(dory_m3_w(((w.y << 4u) | (w.z >> 28u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xb.x, float(dory_m3_w((w.z >> 12u) & 0xFFFFu, lut)), ahi);
      alo = fma(xb.y, float(dory_m3_w(((w.y << 8u) | (w.z >> 24u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xb.y, float(dory_m3_w((w.z >> 8u) & 0xFFFFu, lut)), ahi);
      alo = fma(xb.z, float(dory_m3_w(((w.z << 4u) | (w.w >> 28u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xb.z, float(dory_m3_w((w.w >> 12u) & 0xFFFFu, lut)), ahi);
      alo = fma(xb.w, float(dory_m3_w(((w.z << 8u) | (w.w >> 24u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xb.w, float(dory_m3_w((w.w >> 8u) & 0xFFFFu, lut)), ahi);
      alo = fma(xc.x, float(dory_m3_w(((wp << 12u) | (w.x >> 20u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xc.x, float(dory_m3_w((w.x >> 4u) & 0xFFFFu, lut)), ahi);
      alo = fma(xc.y, float(dory_m3_w(w.x >> 16u, lut)), alo);
      ahi = fma(xc.y, float(dory_m3_w(w.x & 0xFFFFu, lut)), ahi);
      alo = fma(xc.z, float(dory_m3_w(((w.x << 12u) | (w.y >> 20u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xc.z, float(dory_m3_w((w.y >> 4u) & 0xFFFFu, lut)), ahi);
      alo = fma(xc.w, float(dory_m3_w(w.y >> 16u, lut)), alo);
      ahi = fma(xc.w, float(dory_m3_w(w.y & 0xFFFFu, lut)), ahi);
      alo = fma(xd.x, float(dory_m3_w(((w.y << 12u) | (w.z >> 20u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xd.x, float(dory_m3_w((w.z >> 4u) & 0xFFFFu, lut)), ahi);
      alo = fma(xd.y, float(dory_m3_w(w.z >> 16u, lut)), alo);
      ahi = fma(xd.y, float(dory_m3_w(w.z & 0xFFFFu, lut)), ahi);
      alo = fma(xd.z, float(dory_m3_w(((w.z << 12u) | (w.w >> 20u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xd.z, float(dory_m3_w((w.w >> 4u) & 0xFFFFu, lut)), ahi);
      alo = fma(xd.w, float(dory_m3_w(w.w >> 16u, lut)), alo);
      ahi = fma(xd.w, float(dory_m3_w(w.w & 0xFFFFu, lut)), ahi);
    } else if (MODE == 3u) {
      const uint bw = c * 3u;
      const uint w0w = tp[bw], w1w = tp[bw + 1u], w2w = tp[bw + 2u];
      const uint wp = simd_shuffle(w2w, prev_sh);
      alo = fma(xa.x, float(dory_m3_w(((wp << 3u) | (w0w >> 29u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xa.x, float(dory_m3_w(((wp << 15u) | (w0w >> 17u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xa.y, float(dory_m3_w(((wp << 6u) | (w0w >> 26u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xa.y, float(dory_m3_w((w0w >> 14u) & 0xFFFFu, lut)), ahi);
      alo = fma(xa.z, float(dory_m3_w((w0w >> 5u) & 0xFFFFu, lut)), alo);
      ahi = fma(xa.z, float(dory_m3_w(((w0w << 7u) | (w1w >> 25u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xa.w, float(dory_m3_w((w0w >> 2u) & 0xFFFFu, lut)), alo);
      ahi = fma(xa.w, float(dory_m3_w(((w0w << 10u) | (w1w >> 22u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xb.x, float(dory_m3_w((w1w >> 13u) & 0xFFFFu, lut)), alo);
      ahi = fma(xb.x, float(dory_m3_w((w1w >> 1u) & 0xFFFFu, lut)), ahi);
      alo = fma(xb.y, float(dory_m3_w((w1w >> 10u) & 0xFFFFu, lut)), alo);
      ahi = fma(xb.y, float(dory_m3_w(((w1w << 2u) | (w2w >> 30u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xb.z, float(dory_m3_w(((w1w << 11u) | (w2w >> 21u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xb.z, float(dory_m3_w((w2w >> 9u) & 0xFFFFu, lut)), ahi);
      alo = fma(xb.w, float(dory_m3_w(((w1w << 14u) | (w2w >> 18u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xb.w, float(dory_m3_w((w2w >> 6u) & 0xFFFFu, lut)), ahi);
      alo = fma(xc.x, float(dory_m3_w(((wp << 9u) | (w0w >> 23u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xc.x, float(dory_m3_w((w0w >> 11u) & 0xFFFFu, lut)), ahi);
      alo = fma(xc.y, float(dory_m3_w(((wp << 12u) | (w0w >> 20u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xc.y, float(dory_m3_w((w0w >> 8u) & 0xFFFFu, lut)), ahi);
      alo = fma(xc.z, float(dory_m3_w(((w0w << 1u) | (w1w >> 31u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xc.z, float(dory_m3_w(((w0w << 13u) | (w1w >> 19u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xc.w, float(dory_m3_w(((w0w << 4u) | (w1w >> 28u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xc.w, float(dory_m3_w(w1w >> 16u, lut)), ahi);
      alo = fma(xd.x, float(dory_m3_w((w1w >> 7u) & 0xFFFFu, lut)), alo);
      ahi = fma(xd.x, float(dory_m3_w(((w1w << 5u) | (w2w >> 27u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xd.y, float(dory_m3_w((w1w >> 4u) & 0xFFFFu, lut)), alo);
      ahi = fma(xd.y, float(dory_m3_w(((w1w << 8u) | (w2w >> 24u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xd.z, float(dory_m3_w((w2w >> 15u) & 0xFFFFu, lut)), alo);
      ahi = fma(xd.z, float(dory_m3_w((w2w >> 3u) & 0xFFFFu, lut)), ahi);
      alo = fma(xd.w, float(dory_m3_w((w2w >> 12u) & 0xFFFFu, lut)), alo);
      ahi = fma(xd.w, float(dory_m3_w(w2w & 0xFFFFu, lut)), ahi);
    } else {
      const uint bw = c * 5u;
      const uint w0w = tp[bw], w1w = tp[bw + 1u], w2w = tp[bw + 2u], w3w = tp[bw + 3u], w4w = tp[bw + 4u];
      const uint wp = simd_shuffle(w4w, prev_sh);
      alo = fma(xa.x, float(dory_m3_w(((wp << 5u) | (w0w >> 27u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xa.x, float(dory_m3_w((w0w >> 7u) & 0xFFFFu, lut)), ahi);
      alo = fma(xa.y, float(dory_m3_w(((wp << 10u) | (w0w >> 22u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xa.y, float(dory_m3_w((w0w >> 2u) & 0xFFFFu, lut)), ahi);
      alo = fma(xa.z, float(dory_m3_w(((w0w << 13u) | (w1w >> 19u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xa.z, float(dory_m3_w(((w1w << 1u) | (w2w >> 31u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xa.w, float(dory_m3_w((w1w >> 14u) & 0xFFFFu, lut)), alo);
      ahi = fma(xa.w, float(dory_m3_w(((w1w << 6u) | (w2w >> 26u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xb.x, float(dory_m3_w((w2w >> 11u) & 0xFFFFu, lut)), alo);
      ahi = fma(xb.x, float(dory_m3_w(((w2w << 9u) | (w3w >> 23u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xb.y, float(dory_m3_w((w2w >> 6u) & 0xFFFFu, lut)), alo);
      ahi = fma(xb.y, float(dory_m3_w(((w2w << 14u) | (w3w >> 18u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xb.z, float(dory_m3_w((w3w >> 3u) & 0xFFFFu, lut)), alo);
      ahi = fma(xb.z, float(dory_m3_w((w4w >> 15u) & 0xFFFFu, lut)), ahi);
      alo = fma(xb.w, float(dory_m3_w(((w3w << 2u) | (w4w >> 30u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xb.w, float(dory_m3_w((w4w >> 10u) & 0xFFFFu, lut)), ahi);
      alo = fma(xc.x, float(dory_m3_w(((wp << 15u) | (w0w >> 17u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xc.x, float(dory_m3_w(((w0w << 3u) | (w1w >> 29u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xc.y, float(dory_m3_w((w0w >> 12u) & 0xFFFFu, lut)), alo);
      ahi = fma(xc.y, float(dory_m3_w(((w0w << 8u) | (w1w >> 24u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xc.z, float(dory_m3_w((w1w >> 9u) & 0xFFFFu, lut)), alo);
      ahi = fma(xc.z, float(dory_m3_w(((w1w << 11u) | (w2w >> 21u)) & 0xFFFFu, lut)), ahi);
      alo = fma(xc.w, float(dory_m3_w((w1w >> 4u) & 0xFFFFu, lut)), alo);
      ahi = fma(xc.w, float(dory_m3_w(w2w >> 16u, lut)), ahi);
      alo = fma(xd.x, float(dory_m3_w((w2w >> 1u) & 0xFFFFu, lut)), alo);
      ahi = fma(xd.x, float(dory_m3_w((w3w >> 13u) & 0xFFFFu, lut)), ahi);
      alo = fma(xd.y, float(dory_m3_w(((w2w << 4u) | (w3w >> 28u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xd.y, float(dory_m3_w((w3w >> 8u) & 0xFFFFu, lut)), ahi);
      alo = fma(xd.z, float(dory_m3_w(((w3w << 7u) | (w4w >> 25u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xd.z, float(dory_m3_w((w4w >> 5u) & 0xFFFFu, lut)), ahi);
      alo = fma(xd.w, float(dory_m3_w(((w3w << 12u) | (w4w >> 20u)) & 0xFFFFu, lut)), alo);
      ahi = fma(xd.w, float(dory_m3_w(w4w & 0xFFFFu, lut)), ahi);
    }
  }

  red[ks_id * 32u + tn * 16u + c] = alo;
  red[ks_id * 32u + tn * 16u + c + 8u] = ahi;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    const float v = ((red[tid] + red[32u + tid]) + (red[64u + tid] + red[96u + tid])) +
                    ((red[128u + tid] + red[160u + tid]) + (red[192u + tid] + red[224u + tid]));
    sums[(SK_MODE ? ulong(split_id) : 0ul) * n + w0 + tid] = v;
  }
}

inline void dory_m3_fma16_row(thread float& acc, const device half* xp, thread const float (&w)[16]) {
  const device half4* xp4 = reinterpret_cast<const device half4*>(xp);
  const float4 xa = float4(xp4[0]), xb = float4(xp4[1]), xc = float4(xp4[2]), xd = float4(xp4[3]);
  acc = fma(xa.x, w[0], acc);  acc = fma(xa.y, w[1], acc);
  acc = fma(xa.z, w[2], acc);  acc = fma(xa.w, w[3], acc);
  acc = fma(xb.x, w[4], acc);  acc = fma(xb.y, w[5], acc);
  acc = fma(xb.z, w[6], acc);  acc = fma(xb.w, w[7], acc);
  acc = fma(xc.x, w[8], acc);  acc = fma(xc.y, w[9], acc);
  acc = fma(xc.z, w[10], acc); acc = fma(xc.w, w[11], acc);
  acc = fma(xd.x, w[12], acc); acc = fma(xd.y, w[13], acc);
  acc = fma(xd.z, w[14], acc); acc = fma(xd.w, w[15], acc);
}

// 0-ULP bit-exact m=2..4 direct LUT matvec (32 cols/TG, 8-way K-split = 128 thr, 1 KB TG mem <= 8 KB).
template <uint MODE, bool SK_MODE>
inline void dory_exl3_m3_mv4(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    const device half* lut,
    uint rows,
    uint n,
    uint K,
    uint meta,
    ulong ks,
    ulong ns,
    uint w0,
    uint split_id,
    uint tid,
    uint lane,
    threadgroup float* red) {
  if (w0 >= n) return;
  const uint c = tid & 7u;
  const uint tn = (tid >> 3u) & 1u;
  const uint ks_id = tid >> 4u; // 0..7
  const uint k_tiles = K >> 4u;
  const uint sk_enc = meta >> 16u;
  const uint n_sk = SK_MODE ? ((sk_enc != 0u) ? sk_enc : 4u) : 1u;
  const uint steps = (k_tiles >> 3u) / n_sk;
  const uint kt0 = (SK_MODE ? (split_id * 8u + ks_id) : ks_id) * steps;
  const uint kt1 = kt0 + steps;
  const device uchar* c0 = trellis + ulong((w0 >> 4u) + tn) * ns;
  const ushort prev_sh = ushort((lane & 24u) | ((lane + 7u) & 7u));
  float alo0 = 0.0f, alo1 = 0.0f, alo2 = 0.0f, alo3 = 0.0f;
  float ahi0 = 0.0f, ahi1 = 0.0f, ahi2 = 0.0f, ahi3 = 0.0f;

  for (uint kt = kt0; kt < kt1; ++kt) {
    const device uint* tp = reinterpret_cast<const device uint*>(c0 + ulong(kt) * ks);
    const uint kb = kt << 4u;
    float wv[16];
    if (MODE == 4u) {
      const uint4 w = *reinterpret_cast<const device uint4*>(tp + c * 4u);
      const uint wp = simd_shuffle(w.w, prev_sh);
      wv[0] = float(dory_m3_w(((wp << 4u) | (w.x >> 28u)) & 0xFFFFu, lut));
      wv[1] = float(dory_m3_w(((wp << 8u) | (w.x >> 24u)) & 0xFFFFu, lut));
      wv[2] = float(dory_m3_w(((w.x << 4u) | (w.y >> 28u)) & 0xFFFFu, lut));
      wv[3] = float(dory_m3_w(((w.x << 8u) | (w.y >> 24u)) & 0xFFFFu, lut));
      wv[4] = float(dory_m3_w(((w.y << 4u) | (w.z >> 28u)) & 0xFFFFu, lut));
      wv[5] = float(dory_m3_w(((w.y << 8u) | (w.z >> 24u)) & 0xFFFFu, lut));
      wv[6] = float(dory_m3_w(((w.z << 4u) | (w.w >> 28u)) & 0xFFFFu, lut));
      wv[7] = float(dory_m3_w(((w.z << 8u) | (w.w >> 24u)) & 0xFFFFu, lut));
      wv[8] = float(dory_m3_w(((wp << 12u) | (w.x >> 20u)) & 0xFFFFu, lut));
      wv[9] = float(dory_m3_w(w.x >> 16u, lut));
      wv[10] = float(dory_m3_w(((w.x << 12u) | (w.y >> 20u)) & 0xFFFFu, lut));
      wv[11] = float(dory_m3_w(w.y >> 16u, lut));
      wv[12] = float(dory_m3_w(((w.y << 12u) | (w.z >> 20u)) & 0xFFFFu, lut));
      wv[13] = float(dory_m3_w(w.z >> 16u, lut));
      wv[14] = float(dory_m3_w(((w.z << 12u) | (w.w >> 20u)) & 0xFFFFu, lut));
      wv[15] = float(dory_m3_w(w.w >> 16u, lut));
      dory_m3_fma16_row(alo0, X + kb, wv);
      if (rows > 1u) dory_m3_fma16_row(alo1, X + ulong(K) + kb, wv);
      if (rows > 2u) dory_m3_fma16_row(alo2, X + 2ul * K + kb, wv);
      if (rows > 3u) dory_m3_fma16_row(alo3, X + 3ul * K + kb, wv);

      wv[0] = float(dory_m3_w((w.x >> 12u) & 0xFFFFu, lut));  wv[1] = float(dory_m3_w((w.x >> 8u) & 0xFFFFu, lut));
      wv[2] = float(dory_m3_w((w.y >> 12u) & 0xFFFFu, lut));  wv[3] = float(dory_m3_w((w.y >> 8u) & 0xFFFFu, lut));
      wv[4] = float(dory_m3_w((w.z >> 12u) & 0xFFFFu, lut));  wv[5] = float(dory_m3_w((w.z >> 8u) & 0xFFFFu, lut));
      wv[6] = float(dory_m3_w((w.w >> 12u) & 0xFFFFu, lut));  wv[7] = float(dory_m3_w((w.w >> 8u) & 0xFFFFu, lut));
      wv[8] = float(dory_m3_w((w.x >> 4u) & 0xFFFFu, lut));   wv[9] = float(dory_m3_w(w.x & 0xFFFFu, lut));
      wv[10] = float(dory_m3_w((w.y >> 4u) & 0xFFFFu, lut));  wv[11] = float(dory_m3_w(w.y & 0xFFFFu, lut));
      wv[12] = float(dory_m3_w((w.z >> 4u) & 0xFFFFu, lut));  wv[13] = float(dory_m3_w(w.z & 0xFFFFu, lut));
      wv[14] = float(dory_m3_w((w.w >> 4u) & 0xFFFFu, lut));  wv[15] = float(dory_m3_w(w.w & 0xFFFFu, lut));
      dory_m3_fma16_row(ahi0, X + kb, wv);
      if (rows > 1u) dory_m3_fma16_row(ahi1, X + ulong(K) + kb, wv);
      if (rows > 2u) dory_m3_fma16_row(ahi2, X + 2ul * K + kb, wv);
      if (rows > 3u) dory_m3_fma16_row(ahi3, X + 3ul * K + kb, wv);
    } else if (MODE == 3u) {
      const uint bw = c * 3u;
      const uint w0w = tp[bw], w1w = tp[bw + 1u], w2w = tp[bw + 2u];
      const uint wp = simd_shuffle(w2w, prev_sh);
      wv[0] = float(dory_m3_w(((wp << 3u) | (w0w >> 29u)) & 0xFFFFu, lut));
      wv[1] = float(dory_m3_w(((wp << 6u) | (w0w >> 26u)) & 0xFFFFu, lut));
      wv[2] = float(dory_m3_w((w0w >> 5u) & 0xFFFFu, lut));
      wv[3] = float(dory_m3_w((w0w >> 2u) & 0xFFFFu, lut));
      wv[4] = float(dory_m3_w((w1w >> 13u) & 0xFFFFu, lut));
      wv[5] = float(dory_m3_w((w1w >> 10u) & 0xFFFFu, lut));
      wv[6] = float(dory_m3_w(((w1w << 11u) | (w2w >> 21u)) & 0xFFFFu, lut));
      wv[7] = float(dory_m3_w(((w1w << 14u) | (w2w >> 18u)) & 0xFFFFu, lut));
      wv[8] = float(dory_m3_w(((wp << 9u) | (w0w >> 23u)) & 0xFFFFu, lut));
      wv[9] = float(dory_m3_w(((wp << 12u) | (w0w >> 20u)) & 0xFFFFu, lut));
      wv[10] = float(dory_m3_w(((w0w << 1u) | (w1w >> 31u)) & 0xFFFFu, lut));
      wv[11] = float(dory_m3_w(((w0w << 4u) | (w1w >> 28u)) & 0xFFFFu, lut));
      wv[12] = float(dory_m3_w((w1w >> 7u) & 0xFFFFu, lut));
      wv[13] = float(dory_m3_w((w1w >> 4u) & 0xFFFFu, lut));
      wv[14] = float(dory_m3_w((w2w >> 15u) & 0xFFFFu, lut));
      wv[15] = float(dory_m3_w((w2w >> 12u) & 0xFFFFu, lut));
      dory_m3_fma16_row(alo0, X + kb, wv);
      if (rows > 1u) dory_m3_fma16_row(alo1, X + ulong(K) + kb, wv);
      if (rows > 2u) dory_m3_fma16_row(alo2, X + 2ul * K + kb, wv);
      if (rows > 3u) dory_m3_fma16_row(alo3, X + 3ul * K + kb, wv);

      wv[0] = float(dory_m3_w(((wp << 15u) | (w0w >> 17u)) & 0xFFFFu, lut));
      wv[1] = float(dory_m3_w((w0w >> 14u) & 0xFFFFu, lut));
      wv[2] = float(dory_m3_w(((w0w << 7u) | (w1w >> 25u)) & 0xFFFFu, lut));
      wv[3] = float(dory_m3_w(((w0w << 10u) | (w1w >> 22u)) & 0xFFFFu, lut));
      wv[4] = float(dory_m3_w((w1w >> 1u) & 0xFFFFu, lut));
      wv[5] = float(dory_m3_w(((w1w << 2u) | (w2w >> 30u)) & 0xFFFFu, lut));
      wv[6] = float(dory_m3_w((w2w >> 9u) & 0xFFFFu, lut));
      wv[7] = float(dory_m3_w((w2w >> 6u) & 0xFFFFu, lut));
      wv[8] = float(dory_m3_w((w0w >> 11u) & 0xFFFFu, lut));
      wv[9] = float(dory_m3_w((w0w >> 8u) & 0xFFFFu, lut));
      wv[10] = float(dory_m3_w(((w0w << 13u) | (w1w >> 19u)) & 0xFFFFu, lut));
      wv[11] = float(dory_m3_w(w1w >> 16u, lut));
      wv[12] = float(dory_m3_w(((w1w << 5u) | (w2w >> 27u)) & 0xFFFFu, lut));
      wv[13] = float(dory_m3_w(((w1w << 8u) | (w2w >> 24u)) & 0xFFFFu, lut));
      wv[14] = float(dory_m3_w((w2w >> 3u) & 0xFFFFu, lut));
      wv[15] = float(dory_m3_w(w2w & 0xFFFFu, lut));
      dory_m3_fma16_row(ahi0, X + kb, wv);
      if (rows > 1u) dory_m3_fma16_row(ahi1, X + ulong(K) + kb, wv);
      if (rows > 2u) dory_m3_fma16_row(ahi2, X + 2ul * K + kb, wv);
      if (rows > 3u) dory_m3_fma16_row(ahi3, X + 3ul * K + kb, wv);
    } else {
      const uint bw = c * 5u;
      const uint w0w = tp[bw], w1w = tp[bw + 1u], w2w = tp[bw + 2u], w3w = tp[bw + 3u], w4w = tp[bw + 4u];
      const uint wp = simd_shuffle(w4w, prev_sh);
      wv[0] = float(dory_m3_w(((wp << 5u) | (w0w >> 27u)) & 0xFFFFu, lut));
      wv[1] = float(dory_m3_w(((wp << 10u) | (w0w >> 22u)) & 0xFFFFu, lut));
      wv[2] = float(dory_m3_w(((w0w << 13u) | (w1w >> 19u)) & 0xFFFFu, lut));
      wv[3] = float(dory_m3_w((w1w >> 14u) & 0xFFFFu, lut));
      wv[4] = float(dory_m3_w((w2w >> 11u) & 0xFFFFu, lut));
      wv[5] = float(dory_m3_w((w2w >> 6u) & 0xFFFFu, lut));
      wv[6] = float(dory_m3_w((w3w >> 3u) & 0xFFFFu, lut));
      wv[7] = float(dory_m3_w(((w3w << 2u) | (w4w >> 30u)) & 0xFFFFu, lut));
      wv[8] = float(dory_m3_w(((wp << 15u) | (w0w >> 17u)) & 0xFFFFu, lut));
      wv[9] = float(dory_m3_w((w0w >> 12u) & 0xFFFFu, lut));
      wv[10] = float(dory_m3_w((w1w >> 9u) & 0xFFFFu, lut));
      wv[11] = float(dory_m3_w((w1w >> 4u) & 0xFFFFu, lut));
      wv[12] = float(dory_m3_w((w2w >> 1u) & 0xFFFFu, lut));
      wv[13] = float(dory_m3_w(((w2w << 4u) | (w3w >> 28u)) & 0xFFFFu, lut));
      wv[14] = float(dory_m3_w(((w3w << 7u) | (w4w >> 25u)) & 0xFFFFu, lut));
      wv[15] = float(dory_m3_w(((w3w << 12u) | (w4w >> 20u)) & 0xFFFFu, lut));
      dory_m3_fma16_row(alo0, X + kb, wv);
      if (rows > 1u) dory_m3_fma16_row(alo1, X + ulong(K) + kb, wv);
      if (rows > 2u) dory_m3_fma16_row(alo2, X + 2ul * K + kb, wv);
      if (rows > 3u) dory_m3_fma16_row(alo3, X + 3ul * K + kb, wv);

      wv[0] = float(dory_m3_w((w0w >> 7u) & 0xFFFFu, lut));
      wv[1] = float(dory_m3_w((w0w >> 2u) & 0xFFFFu, lut));
      wv[2] = float(dory_m3_w(((w1w << 1u) | (w2w >> 31u)) & 0xFFFFu, lut));
      wv[3] = float(dory_m3_w(((w1w << 6u) | (w2w >> 26u)) & 0xFFFFu, lut));
      wv[4] = float(dory_m3_w(((w2w << 9u) | (w3w >> 23u)) & 0xFFFFu, lut));
      wv[5] = float(dory_m3_w(((w2w << 14u) | (w3w >> 18u)) & 0xFFFFu, lut));
      wv[6] = float(dory_m3_w((w4w >> 15u) & 0xFFFFu, lut));
      wv[7] = float(dory_m3_w((w4w >> 10u) & 0xFFFFu, lut));
      wv[8] = float(dory_m3_w(((w0w << 3u) | (w1w >> 29u)) & 0xFFFFu, lut));
      wv[9] = float(dory_m3_w(((w0w << 8u) | (w1w >> 24u)) & 0xFFFFu, lut));
      wv[10] = float(dory_m3_w(((w1w << 11u) | (w2w >> 21u)) & 0xFFFFu, lut));
      wv[11] = float(dory_m3_w(w2w >> 16u, lut));
      wv[12] = float(dory_m3_w((w3w >> 13u) & 0xFFFFu, lut));
      wv[13] = float(dory_m3_w((w3w >> 8u) & 0xFFFFu, lut));
      wv[14] = float(dory_m3_w((w4w >> 5u) & 0xFFFFu, lut));
      wv[15] = float(dory_m3_w(w4w & 0xFFFFu, lut));
      dory_m3_fma16_row(ahi0, X + kb, wv);
      if (rows > 1u) dory_m3_fma16_row(ahi1, X + ulong(K) + kb, wv);
      if (rows > 2u) dory_m3_fma16_row(ahi2, X + 2ul * K + kb, wv);
      if (rows > 3u) dory_m3_fma16_row(ahi3, X + 3ul * K + kb, wv);
    }
  }

  const ulong dst_plane = SK_MODE ? (ulong(split_id) * rows) : 0ul;
  const float rlo[4] = { alo0, alo1, alo2, alo3 };
  const float rhi[4] = { ahi0, ahi1, ahi2, ahi3 };
  for (uint r = 0u; r < rows; ++r) {
    if (r > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    red[ks_id * 32u + tn * 16u + c] = rlo[r];
    red[ks_id * 32u + tn * 16u + c + 8u] = rhi[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
      const float v = ((red[tid] + red[32u + tid]) + (red[64u + tid] + red[96u + tid])) +
                      ((red[128u + tid] + red[160u + tid]) + (red[192u + tid] + red[224u + tid]));
      sums[(dst_plane + r) * n + w0 + tid] = v;
    }
  }
}
