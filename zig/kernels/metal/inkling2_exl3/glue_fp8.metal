// Block-FP8 e4m3 (128x128 or 1x128) embedding lookup and RMSNorm for Inkling 2 Mini.

inline float ink_e4m3(uint code) {
  const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
  const float s = (code & 0x80u) ? -v : v;
  return (code & 0x7Fu) == 0x7Fu ? NAN : s;
}

inline float ink_fp8_scale(const device uchar* scale_bytes, size_t idx, uint scale_dtype) {
  if (scale_dtype == 0u) return ((const device float*)scale_bytes)[idx];
  if (scale_dtype == 1u) return float(((const device bfloat*)scale_bytes)[idx]);
  return float(((const device half*)scale_bytes)[idx]);
}

struct InkEmbedFp8Args { uint rows, scale_stride, scale_dtype, scale_row_div; };

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_embed_norm_fp8(
    const device uint* ids [[buffer(0)]], const device uchar* table [[buffer(1)]],
    const device uchar* scale_inv [[buffer(2)]], const device bfloat* weight [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant InkEmbedFp8Args& a [[buffer(5)]],
    uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint tok = ids[row];
  const device uchar* x = table + size_t(tok) * 2304u;
  const size_t srow = size_t(tok / a.scale_row_div) * a.scale_stride;
  float vals[9];
  float part = 0.0f;
  for (uint j = 0u; j < 9u; ++j) {
    const uint d = t + j * 256u;
    const float v = ink_e4m3(x[d]) * ink_fp8_scale(scale_inv, srow + d / 128u, a.scale_dtype);
    vals[j] = v;
    part += v * v;
  }
  threadgroup float red[8], inverse;
  const float reduced = simd_sum(part);
  if (lane == 0) red[t / 32] = reduced;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float total = 0.0f;
    for (uint j = 0; j < 8; ++j) total += red[j];
    inverse = precise::rsqrt(precise::divide(total, 2304.0f) + INKLING_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0u; j < 9u; ++j) {
    const uint d = t + j * 256u;
    out[size_t(row) * 2304u + d] = bfloat(float(weight[d]) * (vals[j] * inverse));
  }
}

inline float ink_e2m1(uint code) {
  const uint m = code & 7u;
  const float mag = m == 0u ? 0.0f : m == 1u ? 0.5f : m == 2u ? 1.0f : m == 3u ? 1.5f :
                    m == 4u ? 2.0f : m == 5u ? 3.0f : m == 6u ? 4.0f : 6.0f;
  return (code & 8u) ? -mag : mag;
}

inline float ink_exl3_val(ushort s, uint cb) {
  const uint su = uint(s);
  if (cb == 2u) {
    const uint x = su * 0x83DCD12Du;
    const uint h = 1024u + (x & 255u) + ((x >> 8u) & 255u) + ((x >> 16u) & 255u) + ((x >> 24u) & 255u);
    return float(half(fma(float(h), float(as_type<half>(ushort(0x1EEEu))), float(as_type<half>(ushort(0xC931u))))));
  }
  const uint x = (cb == 1u) ? (su * 0xCBAC1FEDu) : (su * 89226354u + 64248484u);
  const uint m = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return float(half(float(as_type<half>(ushort(m & 0xFFFFu))) + float(as_type<half>(ushort(m >> 16u)))));
}

inline ushort ink_exl3_state(const device ushort* tile, uint p, uint halves) {
  const uint ring = 128u * halves;
  const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1u;
  const uint start = (end + ring - 16u) % ring;
  const uint wi = start >> 5u, off = start & 31u;
  const uint next = (wi + 1u == 4u * halves) ? 0u : (wi + 1u);
  const uint w0 = uint(tile[2u * wi]) | (uint(tile[2u * wi + 1u]) << 16u);
  const uint w1 = uint(tile[2u * next]) | (uint(tile[2u * next + 1u]) << 16u);
  const uint sh = off == 0u ? (w0 >> 16u) : (off <= 16u ? ((w0 << off) >> 16u) : (((w0 << off) | (w1 >> (32u - off))) >> 16u));
  return ushort(sh & 0xFFFFu);
}

inline void ink_exl3_hadamard128(thread float v[4], uint lane) {
  for (uint j = 0u; j < 4u; ++j) {
    for (ushort s = 1u; s <= 16u; s <<= 1u) {
      const float o = simd_shuffle_xor(v[j], s);
      v[j] = (lane & s) ? (o - v[j]) : (v[j] + o);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
}

struct InkEmbedQuantArgs { uint rows, mode, halves, codebook; float global; uint pad0, pad1, pad2; };

// ModelOpt NVFP4 (mode=0) or row-local EXL3 (mode=1) embedding lookup and RMSNorm on the fly.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_embed_norm_quant(
    const device uint* ids [[buffer(0)]], const device uchar* table [[buffer(1)]],
    const device uchar* aux0 [[buffer(2)]], const device uchar* aux1 [[buffer(3)]],
    const device bfloat* weight [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant InkEmbedQuantArgs& a [[buffer(6)]],
    uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint tok = ids[row];
  const uint sg = t >> 5u;
  float vals[12];
  float part = 0.0f;
  if (a.mode == 0u) {
    const device uchar* codes = table + size_t(tok) * 1152u;
    const device uchar* scales = aux0 + size_t(tok) * 144u;
    for (uint j = 0u; j < 9u; ++j) {
      const uint d = t + j * 256u;
      const uint byte = codes[d >> 1u];
      const uint nib = (d & 1u) ? (byte >> 4u) : (byte & 0xFu);
      const float v = (ink_e2m1(nib) * ink_e4m3(scales[d >> 4u])) * a.global;
      vals[j] = v;
      part += v * v;
    }
  } else {
    const device ushort* trellis = (const device ushort*)table;
    const device half* svh = (const device half*)aux0;
    const device half* suh = (const device half*)aux1;
    const uint tr = tok >> 4u, r = tok & 15u, tw = a.halves * 8u;
    const float su_tok = float(suh[tok]);
    for (uint bi = 0u; bi < 3u; ++bi) {
      const uint b = sg + bi * 8u;
      if (b >= 18u) break;
      float v[4];
      for (uint j = 0u; j < 4u; ++j) {
        const uint d = b * 128u + lane + j * 32u;
        const uint tc = d >> 4u, c = d & 15u;
        const uint l = ((c & 7u) << 2u) | ((r >> 1u) & 3u);
        const uint e = ((c >> 3u) << 2u) | ((r >> 3u) << 1u) | (r & 1u);
        const device ushort* tile = trellis + (size_t(tr) * 144u + tc) * tw;
        v[j] = ink_exl3_val(ink_exl3_state(tile, (l << 3u) | e, a.halves), a.codebook);
      }
      ink_exl3_hadamard128(v, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint d = b * 128u + lane + j * 32u;
        const float val = (v[j] * 0.08838834764831845f) * float(svh[d]) * su_tok;
        vals[bi * 4u + j] = val;
        part += val * val;
      }
    }
  }
  threadgroup float red[8], inverse;
  const float reduced = simd_sum(part);
  if (lane == 0u) red[sg] = reduced;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float total = 0.0f;
    for (uint j = 0u; j < 8u; ++j) total += red[j];
    inverse = precise::rsqrt(precise::divide(total, 2304.0f) + INKLING_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.mode == 0u) {
    for (uint j = 0u; j < 9u; ++j) {
      const uint d = t + j * 256u;
      out[size_t(row) * 2304u + d] = bfloat(float(weight[d]) * (vals[j] * inverse));
    }
  } else {
    for (uint bi = 0u; bi < 3u; ++bi) {
      const uint b = sg + bi * 8u;
      if (b >= 18u) break;
      for (uint j = 0u; j < 4u; ++j) {
        const uint d = b * 128u + lane + j * 32u;
        out[size_t(row) * 2304u + d] = bfloat(float(weight[d]) * (vals[bi * 4u + j] * inverse));
      }
    }
  }
}

// Softcap30 and 1024-column argmax partials over BF16 unembed outputs.
struct InkLogitFinishArgs { uint rows, vocab, raw_stride, flags, part_stride; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_logits_finish(
    const device bfloat* raw [[buffer(0)]], device float* out [[buffer(1)]],
    device float* part_vals [[buffer(2)]], device uint* part_ids [[buffer(3)]],
    constant InkLogitFinishArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_vals[8];
  threadgroup uint sg_ids[8];
  const uint row = tg.y;
  if (row >= a.rows) return;
  const uint v0 = tg.x * 1024u + t * 4u;
  const device bfloat* src = raw + size_t(row) * a.raw_stride;
  device float* dst = out + size_t(row) * a.vocab;
  float bv = 0.0f;
  uint bid = 0xffffffffu;
  if (v0 + 4u <= a.vocab) {
    const bfloat4 rv = *(const device bfloat4*)(src + v0);
    const float4 y = float4(ink_cap(float(rv.x), 30.0f), ink_cap(float(rv.y), 30.0f),
                            ink_cap(float(rv.z), 30.0f), ink_cap(float(rv.w), 30.0f));
    if ((a.flags & 1u) != 0u) {
      dst[v0] = y.x; dst[v0 + 1u] = y.y; dst[v0 + 2u] = y.z; dst[v0 + 3u] = y.w;
    }
    if ((a.flags & 2u) != 0u) {
      bv = y.x; bid = v0;
      if (ink_argmax_better(y.y, v0 + 1u, bv, bid)) { bv = y.y; bid = v0 + 1u; }
      if (ink_argmax_better(y.z, v0 + 2u, bv, bid)) { bv = y.z; bid = v0 + 2u; }
      if (ink_argmax_better(y.w, v0 + 3u, bv, bid)) { bv = y.w; bid = v0 + 3u; }
    }
  } else {
    for (uint j = 0u; j < 4u && v0 + j < a.vocab; ++j) {
      const float y = ink_cap(float(src[v0 + j]), 30.0f);
      if ((a.flags & 1u) != 0u) dst[v0 + j] = y;
      if ((a.flags & 2u) != 0u && ink_argmax_better(y, v0 + j, bv, bid)) { bv = y; bid = v0 + j; }
    }
  }
  if ((a.flags & 2u) == 0u) return;
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(bv, d);
    const uint oid = simd_shuffle_xor(bid, d);
    if (ink_argmax_better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) { sg_vals[sg] = bv; sg_ids[sg] = bid; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float fv = (lane < 8u) ? sg_vals[lane] : 0.0f;
    uint fid = (lane < 8u) ? sg_ids[lane] : 0xffffffffu;
    for (ushort d = 4u; d > 0u; d >>= 1u) {
      const float ov = simd_shuffle_xor(fv, d);
      const uint oid = simd_shuffle_xor(fid, d);
      if (ink_argmax_better(ov, oid, fv, fid)) { fv = ov; fid = oid; }
    }
    if (lane == 0u) {
      const size_t idx = size_t(row) * a.part_stride + tg.x;
      part_vals[idx] = fv;
      part_ids[idx] = fid;
    }
  }
}
