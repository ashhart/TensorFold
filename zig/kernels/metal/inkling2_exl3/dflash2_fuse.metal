// Fused DFlash2 elementwise, producer-xsum, batched absorb and batched walk kernels (TF_INK_DF2_FUSE_OPS).
#include <metal_stdlib>
using namespace metal;

struct df_embed_norm_args { uint rows, width; float eps_emb, eps_norm; };
struct df_embed_fp8_norm_args { uint rows, width; float eps_emb, eps_norm; uint scale_stride, scale_dtype, scale_row_div, pad; };
struct df_conv0_xsum_args { uint rows, width, block, groups, xs_stride, pad; };
struct df_conv1_norm_args { uint rows, width, block, groups; float eps; uint xs_stride; };
struct df_silu_xsum_args { uint rows, width, xs_stride, pad; };
struct df_mvec_xsum_args { uint rows, heads, topk, xs_stride, xs_row0, pad; };
struct df_mvec_batch_xsum_args { uint rows, heads, max_blocks, n_blocks, xs_stride, pad; };
struct df_walk_slot { uint row_base, slots, seq_off, pad; };
struct df_walk_batch_args { uint n_blocks, rank, top, vocab, ustride, pad; };
struct df_walk_sample_slot {
  uint row_base, slots, seq_off, pos0;
  uint seed_lo, seed_hi, top_k, flags;
  float inv_t, top_p, min_log, alpha;
};
struct df_walk_batch_sample_args { uint n_blocks, rank, top, vocab, ustride; float softcap; };
struct df_absorb_seg { ulong src_ptr; uint row0, rows, pos0, seg_idx; };
struct df_gather_xsum_args { uint rows, width, xs_stride, n_segs; };
struct df_norm16_xsum_args { uint rows, width; float eps; uint xs_stride; };
struct df_ctx_row { uint seg_idx, pos; };
struct df_prep_ctx_batch_args { uint rows, layers, kv_heads, stride, ring, pad; float eps, theta; };
struct df_blk_desc_f { ulong k_ptr, v_ptr; uint anchor, first, blocks, hi, from, row_base; };

inline float df_f_e4m3(uint code) {
  const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
  const float s = (code & 0x80u) ? -v : v;
  return (code & 0x7Fu) == 0x7Fu ? NAN : s;
}

inline float df_f_fp8_scale(const device uchar* scale_bytes, size_t idx, uint scale_dtype) {
  if (scale_dtype == 0u) return ((const device float*)scale_bytes)[idx];
  if (scale_dtype == 1u) return float(((const device bfloat*)scale_bytes)[idx]);
  return float(((const device half*)scale_bytes)[idx]);
}

// Fuses df_embed + layer-0 df_norm(add=0): writes resid and layer-0 normed x in one launch.
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_embed_norm(
    const device uint* ids [[buffer(0)]], const device bfloat* E [[buffer(1)]],
    const device bfloat* W_emb [[buffer(2)]], const device bfloat* W_norm [[buffer(3)]],
    constant df_embed_norm_args& a [[buffer(4)]], device float* R [[buffer(5)]],
    device bfloat* out [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
  const device bfloat* x = E + (size_t)ids[row] * a.width;
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += n) sum = fma(float(x[i]), float(x[i]), sum);
  sum = simd_sum(sum);
  threadgroup float part[32];
  if (t % 32 == 0) part[t / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < n / 32; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps_emb);
  float sum2 = 0.0f;
  device float* rr = R + (size_t)row * a.width;
  for (uint i = t; i < a.width; i += n) {
    const float rv = float(bfloat(float(W_emb[i]) * (float(x[i]) * inv)));
    rr[i] = rv;
    sum2 = fma(rv, rv, sum2);
  }
  sum2 = simd_sum(sum2);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t % 32 == 0) part[t / 32] = sum2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total2 = 0.0f;
  for (uint s = 0; s < n / 32; ++s) total2 += part[s];
  const float inv2 = precise::rsqrt(total2 / float(a.width) + a.eps_norm);
  device bfloat* dst = out + (size_t)row * a.width;
  for (uint i = t; i < a.width; i += n) dst[i] = bfloat(float(W_norm[i]) * float(bfloat(rr[i] * inv2)));
}

// Fuses df_embed_fp8 + layer-0 df_norm(add=0): writes resid and layer-0 normed x in one launch.
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_embed_fp8_norm(
    const device uint* ids [[buffer(0)]], const device uchar* E [[buffer(1)]],
    const device uchar* S [[buffer(2)]], const device bfloat* W_emb [[buffer(3)]],
    const device bfloat* W_norm [[buffer(4)]], constant df_embed_fp8_norm_args& a [[buffer(5)]],
    device float* R [[buffer(6)]], device bfloat* out [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    uint n [[threads_per_threadgroup]]) {
  const uint tok = ids[row];
  const device uchar* x = E + (size_t)tok * a.width;
  const size_t srow = size_t(tok / a.scale_row_div) * a.scale_stride;
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += n) {
    const float v = df_f_e4m3(x[i]) * df_f_fp8_scale(S, srow + i / 128u, a.scale_dtype);
    sum = fma(v, v, sum);
  }
  sum = simd_sum(sum);
  threadgroup float part[32];
  if (t % 32 == 0) part[t / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < n / 32; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps_emb);
  float sum2 = 0.0f;
  device float* rr = R + (size_t)row * a.width;
  for (uint i = t; i < a.width; i += n) {
    const float v = df_f_e4m3(x[i]) * df_f_fp8_scale(S, srow + i / 128u, a.scale_dtype);
    const float rv = float(bfloat(float(W_emb[i]) * (v * inv)));
    rr[i] = rv;
    sum2 = fma(rv, rv, sum2);
  }
  sum2 = simd_sum(sum2);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t % 32 == 0) part[t / 32] = sum2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total2 = 0.0f;
  for (uint s = 0; s < n / 32; ++s) total2 += part[s];
  const float inv2 = precise::rsqrt(total2 / float(a.width) + a.eps_norm);
  device bfloat* dst = out + (size_t)row * a.width;
  for (uint i = t; i < a.width; i += n) dst[i] = bfloat(float(W_norm[i]) * float(bfloat(rr[i] * inv2)));
}

// Fuses df_conv(side=0) + exact left-to-right 64-element Q4 group sums into XS (1 TG per group64 x row).
[[kernel, max_total_threads_per_threadgroup(64)]]
void df_conv0_xsum(
    const device bfloat* X [[buffer(0)]], const device bfloat* D [[buffer(1)]],
    const device bfloat* base [[buffer(2)]], constant df_conv0_xsum_args& a [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], device float* XS [[buffer(5)]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint g64 = tg.x, r = tg.y;
  const uint ch = g64 * 64u + t;
  if (r >= a.rows || ch >= a.width) return;
  const uint g = ch / (a.width / a.groups);
  const device bfloat* d = D + (size_t)r * 4u * a.groups;
  const float c0 = float(bfloat(float(base[ch]) + float(d[g])));
  const float c1 = float(bfloat(float(base[a.width + ch]) + float(d[a.groups + g])));
  float y = float(bfloat(c0 * float(X[(size_t)r * a.width + ch])));
  if (r % a.block >= 1u) y = float(bfloat(y + float(bfloat(c1 * float(X[(size_t)(r - 1u) * a.width + ch])))));
  const bfloat yv = bfloat(y);
  Y[(size_t)r * a.width + ch] = yv;
  threadgroup bfloat tg_y[64];
  tg_y[t] = yv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float acc = 0.0f;
    for (uint i = 0u; i < 64u; ++i) acc += float(tg_y[i]);
    XS[(size_t)g64 * a.xs_stride + r] = acc;
  }
}

// Exact df_conv(side=1) + df_norm(add=1) on one row without materializing yc in DRAM.
inline void df_conv1_norm_row(
    const device bfloat* Y, const device bfloat* D, const device bfloat* base,
    device float* R, const device bfloat* W, device bfloat* out, device float* XS,
    uint src_row, uint out_row, uint width, uint block, uint groups, float eps, uint xs_stride,
    bool write_xs, uint t, uint n, threadgroup float* part, threadgroup bfloat* tg_out) {
  const uint gdiv = width / groups;
  const device bfloat* d = D + (size_t)src_row * 4u * groups + 2u * groups;
  device float* rr = R + (size_t)src_row * width;
  const bool has_prev = (src_row % block) >= 1u;
  float sum = 0.0f;
  for (uint i = t; i < width; i += n) {
    const uint g = i / gdiv;
    const float c0 = float(bfloat(float(base[2u * width + i]) + float(d[g])));
    const float c1 = float(bfloat(float(base[3u * width + i]) + float(d[groups + g])));
    float y = float(bfloat(c0 * float(Y[(size_t)src_row * width + i])));
    if (has_prev) y = float(bfloat(y + float(bfloat(c1 * float(Y[(size_t)(src_row - 1u) * width + i])))));
    const float rv = float(bfloat(rr[i] + float(bfloat(y))));
    rr[i] = rv;
    sum = fma(rv, rv, sum);
  }
  sum = simd_sum(sum);
  if (t % 32 == 0) part[t / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < n / 32; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(width) + eps);
  device bfloat* dst = out + (size_t)out_row * width;
  for (uint i = t; i < width; i += n) {
    const bfloat ov = bfloat(float(W[i]) * float(bfloat(rr[i] * inv)));
    dst[i] = ov;
    if (write_xs) tg_out[i] = ov;
  }
  if (write_xs) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint kg = width / 64u;
    if (t < kg) {
      float acc = 0.0f;
      const uint b0 = t * 64u;
      for (uint i = 0u; i < 64u; ++i) acc += float(tg_out[b0 + i]);
      XS[(size_t)t * xs_stride + out_row] = acc;
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void df_conv1_norm(
    const device bfloat* Y [[buffer(0)]], const device bfloat* D [[buffer(1)]],
    const device bfloat* base [[buffer(2)]], device float* R [[buffer(3)]],
    const device bfloat* W [[buffer(4)]], constant df_conv1_norm_args& a [[buffer(5)]],
    device bfloat* out [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[32];
  df_conv1_norm_row(Y, D, base, R, W, out, nullptr, row, row, a.width, a.block, a.groups, a.eps, 0u, false, t, n, part, nullptr);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void df_conv1_norm_xsum(
    const device bfloat* Y [[buffer(0)]], const device bfloat* D [[buffer(1)]],
    const device bfloat* base [[buffer(2)]], device float* R [[buffer(3)]],
    const device bfloat* W [[buffer(4)]], constant df_conv1_norm_args& a [[buffer(5)]],
    device bfloat* out [[buffer(6)]], device float* XS [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    uint n [[threads_per_threadgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[32];
  threadgroup bfloat tg_out[2304];
  df_conv1_norm_row(Y, D, base, R, W, out, XS, row, row, a.width, a.block, a.groups, a.eps, a.xs_stride, true, t, n, part, tg_out);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void df_conv1_norm_trim_xsum(
    const device bfloat* Y [[buffer(0)]], const device bfloat* D [[buffer(1)]],
    const device bfloat* base [[buffer(2)]], device float* R [[buffer(3)]],
    const device bfloat* W [[buffer(4)]], constant uint* src_rows [[buffer(5)]],
    constant df_conv1_norm_args& a [[buffer(6)]], device bfloat* out [[buffer(7)]],
    device float* XS [[buffer(8)]], uint out_row [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
  if (out_row >= a.rows) return;
  threadgroup float part[32];
  threadgroup bfloat tg_out[2304];
  df_conv1_norm_row(Y, D, base, R, W, out, XS, src_rows[out_row], out_row, a.width, a.block, a.groups, a.eps, a.xs_stride, true, t, n, part, tg_out);
}

// Fuses df_silu + exact left-to-right 64-element Q4 group sums into XS for down_proj.
[[kernel, max_total_threads_per_threadgroup(64)]]
void df_silu_xsum(
    const device bfloat* GU [[buffer(0)]], constant df_silu_xsum_args& a [[buffer(1)]],
    device bfloat* A [[buffer(2)]], device float* XS [[buffer(3)]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint g64 = tg.x, r = tg.y;
  const uint ch = g64 * 64u + t;
  if (r >= a.rows || ch >= a.width) return;
  const size_t at = (size_t)r * 2u * a.width + ch;
  const float g = float(GU[at]);
  const float e = precise::exp(-fabs(g));
  const float y = 1.0f / (1.0f + e);
  const float s = g < 0.0f ? e * y : y;
  const bfloat av = bfloat(float(bfloat(g * s)) * float(GU[at + a.width]));
  A[(size_t)r * a.width + ch] = av;
  threadgroup bfloat tg_a[64];
  tg_a[t] = av;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float acc = 0.0f;
    for (uint i = 0u; i < 64u; ++i) acc += float(tg_a[i]);
    XS[(size_t)g64 * a.xs_stride + r] = acc;
  }
}

// Exact df_merge_vec + left-to-right 64-element Q4 group sums into XS for o_proj.
[[kernel, max_total_threads_per_threadgroup(32)]]
void df_merge_vec_xsum(
    const device float* PM [[buffer(0)]], const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]], constant df_mvec_xsum_args& a [[buffer(3)]],
    device bfloat* O [[buffer(4)]], device float* XS [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y;
  const size_t at = (size_t)head * a.rows + row;
  const device float* ms = PM + at * a.topk;
  const device float* ls = PL + at * a.topk;
  float top = -INFINITY;
  for (uint b = lane; b < a.topk; b += 32u) top = max(top, ms[b]);
  top = simd_max(top);
  float total = 0.0f;
  float4 acc = 0.0f;
  for (uint b = 0u; b < a.topk; ++b) {
    if (ls[b] <= 0.0f) continue;
    const float f = fast::exp(ms[b] - top);
    total += ls[b] * f;
    acc += f * *(const device float4*)(PO + (at * a.topk + b) * 128u + 4u * lane);
  }
  acc /= total;
  const bfloat4 bv = bfloat4(acc);
  *(device bfloat4*)(O + ((size_t)row * a.heads + head) * 128u + 4u * lane) = bv;
  threadgroup bfloat4 tg_o[32];
  tg_o[lane] = bv;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u || lane == 16u) {
    float s = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
      const bfloat4 v = tg_o[lane + i];
      s += float(v.x);
      s += float(v.y);
      s += float(v.z);
      s += float(v.w);
    }
    XS[(size_t)(head * 2u + (lane >> 4)) * a.xs_stride + (a.xs_row0 + row)] = s;
  }
}
