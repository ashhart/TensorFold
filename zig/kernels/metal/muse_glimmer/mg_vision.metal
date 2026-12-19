// Muse Glimmer 1.5 Vision Tower, Projector, and Multimodal Embedding Override Kernels.
#include "mg_common.h"

inline float mg_erf(float x) {
  // Abramowitz & Stegun 7.1.26, |error| < 1.5e-7.
  const float a = fabs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * a);
  const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
  const float e = 1.0f - poly * precise::exp(-a * a);
  return x < 0.0f ? -e : e;
}

inline float mg_gelu_erf(float x) {
  return 0.5f * x * (1.0f + mg_erf(x * 0.70710678118654752f));
}

struct VisPatchArgs {
  uint N;
  uint K;      // 1176 (2 * 3 * 14 * 14, multiple of 4)
  uint D;      // 1536
  uint gh;
  uint gw;
  uint pos_h;  // 32
  uint pos_w;  // 32
  uint use_ij; // 1 for Muse Glimmer 1.5
};

// Patch projection (f32[N, K] @ bf16[D, K]^T) + bilinearly interpolated 2D pos embedding -> bf16[N, D].
// Grid: (ceil(D/4), N, 1), TG: (128, 1, 1) (4 simdgroups, 1 output dim per simdgroup).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_vis_patch_embed(
    device const float* pixels [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const bfloat* pos_emb [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisPatchArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.y;
  const uint d = tg.x * 4u + sg;
  if (r >= a.N || d >= a.D) return;

  const uint k4 = a.K >> 2;
  device const float4* xr = reinterpret_cast<device const float4*>(pixels + ulong(r) * a.K);
  device const uint2* wr = reinterpret_cast<device const uint2*>(W + ulong(d) * a.K);
  float acc = 0.0f;
  for (uint i = lane; i < k4; i += 32u) {
    acc += dot(xr[i], mg_bf16x4(wr[i]));
  }
  acc = simd_sum(acc);

  if (lane == 0u) {
    const uint gh_eff = (a.use_ij != 0u) ? a.gh : a.gw;
    const uint gw_eff = (a.use_ij != 0u) ? a.gw : a.gh;
    const uint py = r / gw_eff;
    const uint px = r % gw_eff;
    const float h_pos = (float(py) + 0.5f) * (float(a.pos_h) / float(gh_eff)) - 0.5f;
    const float w_pos = (float(px) + 0.5f) * (float(a.pos_w) / float(gw_eff)) - 0.5f;
    const int hf = int(floor(h_pos));
    const int wf = int(floor(w_pos));
    const int hc = hf + 1;
    const int wc = wf + 1;
    const float h_frac = h_pos - float(hf);
    const float w_frac = w_pos - float(wf);

    const bool hf_ok = (hf >= 0 && hf < int(a.pos_h));
    const bool hc_ok = (hc >= 0 && hc < int(a.pos_h));
    const bool wf_ok = (wf >= 0 && wf < int(a.pos_w));
    const bool wc_ok = (wc >= 0 && wc < int(a.pos_w));

    const uint hf_c = uint(clamp(hf, 0, int(a.pos_h) - 1));
    const uint hc_c = uint(clamp(hc, 0, int(a.pos_h) - 1));
    const uint wf_c = uint(clamp(wf, 0, int(a.pos_w) - 1));
    const uint wc_c = uint(clamp(wc, 0, int(a.pos_w) - 1));

    const float w00 = (hf_ok && wf_ok) ? ((1.0f - h_frac) * (1.0f - w_frac)) : 0.0f;
    const float w01 = (hf_ok && wc_ok) ? ((1.0f - h_frac) * w_frac) : 0.0f;
    const float w10 = (hc_ok && wf_ok) ? (h_frac * (1.0f - w_frac)) : 0.0f;
    const float w11 = (hc_ok && wc_ok) ? (h_frac * w_frac) : 0.0f;

    const ulong i00 = ulong(hf_c * a.pos_w + wf_c) * a.D + d;
    const ulong i01 = ulong(hf_c * a.pos_w + wc_c) * a.D + d;
    const ulong i10 = ulong(hc_c * a.pos_w + wf_c) * a.D + d;
    const ulong i11 = ulong(hc_c * a.pos_w + wc_c) * a.D + d;

    const float pval =
        w00 * float(pos_emb[i00]) +
        w01 * float(pos_emb[i01]) +
        w10 * float(pos_emb[i10]) +
        w11 * float(pos_emb[i11]);
    out[ulong(r) * a.D + d] = bfloat(acc + pval);
  }
}

struct VisNormArgs {
  uint rows;
  uint D;
  float eps;
};

// Standard FP32 LayerNorm: y = ((x - mean) * rsqrt(var + eps)) * w + b.
// Grid: (rows, 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_vis_layer_norm(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant VisNormArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  device const bfloat* xr = X + ulong(tg) * a.D;
  device bfloat* yr = Y + ulong(tg) * a.D;

  threadgroup float sm[10];

  // Pass 1: mean
  float sum = 0.0f;
  for (uint d = tid; d < a.D; d += 256u) sum += float(xr[d]);
  sum = simd_sum(sum);
  if (lane == 0u) sm[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? sm[lane] : 0.0f;
    v = simd_sum(v);
    if (lane == 0u) sm[8] = v / float(a.D);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = sm[8];

  // Pass 2: variance
  float vsum = 0.0f;
  for (uint d = tid; d < a.D; d += 256u) {
    const float diff = float(xr[d]) - mean;
    vsum += diff * diff;
  }
  vsum = simd_sum(vsum);
  if (lane == 0u) sm[sg] = vsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? sm[lane] : 0.0f;
    v = simd_sum(v);
    if (lane == 0u) sm[9] = rsqrt(v / float(a.D) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sm[9];

  for (uint d = tid; d < a.D; d += 256u) {
    const float n = (float(xr[d]) - mean) * inv;
    yr[d] = bfloat(n * float(W[d]) + float(B[d]));
  }
}

// Weightless FP32 RMSNorm (perception_emb_norm): y = x * rsqrt(mean(x^2) + eps).
// Grid: (rows, 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_vis_rms_norm_weightless(
    device const bfloat* X [[buffer(0)]],
    device bfloat* Y [[buffer(1)]],
    constant VisNormArgs& a [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  device const bfloat* xr = X + ulong(tg) * a.D;
  device bfloat* yr = Y + ulong(tg) * a.D;

  threadgroup float sm[8];
  float ssq = 0.0f;
  for (uint d = tid; d < a.D; d += 256u) {
    const float v = float(xr[d]);
    ssq += v * v;
  }
  ssq = simd_sum(ssq);
  if (lane == 0u) sm[sg] = ssq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? sm[lane] : 0.0f;
    v = simd_sum(v);
    if (lane == 0u) sm[0] = rsqrt(v / float(a.D) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sm[0];

  for (uint d = tid; d < a.D; d += 256u) {
    yr[d] = bfloat(float(xr[d]) * inv);
  }
}

struct VisElemArgs {
  uint rows;
  uint D;
};

// In-place y[r, d] += b[d].
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_vis_add_bias(
    device bfloat* Y [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    constant VisElemArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.D || gid.y >= a.rows) return;
  const ulong i = ulong(gid.y) * a.D + gid.x;
  Y[i] = bfloat(float(Y[i]) + float(B[gid.x]));
}

// In-place y[r, d] = gelu_erf(y[r, d] + b[d]).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_vis_bias_gelu(
    device bfloat* Y [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    constant VisElemArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.D || gid.y >= a.rows) return;
  const ulong i = ulong(gid.y) * a.D + gid.x;
  Y[i] = bfloat(mg_gelu_erf(float(Y[i]) + float(B[gid.x])));
}

// In-place y[r, d] = gelu_erf(y[r, d]) (no bias, for vision_adapter).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_vis_gelu(
    device bfloat* Y [[buffer(0)]],
    constant VisElemArgs& a [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.D || gid.y >= a.rows) return;
  const ulong i = ulong(gid.y) * a.D + gid.x;
  Y[i] = bfloat(mg_gelu_erf(float(Y[i])));
}

// Residual update: res[r, d] = res[r, d] + upd[r, d] + b[d].
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_vis_bias_res_add(
    device bfloat* res [[buffer(0)]],
    device const bfloat* upd [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    constant VisElemArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.D || gid.y >= a.rows) return;
  const ulong i = ulong(gid.y) * a.D + gid.x;
  res[i] = bfloat(float(res[i]) + float(upd[i]) + float(B[gid.x]));
}

// Row permutation: out[r, d] = in[perm[r], d] (D multiple of 4).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_vis_permute(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    device const uint* perm [[buffer(2)]],
    constant VisElemArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = a.D >> 2;
  if (gid.x >= d4 || gid.y >= a.rows) return;
  const uint sr = perm[gid.y];
  device const uint2* s2 = reinterpret_cast<device const uint2*>(src + ulong(sr) * a.D);
  device uint2* o2 = reinterpret_cast<device uint2*>(dst + ulong(gid.y) * a.D);
  o2[gid.x] = s2[gid.x];
}

struct VisRopeArgs {
  uint rows;
  uint n_heads;   // 16
  uint head_dim;  // 96
  uint half_dim;  // 48
};

// In-place NeoX half-split 2D RoPE on Q and K ([rows, n_heads, head_dim]), with bias add fused if desired.
// Here Q and K already have bias added; cos_sin has [rows, half_dim] cos then [rows, half_dim] sin.
// Grid: (n_heads * half_dim, rows, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_vis_rope2d(
    device bfloat* Q [[buffer(0)]],
    device bfloat* K [[buffer(1)]],
    device const float* cos_tbl [[buffer(2)]],
    device const float* sin_tbl [[buffer(3)]],
    constant VisRopeArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint total = a.n_heads * a.half_dim;
  if (gid.x >= total || gid.y >= a.rows) return;
  const uint h = gid.x / a.half_dim;
  const uint d = gid.x % a.half_dim;
  const ulong row_base = ulong(gid.y) * (a.n_heads * a.head_dim) + ulong(h) * a.head_dim;
  const ulong cs_idx = ulong(gid.y) * a.half_dim + d;
  const float c = cos_tbl[cs_idx];
  const float s = sin_tbl[cs_idx];

  const float q0 = float(Q[row_base + d]);
  const float q1 = float(Q[row_base + d + a.half_dim]);
  Q[row_base + d] = bfloat(q0 * c - q1 * s);
  Q[row_base + d + a.half_dim] = bfloat(q1 * c + q0 * s);

  const float k0 = float(K[row_base + d]);
  const float k1 = float(K[row_base + d + a.half_dim]);
  K[row_base + d] = bfloat(k0 * c - k1 * s);
  K[row_base + d + a.half_dim] = bfloat(k1 * c + k0 * s);
}

struct VisAttnArgs {
  uint rows;
  uint n_heads;   // 16
  uint head_dim;  // 96 (fixed 3 * 32)
  uint full_attn; // 1 => attend [0, rows), 0 => use seg_bounds[r]
  float sm_scale; // 1 / sqrt(96)
};

// Bidirectional tiled FlashAttention for ViT (head_dim = 96, 16 heads).
// 1 TG (128 threads = 4 simdgroups) handles 1 head and BQ = 4 query rows; BK = 16 KV tile.
// Grid: (n_heads, ceil(rows / 4), 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_vis_attn(
    device const bfloat* Q [[buffer(0)]],
    device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    device const uint2* seg_bounds [[buffer(4)]],
    constant VisAttnArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x;
  const uint row0 = tg.y * 4u;
  if (h >= a.n_heads || row0 >= a.rows) return;

  const uint r = row0 + sg;
  const bool valid = (r < a.rows);
  const uint H = a.n_heads * 96u;
  const uint h_off = h * 96u;

  uint my_start = 0u;
  uint my_end = a.rows;
  if (a.full_attn == 0u && valid) {
    const uint2 sb = seg_bounds[r];
    my_start = sb.x;
    my_end = sb.y;
  }

  // Union of KV range across the 4 query rows in this TG so cooperative K/V loads cover all 4.
  uint k_start = 0u;
  uint k_end = a.rows;
  if (a.full_attn == 0u) {
    k_start = a.rows;
    k_end = 0u;
    for (uint q = 0u; q < 4u; ++q) {
      if (row0 + q < a.rows) {
        const uint2 sb = seg_bounds[row0 + q];
        k_start = min(k_start, sb.x);
        k_end = max(k_end, sb.y);
      }
    }
  }

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
  if (valid) {
    device const bfloat* qp = Q + ulong(r) * H + h_off;
    q0 = float(qp[lane]) * a.sm_scale;
    q1 = float(qp[lane + 32u]) * a.sm_scale;
    q2 = float(qp[lane + 64u]) * a.sm_scale;
  }

  float m = -INFINITY;
  float l = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

  threadgroup bfloat tk[16][96];
  threadgroup bfloat tv[16][96];

  for (uint kb = k_start; kb < k_end; kb += 16u) {
    const uint tile_len = min(16u, k_end - kb);
    const uint total_elems = tile_len * 96u;
    for (uint idx = tid; idx < total_elems; idx += 128u) {
      const uint kk = idx / 96u;
      const uint dd = idx % 96u;
      const ulong off = ulong(kb + kk) * H + h_off + dd;
      tk[kk][dd] = K[off];
      tv[kk][dd] = V[off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid) {
      for (uint kk = 0u; kk < tile_len; ++kk) {
        const uint k_idx = kb + kk;
        if (k_idx < my_start || k_idx >= my_end) continue;
        const float partial =
            q0 * float(tk[kk][lane]) +
            q1 * float(tk[kk][lane + 32u]) +
            q2 * float(tk[kk][lane + 64u]);
        const float score = simd_sum(partial);
        const float m_new = max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : precise::exp(m - m_new);
        const float p = precise::exp(score - m_new);
        l = l * alpha + p;
        a0 = a0 * alpha + p * float(tv[kk][lane]);
        a1 = a1 * alpha + p * float(tv[kk][lane + 32u]);
        a2 = a2 * alpha + p * float(tv[kk][lane + 64u]);
        m = m_new;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (valid) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device bfloat* op = O + ulong(r) * H + h_off;
    op[lane] = bfloat(a0 * inv_l);
    op[lane + 32u] = bfloat(a1 * inv_l);
    op[lane + 64u] = bfloat(a2 * inv_l);
  }
}

struct VisGridArgs {
  uint gh;
  uint gw;
  uint D; // 1536
};

// Video spatial 2x2 average pooling in FP32: [gh * gw, D] -> [(gh/2) * (gw/2), D].
// Grid: (D, (gh/2) * (gw/2), 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_vis_video_pool(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant VisGridArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint oh = a.gh >> 1;
  const uint ow = a.gw >> 1;
  const uint n_out = oh * ow;
  if (gid.x >= a.D || gid.y >= n_out) return;
  const uint ry = gid.y / ow;
  const uint rx = gid.y % ow;
  const ulong r00 = ulong((ry * 2u) * a.gw + (rx * 2u)) * a.D + gid.x;
  const ulong r01 = ulong((ry * 2u) * a.gw + (rx * 2u + 1u)) * a.D + gid.x;
  const ulong r10 = ulong((ry * 2u + 1u) * a.gw + (rx * 2u)) * a.D + gid.x;
  const ulong r11 = ulong((ry * 2u + 1u) * a.gw + (rx * 2u + 1u)) * a.D + gid.x;
  const float avg = 0.25f * (float(src[r00]) + float(src[r01]) + float(src[r10]) + float(src[r11]));
  dst[ulong(gid.y) * a.D + gid.x] = bfloat(avg);
}

// 2x2 channel-major pixel shuffle: [gh * gw, D] -> [(gh/2) * (gw/2), D * 4].
// Matches PyTorch .view(-1, 4, D).permute(0, 2, 1).view(-1, D * 4):
//   out[tok, c * 4 + s] = src[p_s, c], where s in {0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1)}.
// Grid: (D, (gh/2) * (gw/2), 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_vis_pixel_shuffle(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant VisGridArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint oh = a.gh >> 1;
  const uint ow = a.gw >> 1;
  const uint n_out = oh * ow;
  if (gid.x >= a.D || gid.y >= n_out) return;
  const uint ty = gid.y / ow;
  const uint tx = gid.y % ow;
  const uint c = gid.x;
  const bfloat v0 = src[ulong((ty * 2u) * a.gw + (tx * 2u)) * a.D + c];
  const bfloat v1 = src[ulong((ty * 2u) * a.gw + (tx * 2u + 1u)) * a.D + c];
  const bfloat v2 = src[ulong((ty * 2u + 1u) * a.gw + (tx * 2u)) * a.D + c];
  const bfloat v3 = src[ulong((ty * 2u + 1u) * a.gw + (tx * 2u + 1u)) * a.D + c];
  device bfloat* op = dst + ulong(gid.y) * (a.D * 4u) + ulong(c) * 4u;
  op[0] = v0;
  op[1] = v1;
  op[2] = v2;
  op[3] = v3;
}

struct OverrideArgs {
  uint count;
  uint D;
  uint src_row;
  uint dst_row;
};

// Copies `count` rows of D bf16 elements (D multiple of 4) from src[src_row + r] to dst[dst_row + r].
// Grid: (D/4, count, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_embed_override(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant OverrideArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = a.D >> 2;
  if (gid.x >= d4 || gid.y >= a.count) return;
  device const uint2* s2 = reinterpret_cast<device const uint2*>(src + ulong(a.src_row + gid.y) * a.D);
  device uint2* o2 = reinterpret_cast<device uint2*>(dst + ulong(a.dst_row + gid.y) * a.D);
  o2[gid.x] = s2[gid.x];
}
