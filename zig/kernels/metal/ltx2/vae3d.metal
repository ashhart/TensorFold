// LTX-2.5 Video VAE, Spatial Upsampler, and CausalDiffusionVAE kernels; 3D tensors are channels-last [F, H, W, C].
#include <metal_stdlib>
using namespace metal;

inline float ltx2_vae_tg_sum(float v, threadgroup float* part, uint n, uint lane, uint sg) {
  v = simd_sum(v);
  if (lane == 0) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float s = lane < (n + 31) / 32 ? part[lane] : 0.0f;
    s = simd_sum(s);
    if (lane == 0) part[32] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float out = part[32];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out;
}

inline float ltx2_vae_silu(float x) { return x / (1.0f + metal::precise::exp(-x)); }

struct Ltx2VaeNormParams {
  uint spatial;
  uint channels;
};

// Per-channel unnorm on [F, H, W, C] BF16: y = bfloat(x * std[c] + mean[c]).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_unnorm_5d(
    const device bfloat* x [[buffer(0)]], const device float* mean [[buffer(1)]],
    const device float* std_dev [[buffer(2)]], device bfloat* y [[buffer(3)]],
    constant Ltx2VaeNormParams& p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.channels || at.y >= p.spatial) return;
  const ulong idx = ulong(at.y) * p.channels + at.x;
  y[idx] = bfloat(float(x[idx]) * std_dev[at.x] + mean[at.x]);
}

// Per-channel unnorm from F32 latent [F, H, W, C] directly to BF16 VAE input.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_unnorm_5d_f32_to_bf16(
    const device float* x [[buffer(0)]], const device float* mean [[buffer(1)]],
    const device float* std_dev [[buffer(2)]], device bfloat* y [[buffer(3)]],
    constant Ltx2VaeNormParams& p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.channels || at.y >= p.spatial) return;
  const ulong idx = ulong(at.y) * p.channels + at.x;
  y[idx] = bfloat(x[idx] * std_dev[at.x] + mean[at.x]);
}

// Per-channel norm on [F, H, W, C] BF16: y = bfloat((x - mean[c]) / std[c]).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_norm_5d(
    const device bfloat* x [[buffer(0)]], const device float* mean [[buffer(1)]],
    const device float* std_dev [[buffer(2)]], device bfloat* y [[buffer(3)]],
    constant Ltx2VaeNormParams& p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.channels || at.y >= p.spatial) return;
  const ulong idx = ulong(at.y) * p.channels + at.x;
  y[idx] = bfloat((float(x[idx]) - mean[at.x]) / std_dev[at.x]);
}

struct Ltx2PixelNormParams {
  uint rows;
  uint channels;
  float eps;
  uint apply_silu;
};

// Channels-last PixelNorm(eps) across C (1e-8 Video VAE, 1e-6 Audio VAE) with optional SiLU.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_pixel_norm_silu(
    const device bfloat* x [[buffer(0)]], device bfloat* y [[buffer(1)]],
    constant Ltx2PixelNormParams& p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows || p.channels == 0) return;
  threadgroup float part[33];
  const device bfloat* xr = x + ulong(row) * p.channels;
  device bfloat* yr = y + ulong(row) * p.channels;
  float ss = 0.0f;
  for (uint c = tid; c < p.channels; c += n) {
    const float v = float(xr[c]);
    ss = fma(v, v, ss);
  }
  const float inv = metal::precise::rsqrt(ltx2_vae_tg_sum(ss, part, n, lane, sg) / float(p.channels) + p.eps);
  for (uint c = tid; c < p.channels; c += n) {
    float v = float(bfloat(float(xr[c]) * inv));
    if (p.apply_silu != 0) v = ltx2_vae_silu(v);
    yr[c] = bfloat(v);
  }
}

struct Ltx2GroupNormParams {
  uint batch;
  uint spatial;
  uint channels;
  uint groups;
  float eps;
  uint apply_silu;
};

// Channels-last GroupNorm(groups, eps, affine=True) on [batch, spatial, channels] with optional SiLU.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_group_norm_silu(
    const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]], device bfloat* y [[buffer(3)]],
    constant Ltx2GroupNormParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg_sz [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint g = tg.x, b = tg.y, n = tg_sz.x * tg_sz.y;
  if (b >= p.batch || g >= p.groups || p.groups == 0 || p.channels == 0 || (p.channels % p.groups) != 0) return;
  if (p.spatial == 0) return;
  threadgroup float part[33];
  const uint gch = p.channels / p.groups;
  const uint c0 = g * gch;
  const ulong count = ulong(p.spatial) * gch;
  const ulong b_off = ulong(b) * p.spatial * p.channels;
  float s_acc = 0.0f;
  for (ulong k = tid; k < count; k += n) {
    const ulong s = k / gch;
    const uint c = c0 + uint(k - s * gch);
    s_acc += float(x[b_off + s * p.channels + c]);
  }
  const float mean = ltx2_vae_tg_sum(s_acc, part, n, lane, sg) / float(count);
  float v_acc = 0.0f;
  for (ulong k = tid; k < count; k += n) {
    const ulong s = k / gch;
    const uint c = c0 + uint(k - s * gch);
    const float d = float(x[b_off + s * p.channels + c]) - mean;
    v_acc = fma(d, d, v_acc);
  }
  const float inv = metal::precise::rsqrt(ltx2_vae_tg_sum(v_acc, part, n, lane, sg) / float(count) + p.eps);
  for (ulong k = tid; k < count; k += n) {
    const ulong s = k / gch;
    const uint c = c0 + uint(k - s * gch);
    const ulong idx = b_off + s * p.channels + c;
    float v = float(bfloat((float(x[idx]) - mean) * inv * float(w[c]) + float(bias[c])));
    if (p.apply_silu != 0) v = ltx2_vae_silu(v);
    y[idx] = bfloat(v);
  }
}

// Post-addition SiLU for Spatial Upsampler residual blocks: dst = bfloat(SiLU(bfloat(a + b))).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_add_silu(
    const device bfloat* a [[buffer(0)]], const device bfloat* b [[buffer(1)]],
    device bfloat* dst [[buffer(2)]], constant uint& count [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  const float s = float(bfloat(float(a[i]) + float(b[i])));
  dst[i] = bfloat(ltx2_vae_silu(s));
}

// Elementwise BF16 add: dst = bfloat(a + b).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_add_bf16(
    const device bfloat* a [[buffer(0)]], const device bfloat* b [[buffer(1)]],
    device bfloat* dst [[buffer(2)]], constant uint& count [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  dst[i] = bfloat(float(a[i]) + float(b[i]));
}

struct Ltx2Im2Col3dParams {
  uint f_total;
  uint f_start;
  uint f_slice;
  uint h;
  uint w;
  uint c_in;
  uint pad_mode;
};

// Channels-last [F, H, W, C] -> [F_slice*H*W, 27*C]; pad_mode: 0 zero, 1 sym-replicate, 2 causal-replicate (2,0).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_im2col_3d(
    const device bfloat* src [[buffer(0)]], device bfloat* col [[buffer(1)]],
    constant Ltx2Im2Col3dParams& p [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
  const uint col_x = at.x, wo = at.y, fh = at.z;
  const uint col_w = 27 * p.c_in;
  if (p.c_in == 0 || p.h == 0 || p.w == 0 || p.f_total == 0 || p.pad_mode > 2) return;
  if (col_x >= col_w || wo >= p.w || fh >= p.f_slice * p.h) return;
  const uint f_rel = fh / p.h, ho = fh % p.h;
  const uint fo = p.f_start + f_rel;
  if (fo >= p.f_total) return;
  const uint k_idx = col_x / p.c_in;
  const uint c = col_x - k_idx * p.c_in;
  const int dt = int(k_idx / 9);
  const int dh = int((k_idx / 3) % 3);
  const int dw = int(k_idx % 3);
  const int sh = int(ho) + dh - 1;
  const int sw = int(wo) + dw - 1;
  const ulong out_idx = (ulong(fh) * p.w + wo) * col_w + col_x;
  if (sh < 0 || sh >= int(p.h) || sw < 0 || sw >= int(p.w)) {
    col[out_idx] = bfloat(0.0f);
    return;
  }
  int sf = int(fo) + dt - (p.pad_mode == 2 ? 2 : 1);
  if (p.pad_mode == 0) {
    if (sf < 0 || sf >= int(p.f_total)) {
      col[out_idx] = bfloat(0.0f);
      return;
    }
  } else {
    sf = clamp(sf, 0, int(p.f_total) - 1);
  }
  col[out_idx] = src[((ulong(sf) * p.h + uint(sh)) * p.w + uint(sw)) * p.c_in + c];
}

struct Ltx2Im2Col2dParams {
  uint n;
  uint h;
  uint w;
  uint c_in;
};

// Channels-last [N, H, W, C] -> [N*H*W, 9*C] with spatial zero-pad (1, 1) for Spatial Upsampler 2D convs.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_im2col_2d(
    const device bfloat* src [[buffer(0)]], device bfloat* col [[buffer(1)]],
    constant Ltx2Im2Col2dParams& p [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
  const uint col_x = at.x, wo = at.y, nh = at.z;
  const uint col_w = 9 * p.c_in;
  if (p.c_in == 0 || p.h == 0 || p.w == 0 || p.n == 0) return;
  if (col_x >= col_w || wo >= p.w || nh >= p.n * p.h) return;
  const uint ni = nh / p.h, ho = nh % p.h;
  const uint k_idx = col_x / p.c_in;
  const uint c = col_x - k_idx * p.c_in;
  const int sh = int(ho) + int(k_idx / 3) - 1;
  const int sw = int(wo) + int(k_idx % 3) - 1;
  const ulong out_idx = (ulong(nh) * p.w + wo) * col_w + col_x;
  if (sh < 0 || sh >= int(p.h) || sw < 0 || sw >= int(p.w)) {
    col[out_idx] = bfloat(0.0f);
    return;
  }
  col[out_idx] = src[((ulong(ni) * p.h + uint(sh)) * p.w + uint(sw)) * p.c_in + c];
}

struct Ltx2D2s3dParams {
  uint f_in;
  uint h_in;
  uint w_in;
  uint c_out;
  uint p1;
  uint p2;
  uint p3;
  uint drop0;
};

// DepthToSpace 3D: [F, H, W, C_out*p1*p2*p3] (c,p1,p2,p3 order) -> [F*p1-drop0, H*p2, W*p3, C_out].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_d2s_3d(
    const device bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
    constant Ltx2D2s3dParams& p [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
  if (p.p1 == 0 || p.p2 == 0 || p.p3 == 0 || p.c_out == 0 || p.f_in * p.p1 <= p.drop0) return;
  const uint f_out = p.f_in * p.p1 - p.drop0;
  const uint h_out = p.h_in * p.p2;
  const uint w_out = p.w_in * p.p3;
  const uint c = at.x, wo = at.y, fh = at.z;
  if (c >= p.c_out || wo >= w_out || fh >= f_out * h_out) return;
  const uint fo = fh / h_out, ho = fh % h_out;
  const uint ft = fo + p.drop0;
  const uint fi = ft / p.p1, ts = ft % p.p1;
  const uint hi = ho / p.p2, hs = ho % p.p2;
  const uint wi = wo / p.p3, ws = wo % p.p3;
  const uint c_in = p.c_out * p.p1 * p.p2 * p.p3;
  const uint ci = ((c * p.p1 + ts) * p.p2 + hs) * p.p3 + ws;
  dst[(ulong(fh) * w_out + wo) * p.c_out + c] = src[((ulong(fi) * p.h_in + hi) * p.w_in + wi) * c_in + ci];
}

struct Ltx2PixShuffle2dParams {
  uint f;
  uint h_in;
  uint w_in;
  uint c_out;
};

// 2D pixel shuffle: [F, H, W, C_out*4] (c, p_h, p_w order) -> [F, 2H, 2W, C_out].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_pixel_shuffle_2d(
    const device bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
    constant Ltx2PixShuffle2dParams& p [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
  const uint h_out = p.h_in * 2, w_out = p.w_in * 2;
  const uint c = at.x, wo = at.y, fh = at.z;
  if (c >= p.c_out || wo >= w_out || fh >= p.f * h_out || p.h_in == 0 || p.w_in == 0) return;
  const uint fi = fh / h_out, ho = fh % h_out;
  const uint ci = (c * 2 + (ho & 1u)) * 2 + (wo & 1u);
  const ulong src_idx = ((ulong(fi) * p.h_in + (ho >> 1)) * p.w_in + (wo >> 1)) * (p.c_out * 4) + ci;
  dst[(ulong(fh) * w_out + wo) * p.c_out + c] = src[src_idx];
}

struct Ltx2UnpatchParams {
  uint f;
  uint h_in;
  uint w_in;
  uint write_f32;
};

// Unpatchify [F, H, W, 48] (c, r_w=4, q_h=4: width before height) -> RGB8 [F, 4H, 4W, 3] and optional F32 RGB.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_unpatchify_rgb(
    const device bfloat* src [[buffer(0)]], device uchar* rgb8 [[buffer(1)]],
    device float* rgb_f32 [[buffer(2)]], constant Ltx2UnpatchParams& p [[buffer(3)]],
    uint3 at [[thread_position_in_grid]]) {
  const uint h_out = p.h_in * 4, w_out = p.w_in * 4;
  const uint c = at.x, wo = at.y, fh = at.z;
  if (c >= 3 || wo >= w_out || fh >= p.f * h_out || p.h_in == 0 || p.w_in == 0) return;
  const uint fi = fh / h_out, ho = fh % h_out;
  const uint hi = ho >> 2, q = ho & 3u;
  const uint wi = wo >> 2, r = wo & 3u;
  const uint ci = (c * 4 + r) * 4 + q;
  const float val = float(src[((ulong(fi) * p.h_in + hi) * p.w_in + wi) * 48 + ci]);
  const ulong out_idx = (ulong(fh) * w_out + wo) * 3 + c;
  const float scaled = clamp((val + 1.0f) * 0.5f, 0.0f, 1.0f) * 255.0f;
  rgb8[out_idx] = uchar(rint(scaled));
  if (p.write_f32 != 0) rgb_f32[out_idx] = val;
}

struct Ltx2Patch4Params {
  uint f;
  uint h_out;
  uint w_out;
  uint c_in;
};

// 4x4 spatial patchify: [F, 4H, 4W, C_in] -> [F, H, W, 16*C_in] with (c, r_w=4, q_h=4) width-before-height order.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_patchify_4(
    const device bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
    constant Ltx2Patch4Params& p [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
  const uint c_out = p.c_in * 16;
  const uint ci = at.x, wi = at.y, fh = at.z;
  if (ci >= c_out || wi >= p.w_out || fh >= p.f * p.h_out || p.c_in == 0 || p.h_out == 0 || p.w_out == 0) return;
  const uint fi = fh / p.h_out, hi = fh % p.h_out;
  const uint c = ci >> 4, r = (ci >> 2) & 3u, q = ci & 3u;
  const uint ho = hi * 4 + q, wo = wi * 4 + r;
  const ulong src_idx = ((ulong(fi) * (p.h_out * 4) + ho) * (p.w_out * 4) + wo) * p.c_in + c;
  dst[(ulong(fh) * p.w_out + wi) * c_out + ci] = src[src_idx];
}

struct Ltx2SwigluParams {
  uint rows;
  uint dim;
  uint in_stride;
};

// SwiGLU in BF16: out[r, d] = bfloat(silu(gate[r*in_stride+d]) * up[r*in_stride+d]).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_swiglu_bf16(
    const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant Ltx2SwigluParams& p [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.dim || at.y >= p.rows) return;
  const ulong src_i = ulong(at.y) * p.in_stride + at.x;
  out[ulong(at.y) * p.dim + at.x] = bfloat(ltx2_vae_silu(float(gate[src_i])) * float(up[src_i]));
}

struct Ltx2Na3dRopeParams {
  uint f;
  uint h;
  uint w;
  uint heads;
  uint has_qk_norm;
  float eps;
  float q_scale;
};

// 3D Neighborhood Attention QK interleaved RoPE (d_t=16, d_h=24, d_w=24, D=64) + optional QK-norm + Q pre-scale.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void ltx2_na3d_qkv_rope(
    device bfloat* Q [[buffer(0)]], device bfloat* K [[buffer(1)]],
    const device float* inv_freq [[buffer(2)]], const device bfloat* q_norm [[buffer(3)]],
    const device bfloat* k_norm [[buffer(4)]], constant Ltx2Na3dRopeParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint head = tg.x * 4 + sg;
  const uint wi = tg.y, fh = tg.z;
  if (head >= p.heads || wi >= p.w || fh >= p.f * p.h || p.h == 0 || p.w == 0) return;
  const uint fi = fh / p.h, hi = fh % p.h;
  const ulong base = ((ulong(fh) * p.w + wi) * p.heads + head) * 64;
  float q0 = float(Q[base + 2 * lane]), q1 = float(Q[base + 2 * lane + 1]);
  float k0 = float(K[base + 2 * lane]), k1 = float(K[base + 2 * lane + 1]);
  if (p.has_qk_norm != 0) {
    const float q_inv = metal::precise::rsqrt(simd_sum(q0 * q0 + q1 * q1) / 64.0f + p.eps);
    const float k_inv = metal::precise::rsqrt(simd_sum(k0 * k0 + k1 * k1) / 64.0f + p.eps);
    q0 = float(bfloat((q0 * q_inv) * float(q_norm[2 * lane])));
    q1 = float(bfloat((q1 * q_inv) * float(q_norm[2 * lane + 1])));
    k0 = float(bfloat((k0 * k_inv) * float(k_norm[2 * lane])));
    k1 = float(bfloat((k1 * k_inv) * float(k_norm[2 * lane + 1])));
  }
  const float pos = lane < 8 ? float(fi) : (lane < 20 ? float(hi) : float(wi));
  const float ang = pos * inv_freq[lane];
  const float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
  Q[base + 2 * lane] = bfloat((q0 * c - q1 * s) * p.q_scale);
  Q[base + 2 * lane + 1] = bfloat((q0 * s + q1 * c) * p.q_scale);
  K[base + 2 * lane] = bfloat(k0 * c - k1 * s);
  K[base + 2 * lane + 1] = bfloat(k0 * s + k1 * c);
}

struct Ltx2Na3dAttnParams {
  uint f;
  uint h;
  uint w;
  uint heads;
  uint kt;
  uint kh;
  uint kw;
  uint causal_t;
  float scale;
};

// 3D Neighborhood Attention (D=64) with clamped window start = min(max(i - K/2, 0), L - K) in F32 softmax.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void ltx2_na3d_attn(
    const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]], device bfloat* O [[buffer(3)]],
    constant Ltx2Na3dAttnParams& p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint head = tg.x * 4 + sg;
  const uint wi = tg.y, fh = tg.z;
  if (head >= p.heads || wi >= p.w || fh >= p.f * p.h || p.h == 0 || p.w == 0) return;
  if (p.kt == 0 || p.kh == 0 || p.kw == 0) return;
  const uint fi = fh / p.h, hi = fh % p.h;
  const int kt_eff = int(min(p.kt, p.f));
  const int kh_eff = int(min(p.kh, p.h));
  const int kw_eff = int(min(p.kw, p.w));
  const int t0 = min(max(int(fi) - kt_eff / 2, 0), int(p.f) - kt_eff);
  const int h0 = min(max(int(hi) - kh_eff / 2, 0), int(p.h) - kh_eff);
  const int w0 = min(max(int(wi) - kw_eff / 2, 0), int(p.w) - kw_eff);
  const ulong q_off = ((ulong(fh) * p.w + wi) * p.heads + head) * 64;
  const float q0 = float(Q[q_off + 2 * lane]);
  const float q1 = float(Q[q_off + 2 * lane + 1]);
  float m_val = -INFINITY, l_val = 0.0f, a0 = 0.0f, a1 = 0.0f;
  for (int ft = t0; ft < t0 + kt_eff; ft++) {
    if (p.causal_t != 0 && uint(ft) > fi) continue;
    for (int kh_i = h0; kh_i < h0 + kh_eff; kh_i++) {
      for (int kw_i = w0; kw_i < w0 + kw_eff; kw_i++) {
        const ulong kv_off = (((ulong(ft) * p.h + uint(kh_i)) * p.w + uint(kw_i)) * p.heads + head) * 64;
        const float dot = simd_sum(fma(q0, float(K[kv_off + 2 * lane]), q1 * float(K[kv_off + 2 * lane + 1]))) * p.scale;
        const float m_new = max(m_val, dot);
        const float alpha = m_val == -INFINITY ? 0.0f : metal::precise::exp(m_val - m_new);
        const float we = metal::precise::exp(dot - m_new);
        l_val = l_val * alpha + we;
        a0 = fma(we, float(V[kv_off + 2 * lane]), a0 * alpha);
        a1 = fma(we, float(V[kv_off + 2 * lane + 1]), a1 * alpha);
        m_val = m_new;
      }
    }
  }
  const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
  O[q_off + 2 * lane] = bfloat(a0 * inv_l);
  O[q_off + 2 * lane + 1] = bfloat(a1 * inv_l);
}

struct Ltx2VaeRmsModParams {
  uint rows;
  uint width;
  float eps;
};

// Weighted RMSNorm + BF16 AdaLN modulate for DiffVAE stage-5: y = (norm(x) * w) * (1 + s) + sh.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_vae_rms_mod_bf16(
    const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    const device bfloat* mod_scale [[buffer(2)]], const device bfloat* mod_shift [[buffer(3)]],
    const device bfloat* tab_scale [[buffer(4)]], const device bfloat* tab_shift [[buffer(5)]],
    device bfloat* y [[buffer(6)]], constant Ltx2VaeRmsModParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint n [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows || p.width == 0) return;
  threadgroup float part[33];
  const device bfloat* xr = x + ulong(row) * p.width;
  device bfloat* yr = y + ulong(row) * p.width;
  float ss = 0.0f;
  for (uint i = tid; i < p.width; i += n) {
    const float v = float(xr[i]);
    ss = fma(v, v, ss);
  }
  const float inv = metal::precise::rsqrt(ltx2_vae_tg_sum(ss, part, n, lane, sg) / float(p.width) + p.eps);
  for (uint i = tid; i < p.width; i += n) {
    const float nx = float(bfloat((float(xr[i]) * inv) * float(w[i])));
    const float sc = float(bfloat(float(mod_scale[i]) + float(tab_scale[i])));
    const float sh = float(bfloat(float(mod_shift[i]) + float(tab_shift[i])));
    yr[i] = bfloat(nx * (1.0f + sc) + sh);
  }
}
