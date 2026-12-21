// Idol's image encoder (FLUX.2's VAE encoder) in fp32, each picture tensor [rows, columns, channels].

#include <metal_stdlib>
using namespace metal;

#define TF_VAE_UNROLL _Pragma("clang loop unroll(full)")
#define TF_VAE_CONV_STRUCT IvConv
#define TF_VAE_CONV iv_conv
#define TF_VAE_CONV_STRIDE2 1
#define TF_VAE_WA iv_wa
#define TF_VAE_WB iv_wb
#define TF_VAE_WS iv_ws
#define TF_VAE_WINO iv_wino
#define TF_VAE_NORM_STRUCT IvNorm
#define TF_VAE_NORM iv_norm
#define TF_VAE_GROUPS_STRUCT IvGroups
#define TF_VAE_GROUP_THREADS 512
#define TF_VAE_GROUP_PART iv_group_part
#define TF_VAE_GROUP_FINISH iv_group_finish
#define TF_VAE_ATTN_STRUCT IvAttention
#define TF_VAE_ATTN_D 512
#define TF_VAE_ATTN iv_attention

struct IvConvIn {
  uint rows;
  uint cols;
};

// y [pixels, 128] = conv3x3(2 x - 1) + b of the picture x [pixels, 3] in [0, 1], zero padded; w [27, 128] by tap.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void iv_conv_in(
    const device float* x [[buffer(0)]], const device float* w [[buffer(1)]], const device float* b [[buffer(2)]],
    device float* y [[buffer(3)]], constant IvConvIn& p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  if (at.y >= p.rows * p.cols) return;
  const int py = int(at.y / p.cols);
  const int px = int(at.y % p.cols);
  float s = 0.0f;
  TF_VAE_UNROLL
  for (int ky = 0; ky < 3; ky++) {
    TF_VAE_UNROLL
    for (int kx = 0; kx < 3; kx++) {
      const int iy = py + ky - 1;
      const int ix = px + kx - 1;
      if (iy < 0 || ix < 0 || iy >= int(p.rows) || ix >= int(p.cols)) continue;
      const device float* v = x + ulong(uint(iy) * p.cols + uint(ix)) * 3;
      TF_VAE_UNROLL
      for (int c = 0; c < 3; c++) s = fma(v[c] * 2.0f - 1.0f, w[((ky * 3 + kx) * 3 + c) * 128 + at.x], s);
    }
  }
  y[ulong(at.y) * 128 + at.x] = s + b[at.x];
}

struct IvTokens {
  uint rows;
  uint cols;
  uint pad;
};

// Rows [pad + patches, 128]: pad zeros, then each 2 x 2 patch of z = mean + std * noise as (z - m) / s.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void iv_tokens(
    const device float* moments [[buffer(0)]], const device float* noise [[buffer(1)]],
    const device float* m [[buffer(2)]], const device float* s [[buffer(3)]], device float* out [[buffer(4)]],
    constant IvTokens& p [[buffer(5)]], uint2 at [[thread_position_in_grid]]) {
  const uint w2 = p.cols / 2;
  if (at.x >= 128 || at.y >= p.pad + (p.rows / 2) * w2) return;
  const ulong o = ulong(at.y) * 128 + at.x;
  if (at.y < p.pad) {
    out[o] = 0.0f;
    return;
  }
  // moments [rows, cols, 64] as mean | logvar, noise [rows, cols, 32]; a patch's channel c * 4 + dy * 2 + dx
  const uint patch = at.y - p.pad;
  const uint c = at.x / 4;
  const uint py = (patch / w2) * 2 + (at.x % 4) / 2;
  const uint px = (patch % w2) * 2 + at.x % 2;
  const uint pixel = py * p.cols + px;
  // torch.clamp keeps a NaN, where Metal's clamp (fmin, fmax) would drop it
  const float raw = moments[ulong(pixel) * 64 + 32 + c];
  const float logvar = isnan(raw) ? raw : clamp(raw, -30.0f, 20.0f);
  const float z = moments[ulong(pixel) * 64 + c] + precise::exp(0.5f * logvar) * noise[ulong(pixel) * 32 + c];
  out[o] = (z - m[at.x]) / s[at.x];
}
