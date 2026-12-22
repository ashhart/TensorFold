// MOSS-Image's image decoder (FLUX.2's VAE decoder) in fp32, each picture tensor [rows, columns, channels].

#include <metal_stdlib>
using namespace metal;

#define TF_VAE_CONV_STRUCT MdConv
#define TF_VAE_CONV md_conv
#define TF_VAE_WINO_UP 1
#define TF_VAE_WA md_wa
#define TF_VAE_WB md_wb
#define TF_VAE_WS md_ws
#define TF_VAE_WINO_BODY md_wino_body
#define TF_VAE_WINO md_wino
#define TF_VAE_WINO_32 md_wino_32
#define TF_VAE_NORM_STRUCT MdNorm
#define TF_VAE_NORM md_norm
#define TF_VAE_GROUPS_STRUCT MdGroups
#define TF_VAE_GROUP_THREADS 384
#define TF_VAE_GROUP_PART md_group_part
#define TF_VAE_GROUP_FINISH md_group_finish
#define TF_VAE_ATTN_STRUCT MdAttention
#define TF_VAE_ATTN_D 384
#define TF_VAE_ATTN md_attention

// The latents [h * w, 128] with the batch norm undone (x * s + m), each 2 x 2 patch unpacked: z [2h, 2w, 32].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void md_unpack(
    const device float* x [[buffer(0)]], const device float* s [[buffer(1)]], const device float* m [[buffer(2)]],
    device float* z [[buffer(3)]], constant uint2& hw [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  const uint w2 = hw.y * 2;
  if (at.y >= hw.x * 2 * w2) return;
  const uint c = at.x;
  const uint py = at.y / w2;
  const uint px = at.y % w2;
  const uint k = c * 4 + (py % 2) * 2 + px % 2;
  const float v = x[ulong((py / 2) * hw.y + px / 2) * 128 + k] * s[k];
  z[ulong(at.y) * 32 + c] = v + m[k];
}

// rgb = the 8-bit values of y: clamped to [-1, 1], * 0.5 + 0.5 clamped to [0, 1], * 255, rounded to even.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void md_pixels(
    const device float* y [[buffer(0)]], device uchar* rgb [[buffer(1)]], constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  float v = clamp(y[i], -1.0f, 1.0f);
  v = clamp(v * 0.5f + 0.5f, 0.0f, 1.0f);
  rgb[i] = uchar(metal::rint(v * 255.0f));
}
