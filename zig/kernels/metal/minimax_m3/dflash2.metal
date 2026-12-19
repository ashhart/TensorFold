// incoai's DFlash2 drafter for MiniMax-M3.1-Flash at SGLang's rounding points (models/dflash.py).
#include <metal_stdlib>
using namespace metal;

// Qwen3's RMSNorm: bf16(w * bf16(x * rsqrt(mean(x^2) + eps))). With a.add the residual first takes bf16(R + X).
TF_DF_NORM(df_norm)
TF_DF_NORM16(df_norm)

#define TF_DF_PREP df_prep
#define TF_DF_PREP_ARGS df_prep_args
#define TF_DF_SILU df_silu
#define TF_DF_ACT_ARGS df_act_args
#define TF_DF_TOPK df_topk
#define TF_DF_TOPK_ARGS df_topk_args
#define TF_DF_BEFORE df_before
#define TF_DF_WALK df_walk
#define TF_DF_WALK_ARGS df_walk_args

struct df_conv_args { uint rows, width, block, groups, side; };

// The grouped two-tap block convolution: Y = bf16(bf16(c_0 x[r]) + bf16(c_1 x[r - 1])), c_t = base + delta by group.
[[kernel]] void df_conv(const device bfloat* X [[buffer(0)]], const device bfloat* D [[buffer(1)]],
    const device bfloat* base [[buffer(2)]], constant df_conv_args& a [[buffer(3)]], device bfloat* Y [[buffer(4)]],
    uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const uint ch = p.x, r = p.y, g = ch / (a.width / a.groups);
  const device bfloat* d = D + (size_t)r * 4 * a.groups + a.side * 2 * a.groups;
  const float c0 = float(bfloat(float(base[(a.side * 2) * a.width + ch]) + float(d[g])));
  const float c1 = float(bfloat(float(base[(a.side * 2 + 1) * a.width + ch]) + float(d[a.groups + g])));
  float y = float(bfloat(c0 * float(X[(size_t)r * a.width + ch])));
  if (r % a.block >= 1) y = float(bfloat(y + float(bfloat(c1 * float(X[(size_t)(r - 1) * a.width + ch])))));
  Y[(size_t)r * a.width + ch] = bfloat(y);
}
