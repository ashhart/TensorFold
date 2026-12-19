// Ripple's DFlash2 drafter (z-lab's DFlash2DraftModel) and the target's taps: 16-row blocks over 5 tapped layers.
#include <metal_stdlib>
using namespace metal;

#define TF_UNROLL_4 _Pragma("clang loop unroll(full)")

// The target's residual after a tapped layer, every row, into the features: row r's tap `at` of `taps`.
struct rc_tap_args { uint rows, width, taps, at; };

[[kernel]] void rc_tap(const device bfloat* R [[buffer(0)]], constant rc_tap_args& a [[buffer(1)]],
    device bfloat* F [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  F[((size_t)p.y * a.taps + a.at) * a.width + p.x] = R[(size_t)p.y * a.width + p.x];
}

// RicursiveRMSNorm at rms_norm_eps, bf16(w * bf16(x * rsqrt(mean(x^2) + eps))); a.add first takes bf16(R + X).
TF_DF_NORM(rc_df_norm)

// The embedded block into the fp32 residual: R row r = E[ids[r]] (the target's table, unscaled, as z-lab embeds).
[[kernel]] void rc_df_embed(const device uint* ids [[buffer(0)]], const device bfloat* E [[buffer(1)]],
    constant rc_df_norm_args& a [[buffer(2)]], device float* R [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  R[(size_t)p.y * a.width + p.x] = float(E[(size_t)ids[p.y] * a.width + p.x]);
}

TF_DF_NORM16(rc_df_norm)


#define TF_DF_PREP rc_df_prep
#define TF_DF_PREP_ARGS rc_df_prep_args
#define TF_DF_PREP_ROPE_FLAG 1
#define TF_DF_SILU rc_df_silu
#define TF_DF_ACT_ARGS rc_df_act_args
#define TF_DF_TOPK rc_df_topk
#define TF_DF_TOPK_ARGS rc_df_topk_args
#define TF_DF_BEFORE rc_df_before
#define TF_DF_WALK rc_df_walk
#define TF_DF_WALK_ARGS rc_df_walk_args
#define TF_DF_WALK_BF16_ROUND 1

struct rc_df_conv_args { uint rows, width, block, groups, side, taps; };

// z-lab's dynamic causal conv, per tap t in the block: y = bf16(y + bf16(base_t x[r-t])), y = bf16(y + dyn_t x[r-t]).
[[kernel]] void rc_df_conv(const device bfloat* X [[buffer(0)]], const device bfloat* D [[buffer(1)]],
    const device bfloat* base [[buffer(2)]], constant rc_df_conv_args& a [[buffer(3)]], device bfloat* Y [[buffer(4)]],
    uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const uint ch = p.x, r = p.y, g = ch / (a.width / a.groups);
  // a row's dynamic kernel: [side][tap][group]
  const device bfloat* d = D + (size_t)r * 2 * a.taps * a.groups + a.side * a.taps * a.groups;
  const device bfloat* bs = base + (size_t)a.side * a.taps * a.width;
  float y = 0.0f;
  for (uint t = 0; t < a.taps; ++t) {
    if (r % a.block < t) break;
    const float x = float(X[(size_t)(r - t) * a.width + ch]);
    y = float(bfloat(y + float(bfloat(float(bs[(size_t)t * a.width + ch]) * x))));
    y = float(bfloat(fma(float(d[t * a.groups + g]), x, y)));
  }
  Y[(size_t)r * a.width + ch] = bfloat(y);
}

// The first eight are llama's ll_vec_args, which ll_merge_vec reads; then the block's end, window, ring and floor.
struct rc_df_vec_args { uint rows, pos0, heads, groups, blocks, chunk, first; float scale; uint hi, window, ring, floor; };

// A block's attention, a (key head, row, 128-key block) a threadgroup: keys max(p + 1 - window, floor) to hi.
[[kernel]] void rc_df_vec(const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]], constant rc_df_vec_args& a [[buffer(3)]], device float* PM [[buffer(4)]],
    device float* PL [[buffer(5)]], device float* PO [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint kv = tg.x, row = tg.y, z = tg.z;
  const uint G = a.heads / a.groups, head = kv * G + g;
  const size_t slot = ((size_t)head * a.rows + row) * a.blocks + z;
  const uint p = a.pos0 + row;
  const uint lo = max(p + 1 > a.window ? p + 1 - a.window : 0, a.floor);
  const uint block = a.first + z;
  const uint from = max(lo, block * 128), to = min(a.hi, block * 128 + 128);
  if (from >= to) {
    if (lane == 0) { PM[slot] = -INFINITY; PL[slot] = 0.0f; }
    return;
  }
  const size_t ld = (size_t)a.groups * 128;
  const float4 qv = a.scale * float4(*(const device bfloat4*)(Q + ((size_t)row * a.heads + head) * 128 + 4 * lane));
  float4 acc = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  for (uint i0 = from; i0 < to; i0 += 4) {
    float score[4];
    float4 vr[4];
    TF_UNROLL_4
    for (uint u = 0; u < 4; ++u) {
      const bool live = i0 + u < to;
      const size_t at = (size_t)((live ? i0 + u : from) % a.ring) * ld + kv * 128 + 4 * lane;
      vr[u] = float4(*(const device bfloat4*)(V + at));
      const float sc = simd_sum(dot(qv, float4(*(const device bfloat4*)(K + at))));
      score[u] = live ? sc : -INFINITY;
    }
    const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
    const float rescale = fast::exp(top - peak);
    mass *= rescale;
    acc *= rescale;
    TF_UNROLL_4
    for (uint u = 0; u < 4; ++u) {
      const float w = fast::exp(score[u] - peak);
      mass += w;
      acc += w * vr[u];
    }
    top = peak;
  }
  if (lane == 0) { PM[slot] = top; PL[slot] = mass; }
  *(device float4*)(PO + slot * 128 + 4 * lane) = acc;
}
