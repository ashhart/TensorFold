// One megakernel source: eight function constants pick each pipeline's modes, so none is tested at run time.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant uint fc_quant [[function_constant(0)]];
constant uint fc_norm [[function_constant(1)]];
constant uint fc_act [[function_constant(2)]];
constant uint fc_mixer [[function_constant(3)]];
constant uint fc_moe [[function_constant(4)]];
constant uint fc_residual [[function_constant(5)]];
constant uint fc_group [[function_constant(6)]];
constant uint fc_rows [[function_constant(7)]];

constant bool FM_AFFINE = fc_quant != 16u;
constant bool FM_RMS = fc_norm == 1u;
constant bool FM_GLU = fc_act == 1u;
constant bool FM_AFFINE_GLU = fc_quant != 16u && fc_act == 1u;
constant bool FM_SHIFT = fc_mixer == 1u;
constant bool FM_ROUTED = fc_moe != 0u;
constant bool FM_MIXTURE = fc_moe == 2u;
constant bool FM_RESIDUAL = fc_residual == 1u;

struct FmArgs {
  uint k;
  uint n;
  uint rows;
  uint slots;
  float eps;
};

struct FmRoute {
  uint expert;
  uint source;
  float weight;
};

inline bool fm_nan(float v) { return (as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u; }

// A bf16 rounding point past the sums: ties to even, subnormals on bf16's own grid, any NaN to 0x7fc0.
inline float fm_round(float v) {
  const uint u = as_type<uint>(v);
  if (fm_nan(v)) return as_type<float>(0x7FC00000u);
  return as_type<float>((u + 0x7FFFu + ((u >> 16u) & 1u)) & 0xFFFF0000u);
}

// The 32 lanes' sums in one fixed pairwise tree, neighbours first; simd_sum leaves its order to the device.
template <typename T> inline T fm_tree(T v) {
  #pragma clang loop unroll(full)
  for (ushort hop = 1u; hop < 32u; hop <<= 1u) v += simd_shuffle_xor(v, hop);
  return v;
}

// 1 / sqrt(mean(x^2) + eps) of one input row; lane l owns elements 16l to 16l + 15 of every 512.
inline float fm_inverse_rms(const device bfloat* x, constant FmArgs& a, uint lane) {
  float sum = 0.0f;
  for (uint k = lane * 16u; k < a.k; k += 512u) {
    for (uint i = 0u; i < 16u; ++i) {
      const float v = float(x[k + i]);
      sum = fma(v, v, sum);
    }
  }
  return precise::divide(1.0f, precise::sqrt(precise::divide(fm_tree(sum), float(a.k)) + a.eps));
}

// The norm's two bf16 products, rounded where the unfused graph stores them.
inline float fm_scaled(bfloat x, float inverse, bfloat gain) {
  return float(bfloat(float(gain) * float(bfloat(float(x) * inverse))));
}

// Entry `at` of four neighbouring weight rows, `stride` entries apart.
inline uint4 fm_words(const device uint* w, ulong at, uint stride) {
  return uint4(w[at], w[at + stride], w[at + 2u * stride], w[at + 3u * stride]);
}
inline float4 fm_metas(const device bfloat* m, ulong at, uint stride) {
  return float4(float(m[at]), float(m[at + stride]), float(m[at + 2u * stride]), float(m[at + 3u * stride]));
}

// Weight j of each word: an affine code dequantized in one fma, or a bf16 half.
inline float4 fm_weights(uint4 w, uint j, float4 scale, float4 bias) {
  if (!FM_AFFINE) return as_type<float4>((j == 0u ? w << 16u : w) & 0xFFFF0000u);
  return fma(float4((w >> (j * fc_quant)) & ((1u << fc_quant) - 1u)), scale, bias);
}

inline float fm_exp2_neg(uint n) { return as_type<float>((127u - n) << 23u); }

// g / (1 + e^-g) through e^-|g| = 2^-n e^r: once rounded to bf16 it is the exact SiLU's rounding for every bf16 g.
inline float fm_silu(float g) {
  const float m = min(fabs(g), 128.0f);
  const uint n = uint(fma(m, 1.44269504f, 0.5f));
  const float r = fma(float(n), 0.693147182f, -m);
  float p = 1.0f / 720.0f;
  p = fma(p, r, 1.0f / 120.0f);
  p = fma(p, r, 1.0f / 24.0f);
  p = fma(p, r, 1.0f / 6.0f);
  p = fma(p, r, 0.5f);
  p = fma(p, r, 1.0f);
  p = fma(p, r, 1.0f);
  const float d = 1.0f + p * fm_exp2_neg(min(n, 126u));
  if (g >= 0.0f) return precise::divide(g, d);
  return -(precise::divide(m * p, d) * fm_exp2_neg(n / 2u) * fm_exp2_neg(n - n / 2u));
}

// bf16(bf16(silu(gate)) * up). NaN comes out exactly when it goes in: zero against an infinity is a signed zero.
inline float fm_swiglu(float gate_sum, float up_sum) {
  const float g = fm_round(gate_sum), u = fm_round(up_sum);
  if (fm_nan(g) || fm_nan(u)) return as_type<float>(0x7FC00000u);
  const float s = fm_round(fm_silu(g));
  if (s == 0.0f || u == 0.0f) return as_type<float>((as_type<uint>(s) ^ as_type<uint>(u)) & 0x80000000u);
  return fm_round(s * u);
}

// One 32-lane SIMD-group a threadgroup: four output columns of fc_rows rows, from raw input to stored output.
[[kernel]] void tf_fluid_mega(
    const device bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant FmArgs& a [[buffer(2)]],
    const device uint* gate_w [[buffer(3)]],
    const device bfloat* gate_s [[buffer(4), function_constant(FM_AFFINE)]],
    const device bfloat* gate_b [[buffer(5), function_constant(FM_AFFINE)]],
    const device uint* up_w [[buffer(6), function_constant(FM_GLU)]],
    const device bfloat* up_s [[buffer(7), function_constant(FM_AFFINE_GLU)]],
    const device bfloat* up_b [[buffer(8), function_constant(FM_AFFINE_GLU)]],
    const device bfloat* gain [[buffer(9), function_constant(FM_RMS)]],
    const device bfloat* residual [[buffer(10), function_constant(FM_RESIDUAL)]],
    const device FmRoute* routes [[buffer(11), function_constant(FM_ROUTED)]],
    const device bfloat* taps [[buffer(12), function_constant(FM_SHIFT)]],
    const device uint* previous [[buffer(13), function_constant(FM_SHIFT)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint col = tile.x * 4u, row = tile.y * fc_rows, per = 32u / fc_quant, words = a.k / per;
  const uint slots = FM_MIXTURE ? a.slots : 1u;
  float4 out[4];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 4u; ++r) out[r] = float4(0.0f);

  for (uint slot = 0u; slot < slots; ++slot) {
    uint expert = 0u, routed = 0u;
    float weight = 1.0f;
    if (FM_ROUTED) {
      const FmRoute route = routes[ulong(row) * slots + slot];
      expert = route.expert;
      routed = route.source;
      weight = route.weight;
    }
    const device bfloat* now[4];
    const device bfloat* past[4];
    float now_inverse[4], past_inverse[4];
    float4 gate[4], up[4];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
      if (r >= fc_rows) continue;
      const uint source = FM_ROUTED ? routed : min(row + r, a.rows - 1u);
      gate[r] = up[r] = float4(0.0f);
      now[r] = x + ulong(source) * a.k;
      if (FM_RMS) now_inverse[r] = fm_inverse_rms(now[r], a, lane);
      if (FM_SHIFT) past[r] = x + ulong(previous[source]) * a.k;
      if (FM_SHIFT && FM_RMS) past_inverse[r] = fm_inverse_rms(past[r], a, lane);
    }

    const ulong first = ulong(expert) * a.n + col;
    for (uint k = lane * 16u; k < a.k; k += 512u) {
      float4 gs = float4(0.0f), gb = gs, us = gs, ub = gs;
      if (FM_AFFINE) {
        const uint groups = a.k / fc_group;
        const ulong at = first * groups + k / fc_group;
        gs = fm_metas(gate_s, at, groups);
        gb = fm_metas(gate_b, at, groups);
        if (FM_GLU) us = fm_metas(up_s, at, groups);
        if (FM_GLU) ub = fm_metas(up_b, at, groups);
      }
      for (uint i = 0u; i < 16u; i += per) {
        const ulong at = first * words + (k + i) / per;
        const uint4 gate_words = fm_words(gate_w, at, words);
        const uint4 up_words = FM_GLU ? fm_words(up_w, at, words) : uint4(0u);
        for (uint j = 0u; j < per; ++j) {
          const uint e = k + i + j;
          const float4 wg = fm_weights(gate_words, j, gs, gb);
          const float4 wu = fm_weights(up_words, j, us, ub);
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 4u; ++r) {
            if (r >= fc_rows) continue;
            float v = FM_RMS ? fm_scaled(now[r][e], now_inverse[r], gain[e]) : float(now[r][e]);
            if (FM_SHIFT) {
              const float p = FM_RMS ? fm_scaled(past[r][e], past_inverse[r], gain[e]) : float(past[r][e]);
              v = float(bfloat(fma(float(taps[e]), v, float(taps[a.k + e]) * p)));
            }
            gate[r] = fma(wg, float4(v), gate[r]);
            if (FM_GLU) up[r] = fma(wu, float4(v), up[r]);
          }
        }
      }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
      if (r >= fc_rows) continue;
      gate[r] = fm_tree(gate[r]);
      if (FM_GLU) up[r] = fm_tree(up[r]);
      #pragma clang loop unroll(full)
      for (uint c = 0u; c < 4u; ++c) {
        const float v = FM_GLU ? fm_swiglu(gate[r][c], up[r][c]) : fm_round(gate[r][c]);
        out[r][c] = FM_MIXTURE ? fma(weight, v, out[r][c]) : v;
      }
    }
  }

  if (lane != 0u) return;
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 4u; ++r) {
    if (r >= fc_rows || row + r >= a.rows) continue;
    const ulong at = ulong(row + r) * a.n + col;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
      float v = FM_MIXTURE ? fm_round(out[r][c]) : out[r][c];
      if (FM_RESIDUAL) v = fm_round(float(residual[at + c]) + v);
      y[at + c] = as_type<bfloat>(ushort(as_type<uint>(v) >> 16u));
    }
  }
}
