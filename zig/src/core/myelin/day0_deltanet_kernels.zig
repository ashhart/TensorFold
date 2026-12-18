//! Day-0 Gated DeltaNet Metal kernels: causal depthwise conv1d+SiLU, FP32 delta recurrence, gated RMSNorm.
const std = @import("std");
const mtl = @import("metal");

pub const ConvSiluArgs = extern struct {
    m: u32,
    conv_dim: u32,
    taps: u32,
    has_bias: u32,
};

pub const GdnStepArgs = extern struct {
    m: u32,
    nk: u32,
    nv: u32,
    dk: u32,
    dv: u32,
};

pub const GdnNormGateArgs = extern struct {
    m: u32,
    nv: u32,
    dv: u32,
    eps: f32,
};

pub const DeltaNetKernels = struct {
    lib: mtl.Library,
    conv_silu: mtl.Pipeline,
    gdn_step: mtl.Pipeline,
    norm_gate: mtl.Pipeline,

    pub fn init(device: mtl.Device) !DeltaNetKernels {
        const lib = try mtl.Library.fromSource(device, all_deltanet_source, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const names = [_][:0]const u8{
            "day0_gdn_conv_silu",
            "day0_gdn_step",
            "day0_gdn_norm_gate",
        };
        var pipes: [names.len]mtl.Pipeline = undefined;
        var built: usize = 0;
        errdefer for (pipes[0..built]) |p| p.deinit();
        inline for (names, 0..) |nm, i| {
            pipes[i] = try mtl.Pipeline.init(device, lib, nm, false);
            built += 1;
        }
        return .{
            .lib = lib,
            .conv_silu = pipes[0],
            .gdn_step = pipes[1],
            .norm_gate = pipes[2],
        };
    }

    pub fn deinit(k: *DeltaNetKernels) void {
        inline for (.{ k.conv_silu, k.gdn_step, k.norm_gate }) |p| p.deinit();
        k.lib.deinit();
    }
};

pub const all_deltanet_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct ConvSiluArgs { uint m, conv_dim, taps, has_bias; };
    \\struct GdnStepArgs { uint m, nk, nv, dk, dv; };
    \\struct GdnNormGateArgs { uint m, nv, dv; float eps; };
    \\
    \\kernel void day0_gdn_conv_silu(
    \\    const device bfloat* QKV_IN [[buffer(0)]],
    \\    const device bfloat* CONV_W [[buffer(1)]],
    \\    const device bfloat* CONV_B [[buffer(2)]],
    \\    device bfloat* CONV_STATE [[buffer(3)]],
    \\    device bfloat* QKV_OUT [[buffer(4)]],
    \\    constant ConvSiluArgs& a [[buffer(5)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  const uint c = gid;
    \\  if (c >= a.conv_dim) return;
    \\  const uint taps = min(a.taps, 8u);
    \\  const uint keep = taps - 1u;
    \\  float w[8];
    \\  const size_t wbase = size_t(c) * taps;
    \\  for (uint t = 0; t < taps; ++t) w[t] = float(CONV_W[wbase + t]);
    \\  float hist[7];
    \\  for (uint t = 0; t < keep; ++t) hist[t] = float(CONV_STATE[size_t(t) * a.conv_dim + c]);
    \\  const float bias = a.has_bias ? float(CONV_B[c]) : 0.0f;
    \\  for (uint r = 0; r < a.m; ++r) {
    \\    const float cur = float(QKV_IN[size_t(r) * a.conv_dim + c]);
    \\    float acc = bias;
    \\    for (uint t = 0; t < keep; ++t) acc = fma(w[t], hist[t], acc);
    \\    acc = fma(w[keep], cur, acc);
    \\    for (uint t = 0; t + 1u < keep; ++t) hist[t] = hist[t + 1u];
    \\    if (keep > 0u) hist[keep - 1u] = cur;
    \\    const float rounded = float(bfloat(acc));
    \\    const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-rounded))));
    \\    QKV_OUT[size_t(r) * a.conv_dim + c] = bfloat(rounded * sig);
    \\  }
    \\  for (uint t = 0; t < keep; ++t) CONV_STATE[size_t(t) * a.conv_dim + c] = bfloat(hist[t]);
    \\}
    \\
    \\kernel void day0_gdn_step(
    \\    const device bfloat* QKV_ACT [[buffer(0)]],
    \\    const device bfloat* A_IN [[buffer(1)]],
    \\    const device bfloat* B_IN [[buffer(2)]],
    \\    const device float* A_LOG [[buffer(3)]],
    \\    const device float* DT_BIAS [[buffer(4)]],
    \\    device float* STATE [[buffer(5)]],
    \\    device bfloat* Y_REC [[buffer(6)]],
    \\    constant GdnStepArgs& a [[buffer(7)]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint vh = tgid.x;
    \\  const uint vd = tgid.y;
    \\  if (vh >= a.nv || vd >= a.dv) return;
    \\  const uint kh = vh / (a.nv / a.nk);
    \\  const uint count = a.dk / 32u;
    \\  const uint conv_dim = 2u * a.nk * a.dk + a.nv * a.dv;
    \\  const size_t scol = (size_t(vh) * a.dv + vd) * a.dk + lane * count;
    \\  float state[8];
    \\  for (uint p = 0; p < count; ++p) state[p] = STATE[scol + p];
    \\  const float a_log = A_LOG[vh];
    \\  const float dt_b = DT_BIAS[vh];
    \\  const float q_sc = float(bfloat(1.0f / float(a.dk)));
    \\  const float k_sc = float(bfloat(metal::rsqrt(float(a.dk))));
    \\  for (uint r = 0; r < a.m; ++r) {
    \\    const size_t rbase = size_t(r) * conv_dim;
    \\    const size_t qbase = rbase + size_t(kh) * a.dk + lane * count;
    \\    const size_t kbase = rbase + size_t(a.nk + kh) * a.dk + lane * count;
    \\    float qv[8], kv[8];
    \\    float q_sq = 0.0f, k_sq = 0.0f;
    \\    for (uint p = 0; p < count; ++p) {
    \\      qv[p] = float(QKV_ACT[qbase + p]);
    \\      kv[p] = float(QKV_ACT[kbase + p]);
    \\      q_sq = fma(qv[p], qv[p], q_sq);
    \\      k_sq = fma(kv[p], kv[p], k_sq);
    \\    }
    \\    const float q_inv = metal::rsqrt(simd_sum(q_sq) / float(a.dk) + 1e-6f);
    \\    const float k_inv = metal::rsqrt(simd_sum(k_sq) / float(a.dk) + 1e-6f);
    \\    for (uint p = 0; p < count; ++p) {
    \\      qv[p] = float(bfloat(q_sc * float(bfloat(qv[p] * q_inv))));
    \\      kv[p] = float(bfloat(k_sc * float(bfloat(kv[p] * k_inv))));
    \\    }
    \\    const size_t at = size_t(r) * a.nv + vh;
    \\    const float shifted = float(bfloat(float(A_IN[at]) + dt_b));
    \\    const float sp = float(bfloat(metal::max(shifted, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(shifted)))));
    \\    const float forget = metal::exp(-metal::exp(a_log) * sp);
    \\    const float mix = float(bfloat(1.0f / (1.0f + metal::exp(-float(B_IN[at])))));
    \\    const float val = float(QKV_ACT[rbase + size_t(2u * a.nk * a.dk) + size_t(vh) * a.dv + vd]);
    \\    float remembered = 0.0f;
    \\    for (uint p = 0; p < count; ++p) {
    \\      state[p] *= forget;
    \\      remembered = fma(state[p], kv[p], remembered);
    \\    }
    \\    remembered = simd_sum(remembered);
    \\    const float correction = (val - remembered) * mix;
    \\    float res = 0.0f;
    \\    for (uint p = 0; p < count; ++p) {
    \\      state[p] = fma(kv[p], correction, state[p]);
    \\      res = fma(state[p], qv[p], res);
    \\    }
    \\    res = simd_sum(res);
    \\    if (lane == 0u) Y_REC[at * a.dv + vd] = bfloat(res);
    \\  }
    \\  for (uint p = 0; p < count; ++p) STATE[scol + p] = state[p];
    \\}
    \\
    \\kernel void day0_gdn_norm_gate(
    \\    const device bfloat* Y_REC [[buffer(0)]],
    \\    const device bfloat* Z [[buffer(1)]],
    \\    const device bfloat* NORM_W [[buffer(2)]],
    \\    device bfloat* OUT [[buffer(3)]],
    \\    constant GdnNormGateArgs& a [[buffer(4)]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint vh = tgid.x;
    \\  const uint r = tgid.y;
    \\  if (vh >= a.nv || r >= a.m) return;
    \\  const size_t base = (size_t(r) * a.nv + vh) * a.dv;
    \\  float vals[8];
    \\  float ss = 0.0f;
    \\  uint c = 0;
    \\  for (uint d = lane; d < a.dv; d += 32u, ++c) {
    \\    const float v = float(Y_REC[base + d]);
    \\    if (c < 8u) vals[c] = v;
    \\    ss = fma(v, v, ss);
    \\  }
    \\  const float inv = metal::rsqrt(simd_sum(ss) / float(a.dv) + a.eps);
    \\  c = 0;
    \\  for (uint d = lane; d < a.dv; d += 32u, ++c) {
    \\    const float v = (c < 8u) ? vals[c] : float(Y_REC[base + d]);
    \\    const float normed = float(bfloat(float(NORM_W[d]) * (v * inv)));
    \\    const float z = float(Z[base + d]);
    \\    OUT[base + d] = bfloat((z / (1.0f + metal::exp(-z))) * normed);
    \\  }
    \\}
;
