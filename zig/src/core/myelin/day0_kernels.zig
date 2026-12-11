//! Day-0 Universal Block Graph Metal 4 kernels: Unfused Block Oracle + 0-ULP Autonomous Turbo Fused Megakernels.
const std = @import("std");
const mtl = @import("metal");

pub const NormArgs = extern struct { hidden: u32, rows: u32, eps: f32 };
pub const GemvArgs = extern struct { n: u32, k: u32, has_bias: u32 };
pub const FusedQkvArgs = extern struct {
    q_dim: u32,
    kv_dim: u32,
    k: u32,
    has_q_bias: u32,
    has_k_bias: u32,
    has_v_bias: u32,
};
pub const RopeKvArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    pos: u32,
    max_seq: u32,
    theta: f32,
    rope_factor: f32 = 0,
    low_freq: f32 = 1.0,
    high_freq: f32 = 4.0,
    orig_max_pos: f32 = 8192.0,
};
pub const AttnArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    max_seq: u32,
    scale: f32,
};

pub const Kernels = struct {
    lib: mtl.Library,
    embed: mtl.Pipeline,
    add: mtl.Pipeline,
    rms_norm: mtl.Pipeline,
    fused_add_norm: mtl.Pipeline,
    gemv_bf16: mtl.Pipeline,
    fused_qkv: mtl.Pipeline,
    fused_gate_up_silu: mtl.Pipeline,
    rope_kv: mtl.Pipeline,
    gqa_attn: mtl.Pipeline,
    silu_mul: mtl.Pipeline,

    pub fn init(device: mtl.Device) !Kernels {
        const lib = try mtl.Library.fromSource(device, all_source, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const names = [_][:0]const u8{
            "day0_embed",
            "day0_add",
            "day0_rms_norm",
            "day0_fused_add_norm",
            "day0_gemv_bf16",
            "day0_fused_qkv",
            "day0_fused_gate_up_silu",
            "day0_rope_kv",
            "day0_gqa_attn",
            "day0_silu_mul",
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
            .embed = pipes[0],
            .add = pipes[1],
            .rms_norm = pipes[2],
            .fused_add_norm = pipes[3],
            .gemv_bf16 = pipes[4],
            .fused_qkv = pipes[5],
            .fused_gate_up_silu = pipes[6],
            .rope_kv = pipes[7],
            .gqa_attn = pipes[8],
            .silu_mul = pipes[9],
        };
    }

    pub fn deinit(k: *Kernels) void {
        inline for (.{ k.embed, k.add, k.rms_norm, k.fused_add_norm, k.gemv_bf16, k.fused_qkv, k.fused_gate_up_silu, k.rope_kv, k.gqa_attn, k.silu_mul }) |p| p.deinit();
        k.lib.deinit();
    }
};

pub const add_norm_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct NormArgs { uint hidden, rows; float eps; };
    \\kernel void day0_fused_add_norm(
    \\    const device bfloat* H [[buffer(0)]],
    \\    const device bfloat* R [[buffer(1)]],
    \\    const device bfloat* W [[buffer(2)]],
    \\    device bfloat* HO [[buffer(3)]],
    \\    device bfloat* XO [[buffer(4)]],
    \\    constant NormArgs& a [[buffer(5)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint3 tpg_v [[threads_per_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  threadgroup float red[32];
    \\  float hreg[16];
    \\  const uint tpg = tpg_v.x;
    \\  const uint base = tgid.y * a.hidden;
    \\  float ss = 0.0f;
    \\  uint c = 0;
    \\  for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\    const bfloat h = bfloat(float(H[base + i]) + float(R[base + i]));
    \\    HO[base + i] = h;
    \\    const float hf = float(h);
    \\    if (c < 16) hreg[c] = hf;
    \\    ss = fma(hf, hf, ss);
    \\  }
    \\  ss = simd_sum(ss);
    \\  if (lane == 0) red[sg] = ss;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f;
    \\  for (uint s = 0; s < nsg; ++s) total += red[s];
    \\  const float inv = metal::rsqrt(total / float(a.hidden) + a.eps);
    \\  c = 0;
    \\  for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\    const float hf = (c < 16) ? hreg[c] : float(HO[base + i]);
    \\    XO[base + i] = bfloat(float(W[i]) * (hf * inv));
    \\  }
    \\}
;

pub const silu_mul_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void day0_silu_mul(
    \\    const device bfloat* G [[buffer(0)]],
    \\    const device bfloat* U [[buffer(1)]],
    \\    device bfloat* OUT [[buffer(2)]],
    \\    constant uint& N [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  if (gid >= N) return;
    \\  const float gf = float(G[gid]);
    \\  OUT[gid] = bfloat((gf / (1.0f + metal::exp(-gf))) * float(U[gid]));
    \\}
;

pub const gemv_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct GemvArgs { uint n, k, has_bias; };
    \\struct bf8 { bfloat4 a, b; };
    \\kernel void day0_gemv_bf16(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    const device bfloat* B [[buffer(2)]],
    \\    device bfloat* Y [[buffer(3)]],
    \\    constant GemvArgs& a [[buffer(4)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint row = tgid.x * nsg + sg;
    \\  if (row >= a.n) return;
    \\  const device bfloat* wrow = W + size_t(row) * a.k;
    \\  float acc = 0.0f;
    \\  if ((a.k & 7u) == 0u) {
    \\    for (uint j = lane * 8; j < a.k; j += 256) {
    \\      const bf8 xv = *(const device bf8*)(X + j);
    \\      const bf8 wv = *(const device bf8*)(wrow + j);
    \\      acc += dot(float4(xv.a), float4(wv.a)) + dot(float4(xv.b), float4(wv.b));
    \\    }
    \\  } else {
    \\    const uint k4 = a.k & ~3u;
    \\    for (uint j = lane * 4; j < k4; j += 128)
    \\      acc += dot(float4(*(const device bfloat4*)(X + j)), float4(*(const device bfloat4*)(wrow + j)));
    \\    for (uint j = k4 + lane; j < a.k; j += 32) acc = fma(float(X[j]), float(wrow[j]), acc);
    \\  }
    \\  float sum = simd_sum(acc);
    \\  if (lane == 0) {
    \\    if (a.has_bias) sum += float(B[row]);
    \\    Y[row] = bfloat(sum);
    \\  }
    \\}
;

pub const gate_up_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct GemvArgs { uint n, k, has_bias; };
    \\struct bf8 { bfloat4 a, b; };
    \\kernel void day0_fused_gate_up_silu(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* WG [[buffer(1)]],
    \\    const device bfloat* WU [[buffer(2)]],
    \\    device bfloat* OUT [[buffer(3)]],
    \\    constant GemvArgs& a [[buffer(4)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint row = tgid.x * nsg + sg;
    \\  if (row >= a.n) return;
    \\  const device bfloat* wg = WG + size_t(row) * a.k;
    \\  const device bfloat* wu = WU + size_t(row) * a.k;
    \\  float ag = 0.0f, au = 0.0f;
    \\  if ((a.k & 7u) == 0u) {
    \\    for (uint j = lane * 8; j < a.k; j += 256) {
    \\      const bf8 xv = *(const device bf8*)(X + j);
    \\      const bf8 g8 = *(const device bf8*)(wg + j);
    \\      const bf8 u8 = *(const device bf8*)(wu + j);
    \\      const float4 xa = float4(xv.a), xb = float4(xv.b);
    \\      ag += dot(xa, float4(g8.a)) + dot(xb, float4(g8.b));
    \\      au += dot(xa, float4(u8.a)) + dot(xb, float4(u8.b));
    \\    }
    \\  } else {
    \\    const uint k4 = a.k & ~3u;
    \\    for (uint j = lane * 4; j < k4; j += 128) {
    \\      const float4 xv = float4(*(const device bfloat4*)(X + j));
    \\      ag += dot(xv, float4(*(const device bfloat4*)(wg + j)));
    \\      au += dot(xv, float4(*(const device bfloat4*)(wu + j)));
    \\    }
    \\    for (uint j = k4 + lane; j < a.k; j += 32) {
    \\      const float xv = float(X[j]);
    \\      ag = fma(xv, float(wg[j]), ag);
    \\      au = fma(xv, float(wu[j]), au);
    \\    }
    \\  }
    \\  const float sg_g = float(bfloat(simd_sum(ag)));
    \\  const float sg_u = float(bfloat(simd_sum(au)));
    \\  if (lane == 0) OUT[row] = bfloat((sg_g / (1.0f + metal::exp(-sg_g))) * sg_u);
    \\}
;

// day0_gqa_attn keeps a head in q_sh and one sg_out row a simdgroup: sized for what day0_admit.zig admits
comptime {
    const admit = @import("day0_admit.zig");
    @setEvalBranchQuota(4_000_000);
    std.debug.assert(std.mem.indexOf(u8, all_source, std.fmt.comptimePrint("threadgroup float q_sh[{d}];", .{admit.max_head_dim})) != null);
    std.debug.assert(std.mem.indexOf(u8, all_source, std.fmt.comptimePrint("threadgroup float sg_out[{d} * {d}];", .{ admit.attention_threads / 32, admit.max_head_dim })) != null);
}

pub const all_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct NormArgs { uint hidden, rows; float eps; };
    \\struct GemvArgs { uint n, k, has_bias; };
    \\struct FusedQkvArgs { uint q_dim, kv_dim, k, has_q_bias, has_k_bias, has_v_bias; };
    \\struct RopeKvArgs { uint heads, kv_heads, head_dim, pos, max_seq; float theta, rope_factor, low_freq, high_freq, orig_max_pos; };
    \\struct AttnArgs { uint heads, kv_heads, head_dim, seq_len, max_seq; float scale; };
    \\struct bf8 { bfloat4 a, b; };
    \\
    \\inline float day0_inv_freq(uint d, uint half_d, float theta, float factor, float low_f, float high_f, float orig_max) {
    \\  float inv = metal::pow(theta, -float(d) / float(half_d));
    \\  if (factor > 1.0f) {
    \\    const float wl = 6.2831853071795864769f / inv;
    \\    const float lo_wl = orig_max / low_f;
    \\    const float hi_wl = orig_max / high_f;
    \\    if (wl > lo_wl) {
    \\      inv /= factor;
    \\    } else if (wl > hi_wl) {
    \\      const float sm = (orig_max / wl - low_f) / (high_f - low_f);
    \\      inv = (1.0f - sm) * (inv / factor) + sm * inv;
    \\    }
    \\  }
    \\  return inv;
    \\}
    \\
    \\kernel void day0_embed(
    \\    const device bfloat* E [[buffer(0)]],
    \\    device bfloat* OUT [[buffer(1)]],
    \\    constant uint& token_id [[buffer(2)]],
    \\    constant uint& hidden [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  if (gid < hidden) OUT[gid] = E[size_t(token_id) * hidden + gid];
    \\}
    \\
    \\kernel void day0_add(
    \\    const device bfloat* H [[buffer(0)]],
    \\    const device bfloat* R [[buffer(1)]],
    \\    device bfloat* HO [[buffer(2)]],
    \\    constant uint& hidden [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  if (gid < hidden) HO[gid] = bfloat(float(H[gid]) + float(R[gid]));
    \\}
    \\
    \\kernel void day0_rms_norm(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    device bfloat* XO [[buffer(2)]],
    \\    constant NormArgs& a [[buffer(3)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint3 tpg_v [[threads_per_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  threadgroup float red[32];
    \\  float xreg[16];
    \\  const uint tpg = tpg_v.x;
    \\  const uint base = tgid.y * a.hidden;
    \\  float ss = 0.0f;
    \\  uint c = 0;
    \\  for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\    const float v = float(X[base + i]);
    \\    if (c < 16) xreg[c] = v;
    \\    ss = fma(v, v, ss);
    \\  }
    \\  ss = simd_sum(ss);
    \\  if (lane == 0) red[sg] = ss;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f;
    \\  for (uint s = 0; s < nsg; ++s) total += red[s];
    \\  const float inv = metal::rsqrt(total / float(a.hidden) + a.eps);
    \\  c = 0;
    \\  for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\    const float v = (c < 16) ? xreg[c] : float(X[base + i]);
    \\    XO[base + i] = bfloat(float(W[i]) * (v * inv));
    \\  }
    \\}
    \\
    \\kernel void day0_fused_add_norm(
    \\    const device bfloat* H [[buffer(0)]],
    \\    const device bfloat* R [[buffer(1)]],
    \\    const device bfloat* W [[buffer(2)]],
    \\    device bfloat* HO [[buffer(3)]],
    \\    device bfloat* XO [[buffer(4)]],
    \\    constant NormArgs& a [[buffer(5)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint3 tpg_v [[threads_per_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  threadgroup float red[32];
    \\  float hreg[16];
    \\  const uint tpg = tpg_v.x;
    \\  const uint base = tgid.y * a.hidden;
    \\  float ss = 0.0f;
    \\  uint c = 0;
    \\  for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\    const bfloat h = bfloat(float(H[base + i]) + float(R[base + i]));
    \\    HO[base + i] = h;
    \\    const float hf = float(h);
    \\    if (c < 16) hreg[c] = hf;
    \\    ss = fma(hf, hf, ss);
    \\  }
    \\  ss = simd_sum(ss);
    \\  if (lane == 0) red[sg] = ss;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f;
    \\  for (uint s = 0; s < nsg; ++s) total += red[s];
    \\  const float inv = metal::rsqrt(total / float(a.hidden) + a.eps);
    \\  c = 0;
    \\  for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\    const float hf = (c < 16) ? hreg[c] : float(HO[base + i]);
    \\    XO[base + i] = bfloat(float(W[i]) * (hf * inv));
    \\  }
    \\}
    \\
    \\kernel void day0_gemv_bf16(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    const device bfloat* B [[buffer(2)]],
    \\    device bfloat* Y [[buffer(3)]],
    \\    constant GemvArgs& a [[buffer(4)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint row = tgid.x * nsg + sg;
    \\  if (row >= a.n) return;
    \\  const device bfloat* wrow = W + size_t(row) * a.k;
    \\  float acc = 0.0f;
    \\  if ((a.k & 7u) == 0u) {
    \\    for (uint j = lane * 8; j < a.k; j += 256) {
    \\      const bf8 xv = *(const device bf8*)(X + j);
    \\      const bf8 wv = *(const device bf8*)(wrow + j);
    \\      acc += dot(float4(xv.a), float4(wv.a)) + dot(float4(xv.b), float4(wv.b));
    \\    }
    \\  } else {
    \\    const uint k4 = a.k & ~3u;
    \\    for (uint j = lane * 4; j < k4; j += 128)
    \\      acc += dot(float4(*(const device bfloat4*)(X + j)), float4(*(const device bfloat4*)(wrow + j)));
    \\    for (uint j = k4 + lane; j < a.k; j += 32) acc = fma(float(X[j]), float(wrow[j]), acc);
    \\  }
    \\  float sum = simd_sum(acc);
    \\  if (lane == 0) {
    \\    if (a.has_bias) sum += float(B[row]);
    \\    Y[row] = bfloat(sum);
    \\  }
    \\}
    \\
    \\kernel void day0_fused_qkv(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* WQ [[buffer(1)]],
    \\    const device bfloat* WK [[buffer(2)]],
    \\    const device bfloat* WV [[buffer(3)]],
    \\    const device bfloat* BQ [[buffer(4)]],
    \\    const device bfloat* BK [[buffer(5)]],
    \\    const device bfloat* BV [[buffer(6)]],
    \\    device bfloat* Q [[buffer(7)]],
    \\    device bfloat* K [[buffer(8)]],
    \\    device bfloat* V [[buffer(9)]],
    \\    constant FusedQkvArgs& a [[buffer(10)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint g_row = tgid.x * nsg + sg;
    \\  const uint total = a.q_dim + 2u * a.kv_dim;
    \\  if (g_row >= total) return;
    \\  const device bfloat* wrow;
    \\  const device bfloat* bias;
    \\  device bfloat* dst;
    \\  uint row, has_b;
    \\  if (g_row < a.q_dim) {
    \\    row = g_row; wrow = WQ + size_t(row) * a.k; bias = BQ; dst = Q; has_b = a.has_q_bias;
    \\  } else if (g_row < a.q_dim + a.kv_dim) {
    \\    row = g_row - a.q_dim; wrow = WK + size_t(row) * a.k; bias = BK; dst = K; has_b = a.has_k_bias;
    \\  } else {
    \\    row = g_row - a.q_dim - a.kv_dim; wrow = WV + size_t(row) * a.k; bias = BV; dst = V; has_b = a.has_v_bias;
    \\  }
    \\  float acc = 0.0f;
    \\  if ((a.k & 7u) == 0u) {
    \\    for (uint j = lane * 8; j < a.k; j += 256) {
    \\      const bf8 xv = *(const device bf8*)(X + j);
    \\      const bf8 wv = *(const device bf8*)(wrow + j);
    \\      acc += dot(float4(xv.a), float4(wv.a)) + dot(float4(xv.b), float4(wv.b));
    \\    }
    \\  } else {
    \\    const uint k4 = a.k & ~3u;
    \\    for (uint j = lane * 4; j < k4; j += 128)
    \\      acc += dot(float4(*(const device bfloat4*)(X + j)), float4(*(const device bfloat4*)(wrow + j)));
    \\    for (uint j = k4 + lane; j < a.k; j += 32) acc = fma(float(X[j]), float(wrow[j]), acc);
    \\  }
    \\  float sum = simd_sum(acc);
    \\  if (lane == 0) {
    \\    if (has_b) sum += float(bias[row]);
    \\    dst[row] = bfloat(sum);
    \\  }
    \\}
    \\
    \\kernel void day0_fused_gate_up_silu(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* WG [[buffer(1)]],
    \\    const device bfloat* WU [[buffer(2)]],
    \\    device bfloat* OUT [[buffer(3)]],
    \\    constant GemvArgs& a [[buffer(4)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint row = tgid.x * nsg + sg;
    \\  if (row >= a.n) return;
    \\  const device bfloat* wg = WG + size_t(row) * a.k;
    \\  const device bfloat* wu = WU + size_t(row) * a.k;
    \\  float ag = 0.0f, au = 0.0f;
    \\  if ((a.k & 7u) == 0u) {
    \\    for (uint j = lane * 8; j < a.k; j += 256) {
    \\      const bf8 xv = *(const device bf8*)(X + j);
    \\      const bf8 g8 = *(const device bf8*)(wg + j);
    \\      const bf8 u8 = *(const device bf8*)(wu + j);
    \\      const float4 xa = float4(xv.a), xb = float4(xv.b);
    \\      ag += dot(xa, float4(g8.a)) + dot(xb, float4(g8.b));
    \\      au += dot(xa, float4(u8.a)) + dot(xb, float4(u8.b));
    \\    }
    \\  } else {
    \\    const uint k4 = a.k & ~3u;
    \\    for (uint j = lane * 4; j < k4; j += 128) {
    \\      const float4 xv = float4(*(const device bfloat4*)(X + j));
    \\      ag += dot(xv, float4(*(const device bfloat4*)(wg + j)));
    \\      au += dot(xv, float4(*(const device bfloat4*)(wu + j)));
    \\    }
    \\    for (uint j = k4 + lane; j < a.k; j += 32) {
    \\      const float xv = float(X[j]);
    \\      ag = fma(xv, float(wg[j]), ag);
    \\      au = fma(xv, float(wu[j]), au);
    \\    }
    \\  }
    \\  const float sg_g = float(bfloat(simd_sum(ag)));
    \\  const float sg_u = float(bfloat(simd_sum(au)));
    \\  if (lane == 0) OUT[row] = bfloat((sg_g / (1.0f + metal::exp(-sg_g))) * sg_u);
    \\}
    \\
    \\kernel void day0_silu_mul(
    \\    const device bfloat* G [[buffer(0)]],
    \\    const device bfloat* U [[buffer(1)]],
    \\    device bfloat* OUT [[buffer(2)]],
    \\    constant uint& N [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  if (gid >= N) return;
    \\  const float gf = float(G[gid]);
    \\  OUT[gid] = bfloat((gf / (1.0f + metal::exp(-gf))) * float(U[gid]));
    \\}
    \\
    \\kernel void day0_rope_kv(
    \\    device bfloat* Q [[buffer(0)]],
    \\    const device bfloat* K [[buffer(1)]],
    \\    const device bfloat* V [[buffer(2)]],
    \\    device bfloat* K_CACHE [[buffer(3)]],
    \\    device bfloat* V_CACHE [[buffer(4)]],
    \\    constant RopeKvArgs& a [[buffer(5)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\  const uint half_d = a.head_dim / 2;
    \\  const uint d = gid.x, h = gid.y;
    \\  if (d >= half_d || h >= a.heads + a.kv_heads) return;
    \\  const float angle = float(a.pos) * day0_inv_freq(d, half_d, a.theta, a.rope_factor, a.low_freq, a.high_freq, a.orig_max_pos);
    \\  const float c = metal::cos(angle), s = metal::sin(angle);
    \\  if (h < a.heads) {
    \\    const uint base = h * a.head_dim;
    \\    const float q0 = float(Q[base + d]), q1 = float(Q[base + d + half_d]);
    \\    Q[base + d] = bfloat(q0 * c - q1 * s);
    \\    Q[base + d + half_d] = bfloat(q1 * c + q0 * s);
    \\  } else {
    \\    const uint kh = h - a.heads;
    \\    const uint kbase = kh * a.head_dim;
    \\    const size_t dst = (size_t(kh) * a.max_seq + a.pos) * a.head_dim;
    \\    const float k0 = float(K[kbase + d]), k1 = float(K[kbase + d + half_d]);
    \\    K_CACHE[dst + d] = bfloat(k0 * c - k1 * s);
    \\    K_CACHE[dst + d + half_d] = bfloat(k1 * c + k0 * s);
    \\    V_CACHE[dst + d] = V[kbase + d];
    \\    V_CACHE[dst + d + half_d] = V[kbase + d + half_d];
    \\  }
    \\}
    \\
    \\kernel void day0_gqa_attn(
    \\    const device bfloat* Q [[buffer(0)]],
    \\    const device bfloat* K_CACHE [[buffer(1)]],
    \\    const device bfloat* V_CACHE [[buffer(2)]],
    \\    device bfloat* OUT [[buffer(3)]],
    \\    constant AttnArgs& a [[buffer(4)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint3 tpg_v [[threads_per_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint tpg = tpg_v.x;
    \\  const uint qh = tgid.x;
    \\  if (qh >= a.heads) return;
    \\  const uint kh = qh / (a.heads / a.kv_heads);
    \\  const uint D = a.head_dim;
    \\  const device bfloat* q = Q + qh * D;
    \\  const device bfloat* kc = K_CACHE + size_t(kh) * a.max_seq * D;
    \\  const device bfloat* vc = V_CACHE + size_t(kh) * a.max_seq * D;
    \\  threadgroup float smem[32];
    \\  threadgroup float q_sh[256];
    \\  for (uint d = tid; d < D; d += tpg) q_sh[d] = float(q[d]);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float m_loc = -INFINITY;
    \\  for (uint t = tid; t < a.seq_len; t += tpg) {
    \\    const device bfloat* kt = kc + size_t(t) * D;
    \\    float dotp = 0.0f;
    \\    for (uint d = 0; d < D; ++d) dotp = fma(q_sh[d], float(kt[d]), dotp);
    \\    m_loc = max(m_loc, dotp * a.scale);
    \\  }
    \\  m_loc = simd_max(m_loc);
    \\  if (lane == 0) smem[sg] = m_loc;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float m_all = smem[0];
    \\  for (uint s = 1; s < nsg; ++s) m_all = max(m_all, smem[s]);
    \\  threadgroup float sg_out[4 * 256];
    \\  for (uint d = lane; d < D; d += 32) sg_out[sg * 256 + d] = 0.0f;
    \\  float l_loc = 0.0f;
    \\  for (uint t = sg; t < a.seq_len; t += nsg) {
    \\    const device bfloat* kt = kc + size_t(t) * D;
    \\    float dotp = 0.0f;
    \\    for (uint d = lane; d < D; d += 32) dotp = fma(q_sh[d], float(kt[d]), dotp);
    \\    const float w = metal::exp(simd_sum(dotp) * a.scale - m_all);
    \\    if (lane == 0) l_loc += w;
    \\    const device bfloat* vt = vc + size_t(t) * D;
    \\    for (uint d = lane; d < D; d += 32) sg_out[sg * 256 + d] = fma(w, float(vt[d]), sg_out[sg * 256 + d]);
    \\  }
    \\  if (lane == 0) smem[sg] = l_loc;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float l_all = 0.0f;
    \\  for (uint s = 0; s < nsg; ++s) l_all += smem[s];
    \\  const float inv_l = l_all > 0.0f ? (1.0f / l_all) : 0.0f;
    \\  for (uint d = tid; d < D; d += tpg) {
    \\    float acc = 0.0f;
    \\    for (uint s = 0; s < nsg; ++s) acc += sg_out[s * 256 + d];
    \\    OUT[qh * D + d] = bfloat(acc * inv_l);
    \\  }
    \\}
;
