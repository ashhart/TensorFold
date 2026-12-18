//! Day-0 Metal 4 kernels: Open Kernels, Extended Norms, Online-Softmax GQA, Table RoPE, GPU Argmax.
const std = @import("std");
const mtl = @import("metal");
const attn_src = @import("day0_kernels_attn.zig");

pub const NormArgs = extern struct { hidden: u32, rows: u32, eps: f32 };
pub const NormExtArgs = extern struct { hidden: u32, rows: u32, eps: f32, flags: u32, res_scale: f32 };
pub const AddScaledArgs = extern struct { total: u32, res_scale: f32 };
pub const ScaleArgs = extern struct { total: u32, scale: f32 };
pub const ActMulArgs = extern struct { n: u32, act: u32 };
pub const GemvArgs = extern struct { n: u32, k: u32, has_bias: u32 };
pub const FusedQkvArgs = extern struct {
    q_dim: u32,
    kv_dim: u32,
    k: u32,
    has_q_bias: u32,
    has_k_bias: u32,
    has_v_bias: u32,
};
pub const RopeTblArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    pos: u32,
    max_seq: u32,
    mscale: f32,
    no_rope: u32,
};
pub const AttnArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    max_seq: u32,
    scale: f32,
    window: u32,
    softcap: f32,
};
pub const SplitGateArgs = extern struct { heads: u32, head_dim: u32, rows: u32 };
pub const LogitPostArgs = extern struct { vocab: u32, softcap: f32, inv_scaling: f32 };
pub const ArgmaxArgs = extern struct { vocab: u32, blocks: u32 };
pub const SharedGateAccumArgs = extern struct { hidden: u32, rows: u32 };

pub const Kernels = struct {
    lib: mtl.Library,
    embed: mtl.Pipeline,
    scale_bf16: mtl.Pipeline,
    add: mtl.Pipeline,
    add_scaled: mtl.Pipeline,
    rms_norm: mtl.Pipeline,
    rms_norm_ext: mtl.Pipeline,
    fused_add_norm: mtl.Pipeline,
    fused_add_norm_ext: mtl.Pipeline,
    gemv_bf16: mtl.Pipeline,
    fused_qkv: mtl.Pipeline,
    fused_gate_up_silu: mtl.Pipeline,
    silu_mul: mtl.Pipeline,
    act_mul: mtl.Pipeline,
    rope_kv_tbl: mtl.Pipeline,
    gqa_attn: mtl.Pipeline,
    split_q_gate: mtl.Pipeline,
    apply_attn_gate: mtl.Pipeline,
    logit_post: mtl.Pipeline,
    argmax_stage1: mtl.Pipeline,
    argmax_stage2: mtl.Pipeline,
    shared_gate_accum: mtl.Pipeline,

    pub fn init(device: mtl.Device) !Kernels {
        const lib = try mtl.Library.fromSource(device, all_source, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const names = [_][:0]const u8{
            "day0_embed",
            "day0_scale_bf16",
            "day0_add",
            "day0_add_scaled",
            "day0_rms_norm",
            "day0_rms_norm_ext",
            "day0_fused_add_norm",
            "day0_fused_add_norm_ext",
            "day0_gemv_bf16",
            "day0_fused_qkv",
            "day0_fused_gate_up_silu",
            "day0_silu_mul",
            "day0_act_mul",
            "day0_rope_kv_tbl",
            "day0_gqa_attn",
            "day0_split_q_gate",
            "day0_apply_attn_gate",
            "day0_logit_post",
            "day0_argmax_stage1",
            "day0_argmax_stage2",
            "day0_shared_gate_accum",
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
            .scale_bf16 = pipes[1],
            .add = pipes[2],
            .add_scaled = pipes[3],
            .rms_norm = pipes[4],
            .rms_norm_ext = pipes[5],
            .fused_add_norm = pipes[6],
            .fused_add_norm_ext = pipes[7],
            .gemv_bf16 = pipes[8],
            .fused_qkv = pipes[9],
            .fused_gate_up_silu = pipes[10],
            .silu_mul = pipes[11],
            .act_mul = pipes[12],
            .rope_kv_tbl = pipes[13],
            .gqa_attn = pipes[14],
            .split_q_gate = pipes[15],
            .apply_attn_gate = pipes[16],
            .logit_post = pipes[17],
            .argmax_stage1 = pipes[18],
            .argmax_stage2 = pipes[19],
            .shared_gate_accum = pipes[20],
        };
    }

    pub fn deinit(k: *Kernels) void {
        inline for (.{
            k.embed,              k.scale_bf16,      k.add,                k.add_scaled,    k.rms_norm,
            k.rms_norm_ext,       k.fused_add_norm,  k.fused_add_norm_ext, k.gemv_bf16,     k.fused_qkv,
            k.fused_gate_up_silu, k.silu_mul,        k.act_mul,            k.rope_kv_tbl,   k.gqa_attn,
            k.split_q_gate,       k.apply_attn_gate, k.logit_post,         k.argmax_stage1, k.argmax_stage2,
            k.shared_gate_accum,
        }) |p| p.deinit();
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
    \\struct NormExtArgs { uint hidden, rows; float eps; uint flags; float res_scale; };
    \\struct AddScaledArgs { uint total; float res_scale; };
    \\struct ScaleArgs { uint total; float scale; };
    \\struct ActMulArgs { uint n, act; };
    \\struct GemvArgs { uint n, k, has_bias; };
    \\struct FusedQkvArgs { uint q_dim, kv_dim, k, has_q_bias, has_k_bias, has_v_bias; };
    \\struct RopeTblArgs { uint heads, kv_heads, head_dim, rot_dim, pos, max_seq; float mscale; uint no_rope; };
    \\struct AttnArgs { uint heads, kv_heads, head_dim, seq_len, max_seq; float scale; uint window; float softcap; };
    \\struct SplitGateArgs { uint heads, head_dim, rows; };
    \\struct LogitPostArgs { uint vocab; float softcap, inv_scaling; };
    \\struct ArgmaxArgs { uint vocab, blocks; };
    \\struct SharedGateAccumArgs { uint hidden, rows; };
    \\struct bf8 { bfloat4 a, b; };
    \\
    \\inline float day0_erff(float x) {
    \\  const float ax = metal::abs(x);
    \\  const float t = 1.0f / (1.0f + 0.3275911f * ax);
    \\  const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    \\  const float r = 1.0f - poly * metal::exp(-ax * ax);
    \\  return x >= 0.0f ? r : -r;
    \\}
    \\
    \\inline float day0_activate(float x, uint act) {
    \\  if (act == 0u) return x / (1.0f + metal::exp(-x));
    \\  if (act == 1u) {
    \\    if (x >= 10.0f) return x;
    \\    if (x <= -10.0f) return 0.0f;
    \\    const float c = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    \\    return 0.5f * x * (1.0f + metal::tanh(clamp(c, -15.0f, 15.0f)));
    \\  }
    \\  if (act == 2u) return 0.5f * x * (1.0f + day0_erff(x * 0.7071067811865475f));
    \\  if (act == 3u) return metal::max(x, 0.0f);
    \\  const float r = metal::max(x, 0.0f);
    \\  return r * r;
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
    \\kernel void day0_scale_bf16(
    \\    device bfloat* X [[buffer(0)]],
    \\    constant ScaleArgs& a [[buffer(1)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  if (gid < a.total) X[gid] = bfloat(float(X[gid]) * a.scale);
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
    \\kernel void day0_add_scaled(
    \\    const device bfloat* H [[buffer(0)]],
    \\    const device bfloat* R [[buffer(1)]],
    \\    device bfloat* HO [[buffer(2)]],
    \\    constant AddScaledArgs& a [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  if (gid < a.total) HO[gid] = bfloat(fma(a.res_scale, float(R[gid]), float(H[gid])));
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
    \\kernel void day0_rms_norm_ext(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    const device bfloat* BIAS [[buffer(2)]],
    \\    device bfloat* XO [[buffer(3)]],
    \\    constant NormExtArgs& a [[buffer(4)]],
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
    \\  const bool add_one = (a.flags & 1u) != 0u;
    \\  const bool is_ln = (a.flags & 2u) != 0u;
    \\  float mean = 0.0f;
    \\  if (is_ln) {
    \\    float sm = 0.0f;
    \\    uint c = 0;
    \\    for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\      const float v = float(X[base + i]);
    \\      if (c < 16) xreg[c] = v;
    \\      sm += v;
    \\    }
    \\    sm = simd_sum(sm);
    \\    if (lane == 0) red[sg] = sm;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float tot_m = 0.0f;
    \\    for (uint s = 0; s < nsg; ++s) tot_m += red[s];
    \\    mean = tot_m / float(a.hidden);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float ss = 0.0f;
    \\    c = 0;
    \\    for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\      const float v = ((c < 16) ? xreg[c] : float(X[base + i])) - mean;
    \\      ss = fma(v, v, ss);
    \\    }
    \\    ss = simd_sum(ss);
    \\    if (lane == 0) red[sg] = ss;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float total = 0.0f;
    \\    for (uint s = 0; s < nsg; ++s) total += red[s];
    \\    const float inv = metal::rsqrt(total / float(a.hidden) + a.eps);
    \\    c = 0;
    \\    for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\      const float v = ((c < 16) ? xreg[c] : float(X[base + i])) - mean;
    \\      const float w = add_one ? (1.0f + float(W[i])) : float(W[i]);
    \\      XO[base + i] = bfloat(fma(w, v * inv, float(BIAS[i])));
    \\    }
    \\    return;
    \\  }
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
    \\    const float w = add_one ? (1.0f + float(W[i])) : float(W[i]);
    \\    XO[base + i] = bfloat(w * (v * inv));
    \\  }
    \\}
    \\
++ "\n" ++ attn_src.tail_source;
