//! Metal 4 kernels for Day-0 quantized (MLX 2/3/4/6/8-bit affine), QK-Norm, and GPU-routed Top-K MoE.
const std = @import("std");
const mtl = @import("metal");
const qmm_src = @import("day0_quant_kernels_qmm.zig");
const qdot_helpers = qmm_src.qdot_helpers;
const qmm_body = qmm_src.qmm_body;

pub const QmvArgs = extern struct { n: u32, k: u32, bits: u32, group: u32, has_bias: u32 };
pub const QmmArgs = extern struct { m: u32, n: u32, k: u32, bits: u32, group: u32, has_bias: u32 };
pub const QEmbedArgs = extern struct { m: u32, hidden: u32, bits: u32, group: u32 };
pub const QkNormArgs = extern struct { heads: u32, head_dim: u32, rows: u32, eps: f32, flags: u32 };
pub const MoeRouteArgs = extern struct { experts: u32, top_k: u32, norm_topk: u32, scaling: f32 };
pub const MoeLinearArgs = extern struct {
    n: u32,
    k: u32,
    bits: u32,
    group: u32,
    slot: u32,
    w_stride_elems: u64,
    sb_stride_elems: u64,
};
pub const MoeAccumArgs = extern struct { hidden: u32, slot: u32, first: u32 };

pub const QuantKernels = struct {
    lib: mtl.Library,
    embed_quant: mtl.Pipeline,
    qk_norm: mtl.Pipeline,
    qmv_affine: mtl.Pipeline,
    qmv_gate_up: mtl.Pipeline,
    qmm_affine: mtl.Pipeline,
    moe_route: mtl.Pipeline,
    moe_bf16: mtl.Pipeline,
    moe_quant: mtl.Pipeline,
    moe_accum: mtl.Pipeline,

    pub fn init(device: mtl.Device) !QuantKernels {
        const lib = try mtl.Library.fromSource(device, all_quant_source, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const names = [_][:0]const u8{
            "day0_embed_quant_rows",
            "day0_qk_norm",
            "day0_qmv_affine",
            "day0_qmv_gate_up_silu",
            "day0_qmm_affine",
            "day0_moe_route",
            "day0_moe_linear_bf16",
            "day0_moe_linear_quant",
            "day0_moe_accum",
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
            .embed_quant = pipes[0],
            .qk_norm = pipes[1],
            .qmv_affine = pipes[2],
            .qmv_gate_up = pipes[3],
            .qmm_affine = pipes[4],
            .moe_route = pipes[5],
            .moe_bf16 = pipes[6],
            .moe_quant = pipes[7],
            .moe_accum = pipes[8],
        };
    }

    pub fn deinit(k: *QuantKernels) void {
        inline for (.{ k.embed_quant, k.qk_norm, k.qmv_affine, k.qmv_gate_up, k.qmm_affine, k.moe_route, k.moe_bf16, k.moe_quant, k.moe_accum }) |p| p.deinit();
        k.lib.deinit();
    }
};

/// Standalone editable source for OpenKind.day0_qmv (MLX 2/3/4/6/8-bit affine GEMV).
pub const qmv_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct QmvArgs { uint n, k, bits, group, has_bias; };
++ "\n" ++ qdot_helpers ++ "\n" ++
    \\kernel void day0_qmv_affine(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device uint* W [[buffer(1)]],
    \\    const device bfloat* S [[buffer(2)]],
    \\    const device bfloat* B [[buffer(3)]],
    \\    const device bfloat* BIAS [[buffer(4)]],
    \\    device bfloat* Y [[buffer(5)]],
    \\    constant QmvArgs& a [[buffer(6)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint row = tgid.x * nsg + sg;
    \\  if (row >= a.n) return;
    \\  const uint ng = a.k / a.group;
    \\  const size_t nw = (size_t(a.k) * a.bits) / 32u;
    \\  float sum = day0_qdot_row(X, W + size_t(row) * nw, S + size_t(row) * ng, B + size_t(row) * ng, a.k, a.bits, a.group, lane);
    \\  if (lane == 0u) {
    \\    if (a.has_bias) sum += float(BIAS[row]);
    \\    Y[row] = bfloat(sum);
    \\  }
    \\}
;

/// Standalone editable source for OpenKind.day0_qmv_gate_up (fused Gate+Up+SiLU QMV).
pub const qmv_gate_up_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct QmvArgs { uint n, k, bits, group, has_bias; };
++ "\n" ++ qdot_helpers ++ "\n" ++
    \\kernel void day0_qmv_gate_up_silu(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device uint* WG [[buffer(1)]],
    \\    const device bfloat* SG [[buffer(2)]],
    \\    const device bfloat* BG [[buffer(3)]],
    \\    const device uint* WU [[buffer(4)]],
    \\    const device bfloat* SU [[buffer(5)]],
    \\    const device bfloat* BU [[buffer(6)]],
    \\    device bfloat* OUT [[buffer(7)]],
    \\    constant QmvArgs& a [[buffer(8)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint row = tgid.x * nsg + sg;
    \\  if (row >= a.n) return;
    \\  const uint ng = a.k / a.group;
    \\  const size_t nw = (size_t(a.k) * a.bits) / 32u;
    \\  const float2 gu = day0_qdot_dual(X, WG + size_t(row) * nw, SG + size_t(row) * ng, BG + size_t(row) * ng,
    \\                                   WU + size_t(row) * nw, SU + size_t(row) * ng, BU + size_t(row) * ng, a.k, a.bits, a.group, lane);
    \\  const float sg_g = float(bfloat(gu.x));
    \\  const float sg_u = float(bfloat(gu.y));
    \\  if (lane == 0u) OUT[row] = bfloat((sg_g / (1.0f + metal::exp(-sg_g))) * sg_u);
    \\}
;

/// Standalone editable source for OpenKind.day0_qmm (batched M>1 MLX 2/3/4/6/8-bit affine GEMM).
pub const qmm_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct QmmArgs { uint m, n, k, bits, group, has_bias; };
++ "\n" ++ qdot_helpers ++ "\n" ++ qmm_body;

pub const all_quant_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct QmvArgs { uint n, k, bits, group, has_bias; };
    \\struct QmmArgs { uint m, n, k, bits, group, has_bias; };
    \\struct QEmbedArgs { uint m, hidden, bits, group; };
    \\struct QkNormArgs { uint heads, head_dim, rows; float eps; uint flags; };
    \\struct MoeRouteArgs { uint experts, top_k, norm_topk; float scaling; };
    \\struct MoeLinearArgs { uint n, k, bits, group, slot; ulong w_stride_elems, sb_stride_elems; };
    \\struct MoeAccumArgs { uint hidden, slot, first; };
    \\struct bf8 { bfloat4 a, b; };
++ "\n" ++ qdot_helpers ++ "\n" ++
    \\kernel void day0_embed_quant_rows(
    \\    const device uint* W [[buffer(0)]],
    \\    const device bfloat* S [[buffer(1)]],
    \\    const device bfloat* B [[buffer(2)]],
    \\    const device uint* IDS [[buffer(3)]],
    \\    device bfloat* OUT [[buffer(4)]],
    \\    constant QEmbedArgs& a [[buffer(5)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\  if (gid.x >= a.hidden || gid.y >= a.m) return;
    \\  const uint tok = IDS[gid.y];
    \\  const uint d = gid.x;
    \\  const uint ng = a.hidden / a.group;
    \\  const uint g = d / a.group;
    \\  const float s = float(S[size_t(tok) * ng + g]);
    \\  const float b = float(B[size_t(tok) * ng + g]);
    \\  const uint bit = d * a.bits;
    \\  const uint wi = bit >> 5u;
    \\  const uint sh = bit & 31u;
    \\  const size_t nw = (size_t(a.hidden) * a.bits) / 32u;
    \\  const device uint* wr = W + size_t(tok) * nw;
    \\  uint code = wr[wi] >> sh;
    \\  if (sh + a.bits > 32u) code |= wr[wi + 1u] << (32u - sh);
    \\  code &= (1u << a.bits) - 1u;
    \\  OUT[size_t(gid.y) * a.hidden + d] = bfloat(fma(float(code), s, b));
    \\}
    \\
    \\kernel void day0_qk_norm(
    \\    device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    constant QkNormArgs& a [[buffer(2)]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint h = tgid.x, r = tgid.y;
    \\  if (h >= a.heads || r >= a.rows) return;
    \\  device bfloat* row = X + (size_t(r) * a.heads + h) * a.head_dim;
    \\  const bool add_one = (a.flags & 1u) != 0u;
    \\  float reg[8];
    \\  float ss = 0.0f;
    \\  uint c = 0;
    \\  for (uint d = lane; d < a.head_dim; d += 32u, ++c) {
    \\    const float v = float(row[d]);
    \\    if (c < 8u) reg[c] = v;
    \\    ss = fma(v, v, ss);
    \\  }
    \\  const float inv = metal::rsqrt(simd_sum(ss) / float(a.head_dim) + a.eps);
    \\  c = 0;
    \\  for (uint d = lane; d < a.head_dim; d += 32u, ++c) {
    \\    const float v = (c < 8u) ? reg[c] : float(row[d]);
    \\    const float w = add_one ? (1.0f + float(W[d])) : float(W[d]);
    \\    row[d] = bfloat(w * (v * inv));
    \\  }
    \\}
    \\
    \\kernel void day0_qmv_affine(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device uint* W [[buffer(1)]],
    \\    const device bfloat* S [[buffer(2)]],
    \\    const device bfloat* B [[buffer(3)]],
    \\    const device bfloat* BIAS [[buffer(4)]],
    \\    device bfloat* Y [[buffer(5)]],
    \\    constant QmvArgs& a [[buffer(6)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint row = tgid.x * nsg + sg;
    \\  if (row >= a.n) return;
    \\  const uint ng = a.k / a.group;
    \\  const size_t nw = (size_t(a.k) * a.bits) / 32u;
    \\  float sum = day0_qdot_row(X, W + size_t(row) * nw, S + size_t(row) * ng, B + size_t(row) * ng, a.k, a.bits, a.group, lane);
    \\  if (lane == 0u) {
    \\    if (a.has_bias) sum += float(BIAS[row]);
    \\    Y[row] = bfloat(sum);
    \\  }
    \\}
    \\
    \\kernel void day0_qmv_gate_up_silu(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device uint* WG [[buffer(1)]],
    \\    const device bfloat* SG [[buffer(2)]],
    \\    const device bfloat* BG [[buffer(3)]],
    \\    const device uint* WU [[buffer(4)]],
    \\    const device bfloat* SU [[buffer(5)]],
    \\    const device bfloat* BU [[buffer(6)]],
    \\    device bfloat* OUT [[buffer(7)]],
    \\    constant QmvArgs& a [[buffer(8)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint row = tgid.x * nsg + sg;
    \\  if (row >= a.n) return;
    \\  const uint ng = a.k / a.group;
    \\  const size_t nw = (size_t(a.k) * a.bits) / 32u;
    \\  const float2 gu = day0_qdot_dual(X, WG + size_t(row) * nw, SG + size_t(row) * ng, BG + size_t(row) * ng,
    \\                                   WU + size_t(row) * nw, SU + size_t(row) * ng, BU + size_t(row) * ng, a.k, a.bits, a.group, lane);
    \\  const float sg_g = float(bfloat(gu.x));
    \\  const float sg_u = float(bfloat(gu.y));
    \\  if (lane == 0u) OUT[row] = bfloat((sg_g / (1.0f + metal::exp(-sg_g))) * sg_u);
    \\}
++ "\n" ++ qmm_body ++ "\n" ++
    \\kernel void day0_moe_route(
    \\    const device bfloat* LOGITS [[buffer(0)]],
    \\    device uint* OUT_IDS [[buffer(1)]],
    \\    device float* OUT_W [[buffer(2)]],
    \\    constant MoeRouteArgs& a [[buffer(3)]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\  const uint E = min(a.experts, 256u);
    \\  const uint K = min(a.top_k, 16u);
    \\  const bool use_sigmoid = (a.norm_topk & 2u) != 0u;
    \\  const bool do_renorm = (a.norm_topk & 1u) != 0u;
    \\  float vals[8];
    \\  uint cnt = 0u;
    \\  float m_loc = -INFINITY;
    \\  for (uint e = lane; e < E; e += 32u, ++cnt) {
    \\    const float v = float(LOGITS[e]);
    \\    vals[cnt] = v;
    \\    m_loc = max(m_loc, v);
    \\  }
    \\  if (use_sigmoid) {
    \\    for (uint j = 0; j < cnt; ++j) vals[j] = 1.0f / (1.0f + metal::exp(-vals[j]));
    \\  } else {
    \\    const float m_all = simd_max(m_loc);
    \\    float sum_loc = 0.0f;
    \\    for (uint j = 0; j < cnt; ++j) {
    \\      vals[j] = metal::exp(vals[j] - m_all);
    \\      sum_loc += vals[j];
    \\    }
    \\    const float denom = simd_sum(sum_loc);
    \\    const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
    \\    for (uint j = 0; j < cnt; ++j) vals[j] *= inv;
    \\  }
    \\  float sel_sum = 0.0f;
    \\  for (uint k = 0; k < K; ++k) {
    \\    float bv = -1.0f;
    \\    uint be = 0xFFFFFFFFu;
    \\    for (uint j = 0; j < cnt; ++j) {
    \\      const uint e = lane + j * 32u;
    \\      if (vals[j] > bv) { bv = vals[j]; be = e; }
    \\    }
    \\    const float gmax = simd_max(bv);
    \\    const uint win = simd_min((bv == gmax && be != 0xFFFFFFFFu) ? be : 0xFFFFFFFFu);
    \\    for (uint j = 0; j < cnt; ++j) {
    \\      if (lane + j * 32u == win) vals[j] = -2.0f;
    \\    }
    \\    if (lane == 0u) {
    \\      OUT_IDS[k] = (win == 0xFFFFFFFFu) ? 0u : win;
    \\      OUT_W[k] = gmax;
    \\      sel_sum += gmax;
    \\    }
    \\  }
    \\  if (lane == 0u) {
    \\    const float mult = (do_renorm && sel_sum > 0.0f) ? (a.scaling / sel_sum) : a.scaling;
    \\    for (uint k = 0; k < K; ++k) OUT_W[k] *= mult;
    \\  }
    \\}
    \\
    \\kernel void day0_moe_linear_bf16(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    const device uint* IDS [[buffer(2)]],
    \\    device bfloat* Y [[buffer(3)]],
    \\    constant MoeLinearArgs& a [[buffer(4)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint row = tgid.x * nsg + sg;
    \\  if (row >= a.n) return;
    \\  const uint eid = IDS[a.slot];
    \\  const device bfloat* wrow = W + size_t(eid) * size_t(a.w_stride_elems) + size_t(row) * a.k;
    \\  float acc = 0.0f;
    \\  if ((a.k & 7u) == 0u) {
    \\    for (uint j = lane * 8u; j < a.k; j += 256u) {
    \\      const bf8 xv = *(const device bf8*)(X + j);
    \\      const bf8 wv = *(const device bf8*)(wrow + j);
    \\      acc += dot(float4(xv.a), float4(wv.a)) + dot(float4(xv.b), float4(wv.b));
    \\    }
    \\  } else {
    \\    for (uint j = lane; j < a.k; j += 32u) acc = fma(float(X[j]), float(wrow[j]), acc);
    \\  }
    \\  const float sum = simd_sum(acc);
    \\  if (lane == 0u) Y[row] = bfloat(sum);
    \\}
    \\
    \\kernel void day0_moe_linear_quant(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device uint* W [[buffer(1)]],
    \\    const device bfloat* S [[buffer(2)]],
    \\    const device bfloat* B [[buffer(3)]],
    \\    const device uint* IDS [[buffer(4)]],
    \\    device bfloat* Y [[buffer(5)]],
    \\    constant MoeLinearArgs& a [[buffer(6)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint row = tgid.x * nsg + sg;
    \\  if (row >= a.n) return;
    \\  const uint eid = IDS[a.slot];
    \\  const uint ng = a.k / a.group;
    \\  const size_t nw = (size_t(a.k) * a.bits) / 32u;
    \\  const device uint* wr = W + size_t(eid) * size_t(a.w_stride_elems) + size_t(row) * nw;
    \\  const device bfloat* sr = S + size_t(eid) * size_t(a.sb_stride_elems) + size_t(row) * ng;
    \\  const device bfloat* br = B + size_t(eid) * size_t(a.sb_stride_elems) + size_t(row) * ng;
    \\  const float sum = day0_qdot_row(X, wr, sr, br, a.k, a.bits, a.group, lane);
    \\  if (lane == 0u) Y[row] = bfloat(sum);
    \\}
    \\
    \\kernel void day0_moe_accum(
    \\    device bfloat* DST [[buffer(0)]],
    \\    const device bfloat* SRC [[buffer(1)]],
    \\    const device float* WEIGHTS [[buffer(2)]],
    \\    constant MoeAccumArgs& a [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  if (gid >= a.hidden) return;
    \\  const float w = WEIGHTS[a.slot];
    \\  const float v = w * float(SRC[gid]);
    \\  DST[gid] = a.first ? bfloat(v) : bfloat(float(DST[gid]) + v);
    \\}
;
