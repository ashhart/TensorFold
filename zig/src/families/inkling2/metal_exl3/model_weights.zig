//! Inkling 2 Mini Metal EXL3 checkpoint weight types, config admission and tensor loading.
const std = @import("std");
const cfg = @import("../config.zig");
const layer_plan = @import("../plan.zig");
const ck = @import("../../../core/checkpoint_metal.zig");
const core = @import("core");
const fp8d = @import("../fp8_dense.zig");
const nvfp4d = @import("../nvfp4_dense.zig");
const state = @import("state.zig");

pub const Tensor = ck.Tensor;
pub const DynamicConv = struct { static_w: Tensor, projection: Tensor };
pub const Conv = union(enum) { static: Tensor, dynamic: DynamicConv };
pub const Controller = struct { down: Tensor, forget: Tensor, gain: Tensor };
pub const AttentionWeights = struct {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wr: Tensor,
    wo: Tensor,
    gate: Tensor,
    sink: Tensor,
    q_scale: Tensor,
    rel_scale: Tensor,
    rel_projection: Tensor,
    k_conv: Conv,
    v_conv: Conv,
    q_norm: Tensor,
    k_norm: Tensor,
    v_norm: Tensor,
};
pub const ExpertMatrix = struct {
    weight: Tensor,
    scale: Tensor,
    amax: ?Tensor = null,
    denominator: ?Tensor = null,
};
pub const LayerWeights = struct {
    attn: AttentionWeights,
    attn_conv: Tensor,
    mlp_norm: Tensor,
    mlp_conv: Tensor,
    router_weight: Tensor,
    router_bias: Tensor,
    gu: ?ExpertMatrix,
    down: ?ExpertMatrix,
    controllers: ?[4]Controller,
};
pub const EmbedQuant = struct {
    kind: nvfp4d.EmbedQuantKind,
    aux0: Tensor,
    aux1: Tensor,
    halves: u32 = 0,
    codebook: u32 = 0,
    global: f32 = 1.0,
};
pub const Weights = struct {
    embed: Tensor,
    embed_norm: Tensor,
    norm: Tensor,
    embed_scale: ?Tensor = null,
    embed_quant: ?EmbedQuant = null,
    unembed: Tensor,
    unembed_scale: ?Tensor = null,
    attn_scales: [24][6]?Tensor = @splat(@splat(null)),
    output_query: Tensor,
    cross_queries: Tensor,
    cross_kv_queries: Tensor,
    attn_queries: [23]Tensor,
    mlp_queries: [24]Tensor,
    layers: [24]LayerWeights,
};

/// Scalar copies and residuals around dispatch stay on Metal; forward never reads tensors back to the host.
pub const runtime_source = @import("inkling2_exl3_metal").runtime;

pub const RuntimeOp = enum { copy_bf16, copy_u32, widen, attention_partial, mlp_partial, capture_tap, stage_conv, stage_conv_segs, stage_conv_static, commit_histories, bank_and_reset };
pub const runtime_names = [_][:0]const u8{
    "tf_ink2_copy_bf16",
    "tf_ink2_copy_u32",
    "tf_ink2_widen",
    "tf_ink2_attention_partial",
    "tf_ink2_mlp_partial",
    "tf_ink2_capture_tap",
    "tf_ink2_stage_conv",
    "tf_ink2_stage_conv_segs",
    "tf_ink2_stage_conv_static",
    "tf_ink2_commit_histories",
    "tf_ink2_bank_and_reset",
};

pub fn admitConfig(c: *const cfg.Config) !void {
    const t = c.text;
    const l = t.loop orelse return error.Inkling2NotMini;
    if (l.passes != 3 or l.core_start != 6 or l.core_end != 18 or l.gate_rank != 64)
        return error.UnsupportedInkling2Loop;
    if (t.hidden != 2304 or t.layers != 24 or t.vocab != 201024 or t.unpadded_vocab != 200058 or
        t.window != 1024 or t.d_rel != 16 or t.rel_extent != 1024 or t.log_floor != 8192 or
        t.block != 6 or t.experts != 128 or t.topk != 8 or t.expert_inter != 1152 or
        t.max_context != 1048576) return error.UnsupportedInkling2Geometry;
    for ([_]cfg.Heads{ t.local, t.global }) |h| if (h.q != 24 or h.kv != 8 or h.dim != 128)
        return error.UnsupportedInkling2Geometry;
    if (t.eps != 1e-6 or t.log_alpha != 0.1 or t.qk_clip != 22.627416997969522 or
        t.rel_clip != 8 or t.route_scale != 8 or t.gate_cap != 4 or t.up_cap != 25 or
        t.logit_cap != 30) return error.UnsupportedInkling2Constants;
}

fn requireMeta(got_dtype: ck.DType, got_shape: []const usize, got_bytes: usize, dtype: ck.DType, dims: []const usize) !void {
    if (got_dtype != dtype or got_shape.len != dims.len) return error.UnexpectedInkling2Tensor;
    for (dims, got_shape) |want, got| if (got != want) return error.UnexpectedInkling2Tensor;
    var count: usize = 1;
    for (dims) |d| count = std.math.mul(usize, count, d) catch return error.UnexpectedInkling2Tensor;
    if (got_bytes != count * dtype.size()) return error.UnexpectedInkling2Tensor;
}

fn require(t: Tensor, dtype: ck.DType, dims: []const usize) !Tensor {
    try requireMeta(t.dtype, t.shape[0..t.rank], t.bytes, dtype, dims);
    return t;
}

fn get(c: *const ck.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: ck.DType, dims: []const usize) !Tensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    return require(try c.get(name), dtype, dims);
}

fn getFp8Scale(c: *const ck.Checkpoint, comptime fmt: []const u8, args: anytype, n: usize, k: usize) !Tensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    var t = try c.get(name);
    const shape = fp8d.validateScaleMeta(t.dtype, t.shape[0..t.rank], t.bytes, n, k) catch return error.UnexpectedInkling2Tensor;
    t.rank = 2;
    t.shape = .{ shape.nb, shape.kb, 1, 1, 1 };
    return t;
}

fn matrix(c: *const ck.Checkpoint, layer: u32, comptime suffix: []const u8, precision: layer_plan.Precision, rows: usize, k: usize) !?ExpertMatrix {
    const base = "model.llm.layers.{d}.mlp.experts." ++ suffix;
    const e = 128;
    switch (precision) {
        .nvfp4 => return .{
            .weight = try get(c, base ++ "_weight", .{layer}, .u8, &.{ e, rows, k / 2 }),
            .scale = try get(c, base ++ "_weight_scale", .{layer}, .f8_e4m3, &.{ e, rows, k / 16 }),
            .amax = try get(c, base ++ "_weight_amax", .{layer}, .f32, &.{e}),
            .denominator = try get(c, base ++ "_weight_outer_scale_denominator", .{layer}, .f32, &.{1}),
        },
        .mxfp8 => return .{
            .weight = try get(c, base ++ "_weight", .{layer}, .f8_e4m3, &.{ e, rows, k }),
            .scale = try get(c, base ++ "_weight_scale", .{layer}, .u8, &.{ e, rows, k / 32 }),
        },
        .exl3 => return null, // the trellis store reads these layers' tensors itself
        .tfq3, .tfq5, .tfq6 => return error.UnsupportedExpertFormat,
    }
}

fn loadConv(c: *const ck.Checkpoint, layer: u32, comptime role: []const u8, global: bool) !Conv {
    if (!global) return .{ .static = try get(c, "model.llm.layers.{d}.attn." ++ role ++ "_sconv.weight", .{layer}, .bf16, &.{ 1024, 1, 4 }) };
    return .{ .dynamic = .{
        .static_w = try get(c, "model.llm.layers.{d}.attn." ++ role ++ "_sconv.static_w", .{layer}, .bf16, &.{ 4, 1024 }),
        .projection = try get(c, "model.llm.layers.{d}.attn." ++ role ++ "_sconv.weight_proj", .{layer}, .bf16, &.{ 32, 2304 }),
    } };
}

pub fn loadWeights(c: *const ck.Checkpoint, config: *const cfg.Config, wp: *const layer_plan.Plan, fmt: fp8d.TargetFormat) !Weights {
    var w: Weights = undefined;
    w.embed_scale = null;
    w.embed_quant = null;
    switch (fmt.embed_format) {
        .bf16 => w.embed = try get(c, "model.llm.embed.weight", .{}, .bf16, &.{ 201024, 2304 }),
        .fp8 => {
            w.embed = try get(c, "model.llm.embed.weight", .{}, .f8_e4m3, &.{ 201024, 2304 });
            w.embed_scale = try getFp8Scale(c, "model.llm.embed.weight_scale_inv", .{}, 201024, 2304);
        },
        .nvfp4 => {
            const emb = try c.get("model.llm.embed.weight");
            const sc = try c.get("model.llm.embed.weight_scale");
            const gl = try c.get("model.llm.embed.weight_scale_2");
            const g = nvfp4d.validateMeta(emb.dtype, emb.shape[0..emb.rank], emb.bytes, sc.dtype, sc.shape[0..sc.rank], sc.bytes, gl.dtype, gl.shape[0..gl.rank], gl.host(u8), 201024, 2304) catch return error.UnexpectedInkling2Tensor;
            w.embed = emb;
            w.embed_quant = .{ .kind = .nvfp4, .aux0 = sc, .aux1 = emb, .global = g };
        },
        .exl3 => {
            const tr = try c.get("model.llm.embed.trellis");
            const svh = try c.get("model.llm.embed.svh");
            const suh = try c.get("model.llm.embed.suh");
            if (c.has("model.llm.embed.mcg") and c.has("model.llm.embed.mul1")) return error.UnexpectedInkling2Tensor;
            const cb: core.exl3_format.Codebook = if (c.has("model.llm.embed.mcg")) .mcg else if (c.has("model.llm.embed.mul1")) .mul1 else .inst3;
            const meta = nvfp4d.validateExl3EmbedMeta(tr.dtype, tr.shape[0..tr.rank], tr.bytes, svh.dtype, svh.shape[0..svh.rank], svh.bytes, suh.dtype, suh.shape[0..suh.rank], suh.bytes, 201024, 2304, cb) catch return error.UnexpectedInkling2Tensor;
            w.embed = tr;
            w.embed_quant = .{ .kind = .exl3, .aux0 = svh, .aux1 = suh, .halves = meta.halves, .codebook = meta.codebook };
        },
    }
    w.embed_norm = try get(c, "model.llm.embed_norm.weight", .{}, .bf16, &.{2304});
    w.norm = try get(c, "model.llm.norm.weight", .{}, .bf16, &.{2304});
    w.unembed = try get(c, "model.llm.unembed.weight", .{}, if (fmt.fp8_unembed) .f8_e4m3 else .bf16, &.{ 201024, 2304 });
    w.unembed_scale = if (fmt.fp8_unembed) try getFp8Scale(c, "model.llm.unembed.weight_scale_inv", .{}, 201024, 2304) else null;
    w.attn_scales = @splat(@splat(null));
    const attn_dtype: ck.DType = if (fmt.fp8_attn) .f8_e4m3 else .bf16;
    w.output_query = try get(c, "model.llm.attn_res.output_query", .{}, .f32, &.{2304});
    w.cross_queries = try get(c, "model.llm.middle_cycle_cross_pass_queries", .{}, .f32, &.{ 24, 2304 });
    w.cross_kv_queries = try get(c, "model.llm.middle_cycle_cross_pass_kv_queries", .{}, .f32, &.{ 24, 2304 });
    for (&w.attn_queries, 0..) |*q, i| {
        const global = cfg.isGlobal(@intCast(i + 1));
        const dims: []const usize = if (global) &.{ 3, 2304 } else &.{2304};
        q.* = try get(c, "model.llm.attn_res.attn_queries.{d}", .{i}, .f32, dims);
    }
    for (&w.mlp_queries, 0..) |*q, i| q.* = try get(c, "model.llm.attn_res.mlp_queries.{d}", .{i}, .f32, &.{2304});
    for (&w.layers, 0..) |*l, i| {
        const layer: u32 = @intCast(i);
        const p = wp.at(layer);
        const global = p.kind == .global;
        const q_width: usize = @as(usize, p.heads.q) * p.heads.dim;
        const local_norm = if (!global) try get(c, "model.llm.layers.{d}.attn_norm.weight", .{layer}, .bf16, &.{2304}) else undefined;
        l.attn = .{
            .wq = try get(c, "model.llm.layers.{d}.attn.wq_du.weight", .{layer}, attn_dtype, &.{ q_width, 2304 }),
            .wk = try get(c, "model.llm.layers.{d}.attn.wk_dv.weight", .{layer}, attn_dtype, &.{ 1024, 2304 }),
            .wv = try get(c, "model.llm.layers.{d}.attn.wv_dv.weight", .{layer}, attn_dtype, &.{ 1024, 2304 }),
            .wr = try get(c, "model.llm.layers.{d}.attn.wr_du.weight", .{layer}, attn_dtype, &.{ 384, 2304 }),
            .wo = try get(c, "model.llm.layers.{d}.attn.wo_ud.weight", .{layer}, attn_dtype, &.{ 2304, q_width }),
            .gate = try get(c, "model.llm.layers.{d}.attn.gate_attn.weight", .{layer}, attn_dtype, &.{ q_width, 2304 }),
            .sink = try get(c, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{layer}, .bf16, &.{ 24, 2304 }),
            .q_scale = try get(c, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{layer}, .bf16, &.{ 24, 128 }),
            .rel_scale = try get(c, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{layer}, .bf16, &.{ 24, 16 }),
            .rel_projection = try get(c, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{layer}, .bf16, &.{ 16, p.extent }),
            .k_conv = try loadConv(c, layer, "k", global),
            .v_conv = try loadConv(c, layer, "v", global),
            .q_norm = if (global) try get(c, "model.llm.layers.{d}.q_input_norm.weight", .{layer}, .bf16, &.{2304}) else local_norm,
            .k_norm = if (global) try get(c, "model.llm.layers.{d}.k_input_norm.weight", .{layer}, .bf16, &.{2304}) else local_norm,
            .v_norm = if (global) try get(c, "model.llm.layers.{d}.v_input_norm.weight", .{layer}, .bf16, &.{2304}) else local_norm,
        };
        if (fmt.fp8_attn) {
            const attn_dims = [_][2]usize{ .{ q_width, 2304 }, .{ 1024, 2304 }, .{ 1024, 2304 }, .{ 384, 2304 }, .{ q_width, 2304 }, .{ 2304, q_width } };
            for (fp8d.attn_names, attn_dims, 0..) |aname, d, mi| {
                w.attn_scales[i][mi] = try getFp8Scale(c, "model.llm.layers.{d}.attn.{s}.weight_scale_inv", .{ layer, aname }, d[0], d[1]);
            }
        }
        l.attn_conv = try get(c, "model.llm.layers.{d}.attn_sconv.weight", .{layer}, .bf16, &.{ 2304, 1, 4 });
        l.mlp_norm = try get(c, "model.llm.layers.{d}.mlp_norm.weight", .{layer}, .bf16, &.{2304});
        l.mlp_conv = try get(c, "model.llm.layers.{d}.mlp_sconv.weight", .{layer}, .bf16, &.{ 2304, 1, 4 });
        l.router_weight = try get(c, "model.llm.layers.{d}.mlp.gate.weight", .{layer}, .bf16, &.{ 128, 2304 });
        l.router_bias = try get(c, "model.llm.layers.{d}.mlp.gate.bias", .{layer}, .f32, &.{128});
        l.gu = try matrix(c, layer, "w13", p.precision, 2304, 2304);
        l.down = try matrix(c, layer, "w2", p.precision, 2304, 1152);
        l.controllers = null;
        if (config.text.loop) |lp| if (layer >= lp.core_start and layer < lp.core_end) {
            var controllers: [4]Controller = undefined;
            inline for (.{ "attn", "k", "v", "mlp" }, 0..) |role, j| controllers[j] = .{
                .down = try get(c, "model.llm.layers.{d}.controllers." ++ role ++ ".down_weight", .{layer}, .bf16, &.{ 64, 4608 }),
                .forget = try get(c, "model.llm.layers.{d}.controllers." ++ role ++ ".forget_weight", .{layer}, .bf16, &.{ 2304, 64 }),
                .gain = try get(c, "model.llm.layers.{d}.controllers." ++ role ++ ".gain_weight", .{layer}, .bf16, &.{ 2304, 64 }),
            };
            l.controllers = controllers;
        };
    }
    return w;
}
