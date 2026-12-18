//! Cohere ASR v2's weights bound by name: a safetensors image checked against the layout, widened from BF16.
const std = @import("std");
const st = @import("safetensors");
const cfg = @import("config.zig");
const layout = @import("layout.zig");
const Config = cfg.Config;

/// Every tensor by name, as f32 holding the stored BF16 values exactly.
pub const Store = struct {
    map: std.StringHashMapUnmanaged([]const f32) = .empty,

    pub fn put(s: *Store, a: std.mem.Allocator, name: []const u8, v: []const f32) !void {
        try s.map.put(a, name, v);
    }

    pub fn get(s: *const Store, name: []const u8) error{MissingTensor}![]const f32 {
        return s.map.get(name) orelse error.MissingTensor;
    }
};

pub const Linear = struct { w: []const f32, b: ?[]const f32 };
pub const BatchNorm = struct { weight: []const f32, bias: []const f32, mean: []const f32, variance: []const f32 };
pub const Ffn = struct { gate: Linear, up: Linear, down: Linear };

pub const EncoderLayer = struct {
    ff1: Ffn,
    ff2: Ffn,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: []const f32,
    k_norm: []const f32,
    pw1: Linear,
    dw: Linear,
    bn: BatchNorm,
    pw2: Linear,
    norm_ff1: []const f32,
    norm_att: []const f32,
    norm_conv: []const f32,
    norm_ff2: []const f32,
};

pub const Subsampler = struct {
    conv0: Linear,
    dw: [cfg.max_sub_layers - 1]Linear,
    pw: [cfg.max_sub_layers - 1]Linear,
    linear: Linear,
};

pub const Attention = struct { q: Linear, k: Linear, v: Linear, o: Linear, q_norm: []const f32, k_norm: []const f32 };

pub const DecoderLayer = struct {
    self_attn: Attention,
    cross: Attention,
    mlp: Ffn,
    input_norm: []const f32,
    post_attn_norm: []const f32,
    final_norm: []const f32,
};

pub const Block = struct { norm_w: []const f32, norm_b: []const f32, conv: Linear, pointwise: Linear };

pub const Alignment = struct {
    ctc: Linear,
    enc_proj: Linear,
    subframe: []const f32,
    mel_proj: Linear,
    blocks: [cfg.max_blocks]Block,
    classifier: Linear,
};

pub const Weights = struct {
    sub: Subsampler,
    encoder: []EncoderLayer,
    out_norm: []const f32,
    embed: []const f32,
    decoder: []DecoderLayer,
    norm: []const f32,
    projector: []const f32,
    /// proj_out: the embedding when tied.
    head: []const f32,
    alignment: Alignment,
};

const Binder = struct {
    s: *const Store,

    fn get(b: Binder, comptime fmt: []const u8, args: anytype) ![]const f32 {
        var buf: [160]u8 = undefined;
        return b.s.get(try std.fmt.bufPrint(&buf, fmt, args));
    }

    fn opt(b: Binder, comptime fmt: []const u8, args: anytype) !?[]const f32 {
        var buf: [160]u8 = undefined;
        return b.s.map.get(try std.fmt.bufPrint(&buf, fmt, args));
    }

    fn linear(b: Binder, prefix: []const u8, bias: bool) !Linear {
        return .{ .w = try b.get("{s}.weight", .{prefix}), .b = if (bias) try b.get("{s}.bias", .{prefix}) else null };
    }

    fn sub(b: Binder, comptime fmt: []const u8, args: anytype, bias: bool) !Linear {
        var buf: [160]u8 = undefined;
        return b.linear(try std.fmt.bufPrint(&buf, fmt, args), bias);
    }

    fn ffn(b: Binder, p: []const u8, name: []const u8, bias: bool) !Ffn {
        return .{
            .gate = try b.sub("{s}.{s}.gate_proj", .{ p, name }, bias),
            .up = try b.sub("{s}.{s}.up_proj", .{ p, name }, bias),
            .down = try b.sub("{s}.{s}.down_proj", .{ p, name }, bias),
        };
    }

    fn attention(b: Binder, p: []const u8, name: []const u8, bias: bool, o_bias: bool) !Attention {
        return .{
            .q = try b.sub("{s}.{s}.q_proj", .{ p, name }, bias),
            .k = try b.sub("{s}.{s}.k_proj", .{ p, name }, bias),
            .v = try b.sub("{s}.{s}.v_proj", .{ p, name }, bias),
            .o = try b.sub("{s}.{s}.o_proj", .{ p, name }, o_bias),
            .q_norm = try b.get("{s}.{s}.q_norm.weight", .{ p, name }),
            .k_norm = try b.get("{s}.{s}.k_norm.weight", .{ p, name }),
        };
    }
};

/// The typed weights over `s` (whose slices it borrows); a missing tensor is error.MissingTensor.
pub fn bind(a: std.mem.Allocator, c: Config, s: *const Store) !Weights {
    const b: Binder = .{ .s = s };
    const e = c.encoder;
    var w: Weights = undefined;
    w.sub.conv0 = try b.linear("model.encoder.subsampler.layers.0", true);
    for (0..e.sub_layers - 1) |i| {
        w.sub.dw[i] = try b.sub("model.encoder.subsampler.layers.{d}", .{2 + 3 * i}, true);
        w.sub.pw[i] = try b.sub("model.encoder.subsampler.layers.{d}", .{3 + 3 * i}, true);
    }
    w.sub.linear = try b.linear("model.encoder.subsampler.linear", true);
    w.encoder = try a.alloc(EncoderLayer, e.layers);
    errdefer a.free(w.encoder);
    for (w.encoder, 0..) |*l, i| {
        var buf: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, "model.encoder.layers.{d}", .{i});
        const at = try b.attention(p, "self_attn", e.attention_bias, true);
        l.* = .{
            .ff1 = try b.ffn(p, "feed_forward1", e.mlp_bias),
            .ff2 = try b.ffn(p, "feed_forward2", e.mlp_bias),
            .q = at.q,
            .k = at.k,
            .v = at.v,
            .o = at.o,
            .q_norm = at.q_norm,
            .k_norm = at.k_norm,
            .pw1 = try b.sub("{s}.conv.pointwise_conv1", .{p}, e.conv_bias),
            .dw = try b.sub("{s}.conv.depthwise_conv", .{p}, e.conv_bias),
            .bn = .{
                .weight = try b.get("{s}.conv.norm.weight", .{p}),
                .bias = try b.get("{s}.conv.norm.bias", .{p}),
                .mean = try b.get("{s}.conv.norm.running_mean", .{p}),
                .variance = try b.get("{s}.conv.norm.running_var", .{p}),
            },
            .pw2 = try b.sub("{s}.conv.pointwise_conv2", .{p}, e.conv_bias),
            .norm_ff1 = try b.get("{s}.norm_feed_forward1.weight", .{p}),
            .norm_att = try b.get("{s}.norm_self_att.weight", .{p}),
            .norm_conv = try b.get("{s}.norm_conv.weight", .{p}),
            .norm_ff2 = try b.get("{s}.norm_feed_forward2.weight", .{p}),
        };
    }
    w.out_norm = try b.get("model.encoder.out_norm.weight", .{});
    const d = c.decoder;
    w.embed = try b.get("model.decoder.embed_tokens.weight", .{});
    w.decoder = try a.alloc(DecoderLayer, d.layers);
    errdefer a.free(w.decoder);
    for (w.decoder, 0..) |*l, i| {
        var buf: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, "model.decoder.layers.{d}", .{i});
        l.* = .{
            .self_attn = try b.attention(p, "self_attn", d.attention_bias, d.attention_bias),
            .cross = try b.attention(p, "encoder_attn", d.attention_bias, d.attention_bias),
            .mlp = try b.ffn(p, "mlp", d.mlp_bias),
            .input_norm = try b.get("{s}.input_layernorm.weight", .{p}),
            .post_attn_norm = try b.get("{s}.post_attention_layernorm.weight", .{p}),
            .final_norm = try b.get("{s}.final_layernorm.weight", .{p}),
        };
    }
    w.norm = try b.get("model.decoder.norm.weight", .{});
    w.projector = try b.get("model.multi_modal_projector.linear.weight", .{});
    w.head = if (c.tie) w.embed else try b.get("proj_out.weight", .{});
    if (c.tie) if (s.map.get("proj_out.weight")) |stored| {
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(stored), std.mem.sliceAsBytes(w.embed))) return error.UntiedHead;
    };
    const al = c.alignment;
    w.alignment = .{
        .ctc = try b.sub("alignment_head.word_timestamp_head.{d}", .{al.timestamp_layer}, true),
        .enc_proj = try b.linear("alignment_head.projector.encoder_projection", true),
        .subframe = try b.get("alignment_head.projector.subframe_embeddings", .{}),
        .mel_proj = try b.linear("alignment_head.projector.mel_projection", true),
        .blocks = undefined,
        .classifier = try b.linear("alignment_head.word_boundary_head.classifier", true),
    };
    for (0..al.blocks) |i| w.alignment.blocks[i] = .{
        .norm_w = try b.get("alignment_head.word_boundary_head.blocks.{d}.norm.weight", .{i}),
        .norm_b = try b.get("alignment_head.word_boundary_head.blocks.{d}.norm.bias", .{i}),
        .conv = try b.sub("alignment_head.word_boundary_head.blocks.{d}.conv", .{i}, true),
        .pointwise = try b.sub("alignment_head.word_boundary_head.blocks.{d}.pointwise_conv", .{i}, true),
    };
    return w;
}

pub fn unbind(a: std.mem.Allocator, w: Weights) void {
    a.free(w.encoder);
    a.free(w.decoder);
}

/// A safetensors image checked against the layout and widened into `s`; names and values live in `arena`.
pub fn load(arena: std.mem.Allocator, c: Config, image: []const u8, s: *Store, p: *layout.Problem) !void {
    if (image.len < 8) return error.BadSafetensors;
    const header_len = try st.headerSize(std.mem.readInt(u64, image[0..8], .little), image.len);
    const data = image[8 + header_len ..];
    const header = try st.parseHeader(arena, image[8..][0..header_len], data.len);
    const names = try arena.alloc([]const u8, header.count());
    const entries = try arena.alloc(layout.Entry, header.count());
    for (header.keys(), header.values(), names, entries) |name, e, *n, *out| {
        n.* = name;
        out.* = .{ .bf16 = e.dtype == .bf16, .i64_scalar = e.dtype == .i64 and e.rank == 0, .rank = e.rank, .shape = @splat(1) };
        if (e.rank > layout.max_rank) return error.BadShape;
        @memcpy(out.shape[0..e.rank], e.shape[0..e.rank]);
    }
    const list = try layout.specs(arena, c);
    try layout.check(list, c, names, entries, p);
    for (header.keys(), header.values()) |name, e| {
        if (e.dtype != .bf16) continue;
        if (std.mem.startsWith(u8, name, layout.ignored_prefix)) continue;
        const raw = data[e.begin..e.end];
        const v = try arena.alloc(f32, raw.len / 2);
        for (v, 0..) |*x, i| x.* = @bitCast(@as(u32, std.mem.readInt(u16, raw[2 * i ..][0..2], .little)) << 16);
        try s.put(arena, name, v);
    }
}
