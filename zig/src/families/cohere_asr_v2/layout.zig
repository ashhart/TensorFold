//! Cohere ASR v2's stored tensors: every name, shape and dtype the config implies, and a header checked against them.
const std = @import("std");
const cfg = @import("config.zig");
const Config = cfg.Config;

/// HF drops the NeMo featurizer's filterbank and window on load; they carry no model arithmetic.
pub const ignored_prefix = "preprocessor.featurizer.";
/// BatchNorm1d's step counter, kept by torch, read by nothing in eval.
pub const batches_suffix = ".num_batches_tracked";

pub const max_rank = 4;

/// One expected tensor: every stored tensor is BF16 (the alignment head is upcast to fp32 on load).
pub const Spec = struct {
    name: []const u8,
    rank: u8,
    shape: [max_rank]usize,

    pub fn elems(s: Spec) usize {
        var n: usize = 1;
        for (s.shape[0..s.rank]) |d| n *= d;
        return n;
    }
};

pub const Error = error{ OutOfMemory, MissingTensor, ExtraTensor, BadShape, BadDtype };

/// What a header entry must carry to be checked: dtype name and shape.
pub const Entry = struct { bf16: bool, i64_scalar: bool, rank: u8, shape: [max_rank]usize };

const List = std.ArrayList(Spec);

fn add(a: std.mem.Allocator, out: *List, comptime fmt: []const u8, args: anytype, shape: []const usize) !void {
    var s: Spec = .{ .name = try std.fmt.allocPrint(a, fmt, args), .rank = @intCast(shape.len), .shape = @splat(1) };
    @memcpy(s.shape[0..shape.len], shape);
    try out.append(a, s);
}

/// The linear `prefix.weight` [n, k], and `prefix.bias` [n] when `bias`.
fn linear(a: std.mem.Allocator, out: *List, prefix: []const u8, n: usize, k: usize, bias: bool) !void {
    try add(a, out, "{s}.weight", .{prefix}, &.{ n, k });
    if (bias) try add(a, out, "{s}.bias", .{prefix}, &.{n});
}

/// A Conv1d's `prefix.weight` [o, i, k] with its bias [o] when `bias`.
fn conv1d(a: std.mem.Allocator, out: *List, prefix: []const u8, o: usize, i: usize, k: usize, bias: bool) !void {
    try add(a, out, "{s}.weight", .{prefix}, &.{ o, i, k });
    if (bias) try add(a, out, "{s}.bias", .{prefix}, &.{o});
}

fn norm(a: std.mem.Allocator, out: *List, prefix: []const u8, n: usize) !void {
    try add(a, out, "{s}.weight", .{prefix}, &.{n});
}

/// Every tensor the checkpoint must store, in a fixed order; proj_out only when the head is not tied.
pub fn specs(a: std.mem.Allocator, c: Config) ![]Spec {
    var out: List = .empty;
    const e = c.encoder;
    const ch = e.sub_channels;
    const k = e.sub_kernel;
    try add(a, &out, "model.encoder.subsampler.layers.0.weight", .{}, &.{ ch, 1, k, k });
    try add(a, &out, "model.encoder.subsampler.layers.0.bias", .{}, &.{ch});
    for (0..e.sub_layers - 1) |i| {
        try add(a, &out, "model.encoder.subsampler.layers.{d}.weight", .{2 + 3 * i}, &.{ ch, 1, k, k });
        try add(a, &out, "model.encoder.subsampler.layers.{d}.bias", .{2 + 3 * i}, &.{ch});
        try add(a, &out, "model.encoder.subsampler.layers.{d}.weight", .{3 + 3 * i}, &.{ ch, ch, 1, 1 });
        try add(a, &out, "model.encoder.subsampler.layers.{d}.bias", .{3 + 3 * i}, &.{ch});
    }
    try linear(a, &out, "model.encoder.subsampler.linear", e.hidden, ch * e.subWidth(), true);
    const h = e.hidden;
    const aw = e.attnWidth();
    for (0..e.layers) |l| {
        const p = try std.fmt.allocPrint(a, "model.encoder.layers.{d}", .{l});
        for ([_][]const u8{ "feed_forward1", "feed_forward2" }) |ff| {
            try linear(a, &out, try std.fmt.allocPrint(a, "{s}.{s}.gate_proj", .{ p, ff }), e.inter, h, e.mlp_bias);
            try linear(a, &out, try std.fmt.allocPrint(a, "{s}.{s}.up_proj", .{ p, ff }), e.inter, h, e.mlp_bias);
            try linear(a, &out, try std.fmt.allocPrint(a, "{s}.{s}.down_proj", .{ p, ff }), h, e.inter, e.mlp_bias);
        }
        for ([_][]const u8{ "q_proj", "k_proj", "v_proj" }) |proj|
            try linear(a, &out, try std.fmt.allocPrint(a, "{s}.self_attn.{s}", .{ p, proj }), aw, h, e.attention_bias);
        try linear(a, &out, try std.fmt.allocPrint(a, "{s}.self_attn.o_proj", .{p}), h, aw, true);
        try norm(a, &out, try std.fmt.allocPrint(a, "{s}.self_attn.q_norm", .{p}), e.head_dim);
        try norm(a, &out, try std.fmt.allocPrint(a, "{s}.self_attn.k_norm", .{p}), e.head_dim);
        try conv1d(a, &out, try std.fmt.allocPrint(a, "{s}.conv.pointwise_conv1", .{p}), 2 * h, h, 1, e.conv_bias);
        try conv1d(a, &out, try std.fmt.allocPrint(a, "{s}.conv.depthwise_conv", .{p}), h, 1, e.conv_kernel, e.conv_bias);
        for ([_][]const u8{ "weight", "bias", "running_mean", "running_var" }) |bn|
            try add(a, &out, "{s}.conv.norm.{s}", .{ p, bn }, &.{h});
        try conv1d(a, &out, try std.fmt.allocPrint(a, "{s}.conv.pointwise_conv2", .{p}), h, h, 1, e.conv_bias);
        for ([_][]const u8{ "norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2" }) |n|
            try norm(a, &out, try std.fmt.allocPrint(a, "{s}.{s}", .{ p, n }), h);
    }
    try norm(a, &out, "model.encoder.out_norm", h);
    const d = c.decoder;
    try add(a, &out, "model.decoder.embed_tokens.weight", .{}, &.{ d.vocab, d.hidden });
    for (0..d.layers) |l| {
        const p = try std.fmt.allocPrint(a, "model.decoder.layers.{d}", .{l});
        try linear(a, &out, try std.fmt.allocPrint(a, "{s}.self_attn.q_proj", .{p}), d.qWidth(), d.hidden, d.attention_bias);
        try linear(a, &out, try std.fmt.allocPrint(a, "{s}.self_attn.k_proj", .{p}), d.kvWidth(), d.hidden, d.attention_bias);
        try linear(a, &out, try std.fmt.allocPrint(a, "{s}.self_attn.v_proj", .{p}), d.kvWidth(), d.hidden, d.attention_bias);
        try linear(a, &out, try std.fmt.allocPrint(a, "{s}.self_attn.o_proj", .{p}), d.hidden, d.qWidth(), d.attention_bias);
        try norm(a, &out, try std.fmt.allocPrint(a, "{s}.self_attn.q_norm", .{p}), d.head_dim);
        try norm(a, &out, try std.fmt.allocPrint(a, "{s}.self_attn.k_norm", .{p}), d.head_dim);
        for ([_][]const u8{ "q_proj", "k_proj", "v_proj" }) |proj|
            try linear(a, &out, try std.fmt.allocPrint(a, "{s}.encoder_attn.{s}", .{ p, proj }), d.qWidth(), d.hidden, d.attention_bias);
        try linear(a, &out, try std.fmt.allocPrint(a, "{s}.encoder_attn.o_proj", .{p}), d.hidden, d.qWidth(), d.attention_bias);
        try norm(a, &out, try std.fmt.allocPrint(a, "{s}.encoder_attn.q_norm", .{p}), d.head_dim);
        try norm(a, &out, try std.fmt.allocPrint(a, "{s}.encoder_attn.k_norm", .{p}), d.head_dim);
        try linear(a, &out, try std.fmt.allocPrint(a, "{s}.mlp.gate_proj", .{p}), d.inter, d.hidden, d.mlp_bias);
        try linear(a, &out, try std.fmt.allocPrint(a, "{s}.mlp.up_proj", .{p}), d.inter, d.hidden, d.mlp_bias);
        try linear(a, &out, try std.fmt.allocPrint(a, "{s}.mlp.down_proj", .{p}), d.hidden, d.inter, d.mlp_bias);
        for ([_][]const u8{ "input_layernorm", "post_attention_layernorm", "final_layernorm" }) |n|
            try norm(a, &out, try std.fmt.allocPrint(a, "{s}.{s}", .{ p, n }), d.hidden);
    }
    try norm(a, &out, "model.decoder.norm", d.hidden);
    try linear(a, &out, "model.multi_modal_projector.linear", d.hidden, h, false);
    if (!c.tie) try linear(a, &out, "proj_out", d.vocab, d.hidden, false);
    try alignment(a, &out, c);
    return out.toOwnedSlice(a);
}

fn alignment(a: std.mem.Allocator, out: *List, c: Config) !void {
    const al = c.alignment;
    const h = c.encoder.hidden;
    const w = al.hidden;
    try conv1d(a, out, try std.fmt.allocPrint(a, "alignment_head.word_timestamp_head.{d}", .{al.timestamp_layer}), al.vocab, h, 1, true);
    try linear(a, out, "alignment_head.projector.encoder_projection", w, h, true);
    try add(a, out, "alignment_head.projector.subframe_embeddings", .{}, &.{ c.encoder.sub_factor, w });
    try conv1d(a, out, "alignment_head.projector.mel_projection", w, c.encoder.mels, 5, true);
    for (0..al.blocks) |b| {
        const p = try std.fmt.allocPrint(a, "alignment_head.word_boundary_head.blocks.{d}", .{b});
        try add(a, out, "{s}.norm.weight", .{p}, &.{w});
        try add(a, out, "{s}.norm.bias", .{p}, &.{w});
        try conv1d(a, out, try std.fmt.allocPrint(a, "{s}.conv", .{p}), w, w, al.kernel, true);
        try conv1d(a, out, try std.fmt.allocPrint(a, "{s}.pointwise_conv", .{p}), w, w, 1, true);
    }
    try conv1d(a, out, "alignment_head.word_boundary_head.classifier", 2, w, 1, true);
}

/// The stored parameter count the specs imply (the Hub's safetensors total less the featurizer's).
pub fn params(list: []const Spec) u64 {
    var n: u64 = 0;
    for (list) |s| n += s.elems();
    return n;
}

pub fn find(list: []const Spec, name: []const u8) ?Spec {
    for (list) |s| if (std.mem.eql(u8, s.name, name)) return s;
    return null;
}

/// Why `check` refused, naming the tensor.
pub const Problem = struct {
    bytes: [256]u8 = undefined,
    len: usize = 0,

    pub fn text(p: *const Problem) []const u8 {
        return p.bytes[0..p.len];
    }
};

fn refuse(p: *Problem, e: Error, comptime fmt: []const u8, args: anytype) Error {
    var w: std.Io.Writer = .fixed(&p.bytes);
    w.print(fmt, args) catch {};
    p.len = w.end;
    return e;
}

/// Header names against the specs: none missing or extra, each BF16 at its shape (a tied proj_out.weight allowed).
pub fn check(list: []const Spec, c: Config, names: []const []const u8, entries: []const Entry, p: *Problem) Error!void {
    std.debug.assert(names.len == entries.len);
    for (names, entries) |name, e| {
        if (std.mem.startsWith(u8, name, ignored_prefix)) continue;
        if (std.mem.endsWith(u8, name, batches_suffix) and std.mem.indexOf(u8, name, ".conv.norm") != null) {
            if (!e.i64_scalar) return refuse(p, error.BadDtype, "{s}: a BatchNorm step counter must be an I64 scalar", .{name});
            continue;
        }
        const want = find(list, name) orelse blk: {
            if (c.tie and std.mem.eql(u8, name, "proj_out.weight")) break :blk Spec{ .name = name, .rank = 2, .shape = .{ c.decoder.vocab, c.decoder.hidden, 1, 1 } };
            return refuse(p, error.ExtraTensor, "{s}: not a tensor this config implies", .{name});
        };
        if (!e.bf16) return refuse(p, error.BadDtype, "{s}: stored in another dtype, the release stores BF16", .{name});
        if (e.rank != want.rank or !std.mem.eql(usize, e.shape[0..e.rank], want.shape[0..want.rank]))
            return refuse(p, error.BadShape, "{s}: shape {any}, the config implies {any}", .{ name, e.shape[0..e.rank], want.shape[0..want.rank] });
    }
    outer: for (list) |s| {
        for (names) |name| if (std.mem.eql(u8, name, s.name)) continue :outer;
        return refuse(p, error.MissingTensor, "{s}: missing from the checkpoint", .{s.name});
    }
}
