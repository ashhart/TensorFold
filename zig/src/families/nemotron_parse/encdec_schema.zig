//! transformers' NemotronParseForConditionalGeneration tensors for one admitted config, names and shapes.
const std = @import("std");
const st = @import("safetensors");
const Config = @import("encdec.zig").Config;

pub const vision = "model.encoder.";
pub const layer = vision ++ "encoder.layer.";
pub const projector = vision ++ "multi_modal_projector.";
pub const decoder = "model.decoder.";
pub const head = "lm_head.weight";
pub const Error = error{ MissingParseTensor, BadParseTensor, UnexpectedParseTensor, MixedParseDtype };

/// How a tensor may appear: always, or as LayerScale's rows, which transformers saves and NVIDIA's files lack.
pub const Need = enum { required, layer_scale };

/// Emit every tensor the forward reads, in a fixed order; names are borrowed only for the callback.
pub fn each(c: *const Config, sink: anytype) !void {
    const v = c.vision;
    const d = c.text.hidden;
    var buf: [160]u8 = undefined;
    var name_buf: [192]u8 = undefined;
    try sink.tensor(vision ++ "embeddings.patch_projection.weight", &.{ v.hidden, 3 * v.patch * v.patch }, .required);
    try sink.tensor(vision ++ "embeddings.position_embedding", &.{ 1, v.side * v.side, v.hidden }, .required);
    try sink.tensor(vision ++ "embeddings.cls_register_token", &.{ v.prefix(), v.hidden }, .required);
    for (0..v.layers) |i| {
        const stem = try std.fmt.bufPrint(&buf, layer ++ "{d}.", .{i});
        try norm(sink, stem, "norm1", v.hidden);
        for ([_][]const u8{ "attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.o_proj" }) |name|
            try linear(sink, stem, name, v.hidden, v.hidden);
        try norm(sink, stem, "norm2", v.hidden);
        try linear(sink, stem, "mlp.fc1", v.ffn, v.hidden);
        try linear(sink, stem, "mlp.fc2", v.hidden, v.ffn);
        for ([_][]const u8{ "layer_scale1.lambda1", "layer_scale2.lambda1" }) |name|
            try sink.tensor(try join(stem, name, "", &name_buf), &.{v.hidden}, .layer_scale);
    }
    try sink.tensor(projector ++ "conv1.weight", &.{ d, v.hidden, 1 }, .required);
    try sink.tensor(projector ++ "conv1.bias", &.{d}, .required);
    try sink.tensor(projector ++ "conv2.weight", &.{ d, d, 1, 4 }, .required);
    try linear(sink, projector, "sum_proj", d, v.summary_len * v.hidden);
    for ([_][]const u8{ "layer_norm1", "layer_norm2", "layer_norm3" }) |name| try norm(sink, projector, name, d);
    try sink.tensor(decoder ++ "embed_tokens.weight", &.{ c.text.vocab, d }, .required);
    try norm(sink, decoder, "layernorm_embedding", d);
    for (0..c.text.layers) |i| {
        const stem = try std.fmt.bufPrint(&buf, decoder ++ "layers.{d}.", .{i});
        for ([_][]const u8{ "self_attn", "encoder_attn" }) |attn| {
            for ([_][]const u8{ ".q_proj", ".k_proj", ".v_proj", ".out_proj" }) |proj| {
                var sub: [32]u8 = undefined;
                try linear(sink, stem, try std.fmt.bufPrint(&sub, "{s}{s}", .{ attn, proj }), d, d);
            }
        }
        for ([_][]const u8{ "self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm" }) |name|
            try norm(sink, stem, name, d);
        try linear(sink, stem, "fc1", c.text.ffn, d);
        try linear(sink, stem, "fc2", d, c.text.ffn);
    }
    try norm(sink, decoder, "layer_norm", d);
    if (!c.tied) try sink.tensor(head, &.{ c.text.vocab, d }, .required);
}

fn join(stem: []const u8, name: []const u8, end: []const u8, out: []u8) ![]const u8 {
    return std.fmt.bufPrint(out, "{s}{s}{s}", .{ stem, name, end });
}
fn norm(sink: anytype, stem: []const u8, name: []const u8, n: usize) !void {
    var out: [192]u8 = undefined;
    try sink.tensor(try join(stem, name, ".weight", &out), &.{n}, .required);
    try sink.tensor(try join(stem, name, ".bias", &out), &.{n}, .required);
}
fn linear(sink: anytype, stem: []const u8, name: []const u8, n: usize, k: usize) !void {
    var out: [192]u8 = undefined;
    try sink.tensor(try join(stem, name, ".weight", &out), &.{ n, k }, .required);
    try sink.tensor(try join(stem, name, ".bias", &out), &.{n}, .required);
}

/// Parameters the required tensors hold; NVIDIA's model cards count these plus RADIO's six conditioner values.
pub fn parameters(c: *const Config) u64 {
    var n: Count = .{};
    each(c, &n) catch unreachable; // a counting sink cannot fail
    return n.values;
}

const Count = struct {
    values: u64 = 0,
    tensors: usize = 0,
    fn tensor(s: *Count, _: []const u8, shape: []const usize, need: Need) !void {
        if (need != .required) return;
        var n: u64 = 1;
        for (shape) |x| n *= x;
        s.values += n;
        s.tensors += 1;
    }
};

pub fn requiredTensors(c: *const Config) usize {
    var n: Count = .{};
    each(c, &n) catch unreachable;
    return n.tensors;
}

/// transformers skips RADIO's input conditioner and summary indices on load; nothing else may be left over.
pub fn ignored(name: []const u8) bool {
    return std.mem.indexOf(u8, name, "input_conditioner.") != null or std.mem.endsWith(u8, name, "summary_idxs");
}

/// Exact names and shapes in one floating dtype; LayerScale rows come all or none, as transformers saves them.
pub fn validate(c: *const Config, header: *const st.Header) Error!st.DType {
    var check: Check = .{ .header = header };
    each(c, &check) catch |err| switch (err) {
        error.NoSpaceLeft => unreachable, // stems fit the fixed name buffers
        else => |e| return e,
    };
    if (check.scales != 0 and check.scales != 2 * c.vision.layers) return error.MissingParseTensor;
    var extra: usize = 0;
    for (header.keys()) |name| extra += @intFromBool(ignored(name));
    if (check.seen + extra != header.count()) return error.UnexpectedParseTensor;
    return check.dtype orelse error.MissingParseTensor;
}

const Check = struct {
    header: *const st.Header,
    seen: usize = 0,
    scales: usize = 0,
    dtype: ?st.DType = null,
    fn tensor(s: *Check, name: []const u8, shape: []const usize, need: Need) Error!void {
        const t = s.header.get(name) orelse return if (need == .required) error.MissingParseTensor else {};
        if (t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) return error.BadParseTensor;
        switch (t.dtype) {
            .f32, .bf16, .f16 => {},
            else => return error.BadParseTensor,
        }
        if (s.dtype) |d| if (d != t.dtype) return error.MixedParseDtype;
        s.dtype = t.dtype;
        s.seen += 1;
        s.scales += @intFromBool(need == .layer_scale);
    }
};
