//! A tiny complete Parakeet-TDT safetensors fixture and its named negative controls.
const std = @import("std");
const cfg = @import("config.zig");
const Config = cfg.Config;

pub const Opts = struct {
    omit: ?[]const u8 = null,
    bf16: ?[]const u8 = null,
    wrong_shape: ?[]const u8 = null,
};

pub fn tinyConfig() Config {
    return .{
        .encoder = .{ .d = 8, .layers = 2, .heads = 2, .ffn = 32, .conv_kernel = 3, .channels = 4, .subsampling = 8, .mels = 128, .max_positions = 64 },
        .decoder_hidden = 8,
        .decoder_layers = 2,
        .joint_hidden = 8,
        .vocab = 8,
        .blank = 7,
        .durations = cfg.Durations.init(&.{ 0, 1, 2, 3, 4 }) catch unreachable,
        .max_symbols = 3,
    };
}

const Fill = enum { noise, one, zero, variance };
const Spec = struct { name: []const u8, shape: []const usize, fill: Fill, zero_from: usize = std.math.maxInt(usize) };

pub fn image(gpa: std.mem.Allocator, c: Config, opts: Opts) ![]u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var specs: std.ArrayListUnmanaged(Spec) = .empty;
    defer specs.deinit(a);
    try build(a, &specs, c);
    var header: std.ArrayListUnmanaged(u8) = .empty;
    defer header.deinit(a);
    var data: std.ArrayListUnmanaged(u8) = .empty;
    defer data.deinit(a);
    var off: usize = 0;
    try header.appendSlice(a, "{\"__metadata__\":{\"format\":\"pt\"}");
    for (specs.items) |s| {
        if (opts.omit) |name| if (std.mem.eql(u8, name, s.name)) continue;
        const bf = if (opts.bf16) |name| std.mem.eql(u8, name, s.name) else false;
        var one: [1]usize = undefined;
        var shape = s.shape;
        const wrong = if (opts.wrong_shape) |name| std.mem.eql(u8, name, s.name) else false;
        var n = product(shape);
        if (wrong) {
            n += 1;
            one[0] = n;
            shape = &one;
        }
        const unit: usize = if (bf) @sizeOf(u16) else @sizeOf(f32);
        const size = n * unit;
        try header.print(a, ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ s.name, if (bf) "BF16" else "F32" });
        for (shape, 0..) |dim, i| {
            if (i > 0) try header.append(a, ',');
            try header.print(a, "{d}", .{dim});
        }
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + size });
        const seed = std.hash.Wyhash.hash(0, s.name);
        for (0..n) |i| {
            const v = if (i >= s.zero_from) 0 else value(s.fill, seed, i);
            if (bf) {
                const bits: u16 = @bitCast(@as(f16, @floatCast(v)));
                var raw: [2]u8 = undefined;
                std.mem.writeInt(u16, &raw, bits, .little);
                try data.appendSlice(a, &raw);
            } else {
                var raw: [4]u8 = undefined;
                std.mem.writeInt(u32, &raw, @bitCast(v), .little);
                try data.appendSlice(a, &raw);
            }
        }
        off += size;
    }
    try header.append(a, '}');
    while (header.items.len % 8 != 0) try header.append(a, ' ');
    var len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_bytes, header.items.len, .little);
    const total = 8 + header.items.len + data.items.len;
    const buf = try gpa.alloc(u8, total);
    @memcpy(buf[0..8], &len_bytes);
    @memcpy(buf[8 .. 8 + header.items.len], header.items);
    @memcpy(buf[8 + header.items.len ..], data.items);
    return buf;
}

fn product(shape: []const usize) usize {
    var n: usize = 1;
    for (shape) |d| n *= d;
    return n;
}

fn value(f: Fill, seed: usize, i: usize) f32 {
    return switch (f) {
        .one => 1,
        .zero => 0,
        .variance => 1.0 + 0.01 * @as(f32, @floatFromInt(i % 3)),
        .noise => blk: {
            const x = @as(f64, @floatFromInt((seed +% i *% 2654435761) % 100000)) / 15915.0;
            break :blk @floatCast(0.05 * @sin(x));
        },
    };
}

fn add(specs: *std.ArrayListUnmanaged(Spec), a: std.mem.Allocator, name: []const u8, shape: []const usize, fill: Fill) !void {
    try specs.append(a, .{ .name = name, .shape = try a.dupe(usize, shape), .fill = fill });
}

fn addEmbed(specs: *std.ArrayListUnmanaged(Spec), a: std.mem.Allocator, name: []const u8, shape: []const usize, blank: usize, width: usize) !void {
    try specs.append(a, .{ .name = name, .shape = try a.dupe(usize, shape), .fill = .noise, .zero_from = blank * width });
}

fn addf(specs: *std.ArrayListUnmanaged(Spec), a: std.mem.Allocator, comptime fmt: []const u8, args: anytype, shape: []const usize, fill: Fill) !void {
    try add(specs, a, try std.fmt.allocPrint(a, fmt, args), shape, fill);
}

fn build(a: std.mem.Allocator, specs: *std.ArrayListUnmanaged(Spec), c: Config) !void {
    const d = c.encoder.d;
    const e = c.encoder;
    const ch = e.channels;
    const row = e.subsampledMels();
    try add(specs, a, "encoder.pre_encode.conv.0.weight", &.{ ch, 1, 3, 3 }, .noise);
    try add(specs, a, "encoder.pre_encode.conv.0.bias", &.{ch}, .noise);
    try add(specs, a, "encoder.pre_encode.conv.2.weight", &.{ ch, 1, 3, 3 }, .noise);
    try add(specs, a, "encoder.pre_encode.conv.2.bias", &.{ch}, .noise);
    try add(specs, a, "encoder.pre_encode.conv.3.weight", &.{ ch, ch, 1, 1 }, .noise);
    try add(specs, a, "encoder.pre_encode.conv.3.bias", &.{ch}, .noise);
    try add(specs, a, "encoder.pre_encode.conv.5.weight", &.{ ch, 1, 3, 3 }, .noise);
    try add(specs, a, "encoder.pre_encode.conv.5.bias", &.{ch}, .noise);
    try add(specs, a, "encoder.pre_encode.conv.6.weight", &.{ ch, ch, 1, 1 }, .noise);
    try add(specs, a, "encoder.pre_encode.conv.6.bias", &.{ch}, .noise);
    try add(specs, a, "encoder.pre_encode.out.weight", &.{ d, ch * row }, .noise);
    try add(specs, a, "encoder.pre_encode.out.bias", &.{d}, .zero);
    for (0..e.layers) |i| {
        for ([_][]const u8{ "norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out" }) |n| {
            try addf(specs, a, "encoder.layers.{d}.{s}.weight", .{ i, n }, &.{d}, .one);
            try addf(specs, a, "encoder.layers.{d}.{s}.bias", .{ i, n }, &.{d}, .zero);
        }
        try addf(specs, a, "encoder.layers.{d}.feed_forward1.linear1.weight", .{i}, &.{ e.ffn, d }, .noise);
        try addf(specs, a, "encoder.layers.{d}.feed_forward1.linear2.weight", .{i}, &.{ d, e.ffn }, .noise);
        try addf(specs, a, "encoder.layers.{d}.feed_forward2.linear1.weight", .{i}, &.{ e.ffn, d }, .noise);
        try addf(specs, a, "encoder.layers.{d}.feed_forward2.linear2.weight", .{i}, &.{ d, e.ffn }, .noise);
        for ([_][]const u8{ "linear_q", "linear_k", "linear_v", "linear_out", "linear_pos" }) |n| {
            try addf(specs, a, "encoder.layers.{d}.self_attn.{s}.weight", .{ i, n }, &.{ d, d }, .noise);
        }
        try addf(specs, a, "encoder.layers.{d}.self_attn.pos_bias_u", .{i}, &.{ e.heads, e.headDim() }, .noise);
        try addf(specs, a, "encoder.layers.{d}.self_attn.pos_bias_v", .{i}, &.{ e.heads, e.headDim() }, .noise);
        try addf(specs, a, "encoder.layers.{d}.conv.pointwise_conv1.weight", .{i}, &.{ 2 * d, d, 1 }, .noise);
        try addf(specs, a, "encoder.layers.{d}.conv.depthwise_conv.weight", .{i}, &.{ d, 1, e.conv_kernel }, .noise);
        try addf(specs, a, "encoder.layers.{d}.conv.pointwise_conv2.weight", .{i}, &.{ d, d, 1 }, .noise);
        try addf(specs, a, "encoder.layers.{d}.conv.batch_norm.weight", .{i}, &.{d}, .one);
        try addf(specs, a, "encoder.layers.{d}.conv.batch_norm.bias", .{i}, &.{d}, .zero);
        try addf(specs, a, "encoder.layers.{d}.conv.batch_norm.running_mean", .{i}, &.{d}, .zero);
        try addf(specs, a, "encoder.layers.{d}.conv.batch_norm.running_var", .{i}, &.{d}, .variance);
    }
    try addEmbed(specs, a, "decoder.prediction.embed.weight", &.{ c.vocab, c.decoder_hidden }, c.blank, c.decoder_hidden);
    for (0..2) |i| {
        try addf(specs, a, "decoder.prediction.dec_rnn.lstm.weight_ih_l{d}", .{i}, &.{ 4 * c.decoder_hidden, c.decoder_hidden }, .noise);
        try addf(specs, a, "decoder.prediction.dec_rnn.lstm.weight_hh_l{d}", .{i}, &.{ 4 * c.decoder_hidden, c.decoder_hidden }, .noise);
        try addf(specs, a, "decoder.prediction.dec_rnn.lstm.bias_ih_l{d}", .{i}, &.{4 * c.decoder_hidden}, .zero);
        try addf(specs, a, "decoder.prediction.dec_rnn.lstm.bias_hh_l{d}", .{i}, &.{4 * c.decoder_hidden}, .zero);
    }
    try add(specs, a, "joint.enc.weight", &.{ c.joint_hidden, d }, .noise);
    try add(specs, a, "joint.enc.bias", &.{c.joint_hidden}, .zero);
    try add(specs, a, "joint.pred.weight", &.{ c.joint_hidden, c.decoder_hidden }, .noise);
    try add(specs, a, "joint.pred.bias", &.{c.joint_hidden}, .zero);
    try add(specs, a, "joint.joint_net.2.weight", &.{ c.vocab + c.durations.len, c.joint_hidden }, .noise);
    try add(specs, a, "joint.joint_net.2.bias", &.{c.vocab + c.durations.len}, .zero);
}
