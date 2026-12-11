//! The synthetic round trip: fixture safetensors, strict load, encoder and TDT decode.
const std = @import("std");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const fixture = @import("fixture.zig");
const frontend = @import("frontend.zig");
const enc = @import("encoder.zig");
const pred = @import("prediction.zig");
const joint = @import("joint.zig");
const dec = @import("decode.zig");
const t = std.testing;

fn load(a: std.mem.Allocator, c: cfg.Config, opts: fixture.Opts, report: ?*wts.Report) !wts.Weights {
    const image = try fixture.image(a, c, opts);
    defer a.free(image);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = image });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);
    return wts.Weights.load(a, t.io, dir, c, report);
}

fn melRows(a: std.mem.Allocator, c: cfg.Config, frames: usize) ![]f32 {
    const mel = try a.alloc(f32, frames * c.encoder.mels);
    for (mel, 0..) |*v, i| v.* = @floatCast(0.3 * @sin(@as(f64, @floatFromInt(i)) * 0.031) + 0.1);
    return mel;
}

test "round trip: fixture loads, encodes deterministically and decodes" {
    const a = t.allocator;
    const c = fixture.tinyConfig();
    var w = try load(a, c, .{}, null);
    defer w.deinit();
    try t.expectEqual(c.encoder.layers, w.layers.len);
    try t.expectEqual(c.vocab * c.decoder_hidden, w.pred.embed.len);
    for (w.pred.embed[c.blank * c.decoder_hidden ..][0..c.decoder_hidden]) |v| try t.expectEqual(@as(f32, 0), v);
    try t.expectEqual(c.vocab + c.durations.len, w.joint.head_b.len);
    const mel = try melRows(a, c, 50);
    defer a.free(mel);
    var e = enc.Encoder.init(a, c, &w);
    const x1 = try e.encode(mel, 50, 50);
    defer a.free(x1);
    try t.expectEqual(enc.outputLength(50) * c.encoder.d, x1.len);
    for (x1) |v| try t.expect(std.math.isFinite(v));
    const x2 = try e.encode(mel, 50, 50);
    defer a.free(x2);
    try t.expectEqualSlices(f32, x1, x2);
    var p = try pred.Prediction.init(a, c, &w.pred);
    defer p.deinit();
    var j = joint.Joint.init(c, &w.joint);
    var r = try dec.decode(a, c, &j, &p, x1, enc.outputLength(50));
    defer r.deinit(a);
    try t.expect(r.tokens.len <= 50 * c.max_symbols);
    try t.expect(r.steps.len > 0);
    for (r.steps) |s| {
        try t.expect(std.math.isFinite(s.token_margin));
        try t.expect(std.math.isFinite(s.duration_margin));
    }
}

test "weights: real NVIDIA NeMo tensor names load" {
    const a = t.allocator;
    const c = fixture.tinyConfig();
    var w = try load(a, c, .{}, null);
    defer w.deinit();
    try t.expectEqual(c.encoder.d * c.encoder.d, w.layers[0].q.len);
    try t.expectEqual(c.encoder.heads * c.encoder.headDim(), w.layers[0].bias_u.len);
}

test "round trip: padded tail frames cannot change valid encoder rows" {
    const a = t.allocator;
    const c = fixture.tinyConfig();
    var w = try load(a, c, .{}, null);
    defer w.deinit();
    const frames = 50;
    const valid = 17;
    const mel = try melRows(a, c, frames);
    defer a.free(mel);
    const loud = try a.dupe(f32, mel);
    defer a.free(loud);
    for (valid..frames) |row| @memset(loud[row * c.encoder.mels ..][0..c.encoder.mels], 1e6);
    var e = enc.Encoder.init(a, c, &w);
    const x1 = try e.encode(mel, frames, valid);
    defer a.free(x1);
    const x2 = try e.encode(loud, frames, valid);
    defer a.free(x2);
    const rows = enc.outputLength(valid) * c.encoder.d;
    try t.expectEqualSlices(f32, x1[0..rows], x2[0..rows]);
    for (x1[rows..]) |v| try t.expectEqual(@as(f32, 0), v);
}

test "round trip: a BF16 tensor is refused by name" {
    const a = t.allocator;
    const c = fixture.tinyConfig();
    var report: wts.Report = .{};
    try t.expectError(error.UnsupportedWeightDType, load(a, c, .{ .bf16 = "encoder.layers.0.self_attn.linear_q.weight" }, &report));
    try t.expectEqualStrings("encoder.layers.0.self_attn.linear_q.weight", report.name());
}

test "round trip: a wrong shape and a missing tensor are refused by name" {
    const a = t.allocator;
    const c = fixture.tinyConfig();
    var report: wts.Report = .{};
    try t.expectError(error.WeightShapeMismatch, load(a, c, .{ .wrong_shape = "joint.enc.weight" }, &report));
    try t.expectEqualStrings("joint.enc.weight", report.name());
    try t.expectError(error.MissingWeight, load(a, c, .{ .omit = "joint.joint_net.2.weight" }, &report));
    try t.expectEqualStrings("joint.joint_net.2.weight", report.name());
}

test "frontend: 16 kHz PCM through the shared mel rows, the encoder and TDT" {
    const a = t.allocator;
    const c = fixture.tinyConfig();
    var w = try load(a, c, .{}, null);
    defer w.deinit();
    const samples = try a.alloc(f32, 8000);
    defer a.free(samples);
    for (samples, 0..) |*v, i| v.* = @floatCast(0.4 * @sin(2.0 * std.math.pi * 300.0 * @as(f64, @floatFromInt(i)) / 16000.0));
    var f = try frontend.features(a, samples);
    defer f.deinit(a);
    try t.expectEqual(@as(usize, 50), f.frames);
    var e = enc.Encoder.init(a, c, &w);
    const x = try e.encode(f.data, f.frames, f.frames);
    defer a.free(x);
    var p = try pred.Prediction.init(a, c, &w.pred);
    defer p.deinit();
    var j = joint.Joint.init(c, &w.joint);
    var r = try dec.decode(a, c, &j, &p, x, enc.outputLength(f.frames));
    defer r.deinit(a);
    try t.expect(r.tokens.len <= f.frames * c.max_symbols);
    for (x) |v| try t.expect(std.math.isFinite(v));
}
