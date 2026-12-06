//! Direct numerical checks: the joint writes only final logits and matches an f64 reference.
const std = @import("std");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const jm = @import("joint.zig");
const t = std.testing;

fn fill(seed: usize, n: usize, at: usize) f32 {
    const x = @as(f64, @floatFromInt((seed * 131 + at * 17) % 97)) / 97.0 - 0.5;
    return @floatCast(x * 0.2 + @as(f64, @floatFromInt(n % 3)) * 0.01);
}

fn reference(c: cfg.Config, w: *const wts.Joint, enc: []const f32, pred: []const f32, hidden: []f32, out: []f32) void {
    for (0..c.joint_hidden) |o| {
        var v: f64 = @as(f64, w.enc_b[o]) + @as(f64, w.pred_b[o]);
        for (0..c.encoder.d) |i| v += @as(f64, w.enc_w[o * c.encoder.d + i]) * @as(f64, enc[i]);
        for (0..c.decoder_hidden) |i| v += @as(f64, w.pred_w[o * c.decoder_hidden + i]) * @as(f64, pred[i]);
        hidden[o] = @floatCast(@max(v, 0));
    }
    for (0..jm.Joint.outputWidth(c)) |o| {
        var v: f64 = @as(f64, w.head_b[o]);
        for (0..c.joint_hidden) |i| v += @as(f64, w.head_w[o * c.joint_hidden + i]) * @as(f64, hidden[i]);
        out[o] = @floatCast(v);
    }
}

fn run(c: cfg.Config, alloc: std.mem.Allocator) !void {
    const d = c.encoder.d;
    var w: wts.Joint = undefined;
    w.enc_w = try alloc.alloc(f32, c.joint_hidden * d);
    w.enc_b = try alloc.alloc(f32, c.joint_hidden);
    w.pred_w = try alloc.alloc(f32, c.joint_hidden * c.decoder_hidden);
    w.pred_b = try alloc.alloc(f32, c.joint_hidden);
    w.head_w = try alloc.alloc(f32, jm.Joint.outputWidth(c) * c.joint_hidden);
    w.head_b = try alloc.alloc(f32, jm.Joint.outputWidth(c));
    defer {
        alloc.free(w.enc_w);
        alloc.free(w.enc_b);
        alloc.free(w.pred_w);
        alloc.free(w.pred_b);
        alloc.free(w.head_w);
        alloc.free(w.head_b);
    }
    for (w.enc_w, 0..) |*v, i| v.* = fill(1, i, i);
    for (w.enc_b, 0..) |*v, i| v.* = fill(2, i, i);
    for (w.pred_w, 0..) |*v, i| v.* = fill(3, i, i);
    for (w.pred_b, 0..) |*v, i| v.* = fill(4, i, i);
    for (w.head_w, 0..) |*v, i| v.* = fill(5, i, i);
    for (w.head_b, 0..) |*v, i| v.* = fill(6, i, i);
    const enc = try alloc.alloc(f32, d);
    defer alloc.free(enc);
    const pred = try alloc.alloc(f32, c.decoder_hidden);
    defer alloc.free(pred);
    for (enc, 0..) |*v, i| v.* = fill(7, i, i);
    for (pred, 0..) |*v, i| v.* = fill(8, i, i);
    const width = jm.Joint.outputWidth(c);
    const got = try alloc.alloc(f32, width);
    defer alloc.free(got);
    @memset(got, 0);
    const scratch = try alloc.alloc(f32, c.joint_hidden);
    defer alloc.free(scratch);
    var j = jm.Joint.init(c, &w);
    try j.logits(enc, pred, scratch, got);
    const hidden = try alloc.alloc(f32, c.joint_hidden);
    defer alloc.free(hidden);
    const want = try alloc.alloc(f32, width);
    defer alloc.free(want);
    reference(c, &w, enc, pred, hidden, want);
    for (got, want) |a, b| try t.expectApproxEqAbs(b, a, 2e-5);
    const small = try alloc.alloc(f32, width - 1);
    defer alloc.free(small);
    try t.expectError(error.JointBufferTooSmall, j.logits(enc, pred, scratch, small));
}

test "joint: width below and above hidden match the reference" {
    var c = cfg.Config.parakeetV3();
    c.encoder.d = 3;
    c.encoder.heads = 1;
    c.decoder_hidden = 4;
    c.joint_hidden = 8;
    c.vocab = 3;
    c.durations = cfg.Durations.init(&.{ 0, 1 }) catch unreachable;
    try run(c, t.allocator);
    c.joint_hidden = 3;
    c.vocab = 8;
    c.durations = cfg.Durations.init(&.{ 0, 1, 2, 3 }) catch unreachable;
    try run(c, t.allocator);
}
