//! transformer.zig over a recording binding, pinning every kernel op order for prompt, forward and steps.
const std = @import("std");
const cfg = @import("config.zig");
const host = @import("host.zig");
const tf = @import("transformer.zig");

const pinned_calls = @embedFile("fixtures/transformer_calls.txt");

const Rec = struct {
    gpa: std.mem.Allocator,
    out: std.ArrayList(u8) = .empty,

    fn deinit(r: *Rec) void {
        r.out.deinit(r.gpa);
    }

    fn log(r: *Rec, comptime fmt: []const u8, args: anytype) !void {
        try r.out.print(r.gpa, fmt ++ "\n", args);
    }

    pub fn beginStep(r: *Rec) !void {
        try r.log("beginStep", .{});
    }

    pub fn endStep(r: *Rec) !void {
        try r.log("endStep", .{});
    }

    pub fn loadStream(r: *Rec, input: []const u16) !void {
        try r.log("loadStream len={d} first={d}", .{ input.len, input[0] });
    }

    pub fn saveStream(r: *Rec, out: []u16) !void {
        @memset(out, 77);
        try r.log("saveStream len={d}", .{out.len});
    }

    pub fn norm(r: *Rec, w: tf.NormWeight, rows: usize, m: ?tf.Modulated) !void {
        if (m) |v| {
            try r.log("norm {s} rows={d} mod={s}/{s}", .{ @tagName(w), rows, @tagName(v.scale), @tagName(v.shift) });
        } else {
            try r.log("norm {s} rows={d} mod=none", .{ @tagName(w), rows });
        }
    }

    pub fn linear(r: *Rec, src: tf.Slot, w: tf.Weight, dst: tf.Slot, rows: usize, n: usize, k: usize) !void {
        try r.log("linear {s}->{s} w={s} rows={d} n={d} k={d}", .{ @tagName(src), @tagName(dst), @tagName(w), rows, n, k });
    }

    pub fn linearBias(r: *Rec, src: tf.Slot, w: tf.BiasedWeight, dst: tf.Slot, rows: usize, n: usize, k: usize) !void {
        try r.log("linearBias {s}->{s} w={s} rows={d} n={d} k={d}", .{ @tagName(src), @tagName(dst), @tagName(w), rows, n, k });
    }

    pub fn jointAttend(r: *Rec, layer: usize, rows: usize) !void {
        try r.log("jointAttend layer={d} rows={d}", .{ layer, rows });
    }

    pub fn textAttend(r: *Rec, layer: usize, rows: usize) !void {
        try r.log("textAttend layer={d} rows={d}", .{ layer, rows });
    }

    pub fn gateAdd(r: *Rec, rows: usize, gate: host.Vector) !void {
        try r.log("gateAdd rows={d} gate={s}", .{ rows, @tagName(gate) });
    }

    pub fn situ(r: *Rec, hidden: tf.Slot, gate: tf.Slot, rows: usize, stride: usize) !void {
        try r.log("situ {s}/{s} rows={d} stride={d}", .{ @tagName(hidden), @tagName(gate), rows, stride });
    }
};

fn runTrace(gpa: std.mem.Allocator) ![]u8 {
    var rec: Rec = .{ .gpa = gpa };
    errdefer rec.deinit();
    try tf.promptPass(&rec, 3);
    try tf.forwardPass(&rec, 4, 7, 1);
    const R = 4;
    const N = 7;
    const kept = cfg.layers - 1;
    const total = (kept + 1) * N * cfg.hidden;
    const inputs = try gpa.alloc(u16, total);
    defer gpa.free(inputs);
    @memset(inputs, 11);
    const rows_out = try gpa.alloc(u16, total);
    defer gpa.free(rows_out);
    try tf.stepsPass(&rec, R, N, 1, inputs, rows_out);
    try std.testing.expectEqual(@as(u16, 77), rows_out[0]);
    const out = try rec.out.toOwnedSlice(gpa);
    rec.deinit();
    return out;
}

test "moss image transformer: call list matches pinned fixture" {
    const t = std.testing;
    const got = try runTrace(t.allocator);
    defer t.allocator.free(got);
    try t.expectEqualStrings(pinned_calls, got);
}

test "moss image transformer: validation refusals preserve exact error sets" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 2), try tf.validatePrompt(2 * cfg.context, 8));
    try t.expectError(error.PromptRows, tf.validatePrompt(0, 8));
    try t.expectError(error.PromptRows, tf.validatePrompt(cfg.context + 1, 8));
    try t.expectError(error.PromptTooLong, tf.validatePrompt(9 * cfg.context, 8));

    try tf.validateForward(4, 4 * cfg.channels, 4 * cfg.channels, null);
    try tf.validateForward(4, 4 * cfg.channels, 4 * cfg.channels, cfg.layers - 1);
    try t.expectError(error.LatentRows, tf.validateForward(4, 4 * cfg.channels - 1, 4 * cfg.channels, null));
    try t.expectError(error.LatentRows, tf.validateForward(4, 4 * cfg.channels, 4 * cfg.channels - 1, null));
    try t.expectError(error.BadSkipLayer, tf.validateForward(4, 4 * cfg.channels, 4 * cfg.channels, cfg.layers));

    const N = 4 + 3;
    const good = (cfg.layers + 1) * N * cfg.hidden;
    try t.expectEqual(cfg.layers, try tf.validateSteps(4, 3, 4 * cfg.channels, 4 * cfg.channels, null, good, good));
    const skipped = cfg.layers * N * cfg.hidden;
    try t.expectEqual(cfg.layers - 1, try tf.validateSteps(4, 3, 4 * cfg.channels, 4 * cfg.channels, 0, skipped, skipped));
    try t.expectError(error.StreamRows, tf.validateSteps(4, 3, 4 * cfg.channels, 4 * cfg.channels, 0, good, good));
    try t.expectError(error.StreamRows, tf.validateSteps(4, 3, 4 * cfg.channels, 4 * cfg.channels, null, good, good - 1));
}
