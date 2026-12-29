//! Disaggregated CUDA stage window emitters: single-device stage ranges and TP=1/TP=2 front stage (layers 0..31).
const std = @import("std");
const block = @import("block.zig");
const calls = @import("block_calls.zig");
const moe = @import("block_moe.zig");
const Config = @import("config.zig").Config;
const stage = @import("stage_range.zig");

pub const StageBoundary = struct { residual: calls.Tensor, premix: calls.Tensor };
pub const StageWindow = struct {
    calls: []calls.Call,
    input: ?StageBoundary,
    output: StageBoundary,
    candidates: ?calls.Tensor,
};

/// Emit the single-device EXL3 window for one CUDA stage (`spark_a` or `spark_b`). Caller owns boundary transfers.
pub fn emitStage(a: std.mem.Allocator, c: *const Config, w: *const block.Widths, o: block.Options, rank: stage.Rank, n: i64, start: i64) !StageWindow {
    if (c.format != .exl3 or o.world != 1 or o.rank != 0 or o.taps or rank == .studio) return error.UnsupportedCudaStage;
    try stage.validate(c);
    const range = stage.ranges[@backingInt(rank)];
    var buf: [stage.front_end]u32 = undefined;
    const layers = buf[0 .. range.end - range.first];
    for (layers, range.first..) |*l, i| l.* = @intCast(i);
    var e = try block.initWindow(a, c, w, o, layers, n, start);
    e.o.short_idx_skip = false; // the next stage consumes the candidate blocks
    const input: ?StageBoundary = if (rank == .spark_a) null else try boundary(&e);
    try e.windowWith(layers, false, rank == .spark_a);
    // Finish the last FFN's post on the sender; the receiver's first attention uses site2 and sent pre coefficients.
    try moe.postOnly(&e, null);
    if (o.holdsDeferred(n)) calls.holdDeferred(e.out.items);
    const candidates = if (rank == .spark_b) (try e.buf("w.cand", .{}, .i32, &.{ n, c.candidate_blocks })).t else null;
    return .{ .calls = e.out.items, .input = input, .output = try boundary(&e), .candidates = candidates };
}

/// Emit the TP=1 or TP=2 front stage (layers 0..31) for 3-node EXL3 (CUDA front + Metal tail).
pub fn emitFront(a: std.mem.Allocator, c: *const Config, w: *const block.Widths, o: block.Options, n: i64, start: i64) !StageWindow {
    if (c.format != .exl3 or (o.world != 1 and o.world != 2) or o.rank >= o.world or o.taps) return error.UnsupportedCudaStage;
    try stage.validate(c);
    var layers: [stage.front_end]u32 = undefined;
    for (&layers, 0..) |*l, i| l.* = @intCast(i);
    var e = try block.initWindow(a, c, w, o, &layers, n, start);
    e.o.short_idx_skip = false; // the next stage consumes the candidate blocks
    try e.windowWith(&layers, false, true);
    // Finish layer 31's FFN post on the front stage so layer 32 starts at site2 with residual and premix.
    try moe.postOnly(&e, null);
    if (o.holdsDeferred(n)) calls.holdDeferred(e.out.items);
    const candidates = (try e.buf("w.cand", .{}, .i32, &.{ n, c.candidate_blocks })).t;
    return .{ .calls = e.out.items, .input = null, .output = try boundary(&e), .candidates = candidates };
}

fn boundary(e: *block.Emitter) !StageBoundary {
    return .{ .residual = (try e.streams()).t, .premix = (try e.buf("w.c{d}.pre", .{e.coef}, .f32, &.{ e.n, 4 })).t };
}
