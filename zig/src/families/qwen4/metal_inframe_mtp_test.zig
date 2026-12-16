//! The in-frame MTP driver against a recording encoder and head: stage, barrier, serial and abort order.
const std = @import("std");
const mtp = @import("metal_inframe_mtp.zig");
const t = std.testing;

const Buffer = struct { id: usize };
const Pending = mtp.Pending(Buffer);
const Interleave = mtp.Interleave(Buffer);

/// One shared trace: 'S' a stage, 'B' a round barrier, 'E' a serial encode, 'A' an abort.
const Trace = struct {
    buf: [256]u8 = undefined,
    n: usize = 0,
    fn add(tr: *Trace, c: u8) void {
        tr.buf[tr.n] = c;
        tr.n += 1;
    }
    fn text(tr: *const Trace) []const u8 {
        return tr.buf[0..tr.n];
    }
    fn count(tr: *const Trace, c: u8) usize {
        return std.mem.count(u8, tr.text(), &.{c});
    }
};
const Enc = struct {
    trace: *Trace,
    pub fn barrier(e: Enc) void {
        e.trace.add('B');
    }
};
const Head = struct {
    trace: *Trace,
    stages: usize = 3,
    start_result: enum { yes, no, fail } = .yes,
    fail_stage: ?usize = null,
    fail_encode: bool = false,
    emitted: usize = 0,
    dst: ?struct { Buffer, usize } = null,
    fn of(p: *anyopaque) *Head {
        return @ptrCast(@alignCast(p));
    }
    fn encode(p: *anyopaque, b: Buffer, off: usize) anyerror!void {
        const hd = of(p);
        if (hd.fail_encode) return error.Encode;
        hd.dst = .{ b, off };
        hd.trace.add('E');
    }
    fn commit(_: *anyopaque) anyerror!void {}
    fn abort(p: *anyopaque) void {
        of(p).trace.add('A');
    }
    fn start(p: *anyopaque, b: Buffer, off: usize) anyerror!bool {
        const hd = of(p);
        hd.dst = .{ b, off };
        return switch (hd.start_result) {
            .yes => true,
            .no => false,
            .fail => error.Start,
        };
    }
    fn step(p: *anyopaque) anyerror!bool {
        const hd = of(p);
        if (hd.fail_stage) |f| if (f == hd.emitted) return error.Stage;
        hd.emitted += 1;
        hd.trace.add('S');
        return hd.emitted < hd.stages;
    }
    var ids: [4]u32 = undefined;
    var vals: [4]f32 = undefined;
    var ok: bool = false;
    fn pending(hd: *Head, interleaved: bool) Pending {
        return .{
            .ctx = hd,
            .encode = encode,
            .commit = commit,
            .abort = abort,
            .start_interleaved = if (interleaved) start else null,
            .step_interleaved = if (interleaved) step else null,
            .out_ids = &ids,
            .out_vals = &vals,
            .succeeded = &ok,
        };
    }
};

/// A round of `barriers` barriers driven through the interleave, as a fused DFlash2 round drives it.
fn round(pending: ?Pending, barriers: usize, tr: *Trace) !Interleave {
    var il = Interleave.start(pending, .{ .id = 9 }, 4096);
    errdefer il.abortIfLive();
    const enc: Enc = .{ .trace = tr };
    for (0..barriers) |_| try il.barrier(enc);
    try il.finish(enc);
    return il;
}

test "Qwen4 in-frame MTP: without a pending step the round keeps its barriers and nothing else" {
    var tr: Trace = .{};
    const il = try round(null, 5, &tr);
    try t.expectEqualStrings("BBBBB", tr.text());
    try t.expectEqual(Interleave.State.none, il.state);
}

test "Qwen4 in-frame MTP: a declined or absent interleave encodes serially once after the round, as before" {
    for ([_]bool{ false, true }) |interleaved| {
        var tr: Trace = .{};
        var hd: Head = .{ .trace = &tr, .start_result = .no };
        const il = try round(hd.pending(interleaved), 4, &tr);
        try t.expectEqualStrings("BBBBE", tr.text());
        try t.expect(il.encoded());
        try t.expectEqual(Buffer{ .id = 9 }, hd.dst.?[0]);
        try t.expectEqual(@as(usize, 4096), hd.dst.?[1]);
    }
}

test "Qwen4 in-frame MTP: stages ride the round's barriers, one per interval, and drain behind barriers of their own" {
    for (1..9) |stages| for (0..9) |barriers| {
        var tr: Trace = .{};
        var hd: Head = .{ .trace = &tr, .stages = stages };
        const il = try round(hd.pending(true), barriers, &tr);
        try t.expect(il.encoded());
        try t.expectEqual(stages, hd.emitted);
        try t.expectEqual(stages, tr.count('S'));
        try t.expectEqual(@max(stages, barriers), tr.count('B'));
        try t.expectEqual(@as(usize, 0), tr.count('E') + tr.count('A'));
        // every stage is closed by a barrier before the next stage or the round's end
        const s = tr.text();
        for (s, 0..) |c, i| if (c == 'S') {
            try t.expect(i + 1 < s.len);
            try t.expectEqual(@as(u8, 'B'), s[i + 1]);
        };
    };
}

test "Qwen4 in-frame MTP: a failed start aborts once and the round neither steps nor encodes serially" {
    var tr: Trace = .{};
    var hd: Head = .{ .trace = &tr, .start_result = .fail };
    const il = try round(hd.pending(true), 3, &tr);
    try t.expectEqualStrings("ABBB", tr.text());
    try t.expectEqual(Interleave.State.aborted, il.state);
    try t.expectEqual(@as(usize, 0), hd.emitted);
}

test "Qwen4 in-frame MTP: a failed stage or serial encode aborts exactly once" {
    for ([_]usize{ 0, 1, 4 }) |at| for ([_]usize{ 2, 6 }) |barriers| {
        var tr: Trace = .{};
        var hd: Head = .{ .trace = &tr, .stages = 5, .fail_stage = at };
        try t.expectError(error.Stage, round(hd.pending(true), barriers, &tr));
        try t.expectEqual(@as(usize, 1), tr.count('A'));
        try t.expectEqual(at, hd.emitted);
    };
    var tr: Trace = .{};
    var hd: Head = .{ .trace = &tr, .start_result = .no, .fail_encode = true };
    var il = try round(hd.pending(true), 2, &tr);
    try t.expectEqualStrings("BBA", tr.text());
    il.abortIfLive();
    try t.expectEqual(@as(usize, 1), tr.count('A'));
}

const Lane = struct { id: u8 };
const Slot = struct { id: u8 };
const Frame = mtp.InFrame(Lane, Slot);

test "Qwen4 in-frame MTP: an armed frame maps ring rows or contiguous positions and refuses oversized inputs" {
    var lane: Lane = .{ .id = 1 };
    var slot: Slot = .{ .id = 2 };
    var f: Frame = .{};
    try f.arm(&lane, &slot, 100, 4000, &.{ 3, 1, 7 }, &.{ 11, 12, 13 }, 2);
    try t.expectEqual(@as(u64, 4003), try f.position(0));
    try t.expectEqual(@as(u64, 4007), try f.position(2));
    try t.expectError(error.Qwen4InFrameRows, f.position(3));
    try t.expectEqualSlices(u32, &.{ 11, 12, 13 }, f.follow());
    try f.arm(&lane, &slot, 100, 4000, null, &.{ 5, 6 }, 0);
    try t.expectEqual(@as(u64, 101), try f.position(1));
    try t.expect(f.armed);
    f.disarm();
    try t.expectError(error.Qwen4InFrameRows, f.position(0));
    const long: [Frame.max_follow + 1]u32 = @splat(1);
    try t.expectError(error.Qwen4InFrameFollow, f.arm(&lane, &slot, 0, 0, null, &long, 0));
    try t.expect(!f.armed);
    try t.expectError(error.Qwen4InFrameFollow, f.arm(&lane, &slot, 0, 0, null, &.{}, 0));
    const rows: [Frame.max_rows + 1]u32 = @splat(0);
    try t.expectError(error.Qwen4InFrameRows, f.arm(&lane, &slot, 0, 0, &rows, long[0 .. Frame.max_rows + 1], 0));
    try t.expectError(error.Qwen4InFrameRows, f.arm(&lane, &slot, 0, 0, &.{ 1, 2 }, &.{1}, 0));
    try t.expectError(error.Qwen4InFrameRows, f.position(0));
    try t.expectEqual(@as(u64, std.math.maxInt(u64)), blk: {
        try f.arm(&lane, &slot, std.math.maxInt(u64), 0, null, &.{9}, 0);
        break :blk try f.position(0);
    });
    try f.arm(&lane, &slot, std.math.maxInt(u64), 0, null, &.{ 9, 9 }, 0);
    try t.expectError(error.Overflow, f.position(1));
}
