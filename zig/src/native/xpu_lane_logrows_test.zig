//! Real lane calls over synthetic sequence-owned logits, without a device driver.
const std = @import("std");
const lanes = @import("lanes");
const be = lanes.backend;
const gpa = std.testing.allocator;
const V = 32;

const Fake = struct {
    pub const Sequence = struct { id: u32 = 0, pos: u32 = 0 };
    pub const Snapshot = struct { at: u32 };
    own: Sequence = .{},
    m: Sequence = .{},
    bound: ?*Sequence = null,
    max_len: usize = 1024,
    next: u32 = 1,
    rows: [16]u32 = @splat(0),
    fetches: usize = 0,
    copies: usize = 0,
    batches: usize = 0,
    pub const copy_only = true;

    pub fn timeRounds(_: *Fake, ms: []f64) !f64 {
        @memset(ms, 1);
        return 1;
    }
    pub fn vocab(_: *Fake) usize {
        return V;
    }
    pub fn newSeq(f: *Fake) !*Sequence {
        const s = try gpa.create(Sequence);
        s.* = .{ .id = f.next };
        f.next += 1;
        return s;
    }
    pub fn freeSeq(f: *Fake, s: *Sequence) void {
        if (s != &f.own) gpa.destroy(s);
    }
    pub fn bind(f: *Fake, s: *Sequence) void {
        f.bound = s;
        f.m = s.*;
    }
    pub fn reset(f: *Fake) !void {
        f.m.pos = 0;
    }
    pub fn sync(_: *Fake) !void {}
    pub fn snapRestore(_: *Fake, _: *Snapshot) !void {
        return error.UnexpectedSnapshot;
    }
    pub fn prefillSpan(f: *Fake, _: []const u32, _: usize, stop: usize, _: u32) !void {
        f.m.pos = @intCast(stop);
        f.rows[0] = f.m.id + 1;
        f.bound.?.* = f.m;
    }
    pub fn feed(_: *Fake, _: u32, _: bool) !void {
        return error.UnexpectedFeed;
    }
    pub fn prefillWindows(_: *Fake, _: []const u32, _: usize) !void {
        return error.UnexpectedPrefill;
    }
    pub fn argmax(f: *Fake) !u32 {
        return f.rows[0];
    }
    pub fn stepRow(f: *Fake, _: u32) !void {
        f.rows[0] = 9 + f.m.id;
    }
    pub fn verifyRows(f: *Fake, ids: []const u32) !void {
        try f.verifyMulti(&.{f.m.id}, &.{ids});
    }
    pub fn slotOf(_: *Fake, s: *Sequence) u32 {
        return s.id;
    }
    pub fn verifyMulti(f: *Fake, slots: []const u32, wins: []const []const u32) !void {
        f.batches += 1;
        var at: usize = 0;
        for (slots, wins) |slot, ids| for (ids, 0..) |_, i| {
            f.rows[at] = @intCast(2 + slot * 5 + i);
            at += 1;
        };
    }
    pub fn keepRows(_: *Fake, _: u32) !void {}
    pub fn draftKept(_: *Fake, _: []const u32, _: u32, _: usize, _: []u32) !usize {
        return 0;
    }
    pub fn draftFirst(_: *Fake, _: u32, _: usize, _: []u32) !usize {
        return 0;
    }
    pub fn rowTokens(f: *Fake, out: []i32) !void {
        for (out, f.rows[0..out.len]) |*o, t| o.* = @intCast(t);
    }
    fn logits(out: []f32, pick: u32) void {
        @memset(out, -4);
        out[pick] = 4;
    }
    pub fn fetchLogits(f: *Fake, out: []f32) !void {
        f.fetches += 1;
        logits(out, f.rows[0]);
    }
    pub fn rowLogits(f: *Fake, out: []f32) !void {
        f.copies += 1;
        for (0..out.len / V) |i| logits(out[i * V ..][0..V], f.rows[i]);
    }
};
const Spec = struct {
    pub const Engine = Fake;
    pub const logprobs = true;
    pub fn promptRows(_: *Fake) u32 {
        return 16;
    }
};
const Adapter = @import("xpu_lane.zig").Xpu(Spec);

fn stream(k: ?u8) !lanes.Stream {
    return lanes.Stream.init(gpa, .{ .id = "synthetic", .prompt = &.{ 1, 2 }, .max_new = 32, .logprobs = k });
}
const zeros: [15]u32 = @splat(0);
fn window(s: *lanes.Stream, n: usize) be.Window {
    return .{ .stream = s, .pending = 1, .held = 0, .tokens = zeros[0 .. n - 1], .parents = null, .positions = (&[_]u64{ 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18 })[0..n] };
}
fn expectRow(r: lanes.LogprobRow, pick: u32, k: u8) !void {
    try std.testing.expectEqual(pick, r.token);
    try std.testing.expectEqual(k, r.count);
    if (k > 0) try std.testing.expectEqual(pick, r.ids[0]);
    var raw: [V]f32 = undefined;
    Fake.logits(&raw, pick);
    const want = @import("xpu_logrow.zig").row(&raw, pick, k);
    try std.testing.expectEqual(want.logprob, r.logprob);
    try std.testing.expectEqualSlices(f32, want.logprobs[0..k], r.logprobs[0..k]);
}

test "draft sources: XPU lane first row survives rebind, cancel and reuse" {
    var f: Fake = .{};
    var b = try Adapter.init(gpa, &f);
    defer b.deinit();
    const api = b.backend();
    var a = try stream(2);
    defer a.deinit(gpa);
    var c = try stream(0);
    defer c.deinit(gpa);
    try api.vtable.prefill(api.ptr, &a);
    try api.vtable.prefill(api.ptr, &c); // leaves the other sequence's logits bound
    try expectRow(try api.vtable.first_row.?(api.ptr, &a), 1, 2);
    try expectRow(try api.vtable.first_row.?(api.ptr, &c), 2, 0);
    try std.testing.expectEqual(@as(usize, 2), f.fetches);
    try api.vtable.cancel_prefill.?(api.ptr, &a);
    api.vtable.release(api.ptr, &a);
    try std.testing.expectError(error.NoLogits, api.vtable.first_row.?(api.ptr, &a));
    f.own.id = 4;
    a.logprobs = null;
    try std.testing.expect(!try api.vtable.prefill_step.?(api.ptr, &a, 1));
    const Cancel = struct {
        fn check(_: *anyopaque) bool {
            return true;
        }
    };
    a.cancel_check = .{ .ptr = &f, .check = Cancel.check };
    try std.testing.expectError(error.Cancelled, api.vtable.prefill_step.?(api.ptr, &a, 1));
    try api.vtable.cancel_prefill.?(api.ptr, &a);
    api.vtable.release(api.ptr, &a);
    a.cancel_check = null;
    try api.vtable.prefill(api.ptr, &a); // the same stream key, now unlogged
    try std.testing.expectError(error.NoLogits, api.vtable.first_row.?(api.ptr, &a));
    try std.testing.expectEqual(@as(usize, 2), f.fetches);
    a.logprobs = 1;
    try api.vtable.prefill(api.ptr, &a);
    try expectRow(try api.vtable.first_row.?(api.ptr, &a), 5, 1);
}

test "draft sources: XPU lane serial one and several rows, including zero top" {
    var f: Fake = .{};
    var b = try Adapter.init(gpa, &f);
    defer b.deinit();
    try b.measure();
    const api = b.backend();
    var s = try stream(0);
    defer s.deinit(gpa);
    try api.vtable.prefill(api.ptr, &s);
    var picks: [3]u32 = undefined;
    var drafts: [2]u32 = undefined;
    var rows: [3]lanes.LogprobRow = undefined;
    var out = [_]be.Verified{.{ .sampled = picks[0..1], .drafts = &.{}, .rows = rows[0..1] }};
    try api.vtable.verify(api.ptr, &.{window(&s, 1)}, &out);
    try expectRow(rows[0], 9, 0);
    s.logprobs = 2;
    out[0] = .{ .sampled = &picks, .drafts = &drafts, .rows = &rows };
    try api.vtable.verify(api.ptr, &.{window(&s, 3)}, &out);
    for (rows, picks, 2..) |r, pick, want| {
        try std.testing.expectEqual(@as(u32, @intCast(want)), pick);
        try expectRow(r, pick, 2);
    }
    try std.testing.expectEqual(@as(usize, 1), f.copies);
}

test "draft sources: XPU lane mixed windows fetch each 16-row sub-batch at its own base" {
    var f: Fake = .{};
    var b = try Adapter.init(gpa, &f);
    defer b.deinit();
    try b.measure();
    b.streams = 4;
    const api = b.backend();
    var ss: [4]lanes.Stream = undefined;
    for (&ss, [_]?u8{ 2, null, 0, 3 }) |*s, k| s.* = try stream(k);
    defer for (&ss) |*s| s.deinit(gpa);
    for (&ss) |*s| try api.vtable.prefill(api.ptr, s);
    const widths = [_]usize{ 5, 6, 5, 3 }; // exactly 16 rows, then a second forward
    var wins: [4]be.Window = undefined;
    var outs: [4]be.Verified = undefined;
    var picks: [4][6]u32 = undefined;
    var drafts: [4][5]u32 = undefined;
    var rows: [4][6]lanes.LogprobRow = undefined;
    const sentinel: lanes.LogprobRow = .{ .token = 31, .logprob = -99 };
    for (&ss, widths, 0..) |*s, n, i| {
        wins[i] = window(s, n);
        @memset(&rows[i], sentinel);
        outs[i] = .{ .sampled = picks[i][0..n], .drafts = drafts[i][0 .. n - 1], .rows = rows[i][0..n] };
    }
    try api.vtable.verify(api.ptr, &wins, &outs);
    try std.testing.expectEqual(@as(usize, 2), f.batches);
    for (outs, 0..) |o, i| for (o.rows, o.sampled, 0..) |r, pick, j| {
        try std.testing.expectEqual(@as(u32, @intCast(2 + i * 5 + j)), pick);
        if (ss[i].logprobs) |k| try expectRow(r, pick, k) else try std.testing.expectEqual(sentinel.token, r.token);
    };
    try std.testing.expectEqual(@as(usize, 2), f.copies);
    for (&ss) |*s| s.logprobs = null;
    try api.vtable.verify(api.ptr, &wins, &outs);
    try std.testing.expectEqual(@as(usize, 2), f.copies); // unlogged sub-batches copy nothing
}

test "draft sources: XPU lane unsupported specialization needs no backend fields" {
    const Empty = struct {};
    const No = @import("xpu_lane_logrows.zig").Rows(Empty, false);
    var b: Empty = .{};
    var s = try stream(2);
    defer s.deinit(gpa);
    try std.testing.expect(No.first_row == null);
    try std.testing.expect((try No.capture(&b, &s, 0)) == null);
    try No.fetch(&b, &.{window(&s, 1)}, 1);
    var row = [_]lanes.LogprobRow{.{ .token = 31, .logprob = -99 }};
    var pick = [_]u32{0};
    No.write(&b, 0, window(&s, 1), .{ .sampled = &pick, .drafts = &.{}, .rows = &row });
    try std.testing.expectEqual(@as(u32, 31), row[0].token);
}
