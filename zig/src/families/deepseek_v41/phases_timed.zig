//! Phase timers around the lanes' contract: a `Target` and a `Pass` that time their inner calls and pass them through.

const std = @import("std");
const lanes = @import("lanes");
const iface = @import("draft/iface.zig");
const ph = @import("phases.zig");

pub const TimedTarget = struct {
    inner: iface.Target,
    p: *ph.Phases,
    gpa: std.mem.Allocator,
    io: std.Io,
    /// rows of the last window not kept yet
    pending: usize = 0,

    pub fn target(t: *TimedTarget) iface.Target {
        return .{ .ptr = t, .vtable = if (t.inner.vtable.scored_prompt != null) &scored_vtable else &vtable };
    }

    const vtable: iface.Target.VTable = .{ .prefill = prefill, .window = window, .keep = keep, .taps = taps, .release = release, .admit = admit, .begin = begin, .piece = piece, .finish = finish, .tail = tail, .pieces = pieces, .replays = replays, .warm = warm, .images = images, .resumed = resumed, .first_mask = firstMask, .arm = arm };

    fn images(p: *anyopaque, slot: u32, list: []const lanes.stream.Image) anyerror!void {
        return self(p).inner.setImages(slot, list);
    }

    fn firstMask(p: *anyopaque, slot: u32, bits: []const u32) void {
        const inner = self(p).inner;
        if (inner.vtable.first_mask) |f| f(inner.ptr, slot, bits);
    }

    const scored_vtable: iface.Target.VTable = blk: {
        var v = vtable;
        v.scored_prompt = scoredPrompt;
        break :blk v;
    };

    fn scoredPrompt(p: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64, k: u8, row: *lanes.logprob.Row, finish_: bool) anyerror!u32 {
        const t = self(p);
        const tm = ph.start(t.p, .prefill);
        defer tm.stop();
        return t.inner.scoredPrompt(slot, ids, sampling, draw, k, row, finish_);
    }

    fn resumed(p: *anyopaque, slot: u32) u64 {
        return self(p).inner.resumedRows(slot);
    }

    fn admit(p: *anyopaque, slot: u32, max_new: u64) void {
        self(p).inner.admit(slot, max_new);
    }

    fn arm(p: *anyopaque, slot: u32, cut: ?iface.Target.Cut) void {
        self(p).inner.arm(slot, cut);
    }

    fn begin(p: *anyopaque, slot: u32, ids: []const u32) anyerror!iface.Target.Begun {
        const t = self(p);
        const tm = ph.start(t.p, .prefill);
        defer tm.stop();
        return t.inner.begin(slot, ids);
    }

    fn replays(p: *anyopaque, list: []const iface.Target.Final) anyerror!void {
        const t = self(p);
        const tm = ph.start(t.p, .prefill);
        defer tm.stop();
        return t.inner.runReplays(list);
    }

    fn pieces(p: *anyopaque, list: []const iface.Target.Piece) anyerror!void {
        const t = self(p);
        const tm = ph.start(t.p, .prefill);
        defer tm.stop();
        return t.inner.runPieces(list);
    }

    fn tail(p: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64) anyerror!?u32 {
        const t = self(p);
        const tm = ph.start(t.p, .prefill);
        defer tm.stop();
        return t.inner.tail(slot, ids, sampling, draw);
    }

    fn warm(p: *anyopaque, asks: []const iface.Warm) void {
        self(p).inner.warm(asks);
    }

    fn piece(p: *anyopaque, slot: u32, ids: []const u32, start: u64, end: u64, save: bool) anyerror!void {
        const t = self(p);
        const tm = ph.start(t.p, .prefill);
        defer tm.stop();
        return t.inner.piece(slot, ids, start, end, save);
    }

    fn finish(p: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64) anyerror!u32 {
        const t = self(p);
        const tm = ph.start(t.p, .prefill);
        defer tm.stop();
        return t.inner.finish(slot, ids, sampling, draw);
    }

    fn self(p: *anyopaque) *TimedTarget {
        return @ptrCast(@alignCast(p));
    }

    fn prefill(p: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64) anyerror!u32 {
        const t = self(p);
        const tm = ph.start(t.p, .prefill);
        defer tm.stop();
        return t.inner.prefill(slot, ids, sampling, draw);
    }

    fn window(p: *anyopaque, segments: []const iface.Segment, choices: [][]u32) anyerror!void {
        const t = self(p);
        if (t.pending > 0) t.p.round(t.gpa, t.io, t.pending);
        var rows: usize = 0;
        for (segments) |s| rows += s.tokens.len;
        t.pending = rows;
        const tm = ph.start(t.p, .window);
        defer tm.stop();
        return t.inner.window(segments, choices);
    }

    fn keep(p: *anyopaque, slot: u32, path: []const u32) anyerror!void {
        const t = self(p);
        {
            const tm = ph.start(t.p, .commit);
            defer tm.stop();
            try t.inner.keep(slot, path);
        }
        t.p.round(t.gpa, t.io, path.len);
        t.pending = 0;
    }

    fn taps(p: *anyopaque, slot: u32) iface.Taps {
        return self(p).inner.taps(slot);
    }

    fn release(p: *anyopaque, slot: u32) void {
        const t = self(p);
        t.inner.release(slot);
        t.pending = 0;
        t.p.flush(t.gpa, t.io);
    }
};

pub const TimedPass = struct {
    inner: iface.Pass,
    p: *ph.Phases,

    pub fn pass(t: *TimedPass) iface.Pass {
        return .{ .ptr = t, .vtable = if (t.inner.vtable.begin != null) &vtable_begin else &vtable };
    }

    const vtable: iface.Pass.VTable = .{ .ingest = ingest, .propose = propose, .reset = reset, .markov = markov };
    const vtable_begin: iface.Pass.VTable = .{ .ingest = ingest, .propose = propose, .reset = reset, .markov = markov, .begin = begin, .collect = collect, .arm = arm };

    fn self(p: *anyopaque) *TimedPass {
        return @ptrCast(@alignCast(p));
    }

    fn ingest(p: *anyopaque, slot: u32, start: u64, taps: iface.Taps, rows: []const u32) anyerror!void {
        const t = self(p);
        const tm = ph.start(t.p, .draft);
        defer tm.stop();
        return t.inner.ingest(slot, start, taps, rows);
    }

    fn propose(p: *anyopaque, asks: []const iface.Ask, out: []iface.Proposal) anyerror!void {
        const t = self(p);
        const tm = ph.start(t.p, .@"draft.pass");
        defer tm.stop();
        return t.inner.propose(asks, out);
    }

    /// The speculative pass as the inner pass gives it: launched under `spec`, collected under `draft.pass`.
    fn begin(p: *anyopaque, asks: []const iface.Ask) anyerror!void {
        const t = self(p);
        const tm = ph.start(t.p, .spec);
        defer tm.stop();
        const f = t.inner.vtable.begin orelse return error.NoBegin;
        return f(t.inner.ptr, asks);
    }

    fn collect(p: *anyopaque, out: []iface.Proposal) anyerror!void {
        const t = self(p);
        const tm = ph.start(t.p, .@"draft.pass");
        defer tm.stop();
        const f = t.inner.vtable.collect orelse return error.NoBegin;
        return f(t.inner.ptr, out);
    }

    fn reset(p: *anyopaque, slot: u32) void {
        self(p).inner.reset(slot);
    }

    fn arm(p: *anyopaque, slot: u32, start: u64, rows: u32, sampled: bool) void {
        const t = self(p);
        if (t.inner.vtable.arm) |f| f(t.inner.ptr, slot, start, rows, sampled);
    }

    fn markov(p: *anyopaque) ?@import("draft/dspark.zig").Markov {
        return self(p).inner.markov();
    }
};

test "TimedTarget forwards handoff arm callbacks and disarming across prefill" {
    const Stub = struct {
        armed: ?iface.Target.Cut = null,
        armed_slot: u32 = 99,
        cuts: u32 = 0,
        fn target(st: *@This()) iface.Target {
            return .{ .ptr = st, .vtable = &.{ .prefill = doPrefill, .window = doWindow, .keep = doKeep, .taps = doTaps, .release = doRelease, .arm = doArm } };
        }
        fn doPrefill(ptr: *anyopaque, _: u32, _: []const u32, _: ?lanes.Sampling, _: u64) anyerror!u32 {
            const st: *@This() = @ptrCast(@alignCast(ptr));
            if (st.armed) |c| {
                st.armed = null;
                c.run(c.ptr);
            }
            return 1;
        }
        fn doWindow(_: *anyopaque, _: []const iface.Segment, _: [][]u32) anyerror!void {}
        fn doKeep(_: *anyopaque, _: u32, _: []const u32) anyerror!void {}
        fn doTaps(_: *anyopaque, _: u32) iface.Taps {
            return .{ .address = 0, .rows = 0, .stride = 0 };
        }
        fn doRelease(_: *anyopaque, _: u32) void {}
        fn doArm(ptr: *anyopaque, slot: u32, cut: ?iface.Target.Cut) void {
            const st: *@This() = @ptrCast(@alignCast(ptr));
            st.armed_slot = slot;
            st.armed = cut;
        }
        fn hitCut(ptr: *anyopaque) void {
            const st: *@This() = @ptrCast(@alignCast(ptr));
            st.cuts += 1;
        }
    };
    var stub: Stub = .{};
    var phases: ph.Phases = .{ .mode = .wall, .t0 = 1 };
    var tt: TimedTarget = .{ .inner = stub.target(), .p = &phases, .gpa = std.testing.allocator, .io = std.testing.io };
    const tgt = tt.target();
    tgt.arm(2, .{ .ptr = &stub, .run = Stub.hitCut });
    try std.testing.expectEqual(@as(u32, 2), stub.armed_slot);
    try std.testing.expect(stub.armed != null);
    _ = try tgt.prefill(2, &.{ 1, 2 }, null, 0);
    try std.testing.expectEqual(@as(u32, 1), stub.cuts);
    tgt.arm(2, .{ .ptr = &stub, .run = Stub.hitCut });
    tgt.arm(2, null);
    try std.testing.expect(stub.armed == null);
}

test "TimedTarget forwards begin, piece, finish, and piece-wise handoff arm cut" {
    const PieceStub = struct {
        armed: ?iface.Target.Cut = null,
        begun: bool = false,
        pieces_seen: u32 = 0,
        cuts: u32 = 0,
        fn target(st: *@This()) iface.Target {
            return .{ .ptr = st, .vtable = &.{ .prefill = doPrefill, .window = doWindow, .keep = doKeep, .taps = doTaps, .release = doRelease, .begin = doBegin, .piece = doPiece, .finish = doFinish, .arm = doArm } };
        }
        fn doPrefill(_: *anyopaque, _: u32, _: []const u32, _: ?lanes.Sampling, _: u64) anyerror!u32 {
            return 1;
        }
        fn doWindow(_: *anyopaque, _: []const iface.Segment, _: [][]u32) anyerror!void {}
        fn doKeep(_: *anyopaque, _: u32, _: []const u32) anyerror!void {}
        fn doTaps(_: *anyopaque, _: u32) iface.Taps {
            return .{ .address = 0, .rows = 0, .stride = 0 };
        }
        fn doRelease(_: *anyopaque, _: u32) void {}
        fn doBegin(ptr: *anyopaque, _: u32, _: []const u32) anyerror!iface.Target.Begun {
            const st: *@This() = @ptrCast(@alignCast(ptr));
            st.begun = true;
            st.armed = null;
            return .{};
        }
        fn doPiece(ptr: *anyopaque, _: u32, _: []const u32, _: u64, _: u64, _: bool) anyerror!void {
            const st: *@This() = @ptrCast(@alignCast(ptr));
            st.pieces_seen += 1;
        }
        fn doFinish(ptr: *anyopaque, _: u32, _: []const u32, _: ?lanes.Sampling, _: u64) anyerror!u32 {
            const st: *@This() = @ptrCast(@alignCast(ptr));
            if (st.armed) |c| {
                st.armed = null;
                c.run(c.ptr);
            }
            return 9;
        }
        fn doArm(ptr: *anyopaque, _: u32, cut: ?iface.Target.Cut) void {
            const st: *@This() = @ptrCast(@alignCast(ptr));
            st.armed = cut;
        }
        fn hitCut(ptr: *anyopaque) void {
            const st: *@This() = @ptrCast(@alignCast(ptr));
            st.cuts += 1;
        }
    };
    var stub: PieceStub = .{};
    var phases: ph.Phases = .{ .mode = .wall, .t0 = 1 };
    var tt: TimedTarget = .{ .inner = stub.target(), .p = &phases, .gpa = std.testing.allocator, .io = std.testing.io };
    const tgt = tt.target();
    _ = try tgt.begin(1, &.{ 10, 11, 12 });
    tgt.arm(1, .{ .ptr = &stub, .run = PieceStub.hitCut });
    try tgt.piece(1, &.{ 10, 11, 12 }, 0, 2, false);
    try std.testing.expectEqual(@as(u32, 0), stub.cuts);
    try std.testing.expectEqual(@as(u32, 9), try tgt.finish(1, &.{ 10, 11, 12 }, null, 0));
    try std.testing.expect(stub.begun);
    try std.testing.expectEqual(@as(u32, 1), stub.pieces_seen);
    try std.testing.expectEqual(@as(u32, 1), stub.cuts);
}
