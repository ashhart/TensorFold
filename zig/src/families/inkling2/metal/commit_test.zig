//! Recording-fake proof that submissions change only command-buffer ownership, never encoder operations.
const std = @import("std");
const commit = @import("commit.zig");

const Operation = struct { cb: usize, value: u16 };
const Event = union(enum) { op: Operation, end: usize, submit: usize, wait: usize };
const BufferRec = struct { ended: bool = false, committed: bool = false, fail: bool = false, waits: u8 = 0, releases: u8 = 0 };
const State = struct {
    buffers: [commit.max_pieces]BufferRec = @splat(.{}),
    used: usize = 0,
    events: [256]Event = undefined,
    n_events: usize = 0,

    fn event(s: *State, e: Event) void {
        s.events[s.n_events] = e;
        s.n_events += 1;
    }
};

const Fake = struct {
    pub const Queue = struct {
        state: *State,
        pub fn commandBuffer(q: Queue) CommandBuffer {
            const index = q.state.used;
            q.state.used += 1;
            return .{ .state = q.state, .index = index };
        }
    };
    pub const CommandBuffer = struct {
        state: *State,
        index: usize,
        pub fn compute(cb: CommandBuffer, _: enum { serial }) ComputeEncoder {
            return .{ .state = cb.state, .index = cb.index };
        }
        pub fn retain(cb: CommandBuffer) CommandBuffer {
            return cb;
        }
        pub fn commit(cb: CommandBuffer) void {
            std.debug.assert(cb.state.buffers[cb.index].ended and !cb.state.buffers[cb.index].committed);
            cb.state.buffers[cb.index].committed = true;
            cb.state.event(.{ .submit = cb.index });
        }
        pub fn wait(cb: CommandBuffer) void {
            cb.state.buffers[cb.index].waits += 1;
            cb.state.event(.{ .wait = cb.index });
        }
        pub fn failure(cb: CommandBuffer) ?[*:0]const u8 {
            return if (cb.state.buffers[cb.index].fail) "injected piece failure" else null;
        }
        pub fn release(cb: CommandBuffer) void {
            cb.state.buffers[cb.index].releases += 1;
        }
    };
    pub const ComputeEncoder = struct {
        state: *State,
        index: usize,
        pub fn op(e: ComputeEncoder, value: u16) void {
            e.state.event(.{ .op = .{ .cb = e.index, .value = value } });
        }
        pub fn end(e: ComputeEncoder) void {
            e.state.buffers[e.index].ended = true;
            e.state.event(.{ .end = e.index });
        }
    };
};

const tail = 48;

fn encodeForward(s: *State, piece: u8, fail_piece: ?usize) !?[*:0]const u8 {
    const q = Fake.Queue{ .state = s };
    var committed: commit.Set(Fake) = .{};
    var cb = q.commandBuffer();
    if (fail_piece != null and fail_piece.? == 0) s.buffers[cb.index].fail = true;
    var e = cb.compute(.serial);
    for (0..48) |i| {
        e.op(@intCast(i));
        if (commit.pieceBoundary(i, 48, piece)) {
            try commit.submit(Fake, &committed, &cb, &e, q, true);
            if (fail_piece != null and fail_piece.? == committed.len) s.buffers[cb.index].fail = true;
        }
    }
    e.op(tail);
    if (fail_piece != null and fail_piece.? == committed.len) s.buffers[cb.index].fail = true;
    try commit.submit(Fake, &committed, &cb, &e, q, false);
    return committed.wait();
}

fn expectClean(s: *const State) !void {
    for (s.buffers[0..s.used]) |b| {
        try std.testing.expect(b.ended and b.committed);
        try std.testing.expectEqual(@as(u8, 1), b.waits);
        try std.testing.expectEqual(@as(u8, 1), b.releases);
    }
}

fn opsIn(s: *const State, cb: usize) usize {
    var n: usize = 0;
    for (s.events[0..s.n_events]) |e| switch (e) {
        .op => |op| if (op.cb == cb) {
            n += 1;
        },
        else => {},
    };
    return n;
}

fn expectSameOperations(a: *const State, b: *const State) !void {
    var ai: usize = 0;
    var bi: usize = 0;
    while (true) {
        while (ai < a.n_events and a.events[ai] != .op) ai += 1;
        while (bi < b.n_events and b.events[bi] != .op) bi += 1;
        if (ai == a.n_events or bi == b.n_events) break;
        try std.testing.expectEqual(a.events[ai].op.value, b.events[bi].op.value);
        ai += 1;
        bi += 1;
    }
    try std.testing.expectEqual(ai == a.n_events, bi == b.n_events);
}

test "piece commits preserve the single encoder operation sequence and configured boundaries" {
    var single: State = .{};
    try std.testing.expect((try encodeForward(&single, 0, null)) == null);
    try expectClean(&single);
    try std.testing.expectEqual(@as(usize, 1), single.used);
    try std.testing.expectEqual(@as(usize, 49), opsIn(&single, 0));

    var pieces: State = .{};
    try std.testing.expect((try encodeForward(&pieces, 8, null)) == null);
    try expectClean(&pieces);
    try std.testing.expectEqual(@as(usize, 6), pieces.used);
    try expectSameOperations(&single, &pieces);
    for (0..6) |i| try std.testing.expectEqual(@as(usize, if (i == 5) 9 else 8), opsIn(&pieces, i));

    var last_submit: ?usize = null;
    var first_wait: ?usize = null;
    for (pieces.events[0..pieces.n_events], 0..) |e, i| switch (e) {
        .submit => last_submit = i,
        .wait => if (first_wait == null) {
            first_wait = i;
        },
        else => {},
    };
    try std.testing.expect(first_wait != null and last_submit != null and first_wait.? > last_submit.?);
}

test "supported cadences split 48 visits without a separate tail-only buffer" {
    for ([_]struct { piece: u8, count: usize }{ .{ .piece = 0, .count = 1 }, .{ .piece = 4, .count = 12 }, .{ .piece = 8, .count = 6 }, .{ .piece = 16, .count = 3 }, .{ .piece = 48, .count = 1 } }) |c| {
        var s: State = .{};
        try std.testing.expect((try encodeForward(&s, c.piece, null)) == null);
        try std.testing.expectEqual(c.count, s.used);
        try std.testing.expectEqual(c.count, commit.pieceCount(48, c.piece));
        try expectClean(&s);
    }
    for ([_]u8{ 1, 2, 12, 32, 49, 255 }) |bad| try std.testing.expectError(error.InvalidInkling2CommitVisits, commit.checkedVisits(bad));
}

test "a middle-piece failure is returned after every piece waits and releases" {
    var s: State = .{};
    const failure = try encodeForward(&s, 8, 2);
    try std.testing.expect(failure != null);
    try std.testing.expectEqualStrings("injected piece failure", std.mem.span(failure.?));
    try expectClean(&s);
}
