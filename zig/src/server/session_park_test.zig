//! session park: the turn-boundary registry, its sealed records and the fail-closed resume check, engine faked.
const std = @import("std");
const park = @import("session_park.zig");
const t = std.testing;
const gpa = t.allocator;
const io = t.io;

const Ticket = struct { answered: bool = false, bytes: u64 = 0, dropped: bool = false };

/// Tickets the fake engine handed out, in order; `keeps` false: the engine keeps no states to park.
const Fake = struct {
    keeps: bool = true,
    answer_at_once: bool = true,
    bytes: u64 = 4096,
    tickets: [8]Ticket = @splat(.{}),
    used: usize = 0,
    parked: [8][16]u32 = undefined,
    lens: [8]usize = @splat(0),

    fn engine(f: *Fake) park.Engine {
        return .{ .ctx = f, .park = parkKey, .released = released, .drop = drop };
    }
    fn parkKey(ctx: *anyopaque, key: park.Key) ?*anyopaque {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        if (!f.keeps) return null;
        const tk = &f.tickets[f.used];
        tk.* = .{ .answered = f.answer_at_once, .bytes = f.bytes };
        @memcpy(f.parked[f.used][0..key.tokens.len], key.tokens);
        f.lens[f.used] = key.tokens.len;
        f.used += 1;
        return tk;
    }
    fn released(_: *anyopaque, ticket: *anyopaque) ?u64 {
        const tk: *Ticket = @ptrCast(@alignCast(ticket));
        return if (tk.answered) tk.bytes else null;
    }
    fn drop(_: *anyopaque, ticket: *anyopaque) void {
        const tk: *Ticket = @ptrCast(@alignCast(ticket));
        tk.dropped = true;
    }
};

const id_a: park.Identity = .{ .model = @splat(1), .layout = @splat(2) };
const turn1 = [_]u32{ 10, 11, 12, 13, 14 };
const turn2 = [_]u32{ 10, 11, 12, 13, 14, 20, 21, 22 };

fn idleOne(r: *park.Registry, f: *Fake, session: []const u8, finish: []const u8) !bool {
    return r.turnEnd(gpa, io, session, .{ .tokens = &turn1, .starts = &.{3}, .spans = &.{.{ 1, 2 }} }, finish, 1000, f.engine());
}

test "session park: only a tool call or a completed answer ends a turn" {
    try t.expectEqual(park.Boundary.tool_calls, park.boundary("tool_calls").?);
    try t.expectEqual(park.Boundary.stop, park.boundary("stop").?);
    for ([_][]const u8{ "length", "cancelled", "deadline", "content_filter", "", "STOP" }) |other|
        try t.expect(park.boundary(other) == null);
}

test "session park: an idle turn parks past its threshold and resumes after the exact prefix check" {
    var f: Fake = .{};
    var r: park.Registry = .{};
    defer r.deinit(gpa, f.engine());
    try t.expect(try idleOne(&r, &f, "agent-1", "tool_calls"));
    r.sweep(gpa, io, id_a, f.engine(), 1999, 1000, false);
    try t.expectEqual(@as(usize, 0), f.used);
    try t.expectEqual(@as(u64, 1), r.snapshot(io).idle_sessions);
    r.sweep(gpa, io, id_a, f.engine(), 2000, 1000, false);
    try t.expectEqual(@as(usize, 1), f.used);
    try t.expectEqualSlices(u32, &turn1, f.parked[0][0..f.lens[0]]);
    r.sweep(gpa, io, id_a, f.engine(), 2001, 1000, false);
    var c = r.snapshot(io);
    try t.expectEqual(@as(u64, 1), c.auto_parked);
    try t.expectEqual(@as(u64, 1), c.active_parked_sessions);
    try t.expectEqual(@as(u64, 4096), c.parked_bytes);
    try t.expectEqual(@as(u64, 0), c.idle_sessions);
    try t.expect(f.tickets[0].dropped);
    const got = r.admit(gpa, io, "agent-1", .{ .tokens = &turn2 }, id_a, f.engine());
    try t.expectEqual(@as(u32, turn1.len), got.restore);
    r.settle(io, true);
    c = r.snapshot(io);
    try t.expectEqual(@as(u64, 1), c.auto_resumed);
    try t.expectEqual(@as(u64, 0), c.auto_recomputed);
    try t.expectEqual(@as(u64, 0), c.active_parked_sessions);
    try t.expectEqual(@as(u64, 0), c.parked_bytes);
    try t.expect(r.admit(gpa, io, "agent-1", .{ .tokens = &turn2 }, id_a, f.engine()) == .none);
}

test "session park: other finishes, empty or long ids and empty keys are never tracked" {
    var f: Fake = .{};
    var r: park.Registry = .{};
    defer r.deinit(gpa, f.engine());
    try t.expect(!try idleOne(&r, &f, "agent-1", "length"));
    try t.expect(!try idleOne(&r, &f, "", "stop"));
    const long: [park.max_id_bytes + 1]u8 = @splat('x');
    try t.expect(!try idleOne(&r, &f, &long, "stop"));
    try t.expect(try idleOne(&r, &f, long[0..park.max_id_bytes], "stop"));
    try t.expect(!try r.turnEnd(gpa, io, "agent-2", .{ .tokens = &.{} }, "stop", 0, f.engine()));
    try t.expectEqual(@as(u64, 1), r.snapshot(io).idle_sessions);
    try t.expect(try idleOne(&r, &f, "agent-1", "stop"));
    try t.expect(!try idleOne(&r, &f, "agent-1", "length"));
    try t.expectEqual(@as(u64, 1), r.snapshot(io).idle_sessions);
}

test "session park: a turn that returns before its threshold finds its idle record and counts nothing" {
    var f: Fake = .{};
    var r: park.Registry = .{};
    defer r.deinit(gpa, f.engine());
    _ = try idleOne(&r, &f, "agent-1", "stop");
    r.sweep(gpa, io, id_a, f.engine(), 1500, 1000, false);
    try t.expect(r.admit(gpa, io, "agent-1", .{ .tokens = &turn2 }, id_a, f.engine()) == .idle);
    const c = r.snapshot(io);
    try t.expectEqual(@as(u64, 0), c.auto_parked + c.auto_resumed + c.auto_recomputed + c.idle_sessions);
    try t.expectEqual(@as(usize, 0), f.used);
}

test "session park: changed weights or KV layout refuse the resume and recompute" {
    for ([_]park.Identity{ .{ .model = @splat(9), .layout = @splat(2) }, .{ .model = @splat(1), .layout = @splat(3) } }) |now| {
        var f: Fake = .{};
        var r: park.Registry = .{};
        defer r.deinit(gpa, f.engine());
        _ = try idleOne(&r, &f, "agent-1", "tool_calls");
        r.sweep(gpa, io, id_a, f.engine(), 5000, 1000, false);
        try t.expectEqual(park.Miss.binding, r.admit(gpa, io, "agent-1", .{ .tokens = &turn2 }, now, f.engine()).recompute);
        const c = r.snapshot(io);
        try t.expectEqual(@as(u64, 1), c.auto_recomputed);
        try t.expectEqual(@as(u64, 1), c.miss_binding);
        try t.expectEqual(@as(u64, 0), c.auto_resumed + c.active_parked_sessions + c.parked_bytes);
    }
}

test "session park: an edited, shorter or retokenized prefix recomputes; a longer one restores only its own length" {
    const edited = [_]u32{ 10, 11, 99, 13, 14, 20 };
    const shorter = [_]u32{ 10, 11, 12, 13 };
    const cases = [_]struct { key: []const u32, want: park.Admission }{
        .{ .key = &edited, .want = .{ .recompute = .prefix } },
        .{ .key = &shorter, .want = .{ .recompute = .prefix } },
        .{ .key = &turn1, .want = .{ .restore = 5 } },
        .{ .key = &turn2, .want = .{ .restore = 5 } },
    };
    for (cases) |c| {
        var f: Fake = .{};
        var r: park.Registry = .{};
        defer r.deinit(gpa, f.engine());
        _ = try idleOne(&r, &f, "agent-1", "stop");
        r.sweep(gpa, io, id_a, f.engine(), 5000, 1000, false);
        const got = r.admit(gpa, io, "agent-1", .{ .tokens = c.key }, id_a, f.engine());
        try t.expectEqualDeep(c.want, got);
    }
}

test "session park: every flipped bit of a sealed record fails closed" {
    var f: Fake = .{};
    const at = park.slot("agent-1", null);
    const sealed = try park.seal(gpa, at, id_a, .{ .tokens = &turn1 });
    defer gpa.free(sealed);
    try t.expectEqual(@as(u32, 5), park.check(sealed, at, id_a, .{ .tokens = &turn2 }).restore);
    for (0..sealed.len * 8) |bit| {
        sealed[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        defer sealed[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        try t.expect(park.check(sealed, at, id_a, .{ .tokens = &turn2 }) == .recompute);
    }
    for (0..sealed.len) |cut| try t.expect(park.check(sealed[0..cut], at, id_a, .{ .tokens = &turn2 }) == .recompute);
    var r: park.Registry = .{};
    defer r.deinit(gpa, f.engine());
    _ = try idleOne(&r, &f, "agent-1", "stop");
    r.sweep(gpa, io, id_a, f.engine(), 5000, 1000, false);
    r.entries.values()[0].record.?[200] ^= 0x40;
    try t.expectEqual(park.Miss.corrupt, r.admit(gpa, io, "agent-1", .{ .tokens = &turn2 }, id_a, f.engine()).recompute);
    try t.expectEqual(@as(u64, 1), r.snapshot(io).miss_corrupt);
}

test "session park: one tenant's session id never reaches another tenant's parked record" {
    var f: Fake = .{};
    var r: park.Registry = .{};
    defer r.deinit(gpa, f.engine());
    _ = try r.turnEnd(gpa, io, "agent-1", .{ .tokens = &turn1, .salt = 7 }, "stop", 1000, f.engine());
    r.sweep(gpa, io, id_a, f.engine(), 5000, 1000, false);
    try t.expect(!std.mem.eql(u8, &park.slot("agent-1", 7), &park.slot("agent-1", 8)));
    try t.expect(!std.mem.eql(u8, &park.slot("agent-1", 0), &park.slot("agent-1", null)));
    try t.expect(r.admit(gpa, io, "agent-1", .{ .tokens = &turn2, .salt = 8 }, id_a, f.engine()) == .none);
    try t.expect(r.admit(gpa, io, "agent-1", .{ .tokens = &turn2 }, id_a, f.engine()) == .none);
    try t.expectEqual(@as(u32, 5), r.admit(gpa, io, "agent-1", .{ .tokens = &turn2, .salt = 7 }, id_a, f.engine()).restore);
}

test "session park: memory pressure parks every idle session at once" {
    var f: Fake = .{};
    var r: park.Registry = .{};
    defer r.deinit(gpa, f.engine());
    _ = try idleOne(&r, &f, "agent-1", "stop");
    _ = try idleOne(&r, &f, "agent-2", "tool_calls");
    r.sweep(gpa, io, id_a, f.engine(), 1001, 60_000, false);
    try t.expectEqual(@as(usize, 0), f.used);
    try t.expect(r.idle(io));
    r.sweep(gpa, io, id_a, f.engine(), 1001, 60_000, true);
    try t.expectEqual(@as(usize, 2), f.used);
    try t.expect(!r.idle(io));
    try t.expectEqual(@as(u64, 2), r.snapshot(io).active_parked_sessions);
}

test "session park: an engine that keeps no states parks nothing and counts nothing" {
    var f: Fake = .{ .keeps = false };
    var r: park.Registry = .{};
    defer r.deinit(gpa, f.engine());
    _ = try idleOne(&r, &f, "agent-1", "stop");
    r.sweep(gpa, io, id_a, f.engine(), 5000, 1000, false);
    const c = r.snapshot(io);
    try t.expectEqual(@as(u64, 0), c.auto_parked + c.active_parked_sessions + c.idle_sessions);
    try t.expect(r.admit(gpa, io, "agent-1", .{ .tokens = &turn2 }, id_a, f.engine()) == .none);
}

test "session park: an unanswered park's ticket goes with its session and adds no bytes" {
    var f: Fake = .{ .answer_at_once = false };
    var r: park.Registry = .{};
    defer r.deinit(gpa, f.engine());
    _ = try idleOne(&r, &f, "agent-1", "stop");
    r.sweep(gpa, io, id_a, f.engine(), 5000, 1000, false);
    r.sweep(gpa, io, id_a, f.engine(), 6000, 1000, false);
    try t.expectEqual(@as(u64, 0), r.snapshot(io).parked_bytes);
    try t.expect(!f.tickets[0].dropped);
    try t.expectEqual(@as(u32, 5), r.admit(gpa, io, "agent-1", .{ .tokens = &turn2 }, id_a, f.engine()).restore);
    try t.expect(f.tickets[0].dropped);
    r.settle(io, false);
    const c = r.snapshot(io);
    try t.expectEqual(@as(u64, 1), c.auto_recomputed);
    try t.expectEqual(@as(u64, 1), c.miss_engine);
    try t.expectEqual(@as(u64, 0), c.parked_bytes + c.active_parked_sessions);
}

test "session park: past max_sessions the oldest record goes and its ticket is dropped" {
    var f: Fake = .{};
    var r: park.Registry = .{};
    defer r.deinit(gpa, f.engine());
    _ = try idleOne(&r, &f, "first", "stop");
    r.sweep(gpa, io, id_a, f.engine(), 5000, 1000, false);
    var name: [16]u8 = undefined;
    for (1..park.max_sessions) |i| _ = try idleOne(&r, &f, try std.fmt.bufPrint(&name, "s{d}", .{i}), "stop");
    try t.expectEqual(@as(usize, park.max_sessions), r.entries.count());
    try t.expectEqual(@as(u64, 1), r.snapshot(io).active_parked_sessions);
    _ = try idleOne(&r, &f, "overflow", "stop");
    try t.expectEqual(@as(usize, park.max_sessions), r.entries.count());
    const c = r.snapshot(io);
    try t.expectEqual(@as(u64, 0), c.active_parked_sessions + c.parked_bytes);
    try t.expect(r.admit(gpa, io, "first", .{ .tokens = &turn2 }, id_a, f.engine()) == .none);
}

test "session park: every allocation failure in a turn's end leaves nothing behind" {
    const Run = struct {
        fn run(a: std.mem.Allocator) !void {
            var f: Fake = .{};
            var r: park.Registry = .{};
            defer r.deinit(a, f.engine());
            _ = try r.turnEnd(a, io, "agent-1", .{ .tokens = &turn1, .starts = &.{3}, .spans = &.{.{ 1, 2 }} }, "stop", 0, f.engine());
            _ = try r.turnEnd(a, io, "agent-1", .{ .tokens = &turn2 }, "tool_calls", 1, f.engine());
        }
    };
    try t.checkAllAllocationFailures(gpa, Run.run, .{});
}
