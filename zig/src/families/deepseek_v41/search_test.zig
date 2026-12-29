//! The search switches (search.zig) on served decode windows: off is main's program and streams, on moves launches.

const std = @import("std");
const t = std.testing;
const block = @import("block.zig");
const branches = @import("branches.zig");
const calls = @import("block_calls.zig");
const check = @import("calls_check.zig");
const graphs = @import("graphs.zig");
const rowmode = @import("rowmode.zig");
const search = @import("search.zig");
const Config = @import("config.zig").Config;

const served_rows = [_]u32{ 1, 3, 6 };

/// The served engine's settings as the emitter's options.
fn served(rank: u32) block.Options {
    const limit: i64 = 1 << 20;
    const pages = @divExact(limit, block.Pool.page);
    return .{
        .world = 2,
        .rank = rank,
        .limit = limit,
        .rope_rows = limit + 2048,
        .branches = true,
        .mhc_defer = true,
        .expert_topp = 0.85,
        .taps = true,
        .index_bound = true,
        .r1 = true,
        .router_group_rot = true,
        .x3ld_epi = true,
        .kv_norm_store = true,
        .pool = .{ .comp_pages = pages + 1, .ik_pages = pages + 1, .pts = pages },
        .index_budget = 64 << 20,
        .rows = true,
    };
}

/// The fixture's trellis widths, the projections the served checkpoint keeps in BF16 plain.
fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    var it = w.dense.iterator();
    while (it.next()) |e| for ([_][]const u8{ ".comp_wkv", ".comp_wgate", ".ix_wk", ".engram.wkv" }) |s| {
        if (std.mem.endsWith(u8, e.key_ptr.*, s)) e.value_ptr.* = 0;
    };
    return w;
}

/// The program of `rows` rows whose last position is `last`, as batch_graph.program builds it.
fn emitted(a: std.mem.Allocator, o: block.Options, rows: u32, last: u64) ![]const calls.Call {
    const cfg: Config = .{};
    const w = try widths(a);
    const s: graphs.Settings = .{};
    const start = graphs.emitStart(rows, graphs.bucketOf(last, s.bucket, s.grow), s, @intCast(o.limit));
    var layers: [40]u32 = undefined;
    for (&layers, 0..) |*l, i| l.* = @intCast(i);
    const one = try block.emit(a, &cfg, &w, o, &layers, rows, start, true);
    return rowmode.transform(a, one, rows, .{ .slots = 6, .rmax = 64, .pts = o.pool.?.pts });
}

/// The buffer role a call's first argument names, or "".
fn first(c: calls.Call) []const u8 {
    if (c.args.len == 0) return "";
    return switch (c.args[0].arg) {
        .t, .opaque_table => |x| if (x.role == .buf) x.role.buf else "",
        else => "",
    };
}

/// The calls of a window with the switches `s`.
fn program(a: std.mem.Allocator, s: search.Settings, o: block.Options, rows: u32, last: u64) ![]const calls.Call {
    search.set = s;
    defer search.set = .{};
    return emitted(a, o, rows, last);
}

fn named(c: calls.Call, name: []const u8) bool {
    return std.mem.eql(u8, c.name, name);
}

/// A call without the stream it runs on: its name, grid and every argument.
fn bare(a: std.mem.Allocator, c: calls.Call) ![]const u8 {
    var x = c;
    inline for (.{ "side", "fork", "join", "defer_side", "defer_join" }) |f| @field(x, f) = false;
    x.mark = 0;
    x.wait = 0;
    var out: std.Io.Writer.Allocating = .init(a);
    try std.json.Stringify.value(x, .{}, &out.writer);
    return out.written();
}

/// The same calls, each as often, in whatever order.
fn sameCalls(a: std.mem.Allocator, x: []const calls.Call, y: []const calls.Call) !void {
    var n: std.StringHashMapUnmanaged(i32) = .empty;
    for (x) |c| (try n.getOrPutValue(a, try bare(a, c), 0)).value_ptr.* += 1;
    for (y) |c| (try n.getOrPutValue(a, try bare(a, c), 0)).value_ptr.* -= 1;
    var it = n.iterator();
    while (it.next()) |e| if (e.value_ptr.* != 0) {
        std.debug.print("search: {d} too many of {s}\n", .{ e.value_ptr.*, e.key_ptr.* });
        return error.OtherCalls;
    };
}

/// No role written by one stream of a fork region and touched by the other, but the inputs both only read.
fn streamsApart(a: std.mem.Allocator, cs: []const calls.Call) !void {
    const read_only = [_][]const u8{ "s.rope.main", "s.rope.comp", "w.pos", "w.pos64", "w.out", "L.qa", "L.qn", "s.rows.tab" };
    for (try branches.shared(a, cs)) |role| {
        for (read_only) |x| {
            if (std.mem.eql(u8, x, role)) break;
        } else {
            std.debug.print("search: {s} is touched by both streams\n", .{role});
            return error.SharedRole;
        }
    }
    try t.expectEqual(@as(usize, 0), (try branches.sharedDeferred(a, cs)).len);
}

fn isO(c: calls.Call) bool {
    return std.mem.startsWith(u8, c.name, "tf_dsv41_l2p") and std.mem.endsWith(u8, first(c), ".pf.o");
}

test "search: a late O leaves on the branch behind the scores, once a layer, and nothing else moves" {
    for (std.enums.values(search.Late)) |late| for (served_rows) |rows| for (0..2) |rank| {
        if (late == .off) continue;
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const o = served(@intCast(rank));
        const off = try program(a, .{}, o, rows, 96_000);
        const on = try program(a, .{ .late = late }, o, rows, 96_000);
        var rest: [2]std.ArrayList(calls.Call) = .{ .empty, .empty };
        var os: [2]usize = .{ 0, 0 };
        for ([_][]const calls.Call{ off, on }, 0..) |cs, i| for (cs) |c| {
            if (isO(c)) os[i] += 1 else try rest[i].append(a, c);
        };
        try t.expectEqual([2]usize{ 40, 40 }, os);
        try t.expectEqual(rest[0].items.len, rest[1].items.len);
        for (rest[0].items, rest[1].items) |x, y| try t.expectEqualStrings(try bare(a, x), try bare(a, y));
        try sameCalls(a, off, on);
        var moved: usize = 0;
        for (on, 0..) |c, i| if (isO(c) and c.side) {
            moved += 1;
            const scores = on[i - 1];
            try t.expect(std.mem.startsWith(u8, scores.name, "_scores") and scores.side);
        };
        try t.expectEqual(@as(usize, if (late == .full or late == .reindex) 4 else 8), moved);
        try streamsApart(a, on);
    };
}

test "search: the query of a layer with older keys goes to main in front of wq_b, the same calls, its search behind them" {
    for ([_]search.ReindexFirst{ .side, .main }) |mode| for ([_]search.Late{ .off, .all }) |late| for (served_rows) |rows| for (0..2) |rank| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const o = served(@intCast(rank));
        const off = try program(a, .{}, o, rows, 96_000);
        const on = try program(a, .{ .reindex_first = mode, .late = late }, o, rows, 96_000);
        try sameCalls(a, off, on);
        try streamsApart(a, on);
        var moved: usize = 0;
        for (on, 0..) |c, i| if (named(c, "_scores")) { // the gathered keys: a layer that searches older ones
            const fork = lastFork(on[0 .. i + 1]);
            const query = lastTouch(on[0..i], "L.qi").?;
            const weights = lastTouch(on[0..i], "L.ix_w").?;
            try t.expect(query < fork and !on[query].side);
            try t.expect(weights < fork);
            try t.expectEqual(mode == .side, on[weights].side);
            const wq_b = for (on[fork..], fork..) |x, k| {
                if (touches(x, "L.q")) break k;
            } else return error.NoWqB;
            try t.expect(wq_b > query and !on[wq_b].side and lastTouch(on[query..fork], "L.q") == null);
            moved += 1;
        };
        try t.expectEqual(@as(usize, 4), moved);
    };
}

fn lastFork(cs: []const calls.Call) usize {
    var i = cs.len;
    while (i > 0) {
        i -= 1;
        if (cs[i].fork) return i;
    }
    unreachable;
}

fn lastTouch(cs: []const calls.Call, role: []const u8) ?usize {
    var i = cs.len;
    while (i > 0) {
        i -= 1;
        if (touches(cs[i], role)) return i;
    }
    return null;
}

fn touches(c: calls.Call, role: []const u8) bool {
    for (c.args) |x| if (names(x.arg, role)) return true;
    return false;
}

fn names(x: calls.Arg, role: []const u8) bool {
    return switch (x) {
        .t, .opaque_table => |v| v.role == .buf and std.mem.eql(u8, v.role.buf, role),
        .list => |l| for (l) |y| {
            if (names(y, role)) break true;
        } else false,
        else => false,
    };
}
