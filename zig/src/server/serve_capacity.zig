//! --decode-gap and --queue-depth at startup, and the capacity estimates the startup log and /health show.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const cli = @import("cli.zig");
const log = @import("log.zig");
const capacity = api.stream_capacity;
const Limits = @import("request_admission.zig").Limits;

/// Why a --decode-gap the engine did not take is refused; null: none asked, or the engine paces by it.
pub fn gapRefusal(asked_ms: u32, info: api.Info) ?[]const u8 {
    if (asked_ms == 0 or info.decode_gap_ms == asked_ms) return null;
    return "--decode-gap is not supported by this engine: its prompts fill a chunk a visit beside decoders";
}

/// --queue-depth's in-flight cap, lanes plus depth, unless --max-inflight was given (0, no cap, included).
pub fn admitted(limits: Limits, lanes: u32, queue_depth: ?u32, max_inflight_given: bool) Limits {
    var out = limits;
    if (!max_inflight_given) if (capacity.inflightCap(lanes, queue_depth)) |cap| {
        out.max_inflight = cap;
    };
    return out;
}

/// Refuses a --decode-gap the engine did not take, then applies --queue-depth; false: the server stops (exit 2).
pub fn start(srv: anytype, args: cli.Args) bool {
    if (gapRefusal(args.decode_gap_ms, srv.info)) |why| {
        std.debug.print("tensorfold: {s}\n", .{why});
        return false;
    }
    srv.config.admission = admitted(srv.config.admission, srv.info.lanes, args.queue_depth, args.max_inflight_set);
    return true;
}

/// The startup capacity line, after the engine's own startup line.
pub fn logLine(srv: anytype, queue_depth: ?u32) void {
    var buf: [256]u8 = undefined;
    log.line("{s}", .{capacity.line(&buf, srv.info.stream_capacity, srv.info.lanes, queue_depth, srv.info.decode_gap_ms)});
}

/// /health's "capacity": lanes, estimates by context, queue depth set or advised, and the gap; null: none to show.
pub fn object(a: std.mem.Allocator, info: api.Info, queue_depth: ?u32) !?json.Value {
    if (info.stream_capacity == null and queue_depth == null and info.decode_gap_ms == 0) return null; // as before
    const o = try json.newObject(a);
    try o.put(a, "lanes", try json.intValue(a, info.lanes));
    if (info.stream_capacity) |e| {
        const by = try json.newObject(a);
        for (capacity.contexts, e.streams) |ctx, n| try by.put(a, try std.fmt.allocPrint(a, "{d}", .{ctx}), try json.intValue(a, n));
        try o.put(a, "estimated_streams", .{ .object = by });
    }
    try o.put(a, "queue_depth", if (queue_depth) |q| try json.intValue(a, q) else .null);
    try o.put(a, "queue_depth_advised", try json.intValue(a, capacity.advisedQueueDepth(info.lanes)));
    try o.put(a, "decode_gap_ms", try json.intValue(a, info.decode_gap_ms));
    return .{ .object = o };
}

test "serve capacity: a gap the engine did not take is refused; 0 or a taken gap passes" {
    try std.testing.expectEqual(@as(?[]const u8, null), gapRefusal(0, .{}));
    try std.testing.expectEqual(@as(?[]const u8, null), gapRefusal(500, .{ .decode_gap_ms = 500 }));
    try std.testing.expect(gapRefusal(500, .{}) != null);
}

test "serve capacity: --queue-depth caps lanes plus depth; an explicit --max-inflight wins; unset changes nothing" {
    try std.testing.expectEqual(Limits{}, admitted(.{}, 64, null, false));
    try std.testing.expect(!admitted(.{}, 64, null, false).enabled());
    try std.testing.expectEqual(@as(u32, 192), admitted(.{}, 64, 128, false).max_inflight);
    try std.testing.expectEqual(@as(u32, 8), admitted(.{}, 8, 0, false).max_inflight);
    try std.testing.expectEqual(@as(u32, 12), admitted(.{ .max_inflight = 12 }, 64, 128, true).max_inflight);
    try std.testing.expectEqual(@as(u32, 0), admitted(.{}, 64, 128, true).max_inflight);
    try std.testing.expectEqual(@as(u32, 3), admitted(.{ .max_inflight_per_key = 3 }, 4, 4, false).max_inflight_per_key);
}

test "serve capacity: an explicit --max-inflight, 0 (no cap) included, wins over --queue-depth in either order" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const Fake = struct { info: api.Info, config: struct { admission: Limits } };
    const cases = [_]struct { argv: []const []const u8, want: u32 }{
        .{ .argv = &.{ "m", "--queue-depth=128", "--max-inflight=0" }, .want = 0 },
        .{ .argv = &.{ "m", "--max-inflight=0", "--queue-depth=128" }, .want = 0 },
        .{ .argv = &.{ "m", "--max-inflight", "0", "--queue-depth", "128" }, .want = 0 },
        .{ .argv = &.{ "m", "--queue-depth=128", "--max-inflight=12" }, .want = 12 },
        .{ .argv = &.{ "m", "--max-inflight=12", "--queue-depth=128" }, .want = 12 },
        .{ .argv = &.{ "m", "--queue-depth=128" }, .want = 192 },
        .{ .argv = &.{ "m", "--max-inflight=0" }, .want = 0 },
        .{ .argv = &.{"m"}, .want = 0 },
    };
    for (cases) |c| {
        const args = try cli.parse(a, c.argv, &u);
        var srv: Fake = .{ .info = .{ .lanes = 64 }, .config = .{ .admission = args.admission } };
        try std.testing.expect(start(&srv, args));
        try std.testing.expectEqual(c.want, srv.config.admission.max_inflight);
        if (c.argv.len == 1) try std.testing.expectEqual(Limits{}, srv.config.admission); // untouched
    }
}

test "serve capacity: /health's object names the estimates, the advised depth and the gap; absent with none" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const est = capacity.estimate(1000, .{ 10, 40, 80 }, 64);
    const v = (try object(a, .{ .lanes = 64, .stream_capacity = est, .decode_gap_ms = 500 }, null)).?;
    const o = v.object;
    try std.testing.expectEqualStrings("64", o.get("lanes").?.int);
    try std.testing.expectEqualStrings("25", o.get("estimated_streams").?.object.get("16384").?.int);
    try std.testing.expect(o.get("queue_depth").? == .null);
    try std.testing.expectEqualStrings("128", o.get("queue_depth_advised").?.int);
    try std.testing.expectEqualStrings("500", o.get("decode_gap_ms").?.int);
    try std.testing.expectEqual(@as(?json.Value, null), try object(a, .{ .lanes = 4 }, null)); // none to show
    const none = (try object(a, .{ .lanes = 2 }, 4)).?;
    try std.testing.expect(none.object.get("estimated_streams") == null);
    try std.testing.expectEqualStrings("4", none.object.get("queue_depth").?.int);
}

test "serve capacity: --decode-gap and --queue-depth take bounded whole numbers, default off and are advertised" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const defaults = try cli.parse(a, &.{"m"}, &u);
    try std.testing.expectEqual(@as(u32, 0), defaults.decode_gap_ms);
    try std.testing.expectEqual(@as(?u32, null), defaults.queue_depth);
    try std.testing.expectEqual(@as(u32, 500), (try cli.parse(a, &.{ "m", "--decode-gap", "500" }, &u)).decode_gap_ms);
    try std.testing.expectEqual(@as(u32, 0), (try cli.parse(a, &.{ "m", "--decode-gap=0" }, &u)).decode_gap_ms);
    try std.testing.expectEqual(@as(u32, 60_000), (try cli.parse(a, &.{ "m", "--decode-gap", "60000" }, &u)).decode_gap_ms);
    try std.testing.expectEqual(@as(?u32, 0), (try cli.parse(a, &.{ "m", "--queue-depth", "0" }, &u)).queue_depth);
    try std.testing.expectEqual(@as(?u32, 128), (try cli.parse(a, &.{ "m", "--queue-depth=128" }, &u)).queue_depth);
    for ([_][]const u8{ "-1", "60001", "1.5", "", "nan" }) |v| {
        try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", "--decode-gap", v }, &u));
    }
    try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", "--decode-gap", "-1" }, &u));
    try std.testing.expectStringStartsWith(u.message, "argument --decode-gap: expected 0 (off) to 60000 milliseconds: ");
    for ([_][]const u8{ "-1", "65537", "1.5", "" }) |v| {
        try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", "--queue-depth", v }, &u));
    }
    for ([_][]const u8{ "--decode-gap", "--queue-depth" }) |name| {
        const known = for (cli.flags) |f| {
            if (std.mem.eql(u8, f.name, name)) break f;
        } else return error.FlagMissing;
        try std.testing.expect(known.native);
        try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", name }, &u));
    }
}
