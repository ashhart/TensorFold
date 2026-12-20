//! The sentinel stays responsive while a fake backend blocks the actual lane-host prefill scope.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const http = @import("http_conn.zig");
const Server = @import("server.zig").Server;
const t = std.testing;

const Block = struct {
    entered: std.atomic.Value(bool) = .init(false),
    release: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    fn hook(p: *anyopaque, _: *lanes.Stream, _: usize) void {
        const b: *@This() = @ptrCast(@alignCast(p));
        b.entered.store(true, .release);
        while (!b.release.load(.acquire)) std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
    }
    fn event(p: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *@This() = @ptrCast(@alignCast(p));
        if (e.* == .finished) b.done.store(true, .release);
    }
};
const Wire = struct {
    bytes: std.ArrayList(u8) = .empty,
    fn write(p: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *@This() = @ptrCast(@alignCast(p));
        w.bytes.appendSlice(t.allocator, bytes) catch return error.Closed;
    }
};
fn wait(flag: *const std.atomic.Value(bool)) !void {
    for (0..5000) |_| {
        if (flag.load(.acquire)) return;
        std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
    }
    return error.TimedOut;
}

test "lane sentinel HTTP: blocked work withdraws health and admission, counts once, then recovers" {
    const a = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const request_a = arena.allocator();
    var cfg = try lanes.Config.init(a, .{ .exact_width = 1 }, 1, 0);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a, .prefill_chunks = 1 };
    defer target.deinit();
    var block: Block = .{};
    target.prefill_hook = Block.hook;
    target.prefill_hook_ctx = &block;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, t.io, &core, .{ .lanes = 1 });
    try host.start();
    defer host.stop();
    defer block.release.store(true, .release);
    const engine = host.engine();
    try engine.vtable.configure_stall.?(engine.ctx, .{ .timeout_ns = 200 * std.time.ns_per_ms, .family = "fixture" });
    const srv = try Server.init(a, t.io, engine, @import("embedding_protocol_test.zig").ByteText.model(), .{ .served_name = "fixture", .model_ids = &.{"fixture"}, .keep_warm_s = 0 }, null);
    defer srv.deinit();
    const request: api.Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 1 };
    const sink: api.Sink = .{ .ctx = &block, .event = Block.event };
    try engine.submit(1, &request, sink);
    try wait(&block.entered);
    try wait(&host.stall.unhealthy);
    var status: api.Status = .{};
    engine.status(&status, &.{});
    try t.expect(!status.healthy);
    try t.expectEqual(@as(?u64, 1), status.engine_stalls_total);
    try t.expectError(error.Closed, engine.submit(2, &request, sink));
    var wire: Wire = .{};
    defer wire.bytes.deinit(a);
    var conn = try http.Conn.init(a, -1, "fixture");
    defer conn.deinit();
    conn.version = "HTTP/1.1";
    conn.method = "GET";
    conn.path = "/health";
    conn.quiet_log = true;
    conn.write_hooks = .{ .ctx = &wire, .write = Wire.write };
    try @import("status_routes.zig").health(srv, &conn, request_a);
    try t.expect(std.mem.startsWith(u8, wire.bytes.items, "HTTP/1.1 503 "));
    var metrics: std.Io.Writer.Allocating = .init(a);
    defer metrics.deinit();
    try @import("metrics.zig").renderStalls(&metrics.writer, status);
    try t.expect(std.mem.indexOf(u8, metrics.written(), "tensorfold:engine_stalls_total 1") != null);
    block.release.store(true, .release);
    try wait(&block.done);
    for (0..5000) |_| {
        engine.status(&status, &.{});
        if (status.healthy) break;
        std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
    }
    try t.expect(status.healthy);
    wire.bytes.clearRetainingCapacity();
    conn.quiet_log = true;
    try @import("status_routes.zig").health(srv, &conn, request_a);
    try t.expect(std.mem.startsWith(u8, wire.bytes.items, "HTTP/1.1 200 "));
    try t.expectEqual(@as(?u64, 1), status.engine_stalls_total);
}
/// The first score or packed decision waits as a stuck model call; either path uses the same admission queue.
const ScoreBlock = struct {
    entered: std.atomic.Value(bool) = .init(false),
    release: std.atomic.Value(bool) = .init(false),
    calls: std.atomic.Value(usize) = .init(0),

    fn of(p: *anyopaque) *@This() {
        return @ptrCast(@alignCast(p));
    }

    fn hold(p: *anyopaque) void {
        const b = of(p);
        if (b.calls.fetchAdd(1, .acq_rel) != 0) return;
        b.entered.store(true, .release);
        while (!b.release.load(.acquire)) std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
    }

    fn score(p: *anyopaque, _: []const u32, _: []const u32, logits: []f64, _: bool) anyerror!f64 {
        hold(p);
        for (logits, 0..) |*v, i| v.* = @floatFromInt(i + 1);
        return 0;
    }

    fn decide(p: *anyopaque, _: []const u32, _: []const []const u32, _: []const usize, _: []const u32, logits: []f64, _: *[]const u8) anyerror!void {
        hold(p);
        for (logits, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    }
};

const RouteClient = struct {
    srv: *Server,
    done: std.atomic.Value(bool) = .init(false),
    answered: bool = false,
    err: ?anyerror = null,
    message: []const u8 = "",
    message_buf: [128]u8 = undefined,
    status: u16 = 0,
    unavailable: bool = false,

    const Route = enum { rerank, decision };

    fn refusal(c: *@This(), cx: *@import("errors.zig").Cx, route: Route, err: anyerror) void {
        c.err = err;
        if (cx.message.len <= c.message_buf.len) {
            @memcpy(c.message_buf[0..cx.message.len], cx.message);
            c.message = c.message_buf[0..cx.message.len];
        }
        c.status = cx.status();
        if (route != .rerank) return;
        const body = @import("rerank.zig").errorBody(cx) catch return;
        const e = body.get("error").?;
        const code = e.get("code") orelse return;
        c.unavailable = code == .string and std.mem.eql(u8, code.string, "engine_unavailable");
    }

    fn run(c: *@This(), route: Route) void {
        defer c.done.store(true, .release);
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var cx: @import("errors.zig").Cx = .{ .a = a };
        const json = @import("json");
        const text = switch (route) {
            .rerank => "{\"query\":\"q\",\"documents\":[\"d\"]}",
            .decision => "{\"state\":null,\"questions\":{\"q\":{\"type\":\"choice\",\"instructions\":\"Pick.\",\"criteria\":{\"A\":\"a\",\"B\":\"b\"}}}}",
        };
        const body = json.parse(a, text) catch |err| {
            c.err = err;
            return;
        };
        switch (route) {
            .rerank => _ = @import("rerank.zig").reply(c.srv, &cx, body.ok, @import("rerank_test.zig").Present{}) catch |err| {
                c.refusal(&cx, route, err);
                return;
            },
            .decision => _ = @import("systemone.zig").reply(c.srv, &cx, body.ok) catch |err| {
                c.refusal(&cx, route, err);
                return;
            },
        }
        c.answered = true;
    }

    fn rerank(c: *@This()) void {
        c.run(.rerank);
    }
};

test "lane sentinel HTTP: stalled scoring refuses a second rerank and decision, then recovers" {
    const a = t.allocator;
    var cfg = try lanes.Config.init(a, .{ .exact_width = 1 }, 1, 0);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var block: ScoreBlock = .{};
    const plain = target.backend();
    var vt = plain.vtable.*;
    vt.score = ScoreBlock.score;
    vt.decide = ScoreBlock.decide;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, .{ .ptr = &block, .vtable = &vt }, clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, t.io, &core, .{ .lanes = 1 });
    try host.start();
    defer host.stop();
    const engine = host.engine();
    try engine.vtable.configure_stall.?(engine.ctx, .{ .timeout_ns = 200 * std.time.ns_per_ms, .family = "fixture" });
    var text: @import("rerank_test.zig").Text = .{};
    var unused: @import("rerank_test.zig").Scorer = .{ .gpa = a };
    defer unused.deinit();
    const srv = try @import("rerank_test.zig").serve(&text, &unused);
    defer srv.deinit();
    srv.engine = engine;
    var first: RouteClient = .{ .srv = srv };
    var second: RouteClient = .{ .srv = srv };
    var first_thread: ?std.Thread = null;
    var second_thread: ?std.Thread = null;
    defer {
        block.release.store(true, .release);
        if (first_thread) |thread| thread.join();
        if (second_thread) |thread| thread.join();
    }
    first_thread = try std.Thread.spawn(.{}, RouteClient.rerank, .{&first});
    try wait(&block.entered);
    try wait(&host.stall.unhealthy);
    second_thread = try std.Thread.spawn(.{}, RouteClient.rerank, .{&second});
    try wait(&second.done);
    host.lock();
    const queued = host.scores.asks.items.len;
    host.unlock();
    try t.expectEqual(@as(usize, 0), queued);
    try t.expect(second.err != null and second.err.? == error.Refused);
    try t.expect(!second.answered);
    try t.expectEqualStrings("the rerank engine is unavailable", second.message);
    try t.expectEqual(@as(u16, 503), second.status);
    try t.expect(second.unavailable);
    var decision: RouteClient = .{ .srv = srv };
    decision.run(.decision);
    try t.expect(decision.err != null and decision.err.? == error.Refused);
    try t.expect(!decision.answered);
    try t.expectEqualStrings("decision scoring failed", decision.message);
    try t.expectEqual(@as(u16, 500), decision.status);
    var refused_logits: [2]f64 = undefined;
    try t.expectError(error.Failed, engine.score(&.{1}, &.{ 7, 9 }, &refused_logits, false));
    try t.expectEqual(@as(usize, 1), block.calls.load(.acquire));
    block.release.store(true, .release);
    first_thread.?.join();
    first_thread = null;
    second_thread.?.join();
    second_thread = null;
    try t.expect(first.err == null and first.answered);
    for (0..5000) |_| {
        if (!host.stall.unhealthy.load(.acquire)) break;
        std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
    } else return error.TimedOut;
    var recovered_rerank: RouteClient = .{ .srv = srv };
    recovered_rerank.run(.rerank);
    try t.expect(recovered_rerank.err == null and recovered_rerank.answered);
    var recovered_decision: RouteClient = .{ .srv = srv };
    recovered_decision.run(.decision);
    try t.expect(recovered_decision.err == null and recovered_decision.answered);
    try t.expectEqual(@as(usize, 3), block.calls.load(.acquire));
}

/// A prompt step that takes `ms` on the engine thread, as a slow device would.
const Pace = struct {
    ms: i64,
    calls: std.atomic.Value(usize) = .init(0),
    hold_last: bool = false,
    release: std.atomic.Value(bool) = .init(false),
    fn hook(p: *anyopaque, _: *lanes.Stream, chunk: usize) void {
        const x: *@This() = @ptrCast(@alignCast(p));
        _ = x.calls.fetchAdd(1, .acq_rel);
        std.Io.sleep(t.io, .fromMilliseconds(x.ms), .awake) catch {};
        // Keep the whole-fill scope open until the checking thread observes the sentinel.
        if (x.hold_last and chunk == 9) {
            while (!x.release.load(.acquire)) std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

/// Fills a 1,024-row prompt in 10 paced calls under a 300 ms deadline; the stall count and whether health held.
fn pacedPrompt(stepped: bool) !struct { stalls: ?u64, healthy: bool, calls: usize } {
    const a = t.allocator;
    var cfg = try lanes.Config.init(a, .{ .exact_width = 1 }, 1, 0);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a, .prefill_chunks = 10 };
    defer target.deinit();
    var pace: Pace = .{ .ms = 60, .hold_last = !stepped };
    target.prefill_hook = Pace.hook;
    target.prefill_hook_ctx = &pace;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, if (stepped) target.stepped() else target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, t.io, &core, .{ .lanes = 1 });
    try host.start();
    defer host.stop();
    defer pace.release.store(true, .release);
    const engine = host.engine();
    try engine.vtable.configure_stall.?(engine.ctx, .{ .timeout_ns = 300 * std.time.ns_per_ms, .family = "fixture" });
    const prompt = try a.alloc(u32, 1024);
    defer a.free(prompt);
    for (prompt, 0..) |*id, i| id.* = @intCast(1 + i % 200);
    const request: api.Request = .{ .prompt = prompt, .max_tokens = 1 };
    var done: Block = .{};
    try engine.submit(1, &request, .{ .ctx = &done, .event = Block.event });
    var healthy = true;
    var status: api.Status = .{};
    for (0..10000) |_| {
        if (done.done.load(.acquire)) break;
        engine.status(&status, &.{});
        healthy = healthy and status.healthy;
        if (!status.healthy) pace.release.store(true, .release);
        std.Io.sleep(t.io, .fromMilliseconds(2), .awake) catch {};
    } else return error.TimedOut;
    engine.status(&status, &.{});
    return .{ .stalls = status.engine_stalls_total, .healthy = healthy and status.healthy, .calls = pace.calls.load(.acquire) };
}

test "lane sentinel HTTP: a long prompt filled a step a round never fires, though the whole fill outlasts the deadline" {
    const got = try pacedPrompt(true);
    try t.expectEqual(@as(usize, 10), got.calls); // 10 x 60 ms: twice the deadline in all, a fifth of it a round
    try t.expectEqual(@as(?u64, 0), got.stalls);
    try t.expect(got.healthy);
}

test "lane sentinel HTTP: a family that fills a long prompt in one call holds one round for all of it" {
    // the documented limit of --stall-seconds: the deadline must exceed the slowest single prompt call
    const got = try pacedPrompt(false);
    try t.expectEqual(@as(usize, 10), got.calls);
    try t.expectEqual(@as(?u64, 1), got.stalls);
    try t.expect(!got.healthy);
}

test "lane sentinel HTTP: off by default, the host reports no count and the scrape gains no bytes" {
    const a = t.allocator;
    var cfg = try lanes.Config.init(a, .{ .exact_width = 1 }, 1, 0);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, t.io, &core, .{ .lanes = 1 });
    try host.start();
    defer host.stop();
    const engine = host.engine();
    const request: api.Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 2 };
    var done: Block = .{};
    try engine.submit(1, &request, .{ .ctx = &done, .event = Block.event });
    try wait(&done.done);
    var status: api.Status = .{};
    engine.status(&status, &.{});
    try t.expect(status.healthy);
    try t.expectEqual(@as(?u64, null), status.engine_stalls_total);
    try t.expect(host.stall.thread == null and host.stall.activity() == null);
    var output: std.Io.Writer.Allocating = .init(a);
    defer output.deinit();
    try @import("metrics.zig").renderStalls(&output.writer, status);
    try t.expectEqual(@as(usize, 0), output.written().len);
}

test "lane sentinel CLI: zero is off, overflow and malformed seconds fail, exit needs a deadline" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const cli = @import("cli.zig");
    const a = arena.allocator();
    var usage: cli.Usage = .{};
    try t.expectEqual(@as(u64, 0), (try cli.parse(a, &.{ "m", "--stall-seconds", "0" }, &usage)).stall_ns);
    const on = try cli.parse(a, &.{ "m", "--stall-seconds", "120", "--stall-exit" }, &usage);
    try t.expectEqual(@as(u64, 120) * std.time.ns_per_s, on.stall_ns);
    try t.expect(on.stall_exit);
    for ([_][]const u8{ "", "-1", "bad", "0.5", "18446744074", "18446744073709551616" }) |value|
        try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--stall-seconds", value }, &usage));
    try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--stall-exit" }, &usage));
    var output: std.Io.Writer.Allocating = .init(a);
    defer output.deinit();
    try @import("metrics.zig").renderStalls(&output.writer, .{});
    try t.expectEqual(@as(usize, 0), output.written().len);
}
