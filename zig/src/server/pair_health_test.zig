//! Sticky pair failure reaches the existing lane status, HTTP handler, metrics and server owner's wait.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const fabric = @import("fabric");
const fake = fabric.mcdma.recording;
const failure = @import("../core/peer_failure.zig");
const Server = @import("server.zig").Server;
const http = @import("http_conn.zig");
const auth = @import("auth.zig");
const stop_pair = @import("peer_stop.zig");
const t = std.testing;

const State = struct {
    pub const failure_default = error.TpPeerFailed;
    pub const silent_error = error.TpPeerSilent;
    failed: std.atomic.Value(bool) = .init(false),
    failure_code: std.atomic.Value(u32) = .init(0),
    follower_done: std.atomic.Value(bool) = .init(false),
    rank: u32 = 0,
    peer_probe: ?failure.Probe = null,
};
const Rig = struct {
    cfg: lanes.Config = undefined,
    target: lanes.fake.Fake = .{ .gpa = t.allocator },
    clock: lanes.fake.FixedClock = .{},
    core: lanes.Engine = undefined,
    host: api.LaneHost = undefined,
    fn init(r: *Rig, state: *State) !void {
        r.cfg = try lanes.Config.init(t.allocator, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        r.core = lanes.Engine.init(t.allocator, &r.cfg, r.target.stepped(), r.clock.clock());
        r.host = api.LaneHost.init(t.allocator, t.io, &r.core, .{ .benchmark_ranks = 2 });
        r.host.health = failure.health(state, api.HealthSource);
    }
    fn deinit(r: *Rig) void {
        r.host.stop();
        r.core.deinit();
        r.target.deinit();
        r.cfg.deinit(t.allocator);
    }
    fn server(r: *Rig, keys: ?*auth.Store) !*Server {
        return Server.init(t.allocator, t.io, r.host.engine(), @import("embedding_protocol_test.zig").ByteText.model(), .{ .served_name = "private-model", .model_ids = &.{"private-model"} }, keys);
    }
};
const Wire = struct {
    a: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};
fn health(srv: *Server, a: std.mem.Allocator) ![]const u8 {
    var wire: Wire = .{ .a = a };
    var conn: http.Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a, .version = "HTTP/1.1", .method = "GET", .path = "/health", .headers = &.{}, .write_hooks = .{ .ctx = &wire, .write = Wire.write } };
    try @import("status_routes.zig").health(srv, &conn, a);
    return wire.bytes.items;
}

test "pair failure: quarantine names HTTP 503, lane status, live status and metrics with keys on or off" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{"sk-pair-status"}, "", null, false, &problem);
    defer keys.deinit();
    for ([_]bool{ false, true }) |keyed| {
        fake.reset(fabric.mcdma_abi.thunderbolt);
        const ep = try fake.endpoint(fake.cx);
        defer ep.deinit();
        var state: State = .{ .peer_probe = failure.probe(ep) };
        var rig: Rig = .{};
        try rig.init(&state);
        defer rig.deinit();
        const srv = try rig.server(if (keyed) &keys else null);
        defer srv.deinit();
        try t.expect(std.mem.startsWith(u8, try health(srv, a), "HTTP/1.1 200 "));
        var status: api.Status = .{};
        rig.host.engine().status(&status, &.{});
        var before: std.Io.Writer.Allocating = .init(a);
        try srv.metrics.render(t.io, &before.writer, status, &.{}, srv.info, null, 0);
        try t.expect(std.mem.indexOf(u8, before.written(), "pair_failed") == null);
        fake.why = "the other end said goodbye";
        try t.expectError(error.TpPeerSilent, failure.check(&state));
        rig.host.engine().status(&status, &.{});
        try t.expect(!status.healthy);
        try t.expectEqualStrings("TpPeerSilent", status.failure orelse "");
        const reply = try health(srv, a);
        try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 503 "));
        try t.expect(std.mem.indexOf(u8, reply, "\"error\": \"TpPeerSilent\"") != null);
        try t.expect(std.mem.indexOf(u8, reply, "private-model") == null);
        var after: std.Io.Writer.Allocating = .init(a);
        try srv.metrics.render(t.io, &after.writer, status, &.{}, srv.info, null, 0);
        try t.expect(std.mem.indexOf(u8, after.written(), "tensorfold:pair_failed{reason=\"TpPeerSilent\"} 1\n") != null);
        const live = @import("live.zig");
        try t.expectEqualStrings("TpPeerSilent", (try live.snapshot(a, status)).strField("failure") orelse "");
        var line: [256]u8 = undefined;
        try t.expect(std.mem.indexOf(u8, live.line(&line, status), "pair unavailable: TpPeerSilent") != null);
        fake.why = "";
        failure.note(&state, error.Unexpected);
        try t.expectEqualStrings("TpPeerSilent", failure.name(&state).?);
        const request: api.Request = .{ .prompt = &.{}, .max_tokens = 1 };
        try t.expectError(error.Closed, rig.host.engine().submit(1, &request, .{ .ctx = &state, .event = ignore }));
    }
}
fn ignore(_: *anyopaque, _: api.Id, _: *const api.Event) void {}
const Listener = struct {
    inherited: bool = false,
    alive: bool = true,
    pub fn parentAlive(l: @This()) bool {
        return l.alive;
    }
};
const Cancel = struct {
    flag: *std.atomic.Value(bool),
    fn run(c: @This()) void {
        std.Io.sleep(t.io, .fromMilliseconds(150), .awake) catch {};
        c.flag.store(true, .release);
    }
};

test "pair failure: the owner ends a lost hold rank and keeps the quarantined lead alive" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.ranked(1);
    defer ep.deinit();
    var state: State = .{ .rank = 1, .peer_probe = failure.probe(ep) };
    var rig: Rig = .{};
    try rig.init(&state);
    defer rig.deinit();
    const srv = try rig.server(null);
    defer srv.deinit();
    try t.expect(stop_pair.reason(srv) == null);
    fake.why = "the other end said goodbye";
    try t.expectError(error.TpPeerSilent, failure.check(&state));
    var stop: std.atomic.Value(bool) = .init(false);
    const cancel = try std.Thread.spawn(.{}, Cancel.run, .{Cancel{ .flag = &stop }});
    defer cancel.join();
    const end = stop_pair.wait(srv, Listener{}, t.io, &stop);
    try t.expectEqualStrings("TpPeerSilent", end.pair orelse "");
    try t.expect(!end.orphaned);
    state.rank = 0;
    try t.expect(stop_pair.reason(srv) == null);
    srv.info.benchmark_ranks = 1;
    state.rank = 1;
    try t.expect(stop_pair.reason(srv) == null);
}

test "pair failure: an ordinary idle owner waits for cancellation and a clean follower end is named" {
    var state: State = .{ .rank = 1 };
    var rig: Rig = .{};
    try rig.init(&state);
    defer rig.deinit();
    const srv = try rig.server(null);
    defer srv.deinit();
    var stop: std.atomic.Value(bool) = .init(false);
    const cancel = try std.Thread.spawn(.{}, Cancel.run, .{Cancel{ .flag = &stop }});
    defer cancel.join();
    const end = stop_pair.wait(srv, Listener{}, t.io, &stop);
    try t.expect(end.pair == null and !end.orphaned);
    try t.expect(failure.name(&state) == null);
    state.follower_done.store(true, .release);
    try t.expectEqualStrings("PairLeadClosed", stop_pair.reason(srv).?);
    stop.store(false, .release);
    const orphan = stop_pair.wait(srv, Listener{ .inherited = true, .alive = false }, t.io, &stop);
    try t.expect(orphan.orphaned and orphan.pair == null);
}
