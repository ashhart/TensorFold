//! Unit, auth-scope, default-off, lifecycle, and route-dispatch tests for SiOQ-Switch.
const std = @import("std");
const json = @import("json");
const http = @import("http_conn.zig");
const auth_scope = @import("auth_scope.zig");
const model_switch = @import("model_switch.zig");
const switch_env = @import("sioq_switch_env.zig");
const types = @import("sioq_switch_types.zig");
const policy = @import("sioq_switch_policy.zig");
const prefetch = @import("model_switch_prefetch.zig");
const sched_mod = @import("sioq_switch_sched.zig");
const routes = @import("routes.zig");
const Server = @import("server.zig").Server;
const Generation = @import("model_switch_generation.zig").Generation;
const t = std.testing;

const Wire = struct {
    a: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
    fn status(w: *const Wire) !u16 {
        if (w.bytes.items.len < 12) return error.ShortResponse;
        return std.fmt.parseInt(u16, w.bytes.items[9..12], 10);
    }
    fn body(w: *const Wire) []const u8 {
        const at = std.mem.indexOf(u8, w.bytes.items, "\r\n\r\n") orelse return "";
        return w.bytes.items[at + 4 ..];
    }
};

fn sendReq(srv: *Server, a: std.mem.Allocator, method: []const u8, path: []const u8, req_body: []const u8, extra_hdrs: []const http.Header) !Wire {
    var wire: Wire = .{ .a = a };
    var hdrs: std.ArrayList(http.Header) = .empty;
    var len_buf: [24]u8 = undefined;
    if (req_body.len > 0 or std.mem.eql(u8, method, "POST")) {
        try hdrs.append(a, .{ .name = "Content-Length", .value = try a.dupe(u8, try std.fmt.bufPrint(&len_buf, "{d}", .{req_body.len})) });
    }
    for (extra_hdrs) |h| try hdrs.append(a, h);
    var conn: http.Conn = .{
        .fd = -1,
        .buf = @constCast(req_body),
        .end = req_body.len,
        .peer = "127.0.0.1",
        .gpa = a,
        .version = "HTTP/1.1",
        .method = method,
        .path = path,
        .headers = hdrs.items,
        .write_hooks = .{ .ctx = &wire, .write = Wire.write },
    };
    routes.dispatch(srv, &conn, a);
    try t.expect(conn.response_complete);
    return wire;
}

fn makeSioqDirs(tmp: *std.testing.TmpDir, io: std.Io, a: std.mem.Allocator) !struct { a_dir: []u8, b_dir: []u8 } {
    try tmp.dir.createDirPath(io, "model-a");
    try tmp.dir.createDirPath(io, "model-b");
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/model.sioq", .data = "SIOQ_A" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-b/model.sioq", .data = "SIOQ_B" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    return .{
        .a_dir = try std.fs.path.join(a, &.{ root, "model-a" }),
        .b_dir = try std.fs.path.join(a, &.{ root, "model-b" }),
    };
}

test "sioq_switch: default-off when TF_SIOQ_SWITCH is unset" {
    try t.expect(!(try switch_env.enabled()));
}

test "sioq_switch: auth scopes gate switch mutations while removing adapter routes" {
    const unscoped = (try auth_scope.parseLabel("plain")).scopes;
    const infer = (try auth_scope.parseLabel("app[inference]")).scopes;
    const reader = (try auth_scope.parseLabel("obs[read]")).scopes;
    const switcher = (try auth_scope.parseLabel("ctl[switch]")).scopes;
    const admin = (try auth_scope.parseLabel("root[admin]")).scopes;

    for ([_][2][]const u8{
        .{ "POST", "/v1/switch" },
        .{ "POST", "/v1/switch/prefetch" },
        .{ "POST", "/v1/sioq/switch/config" },
    }) |pair| {
        try t.expect(!auth_scope.allows(unscoped, pair[0], pair[1]));
        try t.expect(!auth_scope.allows(infer, pair[0], pair[1]));
        try t.expect(!auth_scope.allows(reader, pair[0], pair[1]));
        try t.expect(auth_scope.allows(switcher, pair[0], pair[1]));
        try t.expect(auth_scope.allows(admin, pair[0], pair[1]));
    }
    for ([_][]const u8{ "/v1/sioq/switch/cost?model=foo", "/v1/sioq/switch/stats" }) |path| {
        try t.expect(!auth_scope.allows(infer, "GET", path));
        try t.expect(auth_scope.allows(reader, "GET", path));
        try t.expect(auth_scope.allows(admin, "GET", path));
        try t.expect(auth_scope.allows(unscoped, "GET", path));
    }
    try t.expect(!auth_scope.allows(reader, "GET", "/v1/sioq/adapters"));
    try t.expect(!auth_scope.allows(switcher, "POST", "/v1/sioq/adapters/load"));
    try t.expect(!auth_scope.allows(switcher, "DELETE", "/v1/sioq/adapters/my-lora"));
}

test "sioq_switch: Scheduler.create/destroy, aliases, listModelIds copy, pins, deadline, and failed recovery" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dirs = try makeSioqDirs(&tmp, io, gpa);
    defer {
        gpa.free(dirs.a_dir);
        gpa.free(dirs.b_dir);
    }
    const b_slash = try std.fmt.allocPrint(gpa, "{s}/", .{dirs.b_dir});
    defer gpa.free(b_slash);

    var h: @import("idle_unload_test.zig").Harness = .{};
    defer h.deinit();
    try h.setup(3600);
    const srv = h.srv.?;
    var text_stub: @import("drain_test.zig").TestText = .{};
    srv.text = @import("drain_test.zig").TestText.text(&text_stub);
    srv.thinking_switch = false;
    srv.effort_levels = &.{};
    srv.think_close = &.{};
    const gen = try Generation.create(gpa);
    defer gen.destroy();
    try gen.adopt(.{ .name = "custom-a", .dir = dirs.a_dir, .model_type = "stub", .ids = &.{ "custom-a", "alias-a" } });
    var sw: model_switch.Switch = .{ .re = h.reopen(), .gen = gen, .startup_dir = dirs.a_dir, .targets = &.{b_slash} };
    srv.switch_state = &sw;
    defer srv.switch_state = null;

    // Default-off returns null without spawning threads.
    try t.expect((try sched_mod.Scheduler.createWithEnabled(srv, &sw, false)) == null);

    const sc = (try sched_mod.Scheduler.createWithEnabled(srv, &sw, true)).?;
    defer sc.destroy();

    // Resolves --name/--alias and normalizes trailing slashes.
    try t.expectEqual(@as(?usize, 0), sc.resolveTarget("custom-a"));
    try t.expectEqual(@as(?usize, 0), sc.resolveTarget("alias-a"));
    try t.expectEqual(@as(?usize, 1), sc.resolveTarget(dirs.b_dir));
    try t.expectEqual(@as(?usize, 1), sc.resolveTarget(b_slash));
    try t.expectEqual(@as(?usize, 1), sc.resolveTarget("model-b"));
    try t.expectEqual(@as(?usize, null), sc.resolveTarget("unknown"));

    // listModelIds duplicates into caller allocator cleanly.
    const ids = try sc.listModelIds(gpa);
    defer {
        for (ids) |s| gpa.free(s);
        gpa.free(ids);
    }
    try t.expectEqual(@as(usize, 4), ids.len);
    try t.expectEqualStrings("custom-a", ids[0]);
    try t.expectEqualStrings("alias-a", ids[1]);
    try t.expectEqualStrings("model-a", ids[2]);
    try t.expectEqualStrings("model-b", ids[3]);

    // Pinning is honored across all policies (fifo, sticky, bw_umb).
    var w_b: types.Waiter = .{ .model_idx = 1, .sla = .interactive, .arrive_ns = 1, .est_service_s = 1.0, .fifo_seq = 1 };
    sc.models[0].pinned = true;
    sc.pushQueue(&w_b, false);
    for ([_]types.Policy{ .fifo, .sticky, .bw_umb }) |pol| {
        sc.policy = pol;
        try t.expectEqual(@as(?usize, null), policy.selectNextModel(sc.viewLocked(), 10 * std.time.ns_per_s));
    }

    // Expired waiter fails with wait_deadline_exceeded instead of hanging.
    var w_old: types.Waiter = .{
        .model_idx = 1,
        .sla = .interactive,
        .arrive_ns = std.Io.Clock.awake.now(io).toNanoseconds() - (25 * std.time.ns_per_s),
        .est_service_s = 1.0,
    };
    try t.expect(!sc.acquire(&w_old, null, false));
    try t.expect(w_old.failed);
    try t.expectEqualStrings("wait_deadline_exceeded", w_old.err_code);
    try t.expectEqual(@as(u64, 1), sc.deadline_drops);

    // Post-unload failure clears current_idx to null, wakes target waiters, and leaves gate open.
    sc.models[0].pinned = false;
    var w_fail: types.Waiter = .{ .model_idx = 1, .sla = .agent, .arrive_ns = 0, .est_service_s = 1.0 };
    sc.mutex.lockUncancelable(io);
    sc.pushQueue(&w_fail, false);
    sc.applySwitchOutcomeLocked(0, 1, types.SwitchOutcome.fail(true, "model_switch_load_failed", "boom"), false);
    try t.expectEqual(@as(?usize, null), sc.current_idx);
    try t.expectEqual(types.GateState.open, sc.gate);
    try t.expect(w_fail.failed);
    try t.expectEqualStrings("model_switch_load_failed", w_fail.err_code);
    sc.mutex.unlock(io);

    // With current_idx == null, selectNextModel still picks a queued target for recovery.
    var w_retry: types.Waiter = .{ .model_idx = 1, .sla = .agent, .arrive_ns = 0, .est_service_s = 1.0, .fifo_seq = 2 };
    sc.pushQueue(&w_retry, false);
    for ([_]types.Policy{ .fifo, .sticky, .bw_umb }) |pol| {
        sc.policy = pol;
        try t.expectEqual(@as(?usize, 1), policy.selectNextModel(sc.viewLocked(), 10 * std.time.ns_per_s));
    }
    _ = sc.popSubQueue(1, @backingInt(types.SlaClass.agent));
}

test "sioq_switch: routes enforce default-off prefetch, manual switch 409, count_tokens bypass, and background refusal" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dirs = try makeSioqDirs(&tmp, io, gpa);
    defer {
        gpa.free(dirs.a_dir);
        gpa.free(dirs.b_dir);
    }

    var h: @import("idle_unload_test.zig").Harness = .{};
    defer h.deinit();
    try h.setup(3600);
    const srv = h.srv.?;
    var text_stub: @import("drain_test.zig").TestText = .{};
    srv.text = @import("drain_test.zig").TestText.text(&text_stub);
    srv.thinking_switch = false;
    srv.effort_levels = &.{};
    srv.think_close = &.{};
    const gen = try Generation.create(gpa);
    defer gen.destroy();
    try gen.adopt(.{ .name = "custom-a", .dir = dirs.a_dir, .model_type = "stub", .ids = &.{ "custom-a", "alias-a" } });
    var sw: model_switch.Switch = .{ .re = h.reopen(), .gen = gen, .startup_dir = dirs.a_dir, .targets = &.{dirs.b_dir} };
    srv.switch_state = &sw;
    defer srv.switch_state = null;

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    // Default-off: prefetch and sioq endpoints return 404 when scheduler is null.
    const pf_off = try sendReq(srv, a, "POST", "/v1/switch/prefetch", "{\"model\":\"model-b\"}", &.{});
    try t.expectEqual(@as(u16, 404), try pf_off.status());
    const cost_off = try sendReq(srv, a, "GET", "/v1/sioq/switch/cost", "", &.{});
    try t.expectEqual(@as(u16, 404), try cost_off.status());

    // Activate scheduler and verify routes.
    const sc = (try sched_mod.Scheduler.createWithEnabled(srv, &sw, true)).?;
    srv.switch_sched = sc;
    defer {
        srv.switch_sched = null;
        sc.destroy();
    }

    // Manual POST /v1/switch is refused with 409 scheduler_active.
    const sw_refused = try sendReq(srv, a, "POST", "/v1/switch", "{\"model\":\"model-b\"}", &.{});
    try t.expectEqual(@as(u16, 409), try sw_refused.status());
    try t.expect(std.mem.indexOf(u8, sw_refused.body(), "\"scheduler_active\"") != null);

    // Removed adapter routes return 404.
    const adp_get = try sendReq(srv, a, "GET", "/v1/sioq/adapters", "", &.{});
    try t.expectEqual(@as(u16, 404), try adp_get.status());

    // /v1/models returns duplicated IDs including startup --name/--alias.
    const models_resp = try sendReq(srv, a, "GET", "/v1/models", "", &.{});
    try t.expectEqual(@as(u16, 200), try models_resp.status());
    try t.expect(std.mem.indexOf(u8, models_resp.body(), "\"custom-a\"") != null);
    try t.expect(std.mem.indexOf(u8, models_resp.body(), "\"alias-a\"") != null);
    try t.expect(std.mem.indexOf(u8, models_resp.body(), "\"model-b\"") != null);

    // Cost, stats, and config routes work.
    const cost_on = try sendReq(srv, a, "GET", "/v1/sioq/switch/cost", "", &.{});
    try t.expectEqual(@as(u16, 200), try cost_on.status());
    const stats_on = try sendReq(srv, a, "GET", "/v1/sioq/switch/stats", "", &.{});
    try t.expectEqual(@as(u16, 200), try stats_on.status());
    const cfg_on = try sendReq(srv, a, "POST", "/v1/sioq/switch/config", "{\"policy\":\"sticky\"}", &.{});
    try t.expectEqual(@as(u16, 200), try cfg_on.status());
    try t.expect(std.mem.indexOf(u8, cfg_on.body(), "\"sticky\"") != null);

    // Prefetch goes through stage_mod.candidate and rejects unlisted targets.
    const pf_bad = try sendReq(srv, a, "POST", "/v1/switch/prefetch", "{\"model\":\"/etc/passwd\"}", &.{});
    try t.expectEqual(@as(u16, 400), try pf_bad.status());
    try t.expect(std.mem.indexOf(u8, pf_bad.body(), "\"model_not_allowed\"") != null);

    // POST /v1/responses with background: true is refused with 400 before taking a lane.
    const bg_resp = try sendReq(srv, a, "POST", "/v1/responses", "{\"model\":\"model-a\",\"input\":\"hi\",\"background\":true}", &.{});
    try t.expectEqual(@as(u16, 400), try bg_resp.status());
    try t.expect(std.mem.indexOf(u8, bg_resp.body(), "\"param\": \"background\"") != null);
    try t.expect(std.mem.indexOf(u8, bg_resp.body(), "background responses are not supported") != null);

    // /v1/messages/count_tokens bypasses scheduler (even with an unknown model not in allowlist).
    const ct_resp = try sendReq(srv, a, "POST", "/v1/messages/count_tokens", "{\"model\":\"not-in-allowlist\",\"messages\":[]}", &.{});
    try t.expect(std.mem.indexOf(u8, ct_resp.body(), "\"unknown_model\"") == null);
    try t.expectEqual(@as(u64, 0), sc.requests_completed);

    // HandleOpenAi routes through scheduler and refuses unknown models cleanly.
    const unk = try sendReq(srv, a, "POST", "/v1/chat/completions", "{\"model\":\"nope\",\"messages\":[]}", &.{});
    try t.expectEqual(@as(u16, 400), try unk.status());
    try t.expect(std.mem.indexOf(u8, unk.body(), "\"unknown_model\"") != null);

    // Anthropic /v1/messages 400 replies use the Anthropic error envelope.
    const ant_bad = try sendReq(srv, a, "POST", "/v1/messages", "{not-json", &.{});
    try t.expectEqual(@as(u16, 400), try ant_bad.status());
    try t.expect(std.mem.indexOf(u8, ant_bad.body(), "\"type\": \"error\"") != null);
    try t.expect(std.mem.indexOf(u8, ant_bad.body(), "\"invalid_request_error\"") != null);
    const ant_unk = try sendReq(srv, a, "POST", "/v1/messages", "{\"model\":\"nope\",\"messages\":[]}", &.{});
    try t.expectEqual(@as(u16, 400), try ant_unk.status());
    try t.expect(std.mem.indexOf(u8, ant_unk.body(), "\"type\": \"error\"") != null);
    try t.expect(std.mem.indexOf(u8, ant_unk.body(), "\"invalid_request_error\"") != null);

    // postConfig pin_model resolves startup_ids (--name/--alias) and target, and clears on empty/null.
    const pin_id = try sendReq(srv, a, "POST", "/v1/sioq/switch/config", "{\"pin_model\":\"alias-a\"}", &.{});
    try t.expectEqual(@as(u16, 200), try pin_id.status());
    try t.expect(sc.models[0].pinned and !sc.models[1].pinned);
    const pin_body = try std.fmt.allocPrint(a, "{{\"pin_model\":{s}}}", .{try json.stringify(a, .{ .string = dirs.b_dir }, .{})});
    const pin_tgt = try sendReq(srv, a, "POST", "/v1/sioq/switch/config", pin_body, &.{});
    try t.expectEqual(@as(u16, 200), try pin_tgt.status());
    try t.expect(!sc.models[0].pinned and sc.models[1].pinned);
    const unpin = try sendReq(srv, a, "POST", "/v1/sioq/switch/config", "{\"pin_model\":\"\"}", &.{});
    try t.expectEqual(@as(u16, 200), try unpin.status());
    try t.expect(!sc.models[0].pinned and !sc.models[1].pinned);
}

test "sioq_switch: SwitchOutcome copies error messages out of temporary buffers" {
    var tmp_msg = "ephemeral arena error".*;
    const out = types.SwitchOutcome.fail(true, "switch_cooldown", tmp_msg[0..]);
    @memset(&tmp_msg, 'X');
    try t.expect(!out.ok and out.unloaded);
    try t.expectEqualStrings("switch_cooldown", out.err_code);
    try t.expectEqualStrings("ephemeral arena error", out.errMsg());
}

test "sioq_switch: urgent_cut_used caps back-to-back urgent cuts until normal switch" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dirs = try makeSioqDirs(&tmp, io, gpa);
    defer {
        gpa.free(dirs.a_dir);
        gpa.free(dirs.b_dir);
    }
    var h: @import("idle_unload_test.zig").Harness = .{};
    defer h.deinit();
    try h.setup(3600);
    const srv = h.srv.?;
    const gen = try Generation.create(gpa);
    defer gen.destroy();
    try gen.adopt(.{ .name = "model-a", .dir = dirs.a_dir, .model_type = "stub" });
    var sw: model_switch.Switch = .{ .re = h.reopen(), .gen = gen, .startup_dir = dirs.a_dir, .targets = &.{dirs.b_dir} };
    srv.switch_state = &sw;
    defer srv.switch_state = null;
    const sc = (try sched_mod.Scheduler.createWithEnabled(srv, &sw, true)).?;
    defer sc.destroy();

    const now_ns: i96 = 20 * std.time.ns_per_s;
    sc.mutex.lockUncancelable(io);
    defer sc.mutex.unlock(io);
    sc.current_idx = 0;
    sc.last_switch_ns = now_ns;
    sc.last_switch_cost_s = 5.0;
    sc.dwell_mult = 2.0;
    sc.served_lane_s = 0.0;
    sc.completed_in_visit = 0;
    var w_a: types.Waiter = .{ .model_idx = 0, .sla = .batch, .arrive_ns = now_ns, .est_service_s = 1.0 };
    var w_b: types.Waiter = .{ .model_idx = 1, .sla = .interactive, .arrive_ns = now_ns - 10 * std.time.ns_per_s, .est_service_s = 1.0, .est_prefill_s = 0.2 };
    sc.pushQueue(&w_a, false);
    sc.pushQueue(&w_b, false);
    const d1 = policy.selectDecision(sc.viewLocked(), now_ns);
    try t.expectEqual(@as(?usize, 1), d1.target);
    try t.expect(d1.urgent_cut);
    sc.applySwitchOutcomeLocked(0, 1, .{ .ok = true, .timing = .{ .total_ms = 5000 } }, d1.urgent_cut);
    try t.expect(sc.urgent_cut_used);
    sc.last_switch_ns = now_ns;
    // Reverse urgent arrival while model 1 has queued work cannot cut back immediately.
    var w_b2: types.Waiter = .{ .model_idx = 1, .sla = .batch, .arrive_ns = now_ns, .est_service_s = 1.0 };
    var w_a2: types.Waiter = .{ .model_idx = 0, .sla = .interactive, .arrive_ns = now_ns - 10 * std.time.ns_per_s, .est_service_s = 1.0, .est_prefill_s = 0.2 };
    sc.pushQueue(&w_b2, false);
    sc.pushQueue(&w_a2, false);
    const d2 = policy.selectDecision(sc.viewLocked(), now_ns);
    try t.expectEqual(@as(?usize, 1), d2.target);
    try t.expect(!d2.urgent_cut);
    // A normal switch resets urgent_cut_used.
    sc.applySwitchOutcomeLocked(1, 0, .{ .ok = true, .timing = .{ .total_ms = 5000 } }, false);
    try t.expect(!sc.urgent_cut_used);
    // Clear synthetic stack-allocated waiters so coordLoop and destroy exit cleanly.
    sc.active_count = 0;
    sc.active_waiters = @splat(null);
    for (0..sc.model_count) |m| {
        for (0..types.num_classes) |c| {
            while (sc.popSubQueue(m, c) != null) {}
        }
    }
}

test "sioq_switch: auth_gate admits unscoped admin on disabled sioq switch routes" {
    const auth = @import("auth.zig");
    const auth_gate = @import("auth_gate.zig");
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var store = try auth.Store.init(a, &.{"secret"}, "", null, false, &problem);
    defer store.deinit();
    const hdrs = [_]http.Header{.{ .name = "Authorization", .value = "Bearer secret" }};
    const cases = [_]struct { method: []const u8, path: []const u8, has_sw: bool, has_sioq: bool, expect: bool }{
        .{ .method = "POST", .path = "/v1/switch/prefetch", .has_sw = true, .has_sioq = false, .expect = true },
        .{ .method = "POST", .path = "/v1/sioq/switch/config", .has_sw = true, .has_sioq = false, .expect = true },
        .{ .method = "POST", .path = "/v1/switch", .has_sw = true, .has_sioq = false, .expect = false },
        .{ .method = "POST", .path = "/v1/switch/prefetch", .has_sw = true, .has_sioq = true, .expect = false },
        .{ .method = "POST", .path = "/v1/sioq/switch/config", .has_sw = true, .has_sioq = true, .expect = false },
    };
    for (cases) |c| {
        var wire: Wire = .{ .a = a };
        var conn: http.Conn = .{
            .fd = -1,
            .buf = @constCast(""),
            .end = 0,
            .peer = "127.0.0.1",
            .gpa = a,
            .version = "HTTP/1.1",
            .method = c.method,
            .path = c.path,
            .headers = @constCast(&hdrs),
            .write_hooks = .{ .ctx = &wire, .write = Wire.write },
        };
        try t.expectEqual(c.expect, auth_gate.admitWithSwitch(&store, &conn, a, c.has_sw, c.has_sioq));
    }
}

test "sioq_switch: parseSwitchBody and path safety helpers" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ok = prefetch.parseSwitchBody(a, "{\"model\":\"model-b\"}");
    try t.expectEqualStrings("model-b", ok.ok.model);
    try t.expect(prefetch.parseSwitchBody(a, "{}") == .bad);
    try t.expect(prefetch.parseSwitchBody(a, "{\"model\":\"\"}") == .bad);
    try t.expect(!prefetch.isSioqDir(t.io, "relative/model.sioq"));
    try t.expectEqual(@as(u64, 0), prefetch.dirSioqBytes(t.io, "relative/model.sioq"));
}
