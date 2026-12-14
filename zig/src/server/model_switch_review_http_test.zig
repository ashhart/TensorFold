//! The review's `--allow-switch` blockers through real loopback HTTP (#4816): admission, readings, routes, lifetime.
const std = @import("std");
const json = @import("json");
const model_switch = @import("model_switch.zig");
const fixture = @import("model_switch_fixture.zig");
const Fixture = fixture.Fixture;
const start = fixture.start;
const startSwitch = fixture.startSwitch;
const stop = fixture.stop;
const request = fixture.request;
const Background = fixture.Background;
const chatBody = fixture.chatBody;
const switchBody = fixture.switchBody;
const expectStatus = fixture.expectStatus;
const messageContent = fixture.messageContent;
const Cells = fixture.Cells;
const waitFor = fixture.waitUntil;
const t = std.testing;

const gib: u64 = 1 << 30;

/// One fixture, one server on model A: what every test here starts with.
const Case = struct {
    fx: Fixture,
    env: std.process.Environ.Map,
    arena: std.heap.ArenaAllocator,

    fn init(tmp: *std.testing.TmpDir) !Case {
        const gpa = t.allocator;
        return .{ .fx = try Fixture.init(gpa, t.io, tmp), .env = std.process.Environ.Map.init(gpa), .arena = .init(gpa) };
    }

    fn a(c: *Case) std.mem.Allocator {
        return c.arena.allocator();
    }

    fn deinit(c: *Case) void {
        c.arena.deinit();
        c.env.deinit();
        c.fx.deinit();
    }

    fn envs(c: *Case) !void {
        try c.env.put("TENSORFOLD_NO_LIVE", "1");
    }
};

test "switch review: a 16 GiB B fits a 24 GiB card once A's own 16 GiB are credited, and a 24 GiB B is a 413" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    // the device the review names: 24 GiB in all, 16 GiB of model A live, 8 GiB free, 1 GiB kept for the backend
    c.fx.a.memory_bytes = 16 * gib;
    fixture.device_capacity = 24 * gib;
    fixture.device_free = 8 * gib;
    fixture.device_reserve = gib;
    fixture.plan_device_need = 16 * gib;
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&c.fx, &c.env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    // a 24 GiB candidate on the same card is past the 23 GiB its close leaves
    fixture.plan_device_need = 24 * gib;
    const refused = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, try c.fx.dir(a, "model-b")), "");
    try expectStatus(refused, 413);
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"model_does_not_fit\"") != null);
    try t.expect(std.mem.indexOf(u8, refused.body, "23552 MiB") != null); // the 23 GiB A's close leaves
    try t.expectEqual(@as(u32, 0), c.fx.closed.load(.acquire)); // and nothing was torn down
    // a 16 GiB candidate is admitted: A's own 16 GiB are credited before the close
    fixture.plan_device_need = 16 * gib;
    sw.cache.reset(); // this test changes the planner's own setting outside a folder edit
    try expectStatus(try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, try c.fx.dir(a, "model-b")), ""), 200);
}

test "switch review: a stand-in OOM leaves READY with no readings, and the next call starts clean" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    c.fx.a.memory_bytes = 2 * gib; // A's own bytes, so a captured baseline is not zero
    fixture.stand_in_fail = true;
    var args = fixture.switchArgs();
    args.idle_unload = 60; // the manager owns the stand-in and cannot allocate one
    var sw: model_switch.Switch = undefined;
    const srv = try start(&c.fx, &c.env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const b_dir = try c.fx.dir(a, "model-b");
    const refused = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(refused, 503);
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"model_not_closed\"") != null);
    // A keeps serving and the attempt left nothing of itself behind
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    try t.expectEqual(@as(u32, 0), c.fx.closed.load(.acquire));
    try t.expectEqual(@as(usize, 0), sw.problem.len);
    try t.expect(!sw.readings.started and sw.readings.baseline_bytes == 0 and sw.readings.released_bytes == 0);
    try t.expect(sw.plan == null);
    const chat = try request(a, t.io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
    // the next call is admitted: the stand-in allocates, and its readings are this sequence's own
    fixture.stand_in_fail = false;
    const reply = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(reply, 200);
    const obj = (try json.parse(a, reply.body)).ok;
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    try t.expectEqual(@as(i64, 2 * @as(i64, @intCast(gib))), obj.get("baseline_bytes").?.int64().?);
}

test "switch review: the 200 reply carries the sequence's own baseline and released bytes" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    c.fx.a.memory_bytes = 8 * gib; // /memory names A's bytes, and the close gives all of them back
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&c.fx, &c.env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const reply = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, try c.fx.dir(a, "model-b")), "");
    try expectStatus(reply, 200);
    const obj = (try json.parse(a, reply.body)).ok;
    try t.expectEqual(@as(i64, 8 * @as(i64, @intCast(gib))), obj.get("baseline_bytes").?.int64().?); // what A held before its close
    try t.expectEqual(@as(i64, 8 * @as(i64, @intCast(gib))), obj.get("released_bytes").?.int64().?); // what the ledger says came back
    try t.expectEqualStrings("model-b", obj.strField("model").?);
    // the readings are the reply's, not the next call's: /health is ready with none of them
    const health = try request(a, t.io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 200);
    try t.expectEqual(@as(i64, 0), (try json.parse(a, health.body)).ok.get("switch").?.get("baseline_bytes").?.int64().?);
}

test "switch review: a retry after a failed release never flaps /health back to 200" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    c.fx.a.memory_bytes = 8 * gib;
    c.fx.release_on_close.store(false, .release); // the close gives nothing back
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&c.fx, &c.env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const b_dir = try c.fx.dir(a, "model-b");
    try expectStatus(try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), ""), 503);
    try t.expectEqual(model_switch.State.switch_failed, sw.state.load(.acquire));
    try expectStatus(try request(a, t.io, srv.port, "GET", "/health", "", ""), 503);
    // the retry is refused by the release ledger before it leaves switch_failed, so /health never reads 200
    const retry = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(retry, 503);
    try t.expect(std.mem.indexOf(u8, retry.body, "\"code\": \"model_memory_not_released\"") != null);
    try t.expectEqual(model_switch.State.switch_failed, sw.state.load(.acquire));
    try expectStatus(try request(a, t.io, srv.port, "GET", "/health", "", ""), 503);
    try t.expectEqual(@as(u32, 1), c.fx.closed.load(.acquire)); // no second close, no candidate opened
    try t.expectEqual(@as(u32, 0), c.fx.opened.load(.acquire));
}

test "switch review: the status and listing routes answer while the outgoing weights are unloading" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    c.fx.a.memory_bytes = 4 * gib;
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&c.fx, &c.env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const b_dir = try c.fx.dir(a, "model-b");
    c.fx.close_entered.reset();
    c.fx.hold_close.store(true, .release);
    var first: Background = .{ .a = a, .io = t.io, .port = srv.port, .path = "/v1/switch", .body = try switchBody(a, b_dir) };
    const first_thread = try std.Thread.spawn(.{}, Background.run, .{&first});
    // the close is under way: the engine's weights are leaving, and nothing may hold the switch's lock for it
    c.fx.close_entered.waitUncancelable(t.io);
    try t.expectEqual(model_switch.State.unloading, sw.state.load(.acquire));
    const health = try request(a, t.io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 200);
    try t.expect(std.mem.indexOf(u8, health.body, "\"state\": \"unloading\"") != null);
    const metrics = try request(a, t.io, srv.port, "GET", "/metrics", "", "");
    try t.expect(std.mem.indexOf(u8, metrics.body, "tensorfold:model_switch_state{state=\"unloading\"} 1") != null);
    try t.expectEqual(@as(usize, 0), std.mem.count(u8, (try request(a, t.io, srv.port, "GET", "/v1/models", "", "")).body, "\"id\":"));
    const load = try request(a, t.io, srv.port, "GET", "/v1/load", "", "");
    try t.expect(std.mem.indexOf(u8, load.body, "\"state\": \"unloading\"") != null);
    const memory = try request(a, t.io, srv.port, "GET", "/memory", "", "");
    try expectStatus(memory, 200);
    c.fx.close_release.set(t.io);
    first_thread.join();
    try t.expect(!first.failed);
    try expectStatus(first.reply.?, 200);
    try expectStatus(try request(a, t.io, srv.port, "GET", "/health", "", ""), 200);
}

test "switch review: the imprint, graph and voices routes are refused while a switch owns the engine" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&c.fx, &c.env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const b_dir = try c.fx.dir(a, "model-b");
    c.fx.hold_open.store(true, .release);
    var first: Background = .{ .a = a, .io = t.io, .port = srv.port, .path = "/v1/switch", .body = try switchBody(a, b_dir) };
    const first_thread = try std.Thread.spawn(.{}, Background.run, .{&first});
    Cells.opened = &c.fx;
    waitFor(t.io, Cells.oneOpen);
    // every route that borrows the engine or its metadata is refused in the same place
    for ([_]struct { []const u8, []const u8 }{
        .{ "DELETE", "/v1/imprint" },
        .{ "GET", "/v1/slide/graph" },
        .{ "GET", "/v1/voices" },
    }) |route| {
        const reply = try request(a, t.io, srv.port, route[0], route[1], "", "");
        try expectStatus(reply, 503);
        try t.expect(std.mem.indexOf(u8, reply.body, "engine_switching") != null);
    }
    c.fx.hold_open.store(false, .release);
    first_thread.join();
    try expectStatus(first.reply.?, 200);
}

test "switch review: the benchmark manifest answers with no environment map at all" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    const a = c.a();
    var sw: model_switch.Switch = undefined;
    const srv = try fixture.startWithoutEnv(&c.fx, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const manifest = try request(a, t.io, srv.port, "GET", "/v1/benchmark/manifest", "", "");
    try expectStatus(manifest, 200);
    try t.expect(std.mem.indexOf(u8, manifest.body, "\"backend\"") != null);
    try expectStatus(try request(a, t.io, srv.port, "GET", "/health", "", ""), 200);
}

test "switch review: a server that pre-resolves no identity captures its own text and switches with it" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    // no `switch_identity`: `serve.run` installs the first generation through the real `switch_text.capture`
    fixture.identity_resolved = false;
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&c.fx, &c.env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const health = try request(a, t.io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 200);
    try t.expect(std.mem.indexOf(u8, health.body, "\"model\": \"model-a\"") != null);
    try t.expect(std.mem.indexOf(u8, health.body, "\"state\": \"ready\"") != null);
    const models = try request(a, t.io, srv.port, "GET", "/v1/models", "", "");
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-a\"") != null);
    // the captured identity is the one a candidate is compared with, so this switch is admitted
    const switched = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, try c.fx.dir(a, "model-b")), "");
    try expectStatus(switched, 200);
    const chat = try request(a, t.io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("BBBBBB", messageContent(a, chat.body).?);
}

test "switch review: startup --alias is served by the listings and the one-model route before any switch" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    var args = fixture.switchArgs();
    args.alias = &.{"served-alias"};
    var sw: model_switch.Switch = undefined;
    const srv = try start(&c.fx, &c.env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const models = try request(a, t.io, srv.port, "GET", "/v1/models", "", "");
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-a\"") != null);
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"served-alias\"") != null);
    try expectStatus(try request(a, t.io, srv.port, "GET", "/v1/models/served-alias", "", ""), 200);
    const tags = try request(a, t.io, srv.port, "GET", "/api/tags", "", "");
    try t.expect(std.mem.indexOf(u8, tags.body, "served-alias") != null);
    const health = try request(a, t.io, srv.port, "GET", "/health", "", "");
    try t.expect(std.mem.indexOf(u8, health.body, "\"model\": \"model-a\"") != null);
    // a switch keeps the served name's own id, and the alias names nothing it no longer serves
    try expectStatus(try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, try c.fx.dir(a, "model-b")), ""), 200);
    const after = try request(a, t.io, srv.port, "GET", "/v1/models", "", "");
    try t.expect(std.mem.indexOf(u8, after.body, "\"id\": \"model-b\"") != null);
    try t.expect(std.mem.indexOf(u8, after.body, "served-alias") == null);
}
