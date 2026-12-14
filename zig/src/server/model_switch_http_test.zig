//! `--allow-switch` through real loopback HTTP: states, refusals, the release rule, drain and token parity (#4816).
const std = @import("std");
const json = @import("json");
const cli = @import("cli.zig");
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
const errorMessage = fixture.errorMessage;
const Watched = fixture.Watched;
const Cells = fixture.Cells;
const waitParked = fixture.waitParked;
const waitFor = fixture.waitUntil;
const t = std.testing;

test "switch: a whole switch walks READY -> DRAINING -> UNLOADING -> LOADING -> VERIFYING -> READY and the surfaces follow" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const b_dir = try fx.dir(a, "model-b");

    const before = try request(a, io, srv.port, "GET", "/v1/models", "", "");
    try expectStatus(before, 200);
    try t.expect(std.mem.indexOf(u8, before.body, "\"id\": \"model-a\"") != null);

    const reply = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(reply, 200);
    const obj = (try json.parse(a, reply.body)).ok;
    try t.expectEqualStrings("ready", obj.strField("state").?);
    try t.expectEqualStrings("model-b", obj.strField("model").?);
    try t.expect(obj.get("problem") == null);
    try t.expectEqual(@as(u32, 1), fx.opened.load(.acquire));
    try t.expectEqual(@as(u32, 1), fx.closed.load(.acquire));
    try t.expectEqualSlices(model_switch.State, &.{ .draining, .unloading, .loading, .verifying, .ready }, sw.history[0..sw.history_len]);

    const health = try request(a, io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 200);
    try t.expect(std.mem.indexOf(u8, health.body, "\"object\": \"model_switch\"") != null);
    try t.expect(std.mem.indexOf(u8, health.body, "\"model\": \"model-b\"") != null);
    const load = try request(a, io, srv.port, "GET", "/v1/load", "", "");
    try expectStatus(load, 200);
    try t.expect(std.mem.indexOf(u8, load.body, "\"switch\":") != null);
    try t.expect(std.mem.indexOf(u8, load.body, "\"model\": \"model-b\"") != null);
    const metrics = try request(a, io, srv.port, "GET", "/metrics", "", "");
    try expectStatus(metrics, 200);
    try t.expect(std.mem.indexOf(u8, metrics.body, "tensorfold:model_switch_state{state=\"ready\"} 1") != null);
    const models = try request(a, io, srv.port, "GET", "/v1/models", "", "");
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-b\"") != null);
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-a\"") == null);

    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(chat, 200);
    try t.expectEqualStrings("BBBBBB", messageContent(a, chat.body).?);
}

test "switch: a candidate that does not fit is a 413 no-op and the current model keeps serving" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fixture.device_free = 1 << 20; // a single MiB free on the device: the candidate cannot fit
    fixture.plan_device_need = 4 << 30; // and it needs 4 GiB of device bytes
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    const refused = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-big")), "");
    try expectStatus(refused, 413);
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"model_does_not_fit\"") != null);
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.closed.load(.acquire));
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(chat, 200);
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
    const models = try request(a, io, srv.port, "GET", "/v1/models", "", "");
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-a\"") != null);
}

test "switch: without --allow-switch the route is unknown and no switch field, gauge or listing appears" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    fixture.switching = false; // not one --allow-switch flag: the route, the field and the gauge stay absent
    var args: cli.Args = .{};
    args.no_drafts = true;
    args.keep_warm = 0;
    const srv = try start(&fx, &env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    const refused = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), "");
    try expectStatus(refused, 404);
    try t.expect(std.mem.indexOf(u8, refused.body, "unknown path") != null);
    const health = try request(a, io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 200);
    try t.expect(std.mem.indexOf(u8, health.body, "switch") == null);
    const load = try request(a, io, srv.port, "GET", "/v1/load", "", "");
    try t.expect(std.mem.indexOf(u8, load.body, "\"switch\"") == null);
    const metrics = try request(a, io, srv.port, "GET", "/metrics", "", "");
    try t.expect(std.mem.indexOf(u8, metrics.body, "model_switch_state") == null);
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
}

test "switch: keys gate it (no key, read scope), an admin key switches, and keyed /health stays {\"status\": \"ok\"}" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const key_path = try std.fmt.allocPrint(a, "{s}/keys", .{fx.root});
    try fixture.writeKeyFile(gpa, io, key_path, "app[inference]: infer-secret\nops[admin]: admin-secret\n");
    var args: cli.Args = .{ .api_key_file = key_path };
    args.no_drafts = true;
    args.keep_warm = 0;
    const srv = try start(&fx, &env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const body = try switchBody(a, try fx.dir(a, "model-b"));

    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", body, ""), 401);
    const read_only = try request(a, io, srv.port, "POST", "/v1/switch", body, "infer-secret");
    try expectStatus(read_only, 403);
    try t.expect(std.mem.indexOf(u8, read_only.body, "\"code\": \"insufficient_scope\"") != null);
    const keyed_health = try request(a, io, srv.port, "GET", "/health", "", "admin-secret");
    try expectStatus(keyed_health, 200);
    try t.expectEqualStrings("{\"status\": \"ok\"}", keyed_health.body);
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));

    const allowed = try request(a, io, srv.port, "POST", "/v1/switch", body, "admin-secret");
    try expectStatus(allowed, 200);
    try t.expect(std.mem.indexOf(u8, allowed.body, "\"model\": \"model-b\"") != null);
}

test "switch: while one runs, a second switch is a 409 and inference is a 503 engine_switching with Retry-After" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const b_dir = try fx.dir(a, "model-b");
    fx.hold_open.store(true, .release);
    var first: Background = .{ .a = a, .io = io, .port = srv.port, .path = "/v1/switch", .body = try switchBody(a, b_dir) };
    const first_thread = try std.Thread.spawn(.{}, Background.run, .{&first});
    Cells.opened = &fx;
    waitFor(io, Cells.oneOpen);

    const second = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(second, 409);
    try t.expect(std.mem.indexOf(u8, second.body, "\"code\": \"concurrent_switch\"") != null);
    const inference = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(inference, 503);
    try t.expect(std.mem.indexOf(u8, inference.head, "Retry-After: 30") != null);
    try t.expect(std.mem.indexOf(u8, inference.body, "\"code\": \"engine_switching\"") != null);
    // an admin route that borrows the engine is refused in the same place, not run against a closing engine
    const tokens = try request(a, io, srv.port, "POST", "/v1/tokenize", "{\"prompt\":\"go\"}", "");
    try expectStatus(tokens, 503);
    try t.expect(std.mem.indexOf(u8, tokens.body, "engine_switching") != null);
    const models = try request(a, io, srv.port, "GET", "/v1/models", "", "");
    try t.expectEqual(@as(usize, 0), std.mem.count(u8, models.body, "\"id\":"));
    const ollama = try request(a, io, srv.port, "GET", "/api/tags", "", "");
    try expectStatus(ollama, 200);
    try t.expect(std.mem.indexOf(u8, ollama.body, "\"models\": []") != null);
    const ps = try request(a, io, srv.port, "GET", "/api/ps", "", "");
    try t.expect(std.mem.indexOf(u8, ps.body, "\"models\": []") != null);
    const one = try request(a, io, srv.port, "GET", "/v1/models/model-b", "", "");
    try expectStatus(one, 503);
    const health = try request(a, io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 200);
    try t.expect(std.mem.indexOf(u8, health.body, "\"state\": \"loading\"") != null);

    fx.hold_open.store(false, .release);
    first_thread.join();
    try t.expect(!first.failed);
    try expectStatus(first.reply.?, 200);
    const after = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(after, 200);
    try t.expectEqualStrings("BBBBBB", messageContent(a, after.body).?);
}

test "switch: an in-flight reply finishes before the unload, and a straggler past the deadline never halts A" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    try env.put("TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const b_dir = try fx.dir(a, "model-b");
    try t.expectEqual(@as(u64, 1), sw.drain_s);

    {
        var held: Background = .{ .a = a, .io = io, .port = srv.port, .path = "/v1/chat/completions", .body = try chatBody(a, "@hold", false) };
        const bg = try std.Thread.spawn(.{}, Background.run, .{&held});
        Cells.model = &fx.a;
        waitFor(io, Cells.activeOne);
        var switching: Background = .{ .a = a, .io = io, .port = srv.port, .path = "/v1/switch", .body = try switchBody(a, b_dir) };
        const sw_thread = try std.Thread.spawn(.{}, Background.run, .{&switching});
        Watched.see(&sw, .draining, io);
        fx.a.release.store(true, .release);
        bg.join();
        try t.expect(!held.failed);
        try expectStatus(held.reply.?, 200);
        try t.expect(std.mem.indexOf(u8, held.reply.?.body, "\"finish_reason\": \"stop\"") != null);
        try t.expect(std.mem.indexOf(u8, held.reply.?.body, "cancelled by model switch") == null);
        sw_thread.join();
        try expectStatus(switching.reply.?, 200);
        try t.expectEqual(@as(u32, 1), fx.closed.load(.acquire));
    }
    {
        var slow: Background = .{ .a = a, .io = io, .port = srv.port, .path = "/v1/chat/completions", .body = try chatBody(a, "@hold", false) };
        const bg = try std.Thread.spawn(.{}, Background.run, .{&slow});
        Cells.model = &fx.b; // the model the first switch published
        waitFor(io, Cells.activeOne);
        const started = std.Io.Clock.awake.now(io);
        const reply = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
        const spent = started.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
        try expectStatus(reply, 503);
        try t.expect(std.mem.indexOf(u8, reply.body, "\"code\": \"switch_drain_timeout\"") != null);
        try t.expect(spent >= std.time.ns_per_s); // the deadline bounded the wait, it did not skip it
        // a straggler past the deadline never halts the live engine: B keeps serving and the state is clean
        try t.expectEqual(@as(u32, 0), fx.b.halts.load(.acquire));
        try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
        try t.expectEqualStrings("", sw.problem);
        try t.expect(sw.cooldown_until_ns.load(.acquire) > 0);
        const health = try request(a, io, srv.port, "GET", "/health", "", "");
        try expectStatus(health, 200);
        try t.expect(std.mem.indexOf(u8, health.body, "\"problem\"") == null);
        fx.b.release.store(true, .release);
        bg.join();
        try t.expect(!slow.failed);
        try expectStatus(slow.reply.?, 200); // the held reply finished on its own
        try t.expect(std.mem.indexOf(u8, slow.reply.?.body, "cancelled by model switch") == null);
        try t.expectEqual(@as(u32, 0), fx.b.halts.load(.acquire));
    }
}

test "switch: an incomplete release fails closed, and neither a retry nor unrelated host recovery loads over it" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    // the outgoing model reports 16 GiB and its close gives back only 8: the process keeps the other half
    fx.a.memory_bytes = 16 << 30;
    fx.refund = 8 << 30;
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const b_dir = try fx.dir(a, "model-b");

    const failed = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(failed, 503);
    try t.expect(std.mem.indexOf(u8, failed.body, "\"code\": \"model_memory_not_released\"") != null);
    try t.expectEqual(model_switch.State.switch_failed, sw.state.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire)); // nothing loaded over unreleased memory
    try t.expectEqual(@as(u64, 16 << 30), sw.readings.baseline_bytes);
    const health = try request(a, io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 503);
    try t.expect(std.mem.indexOf(u8, health.body, "\"state\": \"switch_failed\"") != null);
    try t.expect(std.mem.indexOf(u8, health.body, "pre-load baseline") != null);
    const metrics = try request(a, io, srv.port, "GET", "/metrics", "", "");
    try t.expect(std.mem.indexOf(u8, metrics.body, "state=\"switch_failed\"") != null);
    const inference = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(inference, 503);
    try t.expect(std.mem.indexOf(u8, inference.body, "engine_switching") != null);

    // an unrelated process freeing this host's memory is not this model's release: the backend ledger is unchanged
    fixture.host_free +|= 16 << 30;
    const retried = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(retried, 503);
    try t.expect(std.mem.indexOf(u8, retried.body, "model_memory_not_released") != null);
    try t.expectEqual(@as(u64, 16 << 30), sw.readings.baseline_bytes);
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    try t.expectEqual(model_switch.State.switch_failed, sw.state.load(.acquire));
}

test "switch: a verified close that then fails to load may be retried" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fx.a.memory_bytes = 256 << 20; // a close that does return A's memory
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const b_dir = try fx.dir(a, "model-b");
    fx.fail_open.store(true, .release);

    const failed = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(failed, 503);
    try t.expect(std.mem.indexOf(u8, failed.body, "model_switch_load_failed") != null);
    try t.expectEqual(@as(u64, 256 << 20), sw.readings.baseline_bytes);
    try t.expectEqual(@as(u64, 256 << 20), sw.readings.released_bytes);
    try t.expect(sw.readings.release_ok);
    try t.expectEqual(@as(u32, 1), fx.opened.load(.acquire)); // the failed open counted

    const retried = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(retried, 200);
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    try t.expectEqual(@as(u32, 2), fx.opened.load(.acquire));
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("BBBBBB", messageContent(a, chat.body).?);
}

test "switch: a load failure fails closed and keeps the server diagnosable" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const b_dir = try fx.dir(a, "model-b");
    fx.fail_open.store(true, .release);

    const failed = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(failed, 503);
    try t.expect(std.mem.indexOf(u8, failed.body, "\"code\": \"model_switch_load_failed\"") != null);
    try t.expect(std.mem.indexOf(u8, failed.body, "shard is missing") != null);
    try t.expectEqual(model_switch.State.switch_failed, sw.state.load(.acquire));
    const health = try request(a, io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 503);
    try t.expect(std.mem.indexOf(u8, health.body, "shard is missing") != null);
    try t.expectEqual(@as(u8, 255), srv.code.load(.acquire));

    const retried = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(retried, 200);
}

test "switch: a tokenizer the server does not serve is refused before any teardown" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    const refused = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-other")), "");
    try expectStatus(refused, 400);
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"tokenizer_mismatch\"") != null);
    try t.expectEqual(@as(u32, 0), fx.closed.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
}

test "switch: a refused C after A to B leaves B serving while resident, parked and reopening" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var args = fixture.switchArgs();
    args.idle_unload = 1; // a real park inside the test
    var sw: model_switch.Switch = undefined;
    const srv = try start(&fx, &env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const c_dir = try fx.dir(a, "model-other"); // a longer name with another tokenizer: the old buffers would restage B as C
    const c = try switchBody(a, c_dir);

    // 1. B resident: C is refused, then B still answers and still lists B
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), ""), 200);
    const refused = try request(a, io, srv.port, "POST", "/v1/switch", c, "");
    try expectStatus(refused, 400);
    try t.expectEqualStrings("BBBBBB", messageContent(a, (try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "")).body).?);
    try t.expect(std.mem.indexOf(u8, (try request(a, io, srv.port, "GET", "/v1/models", "", "")).body, "\"id\": \"model-b\"") != null);

    // 2. B parked: C is still refused, and the wake reloads B, not C
    waitParked(a, io, srv.port);
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", c, ""), 400);
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(chat, 200);
    try t.expectEqualStrings("BBBBBB", messageContent(a, chat.body).?);

    // 3. B reopening: C is refused while a reload holds the open, and that reload still publishes B
    waitParked(a, io, srv.port);
    const opens_before = fx.opened.load(.acquire);
    fx.hold_open.store(true, .release);
    var reload: Background = .{ .a = a, .io = io, .port = srv.port, .path = "/v1/chat/completions", .body = try chatBody(a, "plain", false) };
    const bg = try std.Thread.spawn(.{}, Background.run, .{&reload});
    Cells.opened = &fx;
    Cells.opened_before = opens_before;
    waitFor(io, Cells.moreOpens);
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", c, ""), 400);
    fx.hold_open.store(false, .release);
    bg.join();
    try expectStatus(reload.reply.?, 200);
    try t.expectEqualStrings("BBBBBB", messageContent(a, reload.reply.?.body).?);
    try t.expect(std.mem.indexOf(u8, (try request(a, io, srv.port, "GET", "/v1/models", "", "")).body, "\"id\": \"model-b\"") != null);
}

test "switch: with --idle-unload the manager's own close and reopen serve the switch" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var args: cli.Args = .{ .idle_unload = 60 };
    args.no_drafts = true;
    args.keep_warm = 0;
    var sw: model_switch.Switch = undefined;
    const srv = try start(&fx, &env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    const reply = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), "");
    try expectStatus(reply, 200);
    try t.expectEqualStrings("model-b", (try json.parse(a, reply.body)).ok.strField("model").?);
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("BBBBBB", messageContent(a, chat.body).?);
    try t.expect(fx.closed.load(.acquire) >= 1);
    const models = try request(a, io, srv.port, "GET", "/v1/models", "", "");
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-b\"") != null);
}

test "switch: away and back gives model A the exact tokens a fresh server serves" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const body = try chatBody(a, "plain", false);

    var fresh_sw: model_switch.Switch = undefined;
    const fresh = try startSwitch(&fx, &env, &fresh_sw);
    defer t.expectEqual(@as(u8, 0), stop(fresh)) catch @panic("the server did not stop cleanly");
    const reference = try request(a, io, fresh.port, "POST", "/v1/chat/completions", body, "");
    try expectStatus(reference, 200);
    try t.expectEqualStrings("AAAA", messageContent(a, reference.body).?);

    fx.opened.store(0, .release);
    fx.closed.store(0, .release);
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), ""), 200);
    const away = try request(a, io, srv.port, "POST", "/v1/chat/completions", body, "");
    try t.expectEqualStrings("BBBBBB", messageContent(a, away.body).?);
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-a")), ""), 200);
    const after = try request(a, io, srv.port, "POST", "/v1/chat/completions", body, "");
    try expectStatus(after, 200);
    const ref = (try json.parse(a, reference.body)).ok;
    const got = (try json.parse(a, after.body)).ok;
    try t.expectEqualStrings(ref.get("choices").?.items().?[0].get("message").?.strField("content").?, got.get("choices").?.items().?[0].get("message").?.strField("content").?);
    try t.expectEqual(ref.get("usage").?.get("completion_tokens").?.int64().?, got.get("usage").?.get("completion_tokens").?.int64().?);
    try t.expectEqualStrings("AAAA", messageContent(a, after.body).?);
    const models = try request(a, io, srv.port, "GET", "/v1/models", "", "");
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-a\"") != null);
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-b\"") == null);
}
