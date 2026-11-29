//! `--allow-switch` through real loopback HTTP: states, refusals, drain and memory rules, token parity.
const std = @import("std");
const json = @import("json");
const cli = @import("cli.zig");
const model_switch = @import("model_switch.zig");
const fixture = @import("model_switch_test.zig");
const Fixture = fixture.Fixture;
const start = fixture.start;
const startSwitch = fixture.startSwitch;
const stop = fixture.stop;
const request = fixture.request;
const fake_free = &fixture.fake_free;
const Background = fixture.Background;
const chatBody = fixture.chatBody;
const switchBody = fixture.switchBody;
const expectStatus = fixture.expectStatus;
const messageContent = fixture.messageContent;
const errorMessage = fixture.errorMessage;

const Watched = fixture.Watched;
const Cells = fixture.Cells;
const waitFor = fixture.waitUntil;
const t = std.testing;

test "switch: a whole switch walks READY -> DRAINING -> UNLOADING -> LOADING -> VERIFYING -> READY and the surfaces follow" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fake_free.store(64 << 30, .release);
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
    // the state sequence: every state once, in order
    try t.expectEqualSlices(model_switch.State, &.{ .draining, .unloading, .loading, .verifying, .ready }, sw.history[0..sw.history_len]);

    // /health, /v1/load, /metrics and /v1/models all carry the switch
    const health = try request(a, io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 200);
    try t.expect(std.mem.indexOf(u8, health.body, "\"object\": \"model_switch\"") != null);
    try t.expect(std.mem.indexOf(u8, health.body, "\"model\": \"model-b\"") != null);
    const load = try request(a, io, srv.port, "GET", "/v1/load", "", "");
    try expectStatus(load, 200);
    try t.expect(std.mem.indexOf(u8, load.body, "\"switch\":") != null);
    const metrics = try request(a, io, srv.port, "GET", "/metrics", "", "");
    try expectStatus(metrics, 200);
    try t.expect(std.mem.indexOf(u8, metrics.body, "tensorfold:model_switch_state{state=\"ready\"} 1") != null);
    const models = try request(a, io, srv.port, "GET", "/v1/models", "", "");
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-b\"") != null);
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-a\"") == null);

    // the new model answers with its own bytes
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
    fake_free.store(1 << 30, .release); // 1 GiB free: the 4M-token candidate's KV cannot fit it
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
    // nothing was torn down: no close, no open, still ready
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.closed.load(.acquire));
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    // and the model in service still answers with the same tokens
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
    fake_free.store(64 << 30, .release);
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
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
    fake_free.store(64 << 30, .release);
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const key_path = try std.fmt.allocPrint(a, "{s}/keys", .{fx.root});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = key_path, .data = "app[inference]: infer-secret\nops[admin]: admin-secret\n" });
    var args: cli.Args = .{ .allow_switch = true, .api_key_file = key_path };
    args.no_drafts = true;
    args.keep_warm = 0;
    const srv = try start(&fx, &env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const body = try switchBody(a, try fx.dir(a, "model-b"));

    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", body, ""), 401);
    const read_only = try request(a, io, srv.port, "POST", "/v1/switch", body, "infer-secret");
    try expectStatus(read_only, 403);
    try t.expect(std.mem.indexOf(u8, read_only.body, "\"code\": \"insufficient_scope\"") != null);
    // the keyed health body an admin gets is byte-for-byte the one main sends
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
    fake_free.store(64 << 30, .release);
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
    // the listing is empty while the switch runs, and health names the state
    const models = try request(a, io, srv.port, "GET", "/v1/models", "", "");
    try t.expectEqual(@as(usize, 0), std.mem.count(u8, models.body, "\"id\":"));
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

test "switch: an in-flight reply finishes before the unload, and a straggler ends \"cancelled by model switch\"" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fake_free.store(64 << 30, .release);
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

    // 1. a held reply inside the drain's window finishes whole, then the switch closes and opens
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
    // 2. a straggler outlasting the deadline is halted with the switch's own reason, and the switch goes on
    {
        var slow: Background = .{ .a = a, .io = io, .port = srv.port, .path = "/v1/chat/completions", .body = try chatBody(a, "@hold", false) };
        const bg = try std.Thread.spawn(.{}, Background.run, .{&slow});
        Cells.model = &fx.b; // the model the first switch published
        waitFor(io, Cells.activeOne);
        const started = std.Io.Clock.awake.now(io);
        const reply = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
        const spent = started.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
        bg.join();
        try expectStatus(reply, 200);
        try t.expect(spent >= std.time.ns_per_s); // the deadline bounded the wait, it did not skip it
        try t.expect(!slow.failed);
        try t.expectEqualStrings(model_switch.cancel_reason, errorMessage(a, slow.reply.?.body) orelse "");
        try t.expect(fx.b.halts.load(.acquire) >= 1);
        try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    }
}

test "switch: an incomplete release fails closed, keeps its baseline and a retry never loads over it" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fake_free.store(64 << 30, .release);
    // model A reports 256 MiB of device memory; the close returns none of it
    fx.a.memory_bytes = 256 << 20;
    fx.release_on_close.store(false, .release);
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
    try t.expectEqual(@as(u64, 256 << 20), sw.baseline_bytes);
    try t.expectEqual(@as(u64, 0), sw.released_bytes);
    // the server stays up and diagnosable: health 503 with the problem, /memory and /metrics still answer
    const health = try request(a, io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 503);
    try t.expect(std.mem.indexOf(u8, health.body, "\"state\": \"switch_failed\"") != null);
    try t.expect(std.mem.indexOf(u8, health.body, "did not return") != null);
    const memory = try request(a, io, srv.port, "GET", "/memory", "", "");
    try expectStatus(memory, 503);
    try t.expect(std.mem.indexOf(u8, memory.body, "\"switch\"") != null);
    const metrics = try request(a, io, srv.port, "GET", "/metrics", "", "");
    try t.expect(std.mem.indexOf(u8, metrics.body, "state=\"switch_failed\"") != null);
    const inference = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(inference, 503);
    try t.expect(std.mem.indexOf(u8, inference.body, "engine_switching") != null);

    // the real pre-load baseline is kept: the retry sees no return either and refuses again, loading nothing
    fx.release_on_close.store(true, .release);
    const retried = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(retried, 503);
    try t.expect(std.mem.indexOf(u8, retried.body, "model_memory_not_released") != null);
    try t.expectEqual(@as(u64, 256 << 20), sw.baseline_bytes); // not reset to the closed engine's zero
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
    fake_free.store(64 << 30, .release);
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
    try t.expectEqual(@as(u64, 256 << 20), sw.baseline_bytes);
    try t.expectEqual(@as(u64, 256 << 20), sw.released_bytes); // the close returned it: retained for the retry
    try t.expect(sw.release_ok);
    try t.expectEqual(@as(u32, 1), fx.opened.load(.acquire)); // the failed open counted

    // the release stands: a retry opens the candidate and serves it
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
    fake_free.store(64 << 30, .release);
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
    try t.expectEqual(@as(u8, 255), srv.code.*); // the server itself never stopped

    // and a later call retries the same candidate once its problem is gone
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
    fake_free.store(64 << 30, .release);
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

test "switch: with --idle-unload the manager's own close and reopen serve the switch" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fake_free.store(64 << 30, .release);
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var args: cli.Args = .{ .allow_switch = true, .idle_unload = 60 };
    args.no_drafts = true;
    args.keep_warm = 0;
    var sw: model_switch.Switch = undefined;
    const srv = try start(&fx, &env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    const reply = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), "");
    try expectStatus(reply, 200);
    try t.expectEqualStrings("model-b", (try json.parse(a, reply.body)).ok.strField("model").?);
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    // the manager published the new engine: it answers, and the old one closed once through its own path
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
    fake_free.store(64 << 30, .release);
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const body = try chatBody(a, "plain", false);

    // 1. a fresh server serving model A: the reference
    var fresh_sw: model_switch.Switch = undefined;
    const fresh = try startSwitch(&fx, &env, &fresh_sw);
    defer t.expectEqual(@as(u8, 0), stop(fresh)) catch @panic("the server did not stop cleanly");
    const reference = try request(a, io, fresh.port, "POST", "/v1/chat/completions", body, "");
    try expectStatus(reference, 200);
    try t.expectEqualStrings("AAAA", messageContent(a, reference.body).?); // A's own bytes, not B's six

    // 2. another server switched away to B and back to A, asked the same question
    fx.opened.store(0, .release);
    fx.closed.store(0, .release);
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), ""), 200);
    const away = try request(a, io, srv.port, "POST", "/v1/chat/completions", body, "");
    try t.expectEqualStrings("BBBBBB", messageContent(a, away.body).?); // the away model really answered
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-a")), ""), 200);
    const after = try request(a, io, srv.port, "POST", "/v1/chat/completions", body, "");
    try expectStatus(after, 200);
    // the same tokens: the message content and the completion count match byte for byte, so the wrong model shows
    const ref = (try json.parse(a, reference.body)).ok;
    const got = (try json.parse(a, after.body)).ok;
    try t.expectEqualStrings(ref.get("choices").?.items().?[0].get("message").?.strField("content").?, got.get("choices").?.items().?[0].get("message").?.strField("content").?);
    try t.expectEqual(ref.get("usage").?.get("completion_tokens").?.int64().?, got.get("usage").?.get("completion_tokens").?.int64().?);
    try t.expectEqualStrings("AAAA", messageContent(a, after.body).?);
    const models = try request(a, io, srv.port, "GET", "/v1/models", "", "");
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-a\"") != null);
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-b\"") == null);
}
