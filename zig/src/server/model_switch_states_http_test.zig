//! `--allow-switch` states a whole switch may end in (#4816): production defaults, refusals, drain, keys and idle.
const std = @import("std");
const json = @import("json");
const model_switch = @import("model_switch.zig");
const fixture = @import("model_switch_test.zig");
const Fixture = fixture.Fixture;
const start = fixture.start;
const startSwitch = fixture.startSwitch;
const startOwned = fixture.startOwned;
const switchArgs = fixture.switchArgs;
const writeInto = fixture.writeInto;
const stop = fixture.stop;
const request = fixture.request;
const fake_free = &fixture.fake_free;
const Background = fixture.Background;
const chatBody = fixture.chatBody;
const switchBody = fixture.switchBody;
const expectStatus = fixture.expectStatus;
const messageContent = fixture.messageContent;
const waitParked = fixture.waitParked;
const Cells = fixture.Cells;
const Watched = fixture.Watched;
const waitFor = fixture.waitUntil;
const t = std.testing;

test "switch: serve.run's own --allow-switch allocation answers with its defaults" {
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
    // no caller-built state: serve.run creates the production one from gpa
    const srv = try startOwned(&fx, &env);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    const health = try request(a, io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 200);
    try t.expect(std.mem.indexOf(u8, health.body, "\"object\": \"model_switch\"") != null);
    try t.expect(std.mem.indexOf(u8, health.body, "\"state\": \"ready\"") != null);
    try t.expect(std.mem.indexOf(u8, health.body, "\"model\": \"model-a\"") != null);
    const reply = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), "");
    try expectStatus(reply, 200);
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("BBBBBB", messageContent(a, chat.body).?);
}

test "switch: a candidate larger than the device is a 413 no-op" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fake_free.store(64 << 30, .release);
    fx.a.memory_bytes = 256 << 20;
    fx.a.memory_limit = 1 << 30; // the engine reports a 1 GiB device: the candidate's KV and reserve cannot fit
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    const refused = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), "");
    try expectStatus(refused, 413);
    try t.expect(std.mem.indexOf(u8, refused.body, "never fit") != null);
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.closed.load(.acquire));
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
}

test "switch: a host that reports no free memory refuses the candidate and keeps the model serving" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fixture.no_probe.store(true, .release);
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    const refused = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), "");
    try expectStatus(refused, 503);
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"model_capacity_unknown\"") != null);
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.closed.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
}

test "switch: a reply still running after the drain deadline keeps the current model serving" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fake_free.store(64 << 30, .release);
    fixture.halt_ignored.store(true, .release); // the deadline's halt does nothing: the reply outlives it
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

    var held: Background = .{ .a = a, .io = io, .port = srv.port, .path = "/v1/chat/completions", .body = try chatBody(a, "@hold", false) };
    const bg = try std.Thread.spawn(.{}, Background.run, .{&held});
    Cells.model = &fx.a;
    waitFor(io, Cells.activeOne);
    const reply = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(reply, 503);
    try t.expect(std.mem.indexOf(u8, reply.body, "\"code\": \"switch_drain_timeout\"") != null);
    // nothing was torn down: the engine was never closed, and the model in service still answers
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.closed.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    fx.a.release.store(true, .release);
    bg.join();
    try expectStatus(held.reply.?, 200);
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
    const models = try request(a, io, srv.port, "GET", "/v1/models", "", "");
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-a\"") != null);
}

test "switch: keyed /health stays the bare status in every switch state and failure" {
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
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = key_path, .data = "ops[admin]: admin-secret\n" });
    var args = switchArgs();
    args.api_key_file = key_path;
    const srv = try start(&fx, &env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const b_dir = try fx.dir(a, "model-b");

    // while the switch runs: a bare ok, no model, no problem, no folder
    fx.hold_open.store(true, .release);
    var first: Background = .{ .a = a, .io = io, .port = srv.port, .path = "/v1/switch", .body = try switchBody(a, b_dir), .key = "admin-secret" };
    const sw_thread = try std.Thread.spawn(.{}, Background.run, .{&first});
    Watched.see(&sw, .loading, io);
    for ([_][]const u8{ "", "admin-secret" }) |key| {
        const health = try request(a, io, srv.port, "GET", "/health", "", key);
        try expectStatus(health, 200);
        try t.expectEqualStrings("{\"status\": \"ok\"}", health.body);
    }
    fx.hold_open.store(false, .release);
    sw_thread.join();
    try expectStatus(first.reply.?, 200);

    // a failed switch keeps it bare too: unavailable, and nothing else
    fx.fail_open.store(true, .release);
    const failed = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-a")), "admin-secret");
    try expectStatus(failed, 503);
    for ([_][]const u8{ "", "admin-secret" }) |key| {
        const health = try request(a, io, srv.port, "GET", "/health", "", key);
        try expectStatus(health, 503);
        try t.expectEqualStrings("{\"status\": \"unavailable\"}", health.body);
    }
}

test "switch: after A to B an idle park and wake reloads B" {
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
    var args = switchArgs();
    args.idle_unload = 1; // a one-second window: the park happens inside the test
    var sw: model_switch.Switch = undefined;
    const srv = try start(&fx, &env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), ""), 200);
    waitParked(a, io, srv.port); // the idle manager parks the new model on its own timer
    // the wake reloads the checkpoint the switch published, not the startup one
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(chat, 200);
    try t.expectEqualStrings("BBBBBB", messageContent(a, chat.body).?);
    try t.expectEqual(@as(u32, 2), fx.opened.load(.acquire)); // the switch's own open, then the wake's
    const models = try request(a, io, srv.port, "GET", "/v1/models", "", "");
    try t.expect(std.mem.indexOf(u8, models.body, "\"id\": \"model-b\"") != null);
}

test "switch: inference refused during a switch does not reload a parked engine" {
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
    var args = switchArgs();
    args.idle_unload = 1;
    var sw: model_switch.Switch = undefined;
    const srv = try start(&fx, &env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), ""), 200);
    waitParked(a, io, srv.port); // B is parked: the next inference would reload it
    // a switch back to A stands in LOADING while inference is refused
    fx.hold_open.store(true, .release);
    var back: Background = .{ .a = a, .io = io, .port = srv.port, .path = "/v1/switch", .body = try switchBody(a, try fx.dir(a, "model-a")) };
    const sw_thread = try std.Thread.spawn(.{}, Background.run, .{&back});
    Watched.see(&sw, .loading, io);
    const opened_before = fx.opened.load(.acquire);
    const refused = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(refused, 503);
    try t.expect(std.mem.indexOf(u8, refused.body, "engine_switching") != null);
    try t.expectEqual(opened_before, fx.opened.load(.acquire)); // a refused request woke nothing
    fx.hold_open.store(false, .release);
    sw_thread.join();
    try expectStatus(back.reply.?, 200);
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
}

test "switch: a tokenizer_config.json only one side has is refused before any teardown" {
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
    // the text files hf_text reads: the same tokenizer_config.json is the same text, another is not
    try writeInto(&fx, io, "model-a", "tokenizer_config.json", "{\"eos_token\":\"</s>\"}");
    try writeInto(&fx, io, "model-b", "tokenizer_config.json", "{\"eos_token\":\"</s>\"}");
    try writeInto(&fx, io, "model-other", "tokenizer_config.json", "{\"eos_token\":\"<|end|>\"}");
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    // the same embedded template is the same text
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), ""), 200);
    // a different one is another text, refused before the engine is touched
    const refused = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-other")), "");
    try expectStatus(refused, 400);
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"tokenizer_mismatch\"") != null);
    try t.expectEqual(@as(u32, 1), fx.closed.load(.acquire)); // only the first switch's close
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("BBBBBB", messageContent(a, chat.body).?);
}
