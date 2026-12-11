//! `--allow-switch` states (#4816): production defaults, refusals, drain, keys, idle and stop.
const std = @import("std");
const json = @import("json");
const model_switch = @import("model_switch.zig");
const fixture = @import("model_switch_fixture.zig");
const Fixture = fixture.Fixture;
const start = fixture.start;
const startSwitch = fixture.startSwitch;
const startOwned = fixture.startOwned;
const switchArgs = fixture.switchArgs;
const writeInto = fixture.writeInto;
const stop = fixture.stop;
const request = fixture.request;

const Background = fixture.Background;
const chatBody = fixture.chatBody;
const switchBody = fixture.switchBody;
const expectStatus = fixture.expectStatus;
const messageContent = fixture.messageContent;
const waitParked = fixture.waitParked;
const Server = fixture.Server;

/// Stops a server from its own thread, so a transition can be stopped while it stands.
const StopJob = struct {
    srv: Server,
    code: u8 = 255,
    fn run(j: *StopJob) void {
        j.code = stop(j.srv);
    }
};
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

test "switch: a host that reports no free memory refuses the candidate and keeps the model serving" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fixture.plan_unavailable = "the device pool cannot be read";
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
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"model_plan_unavailable\"") != null);
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.closed.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
}

test "switch: a reply still running after the drain deadline starts a cooldown and A keeps serving" {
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

    var held: Background = .{ .a = a, .io = io, .port = srv.port, .path = "/v1/chat/completions", .body = try chatBody(a, "@hold", false) };
    const bg = try std.Thread.spawn(.{}, Background.run, .{&held});
    Cells.model = &fx.a;
    waitFor(io, Cells.activeOne);
    const reply = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(reply, 503);
    try t.expect(std.mem.indexOf(u8, reply.body, "\"code\": \"switch_drain_timeout\"") != null);
    // A was never halted or torn down: the server publishes ready again and starts a cooldown before another switch
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.closed.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.a.halts.load(.acquire)); // no terminal halt before the drain is clear
    try t.expect(sw.cooldown_until_ns.load(.acquire) > 0);
    try expectStatus(try request(a, io, srv.port, "GET", "/health", "", ""), 200);
    const inference = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(inference, 200); // inference serves while the cooldown runs
    fx.a.release.store(true, .release);
    bg.join();
    try expectStatus(held.reply.?, 200);
}

test "switch: keyed /health stays the bare status in every switch state and failure" {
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
    try fixture.writeKeyFile(gpa, io, key_path, "ops[admin]: admin-secret\n");
    var args = switchArgs();
    args.api_key_file = key_path;
    const srv = try start(&fx, &env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const b_dir = try fx.dir(a, "model-b");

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
    waitParked(a, io, srv.port); // the idle manager parks the new model on its own timer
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
    fx.hold_open.store(true, .release);
    var back: Background = .{ .a = a, .io = io, .port = srv.port, .path = "/v1/switch", .body = try switchBody(a, try fx.dir(a, "model-a")) };
    const sw_thread = try std.Thread.spawn(.{}, Background.run, .{&back});
    Watched.see(&sw, .loading, io);
    while (fx.opened.load(.acquire) < 2) std.Io.sleep(io, .fromMilliseconds(2), .awake) catch {}; // wait for switch open
    const refused = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(refused, 503);
    try t.expect(std.mem.indexOf(u8, refused.body, "engine_switching") != null);
    try t.expectEqual(@as(u32, 2), fx.opened.load(.acquire)); // a refused request woke nothing
    fx.hold_open.store(false, .release);
    sw_thread.join();
    try expectStatus(back.reply.?, 200);
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
}

test "switch: an effective template only one side serves is refused before any teardown" {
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
    // the templates hf_text reads: the embedded one is as effective as chat_template.jinja
    try writeInto(fx.gpa, io, fx.root, "model-a", "tokenizer_config.json", "{\"eos_token\":\"a\",\"chat_template\":\"a{{ messages }}\"}");
    try writeInto(fx.gpa, io, fx.root, "model-b", "tokenizer_config.json", "{\"eos_token\":\"a\",\"chat_template\":\"a{{ messages }}\"}");
    try writeInto(fx.gpa, io, fx.root, "model-other", "tokenizer_config.json", "{\"eos_token\":\"a\",\"chat_template\":\"b{{ messages }}\"}");
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), ""), 200);
    const refused = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-other")), "");
    try expectStatus(refused, 400);
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"tokenizer_mismatch\"") != null);
    try t.expectEqual(@as(u32, 1), fx.closed.load(.acquire)); // only the first switch's close
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("BBBBBB", messageContent(a, chat.body).?);
}

test "switch: a stand-in allocation failure never relabels A as B" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fixture.stand_in_fail = true;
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
    try expectStatus(refused, 500);
    try t.expectEqual(@as(u32, 0), fx.closed.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    try t.expectEqualStrings("model-a", sw.gen.?.name);
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
    // the idle manager's own park cannot allocate a stand-in either: the switch proves no close and A keeps serving
    var args = switchArgs();
    args.idle_unload = 60;
    var sw2: model_switch.Switch = undefined;
    const parked = try start(&fx, &env, args, &sw2);
    defer t.expectEqual(@as(u8, 0), stop(parked)) catch @panic("the server did not stop cleanly");
    const refused2 = try request(a, io, parked.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), "");
    try expectStatus(refused2, 503);
    try t.expect(std.mem.indexOf(u8, refused2.body, "\"code\": \"model_not_closed\"") != null);
    try t.expectEqual(model_switch.State.ready, sw2.state.load(.acquire));
    try t.expectEqualStrings("model-a", sw2.gen.?.name);
    const chat2 = try request(a, io, parked.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat2.body).?);
}

test "switch: a direct-open diagnostic outlives the candidate's scratch allocator" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fx.fail_open_scratch = true;
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    const failed = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), "");
    try expectStatus(failed, 503);
    try t.expect(std.mem.indexOf(u8, failed.body, "shard is missing (model-b)") != null);
    const health = try request(a, io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 503);
    try t.expect(std.mem.indexOf(u8, health.body, "shard is missing (model-b)") != null);
}

test "switch: a failed candidate that leaks memory blocks the retry, as the release rule requires" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fx.fail_open.store(true, .release);
    fx.leak_on_fail = 512 << 20; // the failed open leaves half a GiB behind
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
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), ""), 503);
    fx.leak_on_fail = 0; // the leak is not the candidate's to clear: only a restart restores the baseline
    const retried = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(retried, 503);
    try t.expect(std.mem.indexOf(u8, retried.body, "\"code\": \"model_memory_not_released\"") != null);
    try t.expectEqual(@as(u32, 1), fx.opened.load(.acquire)); // the retry never opened a candidate
}

test "switch: editing the serving checkpoint's files cannot make another tokenizer compatible" {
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
    // the live text's identity is pinned at startup: rewriting the serving folder's files changes no bytes it serves
    try writeInto(fx.gpa, io, fx.root, "model-a", "tokenizer.json", fixture.tokenizer_other);
    const refused = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-other")), "");
    try expectStatus(refused, 400);
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"tokenizer_mismatch\"") != null);
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
}

test "switch: an oversized device plan with ample host capacity is refused before any mutation" {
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
    // the device has 2 GiB free and the candidate needs 8; the host has a terabyte free
    fixture.device_capacity = 2 << 30;
    fixture.device_free = 2 << 30;
    fixture.host_free = 1 << 40;
    fixture.plan_device_need = 8 << 30;
    const refused = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), "");
    try expectStatus(refused, 413);
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"model_does_not_fit\"") != null);
    // the recorded generation and its engine are untouched
    try t.expectEqualStrings("model-a", sw.gen.?.name);
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.closed.load(.acquire));
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
}

test "switch: an alias-resolved topology or a vision selection this server does not serve is refused before mutation" {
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
    const body = try switchBody(a, try fx.dir(a, "model-b"));
    // the raw flags said one rank; the backend's resolved placement says two (an alias)
    fixture.plan_tp = 2;
    const rank = try request(a, io, srv.port, "POST", "/v1/switch", body, "");
    try expectStatus(rank, 400);
    try t.expect(std.mem.indexOf(u8, rank.body, "\"code\": \"unsupported_placement\"") != null);
    try t.expectEqualStrings("model-a", sw.gen.?.name);
    fixture.plan_tp = 1;
    // the candidate resolves a vision tower the serving model does not run
    fixture.plan_vision = true;
    const tower = try request(a, io, srv.port, "POST", "/v1/switch", body, "");
    try expectStatus(tower, 400);
    try t.expect(std.mem.indexOf(u8, tower.body, "\"code\": \"unsupported_placement\"") != null);
    try t.expectEqualStrings("model-a", sw.gen.?.name);
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    const chat = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
}

test "switch: the switch plans with the effective serving arguments and the backend planner" {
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
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), ""), 200);
    try t.expect(fixture.plan_calls.load(.acquire) == 1);
    try t.expectEqual(@as(u32, 1), fixture.plan_last_tp); // one rank, the server's effective topology
    try t.expect(!fixture.plan_last_vision);
    try t.expect(std.mem.endsWith(u8, fixture.plan_last_dir, "model-b"));
}

test "switch: a close that keeps device bytes charged never authorizes the next load" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    // A owns 16 GiB on the device and its close gives back none of it, while the host domain returns clean
    fx.a.memory_bytes = 16 << 30;
    fx.release_on_close.store(false, .release);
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
    const failed = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(failed, 503);
    try t.expect(std.mem.indexOf(u8, failed.body, "\"code\": \"model_memory_not_released\"") != null);
    try t.expectEqual(model_switch.State.switch_failed, sw.state.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    // a retry re-reads the ledger: the device bytes are still charged, so it stays refused
    try t.expectEqual(@as(u64, 16 << 30), fixture.owned_device.load(.acquire));
    const retry = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(retry, 503);
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
}

test "switch: a clean release with only documented persistent pools permitted loads the candidate" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fx.a.memory_bytes = 1 << 30;
    fx.refund = (1 << 30) - 4096; // the close keeps a documented 4 KiB pool
    fixture.plan_persistent = 4096;
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const srv = try startSwitch(&fx, &env, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const reply = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), "");
    try expectStatus(reply, 200);
    try t.expectEqualStrings("BBBBBB", messageContent(a, (try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "")).body).?);
}

test "switch: a park that keeps device bytes charged refuses the idle wake and the next switch" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fx.a.memory_bytes = 8 << 30;
    fx.release_on_close.store(false, .release); // the idle park frees nothing on the device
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
    waitParked(a, io, srv.port);
    // the park's own proof failed: an ordinary inference wake is refused, not silently reloaded
    const wake = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(wake, 503);
    try t.expect(std.mem.indexOf(u8, wake.body, "\"code\": \"engine_reload_failed\"") != null); // the ordinary retry wait
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire)); // no model was loaded again
    // and the switch refuses before any teardown
    const refused = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, try fx.dir(a, "model-b")), "");
    try expectStatus(refused, 503);
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"model_memory_not_released\"") != null);
}

test "switch: stopping during a transition waits for it and stops cleanly" {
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
    const b_dir = try fx.dir(a, "model-b");
    fx.hold_open.store(true, .release);
    var switching: Background = .{ .a = a, .io = io, .port = srv.port, .path = "/v1/switch", .body = try switchBody(a, b_dir) };
    const thread = try std.Thread.spawn(.{}, Background.run, .{&switching});
    Watched.see(&sw, .loading, io);
    var job: StopJob = .{ .srv = srv };
    const stopper = try std.Thread.spawn(.{}, StopJob.run, .{&job});
    std.Io.sleep(io, .fromMilliseconds(100), .awake) catch {};
    fx.hold_open.store(false, .release);
    thread.join();
    stopper.join();
    try t.expectEqual(@as(u8, 0), job.code); // the shutdown waited for the transition and stopped cleanly
    _ = switching.reply; // the reply may carry the transition's own outcome on the way out
}
