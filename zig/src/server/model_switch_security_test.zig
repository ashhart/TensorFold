//! The switch security review (#4816/#5743): cooldown, plan cache, post-open text, pin, length, logs, UTF-8, scope.
const std = @import("std");
const json = @import("json");
const model_switch = @import("model_switch.zig");
const fixture = @import("model_switch_fixture.zig");
const Fixture = fixture.Fixture;
const start = fixture.start;
const startSwitch = fixture.startSwitch;
const switchArgs = fixture.switchArgs;
const writeInto = fixture.writeInto;
const stop = fixture.stop;
const request = fixture.request;
const chatBody = fixture.chatBody;
const switchBody = fixture.switchBody;
const expectStatus = fixture.expectStatus;
const messageContent = fixture.messageContent;
const Background = fixture.Background;
const t = std.testing;

test "switch: a failed drain cools down switches while inference keeps serving, and the window clears" {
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
    fixture.Cells.model = &fx.a;
    fixture.waitUntil(io, fixture.Cells.activeOne);
    const timed_out = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(timed_out, 503);
    try t.expect(std.mem.indexOf(u8, timed_out.body, "\"code\": \"switch_drain_timeout\"") != null);
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    try t.expect(sw.cooldown_until_ns.load(.acquire) > 0);
    try t.expectEqual(@as(u32, 0), fx.a.halts.load(.acquire)); // a failed drain never halts the live engine
    try t.expectEqualStrings("", sw.problem); // ready carries no leftover problem

    // inference serves while the cooldown runs: A was never halted or torn down
    const inference = try request(a, io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(inference, 200);
    try t.expectEqualStrings("AAAA", messageContent(a, inference.body).?);
    const health = try request(a, io, srv.port, "GET", "/health", "", "");
    try expectStatus(health, 200);
    try t.expect(std.mem.indexOf(u8, health.body, "\"problem\"") == null);
    const retry = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(retry, 429);
    try t.expect(std.mem.indexOf(u8, retry.body, "\"code\": \"switch_cooldown\"") != null);
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));

    // once the straggler ends and the window is over, a switch is admitted again
    fx.a.release.store(true, .release);
    bg.join();
    sw.cooldown_until_ns.store(0, .release);
    const later = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), "");
    try expectStatus(later, 200);
    try t.expectEqual(@as(u32, 1), fx.opened.load(.acquire));
}

test "switch: the planner answers once per unchanged folder, and a folder edit re-plans" {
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

    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), ""), 200);
    try t.expectEqual(@as(u32, 1), fixture.plan_calls.load(.acquire));
    // the resident model changed, so the plan is priced again under the new ledger and then kept
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), ""), 200);
    try t.expectEqual(@as(u32, 2), fixture.plan_calls.load(.acquire));
    // the same folder under the same resident model: admission reads the cached plan
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), ""), 200);
    try t.expectEqual(@as(u32, 2), fixture.plan_calls.load(.acquire));
    // a rewritten tokenizer or a replaced weight shard changes the folder's stamp, so the next switch plans fresh
    std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
    try writeInto(fx.gpa, io, fx.root, "model-b", "tokenizer.json", fixture.tokenizer_a);
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), ""), 200);
    try t.expectEqual(@as(u32, 3), fixture.plan_calls.load(.acquire));
    std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
    try writeInto(fx.gpa, io, fx.root, "model-b", "model.safetensors", "\x00\x00\x00\x00");
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), ""), 200);
    try t.expectEqual(@as(u32, 4), fixture.plan_calls.load(.acquire));
    // an expired verdict re-plans against live memory, and the re-plan refreshes the slot so the next call hits again
    sw.cache.ttl_ns = -1; // any stored instant is already older than this
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), ""), 200);
    try t.expectEqual(@as(u32, 5), fixture.plan_calls.load(.acquire));
    sw.cache.ttl_ns = 5 * std.time.ns_per_s;
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, b_dir), ""), 200);
    try t.expectEqual(@as(u32, 5), fixture.plan_calls.load(.acquire)); // refreshed, so this one hit the cache
}

test "switch: the model field is capped at 4096 bytes before any resolve" {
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

    const at_cap = try a.alloc(u8, model_switch.max_model_bytes);
    @memset(at_cap, 'a');
    const accepted_length = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, at_cap), "");
    try expectStatus(accepted_length, 400);
    try t.expect(std.mem.indexOf(u8, accepted_length.body, "\"code\": \"model_not_allowed\"") != null); // past the cap check

    const over = try a.alloc(u8, model_switch.max_model_bytes + 1);
    @memset(over, 'a');
    const refused = try request(a, io, srv.port, "POST", "/v1/switch", try switchBody(a, over), "");
    try expectStatus(refused, 400);
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"invalid_request\"") != null);
    try t.expect(std.mem.indexOf(u8, refused.body, "at most 4096 bytes") != null);
}

test "switch: a key needs an explicit [switch] or [admin] scope, and an unscoped key is refused" {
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
    try fixture.writeKeyFile(gpa, io, key_path, "wide: wide-secret\napp[inference]: infer-secret\nops[admin]: admin-secret\nflip[switch]: flip-secret\n");
    var args = switchArgs();
    args.api_key_file = key_path;
    const srv = try start(&fx, &env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const body = try switchBody(a, try fx.dir(a, "model-b"));

    for ([_][]const u8{ "wide-secret", "infer-secret" }) |key| {
        const refused = try request(a, io, srv.port, "POST", "/v1/switch", body, key);
        try expectStatus(refused, 403);
        try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"insufficient_scope\"") != null);
    }
    try t.expectEqual(@as(u32, 0), fx.opened.load(.acquire));
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", body, "flip-secret"), 200);
    try t.expectEqual(@as(u32, 1), fx.opened.load(.acquire));
    try expectStatus(try request(a, io, srv.port, "POST", "/v1/switch", body, "admin-secret"), 200);
}

fn rewriteB(fx: *Fixture, dir_path: []const u8) void {
    if (!std.mem.endsWith(u8, dir_path, "model-b")) return;
    var buf: [4096]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/tokenizer_config.json", .{dir_path}) catch return;
    std.Io.Dir.cwd().writeFile(fx.io, .{ .sub_path = path, .data = "{\"eos_token\":\"a\",\"chat_template\":\"other{{ messages }}\"}" }) catch {};
}

test "switch: a tokenizer edited between admission and open is refused, and A's generation stays" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fixture.before_open = rewriteB;
    defer fixture.before_open = null;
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
    try t.expect(std.mem.indexOf(u8, refused.body, "\"code\": \"model_switch_verify_failed\"") != null);
    try t.expectEqual(@as(u32, 1), fx.opened.load(.acquire)); // the candidate was opened, then closed unpublished
    try t.expectEqual(model_switch.State.switch_failed, sw.state.load(.acquire));
    try t.expectEqualStrings("model-a", sw.gen.?.name); // the live generation is still A's
    try t.expectEqualStrings(fx.a_dir, sw.gen.?.dir);
}

test "switch: with --allow-switch off a keyed server answers main's 404, never a scope 403" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try Fixture.init(gpa, io, &tmp);
    defer fx.deinit();
    fixture.switching = false; // the flag is off: /v1/switch is an unknown path exactly as in main
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = undefined;
    const key_path = try std.fmt.allocPrint(a, "{s}/keys", .{fx.root});
    try fixture.writeKeyFile(gpa, io, key_path, "wide: wide-secret\nrest[inference]: rest-secret\nops[admin]: admin-secret\n");
    var args = switchArgs();
    args.api_key_file = key_path;
    const srv = try start(&fx, &env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    const body = try switchBody(a, try fx.dir(a, "model-b"));

    const post = try request(a, io, srv.port, "POST", "/v1/switch", body, "wide-secret");
    try expectStatus(post, 404);
    try t.expect(std.mem.indexOf(u8, post.body, "\"message\": \"unknown path /v1/switch\"") != null);
    try t.expect(std.mem.indexOf(u8, post.body, "insufficient_scope") == null);
    const restricted = try request(a, io, srv.port, "POST", "/v1/switch", body, "rest-secret");
    try expectStatus(restricted, 403); // main's scope gate refuses a restricted key before the body is read
    try t.expect(std.mem.indexOf(u8, restricted.body, "\"code\": \"insufficient_scope\"") != null);
    const get = try request(a, io, srv.port, "GET", "/v1/switch", "", "admin-secret");
    try expectStatus(get, 404);
    try t.expect(std.mem.indexOf(u8, get.body, "\"message\": \"unknown path /v1/switch\"") != null);
    try t.expect(std.mem.indexOf(u8, get.body, "insufficient_scope") == null);
}

test "switch: a startup repo id that resolves to a newer snapshot is refused unless the folder is listed" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var env = std.process.Environ.Map.init(t.allocator);
    defer env.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hub_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    const repo = "models--Org--Name";
    const sha1 = "1111111111111111111111111111111111111111";
    const sha2 = "2222222222222222222222222222222222222222";
    for ([_][]const u8{ sha1, sha2 }) |sha| {
        try tmp.dir.createDirPath(io, try std.fmt.allocPrint(a, "{s}/snapshots/{s}", .{ repo, sha }));
    }
    try tmp.dir.createDirPath(io, try std.fmt.allocPrint(a, "{s}/refs", .{repo}));
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/refs/main", .{repo}), .data = sha1 });
    try env.put("HF_HUB_CACHE", hub_path);
    var problem: []const u8 = "";
    const first = (try @import("hub.zig").resolve(a, io, &env, "Org/Name", &problem)).?;
    var sw: model_switch.Switch = .{ .re = undefined, .startup_model = "Org/Name", .startup_dir = first };
    try t.expect(!model_switch.snapshotMoved(&sw, "Org/Name", first));
    const slashed = try std.fmt.allocPrint(a, "{s}/", .{first});
    try t.expect(!model_switch.snapshotMoved(&sw, slashed, slashed)); // one folder spelled with a trailing separator
    // the cache's ref moves to a second snapshot: the startup spelling no longer resolves to the pinned folder
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/refs/main", .{repo}), .data = sha2 });
    const second = (try @import("hub.zig").resolve(a, io, &env, "Org/Name", &problem)).?;
    try t.expect(!std.mem.eql(u8, first, second));
    try t.expect(model_switch.snapshotMoved(&sw, "Org/Name", second));
    // naming the new folder explicitly is what admits it, and the folder spelling itself always passes
    sw.targets = &.{second};
    try t.expect(!model_switch.snapshotMoved(&sw, "Org/Name", second));
    try t.expect(!model_switch.snapshotMoved(&sw, second, second));
}

test "switch: problem text is cut at a UTF-8 boundary, never inside a character" {
    var sw: model_switch.Switch = .{ .re = undefined };
    const two = "é"; // two bytes
    var long = std.ArrayList(u8).empty;
    defer long.deinit(t.allocator);
    try long.appendNTimes(t.allocator, 'a', 1023);
    try long.appendSlice(t.allocator, two);
    model_switch.setProblem(&sw, long.items);
    try t.expectEqual(@as(usize, 1023), sw.problem.len);
    try t.expect(std.unicode.utf8ValidateSlice(sw.problem));
    // a four-byte character straddling the cap is dropped whole
    var emoji = std.ArrayList(u8).empty;
    defer emoji.deinit(t.allocator);
    try emoji.appendNTimes(t.allocator, 'b', 1022);
    try emoji.appendSlice(t.allocator, "😀");
    try emoji.appendNTimes(t.allocator, 'c', 8);
    model_switch.setProblem(&sw, emoji.items);
    try t.expectEqual(@as(usize, 1022), sw.problem.len);
    try t.expect(std.unicode.utf8ValidateSlice(sw.problem));
}

test "switch: the log line escapes a target's control characters and quotes" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const got = model_switch.escapeLog(a, "a\nb\r\t\"c\\d\x01e");
    try t.expectEqualStrings("a\\nb\\r\\t\\\"c\\\\d\\x01e", got);
    const long = try a.alloc(u8, 600);
    @memset(long, 'z');
    const capped = model_switch.escapeLog(a, long);
    try t.expect(capped.len <= 515 and std.mem.endsWith(u8, capped, "..."));
}
