//! The switch's allowlist and release credit (#4816/#5743): unlisted targets, repeatable flags, baseline credit.
const std = @import("std");
const json = @import("json");
const cli = @import("cli.zig");
const model_switch = @import("model_switch.zig");
const fixture = @import("model_switch_fixture.zig");
const Fixture = fixture.Fixture;
const start = fixture.start;
const stop = fixture.stop;
const request = fixture.request;
const chatBody = fixture.chatBody;
const switchBody = fixture.switchBody;
const expectStatus = fixture.expectStatus;
const messageContent = fixture.messageContent;
const t = std.testing;

const gib: u64 = 1 << 30;

/// One fixture, one environment map and one arena, as every switch test sets up.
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

/// A refused unlisted target: same HTTP status, same error code and the same words for every underlying case.
fn expectUnlisted(a: std.mem.Allocator, port: u16, target: []const u8, first: []const u8) !void {
    const reply = try request(a, t.io, port, "POST", "/v1/switch", try switchBody(a, target), "");
    try expectStatus(reply, 400);
    const body = (try json.parse(a, reply.body)).ok;
    const err = body.get("error").?;
    try t.expectEqualStrings("model_not_allowed", err.strField("code").?);
    try t.expectEqualStrings(model_switch.not_allowed, err.strField("message").?);
    try t.expectEqualStrings(first, reply.body); // the same bytes as the previous unlisted refusal
    const chat = try request(a, t.io, port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
    try expectStatus(chat, 200);
    try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
}

test "switch: an unlisted target gets one generic refusal before any probe, and A keeps serving" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    // the fixture's own four folders are allowed; everything else must not be probed at all
    const args = fixture.switchArgs();
    var sw: model_switch.Switch = undefined;
    const srv = try start(&c.fx, &c.env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    const missing = try c.fx.dir(a, "not-a-folder");
    const plain = try c.fx.dir(a, "a-plain-directory");
    try std.Io.Dir.cwd().createDirPath(t.io, plain);
    // a real, readable checkpoint folder and one whose tokenizer differs, both outside the allowlist
    const copy = try c.fx.copyCheckpoint(t.io, c.fx.a_dir, "model-a-copy");
    defer c.fx.gpa.free(copy);
    const other_copy = try c.fx.copyCheckpoint(t.io, c.fx.other_dir, "model-other-copy");
    defer c.fx.gpa.free(other_copy);

    var first: []const u8 = "";
    for ([_][]const u8{ missing, plain, copy, other_copy }) |target| {
        const reply = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, target), "");
        try expectStatus(reply, 400);
        const body = (try json.parse(a, reply.body)).ok;
        const err = body.get("error").?;
        try t.expectEqualStrings("model_not_allowed", err.strField("code").?);
        try t.expectEqualStrings(model_switch.not_allowed, err.strField("message").?);
        if (first.len == 0) first = try a.dupe(u8, reply.body) else try t.expectEqualStrings(first, reply.body);
        const chat = try request(a, t.io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "");
        try expectStatus(chat, 200);
        try t.expectEqualStrings("AAAA", messageContent(a, chat.body).?);
        try t.expectEqual(@as(u32, 0), c.fx.closed.load(.acquire));
        try t.expectEqual(@as(u32, 0), c.fx.opened.load(.acquire));
    }
    // the same words for a target that differs only past the allowlist check
    try expectUnlisted(a, srv.port, copy, first);
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    try t.expectEqualStrings("model-a", sw.gen.?.name);
}

test "switch: repeatable --allow-switch admits its listed targets, the startup model, and their real errors" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    // the fixture fills no list of its own: these two flags are the operator's whole allowlist
    fixture.switching = false;
    var args = fixture.switchArgs();
    args.allow_switch = &.{ c.fx.b_dir, c.fx.big_dir };
    var sw: model_switch.Switch = undefined;
    const srv = try start(&c.fx, &c.env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    try t.expectEqual(@as(usize, 2), sw.targets.len);

    // B is listed: the switch goes through, and its reply is B's
    const listed = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, c.fx.b_dir), "");
    try expectStatus(listed, 200);
    try t.expectEqualStrings("BBBBBB", messageContent(a, (try request(a, t.io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "")).body).?);
    // the startup model is allowed without repeating it on the flag
    const back = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, c.fx.a_dir), "");
    try expectStatus(back, 200);
    try t.expectEqualStrings("AAAA", messageContent(a, (try request(a, t.io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "")).body).?);
    // an unlisted folder of the fixture is refused with the one generic answer
    const unlisted = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, c.fx.other_dir), "");
    try expectStatus(unlisted, 400);
    try t.expect(std.mem.indexOf(u8, unlisted.body, "\"code\": \"model_not_allowed\"") != null);
    // a listed target nobody could load is admitted to its real check: a 413 here, not the allowlist's 400
    fixture.device_capacity = 2 * gib;
    fixture.device_free = 2 * gib;
    fixture.plan_device_need = 8 * gib;
    const closes_before = c.fx.closed.load(.acquire);
    const real = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, c.fx.big_dir), "");
    try expectStatus(real, 413);
    try t.expect(std.mem.indexOf(u8, real.body, "\"code\": \"model_does_not_fit\"") != null);
    try t.expectEqual(closes_before, c.fx.closed.load(.acquire)); // nothing was torn down for the 413
}

test "switch: a non-zero pre-load baseline is credited exactly, and a false admission is refused untouched" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    // a 24 GiB card: 4 GiB charged before A loaded, A's 16 GiB live (20 GiB owned), 4 GiB free
    c.fx.a.memory_bytes = 16 * gib;
    fixture.baseline_device = 4 * gib;
    fixture.device_capacity = 24 * gib;
    fixture.device_free = 4 * gib;
    var sw: model_switch.Switch = undefined;
    const srv = try start(&c.fx, &c.env, fixture.switchArgs(), &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    // the credit is 20 - 4 = 16 GiB, so 20 GiB of room: a 21 GiB candidate would have passed `owned - persistent`
    fixture.plan_device_need = 21 * gib;
    const refused = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, c.fx.b_dir), "");
    try expectStatus(refused, 413);
    try t.expect(std.mem.indexOf(u8, refused.body, "20480 MiB") != null); // the room the baseline really leaves
    try t.expectEqual(@as(u32, 0), c.fx.closed.load(.acquire));
    try t.expectEqualStrings("AAAA", messageContent(a, (try request(a, t.io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "")).body).?);
    // a 20 GiB candidate is within the credit and is admitted
    fixture.plan_device_need = 20 * gib;
    sw.cache.reset(); // this test changes the planner's own setting outside a folder edit
    const admitted = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, c.fx.b_dir), "");
    try expectStatus(admitted, 200);
    try t.expectEqualStrings("BBBBBB", messageContent(a, (try request(a, t.io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "")).body).?);
}

test "switch: --allow-switch is repeatable, and any flag at all is what publishes the route" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const blank = "argument --allow-switch: expected a model name or checkpoint folder, not a blank value";
    var u: cli.Usage = .{};
    const two = try cli.parse(a, &.{ "model", "--allow-switch", "org/One", "--allow-switch=dir/two", "--context", "4096" }, &u);
    try t.expectEqual(@as(usize, 2), two.allow_switch.len);
    try t.expectEqualStrings("org/One", two.allow_switch[0]);
    try t.expectEqualStrings("dir/two", two.allow_switch[1]);
    try t.expect(two.switching());
    const off = try cli.parse(a, &.{"model"}, &u);
    try t.expectEqual(@as(usize, 0), off.allow_switch.len);
    try t.expect(!off.switching());
    // the value must be a real target: blank, whitespace and a flag standing in for it are all usage errors
    try t.expectError(error.Usage, cli.parse(a, &.{ "model", "--allow-switch" }, &u));
    try t.expectEqualStrings("argument --allow-switch: expected one argument", u.message);
    try t.expectError(error.Usage, cli.parse(a, &.{ "model", "--allow-switch", "" }, &u));
    try t.expectEqualStrings(blank, u.message);
    try t.expectError(error.Usage, cli.parse(a, &.{ "model", "--allow-switch", "   " }, &u));
    try t.expectEqualStrings(blank, u.message);
    try t.expectError(error.Usage, cli.parse(a, &.{ "model", "--allow-switch=" }, &u));
    try t.expectEqualStrings(blank, u.message);
    try t.expectError(error.Usage, cli.parse(a, &.{ "model", "--allow-switch", "--no-drafts" }, &u));
    try t.expectEqualStrings("argument --allow-switch: expected one argument", u.message); // never swallowed
    // a surrounded target is stored trimmed, so the allowlist compares the operator's spelling alone
    const padded = try cli.parse(a, &.{ "model", "--allow-switch", "  org/One  " }, &u);
    try t.expectEqualStrings("org/One", padded.allow_switch[0]);
}

test "switch: the startup target's own spelling and the folder it resolved to are what a switch back may name" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    // the fixture fills no list of its own: B is the one operator target, and A is only reachable by its start names
    fixture.switching = false;
    var args = fixture.switchArgs();
    args.model = try std.fmt.allocPrint(a, "{s}/", .{c.fx.a_dir}); // the operator's own spelling, not the resolved folder
    args.allow_switch = &.{c.fx.b_dir};
    var sw: model_switch.Switch = undefined;
    const srv = try start(&c.fx, &c.env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");
    try t.expectEqualStrings("model-a", sw.startup_dir[sw.startup_dir.len - 7 ..]);
    try t.expect(std.mem.endsWith(u8, sw.startup_model, "/"));

    try expectStatus(try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, c.fx.b_dir), ""), 200);
    try t.expectEqualStrings("BBBBBB", messageContent(a, (try request(a, t.io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "")).body).?);
    // away and back by the spelling the operator started with (a trailing slash the resolved folder does not carry)
    const back = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, args.model), "");
    try expectStatus(back, 200);
    try t.expectEqualStrings("AAAA", messageContent(a, (try request(a, t.io, srv.port, "POST", "/v1/chat/completions", try chatBody(a, "plain", false), "")).body).?);
    // and the folder it resolved to is allowed as well
    try expectStatus(try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, c.fx.a_dir), ""), 200);
}

test "switch: the served name is not a target, even when it names a readable checkpoint in the working directory" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(&tmp);
    defer c.deinit();
    try c.envs();
    const a = c.a();
    fixture.switching = false;
    // the name this server reports is a real checkpoint folder: allowed, it would reach the tokenizer comparison
    fixture.served_name = c.fx.other_dir;
    var args = fixture.switchArgs();
    args.model = c.fx.a_dir;
    args.allow_switch = &.{c.fx.b_dir};
    var sw: model_switch.Switch = undefined;
    const srv = try start(&c.fx, &c.env, args, &sw);
    defer t.expectEqual(@as(u8, 0), stop(srv)) catch @panic("the server did not stop cleanly");

    const planned = fixture.plan_calls.load(.acquire);
    const opened = c.fx.opened.load(.acquire);
    const refused = try request(a, t.io, srv.port, "POST", "/v1/switch", try switchBody(a, c.fx.other_dir), "");
    try expectStatus(refused, 400);
    const body = (try json.parse(a, refused.body)).ok;
    try t.expectEqualStrings("model_not_allowed", body.get("error").?.strField("code").?);
    try t.expectEqualStrings(model_switch.not_allowed, body.get("error").?.strField("message").?);
    try t.expectEqual(planned, fixture.plan_calls.load(.acquire)); // the planner never saw it: no metadata was read
    try t.expectEqual(opened, c.fx.opened.load(.acquire));
    try t.expectEqual(model_switch.State.ready, sw.state.load(.acquire));
    // the predicate itself never consults the served name, so a matching ./NAME in the working directory is unreachable
    var probe: model_switch.Switch = sw;
    probe.startup_model = "org/ModelA";
    probe.startup_dir = "/abs/model-a";
    probe.targets = &.{};
    try t.expect(model_switch.allows(&probe, "org/ModelA"));
    try t.expect(model_switch.allows(&probe, "/abs/model-a"));
    try t.expect(!model_switch.allows(&probe, "model-a"));
    try t.expect(!model_switch.allows(&probe, "ModelA"));
}
