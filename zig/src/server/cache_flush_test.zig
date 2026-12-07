//! POST /v1/prompt_cache/flush through the dispatcher: who may flush, the engine's answer, 501 and a withdrawn 503.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const auth = @import("auth.zig");
const scope = @import("auth_scope.zig");
const flush = @import("cache_flush.zig");
const routes = @import("routes.zig");
const http = @import("http_conn.zig");
const http_body = @import("http_body.zig");
const openai = @import("openai.zig");
const errors = @import("errors.zig");
const model_text = @import("model_text.zig");
const warm = @import("warm.zig");
const Server = @import("server.zig").Server;
const Allocator = std.mem.Allocator;
const Ask = api.ImprintAsk;
const t = std.testing;

/// Concatenated message text gives warm-prefill controls a renderer, unlike ByteText's deliberate template error.
const Text = struct {
    const table = blk: {
        var base = @import("embedding_protocol_test.zig").ByteText.model().vtable.*;
        base.render = render;
        break :blk base;
    };
    fn model() model_text.Text {
        return .{ .ctx = undefined, .vtable = &table };
    }
    const Rendered = model_text.Error!model_text.Rendered;
    fn render(_: *anyopaque, a: Allocator, messages: json.Value, _: model_text.RenderOptions, _: *[]const u8) Rendered {
        var out: std.ArrayList(u8) = .empty;
        for (messages.array) |m| if (m.strField("content")) |c| try out.appendSlice(a, c);
        return .{ .text = out.items };
    }
};

/// An engine whose flush answers at once with fixed counts, or (`answers` false) holds the ask as long requests would.
const Engine = struct {
    asks: u32 = 0,
    answers: bool = true,
    takes: bool = false, // with `answers` false: taken by the engine thread, so its caller cannot withdraw it
    held: ?*Ask = null,
    retain_seen: u32 = 0,
    warm_turns: bool = false,
    submits: u32 = 0,
    cancels: std.ArrayList(api.Id) = .empty,
    fn engine(e: *Engine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory, .imprint = imprint } };
    }
    fn bare(e: *Engine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn imprint(ctx: *anyopaque, ask: *Ask) bool {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        e.asks += 1;
        e.retain_seen = ask.retain;
        if (!e.answers) {
            if (e.takes) ask.claim.store(.taken, .release);
            e.held = ask;
            return true;
        }
        ask.dropped = 3;
        ask.ram_freed = 4096;
        ask.freed = 512;
        ask.disk = true;
        ask.done.store(true, .release);
        return true;
    }
    fn info(ctx: *anyopaque) api.Info {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        return .{ .warm_turns = e.warm_turns };
    }
    fn submit(ctx: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        e.submits += 1;
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .length } });
    }
    fn cancel(ctx: *anyopaque, id: api.Id) void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        e.cancels.append(t.allocator, id) catch {};
    }
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

fn serve(engine: api.Engine, keys: ?*auth.Store) !*Server {
    return Server.init(t.allocator, t.io, engine, Text.model(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, keys);
}

/// The bytes a route writes, in place of a socket.
const Wire = struct {
    a: Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(p: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(p));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

const Caller = struct { peer: []const u8 = "127.0.0.1", headers: []const http.Header = &.{}, key: ?[]const u8 = null, scopes: scope.Scopes = scope.full, body: []const u8 = "{}", length: ?[]const u8 = null, fail_parse: bool = false };

/// One flush through the dispatcher, as the connection thread hands it over after the key gate; status and body.
fn call(srv: *Server, a: Allocator, c: Caller) !struct { status: u16, body: json.Value } {
    var wire: Wire = .{ .a = a };
    const length = c.length orelse try std.fmt.allocPrint(a, "{d}", .{c.body.len});
    const headers = try std.mem.concat(a, http.Header, &.{ &.{.{ .name = "Content-Length", .value = length }}, c.headers });
    var conn: http.Conn = .{ .fd = -1, .peer = c.peer, .buf = try a.dupe(u8, c.body), .end = c.body.len, .gpa = a, .version = "HTTP/1.1", .method = "POST", .path = flush.path, .headers = headers, .write_hooks = .{ .ctx = &wire, .write = Wire.write }, .key_label = c.key, .key_scopes = c.scopes };
    var fault: FailOnce = .{ .child = a };
    const request_a = if (c.fail_parse) blk: {
        var probe = conn;
        const body = try http_body.read(&probe, fault.allocator(), http_body.limit);
        try t.expect(body == .ok);
        try t.expectEqualStrings(c.body, body.ok);
        fault.fail_at = fault.calls; // fail the first allocation after the same body read, without a fixed index
        fault.calls = 0;
        break :blk fault.allocator();
    } else a;
    routes.dispatch(srv, &conn, request_a);
    if (c.fail_parse) try t.expect(fault.failed);
    const out = wire.bytes.items;
    const at = std.mem.indexOf(u8, out, "\r\n\r\n") orelse return error.MissingHttpHead;
    // a reply that is not JSON (a plain 500) reads as null, so its status is what a test reports, not a panic
    const body: json.Value = switch (try json.parse(a, out[at + 4 ..])) {
        .ok => |v| v,
        .err => .null,
    };
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .body = body };
}

fn code(body: json.Value) []const u8 {
    return body.get("error").?.strField("code").?;
}

/// Finish a reply that began at `began`: its next-turn pass must survive refused and withdrawn cache operations.
fn nextTurn(srv: *Server, a: Allocator, began: u64) !void {
    var cx: errors.Cx = .{ .a = a };
    const body = "{\"messages\": [{\"role\": \"user\", \"content\": \"conversation x\"}]}";
    const input = try openai.chatInput(srv, &cx, (try json.parse(a, body)).ok);
    const message = try json.newObject(a);
    try message.put(a, "role", .{ .string = "assistant" });
    try message.put(a, "content", .{ .string = "ok" });
    warm.reply(srv, input, .{ .object = message }, null, false, null, 14, false, began);
}

test "security: prompt cache flush: a keyless server answers only a direct loopback caller" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    for ([_][]const u8{ "10.1.2.3", "172.16.0.7", "2001:db8::1", "::ffff:a00:1", "localhost", "0.0.0.0", "" }) |peer| {
        const got = try call(srv, a, .{ .peer = peer });
        try t.expectEqual(@as(u16, 403), got.status);
        try t.expectEqualStrings("loopback_only", code(got.body));
    }
    // a reverse proxy on the same machine: its loopback socket is refused, whatever address it forwards
    for ([_][]const u8{ "Forwarded", "X-Forwarded-For", "x-real-ip", "Via", "CF-Connecting-IP", "True-Client-IP", "X-Forwarded-Host" }) |name| {
        const got = try call(srv, a, .{ .headers = &.{.{ .name = name, .value = "127.0.0.1" }} });
        try t.expectEqual(@as(u16, 403), got.status);
        try t.expectEqualStrings("loopback_only", code(got.body));
    }
    try t.expectEqual(@as(u32, 0), e.asks); // no refused caller reached the engine
    for ([_][]const u8{ "127.0.0.1", "127.8.9.10", "::1", "::ffff:7f00:1" }) |peer| {
        const got = try call(srv, a, .{ .peer = peer });
        try t.expectEqual(@as(u16, 200), got.status);
        try t.expectEqualStrings("prompt_cache.flush", got.body.strField("object").?);
        try t.expectEqualStrings("3", got.body.get("states").?.int);
        try t.expectEqualStrings("4096", got.body.get("ram_bytes").?.int);
        try t.expectEqualStrings("512", got.body.get("disk_bytes").?.int);
        try t.expect(got.body.get("disk").?.bool);
        try t.expect(got.body.get("waited_seconds") != null);
    }
    try t.expectEqual(@as(u32, 4), e.asks);
}

test "security: prompt cache flush: with API keys the route checks the matched key's admin scope itself" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{"sk-flush-test"}, "", null, false, &problem);
    defer keys.deinit();
    var e: Engine = .{};
    const srv = try serve(e.engine(), &keys);
    defer srv.deinit();
    // the key gate refuses these before routing; if one got past it, the route refuses it too, from loopback as well
    const refused = [_]Caller{ .{}, .{ .key = "app", .scopes = .{ .inference = true } }, .{ .key = "grafana", .scopes = .{ .read = true } }, .{ .key = "both", .scopes = .{ .inference = true, .read = true } } };
    for (refused) |c| {
        const got = try call(srv, a, c);
        try t.expectEqual(@as(u16, 403), got.status);
        try t.expectEqualStrings("insufficient_scope", code(got.body));
    }
    try t.expectEqual(@as(u32, 0), e.asks);
    const admin = try call(srv, a, .{ .peer = "10.1.2.3", .key = "ops", .headers = &.{.{ .name = "X-Forwarded-For", .value = "10.9.9.9" }} });
    try t.expectEqual(@as(u16, 200), admin.status); // an admin key may flush from any address, through a proxy too
    try t.expectEqual(@as(u32, 1), e.asks);
}

test "prompt cache flush: 501 where no store keeps states, and a 503 whose flush was withdrawn" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const bare = try flush.answer(t.allocator, t.io, a, e.bare(), 20);
    try t.expectEqual(@as(u16, 501), bare.status);
    try t.expectEqualStrings("not_supported", code(bare.body));
    // requests that do not end within the wait: the flush is withdrawn untaken, so the engine never runs it
    e.answers = false;
    const late = try flush.answer(t.allocator, t.io, a, e.engine(), 20);
    try t.expectEqual(@as(u16, 503), late.status);
    try t.expectEqualStrings("timeout", code(late.body));
    const withdrawn = e.held.?;
    defer t.allocator.destroy(withdrawn); // the engine's to drop: the route leaves it, never frees it under the engine
    try t.expectEqual(api.ImprintClaim.withdrawn, withdrawn.claim.load(.acquire));
    try t.expect(!withdrawn.done.load(.acquire));
    // one the engine took cannot be withdrawn: the route waits once more for it, then answers 503 and leaves it
    e.takes = true;
    const taken = try flush.answer(t.allocator, t.io, a, e.engine(), 20);
    try t.expectEqual(@as(u16, 503), taken.status);
    defer t.allocator.destroy(e.held.?);
    try t.expectEqual(api.ImprintClaim.taken, e.held.?.claim.load(.acquire));
    try t.expect(std.mem.indexOf(u8, taken.body.get("error").?.strField("message").?, "withdrawn") == null);
}

test "prompt cache flush: a refused flush leaves a pre-existing reply warm-eligible" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{ .warm_turns = true };
    defer e.cancels.deinit(t.allocator);
    const bare_srv = try serve(e.bare(), null);
    defer bare_srv.deinit();
    try warm.live.track(t.io, 950);
    defer warm.live.untrack(t.io, 950);
    const began = warm.forgets.load(.seq_cst);
    const refused = try call(bare_srv, a, .{});
    try t.expectEqual(@as(u16, 501), refused.status);
    try t.expectEqual(began, warm.forgets.load(.seq_cst));
    try t.expectEqual(@as(usize, 0), e.cancels.items.len);
    try nextTurn(bare_srv, a, began);
    try t.expectEqual(@as(u32, 1), e.submits);
}

test "prompt cache flush: a withdrawn flush leaves a pre-existing reply warm-eligible" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{ .warm_turns = true, .answers = false };
    defer e.cancels.deinit(t.allocator);
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    try warm.live.track(t.io, 950);
    defer warm.live.untrack(t.io, 950);
    const began = warm.forgets.load(.seq_cst);
    const withdrawn = try flush.answerRetainingOn(srv, a, 20, 0);
    defer t.allocator.destroy(e.held.?);
    try t.expectEqual(@as(u16, 503), withdrawn.status);
    try t.expectEqual(api.ImprintClaim.withdrawn, e.held.?.claim.load(.acquire));
    try t.expectEqual(began, warm.forgets.load(.seq_cst));
    try nextTurn(srv, a, began);
    try t.expectEqual(@as(u32, 1), e.submits);
    try t.expectEqual(@as(usize, 0), e.cancels.items.len);
}

test "prompt cache flush: OOM constructing a 501 releases the ask" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    var failing = t.FailingAllocator.init(a, .{ .fail_index = 0 });
    try t.expectError(error.OutOfMemory, flush.answer(t.allocator, t.io, failing.allocator(), e.bare(), 20));
    try t.expect(failing.has_induced_failure);
}

test "prompt cache flush: the body retains explicitly, while absent and unrecognized bodies still flush all" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    for ([_]struct { body: []const u8, retain: u32 }{
        .{ .body = "{}", .retain = 0 },
        .{ .body = "", .retain = 0 },
        .{ .body = "not JSON", .retain = 0 },
        .{ .body = "[]", .retain = 0 },
        .{ .body = "{\"unrelated\":1}", .retain = 0 },
        .{ .body = "{\"retain\":0}", .retain = 0 },
        .{ .body = "{\"retain\":2}", .retain = 2 },
        .{ .body = "{\"retain\":1,\"unrelated\":true}", .retain = 1 },
    }) |c| {
        const before = e.asks;
        const got = try call(srv, a, .{ .body = c.body });
        try t.expectEqual(@as(u16, 200), got.status);
        try t.expectEqual(before + 1, e.asks);
        try t.expectEqual(c.retain, e.retain_seen);
    }
    for ([_][]const u8{ "{\"retain\":-1}", "{\"retain\":1.5}", "{\"retain\":\"1\"}", "{\"retain\":4294967296}" }) |body| {
        const before = e.asks;
        const got = try call(srv, a, .{ .body = body });
        try t.expectEqual(@as(u16, 400), got.status);
        try t.expectEqual(before, e.asks);
    }
}

test "prompt cache flush: a body that cannot be read, or is refused, still gets main's full flush and reply" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    const te: []const http.Header = &.{.{ .name = "Transfer-Encoding", .value = "chunked" }};
    for ([_]Caller{
        .{ .body = "{\"retain\":0}", .length = "33554433" }, // past the 32 MiB body limit
        .{ .body = "{\"retain\":2}", .length = "33554433" },
        .{ .body = "{}", .length = "4x" }, // an invalid length
        .{ .body = "{\"retain\":2}", .length = "40" }, // shorter than its length
        .{ .body = "{}", .headers = te }, // a length and a transfer coding together
        .{ .body = "" },
        .{ .body = "{}" },
        .{ .body = "{\"retain\":0}" },
    }) |c| {
        const before = e.asks;
        e.retain_seen = 99;
        const got = try call(srv, a, c);
        try t.expectEqual(@as(u16, 200), got.status);
        try t.expectEqual(before + 1, e.asks);
        try t.expectEqual(@as(u32, 0), e.retain_seen); // the full flush
        try t.expectEqualStrings("prompt_cache.flush", got.body.strField("object").?);
        try t.expectEqual(@as(i64, 3), got.body.get("states").?.int64().?);
        try t.expectEqual(@as(i64, 4096), got.body.get("ram_bytes").?.int64().?);
        try t.expectEqual(@as(i64, 512), got.body.get("disk_bytes").?.int64().?);
    }
}

test "prompt cache flush: a model --idle-unload parked answers 503 unloaded, neither asked nor woken" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    var manager: @import("idle_unload.zig").Manager = .{ .gpa = t.allocator, .io = t.io, .args = .{}, .re = undefined, .dir = "m", .model_type = "m", .idle_s = 60, .parked = true, .state = .unloaded };
    srv.idle_manager = &manager;
    defer srv.idle_manager = null;
    const got = try call(srv, a, .{});
    try t.expectEqual(@as(u16, 503), got.status);
    try t.expectEqualStrings("model_unloaded", code(got.body));
    try t.expectEqual(@as(u32, 0), e.asks);
    try t.expectEqual(@as(u32, 0), manager.active); // the flush's lease on the engine ended with it
    manager.parked = false;
    manager.state = .resident;
    try t.expectEqual(@as(u16, 200), (try call(srv, a, .{})).status);
    try t.expectEqual(@as(u32, 1), e.asks);
    try t.expectEqual(@as(u32, 0), manager.active);
}

test "prompt cache flush: parse allocation failure with retain text or escapes still flushes all" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    for ([_][]const u8{
        "\"\\u0061\"",
        "{\"note\":\"retain\"}",
        "{\"other\":\"\\u0061\"}",
        "\"\\uZZZZ\"",
        "{\"retain\":0}",
        "{\"retain\":2}",
    }) |body| {
        const before = e.asks;
        e.retain_seen = 99;
        const got = try call(srv, a, .{ .body = body, .fail_parse = true });
        try t.expectEqual(@as(u16, 200), got.status);
        try t.expectEqual(before + 1, e.asks);
        try t.expectEqual(@as(u32, 0), e.retain_seen);
        try t.expectEqualStrings("prompt_cache.flush", got.body.strField("object").?);
        try t.expectEqual(@as(i64, 3), got.body.get("states").?.int64().?);
        try t.expectEqual(@as(i64, 4096), got.body.get("ram_bytes").?.int64().?);
        try t.expectEqual(@as(i64, 512), got.body.get("disk_bytes").?.int64().?);
        try t.expect(got.body.get("disk").?.bool);
        try t.expect(got.body.get("waited_seconds") != null);
    }
}

test "switch: without --allow-switch a flush during a stop is neither counted nor refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    try t.expect(srv.switch_state == null); // the flag-off server: no lease exists to take
    srv.draining.store(true, .seq_cst);
    defer srv.draining.store(false, .seq_cst);
    const before = srv.generating.load(.seq_cst);
    const got = try call(srv, a, .{});
    try t.expectEqual(@as(u16, 200), got.status); // main's flush, not a 503 engine_switching
    try t.expectEqualStrings("prompt_cache.flush", got.body.strField("object").?);
    try t.expectEqual(before, srv.generating.load(.seq_cst)); // never appears in requests_in_progress
    try t.expectEqual(@as(u32, 1), e.asks); // and it still reaches the engine
}

test "switch: with --allow-switch a flush during a stop or a switch is still refused as engine_switching" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    var sw: @import("model_switch.zig").Switch = .{ .re = undefined };
    srv.switch_state = &sw;
    defer srv.switch_state = null;
    var manager: @import("idle_unload.zig").Manager = .{
        .gpa = t.allocator,
        .io = t.io,
        .args = .{},
        .re = undefined,
        .dir = "",
        .model_type = "",
        .idle_s = 3600,
        .last_activity_ns = 12345,
    };
    srv.idle_manager = &manager;
    defer srv.idle_manager = null;
    const idle_before = manager.last_activity_ns;
    const active_before = manager.active;
    // a stop's drain: the lease protects the engine the stop is about to tear down
    srv.draining.store(true, .seq_cst);
    const before = srv.generating.load(.seq_cst);
    const stopped = try call(srv, a, .{});
    try t.expectEqual(@as(u16, 503), stopped.status);
    try t.expectEqualStrings("engine_switching", code(stopped.body));
    try t.expect(std.mem.indexOf(u8, stopped.body.get("error").?.strField("message").?, "a model switch is under way") != null);
    try t.expectEqual(before, srv.generating.load(.seq_cst));
    try t.expectEqual(idle_before, manager.last_activity_ns);
    try t.expectEqual(active_before, manager.active); // a refused lease leaves no count behind
    // a live switch: same refusal while the state is between models
    srv.draining.store(false, .seq_cst);
    sw.state.store(.loading, .seq_cst);
    const switching = try call(srv, a, .{});
    try t.expectEqual(@as(u16, 503), switching.status);
    try t.expectEqualStrings("engine_switching", code(switching.body));
    try t.expectEqual(before, srv.generating.load(.seq_cst));
    try t.expectEqual(idle_before, manager.last_activity_ns);
    try t.expectEqual(active_before, manager.active);
    try t.expectEqual(@as(u32, 0), e.asks); // neither refusal touched the engine
}

/// Count allocation calls, then fail one chosen call or the first after `armed`, allowing later reply allocations.
pub const FailOnce = struct {
    child: Allocator,
    calls: usize = 0,
    fail_at: ?usize = null,
    armed: ?*std.atomic.Value(bool) = null,
    failed: bool = false,

    pub fn allocator(f: *FailOnce) Allocator {
        return .{ .ptr = f, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn of(ctx: *anyopaque) *FailOnce {
        return @ptrCast(@alignCast(ctx));
    }

    fn alloc(ctx: *anyopaque, n: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const f = of(ctx);
        const at = f.calls;
        f.calls += 1;
        const chosen = if (f.fail_at) |want| at == want else false;
        const armed = if (f.armed) |flag| flag.load(.acquire) else false;
        if (!f.failed and (chosen or armed)) {
            f.failed = true;
            f.fail_at = null;
            return null;
        }
        return f.child.rawAlloc(n, alignment, ra);
    }

    fn resize(ctx: *anyopaque, old: []u8, alignment: std.mem.Alignment, n: usize, ra: usize) bool {
        return of(ctx).child.rawResize(old, alignment, n, ra);
    }

    fn remap(ctx: *anyopaque, old: []u8, alignment: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        return of(ctx).child.rawRemap(old, alignment, n, ra);
    }

    fn free(ctx: *anyopaque, old: []u8, alignment: std.mem.Alignment, ra: usize) void {
        of(ctx).child.rawFree(old, alignment, ra);
    }
};

test "security: prompt cache flush: a caller that may not flush is refused before a large body is read" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    for ([_]usize{ 2, 100 * 1024 }) |size| {
        const body = try a.alloc(u8, size);
        @memset(body, ' ');
        var wire: Wire = .{ .a = a };
        var headers = [_]http.Header{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{size}) }};
        var conn: http.Conn = .{ .fd = -1, .peer = "10.1.2.3", .buf = body, .end = size, .gpa = a, .version = "HTTP/1.1", .method = "POST", .path = flush.path, .headers = &headers, .write_hooks = .{ .ctx = &wire, .write = Wire.write }, .close = false };
        routes.dispatch(srv, &conn, a);
        try t.expect(std.mem.startsWith(u8, wire.bytes.items, "HTTP/1.1 403 "));
        try t.expect(std.mem.indexOf(u8, wire.bytes.items, "loopback_only") != null);
        if (size > http_body.unread_limit) {
            try t.expectEqual(@as(usize, 0), conn.start); // main: all 100 KiB read before the refusal
            try t.expect(conn.close); // its unread bytes never become a request
        } else {
            try t.expectEqual(size, conn.start); // a small body is taken, so the connection stays in step
            try t.expect(!conn.close);
        }
    }
    try t.expectEqual(@as(u32, 0), e.asks);
}
