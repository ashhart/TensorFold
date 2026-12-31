//! POST /v1/prefill via key gate and dispatcher: prefill-ahead, per-key cache isolation, refusals and auth scopes.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const model_text = @import("model_text.zig");
const routes = @import("routes.zig");
const server = @import("server.zig");
const http = @import("http_conn.zig");
const auth = @import("auth.zig");
const auth_gate = @import("auth_gate.zig");
const scope = @import("auth_scope.zig");
const cache_handle = @import("cache_handle.zig");
const Allocator = std.mem.Allocator;
const t = std.testing;

const JsonText = struct {
    fn text() model_text.Text {
        return .{ .ctx = undefined, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = templateSource } };
    }
    fn encode(_: *anyopaque, a: Allocator, input: []const u8, _: bool) model_text.Error![]u32 {
        const ids = try a.alloc(u32, input.len);
        for (input, ids) |byte, *id| id.* = byte;
        return ids;
    }
    fn decode(_: *anyopaque, a: Allocator, ids: []const u32) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        for (ids) |id| if (id < 256) try out.append(a, @intCast(id));
        return out.toOwnedSlice(a);
    }
    fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
        return null;
    }
    fn tokenString(_: *anyopaque, a: Allocator, id: u32) Allocator.Error![]u8 {
        return std.fmt.allocPrint(a, "{d}", .{id});
    }
    fn vocabSize(_: *anyopaque) u32 {
        return 256;
    }
    fn eosIds(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn render(_: *anyopaque, a: Allocator, messages: json.Value, opts: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        const said = try json.stringify(a, messages, .{});
        const tools = if (opts.tools) |v| try json.stringify(a, v, .{}) else "";
        return .{ .text = try std.mem.concat(a, u8, &.{ said, tools }) };
    }
    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
};

const FakeEngine = struct {
    window: u32 = 4096,
    prompt_cache: bool = true,
    warm_turns: bool = true,
    cache_salt: bool = true,
    fail_pressure: bool = false,
    emit_cancel: bool = false,
    cached_reply: u32 = 0,
    emit_ticket: ?[32]u8 = null,
    count: usize = 0,
    last_background: bool = true,
    last_max_tokens: u32 = 999,
    last_salt: u64 = 0,
    last_salted: bool = false,
    last_prompt_len: usize = 0,
    last_prompt: [4096]u32 = undefined,
    last_cache_key_len: usize = 0,
    last_cache_key: [4096]u32 = undefined,

    fn engine(e: *FakeEngine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn cast(ctx: *anyopaque) *FakeEngine {
        return @ptrCast(@alignCast(ctx));
    }
    fn info(ctx: *anyopaque) api.Info {
        const e = cast(ctx);
        return .{
            .context_window = e.window,
            .prompt_cache = e.prompt_cache,
            .warm_turns = e.warm_turns,
            .cache_salt = e.cache_salt,
        };
    }
    fn submit(ctx: *anyopaque, id: api.Id, req: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e = cast(ctx);
        if (e.fail_pressure) return error.MemoryPressure;
        e.last_background = req.background;
        if (!req.background) {
            e.count += 1;
            e.last_max_tokens = req.max_tokens;
            e.last_salt = req.cache_salt;
            e.last_salted = req.salted;
            e.last_prompt_len = req.prompt.len;
            @memcpy(e.last_prompt[0..req.prompt.len], req.prompt);
            const ck = req.cacheKey();
            e.last_cache_key_len = ck.len;
            @memcpy(e.last_cache_key[0..ck.len], ck);
        }
        if (e.emit_cancel) {
            sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .cancelled } });
            return;
        }
        sink.event(sink.ctx, id, &.{ .prefilled = e.cached_reply });
        if (req.max_tokens > 0) sink.event(sink.ctx, id, &.{ .tokens = &.{'x'} });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = if (req.max_tokens == 0) .length else .stop, .cache_ticket = e.emit_ticket } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const Wire = struct {
    a: Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(p: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(p));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

const Answer = struct { status: u16, body: []const u8 };

fn send(srv: *server.Server, a: Allocator, path: []const u8, body: []const u8, keys: ?*auth.Store, key: ?[]const u8) !Answer {
    var wire: Wire = .{ .a = a };
    var headers: std.ArrayList(http.Header) = .empty;
    try headers.append(a, .{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) });
    if (key) |k| try headers.append(a, .{ .name = "Authorization", .value = try std.fmt.allocPrint(a, "Bearer {s}", .{k}) });
    var c: http.Conn = .{
        .fd = -1,
        .peer = "127.0.0.1",
        .buf = try a.dupe(u8, body),
        .end = body.len,
        .gpa = a,
        .version = "HTTP/1.1",
        .method = "POST",
        .path = path,
        .headers = headers.items,
        .key_scopes = if (keys == null) scope.full else .{},
        .write_hooks = .{ .ctx = &wire, .write = Wire.write },
    };
    if (keys == null or auth_gate.admit(keys, &c, a)) routes.dispatch(srv, &c, a);
    const out = wire.bytes.items;
    const at = std.mem.indexOf(u8, out, "\r\n\r\n") orelse return error.MissingHttpHead;
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .body = out[at + 4 ..] };
}

fn makeServerWithKeep(eng: *FakeEngine, per_key: bool, keep_s: u32) !*server.Server {
    return server.Server.init(t.allocator, t.io, eng.engine(), JsonText.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
        .cache_salt_per_key = per_key,
        .confidential_keep_seconds = keep_s,
    }, null);
}

fn makeServer(eng: *FakeEngine, per_key: bool) !*server.Server {
    return makeServerWithKeep(eng, per_key, 0);
}

test "prefill route: valid chat and completions prefill-ahead submit max_tokens=0 and match exact prompt ids" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: FakeEngine = .{ .cached_reply = 5, .emit_ticket = @splat(0x42) };
    const srv = try makeServer(&eng, false);
    defer srv.deinit();

    const chat_body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hello world\"}]}";
    const r1 = try send(srv, a, "/v1/prefill", chat_body, null, null);
    try t.expectEqual(@as(u16, 200), r1.status);
    try t.expectEqual(@as(usize, 1), eng.count);
    try t.expectEqual(@as(u32, 0), eng.last_max_tokens);
    const prefill_ids = try a.dupe(u32, eng.last_prompt[0..eng.last_prompt_len]);
    const j1 = (try json.parse(a, r1.body)).ok;
    try t.expectEqualStrings("prefill", j1.strField("object").?);
    try t.expectStringStartsWith(j1.strField("id").?, "prefill-");
    try t.expectEqual(@as(i64, @intCast(prefill_ids.len)), j1.get("prompt_tokens").?.int64().?);
    try t.expectEqual(@as(i64, 5), j1.get("cached_tokens").?.int64().?);
    try t.expectEqual(@as(i64, @intCast(prefill_ids.len - 5)), j1.get("prefilled_tokens").?.int64().?);
    const handle = j1.strField("cache_handle").?;
    try t.expect(cache_handle.decode(&srv.cache_handle_key, null, handle) != null);

    // Same body on /v1/chat/completions produces identical prompt token IDs.
    const chat_r = try send(srv, a, "/v1/chat/completions", chat_body, null, null);
    try t.expectEqual(@as(u16, 200), chat_r.status);
    try t.expectEqualSlices(u32, prefill_ids, eng.last_prompt[0..eng.last_prompt_len]);

    // Raw completions prompt also prefills with max_tokens == 0 and exact ids.
    const comp_body = "{\"model\":\"m\",\"prompt\":\"raw completion prefix\",\"max_tokens\":0}";
    const r2 = try send(srv, a, "/v1/prefill", comp_body, null, null);
    try t.expectEqual(@as(u16, 200), r2.status);
    try t.expectEqual(@as(u32, 0), eng.last_max_tokens);
    const comp_ids = try a.dupe(u32, eng.last_prompt[0..eng.last_prompt_len]);
    const comp_r = try send(srv, a, "/v1/completions", "{\"model\":\"m\",\"prompt\":\"raw completion prefix\"}", null, null);
    try t.expectEqual(@as(u16, 200), comp_r.status);
    try t.expectEqualSlices(u32, comp_ids, eng.last_prompt[0..eng.last_prompt_len]);
}

test "prefill route: per-API-key cache namespace isolates key A from key B even on identical prompts and salts" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: FakeEngine = .{ .emit_ticket = @splat(0x7a) };
    const srv = try makeServer(&eng, true);
    defer srv.deinit();

    const KeyFile = @import("auth_scope_test.zig").KeyFile;
    var kf = try KeyFile.init("alpha[inference]: secret-a\nbeta[inference]: secret-b\n");
    defer kf.deinit();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{}, "", kf.path, false, &problem);
    defer keys.deinit();

    const req = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"shared system prompt\"}],\"cache_salt\":\"same\"}";
    const ra = try send(srv, a, "/v1/prefill", req, &keys, "secret-a");
    try t.expectEqual(@as(u16, 200), ra.status);
    try t.expect(eng.last_salted);
    const salt_a = eng.last_salt;
    const key_a = try a.dupe(u32, eng.last_cache_key[0..eng.last_cache_key_len]);
    const handle_a = (try json.parse(a, ra.body)).ok.strField("cache_handle").?;

    const rb = try send(srv, a, "/v1/prefill", req, &keys, "secret-b");
    try t.expectEqual(@as(u16, 200), rb.status);
    try t.expect(eng.last_salted);
    const salt_b = eng.last_salt;
    const key_b = try a.dupe(u32, eng.last_cache_key[0..eng.last_cache_key_len]);

    // Key A and Key B MUST get distinct non-zero salts and distinct salted cache keys.
    try t.expect(salt_a != 0 and salt_b != 0 and salt_a != salt_b);
    try t.expect(!std.mem.eql(u32, key_a, key_b));

    // Key A's cache_handle decodes ONLY for Key A's digest, never for Key B's digest.
    const digest_a = keys.matchIdentity(a, "Bearer secret-a", null).?.digest;
    const digest_b = keys.matchIdentity(a, "Bearer secret-b", null).?.digest;
    try t.expect(cache_handle.decode(&srv.cache_handle_key, digest_a, handle_a) != null);
    try t.expect(cache_handle.decode(&srv.cache_handle_key, digest_b, handle_a) == null);

    // Follow-up chat turn by Key A hits the exact same salted cache key as Key A's prefill.
    const chat_a = try send(srv, a, "/v1/chat/completions", req, &keys, "secret-a");
    try t.expectEqual(@as(u16, 200), chat_a.status);
    try t.expectEqual(salt_a, eng.last_salt);
    try t.expectEqualSlices(u32, key_a, eng.last_cache_key[0..eng.last_cache_key_len]);
}

test "prefill route: invalid payloads return 400 and never touch the engine" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: FakeEngine = .{};
    const srv = try makeServer(&eng, false);
    defer srv.deinit();

    const bad_cases = [_][]const u8{
        "[]",
        "{}",
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"prompt\":\"b\"}",
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"stream\":true}",
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"max_tokens\":8}",
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"max_completion_tokens\":4}",
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"n\":2}",
        "{\"model\":\"m\",\"prompt\":[\"a\",\"b\"]}",
    };
    for (bad_cases) |body| {
        const res = try send(srv, a, "/v1/prefill", body, null, null);
        try t.expectEqual(@as(u16, 400), res.status);
    }
    try t.expectEqual(@as(usize, 0), eng.count);
}

test "prefill route: unsupported pinning, prompt cache, or namespace isolation fails closed with 501" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";

    {
        var eng: FakeEngine = .{ .prompt_cache = false };
        const srv = try makeServer(&eng, false);
        defer srv.deinit();
        const r = try send(srv, a, "/v1/prefill", body, null, null);
        try t.expectEqual(@as(u16, 501), r.status);
        try t.expectEqualStrings("prompt_cache_unsupported", (try json.parse(a, r.body)).ok.get("error").?.strField("code").?);
        try t.expectEqual(@as(usize, 0), eng.count);
    }
    {
        var eng: FakeEngine = .{ .prompt_cache = true, .warm_turns = false };
        const srv = try makeServer(&eng, false);
        defer srv.deinit();
        const r = try send(srv, a, "/v1/prefill", body, null, null);
        try t.expectEqual(@as(u16, 501), r.status);
        try t.expectEqualStrings("prefill_pinning_unsupported", (try json.parse(a, r.body)).ok.get("error").?.strField("code").?);
        try t.expectEqual(@as(usize, 0), eng.count);
    }
    {
        var eng: FakeEngine = .{ .prompt_cache = true, .warm_turns = true, .cache_salt = false };
        const srv = try makeServer(&eng, true);
        defer srv.deinit();
        const KeyFile = @import("auth_scope_test.zig").KeyFile;
        var kf = try KeyFile.init("alpha[inference]: secret-a\n");
        defer kf.deinit();
        var problem: []const u8 = "";
        var keys = try auth.Store.init(t.allocator, &.{}, "", kf.path, false, &problem);
        defer keys.deinit();
        const r = try send(srv, a, "/v1/prefill", body, &keys, "secret-a");
        try t.expectEqual(@as(u16, 501), r.status);
        try t.expectEqualStrings("cache_namespace_unsupported", (try json.parse(a, r.body)).ok.get("error").?.strField("code").?);
        try t.expectEqual(@as(usize, 0), eng.count);
    }
    {
        // With --cache-salt-per-key off, a keyed request without backend cache_salt succeeds unsalted.
        var eng: FakeEngine = .{ .prompt_cache = true, .warm_turns = true, .cache_salt = false };
        const srv = try makeServer(&eng, false);
        defer srv.deinit();
        const KeyFile = @import("auth_scope_test.zig").KeyFile;
        var kf = try KeyFile.init("alpha[inference]: secret-a\n");
        defer kf.deinit();
        var problem: []const u8 = "";
        var keys = try auth.Store.init(t.allocator, &.{}, "", kf.path, false, &problem);
        defer keys.deinit();
        const r = try send(srv, a, "/v1/prefill", body, &keys, "secret-a");
        try t.expectEqual(@as(u16, 200), r.status);
        try t.expectEqual(@as(u64, 0), eng.last_salt);
        try t.expect(!eng.last_salted);
    }
}

test "prefill route: enforces auth scope gate and returns 503 on memory pressure" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: FakeEngine = .{};
    const srv = try makeServer(&eng, false);
    defer srv.deinit();

    const KeyFile = @import("auth_scope_test.zig").KeyFile;
    var kf = try KeyFile.init("inf[inference]: k-inf\nrd[read]: k-read\nsw[switch]: k-sw\nadm[admin]: k-adm\n");
    defer kf.deinit();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{}, "", kf.path, false, &problem);
    defer keys.deinit();
    const body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";

    try t.expectEqual(@as(u16, 401), (try send(srv, a, "/v1/prefill", body, &keys, null)).status);
    try t.expectEqual(@as(u16, 403), (try send(srv, a, "/v1/prefill", body, &keys, "k-read")).status);
    try t.expectEqual(@as(u16, 403), (try send(srv, a, "/v1/prefill", body, &keys, "k-sw")).status);
    try t.expectEqual(@as(usize, 0), eng.count);

    try t.expectEqual(@as(u16, 200), (try send(srv, a, "/v1/prefill", body, &keys, "k-inf")).status);
    try t.expectEqual(@as(u16, 200), (try send(srv, a, "/v1/prefill", body, &keys, "k-adm")).status);
    try t.expectEqual(@as(usize, 2), eng.count);

    eng.fail_pressure = true;
    const p = try send(srv, a, "/v1/prefill", body, &keys, "k-inf");
    try t.expectEqual(@as(u16, 503), p.status);
    try t.expectEqualStrings("memory_pressure", (try json.parse(a, p.body)).ok.get("error").?.strField("code").?);
}

test "prefill route: keyed prefill matches chat cache salt when --cache-salt-per-key is off" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: FakeEngine = .{};
    const srv = try makeServer(&eng, false);
    defer srv.deinit();

    const KeyFile = @import("auth_scope_test.zig").KeyFile;
    var kf = try KeyFile.init("alpha[inference]: secret-a\nbeta[inference]: secret-b\n");
    defer kf.deinit();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{}, "", kf.path, false, &problem);
    defer keys.deinit();

    const plain = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"shared prompt\"}]}";
    const rp = try send(srv, a, "/v1/prefill", plain, &keys, "secret-a");
    try t.expectEqual(@as(u16, 200), rp.status);
    try t.expectEqual(@as(u64, 0), eng.last_salt);
    try t.expect(!eng.last_salted);
    const key_prefill = try a.dupe(u32, eng.last_cache_key[0..eng.last_cache_key_len]);

    const rc = try send(srv, a, "/v1/chat/completions", plain, &keys, "secret-a");
    try t.expectEqual(@as(u16, 200), rc.status);
    try t.expectEqual(@as(u64, 0), eng.last_salt);
    try t.expectEqualSlices(u32, key_prefill, eng.last_cache_key[0..eng.last_cache_key_len]);

    // Explicit client cache_salt also matches identically across /v1/prefill and /v1/chat/completions.
    const salted_req = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"shared prompt\"}],\"cache_salt\":\"tenant-x\"}";
    const rps = try send(srv, a, "/v1/prefill", salted_req, &keys, "secret-a");
    try t.expectEqual(@as(u16, 200), rps.status);
    const psalt = eng.last_salt;
    const pkey = try a.dupe(u32, eng.last_cache_key[0..eng.last_cache_key_len]);
    const rcs = try send(srv, a, "/v1/chat/completions", salted_req, &keys, "secret-a");
    try t.expectEqual(@as(u16, 200), rcs.status);
    try t.expectEqual(psalt, eng.last_salt);
    try t.expectEqualSlices(u32, pkey, eng.last_cache_key[0..eng.last_cache_key_len]);
}

test "prefill route: --confidential-keep-seconds never produces salt 0 and matches chat keepSalt" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: FakeEngine = .{};
    const srv = try makeServerWithKeep(&eng, false, 60);
    defer srv.deinit();

    const KeyFile = @import("auth_scope_test.zig").KeyFile;
    var kf = try KeyFile.init("alpha[inference]: secret-a\nbeta[inference]: secret-b\n");
    defer kf.deinit();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{}, "", kf.path, false, &problem);
    defer keys.deinit();

    const req = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"confidential\"}],\"keep_seconds\":30}";
    // Keyless with keep_seconds > 0 MUST produce a non-zero tenant salt matching /v1/chat/completions.
    const r_keyless = try send(srv, a, "/v1/prefill", req, null, null);
    try t.expectEqual(@as(u16, 200), r_keyless.status);
    try t.expect(eng.last_salt != 0 and eng.last_salted);
    const keyless_salt = eng.last_salt;
    const c_keyless = try send(srv, a, "/v1/chat/completions", req, null, null);
    try t.expectEqual(@as(u16, 200), c_keyless.status);
    try t.expectEqual(keyless_salt, eng.last_salt);

    // Keyed with keep_seconds > 0 MUST isolate keys and match /v1/chat/completions even with --cache-salt-per-key off.
    const ra = try send(srv, a, "/v1/prefill", req, &keys, "secret-a");
    try t.expectEqual(@as(u16, 200), ra.status);
    const salt_a = eng.last_salt;
    try t.expect(salt_a != 0 and salt_a != keyless_salt);
    const ca = try send(srv, a, "/v1/chat/completions", req, &keys, "secret-a");
    try t.expectEqual(@as(u16, 200), ca.status);
    try t.expectEqual(salt_a, eng.last_salt);

    const rb = try send(srv, a, "/v1/prefill", req, &keys, "secret-b");
    try t.expectEqual(@as(u16, 200), rb.status);
    try t.expect(eng.last_salt != 0 and eng.last_salt != salt_a);
}

test "prefill route: forces foreground submission for title/background prompts and returns 501 JSON when engine cancels retention" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: FakeEngine = .{};
    const srv = try makeServer(&eng, false);
    defer srv.deinit();

    // Title-shaped or background-priority prompts still submit foreground (background=false).
    const bg_req = "{\"model\":\"m\",\"priority\":\"background\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a short title for this chat\"}]}";
    const r_bg = try send(srv, a, "/v1/prefill", bg_req, null, null);
    try t.expectEqual(@as(u16, 200), r_bg.status);
    try t.expect(!eng.last_background);
    try t.expectEqual(@as(usize, 1), eng.count);
    try t.expectEqual(@as(u32, 0), eng.last_max_tokens);

    // Engine-cancelled warm pass returns structured 501 JSON instead of 200 or an empty socket drop.
    eng.emit_cancel = true;
    const r_cancel = try send(srv, a, "/v1/prefill", "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}", null, null);
    try t.expectEqual(@as(u16, 501), r_cancel.status);
    const err_obj = (try json.parse(a, r_cancel.body)).ok.get("error").?;
    try t.expectEqualStrings("prefill_not_retained", err_obj.strField("code").?);
}
