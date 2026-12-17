//! The forget handler through real dispatch, chat preparation and auth policy, without sockets.
const std = @import("std");
const t = std.testing;
const api = @import("engine_api");
const pc = api.prompt_cache;
const server = @import("root.zig");
const routes = @import("routes.zig");
const http = @import("http_conn.zig");
const late = @import("late_system_test.zig");
const json = @import("json");
const scope = @import("auth_scope.zig");

const Backend = struct {
    store: pc.Store = undefined,
    calls: usize = 0,
    fail_once: ?anyerror = null,
    fn init(b: *Backend) void {
        b.store = pc.Store.init(t.allocator, .{ .ptr = b, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } }, .{ .min_prompt = 0, .min_gap = 1 }, 1 << 20);
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 4;
    }
    fn save(_: *anyopaque, _: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const state = try t.allocator.create(u32);
        state.* = at;
        return state;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}
    fn drop(_: *anyopaque, state: pc.Saved) void {
        t.allocator.destroy(@as(*u32, @ptrCast(@alignCast(state))));
    }
    fn engine(b: *Backend) api.Engine {
        return .{ .ctx = b, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory, .imprint = imprint } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .cache_salt = true };
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Busy;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    fn imprint(ctx: *anyopaque, ask: *api.ImprintAsk) bool {
        const b: *Backend = @ptrCast(@alignCast(ctx));
        b.calls += 1;
        if (b.fail_once) |err| {
            b.fail_once = null;
            defer ask.releaseOwned();
            defer ask.done.store(true, .release);
            ask.failed = err;
            return true;
        }
        ask.answer(&b.store, .{});
        return true;
    }
};

const Wire = struct {
    a: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

fn call(srv: *server.Server, a: std.mem.Allocator, method: []const u8, path: []const u8, body: []const u8, peer: []const u8) !struct { status: u16, body: json.Value } {
    var wire: Wire = .{ .a = a };
    var headers = [_]http.Header{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }};
    var conn: http.Conn = .{ .fd = -1, .peer = peer, .buf = try a.dupe(u8, body), .end = body.len, .gpa = a, .version = "HTTP/1.1", .method = method, .path = path, .headers = &headers, .write_hooks = .{ .ctx = &wire, .write = Wire.write } };
    routes.dispatch(srv, &conn, a);
    const raw = wire.bytes.items;
    const split = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.NoReply;
    const parsed = try json.parse(a, raw[split + 4 ..]);
    return .{ .status = try std.fmt.parseInt(u16, raw[9..12], 10), .body = switch (parsed) {
        .ok => |v| v,
        .err => .null,
    } };
}

fn number(body: json.Value, key: []const u8) i64 {
    return body.get(key).?.int64().?;
}

test "imprint forget: explicit prefix, unknown prefix, bad inputs and unchanged bodiless DELETE" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var b: Backend = .{};
    b.init();
    defer b.store.deinit();
    var text: late.DropLate = .{};
    const srv = try server.Server.init(t.allocator, t.io, b.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .saved_conversations = true }, null);
    defer srv.deinit();
    try t.expect(b.store.keep(&.{ 1, 2, 3, 4 }, 3, null, &.{}, &.{}));
    try t.expect(b.store.keep(&.{ 1, 9, 3, 4 }, 3, null, &.{}, &.{}));
    const denied = try call(srv, a, "POST", "/v1/imprint/forget", "{\"prefix\":[1,2]}", "192.0.2.1");
    try t.expectEqual(@as(u16, 403), denied.status);
    try t.expectEqual(@as(usize, 0), b.calls);
    const got = try call(srv, a, "POST", "/v1/imprint/forget?source=chat", "{\"prefix\":[1,2]}", "127.0.0.1");
    try t.expectEqual(@as(u16, 200), got.status);
    try t.expectEqualStrings("imprint.forget", got.body.strField("object").?);
    try t.expectEqual(@as(i64, 1), number(got.body, "states"));
    try t.expectEqual(@as(i64, 4), number(got.body, "ram_bytes"));
    const unknown = try call(srv, a, "POST", "/v1/imprint/forget", "{\"prefix\":[8]}", "127.0.0.1");
    try t.expectEqual(@as(i64, 0), number(unknown.body, "states"));
    try t.expectEqual(@as(i64, 0), number(unknown.body, "freed_bytes"));
    const calls = b.calls;
    for ([_][]const u8{ "", "{}", "[]", "null", "{", "{\"prefix\":[]}", "{\"prefix\":[-1]}", "{\"prefix\":[4294967296]}", "{\"prefix\":[1.5]}", "{\"prefix\":[1],\"messages\":[]}" }) |bad| {
        const out = try call(srv, a, "POST", "/v1/imprint/forget", bad, "127.0.0.1");
        try t.expect(out.status >= 400 and out.status < 500);
    }
    try t.expectEqual(calls, b.calls);
    const legacy = try call(srv, a, "DELETE", "/v1/imprint", "", "127.0.0.1");
    try t.expectEqual(@as(u16, 200), legacy.status);
    try t.expectEqualStrings("imprint.forget", legacy.body.strField("object").?);
    try t.expect(legacy.body.get("states") == null);
    try t.expectEqual(@as(i64, 0), number(legacy.body, "freed_bytes"));
    try t.expectEqual(@as(usize, 1), b.store.entries.items.len);
    for ([_]scope.Scopes{ .{ .inference = true }, .{ .read = true } }) |scopes|
        try t.expect(!scope.allows(scopes, "POST", "/v1/imprint/forget"));
    try t.expect(scope.allows(scope.full, "POST", "/v1/imprint/forget"));
    srv.config.saved_conversations = false;
    try t.expectEqual(@as(u16, 404), (try call(srv, a, "POST", "/v1/imprint/forget", "{\"prefix\":[1]}", "127.0.0.1")).status);
}

test "imprint forget: chat rendering and salted explicit prefixes reach the same ask key as inference" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var b: Backend = .{};
    b.init();
    defer b.store.deinit();
    var text: late.DropLate = .{};
    const srv = try server.Server.init(t.allocator, t.io, b.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .saved_conversations = true }, null);
    defer srv.deinit();
    const words = "[user]hello\n";
    const tokens = try a.alloc(u32, words.len + 2);
    for (words, tokens[0..words.len]) |c, *token| token.* = c;
    @memcpy(tokens[words.len..], &[_]u32{ 1, 2 });
    try t.expect(b.store.keep(tokens, @intCast(tokens.len - 1), null, &.{}, &.{}));
    const chat = try call(srv, a, "POST", "/v1/imprint/forget", "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}", "127.0.0.1");
    try t.expectEqual(@as(u16, 200), chat.status);
    try t.expectEqual(@as(i64, 1), number(chat.body, "states"));
    var cx: @import("errors.zig").Cx = .{ .a = a };
    const body = (try json.parse(a, "{\"cache_salt\":\"one\"}")).ok;
    const id = try @import("cache_salt.zig").field(&srv.tool_ids, &cx, body);
    const key = try api.cache_salt_key.salted(a, &.{ 1, 2, 3, 4 }, id);
    b.store.salt = id;
    try t.expect(b.store.keep(key, 3, null, &.{}, &.{}));
    b.store.salt = null;
    try t.expect(b.store.keep(&.{ 1, 2, 3, 4 }, 3, null, &.{}, &.{}));
    const salted = try call(srv, a, "POST", "/v1/imprint/forget", "{\"prefix\":[1,2],\"cache_salt\":\"one\"}", "127.0.0.1");
    try t.expectEqual(@as(u16, 200), salted.status);
    try t.expectEqual(@as(i64, 1), number(salted.body, "states"));
    try t.expectEqual(@as(usize, 1), b.store.entries.items.len);
    try t.expectEqual(@as(?u64, null), b.store.entries.items[0].salt);
}

test "imprint forget: transient failure answers 500 and retry answers 200; paged disk answers 501" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var b: Backend = .{};
    b.init();
    defer b.store.deinit();
    var text: late.DropLate = .{};
    const srv = try server.Server.init(t.allocator, t.io, b.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .saved_conversations = true }, null);
    defer srv.deinit();
    try t.expect(b.store.keep(&.{ 1, 2, 3, 4 }, 3, null, &.{}, &.{}));
    b.fail_once = error.PageDiskUnsupported;
    const unsupported = try call(srv, a, "POST", "/v1/imprint/forget", "{\"prefix\":[1,2]}", "127.0.0.1");
    try t.expectEqual(@as(u16, 501), unsupported.status);
    try t.expectEqual(@as(usize, 1), b.store.entries.items.len);
    b.fail_once = error.RowsUnlink;
    const failed = try call(srv, a, "POST", "/v1/imprint/forget", "{\"prefix\":[1,2]}", "127.0.0.1");
    try t.expectEqual(@as(u16, 500), failed.status);
    try t.expectEqual(@as(usize, 1), b.store.entries.items.len);
    const retry = try call(srv, a, "POST", "/v1/imprint/forget", "{\"prefix\":[1,2]}", "127.0.0.1");
    try t.expectEqual(@as(u16, 200), retry.status);
    try t.expectEqual(@as(i64, 1), number(retry.body, "states"));
    try t.expectEqual(@as(usize, 0), b.store.entries.items.len);
}
