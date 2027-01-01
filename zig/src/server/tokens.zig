//! vLLM's /tokenize and /detokenize (the ids chat and completions would run), /apply-template, a reply's token SHA.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const messages = @import("messages.zig");
const images = @import("images.zig");
const prompt = @import("prompt.zig");
const tool_specs = @import("tool_specs.zig");
const routes = @import("routes.zig");
const http_body = @import("http_body.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

pub const paths = [_][]const u8{ "/tokenize", "/v1/tokenize", "/detokenize", "/v1/detokenize", "/apply-template", "/v1/apply-template" };

fn flag(cx: *Cx, body: Value, name: []const u8, default: bool) errors.Refused!bool {
    const v = body.get(name) orelse return default;
    if (v != .bool) return cx.fail(.request, "{s} must be a boolean", .{name});
    return v.bool;
}

/// The ids a body renders to, with main's named effort and media expansion preserved.
pub fn messageIds(srv: *Server, cx: *Cx, body: Value) errors.Refused![]const u32 {
    const generation = try flag(cx, body, "add_generation_prompt", true);
    const normalized = try messages.normalizeWith(cx, body.get("messages"), "system", srv.needs_user_after_tool, srv.media());
    const msgs = try @import("deferred_tools.zig").resolve(cx, normalized, body.get("tools"), srv.text.deferred_native);
    const tools = tool_specs.active(cx, body.get("tools"), body.get("tool_choice")) catch |e| switch (e) {
        error.Refused => return cx.refuse(cx.message), // a ValueError here is a RequestError
        else => |x| return x,
    };
    const thinking = try fields.thinkingFields(cx, body, srv.effort_levels);
    const on = thinking.enable orelse srv.config.enable_thinking;
    cx.clear_thinking = thinking.clear;
    cx.named_effort = fields.namedEffort(thinking.effort, srv.effort_levels);
    cx.template_fields = body;
    const ids = prompt.renderIds(srv, cx, msgs, tools, on, srv.effortFor(thinking.effort), generation) catch |e| switch (e) {
        error.Refused => return cx.other(cx.message),
        else => |x| return x,
    };
    // media expanded as the chat route expands them: each image's tokens, each video's frame groups
    if (try images.expandWithLimits(srv.info.vision, if (srv.config.vision_urls) images.Fetch.network(srv.io) else null, srv.text, cx, msgs, ids, 0, srv.imageLimits(null), srv.imageCache())) |x| return x.ids;
    if (try @import("audio.zig").expand(srv.info.audio, cx, msgs, ids, 0)) |x| return x.ids;
    return ids;
}

fn tokenize(srv: *Server, cx: *Cx, body: Value) errors.Refused!Value {
    const a = cx.a;
    if (body != .object) return cx.refuse("the request body must be a JSON object");
    const strings = try flag(cx, body, "return_token_strs", false);
    var ids: []const u32 = undefined;
    if (body.has("messages")) {
        ids = try messageIds(srv, cx, body);
    } else {
        const text = body.get("prompt");
        try @import("prompt_budget.zig").check(cx, text, "");
        if (text == null or text.? != .string) return cx.refuse("prompt must be a string (or send messages)");
        const special = try flag(cx, body, "add_special_tokens", true);
        ids = srv.text.encode(a, text.?.string, special) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Template => return cx.other("the tokenizer cannot encode this prompt"),
        };
    }
    try @import("prompt_budget.zig").ids(cx, ids.len);
    const o = try json.newObject(a);
    try o.put(a, "count", try json.intValue(a, ids.len));
    try o.put(a, "max_model_len", if (srv.info.context_window > 0) try json.intValue(a, srv.info.context_window) else .null);
    const list = try a.alloc(Value, ids.len);
    for (ids, list) |t, *slot| slot.* = try json.intValue(a, t);
    try o.put(a, "tokens", .{ .array = list });
    if (strings) {
        const strs = try a.alloc(Value, ids.len);
        for (ids, strs) |t, *slot| slot.* = .{ .string = srv.text.tokenString(a, t) catch "" };
        try o.put(a, "token_strs", .{ .array = strs });
    }
    return .{ .object = o };
}

fn detokenize(srv: *Server, cx: *Cx, body: Value) errors.Refused!Value {
    if (body != .object) return cx.refuse("the request body must be a JSON object");
    var value = body.get("tokens") orelse Value.null;
    if (value == .array and value.array.len == 1 and value.array[0] == .array) value = value.array[0];
    if (value != .array) return cx.refuse("tokens must be a list of integer token ids (one prompt a request)");
    for (value.array) |t| if (t != .int) return cx.refuse("tokens must be a list of integer token ids (one prompt a request)");
    const vocab = srv.text.vocabSize();
    try @import("prompt_budget.zig").ids(cx, value.array.len);
    const out = try cx.a.alloc(u32, value.array.len);
    for (value.array, out) |t, *slot| {
        const n = t.int64() orelse -1;
        if (n < 0 or n >= vocab) return cx.fail(.request, "tokens token ids must be in the vocabulary's range 0 to {d}", .{@as(i64, vocab) - 1});
        slot.* = @intCast(n);
    }
    const text = srv.text.decode(cx.a, out) catch return error.OutOfMemory;
    const o = try json.newObject(cx.a);
    try o.put(cx.a, "prompt", .{ .string = text });
    return .{ .object = o };
}

/// The prompt text /tokenize's `messages` render to, decoded with its special tokens: no engine work.
fn applyTemplate(srv: *Server, cx: *Cx, body: Value) errors.Refused!Value {
    if (body != .object) return cx.refuse("the request body must be a JSON object");
    if (!body.has("messages")) return cx.refuse("messages is required");
    const rendered = try messageIds(srv, cx, body);
    try @import("prompt_budget.zig").ids(cx, rendered.len);
    const text = try srv.text.decode(cx.a, rendered);
    const o = try json.newObject(cx.a);
    try o.put(cx.a, "prompt", .{ .string = text });
    return .{ .object = o };
}

/// `route` is one of `paths`.
pub fn post(srv: *Server, conn: *Conn, a: Allocator, route: []const u8) void {
    var cx: Cx = .{ .a = a };
    const reply = blk: {
        const is_detokenize = std.mem.endsWith(u8, route, "/detokenize");
        const body = http_body.readJsonMax(conn, &cx, if (is_detokenize) http_body.limit else srv.requestBodyLimit(http_body.limit)) catch break :blk null;
        const run = if (std.mem.endsWith(u8, route, "/apply-template")) applyTemplate(srv, &cx, body) else if (is_detokenize) detokenize(srv, &cx, body) else tokenize(srv, &cx, body);
        break :blk run catch null;
    };
    if (reply) |r| return routes.sendValue(conn, a, 200, r);
    const o = json.newObject(a) catch return;
    o.put(a, "message", .{ .string = cx.message }) catch return;
    o.put(a, "type", .{ .string = "invalid_request_error" }) catch return;
    const wrapped = json.newObject(a) catch return;
    wrapped.put(a, "error", .{ .object = o }) catch return;
    routes.sendValue(conn, a, cx.status(), .{ .object = wrapped });
}

fn writeU32Dec(dst: []u8, v: u32) usize {
    var tmp: [10]u8 = undefined;
    var n: usize = 0;
    var x = v;
    while (true) {
        tmp[n] = @intCast('0' + (x % 10));
        n += 1;
        x /= 10;
        if (x == 0) break;
    }
    for (0..n) |i| dst[i] = tmp[n - 1 - i];
    return n;
}

/// The reply's token ids hashed: drafted and ``"draft": false`` replies must match.
pub fn tokenSha256(tokens: []const u32) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    for (tokens, 0..) |t, i| {
        if (len + 11 > buf.len) {
            h.update(buf[0..len]);
            len = 0;
        }
        if (i > 0) {
            buf[len] = ',';
            len += 1;
        }
        len += writeU32Dec(buf[len..], t);
    }
    if (len > 0) h.update(buf[0..len]);
    var d: [32]u8 = undefined;
    h.final(&d);
    return std.fmt.bytesToHex(d, .lower);
}

/// The existing short token fingerprint remains available to clients.
pub fn tokenSha(tokens: []const u32) [12]u8 {
    return tokenSha256(tokens)[0..12].*;
}

test "full token SHA hashes decimal ids with commas and preserves the short fingerprint" {
    const ids = [_]u32{ 1, 23, 456, 0xffffffff };
    try std.testing.expectEqualStrings(
        "59ce3a8d28d46b5fe396be42f190dd3dd26a64b88007ad56d7cd3609fd42bf8c",
        &tokenSha256(&ids),
    );
    try std.testing.expectEqualStrings(tokenSha256(&ids)[0..12], &tokenSha(&ids));
    try std.testing.expectEqualStrings(
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        &tokenSha256(&.{}),
    );
    try std.testing.expect(!std.mem.eql(u8, &tokenSha256(&.{ 1, 23 }), &tokenSha256(&.{ 12, 3 })));
}

fn tokenLimitReply(srv: *Server, a: Allocator, count: usize) errors.Refused!Value {
    var cx: Cx = .{ .a = a };
    const text = try a.alloc(u8, count);
    @memset(text, 'a');
    const body = try json.newObject(a);
    try body.put(a, "prompt", .{ .string = text });
    return tokenize(srv, &cx, .{ .object = body });
}

test "HTTP limits: strict tokenization caps ids before reply arrays while unset preserves them" {
    const name = @import("resource_limits").switch_name;
    const saved = if (std.c.getenv(name)) |v| try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        _ = if (saved) |v| @import("sys").env.setenv(name, v, 1) else @import("sys").env.unsetenv(name);
        if (saved) |v| std.testing.allocator.free(v);
    }
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var srv: Server = undefined;
    srv.text = @import("mark_text.zig").MarkText.text();
    srv.info = .{ .context_window = 0 };
    _ = @import("sys").env.unsetenv(name);
    const plain = try tokenLimitReply(&srv, arena.allocator(), 32769);
    try std.testing.expectEqual(@as(?i64, 32769), plain.get("count").?.int64());
    _ = @import("sys").env.setenv(name, "1", 1);
    try std.testing.expectError(error.Refused, tokenLimitReply(&srv, arena.allocator(), 32769));
}
