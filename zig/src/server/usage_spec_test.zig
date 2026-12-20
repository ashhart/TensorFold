//! `--usage-spec`: usage.spec in whole, streamed and include_usage replies; drafted replies only, flag on.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const model_text = @import("model_text.zig");
const routes = @import("routes.zig");
const server = @import("server.zig");
const http = @import("http_conn.zig");
const cli = @import("cli.zig");
const usage_spec = @import("usage_spec.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const t = std.testing;

/// Bytes as tokens; a chat renders as its messages' JSON.
const ByteText = struct {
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
    fn render(_: *anyopaque, a: Allocator, messages: Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        return .{ .text = try json.stringify(a, messages, .{}) };
    }
    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
};

/// Every reply is "ok" and ends with these draft counters.
const Engine = struct {
    stats: api.Stats = .{},

    fn engine(e: *Engine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096 };
    }
    fn submit(ctx: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .tokens = &.{ 'o', 'k' } });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop, .stats = e.stats } });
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

/// One POST through the dispatcher; the reply's body bytes.
fn post(srv: *server.Server, a: Allocator, path: []const u8, body: []const u8) ![]const u8 {
    var wire: Wire = .{ .a = a };
    const headers = try a.dupe(http.Header, &.{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }});
    var c: http.Conn = .{ .fd = -1, .peer = "127.0.0.1", .buf = try a.dupe(u8, body), .end = body.len, .gpa = a, .version = "HTTP/1.1", .method = "POST", .path = path, .headers = headers, .write_hooks = .{ .ctx = &wire, .write = Wire.write } };
    routes.dispatch(srv, &c, a);
    const out = wire.bytes.items;
    try t.expectEqualStrings("HTTP/1.1 200", out[0..12]);
    return out[(std.mem.indexOf(u8, out, "\r\n\r\n") orelse return error.MissingHttpHead) + 4 ..];
}

/// Every usage object a reply carries: the whole reply's, or each streamed chunk's in order.
fn usages(a: Allocator, body: []const u8) ![]const Value {
    var out: std.ArrayList(Value) = .empty;
    if (std.mem.startsWith(u8, body, "{")) {
        try out.append(a, (try json.parse(a, body)).ok.get("usage").?);
        return out.items;
    }
    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (!std.mem.startsWith(u8, line, "data: {")) continue;
        const chunk = (try json.parse(a, line["data: ".len..])).ok;
        if (chunk.get("usage")) |u| if (u != .null) try out.append(a, u);
    }
    return out.items;
}

const cases = [_]struct { path: []const u8, body: []const u8, n: i64 = 1 }{
    .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}" },
    .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"stream\":true}" },
    .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"stream\":true,\"stream_options\":{\"include_usage\":true}}" },
    .{ .path = "/v1/completions", .body = "{\"prompt\":\"Hi\"}" },
    .{ .path = "/v1/completions", .body = "{\"prompt\":\"Hi\",\"stream\":true,\"stream_options\":{\"include_usage\":true}}" },
    .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"n\":2}", .n = 2 },
    .{ .path = "/v1/completions", .body = "{\"prompt\":[\"Hi\",\"Yo\",\"Hey\"]}", .n = 3 },
};

/// The usages of every case on a server with `flag` whose engine reports `stats`.
fn served(a: Allocator, flag: bool, stats: api.Stats) ![cases.len][]const Value {
    var engine: Engine = .{ .stats = stats };
    const srv = try server.Server.init(t.allocator, t.io, engine.engine(), ByteText.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = true, .usage_spec = flag }, null);
    defer srv.deinit();
    var out: [cases.len][]const Value = undefined;
    for (cases, &out) |case, *slot| {
        slot.* = try usages(a, try post(srv, a, case.path, case.body));
        try t.expect(slot.len > 0);
    }
    return out;
}

test "usage spec: a drafted reply's usage carries spec in whole, streamed and include_usage replies, summed over choices" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const got = try served(a, true, .{ .rounds = 3, .drafted = 8, .accepted = 5 });
    for (cases, got) |case, each| for (each) |u| {
        const s = u.get("spec") orelse return error.MissingSpec;
        try t.expectEqual(@as(usize, 3), s.object.count());
        try t.expectEqualStrings("drafted", s.object.keys()[0]);
        try t.expectEqualStrings("accepted", s.object.keys()[1]);
        try t.expectEqualStrings("rounds", s.object.keys()[2]);
        try t.expectEqual(8 * case.n, s.get("drafted").?.int64().?);
        try t.expectEqual(5 * case.n, s.get("accepted").?.int64().?);
        try t.expectEqual(3 * case.n, s.get("rounds").?.int64().?);
        try t.expectEqualStrings("completion_tokens_details", u.object.keys()[u.object.count() - 2]); // last
    };
}

test "usage spec: undrafted replies and every reply without the flag keep the usage they had, with no spec" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const off_drafted = try served(a, false, .{ .rounds = 3, .drafted = 8, .accepted = 5 });
    const on_plain = try served(a, true, .{ .rounds = 2 });
    const off_plain = try served(a, false, .{ .rounds = 2 });
    for (off_drafted, on_plain, off_plain) |x, y, z| {
        try t.expectEqual(z.len, x.len);
        try t.expectEqual(z.len, y.len);
        for (x, y, z) |u, v, w| {
            const plain = try json.stringify(a, w, .{});
            try t.expect(w.get("spec") == null);
            try t.expectEqualStrings(plain, try json.stringify(a, u, .{}));
            try t.expectEqualStrings(plain, try json.stringify(a, v, .{}));
        }
    }
}

test "usage spec: counters come from speculative only when it drafted, clamped at zero and summed with saturation" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const parse = struct {
        fn value(al: Allocator, text: []const u8) !Value {
            return (try json.parse(al, text)).ok;
        }
    }.value;
    try t.expect(try usage_spec.of(a, .null) == null);
    try t.expect(try usage_spec.of(a, try parse(a, "{}")) == null);
    try t.expect(try usage_spec.of(a, try parse(a, "{\"rounds\":4,\"drafted\":0,\"accepted\":0}")) == null);
    try t.expect(try usage_spec.of(a, try parse(a, "{\"drafted\":\"3\"}")) == null);
    const one = (try usage_spec.of(a, try parse(a, "{\"rounds\":2,\"drafted\":6,\"accepted\":4,\"acceptance_rate\":0.66}"))).?;
    try t.expectEqualStrings("{\"drafted\": 6, \"accepted\": 4, \"rounds\": 2}", try json.stringify(a, one, .{}));
    const usages_list = [_]Value{ try parse(a, "{\"spec\":{\"drafted\":6,\"accepted\":4,\"rounds\":2}}"), try parse(a, "{}"), try parse(a, "{\"spec\":{\"drafted\":9223372036854775807,\"accepted\":-1,\"rounds\":1}}") };
    const summed = (try usage_spec.sum(a, &usages_list)).?;
    try t.expectEqual(@as(i64, std.math.maxInt(i64)), summed.get("drafted").?.int64().?);
    try t.expectEqual(@as(i64, 3), summed.get("accepted").?.int64().?);
    try t.expectEqual(@as(i64, 3), summed.get("rounds").?.int64().?);
    try t.expect(try usage_spec.sum(a, usages_list[1..2]) == null);
}

test "usage spec: --usage-spec defaults off, is a plain switch and leaves the server config off unless given" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var usage: cli.Usage = .{};
    try t.expect(!(try cli.parse(a, &.{"model"}, &usage)).usage_spec);
    try t.expect((try cli.parse(a, &.{ "model", "--usage-spec" }, &usage)).usage_spec);
    try t.expectError(error.Usage, cli.parse(a, &.{ "model", "--usage-spec=true" }, &usage));
    try t.expectError(error.Usage, cli.parse(a, &.{ "model", "--usage-specs" }, &usage));
    const config: server.Config = .{ .served_name = "m", .model_ids = &.{"m"} };
    try t.expect(!config.usage_spec);
}
