//! HTTP envelope only: POST /v1/raidflash/complete + GET /health.raidflash; occupancy cases: raidflash_engine_test.zig.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const server = @import("server.zig");
const listener = @import("listener.zig");
const posix = @import("sys").posix;
const ByteText = @import("embedding_protocol_test.zig").ByteText;
const model_text = @import("model_text.zig");
const t = std.testing;
const Allocator = std.mem.Allocator;

const Text = struct {
    const table = blk: {
        var base = ByteText.model().vtable.*;
        base.render = render;
        base.decode = decode;
        break :blk base;
    };
    fn model() model_text.Text {
        return .{ .ctx = undefined, .vtable = &table };
    }
    fn render(_: *anyopaque, a: Allocator, _: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        return .{ .text = try a.dupe(u8, "prompt") };
    }
    fn decode(_: *anyopaque, a: Allocator, ids: []const u32) ![]u8 {
        const bytes = try a.alloc(u8, ids.len);
        for (bytes, ids) |*out, id| out.* = @intCast(id);
        return bytes;
    }
};

const Engine = struct {
    fn engine(e: *Engine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096, .lanes = 8, .name = "raidflash-cpu" };
    }
    fn submit(_: *anyopaque, id: api.Id, req: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const n: u32 = @max(@as(u32, 1), @min(req.max_tokens, 4));
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        var i: u32 = 0;
        while (i < n) : (i += 1) sink.event(sink.ctx, id, &.{ .tokens = &.{'x'} });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const Harness = struct {
    srv: *server.Server = undefined,
    listener: listener.Listener = undefined,
    accept: std.Thread = undefined,
    stop: std.atomic.Value(bool) = .init(false),

    fn start(h: *Harness, engine: *Engine) !void {
        h.srv = try server.Server.init(t.allocator, t.io, engine.engine(), Text.model(), .{
            .served_name = "m",
            .model_ids = &.{"m"},
            .enable_thinking = false,
            .use_drafts = false,
            .keep_warm_s = 0,
        }, null);
        errdefer h.srv.deinit();
        h.listener = try listener.Listener.open(.{ .ip4 = .loopback(0) });
        errdefer h.listener.close();
        h.accept = try std.Thread.spawn(.{}, server.Server.serve, .{ h.srv, h.listener, &h.stop });
    }
    fn deinit(h: *Harness) void {
        h.stop.store(true, .release);
        h.accept.join();
        var waited: usize = 0;
        while (h.srv.open_connections.load(.acquire) > 0) : (waited += 1) {
            if (waited == 5000) @panic("raidflash HTTP fixture did not quiesce");
            std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
        }
        h.listener.close();
        h.srv.deinit();
    }
    fn request(h: *Harness, a: Allocator, path: []const u8, body: []const u8) ![]const u8 {
        return h.send(a, "POST", path, body);
    }
    fn get(h: *Harness, a: Allocator, path: []const u8) ![]const u8 {
        return h.send(a, "GET", path, "");
    }
    fn send(h: *Harness, a: Allocator, method: []const u8, path: []const u8, body: []const u8) ![]const u8 {
        const raw = if (body.len == 0)
            try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", .{ method, path })
        else
            try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ method, path, body.len, body });
        const address: std.Io.net.IpAddress = .{ .ip4 = .loopback(h.listener.port()) };
        var storage: std.Io.Threaded.PosixAddress = undefined;
        const len = std.Io.Threaded.addressToPosix(&address, &storage);
        const rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (posix.errno(rc) != .SUCCESS) return error.Socket;
        const fd: posix.socket_t = @intCast(rc);
        defer _ = posix.system.close(fd);
        if (posix.errno(posix.system.connect(fd, &storage.any, len)) != .SUCCESS) return error.Connect;
        var sent: usize = 0;
        while (sent < raw.len) {
            const n = posix.system.write(fd, raw[sent..].ptr, raw.len - sent);
            if (posix.errno(n) != .SUCCESS or n == 0) return error.Write;
            sent += @intCast(n);
        }
        var out: std.ArrayList(u8) = .empty;
        var buffer: [8192]u8 = undefined;
        while (true) {
            var fds = [_]posix.pollfd{.{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }};
            if (try posix.poll(&fds, 8000) == 0) return error.Timeout;
            const n = posix.system.read(fd, &buffer, buffer.len);
            if (posix.errno(n) != .SUCCESS) return error.Read;
            if (n == 0) return out.items;
            try out.appendSlice(a, buffer[0..@intCast(n)]);
        }
    }
};

fn expectStatus(reply: []const u8, code: u16) !void {
    var prefix: [32]u8 = undefined;
    const expected = try std.fmt.bufPrint(&prefix, "HTTP/1.1 {d} ", .{code});
    if (!std.mem.startsWith(u8, reply, expected)) {
        std.debug.print("expected {d}, got: {s}\n", .{ code, reply[0..@min(reply.len, 400)] });
        return error.UnexpectedStatus;
    }
}

fn jsonBody(a: Allocator, reply: []const u8) !json.Value {
    const split = std.mem.indexOf(u8, reply, "\r\n\r\n") orelse return error.NoBody;
    return switch (try json.parse(a, reply[split + 4 ..])) {
        .ok => |v| v,
        .err => error.InvalidJson,
    };
}

test "RAIDFLASH HTTP: envelope only — 400, health, one POST" {
    var engine: Engine = .{};
    var h: Harness = .{};
    try h.start(&engine);
    defer h.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const missing = try h.request(a, "/v1/raidflash/complete", "{}");
    try expectStatus(missing, 400);

    const health = try h.get(a, "/health.raidflash");
    try expectStatus(health, 200);

    const chat = try h.request(a, "/v1/raidflash/complete", "{\"document\":\"hola\"}");
    try expectStatus(chat, 200);
    const chat_j = try jsonBody(a, chat);
    const chat_rf = chat_j.get("raidflash") orelse return error.NoRaidflashBlock;
    try t.expectEqualStrings("vanilla", chat_rf.strField("mode") orelse "");
    try t.expectEqual(@as(i64, 1), chat_rf.get("k").?.int64().?);
    try t.expect(!(chat_rf.get("skip_seed") orelse json.Value{ .bool = true }).truthy());
    try t.expect(!(chat_rf.get("nixl") orelse json.Value{ .bool = true }).truthy());

    const suffix = try h.request(a, "/raidflash/complete", "{\"document\":\"hola\"}");
    try expectStatus(suffix, 200);

    const health_j = try jsonBody(a, health);
    try t.expect(health_j.get("raidflash").?.truthy());
    try t.expectEqualStrings("lanes-occupancy-1.4.2", health_j.strField("protocol") orelse "");
    try t.expectEqual(@as(i64, 8), health_j.get("parallel").?.int64().?);
    try t.expectEqual(@as(i64, api.occupancy.k_codo_packer), health_j.get("k_codo").?.int64().?);

    const nixl_body =
        \\{"document":"ENCARGO solar GB10 TensorFold pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad","k":2,"sections":["parte-1","parte-2"],"stripe_tokens":256,"skip_seed":true,"nixl":true}
    ;
    const nixl = try h.request(a, "/v1/raidflash/complete", nixl_body);
    try expectStatus(nixl, 400);
    const nixl_j = try jsonBody(a, nixl);
    const nixl_err = nixl_j.get("error") orelse return error.NoErrorBlock;
    try t.expect(std.mem.indexOf(u8, nixl_err.strField("message") orelse "", "nixl") != null);
}

test "RAIDFLASH HTTP: inject route — 400 sin job_id/tokens, 404 job inexistente" {
    var engine: Engine = .{};
    var h: Harness = .{};
    try h.start(&engine);
    defer h.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const no_job = try h.request(a, "/v1/raidflash/inject", "{\"lane\":1,\"tokens\":[1,2]}");
    try expectStatus(no_job, 400);
    const no_job_j = try jsonBody(a, no_job);
    const no_job_err = no_job_j.get("error") orelse return error.NoErrorBlock;
    try t.expect(std.mem.indexOf(u8, no_job_err.strField("message") orelse "", "job_id") != null);

    const no_tokens = try h.request(a, "/v1/raidflash/inject", "{\"job_id\":42,\"lane\":1}");
    try expectStatus(no_tokens, 400);

    const ghost = try h.request(a, "/v1/raidflash/inject", "{\"job_id\":42,\"lane\":1,\"tokens\":[1,2]}");
    try expectStatus(ghost, 404);
}

test "RAIDFLASH HTTP: reason route — vote k=2 devuelve threads y sintesis" {
    var engine: Engine = .{};
    var h: Harness = .{};
    try h.start(&engine);
    defer h.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const no_problem = try h.request(a, "/v1/raidflash/reason", "{}");
    try expectStatus(no_problem, 400);

    const reply = try h.request(a, "/v1/raidflash/reason", "{\"problem\":\"hola\",\"raidflash_r\":{\"k\":2,\"mode\":\"vote\"}}");
    try expectStatus(reply, 200);
    const j = try jsonBody(a, reply);
    const rr = j.get("raidflash_r") orelse return error.NoRaidflashRBlock;
    try t.expectEqualStrings("vote", rr.strField("mode") orelse "");
    try t.expectEqual(@as(i64, 2), rr.get("minds").?.int64().?);
    const threads = rr.get("threads") orelse return error.NoThreads;
    try t.expectEqual(@as(usize, 2), threads.array.len);
    const ch = j.get("choices").?.array[0];
    try t.expect(ch.get("message").?.strField("content").?.len > 0);
}
