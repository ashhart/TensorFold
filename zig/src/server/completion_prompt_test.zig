//! Token ids in a completion prompt, top-level or nested: ids in the vocabulary are served, other values get a 400.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const model_text = @import("model_text.zig");
const openai = @import("openai.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

/// Bytes as tokens; decode skips ids past 255, as the checkpoint tokenizer skips unknown ids.
const ByteText = struct {
    fn text(t: *@This()) model_text.Text {
        return .{ .ctx = t, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = templateSource } };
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

    fn render(_: *anyopaque, a: Allocator, _: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        return .{ .text = try (a.dupe(u8, "prompt")) };
    }

    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
};

/// Copies the prompt the server submits, then finishes at once.
const Capture = struct {
    prompt: []u32 = &.{},
    failure_message: ?[]const u8 = null,
    max_tokens: u32 = 0,

    fn engine(e: *@This()) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }

    fn info(_: *anyopaque) api.Info {
        return .{};
    }

    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *Capture = @ptrCast(@alignCast(ctx));
        if (e.failure_message) |message| {
            sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .failed, .message = message } });
            return;
        }
        e.max_tokens = request.max_tokens;
        std.testing.allocator.free(e.prompt);
        e.prompt = std.testing.allocator.dupe(u32, request.prompt) catch return error.Busy;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .tokens = &.{ 'o', 'k' } });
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

/// A whole reply's status.
const Reply = struct {
    status: ?u16 = null,
    message: [512]u8 = @splat(0),
    message_len: usize = 0,

    fn out(r: *Reply) openai.Out {
        return .{ .ctx = r, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }

    fn open(_: *anyopaque, _: usize) error{Closed}!void {}

    fn event(_: *anyopaque, _: ?json.Value) error{Closed}!void {}

    fn reply(ctx: *anyopaque, status: u16, value: json.Value) void {
        const r: *Reply = @ptrCast(@alignCast(ctx));
        r.status = status;
        if (value.field("error")) |failure| if (failure.field("message")) |m| if (m.str()) |text| {
            r.message_len = @min(text.len, r.message.len);
            @memcpy(r.message[0..r.message_len], text[0..r.message_len]);
        };
    }
};

/// The status of a completion whose prompt is the JSON ``prompt``; ``backend.prompt`` keeps the ids it submitted.
fn complete(backend: *Capture, prompt: []const u8) !?u16 {
    var text: ByteText = .{};
    const srv = try Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = (try json.parse(a, try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"max_tokens\":2,\"prompt\":{s}}}", .{prompt}))).ok;
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var reply: Reply = .{};
    openai.run(srv, a, reply.out(), .{ .conn = &conn }, false, raw);
    return reply.status;
}

test "a completion prompt's ids up to the vocabulary's last id are served, nested or not" {
    var backend: Capture = .{};
    defer std.testing.allocator.free(backend.prompt);
    for ([_][]const u8{ "[0,104,105,255]", "[[0,104,105,255]]" }) |prompt| {
        try std.testing.expectEqual(@as(?u16, 200), try complete(&backend, prompt));
        try std.testing.expectEqualSlices(u32, &.{ 0, 'h', 'i', 255 }, backend.prompt);
    }
}

test "a completion prompt's ids outside the vocabulary get a 400, nested or not" {
    var backend: Capture = .{};
    defer std.testing.allocator.free(backend.prompt);
    // one past the vocabulary, below zero, 2^32, i64's largest and one past it
    for ([_][]const u8{ "256", "-1", "4294967296", "9223372036854775807", "9223372036854775808" }) |id| {
        var buf: [64]u8 = undefined;
        try std.testing.expectEqual(@as(?u16, 400), try complete(&backend, try std.fmt.bufPrint(&buf, "[{s}]", .{id})));
        try std.testing.expectEqual(@as(?u16, 400), try complete(&backend, try std.fmt.bufPrint(&buf, "[[104,{s}]]", .{id})));
    }
    try std.testing.expectEqual(@as(usize, 0), backend.prompt.len);
}

test "a completion prompt's boolean ids get a 400, nested or not" {
    var backend: Capture = .{};
    defer std.testing.allocator.free(backend.prompt);
    for ([_][]const u8{ "[true]", "[false]", "[[104,true]]", "[[104,false]]" }) |prompt| {
        try std.testing.expectEqual(@as(?u16, 400), try complete(&backend, prompt));
    }
    try std.testing.expectEqual(@as(usize, 0), backend.prompt.len);
}

test "handover-like engine text never changes an ordinary completion failure status" {
    var backend: Capture = .{ .failure_message = "ordinary backend failure" };
    defer std.testing.allocator.free(backend.prompt);
    const normal = try complete(&backend, "[11,12,13]");
    try std.testing.expectEqual(@as(?u16, 500), normal);
    backend.failure_message = "handover_not_loaded_unrelated: backend annotation";
    try std.testing.expectEqual(normal, try complete(&backend, "[11,12,13]"));
}

test "HTTP limits: strict completion caps rendered tokens before engine submission" {
    const name = "TENSORFOLD_HTTP_STRICT_INPUT_LIMITS";
    _ = @import("sys").env.setenv(name, "1", 1);
    defer _ = @import("sys").env.unsetenv(name);
    var backend: Capture = .{};
    defer std.testing.allocator.free(backend.prompt);
    const text = try std.testing.allocator.alloc(u8, 32769);
    defer std.testing.allocator.free(text);
    @memset(text, 'a');
    const prompt = try std.fmt.allocPrint(std.testing.allocator, "\"{s}\"", .{text});
    defer std.testing.allocator.free(prompt);
    try std.testing.expectEqual(@as(?u16, 400), try complete(&backend, prompt));
    try std.testing.expectEqual(@as(usize, 0), backend.prompt.len);
}

fn handoffStatus(backend: *Capture, limits: []const u8) !?u16 {
    var text: ByteText = .{};
    const srv = try Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = (try json.parse(a, try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"prompt\":[11,12,13],\"kv_transfer_params\":{{\"mcdma_handoff\":{{\"id\":\"00112233445566778899aabbccddeeff\"}}}}{s}}}", .{limits}))).ok;
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var reply: Reply = .{};
    openai.run(srv, a, reply.out(), .{ .conn = &conn }, false, raw);
    return reply.status;
}

test "handoff route refuses an explicit effective limit above one" {
    var backend: Capture = .{};
    defer std.testing.allocator.free(backend.prompt);
    for ([_][]const u8{ ",\"max_tokens\":2", ",\"max_completion_tokens\":2" }) |limits| {
        try std.testing.expectEqual(@as(?u16, 400), try handoffStatus(&backend, limits));
        try std.testing.expectEqual(@as(u32, 0), backend.max_tokens);
    }
    for ([_][]const u8{ "", ",\"max_tokens\":1", ",\"max_completion_tokens\":1", ",\"max_tokens\":1,\"max_completion_tokens\":8" }) |limits| {
        try std.testing.expectEqual(@as(?u16, 200), try handoffStatus(&backend, limits));
        try std.testing.expectEqual(@as(u32, 1), backend.max_tokens);
    }
}

/// Calls the real HTTP completion path and LaneHost, with only the family execution supplied by Fake.
fn transportStatus(engine: api.Engine, requested: ?api.LaneHost.Export.Transport) !Reply {
    var text: ByteText = .{};
    const server = try Server.init(std.testing.allocator, std.testing.io, engine, text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer server.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const handoff = if (requested) |transport| try std.fmt.allocPrint(a, ",\"kv_transfer_params\":{{\"{s}_handoff\":{{\"id\":\"00112233445566778899aabbccddeeff\"}}}}", .{@tagName(transport)}) else "";
    const raw = (try json.parse(a, try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"max_tokens\":1,\"prompt\":[11,12,13]{s}}}", .{handoff}))).ok;
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var reply: Reply = .{};
    openai.run(server, a, reply.out(), .{ .conn = &conn }, false, raw);
    return reply;
}

test "tcp revision: HTTP handoff transport reaches real LaneHost admission and only its matching exporter" {
    const lanes = @import("lanes");
    const Export = api.LaneHost.Export;
    const Recorder = struct {
        target: *lanes.fake.Fake,
        calls: u32 = 0,
        transport: ?Export.Transport = null,
        fn bytes(_: *anyopaque, _: u32) u64 {
            return 0;
        }
        fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
            const x: *@This() = @ptrCast(@alignCast(ptr));
            return x.target.save(@ptrCast(@alignCast(owner.?)), at);
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {}
        fn drop(ptr: *anyopaque, saved: *anyopaque) void {
            const x: *@This() = @ptrCast(@alignCast(ptr));
            x.target.drop(saved);
        }
        fn exported(ptr: *anyopaque, h: Export.Handoff, _: []const u32, saved: *anyopaque) void {
            const x: *@This() = @ptrCast(@alignCast(ptr));
            x.calls += 1;
            x.transport = h.transport;
            x.target.drop(saved);
        }
        fn failed(_: *anyopaque, _: Export.Handoff, _: []const u8) void {}
    };
    for ([_]?Export.Transport{ null, .mcdma, .tcp }) |bound| {
        var cfg = try lanes.Config.init(std.testing.allocator, .{ .exact_width = 1 }, 1, 7);
        defer cfg.deinit(std.testing.allocator);
        var target: lanes.fake.Fake = .{ .gpa = std.testing.allocator };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(std.testing.allocator, &cfg, target.backend(), clock.clock());
        defer core.deinit();
        var host = api.LaneHost.init(std.testing.allocator, std.testing.io, &core, .{ .lanes = 1 });
        var record: Recorder = .{ .target = &target };
        if (bound) |transport| host.handoff.exporter = .{
            .ptr = &record,
            .transport = transport,
            .snapshots = .{ .ptr = &record, .vtable = &.{ .bytes = Recorder.bytes, .save = Recorder.save, .restore = Recorder.restore, .drop = Recorder.drop } },
            .exported = Recorder.exported,
            .failed = Recorder.failed,
        };
        try host.start();
        defer host.stop();
        try std.testing.expectEqual(@as(?u16, 200), (try transportStatus(host.engine(), null)).status);
        for ([_]Export.Transport{ .mcdma, .tcp }) |requested| {
            const before = record.calls;
            const reply = try transportStatus(host.engine(), requested);
            if (bound != null and bound.? == requested) {
                try std.testing.expectEqual(@as(?u16, 200), reply.status);
                try std.testing.expectEqual(before + 1, record.calls);
                try std.testing.expectEqual(requested, record.transport.?);
            } else {
                try std.testing.expectEqual(@as(?u16, 400), reply.status);
                const field = if (requested == .tcp) "kv_transfer_params.tcp_handoff" else "kv_transfer_params.mcdma_handoff";
                try std.testing.expect(std.mem.indexOf(u8, reply.message[0..reply.message_len], field) != null);
                try std.testing.expectEqual(before, record.calls);
            }
        }
    }
}
