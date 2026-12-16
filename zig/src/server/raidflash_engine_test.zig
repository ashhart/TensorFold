//! Occupancy packer in-engine: raidflash.run → chat.generate → engine.submit.
//! No TCP, no sister HTTP. Fake engine, 8 seats, no GPU.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const server = @import("server.zig");
const raidflash = @import("raidflash.zig");
const ByteText = @import("embedding_protocol_test.zig").ByteText;
const model_text = @import("model_text.zig");
const Cx = @import("errors.zig").Cx;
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
    calls: std.atomic.Value(u32) = .init(0),
    fn engine(e: *Engine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn cast(ptr: *anyopaque) *Engine {
        return @ptrCast(@alignCast(ptr));
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096, .lanes = 8, .name = "raidflash-cpu" };
    }
    fn submit(ptr: *anyopaque, id: api.Id, req: *const api.Request, sink: api.Sink) api.SubmitError!void {
        _ = cast(ptr).calls.fetchAdd(1, .monotonic);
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

fn parse(a: Allocator, bytes: []const u8) !json.Value {
    return switch (try json.parse(a, bytes)) {
        .ok => |v| v,
        .err => error.InvalidJson,
    };
}

fn padDoc(a: Allocator, head: []const u8) ![]const u8 {
    var pad: [800]u8 = undefined;
    @memset(&pad, 'x');
    return std.fmt.allocPrint(a, "{s} {s}", .{ head, pad });
}

fn complete(srv: *server.Server, a: Allocator, body: []const u8) !json.Value {
    var cx: Cx = .{ .a = a };
    return raidflash.run(srv, a, try parse(a, body), .{}, &cx);
}

test "RAIDFLASH engine: document required, hola k=1, N files RAID, judge debug/cot" {
    var engine: Engine = .{};
    const srv = try server.Server.init(t.allocator, t.io, engine.engine(), Text.model(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
        .keep_warm_s = 0,
    }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var cx: Cx = .{ .a = a };
    try t.expectError(error.Refused, raidflash.run(srv, a, try parse(a, "{}"), .{}, &cx));
    try t.expectEqualStrings("raidflash: document required", cx.message);

    const chat = try complete(srv, a, "{\"document\":\"hola\"}");
    const chat_rf = chat.get("raidflash") orelse return error.NoRaidflashBlock;
    try t.expectEqualStrings("vanilla", chat_rf.strField("mode") orelse "");
    try t.expectEqualStrings("chat_short", chat_rf.strField("why") orelse "");
    try t.expectEqual(@as(i64, 1), chat_rf.get("k").?.int64().?);
    try t.expectEqual(@as(u32, 1), engine.calls.load(.monotonic));

    engine.calls.store(0, .monotonic);
    const blob_doc = try padDoc(a, "ENCARGO blob largo sin secciones");
    const blob_body = try std.fmt.allocPrint(a, "{{\"document\":\"{s}\",\"stripe_tokens\":256}}", .{blob_doc});
    const horizon = try complete(srv, a, blob_body);
    const hz = horizon.get("raidflash") orelse return error.NoRaidflashBlock;
    try t.expectEqualStrings("raid", hz.strField("mode") orelse "");
    try t.expectEqualStrings("raid_horizon", hz.strField("why") orelse "");
    try t.expectEqual(@as(i64, 6), hz.get("k").?.int64().?);
    try t.expectEqual(@as(i64, 6), hz.get("n_sections").?.int64().?);
    try t.expect(engine.calls.load(.monotonic) >= 7);

    engine.calls.store(0, .monotonic);
    const files_doc = try padDoc(a, "ENCARGO informe solar compartido");
    const files_body = try std.fmt.allocPrint(a, "{{\"document\":\"{s}\",\"sections\":[\"Sol\",\"Viento\",\"Agua\"],\"stripe_tokens\":200,\"thinking\":false}}", .{files_doc});
    const raid = try complete(srv, a, files_body);
    const rf = raid.get("raidflash") orelse return error.NoRaidflashBlock;
    try t.expectEqualStrings("raid", rf.strField("mode") orelse "");
    try t.expectEqualStrings("raid_files", rf.strField("why") orelse "");
    try t.expectEqual(@as(i64, 3), rf.get("k").?.int64().?);
    try t.expect(engine.calls.load(.monotonic) >= 4);
    try t.expect(!rf.get("judged").?.truthy());

    engine.calls.store(0, .monotonic);
    const tools_doc = try padDoc(a, "ENCARGO lab tools independientes para el agente");
    const tools_body = try std.fmt.allocPrint(a, "{{\"document\":\"{s}\",\"kind\":\"tools\",\"causal\":false,\"sections\":[\"grep\",\"read_file\",\"glob\"],\"stripe_tokens\":48}}", .{tools_doc});
    const tools = try complete(srv, a, tools_body);
    const tools_rf = tools.get("raidflash") orelse return error.NoRaidflashBlock;
    try t.expectEqualStrings("raid_tools", tools_rf.strField("why") orelse "");
    try t.expectEqual(@as(i64, 3), tools_rf.get("k").?.int64().?);
    try t.expect(engine.calls.load(.monotonic) >= 4);

    const causal_body = try std.fmt.allocPrint(a, "{{\"document\":\"{s}\",\"kind\":\"tools\",\"causal\":true,\"sections\":[\"grep\",\"read_file\"],\"stripe_tokens\":48}}", .{tools_doc});
    const causal = try complete(srv, a, causal_body);
    const causal_rf = causal.get("raidflash") orelse return error.NoRaidflashBlock;
    try t.expectEqualStrings("tools_causal", causal_rf.strField("why") orelse "");
    try t.expectEqual(@as(i64, 1), causal_rf.get("k").?.int64().?);

    engine.calls.store(0, .monotonic);
    const debug_doc = try padDoc(a, "ENCARGO debug SnapshotOutOfStep en TFKV adopt del decode");
    const debug_body = try std.fmt.allocPrint(a, "{{\"document\":\"{s}\",\"kind\":\"debug\",\"causal\":false,\"sections\":[\"kv\",\"nccl\",\"uma\",\"dflash\"],\"stripe_tokens\":48}}", .{debug_doc});
    const debug = try complete(srv, a, debug_body);
    const debug_rf = debug.get("raidflash") orelse return error.NoRaidflashBlock;
    try t.expectEqualStrings("raid_debug", debug_rf.strField("why") orelse "");
    try t.expect(debug_rf.get("judged").?.truthy());
    try t.expect(engine.calls.load(.monotonic) >= 6);

    engine.calls.store(0, .monotonic);
    const cot_doc = try padDoc(a, "ENCARGO cot vote elige el mejor argumento del lab GB10");
    const cot_body = try std.fmt.allocPrint(a, "{{\"document\":\"{s}\",\"kind\":\"cot\",\"vote\":true,\"k\":4,\"stripe_tokens\":48}}", .{cot_doc});
    const cot = try complete(srv, a, cot_body);
    const cot_rf = cot.get("raidflash") orelse return error.NoRaidflashBlock;
    try t.expectEqualStrings("raid_cot_vote", cot_rf.strField("why") orelse "");
    try t.expect(cot_rf.get("judged").?.truthy());
    try t.expect(engine.calls.load(.monotonic) >= 6);
}

test "RAIDFLASH switcher: seats repartidos por usuarios activos; saturado -> cola (k=1 vanilla)" {
    var engine: Engine = .{};
    const srv = try server.Server.init(t.allocator, t.io, engine.engine(), Text.model(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
        .keep_warm_s = 0,
    }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const blob_doc = try padDoc(a, "ENCARGO blob largo sin secciones");
    const blob_body = try std.fmt.allocPrint(a, "{{\"document\":\"{s}\",\"stripe_tokens\":256}}", .{blob_doc});

    // solo: 1 usuario, k = k_codo (6) de los 8 seats
    const solo = try complete(srv, a, blob_body);
    const rf1 = solo.get("raidflash") orelse return error.NoRaidflashBlock;
    try t.expectEqual(@as(i64, 1), rf1.get("n_users").?.int64().?);
    try t.expectEqual(@as(i64, 0), rf1.get("user_index").?.int64().?);
    try t.expectEqual(@as(i64, 6), rf1.get("k").?.int64().?);

    // otro usuario activo en el switcher: 2 usuarios comparten 8 seats -> 4 cada uno
    var held: [8]raidflash.Users.Seat = undefined;
    held[0] = raidflash.users.join(t.io);
    defer raidflash.users.leave(t.io, held[0]);
    const half = try complete(srv, a, blob_body);
    const rf2 = half.get("raidflash") orelse return error.NoRaidflashBlock;
    try t.expectEqual(@as(i64, 2), rf2.get("n_users").?.int64().?);
    try t.expectEqual(@as(i64, 1), rf2.get("user_index").?.int64().?);
    try t.expectEqual(@as(i64, 4), rf2.get("k").?.int64().?);

    // 7 usuarios mas (8 en total): 1 seat cada uno -> sin stripe, vanilla (cola del engine)
    var n: usize = 1;
    while (n < 7) : (n += 1) held[n] = raidflash.users.join(t.io);
    defer for (held[1..7]) |s| raidflash.users.leave(t.io, s);
    const full = try complete(srv, a, blob_body);
    const rf8 = full.get("raidflash") orelse return error.NoRaidflashBlock;
    try t.expectEqual(@as(i64, 8), rf8.get("n_users").?.int64().?);
    try t.expectEqual(@as(i64, 7), rf8.get("user_index").?.int64().?);
    try t.expectEqual(@as(i64, 1), rf8.get("k").?.int64().?);
    try t.expectEqualStrings("vanilla", rf8.strField("mode") orelse "");
    try t.expectEqualStrings("no_seats", rf8.strField("why") orelse "");

    // 9no usuario con 8 seats ocupados: sin share (0) -> cola como prefill (k=1 vanilla)
    held[7] = raidflash.users.join(t.io);
    defer raidflash.users.leave(t.io, held[7]);
    const over = try complete(srv, a, blob_body);
    const rf9 = over.get("raidflash") orelse return error.NoRaidflashBlock;
    try t.expectEqual(@as(i64, 9), rf9.get("n_users").?.int64().?);
    try t.expectEqual(@as(i64, 8), rf9.get("user_index").?.int64().?);
    try t.expectEqual(@as(i64, 1), rf9.get("k").?.int64().?);
    try t.expectEqualStrings("vanilla", rf9.strField("mode") orelse "");
    try t.expectEqualStrings("no_seats", rf9.strField("why") orelse "");
}
