//! Request bounds, background engine ownership and stable discovery allocations.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const t = std.testing;
const Server = @import("server.zig").Server;
const ByteText = @import("slide_forget_test.zig").ByteText;

const Probe = struct {
    entered: std.Io.Event = .unset,
    release: std.Io.Event = .unset,
    calls: std.atomic.Value(u32) = .init(0),
    fn engine(p: *Probe) api.Engine {
        return .{ .ctx = p, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory, .memory_op = memoryOp } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .folded_memory = true };
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    fn memoryOp(ctx: *anyopaque, _: *const api.MemoryOp) api.MemoryResult {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        _ = p.calls.fetchAdd(1, .seq_cst);
        p.entered.set(t.io);
        p.release.waitUncancelable(t.io);
        return .{ .err = "test complete" };
    }
};

test "background learner holds idle and switch leases through engine work and releases on failure" {
    var h: @import("idle_unload_test.zig").Harness = .{};
    defer h.deinit();
    try h.setup(1);
    const srv = h.srv.?;
    var text: ByteText = .{};
    var probe: Probe = .{};
    srv.engine = probe.engine();
    srv.info = srv.engine.info();
    srv.text = text.text();
    var sw: @import("model_switch.zig").Switch = .{ .re = h.reopen() };
    srv.switch_state = &sw;
    defer srv.switch_state = null;
    srv.inflight.start(t.allocator, t.io, srv);
    defer srv.inflight.shutdown();
    defer probe.release.set(t.io);
    try t.expect(srv.inflight.enabled);
    srv.inflight.maybeEnqueue("Remember that the main bridge opens at noon.", .null);
    try h.waitEvent(&probe.entered);
    try t.expectEqual(@as(u32, 1), srv.generating.load(.seq_cst));
    h.man.?.mutex.lockUncancelable(t.io);
    const active = h.man.?.active;
    h.man.?.mutex.unlock(t.io);
    try t.expectEqual(@as(u32, 1), active);
    h.expire();
    h.sleepMs(80);
    try t.expectEqual(@as(u32, 0), h.closes.load(.acquire));
    sw.state.store(.draining, .release);
    srv.inflight.maybeEnqueue("Remember that the side bridge opens at dusk.", .null);
    probe.release.set(t.io);
    srv.inflight.shutdown();
    try t.expectEqual(@as(u32, 1), probe.calls.load(.seq_cst));
    try t.expectEqual(@as(u32, 0), srv.generating.load(.seq_cst));
    try t.expectEqual(@as(u32, 0), h.man.?.active);
    try t.expectEqual(@as(u32, 0), srv.inflight.pending.load(.acquire));
    try h.waitParked(3000);
}

test "discovery template source is cached for named tool templates" {
    const a = t.allocator;
    var f = try @import("hf_eos_fixture.zig").Fixture.init(a, t.io, null);
    defer f.deinit();
    try f.tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":[{\"name\":\"default\",\"template\":\"default\"},{\"name\":\"tool_use\",\"template\":\"tools\"}]}" });
    var why: []const u8 = "";
    const hf = try @import("hf_text.zig").HfText.load(a, t.io, f.path, null, a, &why);
    defer hf.deinit();
    const first = hf.text().templateSource();
    try t.expectEqualStrings("default tools", first);
    for (0..1000) |_| try t.expectEqual(first.ptr, hf.text().templateSource().ptr);
}

test "audio markers scan collisions in message text, keys, options and template" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: ByteText = .{};
    var content: std.ArrayList(u8) = .empty;
    try content.appendSlice(a, "<audio>");
    for (0..10000) |i| try content.appendSlice(a, try std.fmt.allocPrint(a, "___{d:0>16}___", .{i}));
    const messages = try @import("control_tokens_fixture.zig").messages(a, content.items);
    const options = (try json.parse(a, "{\"___0000000000010000___\":\"___0000000000010001___\"}")).ok;
    const view = try @import("audio_literal.zig").prepare(a, messages, "<audio>", text.text(), .{ .tools = options });
    try t.expectEqualStrings("___0000000000010002___", view.marker.?);
}

test "Kimi result ordering is stable for duplicate ids and preserves unmatched runs" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const values = @import("kimi_values.zig");
    const history = (try json.parse(a, "[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"a\",\"function\":{\"name\":\"first\"}},{\"id\":\"a\",\"name\":\"ignored\"},{\"id\":\"b\",\"name\":\"last\"}]}," ++
        "{\"role\":\"tool\",\"tool_call_id\":\"b\",\"content\":\"B\"},{\"role\":\"tool\",\"id\":\"a\",\"content\":\"A1\"},{\"role\":\"tool\",\"id\":\"a\",\"content\":\"A2\"}]")).ok;
    const ordered = try values.orderResults(a, history.array);
    try t.expectEqualStrings("A1", ordered[1].strField("content").?);
    try t.expectEqualStrings("A2", ordered[2].strField("content").?);
    try t.expectEqualStrings("first", ordered[1].strField("tool").?);
    try history.array[3].object.put(a, "id", .{ .string = "missing" });
    const unchanged = try values.orderResults(a, history.array);
    try t.expectEqualStrings("B", unchanged[1].strField("content").?);
}

test "stop strings have generous bounds without strict mode" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: @import("errors.zig").Cx = .{ .a = a };
    const body = try json.newObject(a);
    const stops = try a.alloc(json.Value, 65);
    @memset(stops, .{ .string = "end" });
    try body.put(a, "stop", .{ .array = stops });
    try t.expectError(error.Refused, @import("fields.zig").stopOptions(&cx, .{ .object = body }));
    const large = try a.alloc(u8, 4097);
    @memset(large, 'x');
    try body.put(a, "stop", .{ .string = large });
    try t.expectError(error.Refused, @import("fields.zig").stopOptions(&cx, .{ .object = body }));
}

test "keyed draining health hides in-flight request counts" {
    var h: @import("idle_unload_test.zig").Harness = .{};
    defer h.deinit();
    try h.setup(60);
    const srv = h.srv.?;
    var why: []const u8 = "";
    var keys = try @import("auth.zig").Store.init(t.allocator, &.{"sk-test"}, "", null, false, &why);
    defer keys.deinit();
    srv.keys = &keys;
    defer srv.keys = null;
    srv.draining.store(true, .seq_cst);
    srv.generating.store(7, .seq_cst);
    const Wire = struct {
        data: std.ArrayList(u8) = .empty,
        fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
            const w: *@This() = @ptrCast(@alignCast(ctx));
            w.data.appendSlice(t.allocator, bytes) catch return error.Closed;
        }
    };
    var wire: Wire = .{};
    defer wire.data.deinit(t.allocator);
    var conn: @import("http_conn.zig").Conn = .{ .fd = -1, .peer = "127.0.0.1", .buf = &.{}, .gpa = t.allocator, .version = "HTTP/1.1", .write_hooks = .{ .ctx = &wire, .write = Wire.write } };
    defer conn.out.deinit(t.allocator);
    try @import("status_routes.zig").health(srv, &conn, t.allocator);
    try t.expect(std.mem.indexOf(u8, wire.data.items, "draining") != null);
    try t.expect(std.mem.indexOf(u8, wire.data.items, "requests_in_progress") == null);
}

test "Kimi result ordering handles a large reversed parallel call run" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const n = 4096;
    const calls = try a.alloc(json.Value, n);
    const messages = try a.alloc(json.Value, n + 1);
    for (calls, 0..) |*call, i| {
        const id = try std.fmt.allocPrint(a, "call-{d}", .{i});
        const spec = try json.newObject(a);
        try spec.put(a, "id", .{ .string = id });
        try spec.put(a, "name", .{ .string = id });
        call.* = .{ .object = spec };
        const result = try json.newObject(a);
        try result.put(a, "role", .{ .string = "tool" });
        try result.put(a, "id", .{ .string = id });
        messages[n - i] = .{ .object = result };
    }
    const assistant = try json.newObject(a);
    try assistant.put(a, "role", .{ .string = "assistant" });
    try assistant.put(a, "tool_calls", .{ .array = calls });
    messages[0] = .{ .object = assistant };
    const ordered = try @import("kimi_values.zig").orderResults(a, messages);
    for (ordered[1..], calls) |result, call| try t.expectEqualStrings(call.strField("id").?, result.strField("id").?);
}
