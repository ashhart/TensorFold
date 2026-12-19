//! Canonical completed-call identity and whole/stream response policy through the production route.
const std = @import("std");
const json = @import("json");
const mod = @import("tool_loop_guard.zig");
const api = @import("engine_api");
const pre = @import("stream_preflight_test.zig");
const Got = @import("logprobs_test.zig").Got;
const t = std.testing;
const a = t.allocator;

fn args(text: []const u8) json.Value {
    return .{ .string = text };
}

test "tool-loop-guard: default off does no parsing allocation hashing or state updates" {
    var storage: [0]u8 = .{};
    var fail: std.heap.FixedBufferAllocator = .init(&storage);
    var guard: mod.Guard = .{};
    for (0..1000) |_| try t.expect(!try guard.observe(fail.allocator(), "tool", args("malformed")));
    try t.expectEqual(@as(u32, 0), guard.consecutive);
    try t.expect(guard.previous == null);
}

test "tool-loop-guard: nested key order, outer whitespace and decoded escapes share identity" {
    var guard: mod.Guard = .{ .threshold = 3 };
    try t.expect(!try guard.observe(a, " read_file ", args("{\"path\":\"a\",\"opts\":{\"b\":[true,null,1],\"a\":2}}")));
    try t.expect(!try guard.observe(a, "read_file", args(" { \"opts\": {\"a\": 2, \"b\": [true, null, 1]}, \"path\": \"\\u0061\" } ")));
    try t.expect(try guard.observe(a, "read_file", args("{\"opts\":{\"a\":2,\"b\":[true,null,1]},\"path\":\"a\"}")));
    try t.expectEqual(@as(u32, 3), guard.consecutive);
    try t.expect(try guard.observe(a, "read_file", args("{\"path\":\"a\",\"opts\":{\"b\":[true,null,1],\"a\":2}}")));
}

test "tool-loop-guard: differing names args types array order and string spaces reset the run" {
    var guard: mod.Guard = .{ .threshold = 2 };
    const examples = [_][]const u8{ "{\"x\":1}", "{\"x\":\"1\"}", "[1,2]", "[2,1]", "\"a b\"", "\"ab\"", "null", "false", "[]", "{}" };
    for (examples) |text| {
        try t.expect(!try guard.observe(a, "tool", args(text)));
        try t.expectEqual(@as(u32, 1), guard.consecutive);
    }
    try t.expect(!try guard.observe(a, "Tool", args("{}")));
    try t.expect(try guard.observe(a, "Tool", args("{}")));
    guard.reset();
    try t.expect(!try guard.observe(a, "Tool", args("{}")));
    try t.expect(!try guard.observe(a, "Tool", args("unfinished{")));
    try t.expectEqual(@as(u32, 0), guard.consecutive);
    try t.expect(!try guard.observe(a, "Tool", args("{}")));
}

test "tool-loop-guard: request history spans tool results and resets at user or prose boundaries" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const call = "{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"t\",\"arguments\":\"{}\"}}]}";
    const result = "{\"role\":\"tool\",\"content\":\"done\"}";
    const text = "[" ++ call ++ "," ++ result ++ "," ++ call ++ "," ++ result ++ "]";
    var guard: mod.Guard = .{ .threshold = 3 };
    try guard.history(a, (try json.parse(arena.allocator(), text)).ok);
    try t.expectEqual(@as(u32, 2), guard.consecutive);
    try t.expect(try guard.observe(a, "t", args("{}")));
    for ([_][]const u8{ "user", "assistant" }) |role| {
        guard.reset();
        const boundary = try std.fmt.allocPrint(arena.allocator(), "[{s},{{\"role\":\"{s}\",\"content\":\"new\"}},{s},{s}]", .{ call, role, call, result });
        try guard.history(a, (try json.parse(arena.allocator(), boundary)).ok);
        try t.expectEqual(@as(u32, 1), guard.consecutive);
    }
}

test "tool-loop-guard: input budgets and all allocation failures release canonicalization scratch" {
    const huge = try a.alloc(u8, mod.max_argument_bytes + 1);
    defer a.free(huge);
    @memset(huge, ' ');
    try t.expect((try mod.identity(a, "t", args(huge))) == null);
    var deep: [mod.max_depth * 2 + 6]u8 = undefined;
    const n = deep.len / 2;
    @memset(deep[0..n], '[');
    @memset(deep[n..], ']');
    try t.expect((try mod.identity(a, "t", args(&deep))) == null);
    const Fail = struct {
        fn run(gpa: std.mem.Allocator) !void {
            _ = try mod.identity(gpa, "t", args("{\"z\":[1,2,3],\"a\":{\"b\":true}}"));
        }
    };
    try t.checkAllAllocationFailures(a, Fail.run, .{});
}

const Probe = struct {
    inner: pre.CallEngine,
    submits: usize = 0,
    prompt_hash: u64 = 0,
    cache_hash: u64 = 0,
    patterns: bool = false,

    fn engine(s: *Probe) api.Engine {
        const table = struct {
            fn info(_: *anyopaque) api.Info {
                return .{ .context_window = 4096 };
            }
            fn submit(ptr: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
                const probe: *Probe = @ptrCast(@alignCast(ptr));
                probe.submits += 1;
                probe.prompt_hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(request.prompt));
                probe.cache_hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(request.cacheKey()));
                probe.patterns = request.draft_patterns != null;
                return probe.inner.engine().submit(id, request, sink);
            }
            fn cancel(_: *anyopaque, _: api.Id) void {}
            fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
                out.* = .{};
            }
            fn memory(_: *anyopaque, _: bool) ?api.Memory {
                return null;
            }
        };
        return .{ .ctx = s, .vtable = &.{ .info = table.info, .submit = table.submit, .cancel = table.cancel, .status = table.status, .memory = table.memory } };
    }
};

const history = "{\"role\":\"user\",\"content\":\"read\"},{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"prior\",\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\\\"a\\\"}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"prior\",\"content\":\"done\"}";
const first = "<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"q\":\"a\"}}\n</tool_call>";
const different = "<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"q\":\"b\"}}\n</tool_call>";

fn send(probe: *Probe, messages: []const u8, controls: []const u8, stream: bool) !Got {
    var text: pre.TestText = .{};
    const Server = @import("server.zig").Server;
    var srv = try Server.init(a, t.io, probe.engine(), text.text(), .{ .served_name = "test-model", .model_ids = &.{"test-model"}, .enable_thinking = false }, null);
    defer srv.deinit();
    return run(srv, messages, controls, stream);
}

fn run(srv: *@import("server.zig").Server, messages: []const u8, controls: []const u8, stream: bool) !Got {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    const body = try std.fmt.allocPrint(alloc, "{{\"model\":\"test-model\",\"messages\":[{s}],\"tools\":[{{\"type\":\"function\",\"function\":{{\"name\":\"lookup\",\"parameters\":{{\"type\":\"object\",\"properties\":{{\"q\":{{\"type\":\"string\"}}}},\"required\":[\"q\"]}}}}}}],\"stream\":{s}{s}}}", .{ messages, if (stream) "true" else "false", controls });
    const parsed = (try json.parse(alloc, body)).ok;
    var conn: @import("http_conn.zig").Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = alloc };
    var got: Got = .{};
    @import("openai.zig").run(srv, alloc, got.out(), .{ .conn = &conn }, true, parsed);
    return got;
}

fn expectReply(got: *const Got, stream: bool, finish: []const u8, call_count: usize, guarded: bool, completed: usize) !void {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var count: usize = 0;
    var found_finish = false;
    var found_guard = false;
    const parts: []const []const u8 = if (stream) got.events.items else &.{got.body};
    for (parts) |part| {
        const payload = (try json.parse(arena.allocator(), part)).ok;
        if (payload.get("choices")) |choices| if (choices == .array and choices.array.len > 0) {
            const choice = choices.array[0];
            if (choice.strField("finish_reason")) |reason| {
                found_finish = true;
                try t.expectEqualStrings(finish, reason);
            }
            const message = choice.get(if (stream) "delta" else "message") orelse .null;
            if (message.get("tool_calls")) |calls| if (calls == .array) {
                for (calls.array) |call| if (!stream or call.get("id") != null) {
                    count += 1;
                };
            };
        };
        if (payload.get("tensorfold")) |runtime| if (runtime.get("tool_loop_guard")) |guard| {
            found_guard = true;
            try t.expectEqualStrings(mod.code, guard.strField("code").?);
        };
        if (payload.get("usage")) |usage| try t.expectEqual(@as(i64, @intCast(completed)), usage.get("completion_tokens").?.int64().?);
    }
    try t.expect(found_finish);
    try t.expectEqual(call_count, count);
    try t.expectEqual(guarded, found_guard);
}

fn batch(alloc: std.mem.Allocator, calls: []json.Value) !json.Value {
    const message = try json.newObject(alloc);
    try message.put(alloc, "role", .{ .string = "assistant" });
    try message.put(alloc, "tool_calls", .{ .array = calls });
    return .{ .object = message };
}

test "tool-loop-guard: trailing call window retains the suffix inside a historical batch" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    const call = (try json.parse(alloc, "{\"function\":{\"name\":\"t\",\"arguments\":\"{}\"}}")).ok;
    const other = (try json.parse(alloc, "{\"function\":{\"name\":\"other\",\"arguments\":\"{}\"}}")).ok;
    const result = (try json.parse(alloc, "{\"role\":\"tool\",\"content\":\"done\"}")).ok;
    const Case = struct { older: usize, newer: usize, different_at: ?usize = null, expected: u32 };
    const cases = [_]Case{
        .{ .older = 80, .newer = 80, .expected = 128 },
        .{ .older = 160, .newer = 0, .expected = 128 },
        .{ .older = 80, .newer = 80, .different_at = 31, .expected = 128 },
        .{ .older = 80, .newer = 80, .different_at = 40, .expected = 119 },
        .{ .older = 80, .newer = 80, .different_at = 79, .expected = 80 },
    };
    for (cases) |case| {
        const older = try alloc.alloc(json.Value, case.older);
        @memset(older, call);
        if (case.different_at) |at| older[at] = other;
        const newer = try alloc.alloc(json.Value, case.newer);
        @memset(newer, call);
        var history_messages = [_]json.Value{ try batch(alloc, older), result, try batch(alloc, newer), result };
        var guard: mod.Guard = .{ .threshold = 100 };
        try guard.history(a, .{ .array = history_messages[0..if (case.newer == 0) 2 else 4] });
        try t.expectEqual(case.expected, guard.consecutive);
        try t.expectEqual(case.expected + 1 >= 100, try guard.call(a, call));
    }
}

test "tool-loop-guard: trailing history still stops at the message budget" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    const parsed = (try json.parse(alloc, "[{\"role\":\"assistant\",\"tool_calls\":[{\"name\":\"t\",\"arguments\":\"{}\"}]},{\"role\":\"tool\",\"content\":\"done\"}]")).ok;
    var history_messages: [mod.max_window * 2 + 1]json.Value = undefined;
    @memset(&history_messages, parsed.array[1]);
    history_messages[0] = parsed.array[0];
    for ([_]usize{ 256, 257 }) |count| {
        var guard: mod.Guard = .{ .threshold = 2 };
        try guard.history(a, .{ .array = history_messages[0..count] });
        try t.expectEqual(@as(u32, if (count == 256) 1 else 0), guard.consecutive);
    }
}

fn templateHistory(stream: bool) !void {
    const Template = struct {
        placeholder: bool = false,
        fn source(_: *anyopaque) []const u8 {
            return "No user query found";
        }
        fn render(ptr: *anyopaque, alloc: std.mem.Allocator, msgs: json.Value, _: @import("model_text.zig").RenderOptions, _: *[]const u8) @import("model_text.zig").Error!@import("model_text.zig").Rendered {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            for (msgs.array) |message| {
                if (std.mem.eql(u8, message.strField("content") orelse "", "(tool results above)")) self.placeholder = true;
            }
            return .{ .text = try json.stringify(alloc, msgs, .{ .ascii = false }) };
        }
    };
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const tokens = try pre.TestText.encode(undefined, arena.allocator(), first, false);
    const userless = history[std.mem.indexOf(u8, history, "},{").? + 2 ..];
    for ([_]usize{ 1, 7, 512 }) |stride| {
        var probe: Probe = .{ .inner = .{ .tokens = tokens, .stride = stride } };
        var template: Template = .{};
        var text: pre.TestText = .{};
        var codec = text.text();
        var vtable = codec.vtable.*;
        vtable.render = Template.render;
        vtable.template_source = Template.source;
        codec.ctx = &template;
        codec.vtable = &vtable;
        const Server = @import("server.zig").Server;
        var srv = try Server.init(a, t.io, probe.engine(), codec, .{ .served_name = "test-model", .model_ids = &.{"test-model"}, .enable_thinking = false }, null);
        defer srv.deinit();
        try t.expect(srv.needs_user_after_tool);
        var plain = try run(srv, userless, "", stream);
        defer plain.deinit();
        try expectReply(&plain, stream, "tool_calls", 1, false, tokens.len);
        try t.expect(template.placeholder);
        const prompt_hash = probe.prompt_hash;
        const cache_hash = probe.cache_hash;
        template.placeholder = false;
        var guarded = try run(srv, userless, ",\"tool_loop_threshold\":2", stream);
        defer guarded.deinit();
        try expectReply(&guarded, stream, "content_filter", 0, true, tokens.len);
        try t.expect(template.placeholder);
        try t.expectEqual(prompt_hash, probe.prompt_hash);
        try t.expectEqual(cache_hash, probe.cache_hash);
        for ([_][]const u8{ "continue", "(tool results above)" }) |query| {
            const resumed = try std.fmt.allocPrint(arena.allocator(), "{s},{{\"role\":\"user\",\"content\":\"{s}\"}}", .{ userless, query });
            var next = try run(srv, resumed, ",\"tool_loop_threshold\":2", stream);
            defer next.deinit();
            try expectReply(&next, stream, "tool_calls", 1, false, tokens.len);
        }
    }
}

test "tool-loop-guard: template placeholders preserve logical history in whole replies" {
    try templateHistory(false);
}

test "tool-loop-guard: template placeholders preserve logical history in streamed replies" {
    try templateHistory(true);
}

test "tool-loop-guard: production whole and streamed stops suppress calls and preserve prompt cache keys and usage" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const tokens = try pre.TestText.encode(undefined, arena.allocator(), first, false);
    for ([_]bool{ false, true }) |stream| for ([_]usize{ 1, 7, 512 }) |stride| {
        var probe: Probe = .{ .inner = .{ .tokens = tokens, .stride = stride } };
        var plain = try send(&probe, history, "", stream);
        defer plain.deinit();
        try expectReply(&plain, stream, "tool_calls", 1, false, tokens.len);
        const prompt_hash = probe.prompt_hash;
        const cache_hash = probe.cache_hash;
        var guarded = try send(&probe, history, ",\"tool_loop_threshold\":2", stream);
        defer guarded.deinit();
        try expectReply(&guarded, stream, "content_filter", 0, true, tokens.len);
        try t.expectEqual(prompt_hash, probe.prompt_hash);
        try t.expectEqual(cache_hash, probe.cache_hash);
        var next = try send(&probe, history, "", stream);
        defer next.deinit();
        try expectReply(&next, stream, "tool_calls", 1, false, tokens.len);
        try t.expectEqual(prompt_hash, probe.prompt_hash);
    };
}

test "tool-loop-guard: same-turn loops stop and differing calls pass with delayed stream replay" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    for ([_]bool{ false, true }) |stream| for ([_]bool{ false, true }) |same| {
        const text = try std.mem.concat(arena.allocator(), u8, &.{ first, "\n", if (same) first else different });
        const tokens = try pre.TestText.encode(undefined, arena.allocator(), text, false);
        var probe: Probe = .{ .inner = .{ .tokens = tokens } };
        var got = try send(&probe, "{\"role\":\"user\",\"content\":\"go\"}", ",\"tool_loop_threshold\":2", stream);
        defer got.deinit();
        try expectReply(&got, stream, if (same) "content_filter" else "tool_calls", if (same) 0 else 2, same, tokens.len);
    };
}

test "tool-loop-guard: invalid controls refuse before submission and draft controls reach the engine" {
    var probe: Probe = .{ .inner = .{} };
    for ([_][]const u8{ ",\"tool_loop_threshold\":1", ",\"tool_loop_threshold\":129", ",\"tool_loop_threshold\":-1", ",\"tool_loop_threshold\":true", ",\"tool_boilerplate_draft\":1" }) |control| {
        var got = try send(&probe, history, control, false);
        defer got.deinit();
        try t.expectEqual(@as(u16, 400), got.status);
    }
    try t.expectEqual(@as(usize, 0), probe.submits);
    for ([_][]const u8{ ",\"tool_boilerplate_draft\":true", ",\"tool_boilerplate_draft\":false", ",\"tool_boilerplate_draft\":true,\"draft\":false" }, 0..) |control, i| {
        var got = try send(&probe, history, control, false);
        defer got.deinit();
        try t.expectEqual(@as(u16, 200), got.status);
        try t.expectEqual(i == 0, probe.patterns);
    }
}

test "tool-loop-guard: real lane snapshots still resume after guarded whole and streamed replies" {
    const lanes = @import("lanes");
    const pc = api.prompt_cache;
    const seed = [_]u32{ 'p', 'r', 'o', 'm', 'p', 't' };
    const Snapshots = struct {
        target: *lanes.fake.Fake,
        seed: []const u32,
        fn bytes(_: *anyopaque, at: u32) u64 {
            return 64 + @as(u64, at) * 4;
        }
        fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !pc.Saved {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            if (owner) |stream| return s.target.save(@ptrCast(@alignCast(stream)), at);
            const saved = try a.create(std.ArrayList(u32));
            errdefer a.destroy(saved);
            saved.* = .empty;
            try saved.appendSlice(a, s.seed[0..at]);
            return saved;
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {
            return error.BackendRestores;
        }
        fn drop(ptr: *anyopaque, saved: pc.Saved) void {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            s.target.drop(saved);
        }
    };
    var pattern: [first.len]u32 = undefined;
    for (first, &pattern) |byte, *id| id.* = byte;
    var config = try lanes.Config.init(a, .{ .exact_width = 16, .lone_copies = true }, 16, 15);
    defer config.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a, .probe_prompt = seed.len, .cycle_after = 0, .pattern = &pattern };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &config, target.backend(), clock.clock());
    defer core.deinit();
    var snapshots: Snapshots = .{ .target = &target, .seed = &seed };
    var store = pc.Store.init(a, .{ .ptr = &snapshots, .vtable = &.{ .bytes = Snapshots.bytes, .save = Snapshots.save, .restore = Snapshots.restore, .drop = Snapshots.drop } }, .{ .min_prompt = 0 }, 65536);
    defer store.deinit();
    try t.expect(store.keepBorn(&seed, 4, 6, null, &.{}, &.{}));
    var host = api.LaneHost.init(a, t.io, &core, .{ .lanes = 1 });
    host.cache = &store;
    try host.start();
    defer host.stop();
    var text: pre.TestText = .{};
    const Server = @import("server.zig").Server;
    var srv = try Server.init(a, t.io, host.engine(), text.text(), .{ .served_name = "test-model", .model_ids = &.{"test-model"}, .enable_thinking = false }, null);
    defer srv.deinit();
    for ([_]bool{ false, true }) |stream| {
        const controls = try std.fmt.allocPrint(a, ",\"max_tokens\":{d},\"tool_loop_threshold\":2,\"tool_boilerplate_draft\":true", .{first.len});
        defer a.free(controls);
        var guarded = try run(srv, history, controls, stream);
        defer guarded.deinit();
        try expectReply(&guarded, stream, "content_filter", 0, true, first.len);
        var next = try run(srv, history, controls, false);
        defer next.deinit();
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const reply = (try json.parse(arena.allocator(), next.body)).ok;
        try t.expect(reply.get("usage").?.get("prompt_tokens_details").?.get("cached_tokens").?.int64().? >= 4);
        try t.expectEqualSlices(u32, &.{ 'p', 'r', 'o', 'm', 'p', 't' }, &seed);
    }
}

const IncrementalGot = struct {
    inner: Got = .{},
    stream_events: usize = 0,
    spy_events: bool = false,

    fn out(g: *IncrementalGot) @import("openai.zig").Out {
        return .{
            .ctx = g,
            .vt = if (g.spy_events)
                &.{ .incremental = true, .stream_event = onStreamEvent, .open = open, .event = onEvent, .reply = onReply }
            else
                &.{ .incremental = true, .open = open, .event = onEvent, .reply = onReply },
        };
    }

    fn deinit(g: *IncrementalGot) void {
        g.inner.deinit();
    }

    fn open(_: *anyopaque, _: usize) error{Closed}!void {}

    fn onStreamEvent(ctx: *anyopaque, _: @import("core").stream_tool.StreamEvent, _: []const u8) error{Closed}!void {
        const g: *IncrementalGot = @ptrCast(@alignCast(ctx));
        g.stream_events += 1;
    }

    fn onEvent(ctx: *anyopaque, payload: ?json.Value) error{Closed}!void {
        const g: *IncrementalGot = @ptrCast(@alignCast(ctx));
        const base = g.inner.out();
        return base.vt.event(base.ctx, payload);
    }

    fn onReply(ctx: *anyopaque, status: u16, payload: json.Value) void {
        const g: *IncrementalGot = @ptrCast(@alignCast(ctx));
        const base = g.inner.out();
        base.vt.reply(base.ctx, status, payload);
    }
};

fn runIncremental(srv: *@import("server.zig").Server, messages: []const u8, controls: []const u8, spy_events: bool) !IncrementalGot {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    const body = try std.fmt.allocPrint(alloc, "{{\"model\":\"test-model\",\"messages\":[{s}],\"tools\":[{{\"type\":\"function\",\"function\":{{\"name\":\"lookup\",\"parameters\":{{\"type\":\"object\",\"properties\":{{\"q\":{{\"type\":\"string\"}}}},\"required\":[\"q\"]}}}}}}],\"stream\":true{s}}}", .{ messages, controls });
    const parsed = (try json.parse(alloc, body)).ok;
    var conn: @import("http_conn.zig").Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = alloc };
    var got: IncrementalGot = .{ .spy_events = spy_events };
    @import("openai.zig").run(srv, alloc, got.out(), .{ .conn = &conn }, true, parsed);
    return got;
}

fn countToolCallChunks(got: *const Got) !usize {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var chunks: usize = 0;
    for (got.events.items) |part| {
        const payload = (try json.parse(arena.allocator(), part)).ok;
        if (payload.get("choices")) |choices| if (choices == .array and choices.array.len > 0) {
            const delta = choices.array[0].get("delta") orelse .null;
            if (delta.get("tool_calls")) |calls| if (calls == .array and calls.array.len > 0) {
                chunks += 1;
            };
        };
    }
    return chunks;
}

fn incrementalTemplate(_: *anyopaque) []const u8 {
    return "<tool_call>{\"name\":\"lookup\",\"arguments\":{}}</tool_call>";
}

fn ignoreBridgeDelta(_: *anyopaque, _: json.Value) error{Closed}!void {}
fn ignoreBridgeEvent(_: *anyopaque, _: @import("core").stream_tool.StreamEvent) error{Closed}!void {}

test "tool-loop-guard: incremental stream output routes opted-in guard without leaking fragments" {
    const scan = @import("stream_scan_text.zig");
    const bridge = @import("stream_tool_bridge.zig");
    const Server = @import("server.zig").Server;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    const tokens = try pre.TestText.encode(undefined, alloc, first, false);
    var text: scan.Text = .{};
    var model = text.text();
    model.exact_token_bytes = true;
    var vt = model.vtable.*;
    vt.template_source = incrementalTemplate;
    model.vtable = &vt;
    const BridgeStub = struct {
        const Srv = struct { text: @import("model_text.zig").Text, markers: @import("reply_text.zig").Markers = @import("reply_text.zig").think_markers };
        const Stops = struct { strings: []const []const u8 = &.{} };
        sink: ?@import("chat.zig").Sink,
        tools: []const json.Value,
        single: bool = false,
        loop_guard: bool = false,
        lp: ?u8 = null,
        recipient: ?u8 = null,
        srv: *const Srv,
        stops: Stops = .{},
    };
    const tools = (try json.parse(alloc, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
    var ctx: u8 = 0;
    const srv_stub: BridgeStub.Srv = .{ .text = model };
    const sink_stub: @import("chat.zig").Sink = .{ .ctx = &ctx, .call = ignoreBridgeDelta, .stream_event = ignoreBridgeEvent };
    try t.expect(bridge.eligible(&BridgeStub{ .sink = sink_stub, .tools = tools, .loop_guard = false, .srv = &srv_stub }));
    try t.expect(!bridge.eligible(&BridgeStub{ .sink = sink_stub, .tools = tools, .loop_guard = true, .srv = &srv_stub }));
    for ([_]usize{ 1, 7 }) |stride| {
        var probe: Probe = .{ .inner = .{ .tokens = tokens, .stride = stride } };
        var srv = try Server.init(a, t.io, probe.engine(), model, .{ .served_name = "test-model", .model_ids = &.{"test-model"}, .enable_thinking = false }, null);
        defer srv.deinit();
        for ([_][]const u8{ "", ",\"tool_loop_threshold\":0" }) |off_control| {
            var plain = try runIncremental(srv, history, off_control, false);
            defer plain.deinit();
            try expectReply(&plain.inner, true, "tool_calls", 1, false, tokens.len);
            try t.expect((try countToolCallChunks(&plain.inner)) > 1);
            var spied = try runIncremental(srv, history, off_control, true);
            defer spied.deinit();
            try t.expect(spied.stream_events > 0);
        }
        const prompt_hash = probe.prompt_hash;
        const cache_hash = probe.cache_hash;
        for ([_]bool{ false, true }) |spy| {
            var guarded = try runIncremental(srv, history, ",\"tool_loop_threshold\":2", spy);
            defer guarded.deinit();
            try expectReply(&guarded.inner, true, "content_filter", 0, true, tokens.len);
            try t.expectEqual(@as(usize, 0), guarded.stream_events);
            try t.expectEqual(@as(usize, 0), try countToolCallChunks(&guarded.inner));
            try t.expectEqual(prompt_hash, probe.prompt_hash);
            try t.expectEqual(cache_hash, probe.cache_hash);
        }
    }
    const diff_tokens = try pre.TestText.encode(undefined, alloc, different, false);
    var diff_probe: Probe = .{ .inner = .{ .tokens = diff_tokens, .stride = 1 } };
    var diff_srv = try Server.init(a, t.io, diff_probe.engine(), model, .{ .served_name = "test-model", .model_ids = &.{"test-model"}, .enable_thinking = false }, null);
    defer diff_srv.deinit();
    var allowed = try runIncremental(diff_srv, history, ",\"tool_loop_threshold\":2", true);
    defer allowed.deinit();
    try expectReply(&allowed.inner, true, "tool_calls", 1, false, diff_tokens.len);
    try t.expectEqual(@as(usize, 0), allowed.stream_events);
    const same_turn = try std.mem.concat(alloc, u8, &.{ first, "\n", first });
    const same_tokens = try pre.TestText.encode(undefined, alloc, same_turn, false);
    var same_probe: Probe = .{ .inner = .{ .tokens = same_tokens, .stride = 1 } };
    var same_srv = try Server.init(a, t.io, same_probe.engine(), model, .{ .served_name = "test-model", .model_ids = &.{"test-model"}, .enable_thinking = false }, null);
    defer same_srv.deinit();
    var stopped = try runIncremental(same_srv, "{\"role\":\"user\",\"content\":\"go\"}", ",\"tool_loop_threshold\":2", false);
    defer stopped.deinit();
    try expectReply(&stopped.inner, true, "content_filter", 0, true, same_tokens.len);
    try t.expectEqual(@as(usize, 0), try countToolCallChunks(&stopped.inner));
}
