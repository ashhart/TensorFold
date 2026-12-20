//! GLM's opted-in warm pass keeps only the next turn's own cuts: main's starts 256 apart, chunked alike below each.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const fixture = @import("control_tokens_fixture.zig");
const HfText = @import("hf_text.zig").HfText;
const Server = @import("server.zig").Server;
const chat = @import("chat.zig");
const openai = @import("openai.zig");
const warm = @import("warm.zig");
const t = std.testing;

const Capture = struct {
    a: std.mem.Allocator,
    prompt: []const u32 = &.{},
    chunks: []const u32 = &.{},
    fn engine(c: *@This()) api.Engine {
        return .{ .ctx = c, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info { // GLM opted in: its 2,048-row grid, request_min_chunk 256, warm turns
        return .{ .context_window = 65536, .prefill_step = 2048, .prefill_min_chunk = 256, .prompt_cache = true, .warm_turns = true };
    }
    fn submit(ctx: *anyopaque, id: api.Id, r: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const c: *@This() = @ptrCast(@alignCast(ctx));
        c.prompt = c.a.dupe(u32, r.prompt) catch return error.Busy;
        c.chunks = c.a.dupe(u32, r.chunks) catch return error.Busy;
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

const Never = struct {
    pub fn check(_: @This()) bool {
        return false;
    }
};

fn message(a: std.mem.Allocator, role: []const u8, content: []const u8) !json.Value {
    const out = try json.newObject(a);
    try out.put(a, "role", .{ .string = role });
    try out.put(a, "content", .{ .string = content });
    return .{ .object = out };
}

test "turn starts: GLM's warm pass cuts where the next turn cuts, so a resumed turn chunks as a cold one" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var files = try fixture.Fixture.init(a, 0);
    defer files.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, files.path, null, a, &problem);
    defer hf.deinit();
    var c: Capture = .{ .a = a };
    const srv = try Server.init(a, t.io, c.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false }, null);
    defer srv.deinit();
    var messages: std.ArrayList(json.Value) = .empty;
    try messages.append(a, try message(a, "user", "Read this and answer."));
    const lengths = [_]usize{ 40, 300, 2600, 5000, 120 }; // short and long replies, past the grid and below the minimum
    var gained: usize = 0;
    var last_len: usize = 0;
    for (lengths, 0..) |n, turn| {
        const body = try json.newObject(a);
        try body.put(a, "messages", .{ .array = try a.dupe(json.Value, messages.items) });
        var cx: errors.Cx = .{ .a = a };
        const input = try openai.chatInput(srv, &cx, .{ .object = body });
        const prepared = try chat.prepare(srv, &cx, input, Never{});
        defer srv.release(prepared.preparing, prepared.request);
        const r = prepared.request;
        if (turn > 0) { // the last warm pass: a prefix of this prompt, its starts this turn's below its end
            try t.expect(c.prompt.len < r.prompt.len and std.mem.eql(u32, c.prompt, r.prompt[0..c.prompt.len]));
            var below: usize = 0;
            while (below < r.chunks.len and r.chunks[below] < c.prompt.len) below += 1;
            try t.expectEqualSlices(u32, r.chunks[0..below], c.chunks);
            if (c.chunks.len > 0 and c.chunks[c.chunks.len - 1] > last_len) gained += 1; // a cut inside the reply
        }
        // main's spacing, opted in: starts at least 256 apart, or a 2,048-row grid step
        if (r.chunks.len > 1) for (1..r.chunks.len) |i| try t.expect(r.chunks[i] - r.chunks[i - 1] >= 256);
        last_len = r.prompt.len;
        const reply = try a.alloc(u8, n);
        @memset(reply, 'w');
        const said = try message(a, "assistant", reply);
        warm.reply(srv, input, said, null, false, null, r.prompt.len, false);
        try messages.append(a, said);
        try messages.append(a, try message(a, "user", "Next question?"));
    }
    try t.expect(gained >= 2); // the long replies' warm passes reach cuts past the reply's start
}

test "turn starts: Nemotron planned warm keeps immediate exact repeats and warm-turn follow-ups hitting" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const lanes = @import("lanes");
    const pc = api.prompt_cache;
    var files = try fixture.Fixture.init(t.allocator, 0);
    defer files.deinit();
    const tpl_path = try std.fmt.allocPrint(alloc, "{s}/chat_template.jinja", .{files.path});
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = tpl_path, .data = @embedFile("fixtures/dory/chat_template.jinja") });
    var problem: []const u8 = "";
    const hf = try HfText.load(alloc, t.io, files.path, null, alloc, &problem);
    defer hf.deinit();
    var cfg = try lanes.Config.init(t.allocator, .{ .exact_width = 16, .gpu_tokens = true, .hidden_rows = true }, 16, 15);
    defer cfg.deinit(t.allocator);
    var target: lanes.fake.Fake = .{ .gpa = t.allocator, .prefill_chunks = 1 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(t.allocator, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    const SnapCtx = struct {
        fake: *lanes.fake.Fake,
        max_at: std.atomic.Value(u32) = .init(0),
    };
    var snap_ctx: SnapCtx = .{ .fake = &target };
    const Snaps = struct {
        fn bytes(_: *anyopaque, at: u32) u64 {
            return 64 + 4 * @as(u64, at);
        }
        fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
            const ctx: *SnapCtx = @ptrCast(@alignCast(ptr));
            const saved = try ctx.fake.save(@ptrCast(@alignCast(owner.?)), at);
            _ = ctx.max_at.rmw(.Max, at, .release);
            return saved;
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
            return error.BackendRestores;
        }
        fn drop(ptr: *anyopaque, saved: pc.Saved) void {
            const ctx: *SnapCtx = @ptrCast(@alignCast(ptr));
            ctx.fake.drop(saved);
        }
    };
    var store = pc.Store.init(t.allocator, .{ .ptr = &snap_ctx, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .lookahead = 1, .planned = true }, 1 << 30);
    defer store.deinit();
    var host = api.LaneHost.init(t.allocator, t.io, &core, .{ .lanes = 8, .context_window = 65536, .prefill_step = 8192, .structures = true });
    host.cache = &store;
    host.info_.prompt_cache = true;
    store.rules.warm = .waits;
    store.rules.warm_usable = true;
    host.warm_quiet = 150 * std.time.ns_per_ms;
    host.info_.warm_turns = true;
    try host.start();
    defer host.stop();
    const srv = try Server.init(t.allocator, t.io, host.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    for ([_]usize{ 448, 7214 }) |len| {
        const text = try alloc.alloc(u8, len);
        @memset(text, 'a');
        const body = try std.fmt.allocPrint(alloc, "{{\"model\":\"m\",\"max_tokens\":8,\"temperature\":0,\"messages\":[{{\"role\":\"user\",\"content\":\"{s}\"}}]}}", .{text});
        const r1 = try @import("late_system_test.zig").exchange(srv, "/v1/chat/completions", body);
        defer t.allocator.free(r1.body);
        const r2 = try @import("late_system_test.zig").exchange(srv, "/v1/chat/completions", body);
        defer t.allocator.free(r2.body);
        const j1 = (try json.parse(alloc, r1.body)).ok;
        const j2 = (try json.parse(alloc, r2.body)).ok;
        const c1 = j1.get("usage").?.get("prompt_tokens_details").?.get("cached_tokens").?.int64().?;
        const c2 = j2.get("usage").?.get("prompt_tokens_details").?.get("cached_tokens").?.int64().?;
        const p2 = j2.get("usage").?.get("prompt_tokens").?.int64().?;
        try t.expectEqual(@as(i64, 0), c1);
        try t.expect(c2 > 0 and c2 < p2);
        try t.expectEqualStrings(j1.get("tensorfold").?.get("token_sha256").?.string, j2.get("tensorfold").?.get("token_sha256").?.string);
    }
    const text1 = try alloc.alloc(u8, 448);
    @memset(text1, 'a');
    const q1 = try std.fmt.allocPrint(alloc, "{{\"model\":\"m\",\"max_tokens\":13000,\"ignore_eos\":true,\"temperature\":0,\"messages\":[{{\"role\":\"user\",\"content\":\"{s}\"}}]}}", .{text1});
    const t1 = try @import("late_system_test.zig").exchange(srv, "/v1/chat/completions", q1);
    defer t.allocator.free(t1.body);
    const j_t1 = (try json.parse(alloc, t1.body)).ok;
    const p_t1 = j_t1.get("usage").?.get("prompt_tokens").?.int64().?;
    const deadline = std.Io.Clock.awake.now(t.io).toNanoseconds() + 5 * std.time.ns_per_s;
    while (std.Io.Clock.awake.now(t.io).toNanoseconds() < deadline) {
        var st: api.Status = .{};
        host.engine().status(&st, &.{});
        if (snap_ctx.max_at.load(.acquire) > p_t1 and st.running == 0 and st.waiting == 0) break;
        std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch {};
    }
    const reply_text = j_t1.get("choices").?.array[0].get("message").?.get("content").?.string;
    const quoted_reply = try json.quote(alloc, reply_text, .{});
    const q2 = try std.fmt.allocPrint(alloc, "{{\"model\":\"m\",\"max_tokens\":8,\"temperature\":0,\"messages\":[{{\"role\":\"user\",\"content\":\"{s}\"}},{{\"role\":\"assistant\",\"content\":{s}}},{{\"role\":\"user\",\"content\":\"Follow up.\"}}]}}", .{ text1, quoted_reply });
    const t2 = try @import("late_system_test.zig").exchange(srv, "/v1/chat/completions", q2);
    defer t.allocator.free(t2.body);
    const j_t2 = (try json.parse(alloc, t2.body)).ok;
    const c_t2 = j_t2.get("usage").?.get("prompt_tokens_details").?.get("cached_tokens").?.int64().?;
    try t.expect(c_t2 > p_t1);
}
