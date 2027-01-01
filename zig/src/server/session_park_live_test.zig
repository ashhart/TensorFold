//! session park live: chat turns through real dispatch, the engine's kept-state asks, /metrics and /memory.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const pc = api.prompt_cache;
const server = @import("server.zig");
const routes = @import("routes.zig");
const http = @import("http_conn.zig");
const model_text = @import("model_text.zig");
const t = std.testing;
const Allocator = std.mem.Allocator;

/// Every clock reads `ns`, which a test moves forward between turns.
const Clock = struct {
    threadlocal var table: std.Io.VTable = undefined;
    threadlocal var ns: i96 = 1_800_000_000_000_000_000;
    fn now(_: ?*anyopaque, _: std.Io.Clock) std.Io.Timestamp {
        return .{ .nanoseconds = ns };
    }
    fn io() std.Io {
        table = t.io.vtable.*;
        table.now = now;
        return .{ .userdata = t.io.userdata, .vtable = &table };
    }
    fn advance(ms: i96) void {
        ns += ms * std.time.ns_per_ms;
    }
};

/// Bytes as tokens; a conversation renders as each message's role initial, a colon, its content and a bar.
const Join = struct {
    fn text(j: *Join) model_text.Text {
        return .{ .ctx = j, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = templateSource, .token_bytes = tokenBytes } };
    }
    fn encode(_: *anyopaque, a: Allocator, input: []const u8, _: bool) model_text.Error![]u32 {
        const out = try a.alloc(u32, input.len);
        for (input, out) |byte, *id| id.* = byte;
        return out;
    }
    fn decode(_: *anyopaque, a: Allocator, tokens: []const u32) Allocator.Error![]u8 {
        const out = try a.alloc(u8, tokens.len);
        for (tokens, out) |id, *byte| byte.* = @intCast(id);
        return out;
    }
    fn tokenBytes(_: *anyopaque, _: Allocator, _: u32) Allocator.Error!?[]u8 {
        return null;
    }
    fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
        return null;
    }
    fn tokenString(_: *anyopaque, a: Allocator, id: u32) Allocator.Error![]u8 {
        return decode(undefined, a, &.{id});
    }
    fn vocabSize(_: *anyopaque) u32 {
        return 256;
    }
    fn eosIds(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn render(_: *anyopaque, a: Allocator, messages: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        var out: std.ArrayList(u8) = .empty;
        const list = messages.items() orelse return .{ .text = "" };
        for (list) |m| {
            const role: []const u8 = m.strField("role") orelse "?";
            try out.append(a, role[0]);
            try out.append(a, ':');
            try out.appendSlice(a, m.strField("content") orelse "");
            try out.append(a, '|');
        }
        return .{ .text = out.items };
    }
    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
};

/// A prompt cache over plain cells, a disk tier that keeps what a park released, and every prompt it was sent.
const Agent = struct {
    store: pc.Store = undefined,
    hold: bool = false,
    reason: api.Reason = .stop,
    prompts: std.ArrayList([]u32) = .empty,
    disk: std.ArrayList([]u32) = .empty,
    parks: usize = 0,
    loads: usize = 0,

    fn init(g: *Agent) void {
        g.store = pc.Store.init(t.allocator, .{ .ptr = g, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } }, .{ .min_prompt = 0, .min_gap = 1 }, 1 << 20);
    }
    fn deinit(g: *Agent) void {
        g.store.deinit();
        for (g.prompts.items) |p| t.allocator.free(p);
        for (g.disk.items) |p| t.allocator.free(p);
        g.prompts.deinit(t.allocator);
        g.disk.deinit(t.allocator);
    }
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 16 * @as(u64, at);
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
    fn engine(g: *Agent) api.Engine {
        return .{ .ctx = g, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory, .imprint = imprint } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096, .prompt_cache = true };
    }
    fn submit(ctx: *anyopaque, id: api.Id, r: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const g: *Agent = @ptrCast(@alignCast(ctx));
        g.prompts.append(t.allocator, t.allocator.dupe(u32, r.prompt) catch return error.Busy) catch return error.Busy;
        const cached: u32 = if (g.store.find(r.prompt, &.{}, &.{})) |e| e.at else 0;
        _ = g.store.keep(r.prompt, @intCast(r.prompt.len - 1), null, &.{}, &.{});
        sink.event(sink.ctx, id, &.{ .prefilled = cached });
        sink.event(sink.ctx, id, &.{ .tokens = &.{ 'o', 'k' } });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = g.reason, .stats = .{ .rounds = 2 } } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(ctx: *anyopaque, out: *api.Status, _: []u32) void {
        const g: *Agent = @ptrCast(@alignCast(ctx));
        out.* = .{ .prompt_cache = .{ .hold = g.hold } };
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    /// Parks through the real store answer and spill their keys to the disk list; loads read one back.
    fn imprint(ctx: *anyopaque, ask: *api.ImprintAsk) bool {
        const g: *Agent = @ptrCast(@alignCast(ctx));
        switch (ask.op) {
            .park_one => {
                g.parks += 1;
                const key = t.allocator.dupe(u32, ask.prompt) catch @panic("OOM");
                ask.retainOwned();
                ask.answer(&g.store, .{});
                if (ask.dropped > 0) g.disk.append(t.allocator, key) catch @panic("OOM") else t.allocator.free(key);
                ask.releaseOwned();
            },
            .load => {
                g.loads += 1;
                defer ask.releaseOwned();
                defer ask.done.store(true, .release);
                for (g.disk.items, 0..) |key, i| if (std.mem.startsWith(u32, ask.prompt, key)) {
                    if (g.store.keep(key, @intCast(key.len - 1), null, &.{}, &.{})) ask.loaded = @intCast(key.len - 1);
                    t.allocator.free(g.disk.orderedRemove(i));
                    break;
                };
            },
            else => ask.answer(&g.store, .{}),
        }
        return true;
    }
};

const Wire = struct {
    a: Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(ctx: *anyopaque, b: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        w.bytes.appendSlice(w.a, b) catch return error.Closed;
    }
};

fn call(srv: *server.Server, a: Allocator, method: []const u8, path: []const u8, body: []const u8) !struct { status: u16, body: []const u8 } {
    var wire: Wire = .{ .a = a };
    var headers = [_]http.Header{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }};
    var conn: http.Conn = .{ .fd = -1, .peer = "127.0.0.1", .buf = try a.dupe(u8, body), .end = body.len, .gpa = a, .version = "HTTP/1.1", .method = method, .path = path, .headers = &headers, .write_hooks = .{ .ctx = &wire, .write = Wire.write } };
    routes.dispatch(srv, &conn, a);
    const raw = wire.bytes.items;
    const split = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.NoReply;
    return .{ .status = try std.fmt.parseInt(u16, raw[9..12], 10), .body = raw[split + 4 ..] };
}

/// A chat turn's reply without the fields every reply draws afresh.
fn turn(srv: *server.Server, a: Allocator, body: []const u8) ![]const u8 {
    const got = try call(srv, a, "POST", "/v1/chat/completions", body);
    try t.expectEqual(@as(u16, 200), got.status);
    const v = (try json.parse(a, got.body)).ok;
    _ = v.object.orderedRemove("id");
    _ = v.object.orderedRemove("created");
    return json.stringify(a, v, .{});
}

fn metric(body: []const u8, name: []const u8) ?u64 {
    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "tensorfold:") or !std.mem.startsWith(u8, line["tensorfold:".len..], name)) continue;
        const rest = line["tensorfold:".len + name.len ..];
        if (rest.len < 2 or rest[0] != ' ') continue;
        return std.fmt.parseInt(u64, rest[1..], 10) catch null;
    }
    return null;
}

const one = "{\"model\":\"m\",\"session_id\":\"agent-7\",\"messages\":[{\"role\":\"user\",\"content\":\"plan the fix\"}]}";
const two = "{\"model\":\"m\",\"session_id\":\"agent-7\",\"messages\":[{\"role\":\"user\",\"content\":\"plan the fix\"}," ++
    "{\"role\":\"assistant\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"tool says 3\"}]}";
const edited = "{\"model\":\"m\",\"session_id\":\"agent-7\",\"messages\":[{\"role\":\"user\",\"content\":\"plan a fix\"}," ++
    "{\"role\":\"assistant\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"tool says 3\"}]}";

const Run = struct { replies: [2][]const u8, prompts: [2][]const u32, agent: *Agent, srv: *server.Server };

/// Two turns of one session `idle_ms` apart under a server with `park_ms`; the caller ends the run.
fn conversation(a: Allocator, g: *Agent, text: *Join, park_ms: u32, idle_ms: i96, second: []const u8) !Run {
    const srv = try server.Server.init(t.allocator, Clock.io(), g.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .session_auto_park_ms = park_ms }, null);
    errdefer srv.deinit();
    const r1 = try turn(srv, a, one);
    Clock.advance(idle_ms);
    _ = try call(srv, a, "GET", "/metrics", "");
    const r2 = try turn(srv, a, second);
    return .{ .replies = .{ r1, r2 }, .prompts = .{ g.prompts.items[0], g.prompts.items[1] }, .agent = g, .srv = srv };
}

test "session park live: off by default, a session id changes no request, reply, ask or route" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: Join = .{};
    var g: Agent = .{};
    g.init();
    defer g.deinit();
    const run = try conversation(a, &g, &text, 0, 5_000, two);
    defer run.srv.deinit();
    try t.expectEqual(@as(usize, 0), g.parks + g.loads);
    try t.expect(std.mem.indexOf(u8, (try call(run.srv, a, "GET", "/metrics", "")).body, "session_") == null);
    try t.expect(std.mem.indexOf(u8, (try call(run.srv, a, "GET", "/memory", "")).body, "session_park") == null);
    var bare_g: Agent = .{};
    bare_g.init();
    defer bare_g.deinit();
    const bare = try server.Server.init(t.allocator, Clock.io(), bare_g.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer bare.deinit();
    const strip = "\"session_id\":\"agent-7\",";
    const plain1 = try std.mem.replaceOwned(u8, a, one, strip, "");
    const plain2 = try std.mem.replaceOwned(u8, a, two, strip, "");
    try t.expectEqualStrings(run.replies[0], try turn(bare, a, plain1));
    try t.expectEqualStrings(run.replies[1], try turn(bare, a, plain2));
    for (run.prompts, bare_g.prompts.items) |with, without| try t.expectEqualSlices(u32, without, with);
}

test "session park live: an idle turn boundary parks its own states and the next turn restores them exactly" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: Join = .{};
    var off_g: Agent = .{};
    off_g.init();
    defer off_g.deinit();
    const off = try conversation(a, &off_g, &text, 0, 5_000, two);
    defer off.srv.deinit();
    var g: Agent = .{};
    g.init();
    defer g.deinit();
    const srv = try server.Server.init(t.allocator, Clock.io(), g.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .session_auto_park_ms = 1000 }, null);
    defer srv.deinit();
    try t.expectEqualStrings(off.replies[0], try turn(srv, a, one));
    try t.expectEqual(@as(usize, 1), g.store.entries.items.len);
    Clock.advance(999);
    const early = (try call(srv, a, "GET", "/metrics", "")).body;
    try t.expectEqual(@as(?u64, 0), metric(early, "session_auto_parked_total"));
    try t.expectEqual(@as(?u64, 1), metric(early, "session_idle_sessions"));
    Clock.advance(1);
    const parked = (try call(srv, a, "GET", "/metrics", "")).body;
    try t.expectEqual(@as(?u64, 1), metric(parked, "session_auto_parked_total"));
    try t.expectEqual(@as(?u64, 1), metric(parked, "session_active_parked_sessions"));
    try t.expect(metric(parked, "session_parked_bytes").? > 0);
    try t.expectEqual(@as(usize, 0), g.store.entries.items.len);
    try t.expectEqual(@as(usize, 1), g.disk.items.len);
    try t.expectEqualStrings(off.replies[1], try turn(srv, a, two));
    try t.expectEqual(@as(usize, 1), g.loads);
    for (off.prompts, g.prompts.items) |want, got| try t.expectEqualSlices(u32, want, got);
    const after = (try json.parse(a, (try call(srv, a, "GET", "/memory", "")).body)).ok.get("session_park").?;
    try t.expectEqual(@as(?i64, 1), after.get("auto_resumed").?.int64());
    try t.expectEqual(@as(?i64, 0), after.get("auto_recomputed").?.int64());
    try t.expectEqual(@as(?i64, 0), after.get("active_parked_sessions").?.int64());
    try t.expectEqual(@as(?i64, 0), after.get("parked_bytes").?.int64());
    try t.expectEqual(@as(?i64, 1000), after.get("idle_ms").?.int64());
}

test "session park live: an edited history or a changed KV layout recomputes exactly without a restore" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: Join = .{};
    for ([_]bool{ false, true }) |layout| {
        var off_g: Agent = .{};
        off_g.init();
        defer off_g.deinit();
        const off = try conversation(a, &off_g, &text, 0, 5_000, edited);
        defer off.srv.deinit();
        var g: Agent = .{};
        g.init();
        defer g.deinit();
        const srv = try server.Server.init(t.allocator, Clock.io(), g.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .session_auto_park_ms = 1000 }, null);
        defer srv.deinit();
        _ = try turn(srv, a, one);
        Clock.advance(5_000);
        _ = try call(srv, a, "GET", "/metrics", "");
        try t.expectEqual(@as(usize, 1), g.parks);
        if (layout) srv.info.context_window += 1;
        const second = try turn(srv, a, if (layout) two else edited);
        try t.expectEqual(@as(usize, 0), g.loads);
        if (!layout) try t.expectEqualStrings(off.replies[1], second);
        if (!layout) try t.expectEqualSlices(u32, off.prompts[1], g.prompts.items[1]);
        const m = (try call(srv, a, "GET", "/metrics", "")).body;
        try t.expectEqual(@as(?u64, 1), metric(m, "session_auto_recomputed_total"));
        try t.expectEqual(@as(?u64, 0), metric(m, "session_auto_resumed_total"));
        try t.expectEqual(@as(?u64, 0), metric(m, "session_active_parked_sessions"));
    }
}

test "session park live: prompt cache pressure parks at once; other finishes and id-less turns stay untracked" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: Join = .{};
    var g: Agent = .{};
    g.init();
    defer g.deinit();
    const srv = try server.Server.init(t.allocator, Clock.io(), g.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .session_auto_park_ms = 600_000 }, null);
    defer srv.deinit();
    g.reason = .length;
    _ = try turn(srv, a, one);
    g.reason = .stop;
    _ = try turn(srv, a, try std.mem.replaceOwned(u8, a, one, "\"session_id\":\"agent-7\",", ""));
    g.hold = true;
    var mem = (try json.parse(a, (try call(srv, a, "GET", "/memory", "")).body)).ok.get("session_park").?;
    try t.expectEqual(@as(?i64, 0), mem.get("idle_sessions").?.int64());
    try t.expectEqual(@as(usize, 0), g.parks);
    g.hold = false;
    _ = try turn(srv, a, one);
    mem = (try json.parse(a, (try call(srv, a, "GET", "/memory", "")).body)).ok.get("session_park").?;
    try t.expectEqual(@as(?i64, 1), mem.get("idle_sessions").?.int64());
    try t.expectEqual(@as(?i64, 0), mem.get("auto_parked").?.int64());
    g.hold = true;
    mem = (try json.parse(a, (try call(srv, a, "GET", "/memory", "")).body)).ok.get("session_park").?;
    try t.expectEqual(@as(?i64, 1), mem.get("auto_parked").?.int64());
    try t.expectEqual(@as(?i64, 1), mem.get("active_parked_sessions").?.int64());
    try t.expectEqual(@as(usize, 1), g.parks);
}

test "session park live: /metrics during model switch skips sweep and never touches the engine" {
    const model_switch = @import("model_switch.zig");
    const TrapEngine = struct {
        status_calls: usize = 0,
        imprint_calls: usize = 0,
        memory_calls: usize = 0,
        fn engine(x: *@This()) api.Engine {
            return .{ .ctx = x, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory, .imprint = imprint } };
        }
        fn info(_: *anyopaque) api.Info {
            return .{ .context_window = 4096, .prompt_cache = true };
        }
        fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
            return error.Busy;
        }
        fn cancel(_: *anyopaque, _: api.Id) void {}
        fn status(ctx: *anyopaque, out: *api.Status, _: []u32) void {
            const x: *@This() = @ptrCast(@alignCast(ctx));
            x.status_calls += 1;
            out.* = .{};
        }
        fn memory(ctx: *anyopaque, _: bool) ?api.Memory {
            const x: *@This() = @ptrCast(@alignCast(ctx));
            x.memory_calls += 1;
            return null;
        }
        fn imprint(ctx: *anyopaque, _: *api.ImprintAsk) bool {
            const x: *@This() = @ptrCast(@alignCast(ctx));
            x.imprint_calls += 1;
            return false;
        }
    };
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: Join = .{};
    var g: Agent = .{};
    g.init();
    defer g.deinit();
    const srv = try server.Server.init(t.allocator, Clock.io(), g.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .session_auto_park_ms = 1000 }, null);
    defer srv.deinit();
    _ = try turn(srv, a, one);
    Clock.advance(5_000);
    var sw: model_switch.Switch = .{ .re = .{ .ctx = undefined, .open = undefined, .close_held = undefined, .replace = undefined } };
    sw.state.store(.unloading, .release);
    var trap: TrapEngine = .{};
    srv.switch_state = &sw;
    defer srv.switch_state = null;
    srv.engine = trap.engine();
    defer srv.engine = g.engine();
    const during = try call(srv, a, "GET", "/metrics", "");
    try t.expectEqual(@as(u16, 200), during.status);
    try t.expectEqual(@as(usize, 0), trap.status_calls + trap.imprint_calls + trap.memory_calls);
    try t.expectEqual(@as(?u64, 1), metric(during.body, "session_idle_sessions"));
    try t.expectEqual(@as(?u64, 0), metric(during.body, "session_auto_parked_total"));
    const mem_during = try call(srv, a, "GET", "/memory", "");
    try t.expectEqual(@as(u16, 200), mem_during.status);
    try t.expectEqual(@as(usize, 0), trap.status_calls + trap.imprint_calls + trap.memory_calls);
    // once the switch finishes, /metrics resumes sweeping and parks the idle session
    srv.engine = g.engine();
    sw.state.store(.ready, .release);
    const after = try call(srv, a, "GET", "/metrics", "");
    try t.expectEqual(@as(u16, 200), after.status);
    try t.expectEqual(@as(?u64, 1), metric(after.body, "session_auto_parked_total"));
    try t.expectEqual(@as(usize, 1), g.parks);
}

test {
    _ = @import("session_park.zig");
}
