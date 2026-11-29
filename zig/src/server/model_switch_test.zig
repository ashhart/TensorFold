//! `--allow-switch` host fixture (#4816): stub models, two checkpoints and the reopen path, over real loopback HTTP.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const cli = @import("cli.zig");
const serve = @import("serve.zig");
const model_switch = @import("model_switch.zig");
const drain_test = @import("drain_test.zig");
const closer = @import("idle_unload_closer.zig");
const posix = @import("sys").posix;
const t = std.testing;
const Allocator = std.mem.Allocator;

/// The bytes-as-tokens text every stub server serves (the drain fixture's own).
var text_stub: drain_test.TestText = .{};

/// The free-memory cell every test's probe reads: a switch's sizing and its close both see this number.
pub var fake_free: std.atomic.Value(u64) = .init(0);

fn fakeProbe(_: std.Io) ?u64 {
    return fake_free.load(.acquire);
}

/// A stub model: one letter a token, so two models differ and one always answers alike; `@hold` waits for the test.
pub const Model = struct {
    gpa: Allocator,
    io: std.Io,
    name: []const u8,
    letter: u8,
    /// what /memory reports as this engine's active bytes (0: an engine with no counters)
    memory_bytes: u64 = 0,
    calls: std.atomic.Value(u32) = .init(0),
    active: std.atomic.Value(u32) = .init(0),
    halted: std.atomic.Value(bool) = .init(false),
    halts: std.atomic.Value(u32) = .init(0),
    cancelled: std.atomic.Value(u64) = .init(0),
    closes: std.atomic.Value(u32) = .init(0),
    release: std.atomic.Value(bool) = .init(false),
    reason: []const u8 = "",

    fn engine(m: *Model) api.Engine {
        return .{ .ctx = m, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memoryFn } };
    }

    fn cast(ctx: *anyopaque) *Model {
        return @ptrCast(@alignCast(ctx));
    }

    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096, .name = "stub" };
    }

    fn status(ctx: *anyopaque, out: *api.Status, _: []u32) void {
        const m = cast(ctx);
        out.* = .{ .healthy = !m.halted.load(.acquire), .running = m.active.load(.acquire) };
    }

    fn memoryFn(ctx: *anyopaque, _: bool) ?api.Memory {
        const m = cast(ctx);
        return if (m.memory_bytes == 0) null else .{ .active = m.memory_bytes };
    }

    fn cancel(ctx: *anyopaque, id: api.Id) void {
        cast(ctx).cancelled.store(id, .release);
    }

    fn submit(ctx: *anyopaque, id: api.Id, r: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const m = cast(ctx);
        _ = m.calls.fetchAdd(1, .acq_rel);
        _ = m.active.fetchAdd(1, .acq_rel);
        const th = std.Thread.spawn(.{}, run, .{ m, id, r, sink }) catch {
            _ = m.active.fetchSub(1, .acq_rel);
            return error.Busy;
        };
        th.detach();
    }

    fn run(m: *Model, id: api.Id, r: *const api.Request, sink: api.Sink) void {
        defer _ = m.active.fetchSub(1, .acq_rel);
        var arena = std.heap.ArenaAllocator.init(m.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const prompt = a.alloc(u8, r.prompt.len) catch return finished(m, id, sink);
        for (r.prompt, prompt) |p, *b| b.* = @truncate(p);
        if (std.mem.indexOf(u8, prompt, "@hold") != null) {
            while (!m.release.load(.acquire)) {
                if (m.halted.load(.acquire)) return finished(m, id, sink);
                if (m.cancelled.load(.acquire) == id) return sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .cancelled } });
                std.Io.sleep(m.io, .fromMilliseconds(5), .awake) catch {};
            }
        }
        const slow = std.mem.indexOf(u8, prompt, "@slow") != null;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        var n: usize = 0;
        while (true) : (n += 1) {
            if (m.halted.load(.acquire)) return finished(m, id, sink);
            if (m.cancelled.load(.acquire) == id) return sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .cancelled } });
            if (!slow and n == 4) return sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
            sink.event(sink.ctx, id, &.{ .tokens = &.{m.letter} });
            std.Io.sleep(m.io, .fromMilliseconds(10), .awake) catch {};
        }
    }

    fn finished(m: *Model, id: api.Id, sink: api.Sink) void {
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .failed, .message = m.reason } });
    }

    /// A halt is a round boundary: every reply has ended before it returns, as the drain expects.
    fn haltOpened(ctx: *anyopaque, reason: []const u8) void {
        const m = cast(ctx);
        m.reason = reason;
        _ = m.halts.fetchAdd(1, .monotonic);
        m.halted.store(true, .release);
        while (m.active.load(.acquire) > 0) std.Io.sleep(m.io, .fromMilliseconds(1), .awake) catch {};
    }
};

/// The checkpoint fixture: four folders under one temp root, the models behind them, and the reopen path.
pub const Fixture = struct {
    gpa: Allocator,
    io: std.Io,
    root: []const u8,
    a_dir: []const u8,
    a: Model,
    b: Model,
    big: Model,
    other: Model,
    current: *Model = undefined,
    /// the close returns this model's memory to the probe cell
    release_on_close: std.atomic.Value(bool) = .init(true),
    opened: std.atomic.Value(u32) = .init(0),
    closed: std.atomic.Value(u32) = .init(0),
    /// hold every open until cleared: the switch stands in LOADING for the 409 and 503 checks
    hold_open: std.atomic.Value(bool) = .init(false),
    /// make the next open fail the way a missing shard does
    fail_open: std.atomic.Value(bool) = .init(false),

    pub fn init(gpa: Allocator, io: std.Io, tmp: *std.testing.TmpDir) !Fixture {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try gpa.dupe(u8, buf[0..try tmp.dir.realPath(io, &buf)]);
        try writeCheckpoint(tmp, io, "model-a", "{\"vocab\":{\"a\":0}}", 4096);
        try writeCheckpoint(tmp, io, "model-b", "{\"vocab\":{\"a\":0}}", 4096);
        try writeCheckpoint(tmp, io, "model-big", "{\"vocab\":{\"a\":0}}", 4_000_000);
        // the odd one out: the same weights, a different tokenizer, which a v1 switch must refuse
        try writeCheckpoint(tmp, io, "model-other", "{\"vocab\":{\"z\":0}}", 4096);
        return .{
            .gpa = gpa,
            .io = io,
            .root = root,
            .a_dir = try std.fs.path.join(gpa, &.{ root, "model-a" }),
            .a = .{ .gpa = gpa, .io = io, .name = "model-a", .letter = 'A' },
            .b = .{ .gpa = gpa, .io = io, .name = "model-b", .letter = 'B' },
            .big = .{ .gpa = gpa, .io = io, .name = "model-big", .letter = 'G' },
            .other = .{ .gpa = gpa, .io = io, .name = "model-other", .letter = 'O' },
        };
    }

    pub fn deinit(fx: *Fixture) void {
        fx.gpa.free(fx.a_dir);
        fx.gpa.free(fx.root);
    }

    pub fn dir(fx: *const Fixture, a: Allocator, name: []const u8) ![]const u8 {
        return std.fs.path.join(a, &.{ fx.root, name });
    }

    fn modelFor(fx: *Fixture, dir_path: []const u8) ?*Model {
        const base = std.fs.path.basename(dir_path);
        for ([_]*Model{ &fx.a, &fx.b, &fx.big, &fx.other }) |m| if (std.mem.eql(u8, m.name, base)) return m;
        return null;
    }

    fn reopen(fx: *Fixture) @import("idle_unload.zig").Reopen {
        return .{ .ctx = fx, .open = open, .close_held = closeHeld, .replace = replace, .halt_held = haltHeld };
    }

    fn cast(ctx: *anyopaque) *Fixture {
        return @ptrCast(@alignCast(ctx));
    }

    fn open(ctx: *anyopaque, a: Allocator, gpa: Allocator, io: std.Io, dir_path: []const u8, model_type: []const u8, args: cli.Args, problem: *[]const u8) anyerror!?api.Opened {
        _ = .{ a, gpa, io, model_type, args };
        const fx = cast(ctx);
        _ = fx.opened.fetchAdd(1, .acq_rel);
        while (fx.hold_open.load(.acquire)) std.Io.sleep(fx.io, .fromMilliseconds(5), .awake) catch {};
        if (fx.fail_open.swap(false, .acq_rel)) {
            problem.* = "the candidate's shard is missing";
            return null;
        }
        const m = fx.modelFor(dir_path) orelse {
            problem.* = "the test has no such model";
            return null;
        };
        fx.current = m;
        m.halted.store(false, .release);
        m.cancelled.store(0, .release);
        m.release.store(false, .release);
        return .{ .engine = m.engine(), .close = closeOpened, .ctx = m, .halt = Model.haltOpened };
    }

    fn closeOpened(ctx: *anyopaque) void {
        _ = Model.cast(ctx).closes.fetchAdd(1, .monotonic);
    }

    fn closeHeld(ctx: *anyopaque) void {
        const fx = cast(ctx);
        _ = fx.closed.fetchAdd(1, .acq_rel);
        const m = fx.current;
        _ = m.closes.fetchAdd(1, .monotonic);
        if (fx.release_on_close.load(.acquire)) _ = fake_free.fetchAdd(m.memory_bytes, .acq_rel);
    }

    fn replace(ctx: *anyopaque, opened: api.Opened, scratch: *std.heap.ArenaAllocator) void {
        const fx = cast(ctx);
        fx.current = Model.cast(opened.ctx);
        closer.destroyScratch(scratch);
    }

    fn haltHeld(ctx: *anyopaque, reason: []const u8) void {
        Model.haltOpened(cast(ctx).current, reason);
    }

    fn stopClose(ctx: *anyopaque) void {
        closeOpened(ctx);
    }
};

fn writeCheckpoint(tmp: *std.testing.TmpDir, io: std.Io, name: []const u8, tokenizer: []const u8, context: anytype) !void {
    try tmp.dir.createDirPath(io, name);
    var path: [160]u8 = undefined;
    var data: [256]u8 = undefined;
    const config = try std.fmt.bufPrint(&data, "{{\"model_type\":\"stub\",\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":8,\"max_position_embeddings\":{d}}}", .{context});
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&path, "{s}/config.json", .{name}), .data = config });
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&path, "{s}/model.safetensors", .{name}), .data = "\x00\x00\x00\x00" });
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&path, "{s}/tokenizer.json", .{name}), .data = tokenizer });
}

pub const Reply = struct { status: u16, head: []const u8, body: []const u8 };

/// One request on its own connection, the whole response read; `key` adds a bearer when non-empty.
pub fn request(a: Allocator, io: std.Io, port: u16, method: []const u8, path: []const u8, body: []const u8, key: []const u8) !Reply {
    const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
    const stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);
    const auth = if (key.len > 0) try std.fmt.allocPrint(a, "Authorization: Bearer {s}\r\n", .{key}) else "";
    const head = try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: localhost\r\n{s}Content-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ method, path, auth, body.len, body });
    var wbuf: [4096]u8 = undefined;
    var w = std.Io.net.Stream.Writer.init(stream, io, &wbuf);
    try w.interface.writeAll(head);
    try w.interface.flush();
    var rbuf: [16384]u8 = undefined;
    var r = std.Io.net.Stream.Reader.init(stream, io, &rbuf);
    const text = try r.interface.allocRemaining(a, .limited(1 << 22));
    const split = std.mem.indexOf(u8, text, "\r\n\r\n") orelse return error.Head;
    var payload: []const u8 = text[split + 4 ..];
    if (std.mem.indexOf(u8, text[0..split], "chunked") != null) payload = try unchunk(a, payload);
    return .{ .status = try std.fmt.parseInt(u16, text[9..12], 10), .head = text[0..split], .body = payload };
}

fn unchunk(a: Allocator, s: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        const eol = std.mem.indexOfPos(u8, s, i, "\r\n") orelse break;
        const n = try std.fmt.parseInt(usize, std.mem.trim(u8, s[i..eol], " "), 16);
        if (n == 0) break;
        try out.appendSlice(a, s[eol + 2 .. eol + 2 + n]);
        i = eol + 2 + n + 2;
    }
    return out.items;
}

pub const Runner = struct {
    gpa: Allocator,
    code: u8 = 255,
};

fn runServer(x: *Runner, gpa: Allocator, io: std.Io, args: cli.Args, setup: serve.Setup) void {
    x.code = serve.run(gpa, io, args, setup);
}

pub const Server = struct {
    thread: std.Thread,
    port: u16,
    code: *u8,
    runner: *Runner,
};

/// `serve.run` on its own thread with the fixture's models; `sw` is the caller's switch state.
pub fn start(fx: *Fixture, env: *std.process.Environ.Map, args_in: cli.Args, sw: *model_switch.Switch) !Server {
    drain_test.listen_port.store(0, .release);
    fx.current = &fx.a; // every server starts on model A, the fixture's own engine
    var args = args_in;
    args.host = "127.0.0.1";
    args.port = 0;
    args.thinking = false; // the stub's bytes are the answer, not reasoning
    sw.* = .{
        .re = fx.reopen(),
        .model = "model-a",
        .probe = fakeProbe,
        .drain_s = model_switch.drainSeconds(env),
    };
    const served = try fx.gpa.create(Runner);
    served.* = .{ .gpa = fx.gpa };
    const setup: serve.Setup = .{
        .engine = fx.a.engine(),
        .text = drain_test.TestText.text(&text_stub),
        .served = "model-a",
        .model_dir = fx.a_dir,
        .model_type = "stub",
        .reopen = fx.reopen(),
        .environ = env,
        .on_listen = drain_test.onListen,
        .stop = .{ .ctx = &fx.a, .close = Fixture.stopClose, .halt = Model.haltOpened },
        .switch_state = sw,
    };
    const thread = try std.Thread.spawn(.{}, runServer, .{ served, fx.gpa, fx.io, args, setup });
    while (drain_test.listen_port.load(.acquire) == 0) std.Io.sleep(fx.io, .fromMilliseconds(2), .awake) catch {};
    return .{ .thread = thread, .port = drain_test.listen_port.load(.acquire), .code = &served.code, .runner = served };
}

pub fn startSwitch(fx: *Fixture, env: *std.process.Environ.Map, sw: *model_switch.Switch) !Server {
    var args: cli.Args = .{ .allow_switch = true };
    args.no_drafts = true;
    args.keep_warm = 0;
    return start(fx, env, args, sw);
}

pub fn stop(srv: Server) u8 {
    posix.raise(.TERM) catch {};
    srv.thread.join();
    const code = srv.code.*;
    srv.runner.gpa.destroy(srv.runner);
    return code;
}

pub const Background = struct {
    a: Allocator,
    io: std.Io,
    port: u16,
    path: []const u8,
    body: []const u8,
    reply: ?Reply = null,
    failed: bool = false,
    pub fn run(b: *Background) void {
        b.reply = request(b.a, b.io, b.port, "POST", b.path, b.body, "") catch {
            b.failed = true;
            return;
        };
    }
};

pub fn chatBody(a: Allocator, marker: []const u8, stream: bool) ![]const u8 {
    return std.fmt.allocPrint(a, "{{\"messages\":[{{\"role\":\"user\",\"content\":\"go {s}\"}}],\"stream\":{},\"max_tokens\":64}}", .{ marker, stream });
}

pub fn switchBody(a: Allocator, name: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{{\"model\":{s}}}", .{try json.quote(a, name, .{})});
}

pub fn expectStatus(r: Reply, code: u16) !void {
    if (r.status != code) {
        std.debug.print("expected {d}, got {d}: {s}\n", .{ code, r.status, r.body[0..@min(r.body.len, 400)] });
        return error.UnexpectedStatus;
    }
}

/// The error body's message, as a failed reply carries it.
pub fn errorMessage(a: Allocator, body: []const u8) ?[]const u8 {
    const parsed = json.parse(a, body) catch return null;
    const v = switch (parsed) {
        .ok => |x| x,
        .err => return null,
    };
    return (v.get("error") orelse return null).strField("message");
}

/// The reply's message text, as the OpenAI shape carries it.
pub fn messageContent(a: Allocator, body: []const u8) ?[]const u8 {
    const parsed = json.parse(a, body) catch return null;
    const v = switch (parsed) {
        .ok => |x| x,
        .err => return null,
    };
    const choices = (v.get("choices") orelse return null).items() orelse return null;
    if (choices.len == 0) return null;
    return (choices[0].get("message") orelse return null).strField("content");
}

test "switch: the object, the listing and the health gate are pure and stable" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var sw: model_switch.Switch = .{
        .re = .{ .ctx = undefined, .open = undefined, .close_held = undefined, .replace = undefined },
        .model = "m",
        .baseline_bytes = 100,
        .released_bytes = 60,
    };
    const obj = try model_switch.object(a, &sw);
    try t.expectEqualStrings("model_switch", obj.strField("object").?);
    try t.expectEqualStrings("ready", obj.strField("state").?);
    try t.expect(obj.get("problem") == null);
    sw.problem = "why";
    try t.expectEqualStrings("why", (try model_switch.object(a, &sw)).strField("problem").?);
    // a switch between models lists nothing until it is READY again
    sw.state.store(.unloading, .release);
    try t.expectEqual(@as(usize, 0), model_switch.modelIds(&sw, &.{"m"}).len);
    sw.state.store(.ready, .release);
    try t.expectEqual(@as(usize, 1), model_switch.modelIds(&sw, &.{"m"}).len);
    try t.expect(model_switch.healthy(&sw));
    sw.state.store(.switch_failed, .release);
    try t.expect(!model_switch.healthy(&sw));
}
