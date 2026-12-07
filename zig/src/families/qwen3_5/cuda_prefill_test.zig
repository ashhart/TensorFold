//! The real CUDA prompt cancellation hook needs no device to name the last completed prefix.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const E = @import("cuda_engine.zig");
const prefill = @import("cuda_prefill.zig");
const readout = @import("cuda_readout.zig");
const t = std.testing;
pub fn cancelled(comptime Lanes: type, backend: anytype) !void {
    const Probe = struct {
        calls: usize = 0,
        at: u32 = 0,
        fn kept(ctx: *anyopaque, _: *lanes.Stream, at: u32) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.calls += 1;
            p.at = at;
        }
    };
    var e: @import("cuda_engine.zig").Engine = undefined;
    e.g.bf16 = false;
    var state: Lanes = .{ .gpa = t.allocator, .io = t.io, .e = &e, .capacity = 32, .target = undefined };
    defer state.fills.deinit(t.allocator);
    var probe: Probe = .{};
    var s = try lanes.Stream.init(t.allocator, .{ .id = "prefix", .prompt = &(@as([16]u32, @splat(3))), .max_new = 1, .reuse = .{ .hook = .{ .ptr = &probe, .at = Probe.kept } } });
    defer s.deinit(t.allocator);
    const b = backend(&state);
    const cancel = b.vtable.cancel_prefill orelse return error.MissingCancelHook;
    try cancel(b.ptr, &s);
    try t.expectEqual(@as(usize, 0), probe.calls);
    s.cached = 4;
    s.fill_at.store(12, .monotonic);
    try state.fills.put(t.allocator, &s, .{ .at = 8, .media = null });
    try cancel(b.ptr, &s);
    try t.expectEqual(@as(usize, 1), probe.calls);
    try t.expectEqual(@as(u32, 8), probe.at);
    try t.expect(state.fills.contains(&s)); // the host still owns the fill until its snapshot and release complete
    for ([_]usize{ 0, 4, 16 }) |at| {
        state.fills.getPtr(&s).?.at = at;
        try cancel(b.ptr, &s);
    }
    try t.expectEqual(@as(usize, 1), probe.calls);
}

/// Lanes' parts a stepped pass touches, with a forward that records each cut's rows and nothing on a device.
pub const Fake = struct {
    const reuse = @import("cuda_reuse.zig");
    const Cache = struct {
        untaught: bool = false,
        delta: i32 = 0,
        len: usize = 0,
        written: usize = 0,
        pub fn reset(_: *Cache, e: *Engine) !void {
            if (e.reset_fails) return error.FakeReset;
        }
    };
    const Plan = struct { from: usize, marks: []u32 };
    pub const Prefix = struct {
        cache: ?*Cache = null,
        from: usize = 0,
        marks: []const u32 = &.{},
        kept: [8]usize = undefined,
        n: usize = 0,
        pub fn open(p: *Prefix, _: []const u32, _: usize, _: u32, _: []const u32, _: ?u64) !?struct { cache: *Cache, plan: Plan } {
            if (p.cache == null) return null;
            return .{ .cache = p.cache.?, .plan = .{ .from = p.from, .marks = try t.allocator.dupe(u32, p.marks) } };
        }
        pub fn keep(p: *Prefix, _: *Cache, _: []const u32, _: ?u64, at: usize) error{QwenLaneTable}!void {
            p.kept[p.n] = at;
            p.n += 1;
        }
    };
    const Pages = struct {
        pub fn log(_: *Pages, _: usize, _: usize) void {}
    };
    const Pockets = struct {
        held: bool = false,
        pub fn any(p: *const Pockets) bool {
            return p.held;
        }
    };
    const Int8 = struct { on: bool = false };
    const Keep = @import("cuda_engine.zig").Keep;
    pub const Engine = struct {
        const MtpPrompt = @import("cuda_mtp_prompt.zig").State;
        const PromptTapMode = @import("cuda_mtp_prompt.zig").Mode;
        const Call = struct { rows: usize, mode: PromptTapMode, tap_from: ?usize };
        scratch_rows: usize = E.grid_rows,
        mtp_prompt: MtpPrompt = .{},
        rows: std.ArrayList(usize) = .empty,
        calls: std.ArrayList(Call) = .empty,
        x: u64 = 0,
        stream: cuda.Stream = .{ .d = undefined, .handle = null },
        whole_calls: usize = 0,
        whole_rows: usize = 0,
        piece_calls: usize = 0,
        piece_rows: usize = 0,
        reset_fails: bool = false,
        keeps: std.ArrayList(Keep) = .empty,
        layers: [2]void = .{ {}, {} },
        taps: [8]u32 = undefined,
        n_taps: usize = 0,
        learning: ?*const anyopaque = null,
        mlp: ?*const anyopaque = null,
        pockets: Pockets = .{},
        int8: Int8 = .{},
        pub fn forward(e: *Engine, parts: anytype, ids: []const u32, keep: E.Keep) !void {
            var rows: usize = 0;
            inline for (parts) |p| rows += p.rows;
            try t.expectEqual(rows, ids.len);
            try e.rows.append(t.allocator, ids.len);
            try e.keeps.append(t.allocator, keep);
            try e.calls.append(t.allocator, .{ .rows = rows, .mode = e.mtp_prompt.mode, .tap_from = e.mtp_prompt.from });
            if (keep == .rows) {
                e.piece_calls += 1;
                e.piece_rows += rows;
            } else {
                e.whole_calls += 1;
                e.whole_rows += rows;
            }
        }
        pub fn deinit(e: *Engine) void {
            e.rows.deinit(t.allocator);
            e.keeps.deinit(t.allocator);
        }
    };
    gpa: std.mem.Allocator = t.allocator,
    capacity: usize = 1 << 16,
    e: *Engine,
    cache: Cache = .{},
    vision: ?*@import("cuda_vision.zig").Vision = null,
    prefix: ?*Prefix = null,
    pages: ?*Pages = null,
    readout: readout.Side = .{},
    mtp: ?*anyopaque = null,
    restore_ok: bool = true,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *Cache) = .empty,
    seen: std.AutoHashMapUnmanaged(*lanes.Stream, []reuse.Seen) = .empty,
    fills: std.AutoHashMapUnmanaged(*lanes.Stream, prefill.Fill) = .empty,
    pub fn seenOf(f: *Fake, _: anytype) ![]reuse.Seen {
        return f.gpa.alloc(reuse.Seen, 0);
    }
    pub fn take(f: *Fake, _: usize, _: usize) !*Cache {
        return &f.cache;
    }
    pub fn give(_: *Fake, _: *Cache) void {}
    pub fn cacheOf(f: *Fake, s: *lanes.Stream) !*Cache {
        return f.caches.get(s) orelse error.UnknownQwenStream;
    }
    pub fn restoreKept(f: *Fake, _: *Cache, _: *anyopaque, _: []const reuse.Seen) !void {
        if (!f.restore_ok) return error.FakeRestore;
    }
    pub fn deinit(f: *Fake) void {
        var it = f.seen.valueIterator();
        while (it.next()) |v| f.gpa.free(v.*);
        f.seen.deinit(f.gpa);
        f.caches.deinit(f.gpa);
        f.fills.deinit(f.gpa);
        f.readout.open.deinit(f.gpa);
        f.e.calls.deinit(f.gpa);
    }
};

/// One stepped pass at the caps in turn, a forward a step of at most its cap's rows: where each forward ended.
fn pass(prompt: []const u32, chunks: []const u32, caps: []const u32, ends: *std.ArrayList(usize)) !void {
    var e: Fake.Engine = .{};
    defer e.deinit();
    var f: Fake = .{ .e = &e };
    defer f.deinit();
    var s = try lanes.Stream.init(t.allocator, .{ .id = "cap", .prompt = prompt, .max_new = 1, .chunks = chunks });
    defer s.deinit(t.allocator);
    var i: usize = 0;
    while (true) : (i += 1) {
        const cap = caps[i % caps.len];
        const done = try prefill.step(&f, &s, cap);
        try t.expectEqual(i + 1, e.rows.items.len);
        if (cap > 0) try t.expect(e.rows.items[i] <= @max(128, cap));
        if (done) break;
    }
    var at: usize = 0;
    for (e.rows.items) |rows| {
        at += rows;
        try ends.append(t.allocator, at);
    }
}

pub fn capped(comptime Lanes: type, backend: anytype) !void {
    var fixture_engine: @import("cuda_engine.zig").Engine = undefined;
    fixture_engine.g.bf16 = false;
    var state: Lanes = .{ .gpa = t.allocator, .io = t.io, .e = &fixture_engine, .capacity = 32, .target = undefined };
    try t.expect(!backend(&state).vtable.prompt_rows);
    fixture_engine.g.bf16 = true;
    try t.expect(backend(&state).vtable.prompt_rows);
    fixture_engine.g.bf16 = false;
    try t.expect(backend(&state).chunk_invariant); // the lane host offers its cap only to a family that declares it
    const m = @import("cuda_engine.zig").grid_rows;
    const prompt = try t.allocator.alloc(u32, 3 * m);
    defer t.allocator.free(prompt);
    @memset(prompt, 3);
    const start: u32 = m + 1000; // a request chunk start: a cold cut off the max_rows grid
    var cold: std.ArrayList(usize) = .empty;
    defer cold.deinit(t.allocator);
    try pass(prompt, &.{start}, &.{0}, &cold);
    try t.expectEqualSlices(usize, &.{ m, start, start + m, prompt.len }, cold.items);
    for ([_][]const u32{ &.{512}, &.{ 512, 0, 128 }, &.{ 1000, 4096 }, &.{64} }) |caps| {
        var ends: std.ArrayList(usize) = .empty;
        defer ends.deinit(t.allocator);
        try pass(prompt, &.{start}, caps, &ends);
        try t.expect(ends.items.len > cold.items.len); // the cap reached the pass
        var from: usize = 0;
        var landed: usize = 0;
        for (ends.items) |end| {
            const cold_cut = std.mem.indexOfScalar(usize, cold.items, end) != null;
            if (cold_cut) landed += 1 else try t.expect((end - from) % 128 == 0); // inside a cold chunk: on the grid
            from = end;
        }
        try t.expectEqual(cold.items.len, landed);
    }
    try marks();
    try policy();
}

/// A store mark on the 128 grid inside a cold chunk and one on a cold cut: a capped pass keeps only the cold one.
fn marks() !void {
    const Probe = struct {
        at: [8]u32 = undefined,
        n: usize = 0,
        fn kept(ctx: *anyopaque, _: *lanes.Stream, at: u32) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.at[p.n] = at;
            p.n += 1;
        }
    };
    const m = @import("cuda_engine.zig").grid_rows;
    const prompt = try t.allocator.alloc(u32, 2 * m + 100);
    defer t.allocator.free(prompt);
    @memset(prompt, 3);
    for ([_]u32{ 0, 512 }) |cap| {
        var e: Fake.Engine = .{};
        defer e.deinit();
        var f: Fake = .{ .e = &e };
        defer f.deinit();
        var probe: Probe = .{};
        const want = [_]u32{ 1024, m }; // 1024: a capped step ends there, but no pass resumes inside a cold chunk
        var s = try lanes.Stream.init(t.allocator, .{
            .id = "marks",
            .prompt = prompt,
            .max_new = 1,
            .reuse = .{ .hook = .{ .ptr = &probe, .at = Probe.kept }, .marks = &want },
        });
        defer s.deinit(t.allocator);
        while (!try prefill.step(&f, &s, cap)) {}
        if (cap > 0) try t.expect(std.mem.indexOfScalar(usize, e.rows.items, 512) != null); // the cap cut at 1024 too
        try t.expectEqualSlices(u32, &.{m}, probe.at[0..probe.n]);
    }
}

/// fcfs's TOKENS rows reach any family beside a decoder (capRows): Qwen cuts at TOKENS floored to 128 in cold chunks.
fn policy() !void {
    const m = @import("cuda_engine.zig").grid_rows;
    const prompt = try t.allocator.alloc(u32, 2 * m + 100);
    defer t.allocator.free(prompt);
    @memset(prompt, 3);
    var ends: std.ArrayList(usize) = .empty;
    defer ends.deinit(t.allocator);
    try pass(prompt, &.{}, &.{1000}, &ends); // TOKENS=1000: 896-row steps
    const want = [_]usize{ 896, 1792, 2688, 3584, m, m + 896, m + 1792, m + 2688, m + 3584, 2 * m, 2 * m + 100 };
    try t.expectEqualSlices(usize, &want, ends.items);
}

const ReadoutProbe = struct {
    opened: usize = 0,
    pieces: usize = 0,
    rows: usize = 0,

    fn open(ctx: *anyopaque, _: *const lanes.readout.Spec, _: []const u32) anyerror!*readout.Readout.State {
        const p: *@This() = @ptrCast(@alignCast(ctx));
        p.opened += 1;
        return @ptrCast(@alignCast(ctx));
    }

    fn consume(ctx: *anyopaque, _: *readout.Readout.State, _: u64, _: usize, count: usize, _: cuda.Stream) anyerror!void {
        const p: *@This() = @ptrCast(@alignCast(ctx));
        p.pieces += 1;
        p.rows += count;
    }

    fn finish(_: *anyopaque, _: *readout.Readout.State, _: []u16) anyerror!void {}

    fn close(_: *anyopaque, _: *readout.Readout.State) void {}
};

/// A text stream runs its whole pass and hits its mark; a readout stream runs its pieces and no whole pass.
pub fn whole() !void {
    const Hook = struct {
        calls: usize = 0,
        at: u32 = 0,
        fn kept(ctx: *anyopaque, _: *lanes.Stream, mark: u32) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.calls += 1;
            p.at = mark;
        }
    };
    var eng: Fake.Engine = .{};
    defer eng.deinit();
    var toks: [E.grid_rows + 8]u32 = undefined;
    for (&toks, 0..) |*x, i| x.* = @intCast(i % 7);
    var fake: Fake = .{ .e = &eng, .capacity = toks.len + 1 };
    defer fake.deinit();
    const keep = [_]u32{E.grid_rows};
    var hook: Hook = .{};
    var text = try lanes.Stream.init(t.allocator, .{ .id = "text", .prompt = &toks, .max_new = 1, .reuse = .{ .marks = &keep, .hook = .{ .ptr = &hook, .at = Hook.kept } } });
    defer text.deinit(t.allocator);
    try prefill.whole(&fake, &text);
    try t.expectEqual(@as(usize, 2), fake.e.whole_calls);
    try t.expectEqual(toks.len, fake.e.whole_rows);
    try t.expectEqual(@as(usize, 0), fake.e.piece_calls);
    try t.expectEqual(@as(usize, 1), hook.calls);
    try t.expectEqual(@as(u32, E.grid_rows), hook.at);
    try t.expectEqual(@as(u32, @intCast(toks.len)), text.fill_at.load(.monotonic));

    const spec: lanes.readout.Spec = .{ .question_spans = &.{}, .question_types = &.{}, .option_spans = &.{}, .option_question = &.{}, .logits = &.{} };
    var rtoks: [2 * readout.piece_rows]u32 = undefined;
    for (&rtoks, 0..) |*x, i| x.* = @intCast(i % 5);
    var probe: ReadoutProbe = .{};
    const vtable: readout.Readout.VTable = .{ .open = ReadoutProbe.open, .consume = ReadoutProbe.consume, .finish = ReadoutProbe.finish, .close = ReadoutProbe.close };
    const info: lanes.readout.Info = .{ .max_rows = E.grid_rows, .max_questions = 1, .max_options = 1 };
    fake.readout.readout = .{ .ctx = &probe, .info = info, .vtable = &vtable };
    var rd = try lanes.Stream.init(t.allocator, .{ .id = "readout", .prompt = &rtoks, .max_new = 0, .drafts = false, .readout = &spec });
    defer rd.deinit(t.allocator);
    const whole_calls = fake.e.whole_calls;
    try prefill.whole(&fake, &rd);
    try t.expectEqual(whole_calls, fake.e.whole_calls);
    try t.expectEqual(@as(usize, 2), fake.e.piece_calls);
    try t.expectEqual(rtoks.len, fake.e.piece_rows);
    try t.expectEqual(@as(usize, 1), probe.opened);
    try t.expectEqual(@as(usize, 2), probe.pieces);
    try t.expectEqual(rtoks.len, probe.rows);
    try t.expectEqual(@as(usize, 1), hook.calls);
    try t.expectEqual(@as(u32, @intCast(rtoks.len)), rd.fill_at.load(.monotonic));
}

test "Qwen whole prefill: a text stream runs its pass once and a readout only its pieces" {
    try whole();
}

/// A failed restore resets the cache under `try`: a reset error leaves opening instead of filling from row 0.
pub fn reset() !void {
    var eng: Fake.Engine = .{ .reset_fails = true };
    defer eng.deinit();
    var fake: Fake = .{ .e = &eng, .restore_ok = false };
    defer fake.deinit();
    var toks: [3 * E.grid_rows]u32 = @splat(3);
    var saved: u8 = 0;
    var s = try lanes.Stream.init(t.allocator, .{ .id = "reset", .prompt = &toks, .max_new = 1, .reuse = .{ .saved = @ptrCast(&saved), .at = @intCast(E.grid_rows) } });
    defer s.deinit(t.allocator);
    try t.expectError(error.FakeReset, prefill.step(&fake, &s, 0));
    try t.expectEqual(@as(usize, 0), eng.whole_calls + eng.piece_calls);
}

test "Qwen prefill opening: a failed reset propagates out of the opening" {
    try reset();
}

/// A 32K fill: every chunk but the last is unread, and a reader on the last layer keeps every chunk's rows.
fn unread() !void {
    const m = @import("cuda_engine.zig").grid_rows;
    const prompt = try t.allocator.alloc(u32, 8 * m);
    defer t.allocator.free(prompt);
    @memset(prompt, 3);
    const Reader = enum { none, tap, learning, mlp, pockets, int8 };
    for (std.enums.values(Reader)) |reader| {
        var e: Fake.Engine = .{};
        defer e.deinit();
        switch (reader) {
            .none => {},
            .tap => {
                e.taps[0] = 1; // the last layer's tap
                e.n_taps = 1;
            },
            .learning => e.learning = @ptrCast(&e),
            .mlp => e.mlp = @ptrCast(&e),
            .pockets => e.pockets.held = true,
            .int8 => e.int8.on = true,
        }
        var f: Fake = .{ .e = &e };
        defer f.deinit();
        var s = try lanes.Stream.init(t.allocator, .{ .id = "unread", .prompt = prompt, .max_new = 1 });
        defer s.deinit(t.allocator);
        while (!try prefill.step(&f, &s, 0)) {}
        try t.expectEqual(@as(usize, 8), e.keeps.items.len);
        for (e.keeps.items, 0..) |keep, i| {
            const want_none = reader == .none and i + 1 < e.keeps.items.len;
            if (want_none) try t.expect(keep == .none) else try t.expect(keep == .last);
        }
    }
}

test "Qwen stepped prefill: a chunk nothing reads stops its last layer at the keys" {
    try unread();
}

const forward = @import("cuda_forward.zig");
const engine = @import("cuda_engine.zig");
const geom = @import("cuda_geometry.zig");
const layer_defs = @import("cuda_layers.zig");
const Trace = @import("cuda_launch_trace.zig").Trace;

fn fnHandle(n: usize) @import("cuda").Function {
    return .{ .d = undefined, .handle = @ptrFromInt(n) };
}

test "Qwen stepped prefill: an unread chunk's last layer launches K/V, both head norms and RoPE, then stops" {
    var trace = Trace.init(t.allocator);
    defer trace.deinit();
    @import("cuda_launch_trace.zig").active = &trace;
    defer @import("cuda_launch_trace.zig").active = null;
    const bf: layer_defs.Proj = .{ .bf = .{ .w = 0, .n = 1, .k = 1 } };
    const attn: layer_defs.Attention = .{ .q = bf, .k = bf, .v = bf, .o = bf, .q_norm = 0, .k_norm = 0 };
    const mlp: layer_defs.Mlp = .{ .dense = .{ .gate = bf, .up = bf, .down = bf } };
    const one = layer_defs.Layer{ .input_norm = 0, .post_norm = 0, .mlp = mlp, .mixer = .{ .attention = attn } };
    var ls = [_]layer_defs.Layer{one};
    const g: geom.Geometry = .{
        .hidden = 64,
        .intermediate = 128,
        .layers = 1,
        .vocab = 16,
        .k_heads = 1,
        .v_heads = 1,
        .q_heads = 2,
        .kv_heads = 1,
        .eps = 1e-6,
        .tied = true,
        .context = 4096,
        .linear = @splat(false),
        .embeds = false,
    };
    var e: engine.Engine = undefined;
    e.gpa = t.allocator;
    e.g = g;
    e.layers = &ls;
    var schedule = g.schedule();
    e.steps = schedule.steps[0..schedule.len];
    e.fns = undefined;
    e.fns.head_norm = fnHandle(1);
    e.fns.head_norm_shift = fnHandle(2);
    e.fns.rope = fnHandle(3);
    e.fp8 = undefined;
    e.fp8.rope = fnHandle(3);
    e.kv8 = false;
    e.rope_table = 0;
    e.tables.ptr = 0;
    e.features = 0;
    e.int8 = .{};
    e.learning = null;
    e.mlp = null;
    e.pockets = .{ .gpa = t.allocator, .d = undefined, .hidden = 64 };
    e.taught = 0;
    e.n_taps = 0;
    e.x = 0;
    e.xs = 0;
    e.kraw = 0;
    e.vraw = 0;
    e.qraw = 0;
    e.qn = 0;
    e.kn = 0;
    e.y = 0;
    e.mix = 0;
    e.r = 0;
    var shape = engine.Engine.Shape.init(32, 1, false, false, 1);
    shape.unread = true;
    try forward.body(&e, shape);
    const want = [_]Trace.Tag{ .norm, .kv, .{ .launch = 1 }, .{ .launch = 1 }, .{ .launch = 3 } };
    try t.expectEqual(want.len, trace.tags.items.len);
    for (want, trace.tags.items) |w, got| try t.expect(std.meta.eql(w, got));
}

test "MTP suffix filtering covers whole and stepped prefill, including capped boundary cuts" {
    var marker: u8 = 0;
    const prompt = try t.allocator.alloc(u32, 8192);
    defer t.allocator.free(prompt);
    @memset(prompt, 7);

    var one_engine: Fake.Engine = .{};
    defer one_engine.deinit();
    var one_shot: Fake = .{ .e = &one_engine, .mtp = @ptrCast(&marker) };
    defer one_shot.deinit();
    var full = try lanes.Stream.init(t.allocator, .{ .id = "mtp-full", .prompt = prompt, .max_new = 1, .drafts = true });
    defer full.deinit(t.allocator);
    try prefill.whole(&one_shot, &full);
    try t.expectEqual(@as(usize, 2), one_engine.calls.items.len);
    try t.expectEqual(@as(usize, 4096), one_engine.calls.items[0].rows);
    try t.expectEqual(@as(usize, 4096), one_engine.calls.items[1].rows);
    try t.expectEqual(Fake.Engine.PromptTapMode.none, one_engine.calls.items[0].mode);
    try t.expectEqual(Fake.Engine.PromptTapMode.mtp, one_engine.calls.items[1].mode);
    try t.expectEqual(@as(?usize, 6143), one_engine.calls.items[0].tap_from);
    try t.expectEqual(@as(?usize, 6143), one_engine.calls.items[1].tap_from);

    var step_engine: Fake.Engine = .{};
    defer step_engine.deinit();
    var stepped: Fake = .{ .e = &step_engine, .mtp = @ptrCast(&marker) };
    defer stepped.deinit();
    var partial = try lanes.Stream.init(t.allocator, .{ .id = "mtp-stepped", .prompt = prompt, .max_new = 1, .drafts = true });
    defer partial.deinit(t.allocator);
    while (!try prefill.step(&stepped, &partial, 4096)) {}
    try t.expectEqual(@as(usize, 3), step_engine.calls.items.len);
    try t.expectEqual(@as(usize, 4096), step_engine.calls.items[0].rows);
    try t.expectEqual(@as(usize, 2047), step_engine.calls.items[1].rows);
    try t.expectEqual(@as(usize, 2049), step_engine.calls.items[2].rows);
    for (step_engine.calls.items[0..2]) |call| try t.expectEqual(Fake.Engine.PromptTapMode.none, call.mode);
    try t.expectEqual(Fake.Engine.PromptTapMode.mtp, step_engine.calls.items[2].mode);
    for (step_engine.calls.items) |call| try t.expectEqual(@as(?usize, 6143), call.tap_from);

    var capped_engine: Fake.Engine = .{};
    defer capped_engine.deinit();
    var capped_fake: Fake = .{ .e = &capped_engine, .mtp = @ptrCast(&marker) };
    defer capped_fake.deinit();
    var capped_stream = try lanes.Stream.init(t.allocator, .{ .id = "mtp-capped", .prompt = prompt, .max_new = 1, .drafts = true });
    defer capped_stream.deinit(t.allocator);
    while (!try prefill.step(&capped_fake, &capped_stream, 512)) {}
    var at: usize = 0;
    var saw_boundary = false;
    for (capped_engine.calls.items) |call| {
        at += call.rows;
        if (at < 6143) {
            try t.expectEqual(Fake.Engine.PromptTapMode.none, call.mode);
            try t.expect(call.rows <= 512);
        } else if (at == 6143) {
            saw_boundary = true;
            try t.expectEqual(Fake.Engine.PromptTapMode.none, call.mode);
        } else {
            try t.expectEqual(Fake.Engine.PromptTapMode.mtp, call.mode);
            try t.expect(call.rows <= 512);
        }
    }
    try t.expect(saw_boundary);
    try t.expectEqual(@as(usize, 8192), at);

    var no_draft_engine: Fake.Engine = .{};
    defer no_draft_engine.deinit();
    var no_drafts: Fake = .{ .e = &no_draft_engine, .mtp = @ptrCast(&marker) };
    defer no_drafts.deinit();
    var target_only = try lanes.Stream.init(t.allocator, .{ .id = "mtp-attached-no-drafts", .prompt = prompt, .max_new = 1, .drafts = false });
    defer target_only.deinit(t.allocator);
    try prefill.whole(&no_drafts, &target_only);
    try t.expectEqual(@as(usize, 2), no_draft_engine.calls.items.len);
    for (no_draft_engine.calls.items) |call| {
        try t.expectEqual(Fake.Engine.PromptTapMode.none, call.mode);
        try t.expectEqual(@as(?usize, 8192), call.tap_from);
    }
}

test "MTP suffix filtering is disabled for chunked, resumed, and reuse-marked prefill" {
    var marker: u8 = 0;
    const prompt = try t.allocator.alloc(u32, 8192);
    defer t.allocator.free(prompt);
    @memset(prompt, 7);

    var chunk_engine: Fake.Engine = .{};
    defer chunk_engine.deinit();
    var chunked: Fake = .{ .e = &chunk_engine, .mtp = @ptrCast(&marker) };
    defer chunked.deinit();
    var chunks = try lanes.Stream.init(t.allocator, .{ .id = "mtp-request-chunks", .prompt = prompt, .max_new = 1, .drafts = true, .chunks = &.{4096} });
    defer chunks.deinit(t.allocator);
    while (!try prefill.step(&chunked, &chunks, 4096)) {}
    try t.expectEqual(@as(usize, 2), chunk_engine.calls.items.len);
    for (chunk_engine.calls.items) |call| {
        try t.expectEqual(Fake.Engine.PromptTapMode.mtp, call.mode);
        try t.expectEqual(@as(?usize, null), call.tap_from);
    }

    var reuse_engine: Fake.Engine = .{};
    defer reuse_engine.deinit();
    var reuse_fake: Fake = .{ .e = &reuse_engine, .mtp = @ptrCast(&marker) };
    defer reuse_fake.deinit();
    var marked = try lanes.Stream.init(t.allocator, .{ .id = "mtp-reuse-mark", .prompt = prompt, .max_new = 1, .drafts = true, .reuse = .{ .marks = &.{4096} } });
    defer marked.deinit(t.allocator);
    while (!try prefill.step(&reuse_fake, &marked, 4096)) {}
    try t.expectEqual(@as(usize, 2), reuse_engine.calls.items.len);
    for (reuse_engine.calls.items) |call| {
        try t.expectEqual(Fake.Engine.PromptTapMode.mtp, call.mode);
        try t.expectEqual(@as(?usize, null), call.tap_from);
    }

    var resumed_engine: Fake.Engine = .{};
    defer resumed_engine.deinit();
    var resumed_fake: Fake = .{ .e = &resumed_engine, .mtp = @ptrCast(&marker) };
    defer resumed_fake.deinit();
    var saved: u8 = 0;
    var resumed = try lanes.Stream.init(t.allocator, .{ .id = "mtp-resumed", .prompt = prompt, .max_new = 1, .drafts = true, .reuse = .{ .saved = @ptrCast(&saved), .at = 4096 } });
    defer resumed.deinit(t.allocator);
    try t.expect(try prefill.step(&resumed_fake, &resumed, 4096));
    try t.expectEqual(@as(usize, 1), resumed_engine.calls.items.len);
    try t.expectEqual(@as(usize, 4096), resumed_engine.calls.items[0].rows);
    try t.expectEqual(Fake.Engine.PromptTapMode.mtp, resumed_engine.calls.items[0].mode);
    try t.expectEqual(@as(?usize, null), resumed_engine.calls.items[0].tap_from);
}

test {
    _ = @import("cuda_prefill_page_grid_test.zig");
}
