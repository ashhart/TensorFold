//! The MTP head's prompt passes on nonzero weights against #6409's (`prompt_readout`): same state, drafts, replies.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const cfg = @import("config.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const B = n.B;
const Tensor = n.Tensor;

/// The numeric instrument; the routed fixture's packed experts add nothing (as engine_test's G).
const G = struct {
    pub const Storage = B;
    pub const kind = n.G.kind;
    pub const projection_rows = @import("core").weight_only.max_rows;
    inner: n.G,
    submits: usize = 0,
    projects: usize = 0,
    fn zero(x: Tensor) !void {
        @memset(x.buffer[x.offset..][0..try x.bytes()], 0);
    }
    pub fn deinitDrained(g: *G) void {
        g.inner.deinitDrained();
    }
    pub fn usesTfp6(_: std.mem.Allocator, _: std.Io, _: []const u8) bool {
        return true;
    }
    pub fn tfp6Bytes(_: anytype, _: std.mem.Allocator, _: std.Io, _: []const u8, _: *const cfg.Config, _: usize, _: *cfg.Problem) !usize {
        return 0;
    }
    pub fn loadTfp6(_: *G, _: std.mem.Allocator, _: std.Io, _: []const u8, _: usize, _: usize, _: *cfg.Problem) !void {}
    pub fn sharedExpertForward(_: *G, _: usize, _: Tensor, _: Tensor, out: Tensor) !void {
        try zero(out);
    }
    pub fn expertsForward(_: *G, _: usize, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, y: Tensor) !void {
        try zero(y);
    }
    pub fn begin(g: *G) !void {
        try g.inner.begin();
    }
    pub fn submit(g: *G) !void {
        g.submits += 1;
        try g.inner.submit();
    }
    pub fn discard(g: *G) void {
        g.inner.discard();
    }
    pub fn project(g: *G, w: n.Model.Matrix, x: Tensor, y: Tensor) !void {
        g.projects += 1;
        try g.inner.project(w, x, y);
    }
    pub fn supportsFusedArgmax(g: *const G, w: n.Model.Matrix) bool {
        return g.inner.supportsFusedArgmax(w);
    }
    pub fn projectArgmax(g: *G, s: *n.Scratch, w: n.Model.Matrix, x: Tensor, output: B.Buffer, offset: usize) !void {
        try g.inner.projectArgmax(s, w, x, output, offset);
    }
    pub fn hcNorm(g: *G, w: n.Model.Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
        try g.inner.hcNorm(w, x, sums, y, eps);
    }
    pub fn hcActivation(g: *G, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
        try g.inner.hcActivation(x, y, streams, injection);
    }
    pub fn hcMix(g: *G, up: Tensor, x: Tensor, y: Tensor, z: Tensor) !void {
        try g.inner.hcMix(up, x, y, z);
    }
    pub fn writeback(g: *G, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
        try g.inner.writeback(x, branch, injection, y);
    }
    pub fn swiglu(g: *G, gate: Tensor, up: Tensor, y: Tensor) !void {
        try g.inner.swiglu(gate, up, y);
    }
    pub fn delta(g: *G, w: n.Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, z: Tensor) !void {
        try g.inner.delta(w, state, layer, x, y, z);
    }
    /// Run the full numeric reference with dummy queries. Only the state of these rows survives.
    pub fn cacheIndexed(g: *G, s: *n.Scratch, w: n.Model.Indexed, state: anytype, x: Tensor) !void {
        const c = g.inner.c;
        const width = c.heads * c.head_dim;
        try t.expectEqual(2 * c.kv_heads * c.head_dim + (c.index_heads + 1) * c.index_dim, x.width);
        const full = try s.take(x.rows, 2 * width + x.width, .bf16);
        for (0..x.rows) |r| {
            @memset(n.row(full, r)[0 .. 2 * width], 0);
            @memcpy(n.row(full, r)[2 * width ..], n.row(x, r));
        }
        try g.inner.indexed(s, w, state, 0, full, try s.take(x.rows, width, .bf16));
    }
    pub fn indexed(g: *G, s: *n.Scratch, w: n.Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor) !void {
        try g.inner.indexed(s, w, state, layer, x, y);
    }
    pub fn ple(g: *G, s: *n.Scratch, w: n.Model.Ple, state: anytype, layer: usize, p: Tensor, h: Tensor, gated: Tensor, normed: Tensor, z: Tensor) !void {
        try g.inner.ple(s, w, state, layer, p, h, gated, normed, z);
    }
};
const Loader = struct {
    pub fn load(_: Loader, _: std.mem.Allocator, b: *B, c: *const cfg.Config, _: *cfg.Problem) !G {
        return .{ .inner = .{ .b = b, .c = c } };
    }
};
const E = @import("engine.zig").Engine(G);
/// The target picks 0 except where position % 7 is 3: some drafts land, some do not; sampled rows draw by key.
const D = struct {
    rows: usize = 16,
    out: [256]u32 = @splat(0),
    pub const bytes = @import("drafted_lanes_test.zig").D.bytes;
    pub fn deinitDrained(_: *D) void {}
    pub fn draw(d: *D, x: E.Tensor, off: usize, positions: []const u64, sampling: ?L.Sampling, _: []const u32) !void {
        try t.expectEqual(x.rows, positions.len);
        const seed = if (sampling) |s| if (s.temperature > 0) s.seed else null else null;
        for (positions, 0..) |position, r| d.out[off / 4 + r] = if (seed) |k| @intCast(1 + (k +% position *% 5) % 13) else if (position % 7 == 3) 9 else 0;
    }
    pub fn read(d: *D, off: usize, out: []u32) !void {
        @memcpy(out, d.out[off / 4 ..][0..out.len]);
    }
};
const A = @import("lanes_adapter.zig").Adapter(E, D, L);
const M = @import("mtp_drafter.zig").Drafter(E, A, L);

/// Passes every call to the head and hashes the drafts it hands the target, in order.
const Record = struct {
    inner: L.drafter.Drafter,
    spans: std.hash.Wyhash = .init(0),
    prefix_calls: usize = 0,
    hash: std.hash.Wyhash = .init(0),
    drafts: usize = 0,
    fn of(p: *anyopaque) *Record {
        return @ptrCast(@alignCast(p));
    }
    fn taps(p: *anyopaque) []const u32 {
        return of(p).inner.vtable.taps(of(p).inner.ptr);
    }
    fn facts(p: *anyopaque) L.drafter.Facts {
        return of(p).inner.vtable.facts(of(p).inner.ptr);
    }
    fn open(p: *anyopaque, s: *L.Stream) !void {
        return of(p).inner.vtable.open(of(p).inner.ptr, s);
    }
    fn absorb(p: *anyopaque, items: []const L.drafter.Absorb) !void {
        const r = of(p);
        for (items) |item| if (item.prompt) {
            r.prefix_calls += 1;
            r.spans.update(std.mem.asBytes(&[2]u64{ item.start, item.features.rows }));
        };
        return r.inner.vtable.absorb(r.inner.ptr, items);
    }
    fn hold(p: *anyopaque, items: []const L.drafter.Hold) !void {
        return of(p).inner.vtable.hold(of(p).inner.ptr, items);
    }
    fn held(p: *anyopaque, streams: []const *L.Stream, out: []const []u32) !void {
        const r = of(p);
        try r.inner.vtable.held(r.inner.ptr, streams, out);
        for (out) |o| {
            r.hash.update(std.mem.sliceAsBytes(o));
            r.drafts += o.len;
        }
    }
    fn release(p: *anyopaque, s: *L.Stream) void {
        of(p).inner.vtable.release(of(p).inner.ptr, s);
    }
    fn drafter(r: *Record) L.drafter.Drafter {
        return .{ .kind = r.inner.kind, .ptr = r, .vtable = &.{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .held = held, .release = release } };
    }
};

const Pack = struct {
    tmp: t.TmpDir,
    mem: std.heap.ArenaAllocator,
    path: []const u8,
    fn open() !Pack {
        var mem: std.heap.ArenaAllocator = .init(a);
        errdefer mem.deinit();
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const text = try @import("mtp_fixture.zig").native(mem.allocator(), "\"mtp_num_hidden_layers\": 1");
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, text, &p);
        defer c.deinit();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
        try @import("reader_fixture.zig").writeRoutedValues(tmp.dir, t.io, mem.allocator(), &c, true, true);
        return .{ .tmp = tmp, .mem = mem, .path = try std.fmt.allocPrint(mem.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path}) };
    }
    fn close(k: *Pack) void {
        k.tmp.cleanup();
        k.mem.deinit();
    }
};

const Case = struct { streams: usize = 1, len: usize, absorb_rows: usize, depth: u32 = 4, cancel: bool = false, early: bool = false, marks: []const u32 = &.{} };
/// What one run leaves: each stream's head cache and target feature ring after its prompt, drafts, replies, counts.
const Run = struct {
    state: [4]u64 = @splat(0),
    rows: [4]u64 = @splat(0),
    after: [4]u64 = @splat(0), // the head's cache and last row after the run
    drafts: u64 = 0,
    spans: u64 = 0,
    replies: u64 = 0,
    drafted: usize = 0,
    prompt_reads: usize = 0,
    prompt_copies: usize = 0,
    prompt_submits: usize = 0,
    passes: u64 = 0,
    skips: u64 = 0,
};

fn promptOf(buf: []u32, len: usize, salt: usize) []const u32 {
    for (buf[0..len], 0..) |*x, i| x.* = @intCast((i * 7 + 3 + salt) % 31 + 1);
    return buf[0..len];
}
fn laneOf(e: *E, adapter: *A, s: *L.Stream) !usize {
    const slot = (try adapter.find(s)).slot.?;
    return (@intFromPtr(slot) - @intFromPtr(e.slots.ptr)) / @sizeOf(E.Slot);
}
fn digest(parts: []const []const u8) u64 {
    var h: std.hash.Wyhash = .init(0);
    for (parts) |part| h.update(part);
    return h.final();
}

const Handoff = struct {
    head: *M,
    record: *Record,
    prefix_calls: usize = 0,
    stream: *L.Stream,
    calls: usize = 0,
    tokens: usize = 0,
    passes: u64 = 0,
    fn sent(ptr: *anyopaque) void {
        const h: *@This() = @ptrCast(@alignCast(ptr));
        h.calls += 1;
        h.prefix_calls = h.record.prefix_calls;
        h.tokens = h.stream.emitted().len;
        h.passes = h.head.prompt_passes;
    }
};

fn run(pack: *const Pack, case: Case, reference: bool) !Run {
    var p: cfg.Problem = .{};
    var b: B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = case.streams, .budget = std.math.maxInt(u64) }, &p, Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try M.load(a, e, &adapter, case.depth, case.absorb_rows, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    head.prompt_readout = reference;
    for (head.lanes) |*l| {
        @memset(l.state.buffer, 0);
        @memset(l.last, 0);
    }
    var record: Record = .{ .inner = head.drafter() };
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), record.drafter());
    defer wrap.deinit();
    if (case.early) wrap.defer_prompt_rows = e.o.window;
    var config = try L.Config.init(a, wrap.facts(adapter.facts()), 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &config, wrap.backend(), clock.clock());
    defer core.deinit();
    var bufs: [5][64]u32 = undefined;
    var ss: [4]L.Stream = undefined;
    for (ss[0..case.streams], 0..) |*s, i| s.* = try L.Stream.init(a, .{ .id = "abcd"[i..][0..1], .prompt = promptOf(&bufs[i], case.len, i), .max_new = 12, .drafts = true, .reuse = .{ .marks = case.marks } });
    defer for (ss[0..case.streams]) |*s| s.deinit(a);
    const stepped = wrap.backend();
    if (case.cancel) {
        // A stream stopped after two prompt steps leaves its slot to the next; nothing it absorbed may leak.
        var gone = try L.Stream.init(a, .{ .id = "x", .prompt = promptOf(&bufs[4], case.len, 9), .max_new = 12, .drafts = true, .reuse = .{ .marks = case.marks } });
        defer gone.deinit(a);
        for (0..2) |_| try t.expect(!try stepped.vtable.prefill_step.?(stepped.ptr, &gone, 0));
        try stepped.vtable.cancel_prefill.?(stepped.ptr, &gone);
        stepped.release(&gone);
    }
    var out: Run = .{};
    const reads = b.reads;
    const copies = b.copies;
    const submits = e.gpu.submits;
    const passes = head.prompt_passes;
    const skips = head.prompt_skips;
    for (ss[0..case.streams]) |*s| {
        var first = true;
        var h: Handoff = .{ .head = head, .record = &record, .stream = s };
        const calls = record.prefix_calls;
        const before = head.prompt_passes;
        while (!try core.fillStreamCommitted(s, first, .{ .ptr = &h, .call = Handoff.sent }, 0)) first = false;
        if (case.early) {
            try t.expectEqual(1, h.calls);
            try t.expectEqual(1, h.tokens);
            if (case.len <= e.o.window + 1 and case.marks.len <= 1) {
                try t.expectEqual(before, h.passes);
                try t.expectEqual(calls, h.prefix_calls);
            }
            try t.expect(h.passes < head.prompt_passes);
        }
    }
    out.prompt_reads = b.reads - reads;
    out.prompt_copies = b.copies - copies;
    out.prompt_submits = e.gpu.submits - submits;
    out.passes = head.prompt_passes - passes;
    out.skips = head.prompt_skips - skips;
    for (ss[0..case.streams], 0..) |*s, i| {
        const lane = &head.lanes[try laneOf(e, &adapter, s)];
        const slot = (try adapter.find(s)).slot.?;
        const pos = std.mem.asBytes(&[3]usize{ lane.state.pos, @intCast(lane.shift), lane.pend.rows });
        out.state[i] = digest(&.{ lane.state.buffer, pos });
        out.rows[i] = digest(&.{ slot.rows.?, std.mem.asBytes(&slot.rows_end) });
    }
    while (core.activeCount() > 0) try core.step();
    var replies: std.hash.Wyhash = .init(0);
    for (ss[0..case.streams], 0..) |*s, i| {
        replies.update(std.mem.sliceAsBytes(s.emitted()));
        out.drafted += s.drafted;
        out.after[i] = digest(&.{ head.lanes[i].state.buffer, head.lanes[i].last });
    }
    out.replies = replies.final();
    out.drafts = record.hash.final();
    out.spans = record.spans.final();
    return out;
}

/// Ours against #6409's on the same case: everything the head keeps or proposes is equal.
fn same(pack: *const Pack, case: Case) !Run {
    const old = try run(pack, case, true);
    const new = try run(pack, case, false);
    try t.expectEqualSlices(u64, &old.state, &new.state);
    try t.expectEqualSlices(u64, &old.rows, &new.rows);
    try t.expectEqualSlices(u64, &old.after, &new.after);
    try t.expectEqual(old.drafts, new.drafts);
    try t.expectEqual(old.replies, new.replies);
    try t.expectEqual(old.passes, new.passes);
    try t.expect(new.drafted > 0 and old.skips == 0);
    // each skipped MLP saves 1 packed router/gate read, 1 packed experts/shared read, and 2 submits
    try t.expectEqual(old.prompt_reads - new.prompt_reads, new.skips * 2);
    try t.expectEqual(old.prompt_submits - new.prompt_submits, new.skips * 2);
    return new;
}

test "Qwen4 MTP prompt: head cache, feature ring, drafts and replies equal #6409's, shorter/equal/longer than a window" {
    var pack = try Pack.open();
    defer pack.close();
    // 12-row passes: a 20-row ring, so passes wrap its end (two pieces)
    for ([_]usize{ 5, 8, 9, 24, 40 }) |len| for ([_]usize{ 8, 12, 64 }) |rows| for ([_]usize{ 1, 4 }) |streams| {
        const got = try same(&pack, .{ .streams = streams, .len = len, .absorb_rows = rows });
        // only each stream's pass ending at row len - 1 finishes its MLP; every pass before it skips
        try t.expectEqual(got.passes - streams, got.skips);
    };
}

test "Qwen4 MTP prompt: drafts equal #6409's at depths 1-4, and after a stream cancelled mid-prompt" {
    var pack = try Pack.open();
    defer pack.close();
    for (1..5) |depth| for ([_]usize{ 1, 4 }) |streams| {
        _ = try same(&pack, .{ .streams = streams, .len = 40, .absorb_rows = 64, .depth = @intCast(depth) });
    };
    for ([_]usize{ 8, 64 }) |rows| _ = try same(&pack, .{ .len = 40, .absorb_rows = rows, .cancel = true });
}

test "Qwen4 MTP prompt: a 40-row prompt pass copies its ring rows in at most two pieces" {
    var pack = try Pack.open();
    defer pack.close();
    const old = try run(&pack, .{ .len = 40, .absorb_rows = 64 }, true);
    const new = try run(&pack, .{ .len = 40, .absorb_rows = 64 }, false);
    // rows 0-38, then row 39 alone: #6409 copied the 39 one by one and the last out; the target's copies are equal
    try t.expectEqual(@as(u64, 2), new.passes);
    try t.expectEqual(@as(u64, 1), new.skips);
    // Omitting the unused queries also saves one pack copy per row.
    try t.expectEqual(old.prompt_copies - 39 - 39, new.prompt_copies);
}

const Fused = struct { calls: usize, drafts: u64, replies: u64, drafted: u64, accepted: u64 };
fn fusedRun(pack: *const Pack, sampling: ?L.Sampling, fused: bool) !Fused {
    var p: cfg.Problem = .{};
    var b: B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, Loader{});
    defer e.close() catch unreachable;
    e.gpu.inner.fused_argmax = fused;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try M.load(a, e, &adapter, 3, 64, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    var record: Record = .{ .inner = head.drafter() };
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), record.drafter());
    defer wrap.deinit();
    var config = try L.Config.init(a, wrap.facts(adapter.facts()), 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &config, wrap.backend(), clock.clock());
    defer core.deinit();
    var buf: [64]u32 = undefined;
    var s = try L.Stream.init(a, .{ .id = "s", .prompt = promptOf(&buf, 24, 0), .max_new = 12, .drafts = true, .sampling = sampling });
    defer s.deinit(a);
    try core.addStream(&s);
    while (core.activeCount() > 0) try core.step();
    return .{ .calls = e.gpu.inner.fused_calls, .drafts = record.hash.final(), .replies = digest(&.{std.mem.sliceAsBytes(s.emitted())}), .drafted = s.drafted, .accepted = s.accepted };
}

test "Qwen4 MTP sampled drafts: nonzero weights take the fused argmax for greedy and temperature-0 holds only" {
    var pack = try Pack.open();
    defer pack.close();
    const zero_t: L.Sampling = .{ .seed = 7, .temperature = 0, .top_k = 0, .top_p = 1 };
    const greedy = try fusedRun(&pack, null, false);
    try t.expectEqual(@as(usize, 0), greedy.calls);
    for ([_]?L.Sampling{ null, zero_t }) |s| {
        const fused = try fusedRun(&pack, s, true);
        try t.expect(fused.calls > 0 and fused.drafted > 0);
        try t.expectEqual(greedy.drafts, fused.drafts);
        try t.expectEqual(greedy.replies, fused.replies);
    }
    const sampled: L.Sampling = .{ .seed = 7, .temperature = 0.8, .top_k = 0, .top_p = 1 };
    const plain = try fusedRun(&pack, sampled, false);
    const fused = try fusedRun(&pack, sampled, true);
    try t.expectEqual(@as(usize, 0), fused.calls);
    try t.expectEqual(plain.drafts, fused.drafts);
    try t.expectEqual(plain.replies, fused.replies);
    try t.expect(fused.drafted > 0 and fused.accepted + 3 >= fused.drafted);
}

test "Qwen4 MTP prompt: handing off token one before the head preserves passes, ring, state and proposals" {
    var pack = try Pack.open();
    defer pack.close();
    for ([_]usize{ 1, 5, 8, 9, 24, 40 }) |len| for ([_]usize{ 8, 12, 64 }) |rows| {
        var c: Case = .{ .len = len, .absorb_rows = rows, .streams = 2, .cancel = len > 16 };
        const baseline = try run(&pack, c, false);
        c.early = true;
        try t.expectEqualDeep(baseline, try run(&pack, c, false));
    };
}

test "Qwen4 MTP prompt: cache cuts keep their absorb boundaries after the first token" {
    var pack = try Pack.open();
    defer pack.close();
    for ([_]Case{
        .{ .len = 8, .absorb_rows = 8, .marks = &.{5} },
        .{ .len = 8, .absorb_rows = 12, .marks = &.{6} },
        .{ .len = 8, .absorb_rows = 8, .marks = &.{ 2, 5, 7 } },
        .{ .len = 24, .absorb_rows = 12, .marks = &.{ 17, 21 }, .cancel = true },
    }) |case| {
        const baseline = try run(&pack, case, false);
        var early = case;
        early.early = true;
        try t.expectEqualDeep(baseline, try run(&pack, early, false));
    }
}

test "Qwen4 MTP prompt: a warm pass saves the target without writing the draft ring" {
    var pack = try Pack.open();
    defer pack.close();
    var p: cfg.Problem = .{};
    var b: B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try M.load(a, e, &adapter, 1, 8, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), head.drafter());
    defer wrap.deinit();
    const be = wrap.backend();
    var hooks: @import("lane_snapshots.zig").Hooks(A, @import("core").api.prompt_cache) = .{ .adapter = &adapter };
    defer hooks.reclaimDrained();
    const cache = hooks.snapshots();
    var buf: [16]u32 = undefined;
    const ids = promptOf(&buf, 16, 0);
    const slot = &e.slots[0];
    @memset(slot.rows.?, 0xa5);
    var warm = try L.Stream.init(a, .{ .id = "warm", .prompt = ids[0..12], .max_new = 0, .drafts = true });
    defer warm.deinit(a);
    const saved = blk: {
        try be.prefill(&warm);
        defer be.release(&warm);
        try t.expectEqual(0, slot.rows_end);
        for (slot.rows.?) |byte| try t.expectEqual(0xa5, byte);
        try t.expect(slot.has_logits);
        break :blk try cache.vtable.save(cache.ptr, &warm, 12);
    };
    defer cache.vtable.drop(cache.ptr, saved);
    var next = try L.Stream.init(a, .{ .id = "next", .prompt = ids, .max_new = 4, .drafts = true, .reuse = .{ .saved = saved, .at = 12 } });
    defer next.deinit(a);
    try be.prefill(&next);
    defer be.release(&next);
    try t.expectEqual(12, next.cached);
    try t.expectEqual(ids.len, slot.rows_end);
    try t.expect(head.prompt_passes > 0);
}
