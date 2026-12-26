//! The DFlash2 drafter in front of the actual Qwen4 adapter and a nonzero host target: replies equal plain ones.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const E = @import("engine.zig").Engine(n.G);
const D = @import("numeric_lanes_test.zig").D;
const A = @import("lanes_adapter.zig").Adapter(E, D, L);
const op = @import("qwen27_dflash").operators;
const ck = @import("qwen27_dflash").checkpoint;
const dcfg = @import("qwen27_dflash").config;
const fixtures = @import("qwen27_dflash").fixtures;
const Drafter = @import("dflash2_drafter.zig").Drafter(L);
const Source = @import("dflash2_drafter.zig").Source(L);
const HK = @import("dflash2_host_kernels.zig").Kernels(n.B);
/// A platform whose draft kernels are the host ones: the serving path `--drafter` takes on CUDA, on the numeric target.
pub const Platform = struct {
    pub const DraftKernels = HK;
    b: *n.B,
    pub fn draftKernels(p: *Platform, mem: std.mem.Allocator) !*HK {
        const k = try mem.create(HK);
        k.* = .{ .a = mem, .b = p.b };
        return k;
    }
};
pub const Serve = @import("dflash2_serve.zig").Serve(Platform, E, A, L);

/// A toy DFlash2 draft bound to the two-layer test target: hidden 256, vocabulary 32, taps 0 and 1.
pub fn draftConfig() dcfg.Config {
    var c = fixtures.toy;
    c.hidden = 256;
    c.vocab = 32;
    c.mask = 31;
    c.target_layers = 2;
    c.taps = .{ 0, 1, 0, 0, 0, 0, 0, 0 };
    c.tap_count = 2;
    return c;
}

/// Shape-checked operators that draft the plain reply's token where the pattern marks a position, else a wrong one.
pub const Ops = struct {
    handle: u64 = 1,
    want: []const u32 = &.{},
    pattern: u32 = 0,
    end: u64 = 0,
    appends: usize = 0,
    first: ?u64 = null, // layer 0's appended rows: the first position, the most at once, and how many
    most: usize = 0,
    rows: usize = 0,
    fn of(p: *anyopaque) *Ops {
        return @ptrCast(@alignCast(p));
    }
    fn view(p: *anyopaque, rows: u32, width: u32) op.View {
        of(p).handle += 1;
        return .{ .handle = of(p).handle, .rows = rows, .width = width, .stride = width, .dtype = .bf16 };
    }
    fn begin(p: *anyopaque) !u64 {
        of(p).handle += 1;
        return of(p).handle;
    }
    fn release(_: *anyopaque, _: u64) void {}
    fn project(p: *anyopaque, _: u64, x: op.View, w: ck.Tensor, _: op.Mode) !op.View {
        return view(p, x.rows, @intCast(w.shape[0]));
    }
    fn same(p: *anyopaque, _: u64, x: op.View, _: anytype) !op.View {
        return view(p, x.rows, x.width);
    }
    fn norm(p: *anyopaque, f: u64, x: op.View, s: op.Norm) !op.View {
        return same(p, f, x, s);
    }
    fn conv(p: *anyopaque, f: u64, x: op.View, s: op.Conv) !op.View {
        return same(p, f, x, s);
    }
    fn rope(p: *anyopaque, f: u64, x: op.View, s: op.Rotary) !op.View {
        return same(p, f, x, s);
    }
    fn embed(p: *anyopaque, _: u64, _: ck.Linear, ids: []const u32) !op.View {
        return view(p, @intCast(ids.len), draftConfig().hidden);
    }
    fn attention(p: *anyopaque, _: u64, s: op.Attention) !op.View {
        of(p).end = s.context.end;
        return view(p, s.query.rows, s.config.qWidth());
    }
    fn swiglu(p: *anyopaque, _: u64, x: op.View, _: op.View) !op.View {
        return view(p, x.rows, x.width);
    }
    fn mask(p: *anyopaque, _: u64, x: op.View, _: u32, count: u32) !op.View {
        return view(p, count, x.width);
    }
    fn head(p: *anyopaque, _: u64, x: op.View) !op.Head {
        return .{ .logits = view(p, x.rows, draftConfig().vocab) };
    }
    /// Row d drafts position end + 1 + d: the plain reply's token there if the pattern marks it, else a wrong one.
    fn lattice(p: *anyopaque, _: u64, _: op.Head, projected: op.View, c: dcfg.Config) !op.Lattice {
        const o = of(p);
        const rows: usize = projected.rows;
        const ids = try a.alloc(u32, rows * c.topk);
        errdefer a.free(ids);
        const unary = try a.alloc(f32, ids.len);
        errdefer a.free(unary);
        const hp = try a.alloc(f32, rows * c.rank);
        @memset(hp, 0);
        for (0..rows) |d| {
            const at = o.end + 1 + d;
            const right: u32 = if (at < o.want.len) o.want[at] else 0;
            const marked = (o.pattern >> @intCast(at % 31)) & 1 == 1;
            ids[d * 2] = if (marked) right else (right + 1) % c.vocab;
            ids[d * 2 + 1] = (right + 2) % c.vocab;
            unary[d * 2] = 1;
            unary[d * 2 + 1] = 0;
        }
        return .{ .gpa = a, .depth = @intCast(rows), .topk = c.topk, .rank = c.rank, .candidates = ids, .unary = unary, .projected = hp };
    }
    fn lattices(_: *anyopaque, _: u64, _: op.Head, _: op.View, _: dcfg.Config, _: u32, _: []op.Lattice) !void {
        return error.NotBatched;
    }
    fn contextBegin(_: *anyopaque, _: op.Context) !u64 {
        return 1;
    }
    fn append(p: *anyopaque, _: u64, _: u64, layer: u32, _: op.View, _: op.View, positions: []const u64) !void {
        const o = of(p);
        o.appends += 1;
        if (layer != 0) return;
        if (o.first == null) o.first = positions[0];
        o.most = @max(o.most, positions.len);
        o.rows += positions.len;
    }
    fn commit(_: *anyopaque, _: u64, _: u64, _: op.Context) !void {}
    fn abort(_: *anyopaque, _: u64) void {}
    fn streamAppend(_: *anyopaque, _: u64, _: u32, _: u32, _: op.View, _: op.View, _: []const u64) !void {
        return error.NotBatched;
    }
    pub fn ops(o: *Ops) op.Ops {
        return .{ .ptr = o, .vtable = &.{ .begin = begin, .release = release, .project = project, .norm = norm, .embed = embed, .conv = conv, .rope = rope, .attention = attention, .swiglu = swiglu, .mask_rows = mask, .head = head, .lattice = lattice, .lattices = lattices, .context_begin = contextBegin, .context_append = append, .context_commit = commit, .context_stage = commit, .context_abort = abort, .stream_append = streamAppend } };
    }
};

/// The engine's tap ring read back per absorb: each stream's rows by position, to compare across runs.
pub const Taps = struct {
    adapter: *A,
    rows: std.AutoHashMapUnmanaged(struct { usize, u64 }, []u8) = .empty,
    compared: usize = 0, // rows a later run read again, each equal to the first read
    accepted: u64 = 0, // the last run's accepted drafts
    digest: u64 = 0, // the last real run's lattices, hashed
    streams: []L.Stream = &.{},
    fn of(p: *anyopaque) *Taps {
        return @ptrCast(@alignCast(p));
    }
    fn index(x: *Taps, s: *L.Stream) usize {
        return (@intFromPtr(s) - @intFromPtr(x.streams.ptr)) / @sizeOf(L.Stream);
    }
    fn read(p: *anyopaque, s: *L.Stream, start: u64, count: u32) !op.View {
        const x = of(p);
        const e = x.adapter.e;
        const width = e.featureRowBytes();
        const buf = try e.backend.allocate(count * width);
        defer e.backend.release(buf);
        try e.copyTaps((try x.adapter.find(s)).slot.?, start, count, buf, 0);
        for (0..count) |i| {
            const got = try x.rows.getOrPut(a, .{ x.index(s), start + i });
            if (got.found_existing) {
                try t.expectEqualSlices(u8, got.value_ptr.*, buf[i * width ..][0..width]);
                x.compared += 1;
            } else got.value_ptr.* = try a.dupe(u8, buf[i * width ..][0..width]);
        }
        const c = draftConfig();
        return .{ .handle = 1 + start, .rows = count, .width = c.tapWidth(), .stride = c.tapWidth(), .dtype = .bf16 };
    }
    fn cache(p: *anyopaque, s: *L.Stream) !u64 {
        return 1 + of(p).index(s);
    }
    pub fn deinit(x: *Taps) void {
        var it = x.rows.valueIterator();
        while (it.next()) |v| a.free(v.*);
        x.rows.deinit(a);
    }
};

pub const Fx = struct {
    arena: std.heap.ArenaAllocator,
    tmp: t.TmpDir,
    b: *n.B,
    e: *E,
    pub fn open(streams: usize) !Fx {
        return openWindow(streams, 8);
    }
    pub fn openWindow(streams: usize, window: usize) !Fx {
        var arena: std.heap.ArenaAllocator = .init(a);
        errdefer arena.deinit();
        const mem = arena.allocator();
        const text = @embedFile("fixtures/native-dense.json");
        var p: @import("config.zig").Problem = .{};
        var c = try @import("config.zig").parse(a, text, &p);
        defer c.deinit();
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
        try @import("reader_fixture.zig").writeNonzero(tmp, mem, &c);
        const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        const b = try mem.create(n.B);
        b.* = .{};
        const e = try E.open(a, t.io, path, b, .{ .capacity = 48, .window = window, .streams = streams, .budget = std.math.maxInt(u64) }, &p, n.Loader{});
        return .{ .arena = arena, .tmp = tmp, .b = b, .e = e };
    }
    pub fn deinit(f: *Fx) void {
        f.e.close() catch unreachable;
        f.tmp.cleanup();
        f.arena.deinit();
    }
};

const prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
const Stop = struct {
    after: usize,
    fn check(p: *anyopaque, emitted: []const u32) bool {
        return emitted.len >= @as(*const Stop, @ptrCast(@alignCast(p))).after;
    }
};
pub const Run = struct { depth: u32 = 0, pattern: u32 = 0, stop: ?*Stop = null, want: []const u32 = &.{}, real: bool = false, prompt: []const u32 = &prompt };

/// Seeded draft weights: norms near one, matrices and conv taps small, so every op moves the rows.
pub fn seed(store: *fixtures.Store) void {
    var rng: std.Random.DefaultPrng = .init(0x5eed);
    for (store.tensors) |tensor| {
        const unit = tensor.rank == 1;
        for (std.mem.bytesAsSlice(u16, @constCast(tensor.bytes))) |*w| {
            const x: f32 = (rng.random().float(f32) - 0.5) * (if (unit) @as(f32, 0.2) else 0.25);
            w.* = @import("dflash2_host_kernels.zig").bf(if (unit) 1 + x else x);
        }
    }
}

/// `streams` replies to one prompt decoded together: plain with depth 0, else through the DFlash2 drafter.
pub fn replies(f: *Fx, streams: usize, r: Run, taps: *Taps) ![][]u32 {
    var drawer: D = .{};
    var adapter = try A.init(a, f.e, &drawer);
    defer adapter.deinitDrained();
    taps.adapter = &adapter;
    var store = try fixtures.Store.initConfig(a, draftConfig());
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    var ops: Ops = .{ .want = r.want, .pattern = r.pattern };
    if (r.real) seed(&store);
    var platform: Platform = .{ .b = f.b };
    const served: ?*Serve = if (r.real) try Serve.open(a, &platform, f.e, &adapter, &graph, @max(r.depth, 1), 0.01) else null;
    defer if (served) |s| {
        taps.digest = s.o.digest;
        s.deinit();
    };
    var fake: Drafter = undefined;
    if (!r.real) fake = try Drafter.init(a, ops.ops(), &graph, .{ .ptr = taps, .taps = Taps.read, .cache = Taps.cache }, @max(r.depth, 1), 0.01, streams);
    defer if (!r.real) fake.deinit();
    const drafter = if (served) |s| &s.drafter else &fake;
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), drafter.drafter());
    defer wrap.deinit();
    var config = try L.Config.init(a, wrap.facts(adapter.facts()), 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &config, wrap.backend(), clock.clock());
    defer core.deinit();
    const ss = try a.alloc(L.Stream, streams);
    defer a.free(ss);
    taps.streams = ss;
    for (ss, 0..) |*s, i| s.* = try L.Stream.init(a, .{
        .id = "abcdefghijklmnopqrstuvwxyz"[i..][0..1],
        .prompt = r.prompt,
        .max_new = 20,
        .drafts = r.depth > 0,
        .stop_check = if (i == 0 and r.stop != null) @as(?L.stream.StopCheck, .{ .ptr = r.stop.?, .check = Stop.check }) else null,
    });
    defer for (ss) |*s| s.deinit(a);
    for (ss) |*s| try core.addStream(s);
    var steps: usize = 0;
    while (core.activeCount() > 0) : (steps += 1) {
        try t.expect(steps < 64 * streams);
        try core.step();
    }
    if (r.depth > 0) {
        var drafted: u64 = 0;
        for (ss) |s| drafted += s.drafted;
        try t.expect(drafted > 0);
        taps.accepted = 0;
        for (ss) |s| taps.accepted += s.accepted;
        if (!r.real) try t.expect(ops.appends > 0);
    }
    for (drafter.entries) |entry| try t.expect(entry.stream == null); // every stream released
    const out = try a.alloc([]u32, streams);
    for (out, ss) |*o, *s| o.* = try a.dupe(u32, s.emitted());
    return out;
}
pub fn free(out: [][]u32) void {
    for (out) |o| a.free(o);
    a.free(out);
}

test "Qwen4 DFlash2 lanes: drafted replies equal plain at depths 1-7, every acceptance, 1/2/4 streams; taps agree" {
    for ([_]usize{ 1, 2, 4 }) |streams| {
        var f = try Fx.open(streams);
        defer f.deinit();
        var none: Taps = .{ .adapter = undefined };
        defer none.deinit();
        const plain = try replies(&f, streams, .{}, &none);
        defer free(plain);
        try t.expectEqual(@as(usize, 20), plain[0].len);
        const want = try std.mem.concat(a, u32, &.{ &prompt, plain[0] });
        defer a.free(want);
        // every stream's rows by position, from each run's absorbs: the same row however many drafts it rejected
        var rows: Taps = .{ .adapter = undefined };
        defer rows.deinit();
        for (1..8) |depth| for ([_]u32{ 0x7fffffff, 0, 0x55555555, 0x12345678 }) |pattern| {
            const out = try replies(&f, streams, .{ .depth = @intCast(depth), .pattern = pattern, .want = want }, &rows);
            defer free(out);
            for (out) |o| try t.expectEqualSlices(u32, plain[0], o);
            if (pattern == 0x7fffffff) try t.expect(rows.accepted > 0);
            if (pattern == 0) try t.expectEqual(@as(u64, 0), rows.accepted);
        };
        try t.expect(rows.compared > 0);
        // absorbed rows cover each stream's prompt and early reply, and they are the target's (nonzero) rows
        for (0..streams) |s| for (0..prompt.len + 10) |pos| {
            const row = rows.rows.get(.{ s, pos }) orelse return error.TestPositionNotAbsorbed;
            try t.expect(!std.mem.allEqual(u8, row, 0));
        };
    }
}

test "Qwen4 DFlash2 lanes: a stream stopped mid-draft keeps its plain prefix; the others are unchanged" {
    var f = try Fx.open(2);
    defer f.deinit();
    var none: Taps = .{ .adapter = undefined };
    defer none.deinit();
    const plain = try replies(&f, 2, .{}, &none);
    defer free(plain);
    const want = try std.mem.concat(a, u32, &.{ &prompt, plain[0] });
    defer a.free(want);
    var rows: Taps = .{ .adapter = undefined };
    defer rows.deinit();
    var stop: Stop = .{ .after = 5 };
    const out = try replies(&f, 2, .{ .depth = 4, .pattern = 0x12345678, .stop = &stop, .want = want }, &rows);
    defer free(out);
    try t.expect(out[0].len >= 5 and out[0].len < plain[0].len);
    try t.expectEqualSlices(u32, plain[0][0..out[0].len], out[0]);
    try t.expectEqualSlices(u32, plain[1], out[1]);
}

test "Qwen4 DFlash2 lanes: depth past the block is refused; the adapter keeps one tap set" {
    var store = try fixtures.Store.initConfig(a, draftConfig());
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    var ops: Ops = .{};
    try t.expectError(error.DFlash2Depth, Drafter.init(a, ops.ops(), &graph, Source{ .ptr = &ops, .taps = undefined, .cache = undefined }, 8, 0.01, 1));
    var f = try Fx.open(1);
    defer f.deinit();
    try f.e.keepFeatures(&.{ 0, 1 });
    try t.expectEqual(@as(usize, 2 * 256 * 2), f.e.featureRowBytes());
    try t.expectError(error.Qwen4FeatureTaps, f.e.keepFeatures(&.{}));
    try t.expectError(error.Qwen4FeatureTaps, f.e.keepFeatures(&.{1}));
    var g = try Fx.open(1);
    defer g.deinit();
    try t.expectError(error.Qwen4FeatureTaps, g.e.keepFeatures(&.{ 1, 0 }));
    try t.expectError(error.Qwen4FeatureTaps, g.e.keepFeatures(&.{ 0, 2 }));
}

test "Qwen4 DFlash2 lanes: the real draft forward on the host kernels drafts, replies equal plain, and repeats itself" {
    for ([_]usize{ 1, 2, 4 }) |streams| {
        var f = try Fx.open(streams);
        defer f.deinit();
        var none: Taps = .{ .adapter = undefined };
        defer none.deinit();
        const plain = try replies(&f, streams, .{}, &none);
        defer free(plain);
        for (1..8) |depth| {
            var first: [2]u64 = .{ 0, 0 };
            for (0..2) |run| {
                var unused: Taps = .{ .adapter = undefined };
                defer unused.deinit();
                const out = try replies(&f, streams, .{ .depth = @intCast(depth), .real = true }, &unused);
                defer free(out);
                for (out) |o| try t.expectEqualSlices(u32, plain[0], o);
                // the same inputs give the same proposals: every lattice the same, as many drafts accepted
                try t.expect(unused.digest != 0);
                if (run == 0) first = .{ unused.digest, unused.accepted } else try t.expectEqual(first, [2]u64{ unused.digest, unused.accepted });
            }
        }
    }
    var f = try Fx.open(2);
    defer f.deinit();
    var none: Taps = .{ .adapter = undefined };
    defer none.deinit();
    const plain = try replies(&f, 2, .{}, &none);
    defer free(plain);
    var stop: Stop = .{ .after = 5 };
    var unused: Taps = .{ .adapter = undefined };
    defer unused.deinit();
    const out = try replies(&f, 2, .{ .depth = 7, .stop = &stop, .real = true }, &unused);
    defer free(out);
    try t.expectEqualSlices(u32, plain[0][0..out[0].len], out[0]);
    try t.expectEqualSlices(u32, plain[1], out[1]);
}

/// Tap reads a long absorb asks for, by start and count.
const Reads = struct {
    starts: [8]u64 = undefined,
    counts: [8]u32 = undefined,
    n: usize = 0,
    fn taps(p: *anyopaque, _: *L.Stream, start: u64, count: u32) !op.View {
        const r: *Reads = @ptrCast(@alignCast(p));
        r.starts[r.n] = start;
        r.counts[r.n] = count;
        r.n += 1;
        const w = draftConfig().tapWidth();
        return .{ .handle = 1 + start, .rows = count, .width = w, .stride = w, .dtype = .bf16 };
    }
    fn cache(_: *anyopaque, _: *L.Stream) !u64 {
        return 1;
    }
};

test "Qwen4 DFlash2 lanes: a long prompt's absorb starts at its last window and appends 128 rows at a time" {
    var c = draftConfig();
    c.window = 300;
    var store = try fixtures.Store.initConfig(a, c);
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    var ops: Ops = .{};
    var reads: Reads = .{};
    var drafter = try Drafter.init(a, ops.ops(), &graph, .{ .ptr = &reads, .taps = Reads.taps, .cache = Reads.cache }, 7, 0.01, 1);
    defer drafter.deinit();
    const d = drafter.drafter();
    var stream: L.Stream = undefined;
    try d.vtable.open(d.ptr, &stream);
    const follow: [760]u32 = @splat(0);
    const features: L.backend.Features = .{ .buffer = 0, .rows = 700, .row_bytes = 0, .space = .device, .dtype = .bf16 };
    try d.vtable.absorb(d.ptr, &.{.{ .stream = &stream, .features = features, .start = 0, .follow = follow[0..700] }});
    try t.expectEqualSlices(u64, &.{ 401, 529, 657 }, reads.starts[0..reads.n]);
    try t.expectEqualSlices(u32, &.{ 128, 128, 43 }, reads.counts[0..reads.n]);
    try t.expectEqual(@as(?u64, 401), ops.first);
    try t.expectEqual(@as(usize, 128), ops.most);
    try t.expectEqual(@as(usize, 299), ops.rows);
    var more = features;
    more.rows = 60;
    try d.vtable.absorb(d.ptr, &.{.{ .stream = &stream, .features = more, .start = 700, .follow = follow[700..] }});
    try t.expectEqualSlices(u64, &.{ 401, 529, 657, 700 }, reads.starts[0..reads.n]);
    try t.expectEqual(@as(usize, 359), ops.rows);
}

test "Qwen4 DFlash2 lanes: a stream resumed from the prompt cache drafts from its first new row; a later gap is refused" {
    var store = try fixtures.Store.initConfig(a, draftConfig());
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    var ops: Ops = .{};
    var reads: Reads = .{};
    var drafter = try Drafter.init(a, ops.ops(), &graph, .{ .ptr = &reads, .taps = Reads.taps, .cache = Reads.cache }, 7, 0.01, 1);
    defer drafter.deinit();
    const d = drafter.drafter();
    var stream: L.Stream = undefined;
    try d.vtable.open(d.ptr, &stream);
    const follow: [40]u32 = @splat(0);
    var features: L.backend.Features = .{ .buffer = 0, .rows = 10, .row_bytes = 0, .space = .device, .dtype = .bf16 };
    // the cached prefix's 500 rows never ran on the target, so no tap of theirs exists to read
    try d.vtable.absorb(d.ptr, &.{.{ .stream = &stream, .features = features, .start = 500, .follow = follow[0..10] }});
    try t.expectEqualSlices(u64, &.{500}, reads.starts[0..reads.n]);
    try t.expectEqual(@as(?u64, 500), ops.first);
    try t.expectEqual(@as(usize, 10), ops.rows);
    try t.expectError(error.DFlash2ContextGap, d.vtable.absorb(d.ptr, &.{.{ .stream = &stream, .features = features, .start = 520, .follow = follow[0..10] }}));
    features.rows = 30;
    try d.vtable.absorb(d.ptr, &.{.{ .stream = &stream, .features = features, .start = 505, .follow = follow[0..30] }});
    try t.expectEqualSlices(u64, &.{ 500, 510 }, reads.starts[0..reads.n]);
    try t.expectEqual(@as(usize, 35), ops.rows);
}

test "Qwen4 DFlash2 Metal kernel-owned buffers join the draft budget before lane admission" {
    const Budget = struct {
        pub const DraftKernels = HK;
        pub fn draftKernelBytes() usize {
            return @import("metal_dflash2_source.zig").device_bytes;
        }
    };
    const WithBudget = @import("dflash2_serve.zig").Serve(Budget, E, A, L);
    var store = try fixtures.Store.initConfig(a, draftConfig());
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    for ([_]usize{ 1, 2, 4 }) |streams| {
        try t.expectEqual(Serve.deviceBytes(&graph, streams) + Budget.draftKernelBytes(), WithBudget.deviceBytes(&graph, streams));
        try t.expectEqual(Serve.deviceBytes(&graph, streams), Serve.deviceBytesFor(&graph, streams, 0));
        const extra_rings = streams * (E.ringRows(512, 0) - E.ringRows(16, 0)) * E.tapRowBytes(graph.config.tapIds().len, graph.config.hidden);
        try t.expectEqual(Serve.deviceBytes(&graph, streams) + extra_rings, Serve.deviceBytesFor(&graph, streams, 512));
    }
}
