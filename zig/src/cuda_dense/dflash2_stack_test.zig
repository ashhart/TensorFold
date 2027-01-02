//! Several streams' DFlash2 blocks in one pass of the dense ops, on a device that records what each launch reads.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const df = @import("dflash");
const dense = @import("dflash2_ops.zig");
const ex = df.execution;
const op = df.operators;
const t = std.testing;

/// Handles of the launched kernels: a lane matmul, block attention, a head-major gather, the top-k, any other.
const Kernel = enum(usize) { matmul = 16, attention = 32, heads = 48, topk = 64, other = 80 };

const Device = struct {
    var launches: std.EnumArray(Kernel, usize) = .initFill(0);
    var gathered: std.ArrayList([2]u64) = .empty; // each head-major gather's source and destination
    var kept: std.ArrayList(i32) = .empty; // the kept rows each attention was told of, a stream each
    var tables: std.ArrayList([2]u64) = .empty; // and where it finds them: a stream's keys and values
    var copies: std.ArrayList([3]u64) = .empty; // each copy's destination, source and bytes
    var copies_left: usize = std.math.maxInt(usize); // the copies that go through before one is refused
    var small: u64 = 0;
    var lens: [ex.max_streams]i32 = undefined;
    var table: [ex.max_streams][2]u64 = undefined;
    var told: usize = 0;
    var skew: u32 = 0; // added to each word read back: a row's top-k ids leave the vocabulary
    var next: u64 = 0;

    fn reset() void {
        launches = .initFill(0);
        for ([_]*std.ArrayList([2]u64){ &gathered, &tables }) |l| l.clearRetainingCapacity();
        kept.clearRetainingCapacity();
        copies.clearRetainingCapacity();
    }
    fn host(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        out.* = std.c.malloc(len) orelse return cuda.abi.error_not_ready;
        return 0;
    }
    fn hostFree(p: ?*anyopaque) callconv(.c) cuda.abi.Result {
        std.c.free(p);
        return 0;
    }
    fn alloc(out: *u64, len: usize) callconv(.c) cuda.abi.Result {
        out.* = std.mem.alignForward(u64, next, 512);
        next = out.* + len;
        return 0;
    }
    fn free(_: u64) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn up(to: u64, from: ?*const anyopaque, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const bytes = @as([*]const u8, @ptrCast(from.?))[0..len];
        if (to == small + dense.at_table) @memcpy(std.mem.sliceAsBytes(&table)[0..len], bytes);
        if (to != small + dense.at_lens) return 0;
        @memcpy(std.mem.sliceAsBytes(&lens)[0..len], bytes);
        told = len / 4;
        return 0;
    }
    fn across(to: u64, from: u64, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        if (copies.items.len == copies_left) return cuda.abi.error_not_ready;
        copies.append(t.allocator, .{ to, from, len }) catch return cuda.abi.error_not_ready;
        return 0;
    }
    fn planes(_: *const cuda.abi.Memcpy2D, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    /// Each word read back is its place in the read, so a row names itself.
    fn down(to: ?*anyopaque, _: u64, len: usize) callconv(.c) cuda.abi.Result {
        for (@as([*]align(1) u32, @ptrCast(to.?))[0 .. len / 4], 0..) |*w, i| w.* = @as(u32, @intCast(i)) + skew;
        return 0;
    }
    fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const k: Kernel = @fromBackingInt(@intFromPtr(f.?));
        launches.getPtr(k).* += 1;
        const a = t.allocator;
        switch (k) {
            .heads => gathered.append(a, .{ word(params, 0), word(params, 2) }) catch return cuda.abi.error_not_ready,
            .attention => {
                kept.appendSlice(a, lens[0..told]) catch return cuda.abi.error_not_ready;
                tables.appendSlice(a, table[0..told]) catch return cuda.abi.error_not_ready;
            },
            else => {},
        }
        return 0;
    }
    fn word(params: ?[*]?*anyopaque, i: usize) u64 {
        return std.mem.bytesToValue(u64, @as([*]const u8, @ptrCast(params.?[i].?))[0..8]);
    }
    fn ok(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn event(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(8);
        return 0;
    }
    fn record(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn done(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn device(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
};

/// A small draft of the published shape, its ops over the recording device, and the tokens a row's top-k names.
const Rig = struct {
    const narrow: df.config.Config = .{ .hidden = 256, .intermediate = 512, .layers = 2, .vocab = 1024, .heads = 4, .kv_heads = 2, .head_dim = 128, .target_layers = 4, .block = 8, .mask = 1023, .window = 64, .rank = 16, .topk = 2, .taps = .{ 0, 1, 0, 0, 0, 0, 0, 0 }, .tap_count = 2 };
    /// Nemotron's groups: 16 query heads a key head, which attention takes in two launches.
    const wide = blk: {
        var c = narrow;
        c.heads = 32;
        break :blk c;
    };
    const streams = 9;
    const prep: op.Preparation = .{ .mode = .bf16_reference };
    d: cuda.Driver = .{ .lib = undefined, .api = undefined },
    lane: cuda.qmmf.Lane = undefined,
    norms: cuda.norms.Norms = undefined,
    embed: cuda.embed_rows.EmbedRows = undefined,
    store: df.fixtures.Store = undefined,
    graph: df.weights.Graph = undefined,
    caches: [streams]@typeInfo(@FieldType(dense.Ops, "caches")).pointer.child = @splat(.{}),
    ops: dense.Ops = undefined,

    fn open(r: *Rig, c: df.config.Config) !void {
        const a = t.allocator;
        r.* = .{};
        inline for (.{ .{ "cuMemHostAlloc", "host" }, .{ "cuMemFreeHost", "hostFree" }, .{ "cuMemAlloc_v2", "alloc" }, .{ "cuMemFree_v2", "free" }, .{ "cuMemcpyHtoDAsync_v2", "up" }, .{ "cuMemcpyDtoDAsync_v2", "across" }, .{ "cuMemcpyDtoH_v2", "down" }, .{ "cuMemcpy2DAsync_v2", "planes" }, .{ "cuLaunchKernel", "launch" }, .{ "cuStreamSynchronize", "ok" }, .{ "cuEventCreate", "event" }, .{ "cuEventRecord", "record" }, .{ "cuEventQuery", "done" }, .{ "cuEventDestroy_v2", "done" }, .{ "cuCtxGetDevice", "device" }, .{ "cuDeviceGetAttribute", "attribute" } }) |x| @field(r.d.api, x[0]) = @field(Device, x[1]);
        Device.next = 1 << 20;
        r.lane = .{ .mod = undefined, .fns = @splat(@splat(r.function(.matmul))), .f32_fns = undefined, .reduce = @splat(r.function(.other)), .half = @splat(@splat(@splat(r.function(.matmul)))), .clusters = false };
        r.norms.rms_fn = r.function(.other);
        r.norms.rms_bf16_fn = r.function(.other);
        r.embed.bf16_fn = r.function(.other);
        r.store = try df.fixtures.Store.initConfig(a, c);
        errdefer r.store.deinit();
        r.graph = try r.store.graph(a);
        errdefer r.graph.deinit();
        const s: cuda.Stream = .{ .d = &r.d, .handle = @ptrFromInt(0x1800) };
        r.ops = .{ .a = a, .t = .{ .d = &r.d, .s = s, .k = .{ .lane = &r.lane, .norms = &r.norms, .embed = &r.embed, .silu_mul = r.function(.other) }, .embed = 4096, .head = cuda.modelopt.bf16Weight(4096, c.vocab, c.hidden), .hidden = c.hidden, .vocab = c.vocab, .stack = ex.max_streams }, .c = c, .caches = &r.caches, .cap = dense.ringRows(c) };
        const o = &r.ops;
        for ([_]struct { *cuda.Function, Kernel }{ .{ &o.conv_fn, .other }, .{ &o.rope_fn, .other }, .{ &o.heads_fn, .heads }, .{ &o.topk_fn, .topk } }) |x| x[0].* = r.function(x[1]);
        o.attention = .{ .mod = undefined, .fn_ = r.function(.attention) };
        for ([_]*cuda.DeviceBuffer{ &o.scratch, &o.part, &o.small, &o.gather }, [_]usize{ dense.scratchBytes(c, ex.max_streams), 1 << 30, dense.at_top + 8192, ex.max_streams * o.gatherBytes() }) |b, len| b.* = try cuda.DeviceBuffer.alloc(&r.d, len);
        Device.small = o.small.ptr;
        const g = &r.graph;
        for ([_]df.weights.Tensor{ g.fusion, g.hidden_projection }) |x| try bind(o, x);
        for ([_]df.weights.Tensor{ g.hidden_norm, g.norm }) |x| try o.bound.put(a, @intFromPtr(x.bytes.ptr), .{ .vector = 4096 });
        for (g.layers, 0..) |ly, i| {
            for ([_]df.weights.Tensor{ ly.attention.q, ly.attention.k, ly.attention.v, ly.attention.o, ly.mlp.down, ly.attention_conv.projection, ly.mlp_conv.projection }) |x| try bind(o, x);
            for ([_]df.weights.Tensor{ ly.input_norm, ly.post_norm, ly.attention.q_norm, ly.attention.k_norm }) |x| try o.bound.put(a, @intFromPtr(x.bytes.ptr), .{ .vector = 4096 });
            for ([_]df.weights.Tensor{ ly.attention_conv.base, ly.mlp_conv.base }) |x| try o.bound.put(a, @intFromPtr(x.bytes.ptr), .{ .base = 4096 });
            try o.fused.append(a, cuda.modelopt.bf16Weight(4096, 2 * c.intermediate, c.hidden));
            try o.bound.put(a, @intFromPtr(ly.mlp.gate.bytes.ptr), .{ .gate = i });
            try o.bound.put(a, @intFromPtr(ly.mlp.up.bytes.ptr), .{ .up = i });
        }
        Device.reset();
    }

    fn bind(o: *dense.Ops, x: df.weights.Tensor) !void {
        try o.bound.put(t.allocator, @intFromPtr(x.bytes.ptr), .{ .lane = cuda.modelopt.bf16Weight(4096, x.shape[0], x.shape[1]) });
    }

    fn function(r: *Rig, k: Kernel) cuda.Function {
        return .{ .d = &r.d, .handle = @ptrFromInt(@backingInt(k)) };
    }

    fn close(r: *Rig) void {
        const a = t.allocator;
        for (r.ops.caches) |*x| r.ops.dropCache(x);
        r.ops.t.s.synchronize() catch unreachable;
        cuda.copy_source.dropSpares(&r.d, cuda.copy_source.current());
        r.ops.bound.deinit(a);
        r.ops.fused.deinit(a);
        r.ops.views.deinit(a);
        r.graph.deinit();
        r.store.deinit();
        for ([_]*std.ArrayList([2]u64){ &Device.gathered, &Device.tables }) |l| l.clearAndFree(a);
        Device.kept.clearAndFree(a);
        Device.copies.clearAndFree(a);
    }

    /// Stream `i`'s context over `end` kept rows, as absorbing them leaves it.
    fn context(r: *Rig, i: usize, end: u64) !op.Context {
        const cache = try r.ops.reset(i);
        r.caches[i].end = end;
        return .{ .cache = cache, .begin = 0, .end = end };
    }
};

test "stacked blocks take one projection a matrix, one attention sees each stream's own kept rows, and each lattice comes back" {
    for ([_]df.config.Config{ Rig.narrow, Rig.wide }, [_]usize{ 1, 2 }) |c, parts| {
        var r: Rig = .{};
        try r.open(c);
        defer r.close();
        r.ops.scratch.len = dense.blockBytes(c, ex.max_streams * c.block); // a full stack alone
        const ops = r.ops.ops();
        var alone: usize = 0;
        for ([_]usize{ 1, 2, 3, ex.max_streams }) |n| {
            var streams: [ex.max_streams]ex.Stream = undefined;
            for (streams[0..n], 0..) |*s, i| s.* = .{ .context = try r.context(i, 5 + 7 * i), .anchor = @intCast(i) };
            Device.reset();
            const frame = try ops.vtable.begin(ops.ptr);
            const out = try ex.encodeStreams(ops, &r.graph, Rig.prep, streams[0..n], frame, c.block, &.{});
            if (n == 1) alone = Device.launches.get(.matmul);
            try t.expect(alone > 0);
            try t.expectEqual(alone, Device.launches.get(.matmul));
            try t.expectEqual(parts * c.layers, Device.launches.get(.attention));
            const gathers = 3 + 2 * n; // a layer's: every block row's q, k and v, then each stream's keys and values
            try t.expectEqual(gathers * c.layers, Device.gathered.items.len);
            for (0..c.layers) |l| for (0..n) |i| for (0..parts) |part| {
                const at = (l * parts + part) * n + i;
                try t.expectEqual(@as(i32, @intCast(5 + 7 * i)), Device.kept.items[at]);
                const own = Device.gathered.items[l * gathers + 3 + 2 * i ..][0..2];
                try t.expectEqual([2]u64{ r.caches[i].keys[l].ptr, r.caches[i].values[l].ptr }, .{ own[0][0], own[1][0] });
                try t.expectEqual(Device.tables.items[at], .{ own[0][1], own[1][1] });
                for (Device.tables.items[at - i ..][0..i]) |other| try t.expect(@max(other[0], own[0][1]) - @min(other[0], own[0][1]) >= r.ops.gatherBytes());
            };
            var ls: [ex.max_streams]op.Lattice = undefined;
            if (n == 1) ls[0] = try ops.vtable.lattice(ops.ptr, frame, out.head, out.projected, c) else try ops.vtable.lattices(ops.ptr, frame, out.head, out.projected, c, c.block, ls[0..n]);
            defer for (ls[0..n]) |*l| l.deinit();
            try t.expectEqual(@as(usize, 1), Device.launches.get(.topk));
            for (ls[0..n], 0..) |l, i| {
                try l.check(c);
                try t.expectEqual(c.block - 1, l.depth);
                // a lone block heads its mask rows alone; a stacked one's anchors are headed and left out
                const first = if (n == 1) 0 else i * c.block + 1;
                for (l.candidates, first * c.topk..) |id, want| try t.expectEqual(@as(u32, @intCast(want)), id);
            }
        }
    }
}

test "a load times a stack's blocks alone: no stream absorbs, each matrix projects once and every lattice comes back" {
    var r: Rig = .{};
    try r.open(Rig.narrow);
    defer r.close();
    const ops = r.ops.ops();
    const absorbed: [ex.max_streams]?ex.Absorb = @splat(null);
    var streams: [ex.max_streams]ex.Stream = undefined;
    for (&streams, 0..) |*s, i| s.* = .{ .context = try r.context(i, 1), .anchor = 0 };
    var ls: [ex.max_streams]op.Lattice = undefined;
    const frame = try ops.vtable.begin(ops.ptr);
    defer ops.vtable.release(ops.ptr, frame);
    Device.skew = Rig.narrow.vocab; // an id no vocabulary row has: refused, and every lattice let go
    defer Device.skew = 0;
    try t.expectError(error.DraftCandidateId, ex.absorbBlocks(ops, &r.graph, Rig.prep, frame, &absorbed, null, &streams, Rig.narrow.block, &ls));
    Device.skew = 0;
    Device.reset();
    try ex.absorbBlocks(ops, &r.graph, Rig.prep, frame, &absorbed, null, &streams, Rig.narrow.block, &ls);
    defer for (&ls) |*l| l.deinit();
    try t.expectEqual([2]usize{ 1, Rig.narrow.layers }, .{ Device.launches.get(.topk), Device.launches.get(.attention) });
    for (ls) |l| try t.expectEqual(Rig.narrow.block - 1, l.depth);
}

test "a lattice that is refused or finds no memory leaves every staged range to be undone" {
    var r: Rig = .{};
    try r.open(Rig.narrow);
    defer r.close();
    const ops = r.ops.ops();
    const c = Rig.narrow;
    var streams: [2]ex.Stream = undefined;
    for (&streams, 0..) |*s, i| s.* = .{ .context = try r.context(i, 5), .anchor = 0 };
    const frame = try ops.vtable.begin(ops.ptr);
    defer ops.vtable.release(ops.ptr, frame);
    const out = try ex.encodeStreams(ops, &r.graph, Rig.prep, &streams, frame, c.block, &.{});
    for (r.caches[0..2]) |*x| x.staged = .{ x.begin, x.end };
    const a = r.ops.a;
    defer r.ops.a = a;
    var ls: [2]op.Lattice = undefined;
    Device.skew = c.vocab;
    defer Device.skew = 0;
    try t.expectError(error.DraftCandidateId, ops.vtable.lattices(ops.ptr, frame, out.head, out.projected, c, c.block, &ls));
    for (r.caches[0..2]) |x| try t.expect(x.staged != null);
    Device.skew = 0;
    for (0..32) |fail| {
        var failing: std.testing.FailingAllocator = .init(a, .{ .fail_index = fail });
        r.ops.a = failing.allocator();
        ops.vtable.lattices(ops.ptr, frame, out.head, out.projected, c, c.block, &ls) catch |err| {
            try t.expectEqual(error.OutOfMemory, err);
            for (r.caches[0..2]) |x| try t.expect(x.staged != null);
            continue;
        };
        for (&ls) |*l| l.deinit();
        for (r.caches[0..2]) |x| try t.expect(x.staged == null);
        return t.expect(fail > 6); // the last stream's own allocations were among those that failed
    }
    return error.NeverRead;
}

/// A target's tapped rows over the rig: what each pass asked for, a stream's letter, first row and count.
const Source = struct {
    var asked: std.ArrayList([3]u64) = .empty;
    var passes: usize = 0;

    fn reset() void {
        asked.clearRetainingCapacity();
        passes = 0;
    }
    fn taps(p: *anyopaque, s: *lanes.Stream, start: u64, count: u32) !op.View {
        return tapsStacked(p, &.{s}, &.{start}, &.{count});
    }
    fn tapsStacked(p: *anyopaque, among: []const *lanes.Stream, starts: []const u64, counts: []const u32) !op.View {
        passes += 1;
        var rows: u32 = 0;
        for (among, starts, counts) |s, start, count| {
            try asked.append(t.allocator, .{ s.id[0], start, count });
            rows += count;
        }
        return of(p).ops.tapView(4096, rows);
    }
    fn cache(p: *anyopaque, s: *lanes.Stream) !u64 {
        return of(p).ops.reset(s.id[0] - 'a');
    }
    fn of(p: *anyopaque) *Rig {
        return @ptrCast(@alignCast(p));
    }
    fn item(s: *lanes.Stream, start: u64, rows: u32) lanes.drafter.Absorb {
        return .{ .stream = s, .start = start, .features = .{ .buffer = 4096, .rows = rows, .row_bytes = Rig.narrow.tapWidth() * 2, .space = .device, .dtype = .bf16 }, .follow = &.{} };
    }
};

test "the drafter absorbs a stream's owed rows with the round's own, then stacks every stream's block" {
    for ([_]bool{ false, true }) |stacked| try ownThenStacked(stacked);
}

/// One round of eight streams and a ninth, their rows an absorb a stream or `stacked` in as few as they fit.
fn ownThenStacked(stacked: bool) !void {
    var r: Rig = .{};
    try r.open(Rig.narrow);
    defer r.close();
    const a = t.allocator;
    defer Source.asked.clearAndFree(a);
    const c = Rig.narrow;
    var d = try df.drafter.Drafter(lanes).init(a, r.ops.ops(), &r.graph, .{ .ptr = &r, .taps = Source.taps, .cache = Source.cache, .taps_stacked = if (stacked) Source.tapsStacked else null }, c.depth(), 1, Rig.streams);
    defer d.deinit();
    d.batched = true;
    d.stack = ex.max_streams;
    if (stacked) d.absorb_streams = ex.max_streams;
    const dr = d.drafter();
    var streams: [Rig.streams]lanes.Stream = undefined;
    var opened: usize = 0;
    defer for (streams[0..opened]) |*s| s.deinit(a);
    var absorbs: [2 * Rig.streams]lanes.drafter.Absorb = undefined;
    var holds: [Rig.streams]lanes.drafter.Hold = undefined;
    for (&streams, &holds, 0..) |*s, *h, i| {
        s.* = try lanes.Stream.init(a, .{ .id = "abcdefghi"[i..][0..1], .prompt = &.{ 1, 2 }, .max_new = 64 });
        opened += 1;
        try dr.open(s);
        const owed: u32 = @intCast(3 + i);
        for ([_]u64{ 0, owed }, [_]u32{ owed, 2 }, absorbs[2 * i ..][0..2]) |start, rows, *x| x.* = Source.item(s, start, rows);
        h.* = .{ .stream = s, .pending = 1, .position = owed + 3, .depth = c.depth() };
    }
    absorbs[16].features.rows = 13; // the ninth stream owes nothing: its rows and block share a frame
    for ([_]usize{ 8, 1 }, [_]usize{ 0, 8 }, [_]usize{ 16, 1 }) |n, from, items| { // eight in one pass, a ninth alone
        Device.reset();
        Source.reset();
        try dr.vtable.draft_round.?(dr.ptr, absorbs[2 * from ..][0..items], holds[from..][0..n]);
        try t.expectEqual(if (stacked) 1 else n, Source.passes); // an absorb a stream, whatever it owed, or one for all
        for (Source.asked.items, from..) |x, i| try t.expectEqual([3]u64{ 'a' + i, 0, if (i < 8) 5 + i else 13 }, x);
        for (0..if (n > 1) n else 0) |i| for (0..c.layers) |l| { // its rows alone, from the start of its own rings
            const own = Device.copies.items[if (stacked) 2 * (l * n + i) else 2 * (i * c.layers + l)..][0..2];
            try t.expectEqual([2]u64{ r.caches[i].keys[l].ptr, r.caches[i].values[l].ptr }, .{ own[0][0], own[1][0] });
            for (own) |x| try t.expectEqual((5 + i) * c.kvWidth() * 2, x[2]);
            if (stacked and i > 0) try t.expectEqual(Device.copies.items[2 * (l * n + i - 1)][1] + (4 + i) * c.kvWidth() * 2, own[0][1]);
        };
        try t.expectEqual(@as(usize, 1), Device.launches.get(.topk));
        for (0..n) |i| try t.expectEqual(@as(i32, @intCast(5 + from + i)), Device.kept.items[i]);
    }
    Device.reset();
    try dr.vtable.draft_round.?(dr.ptr, &.{}, &holds);
    try t.expectEqual(@as(usize, 2), Device.launches.get(.topk)); // a full stack, then the one past it
    for (&streams, 0..) |*s, i| {
        var got: [7]u32 = undefined;
        try dr.held(&.{s}, &.{&got});
        const first = if (i < 8) i * c.block + 1 else 0;
        for (got, 0..) |token, at| try t.expectEqual((first + at) * c.topk, token - token % c.topk);
        try t.expectEqual(@as(u64, 5 + i), r.caches[i].end); // the kept rows are the committed ones
        try t.expect(r.caches[i].staged == null and !r.caches[i].pending);
    }
}

test "rows past one append's go on in the next, and a refused copy keeps each stream at its last whole append" {
    var r: Rig = .{};
    try r.open(Rig.narrow);
    defer r.close();
    const a = t.allocator;
    defer Source.asked.clearAndFree(a);
    var d = try df.drafter.Drafter(lanes).init(a, r.ops.ops(), &r.graph, .{ .ptr = &r, .taps = Source.taps, .cache = Source.cache, .taps_stacked = Source.tapsStacked }, Rig.narrow.depth(), 1, Rig.streams);
    defer d.deinit();
    d.batched = true;
    d.absorb_streams = ex.max_streams;
    const dr = d.drafter();
    var streams: [4]lanes.Stream = undefined;
    var opened: usize = 0;
    defer for (streams[0..opened]) |*s| s.deinit(a);
    var items: [streams.len]lanes.drafter.Absorb = undefined;
    for (&streams, &items, 0..) |*s, *x, i| {
        s.* = try lanes.Stream.init(a, .{ .id = "abcd"[i..][0..1], .prompt = &.{ 1, 2 }, .max_new = 64 });
        opened += 1;
        try dr.open(s);
        x.* = Source.item(s, 0, 50);
    }
    Source.reset();
    Device.reset();
    Device.copies_left = 3 * 2 * Rig.narrow.layers + 1; // the first append's three streams, then one copy of the second's
    defer Device.copies_left = std.math.maxInt(usize);
    try t.expect(std.meta.isError(dr.absorb(&items)));
    for (d.entries[0..4], r.caches[0..4], [_]u64{ 50, 50, 28, 0 }) |e, x, end| {
        try t.expectEqual([2]u64{ end, end }, .{ e.context.end, x.end });
        try t.expect(!x.pending and x.staged == null);
    }
    Device.copies_left = std.math.maxInt(usize);
    try dr.absorb(&items); // asked again: only what is missing
    const second = [_][3]u64{ .{ 'c', 28, 22 }, .{ 'd', 0, 50 } };
    try t.expectEqualSlices([3]u64, &([_][3]u64{ .{ 'a', 0, 50 }, .{ 'b', 0, 50 }, .{ 'c', 0, 28 } } ++ second ++ second), Source.asked.items);
    for (d.entries[0..4], r.caches[0..4]) |e, x| try t.expectEqual([2]u64{ 50, 50 }, .{ e.context.end, x.end });
}

test "a stacked append refuses spans that do not fit its rows before any context opens" {
    var r: Rig = .{};
    try r.open(Rig.narrow);
    defer r.close();
    const ops = r.ops.ops();
    var from: [2]op.Context = undefined;
    var to: [2]op.Context = undefined;
    for (&from, &to, 0..) |*f, *n, i| {
        f.* = .{ .cache = try r.ops.reset(i), .begin = 0, .end = 0 };
        n.* = .{ .cache = f.cache, .begin = 0, .end = 2 };
    }
    const good = [2]ex.Span{ .{ .stream = 0, .first = 0, .rows = 2 }, .{ .stream = 1, .first = 2, .rows = 2 } };
    const all = std.math.maxInt(u32);
    for ([_][2]ex.Span{ .{ good[1], good[0] }, .{ good[0], .{ .stream = 1, .first = 3, .rows = 2 } }, .{ good[0], .{ .stream = 1, .first = all, .rows = 2 } }, .{ good[0], .{ .stream = 1, .first = 2, .rows = all } } }) |spans| {
        const s: ex.Stacked = .{ .taps = try r.ops.tapView(4096, 4), .positions = &.{ 0, 1, 0, 1 }, .spans = &spans };
        try t.expectError(error.BadCommittedTaps, ex.appendStacked(ops, &r.graph, Rig.prep, &from, s, &to));
    }
    const s: ex.Stacked = .{ .taps = try r.ops.tapView(4096, 4), .positions = &.{ 0, 1, 0, 1 }, .spans = &good };
    try t.expectError(error.BadCommittedTaps, ex.appendStacked(ops, &r.graph, Rig.prep, &.{}, .{ .taps = s.taps, .positions = s.positions, .spans = &.{} }, &.{}));
    try t.expectError(error.BadDraftContext, ex.appendStacked(ops, &r.graph, Rig.prep, &.{ from[0], from[0] }, s, &.{ to[0], to[0] })); // one cache twice
    for (r.caches[0..2]) |x| try t.expect(!x.pending and x.end == 0);
    try ex.appendStacked(ops, &r.graph, Rig.prep, &from, s, &to);
    for (r.caches[0..2]) |x| try t.expectEqual(@as(u64, 2), x.end);
}

test "a pass of prompt rows projects once a matrix however many it takes, and its ring keeps their order past a wrap" {
    var r: Rig = .{};
    try r.open(Rig.narrow);
    defer r.close();
    const ops = r.ops.ops();
    var reads: usize = 0;
    var context: op.Context = .{ .cache = try r.ops.reset(0), .begin = 0, .end = 0 };
    for ([_]u32{ 8, dense.absorb_rows, dense.absorb_rows }, 0..) |rows, i| { // the third wraps a sliding draft's ring
        var positions: [dense.absorb_rows]u64 = undefined;
        for (positions[0..rows], context.end..) |*p, at| p.* = at;
        const end = context.end + rows;
        const next: op.Context = .{ .cache = context.cache, .begin = @max(context.begin, end -| (Rig.narrow.span() - 1)), .end = end };
        Device.reset();
        try ex.append(ops, &r.graph, Rig.prep, context, try r.ops.tapView(4096, rows), positions[0..rows], next);
        if (i == 0) reads = Device.launches.get(.matmul);
        try t.expect(reads > 0);
        try t.expectEqual(reads, Device.launches.get(.matmul));
        context = next;
        try t.expectEqual([2]u64{ next.begin, next.end }, .{ r.caches[0].begin, r.caches[0].end });
    }
    try t.expectError(error.DFlash2AbsorbRows, r.ops.tapView(4096, dense.absorb_rows + 1));
}
