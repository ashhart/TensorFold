//! Request packing and HC fanout admission retain exact bytes at the 64-stream boundary.
const std = @import("std");
const t = std.testing;
const mtp = @import("metal_mtp_chain.zig");
const batch = @import("dflash2_ops_batch.zig");
const binding = @import("dflash2_ops.zig");
const op = @import("qwen27_dflash").operators;

fn configuration(streams: u32) mtp.ChainConfig {
    return .{ .depth = 7, .hidden = 19, .inter = 73, .wide = streams * 19, .streams = streams, .vocab = 64, .num_experts = 7, .top_k = 3 };
}

test "Qwen4 64 streams: MTP fanout keeps inline arguments bounded and buffer geometry exact" {
    for ([_]u32{ 1, 8, 16, 32, 64 }) |n| {
        const plan = try mtp.ChainPlan.init(configuration(n));
        try t.expectEqual(n, plan.downArgs().streams);
        try t.expectEqual(n * 19, (try plan.embedArgs(6)).wide);
        try t.expectEqual(@as(usize, 32), @sizeOf(mtp.DownCombineArgs));
        try t.expectEqual(@as(usize, 32), @sizeOf(mtp.EmbedIndirectArgs));
        try t.expect(@sizeOf(mtp.DownCombineArgs) <= 4096 and @sizeOf(mtp.EmbedIndirectArgs) <= 4096);
        try t.expectEqual(@as(usize, 80), plan.final_readback_bytes);
        try t.expect(plan.scratch.out_concat_off + (19 + @as(usize, n) * 19) * 2 <= plan.scratch.verify_result_off);
        try t.expectEqual(@as(usize, 0), plan.scratch.total_bytes % 16);
    }
    try t.expectError(error.MtpInvalidShape, mtp.ChainPlan.init(configuration(0)));
    try t.expectError(error.MtpInvalidShape, mtp.ChainPlan.init(configuration(65)));
}

const TapSlot = struct { words: [12]u16 };
const Buffer = struct { words: []u16 };
const Engine = struct {
    slots: []TapSlot,
    copies: usize = 0,
    pub fn featureRowBytes(_: *Engine) usize {
        return 8;
    }
    pub fn copyTaps(e: *Engine, slot: *const TapSlot, start: u64, count: u32, to: Buffer, offset: usize) !void {
        const first: usize = @intCast(start * 4);
        const n: usize = count * 4;
        if (first + n > slot.words.len or offset % 2 != 0) return error.BadTapRange;
        @memcpy(to.words[offset / 2 ..][0..n], slot.words[first..][0..n]);
        e.copies += 1;
    }
};
const Config = struct {
    pub fn tapWidth(_: Config) u32 {
        return 4;
    }
};
const Ops = struct {
    pub const Slot = TapSlot;
    e: *Engine,
    c: Config = .{},
    taps: struct { buffer: Buffer },
    pending_taps: ?u32 = null,
    pub fn tapViewStacked(o: *Ops, slots: []const *const Slot, starts: []const u64, counts: []const u32) !op.View {
        return batch.tapViewStacked(o, 128, slots, starts, counts);
    }
    pub fn tapView(o: *Ops, slot: *const TapSlot, start: u64, count: u32) !op.View {
        return o.tapViewStacked(&.{slot}, &.{start}, &.{count});
    }
    pub fn reset(_: *Ops, at: usize) !u64 {
        return at + 1;
    }
};
const Lanes = struct {
    pub const Stream = struct { id: usize };
};
const Adapter = struct {
    e: *Engine,
    finds: usize = 0,
    pub fn find(a: *Adapter, stream: *Lanes.Stream) !struct { slot: ?*const TapSlot } {
        if (stream.id >= a.e.slots.len) return error.BadStream;
        a.finds += 1;
        return .{ .slot = &a.e.slots[stream.id] };
    }
};

test "Qwen4 64 streams: the real bound source packs every reader bit for bit and refuses 65 before lookup" {
    var slots: [64]TapSlot = undefined;
    for (&slots, 0..) |*slot, i| for (&slot.words, 0..) |*v, j| {
        v.* = @truncate(i *% 4051 +% j *% 7919 +% 0x7f80);
    };
    var output: [128 * 4]u16 = @splat(0xa5a5);
    var engine: Engine = .{ .slots = &slots };
    var ops: Ops = .{ .e = &engine, .taps = .{ .buffer = .{ .words = &output } } };
    var adapter: Adapter = .{ .e = &engine };
    var bound: binding.Bound(Ops, Adapter, Lanes) = .{ .ops = &ops, .adapter = &adapter };
    const source = bound.source();
    var streams: [65]Lanes.Stream = undefined;
    var readers: [65]*Lanes.Stream = undefined;
    var starts: [65]u64 = undefined;
    const counts: [65]u32 = @splat(1);
    for (&streams, &readers, &starts, 0..) |*stream, *reader, *start, i| {
        stream.* = .{ .id = i };
        reader.* = stream;
        start.* = i % 3;
    }
    for ([_]usize{ 1, 8, 16, 32, 64 }) |n| {
        @memset(&output, 0xa5a5);
        const view = try source.taps_stacked.?(source.ptr, readers[0..n], starts[0..n], counts[0..n]);
        try t.expectEqual(@as(u32, @intCast(n)), view.rows);
        for (0..n) |i| try t.expectEqualSlices(u16, slots[i].words[starts[i] * 4 ..][0..4], output[i * 4 ..][0..4]);
        try t.expect(std.mem.allEqual(u16, output[n * 4 ..], 0xa5a5));
    }
    const finds = adapter.finds;
    const copies = engine.copies;
    try t.expectError(error.DFlash2AbsorbRows, source.taps_stacked.?(source.ptr, &readers, &starts, &counts));
    try t.expectEqual(finds, adapter.finds);
    try t.expectEqual(copies, engine.copies);
}

const Matrix = struct {
    buffer: Buffer,
    offset: usize = 0,
    rows: usize,
    width: usize,
    pub fn subRows(m: Matrix, start: usize, count: usize) !Matrix {
        if (start + count > m.rows) return error.BadRows;
        var result = m;
        result.offset += start * m.width * 2;
        result.rows = count;
        return result;
    }
};
const Read = struct {
    pub fn read(_: *Read, buffer: Buffer, offset: usize, out: []u8) !void {
        const bytes = std.mem.sliceAsBytes(buffer.words);
        if (offset + out.len > bytes.len) return error.BadRead;
        @memcpy(out, bytes[offset..][0..out.len]);
    }
};
const LatticeEngine = struct { backend: *Read };
const Topk = struct {
    pub fn topkBatch(_: *Topk, matrices: []const Matrix, k: u32, ids: []const []u32, vals: []const []f32) !void {
        if (k != 2) return error.BadTopk;
        for (matrices, ids, vals) |m, to_ids, to_vals| for (0..m.rows) |row| {
            const words = m.buffer.words[m.offset / 2 + row * m.width ..][0..m.width];
            var best: usize = 0;
            for (1..words.len) |j| if (words[j] > words[best]) {
                best = j;
            };
            var second: usize = if (best == 0) 1 else 0;
            for (0..words.len) |j| if (j != best and words[j] > words[second]) {
                second = j;
            };
            to_ids[row * 2] = @intCast(best);
            to_ids[row * 2 + 1] = @intCast(second);
            to_vals[row * 2] = @bitCast(@as(u32, words[best]) << 16);
            to_vals[row * 2 + 1] = @bitCast(@as(u32, words[second]) << 16);
        };
    }
};
const LatticeOps = struct {
    pub const T = Matrix;
    const capacity = if (@hasDecl(binding, "max_streams")) binding.max_streams else 8;
    a: std.mem.Allocator,
    e: *LatticeEngine,
    k: *Topk,
    logits: Matrix,
    hidden: Matrix,
    batch_caches: [capacity]u64 = @splat(0),
    digest: u64 = 0,
    submits: usize = 0,
    pub fn get(o: *LatticeOps, v: op.View) !Matrix {
        const matrix = switch (v.handle) {
            1 => o.logits,
            2 => o.hidden,
            else => return error.BadView,
        };
        if (v.rows != matrix.rows or v.width != matrix.width) return error.BadView;
        return matrix;
    }
    pub fn submit(o: *LatticeOps) !void {
        o.submits += 1;
    }
};

fn makeView(handle: u64, rows: usize, width: usize) op.View {
    return .{ .handle = handle, .rows = @intCast(rows), .width = @intCast(width), .stride = @intCast(width), .dtype = .bf16 };
}

test "Qwen4 64 streams: batched lattice transport equals solo candidates, scores, hidden bytes and digest" {
    const a = t.allocator;
    const block = 4;
    var config = @import("qwen27_dflash").fixtures.toy;
    config.vocab = 8;
    config.rank = 4;
    config.topk = 2;
    for ([_]usize{ 1, 8, 16, 32, 64 }) |n| {
        const logits = try a.alloc(u16, n * block * config.vocab);
        defer a.free(logits);
        for (logits, 0..) |*v, i| v.* = @intCast(0x3e80 + (i * 37) % 511);
        const hidden = try a.alloc(u16, n * block * config.rank);
        defer a.free(hidden);
        for (hidden, 0..) |*v, i| v.* = @truncate(i *% 7919 +% 0x7f80);
        var reader: Read = .{};
        var engine: LatticeEngine = .{ .backend = &reader };
        var topk: Topk = .{};
        var ops: LatticeOps = .{
            .a = a,
            .e = &engine,
            .k = &topk,
            .logits = .{ .buffer = .{ .words = logits }, .rows = n * block, .width = config.vocab },
            .hidden = .{ .buffer = .{ .words = hidden }, .rows = n * block, .width = config.rank },
        };
        const h: op.Head = .{ .logits = makeView(1, n * block, config.vocab) };
        const projected = makeView(2, n * block, config.rank);
        const result = try a.alloc(op.Lattice, n);
        defer a.free(result);
        try batch.lattices(&ops, false, 0, h, projected, config, block, result);
        defer for (result) |*slot| slot.deinit();
        try t.expectEqual(@as(usize, 1), ops.submits);
        var digest: u64 = 0;
        for (result, 0..) |slot, i| {
            var solo = ops;
            solo.logits = try ops.logits.subRows(i * block, block);
            solo.hidden = try ops.hidden.subRows(i * block, block);
            solo.digest = digest;
            var one: [1]op.Lattice = undefined;
            try batch.lattices(&solo, false, 0, .{ .logits = makeView(1, block, config.vocab) }, makeView(2, block, config.rank), config, block, &one);
            defer one[0].deinit();
            try t.expectEqualSlices(u32, one[0].candidates, slot.candidates);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(one[0].unary), std.mem.sliceAsBytes(slot.unary));
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(one[0].projected), std.mem.sliceAsBytes(slot.projected));
            digest = solo.digest;
        }
        try t.expectEqual(digest, ops.digest);
    }
}

const CoreLanes = @import("core").lanes;
fn unusedTaps(_: *anyopaque, _: *CoreLanes.Stream, _: u64, _: u32) !op.View {
    return error.UnusedTaps;
}
fn unusedCache(_: *anyopaque, _: *CoreLanes.Stream) !u64 {
    return error.UnusedCache;
}

test "Qwen4 64 streams: drafter admission retains four-reader microbatches and refuses 65" {
    const a = t.allocator;
    const fixtures = @import("qwen27_dflash").fixtures;
    const d = @import("dflash2_drafter.zig");
    const lt = @import("dflash2_lanes_test.zig");
    var store = try fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    lt.seed(&store);
    var graph = try store.graph(a);
    defer graph.deinit();
    var operators: lt.Ops = .{};
    var ctx: u8 = 0;
    const source: d.Source(CoreLanes) = .{ .ptr = &ctx, .taps = unusedTaps, .cache = unusedCache };
    const D = d.Drafter(CoreLanes);
    try t.expectEqual(@as(usize, 4), d.max_batch);
    for ([_]usize{ 1, 8, 16, 32, 64 }) |n| {
        var drafter = try D.init(a, operators.ops(), &graph, source, 1, 0, n);
        defer drafter.deinit();
        try t.expectEqual(n, drafter.entries.len);
    }
    if (D.init(a, operators.ops(), &graph, source, 1, 0, 65)) |value| {
        var unexpected = value;
        unexpected.deinit();
        return error.OverCapacityDrafterAdmitted;
    } else |err| try t.expectEqual(@as(anyerror, error.DFlash2Streams), err);
}

test "Qwen4 64 streams: pass builders reject 65 before tap copies or lattice submission" {
    var slots: [1]TapSlot = .{.{ .words = @splat(0x3f80) }};
    var output: [128 * 4]u16 = undefined;
    var engine: Engine = .{ .slots = &slots };
    var ops: Ops = .{ .e = &engine, .taps = .{ .buffer = .{ .words = &output } } };
    const pointers: [65]*const TapSlot = @splat(&slots[0]);
    const starts: [65]u64 = @splat(0);
    const counts: [65]u32 = @splat(1);
    try t.expectError(error.DFlash2AbsorbRows, batch.tapViewStacked(&ops, 128, &pointers, &starts, &counts));
    try t.expectEqual(@as(usize, 0), engine.copies);
    var reader: Read = .{};
    var lattice_engine: LatticeEngine = .{ .backend = &reader };
    var topk: Topk = .{};
    const empty: Matrix = .{ .buffer = .{ .words = &.{} }, .rows = 0, .width = 8 };
    var lattice_ops: LatticeOps = .{ .a = t.allocator, .e = &lattice_engine, .k = &topk, .logits = empty, .hidden = empty };
    var config = @import("qwen27_dflash").fixtures.toy;
    config.topk = 2;
    var out: [65]op.Lattice = undefined;
    const h: op.Head = .{ .logits = makeView(1, 0, 8) };
    try t.expectError(error.DraftOperatorShape, batch.lattices(&lattice_ops, false, 0, h, makeView(2, 0, 8), config, 4, &out));
    try t.expectEqual(@as(usize, 0), lattice_ops.submits);
}
