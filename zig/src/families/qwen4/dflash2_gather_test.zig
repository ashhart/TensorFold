//! Actual gather shader bytes and the production draft frame against the existing copy-based proposer.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const gather = @import("dflash2_tap_gather.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const lt = @import("dflash2_lanes_test.zig");
const E = @import("engine.zig").Engine(n.G);
const HK = @import("dflash2_host_kernels.zig").Kernels(n.B);
const ex = @import("qwen27_dflash").execution;
const fixtures = @import("qwen27_dflash").fixtures;
const op = @import("qwen27_dflash").operators;
extern fn tf_q4d2_metal_gather([*]const u16, [*]u16, *const gather.Params) void;

test "Qwen4 DFlash2 Metal gather: raw words equal copies at wrap, scattered rows and vector tile edges" {
    try t.expectEqual(@as(usize, 96), @sizeOf(gather.Params));
    try t.expectEqual(@as(usize, 32), @offsetOf(gather.Params, "row_idx"));
    for ([_]usize{ 8, 2040, 2048, 2056, 4096 }) |hidden| {
        const ring = 137;
        const taps = 3;
        const src = try a.alloc(u16, taps * ring * hidden);
        defer a.free(src);
        for (src, 0..) |*v, i| v.* = @truncate(i *% 4051 +% 0x7f80);
        const original = try a.dupe(u16, src);
        defer a.free(original);
        for ([_]usize{ 1, 7, 16, 128 }) |count| for ([_]usize{ 0, ring - 1, std.math.maxInt(u32) + @as(usize, 7) }) |start| {
            const got = try a.alloc(u16, count * taps * hidden + 16);
            defer a.free(got);
            @memset(got, 0xa5a5);
            const p = try gather.plan(start, count, null, taps, ring, hidden);
            for (0..5) |_| tf_q4d2_metal_gather(src.ptr, got.ptr, &p);
            for (0..count) |i| for (0..taps) |k| {
                const from = (k * ring + (start + i) % ring) * hidden;
                try t.expectEqualSlices(u16, src[from..][0..hidden], got[(i * taps + k) * hidden ..][0..hidden]);
            };
            try t.expect(std.mem.allEqual(u16, got[got.len - 16 ..], 0xa5a5));
        };
        const rows = [_]u32{ 15, 0, 7, 7, 2 };
        const p = try gather.plan(ring - 3, rows.len, &rows, taps, ring, hidden);
        const got = try a.alloc(u16, rows.len * taps * hidden);
        defer a.free(got);
        tf_q4d2_metal_gather(src.ptr, got.ptr, &p);
        for (rows, 0..) |r, i| for (0..taps) |k| {
            const from = (k * ring + (ring - 3 + r) % ring) * hidden;
            try t.expectEqualSlices(u16, src[from..][0..hidden], got[(i * taps + k) * hidden ..][0..hidden]);
        };
        try t.expectEqualSlices(u16, original, src);
    }
    try t.expectError(error.DraftOperatorShape, gather.plan(0, 0, null, 2, 16, 256));
    try t.expectError(error.DraftOperatorShape, gather.plan(0, 17, &@as([17]u32, @splat(0)), 2, 16, 256));
    try t.expectError(error.DraftOperatorShape, gather.plan(0, 1, null, 2, 16, 255));
}

const K = struct {
    base: HK,
    e: *E,
    enabled: bool = true,
    fail: bool = false,
    calls: usize = 0,
    selected: ?@import("arena.zig").Arena(n.B).Tensor = null,
    in_frame: usize = 0,
    standalone: usize = 0,
    pub fn hasGatherTaps(k: *const K) bool {
        return k.enabled;
    }
    pub fn gatherTapsRows(k: *K, src: n.B.Buffer, dst: n.B.Buffer, p: gather.Params) !void {
        try t.expect(k.e.gpu.arena != null);
        if (k.fail) return error.PlantedGather;
        k.calls += 1;
        tf_q4d2_metal_gather(@ptrCast(@alignCast(src.ptr)), @ptrCast(@alignCast(dst.ptr)), &p);
    }
    pub fn rms(k: *K, x: anytype, w: anytype, h: u32, d: u32, eps: f32, y: anytype) !void {
        return k.base.rms(x, w, h, d, eps, y);
    }
    pub fn rope(k: *K, x: anytype, pos: []const u64, h: u32, d: u32, theta: f64, y: anytype) !void {
        return k.base.rope(x, pos, h, d, theta, y);
    }
    pub fn conv(k: *K, x: anytype, dy: anytype, b: anytype, r: anytype, br: u32, g: u32, bl: u32, y: anytype) !void {
        return k.base.conv(x, dy, b, r, br, g, bl, y);
    }
    pub fn attend(k: *K, s: HK.Attend_, scratch: anytype, y: anytype) !void {
        return k.base.attend(s, scratch, y);
    }
    pub fn topk(k: *K, x: anytype, kk: u32, ids: []u32, values: []f32) !void {
        try t.expect(k.e.gpu.arena == null);
        k.standalone += 1;
        return k.base.topk(x, kk, ids, values);
    }
    pub fn encodeTopkInFrame(k: *K, x: anytype, _: u32) !void {
        try t.expect(k.e.gpu.arena != null);
        k.in_frame += 1;
        k.selected = x;
    }
    pub fn readTopkResult(k: *K, rows: usize, vocab: usize, kk: u32, ids: []u32, values: []f32) !void {
        try t.expect(k.e.gpu.arena == null);
        const x = k.selected orelse return error.MissingSelection;
        try t.expectEqual(rows, x.rows);
        try t.expectEqual(vocab, x.width);
        k.selected = null;
        return k.base.topk(x, kk, ids, values);
    }
};
const O = @import("dflash2_ops.zig").Ops(E, K);

test "Qwen4 DFlash2 gather: open and submitted frames retain the same real lattice" {
    var f = try lt.Fx.open(1);
    defer f.deinit();
    var store = try fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    var k: K = .{ .base = .{ .a = a, .b = f.b }, .e = f.e };
    const o = try O.init(a, f.e, &k, &graph, 1);
    defer o.deinit();
    var first: ?op.Lattice = null;
    defer if (first) |*l| l.deinit();
    for ([_]bool{ false, true }) |submitted| {
        const frame = try o.openFrame();
        defer o.closeFrame(frame);
        const logits = try o.takeBuf(2, graph.config.vocab);
        const hidden = try o.takeBuf(2, graph.config.rank);
        const raw = std.mem.bytesAsSlice(u16, logits.buffer[logits.offset..][0 .. 2 * logits.rows * logits.width]);
        for (raw, 0..) |*value, i| value.* = @import("dflash2_host_kernels.zig").bf(@floatFromInt(i % logits.width));
        @memset(hidden.buffer[hidden.offset..][0 .. 2 * hidden.rows * hidden.width], 0);
        const head: op.Head = .{ .logits = try o.makeView(logits) };
        const projected = try o.makeView(hidden);
        if (submitted) try o.submit();
        var lattice = try o.readLattice(frame, head, projected, graph.config);
        try t.expectEqual(graph.config.vocab - 1, lattice.candidates[0]);
        if (first) |want| {
            defer lattice.deinit();
            try t.expectEqualSlices(u32, want.candidates, lattice.candidates);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want.unary), std.mem.sliceAsBytes(lattice.unary));
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want.projected), std.mem.sliceAsBytes(lattice.projected));
        } else first = lattice;
    }
    try t.expectEqual(@as(usize, 1), k.in_frame);
    try t.expectEqual(@as(usize, 1), k.standalone);
}

test "Qwen4 DFlash2 gather: deferred gather preserves proposal lattice and owns failure cleanup" {
    var f = try lt.Fx.open(1);
    defer f.deinit();
    var store = try fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    lt.seed(&store);
    var graph = try store.graph(a);
    defer graph.deinit();
    try f.e.keepFeatures(graph.config.tapIds());
    const slot = try f.e.lease();
    defer f.e.release(slot) catch unreachable;
    slot.rows_end = 48;
    for (std.mem.bytesAsSlice(u16, slot.rows.?), 0..) |*v, i| v.* = @import("dflash2_host_kernels.zig").bf(@as(f32, @floatFromInt(i % 131)) / 128 - 0.5);
    const original = try a.dupe(u8, slot.rows.?);
    defer a.free(original);
    var k: K = .{ .base = .{ .a = a, .b = f.b }, .e = f.e };
    const o = try O.init(a, f.e, &k, &graph, 1);
    defer o.deinit();
    var first: ?op.Lattice = null;
    defer if (first) |*lattice| lattice.deinit();
    for ([_]bool{ false, true }) |enabled| {
        k.enabled = enabled;
        const cache = try o.reset(0);
        const v = try o.tapView(slot, 45, 3);
        const before = k.calls;
        const pos = [_]u64{ 0, 1, 2 };
        try t.expectEqual(before, k.calls);
        try ex.append(o.ops(), &graph, .{ .mode = .bf16_reference }, .{ .cache = cache, .begin = 0, .end = 0 }, v, &pos, .{ .cache = cache, .begin = 0, .end = 3 });
        if (enabled) try t.expectEqual(before + 1, k.calls);
        var lattice = try ex.forwardBlock(o.ops(), &graph, .{ .mode = .bf16_reference }, .{ .cache = cache, .begin = 0, .end = 3 }, 3, graph.config.block);
        if (first) |want| {
            defer lattice.deinit();
            try t.expectEqualSlices(u32, want.candidates, lattice.candidates);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want.unary), std.mem.sliceAsBytes(lattice.unary));
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want.projected), std.mem.sliceAsBytes(lattice.projected));
        } else first = lattice;
    }
    try t.expectEqualSlices(u8, original, slot.rows.?);
    var rows = [_]u32{ 2, 0, 2 };
    const want = try f.b.allocate(3 * f.e.featureRowBytes());
    defer f.b.release(want);
    for (rows, 0..) |r, i| try f.e.copyTaps(slot, 45 + r, 1, want, i * f.e.featureRowBytes());
    _ = try o.tapViewRows(slot, 45, 3, &rows);
    @memset(&rows, 0);
    const scatter_frame = try o.ops().vtable.begin(o);
    o.ops().vtable.release(o, scatter_frame);
    try t.expectEqualSlices(u8, want, o.taps.buffer[0..want.len]);
    k.fail = true;
    _ = try o.tapView(slot, 45, 3);
    try t.expectError(error.PlantedGather, o.ops().vtable.begin(o));
    try t.expect(o.submitted and f.e.gpu.arena == null);
    k.fail = false;
    const frame = try o.ops().vtable.begin(o);
    o.ops().vtable.release(o, frame);
    try t.expectError(error.Qwen4FeatureRows, o.tapView(slot, std.math.maxInt(u64), 3));
    const calls = k.calls;
    const empty_frame = try o.ops().vtable.begin(o);
    o.ops().vtable.release(o, empty_frame);
    try t.expectEqual(calls, k.calls);
}
