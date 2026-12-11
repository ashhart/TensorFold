//! Actual TFP6 launch emission over the existing recording Metal facade, without shader execution.
const std = @import("std");
const t = std.testing;
const storage = @import("recording");
var operations: std.crypto.hash.sha2.Sha256 = undefined;
fn op(tag: u8, index: usize) void {
    operations.update(&.{tag});
    operations.update(std.mem.asBytes(&index));
}
const M = struct {
    pub const Record = storage.Record;
    pub const Buffer = storage.Buffer;
    pub const Pipeline = storage.Pipeline;
    pub const Device = storage.Device;
    pub const Library = storage.Library;
    pub const Size = storage.Size;
    pub const Pass = storage.Pass;
    pub const ComputeEncoder = struct {
        inner: storage.ComputeEncoder,
        pub fn setPipeline(e: @This(), p: Pipeline) void {
            op('p', 0);
            e.inner.setPipeline(p);
        }
        pub fn setBuffer(e: @This(), b: Buffer, at: usize, index: usize) void {
            op('b', index);
            e.inner.setBuffer(b, at, index);
        }
        pub fn setBytes(e: @This(), bytes: []const u8, index: usize) void {
            op('v', index);
            e.inner.setBytes(bytes, index);
        }
        pub fn dispatchGroups(e: @This(), grid: Size, threads: Size) void {
            op('g', 0);
            e.inner.dispatchGroups(grid, threads);
        }
        pub fn dispatchThreads(e: @This(), grid: Size, threads: Size) void {
            op('t', 0);
            e.inner.dispatchThreads(grid, threads);
        }
        pub fn barrier(e: @This()) void {
            op('f', 0);
            e.inner.barrier();
        }
    };
};
const Trace = struct { passes: [8]M.Pass, ops: [32]u8 };
const runtime = @import("src/families/qwen4/metal_tfq6.zig");
const schedule = @import("src/families/qwen4/metal_tfq6_schedule.zig");
const Layer = @import("src/families/qwen4/metal_tfq6_layout.zig").Layer(M);
const Ex = runtime.Experts(M);
const Kind = @import("src/families/qwen4/arena.zig").Kind;
const Tensor = @import("src/families/qwen4/arena.zig").Arena(struct {
    pub const Buffer = M.Buffer;
}).Tensor;
const Session = struct {
    record: *M.Record,
    pub fn encoder(s: *@This()) !M.ComputeEncoder {
        op('e', 0);
        return .{ .inner = .{ .record = s.record } };
    }
};
const Gpu = struct {
    c: struct { hidden: usize = 128, intermediate: usize = 128 } = .{},
    backend: struct { commands: ?*Session },
};

fn tensor(r: *M.Record, rows: usize, width: usize, kind: Kind) !Tensor {
    const bytes = rows * width * kind.bytes();
    return .{ .buffer = try r.device().buffer(bytes + 64, 0), .offset = 64, .rows = rows, .width = width, .kind = kind, .allocation_bytes = bytes };
}

fn record(r: *M.Record, rows: usize, on: ?bool) !Trace {
    operations = .init(.{});
    const first = r.allocations.items.len;
    const tiles = (rows * 8 + 15) / 16 + 256;
    const sidecar = try r.device().buffer(512, 0);
    const descs = try r.device().buffer(3 * 257 * 40, 0);
    var layers = [_]Layer{.{ .mapping = undefined, .sidecar = sidecar, .descs = descs, .scales_offset = 64, .vectors_offset = 128, .words_offset = 256 }};
    var ex: Ex = .{ .a = t.allocator, .io = t.io, .tiles = try r.device().buffer(tiles * 16, 0), .slots = try r.device().buffer(rows * 8 * 4, 0), .layers = &layers, .rows = @intCast(rows), .pipes = undefined };
    for (&ex.pipes, 0..) |*p, i| p.* = .{ .id = @ptrFromInt(i + 1) };
    // The same test runs against frozen main, whose emitter has no scheduling switch yet.
    if (@hasField(Ex, "tight_tiles")) if (on) |v| {
        ex.tight_tiles = v;
    };
    var session: Session = .{ .record = r };
    var gpu: Gpu = .{ .backend = .{ .commands = &session } };
    const x = try tensor(r, rows, 128, .bf16);
    const logits = try tensor(r, rows, 256, .bf16);
    const shared_gate = try tensor(r, rows, 1, .bf16);
    const shared = try tensor(r, rows, 128, .bf16);
    const shared_act = try tensor(r, rows, 128, .bf16);
    const picks = try tensor(r, rows, 8, .i32);
    const weights = try tensor(r, rows, 8, .bf16);
    const acts = try tensor(r, rows, 8 * 128, .bf16);
    const expert_out = try tensor(r, rows, 8 * 128, .bf16);
    const y = try tensor(r, rows, 128, .bf16);
    r.pass_count = 0;
    try ex.shared(&gpu, 0, x, shared_act, shared);
    try ex.forward(&gpu, 0, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
    try t.expectEqual(@as(usize, 8), r.pass_count);
    var out: [8]M.Pass = r.passes[0..8].*;
    // Allocation addresses differ across recordings; normalize identity while retaining every byte offset and size.
    for (&out) |*pass| {
        pass.output = null;
        for (&pass.buffers) |*b| if (b.buffer) |buf| {
            b.id = for (r.allocations.items[first..], 0..) |allocation, i| {
                if (allocation == buf.id) break i + 1;
            } else unreachable;
            b.offset = buf.length();
            b.buffer = null;
        };
    }
    return .{ .passes = out, .ops = operations.finalResult() };
}

fn signature(trace: Trace) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(&trace.ops);
    for (trace.passes) |p| {
        for ([_]usize{ p.pipe, p.grid.width, p.grid.height, p.grid.depth, p.threads.width, p.threads.height, p.threads.depth, @intFromBool(p.direct) }) |v|
            h.update(std.mem.asBytes(&v));
        for (p.buffers) |b| for ([_]usize{ b.id, b.off, b.offset }) |v| h.update(std.mem.asBytes(&v));
        h.update(std.mem.asBytes(&p.values));
        h.update(std.mem.asBytes(&p.lengths));
    }
    return h.finalResult();
}

test "Qwen4 TFP6 scheduling: default and off preserve every frozen-main launch and binding" {
    try t.expectEqual(@as(usize, 344), @sizeOf(Ex));
    try t.expectEqual(@as(usize, 8), @alignOf(Ex));
    var shader_hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(@import("src/families/qwen4/metal_tfq6_sources.zig").source, &shader_hash, .{});
    try t.expectEqualStrings("39398cf7db121d1121847cf5be6926e37793dcf84a5e982327bad5e37f947856", &std.fmt.bytesToHex(shader_hash, .lower));
    try t.expect(!schedule.default_on);
    if (@hasField(Ex, "tight_tiles")) try t.expect(!try schedule.enabled());
    const frozen = [_][]const u8{
        "97b620836a9e030e648941b9af0d7a39c701885245c55301d514bc763ada0ef3",
        "828f9fc86e3d98dff5a6720402423b8fba909f3101e17270d69876b72bf87f16",
        "f29943b064ef626b2fbcc725622ce953cb97849cd66dee19f0eb44831b8d9673",
        "c79c634d32da2f5018cb3394944e98baa453c8ed19fe7bfdfab1b4dc2fdf7142",
        "e310e357187452001fec0b7f5d12ad00b1edf2cae568b44cba64901d8046e060",
        "095c8dc79ec4e231016b6b6ce55a910479984476bc5e5ee867e924d700e69cec",
        "95b2189394e179c32964950b121b348b920e87588da88a77d926577b6efec3a7",
        "a9e877e537db915724b10065ff3fefd2b5701292545b7daa41ecb55f61aa2d44",
    };
    for ([_]usize{ 1, 2, 4, 8, 16, 17, 32, 128 }, frozen) |rows, want| {
        var r: M.Record = .{ .gpa = t.allocator, .record_passes = true };
        defer r.deinit();
        const initial = try record(&r, rows, null);
        try t.expectEqualStrings(want, &std.fmt.bytesToHex(signature(initial), .lower));
        const off = try record(&r, rows, false);
        try t.expectEqualDeep(initial, off);
        for (initial.passes, [_]usize{ 2, 3, 4, 5, 1, 3, 4, 6 }) |pass, pipe| try t.expectEqual(pipe, pass.pipe);
        const capacity = (rows * 8 + 15) / 16 + 256;
        for ([_]usize{ 5, 6 }) |i| {
            try t.expectEqual(capacity, off.passes[i].grid.width);
            try t.expectEqual(@as(usize, 256), off.passes[i].threads.width);
        }
        try t.expectEqual((rows + 15) / 16, off.passes[1].grid.width);
        try t.expectEqual((rows + 15) / 16, off.passes[2].grid.width);
    }
}

test "Qwen4 TFP6 scheduling: on removes only padded expert groups at every row count" {
    for (1..129) |rows| {
        var r: M.Record = .{ .gpa = t.allocator, .record_passes = true };
        defer r.deinit();
        var off = try record(&r, rows, false);
        const on = try record(&r, rows, true);
        const expected = if (rows <= 16) rows * 8 else (rows * 8 + 15) / 16 + 256;
        for ([_]usize{ 5, 6 }) |i| {
            try t.expectEqual(expected, on.passes[i].grid.width);
            off.passes[i].grid.width = expected;
        }
        try t.expectEqualDeep(off, on);
    }
    try t.expectEqual(@as(usize, 999), schedule.gridTiles(999, std.math.maxInt(usize), 8, true));
    try t.expectEqual(@as(usize, 999), schedule.gridTiles(999, 16, std.math.maxInt(usize), true));
}

test "Qwen4 TFP6 scheduling: main's bucket prefix stays covered, including all expert occupancies" {
    for (1..17) |rows| for (1..rows * 8 + 1) |occupancy| {
        var counts: [256]usize = @splat(0);
        for (0..rows * 8) |i| counts[(i / occupancy) % counts.len] += 1;
        var valid: usize = 0;
        var units: usize = 0;
        for (counts) |n| {
            valid += (n + 15) / 16;
            units += n;
        }
        const capacity = (rows * 8 + 15) / 16 + 256;
        const groups = schedule.gridTiles(capacity, rows, 8, true);
        try t.expect(valid <= groups and groups <= capacity and units == rows * 8);
    };
}
