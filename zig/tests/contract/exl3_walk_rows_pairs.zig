//! A walk launch of 2 to 16 rows against each row's own launch: final bytes, raw sums, dispatch and a control.
const std = @import("std");
const m = @import("metal");
const ex = @import("tensorfold").exl3_projection;
const sources = @import("kernel_sources");
const rig = @import("rig.zig");
const checks = @import("exl3_split_checks.zig");
const Trace = @import("exl3_walk_trace.zig").Trace(m);

const all_counts = [_]usize{ 2, 3, 4, 5, 8, 16 };

fn view(v: rig.Ref, extra: usize) ex.View {
    return .{ .buffer = v.buf, .offset = v.off + extra };
}

/// Every row in one launch into `yb` through the production emitter, observed.
fn runRows(p: anytype) !Trace {
    const s = p.shape;
    const set = p.pipes.rows_walk orelse return error.WalkRowsUnavailable;
    const tile = ex.walk_rows.tile(s.rows);
    const rp = ex.walk_rows.tiles[tile];
    const pass = p.rig.begin();
    var trace: Trace = .{ .inner = pass.e, .walk = set[tile], .rotate_in = p.pipes.rotate_in, .split = p.pipes.row_split.?, .reduce = p.pipes.row_reduce.?, .n = s.n, .slices = p.v.split, .groups = (s.rows + rp - 1) / rp };
    const rows: ex.Rows = .{ .count = s.rows, .x_stride = s.k, .y_stride = s.n, .output = p.v.out };
    const a = try ex.matrixArgs(p.m, view(p.x, 0), view(p.yb, 0), view(p.scratch_b, 0), rows);
    ex.stagesOn(&p.pipes, &trace, a, p.m.trellis, p.m.suh, p.m.svh, p.m.bias orelse p.m.svh, view(p.scratch_b, 0), view(p.x, 0), view(p.yb, 0), view(p.scratch_b, 0), rows, .{ .indexed = false });
    try p.rig.finish(pass);
    return trace;
}

/// The same trellis two bytes into a buffer of its own: the walks' 16-bit word loads.
fn shiftTrellis(p: anytype) !void {
    const words = std.mem.sliceAsBytes(p.words);
    const padded = try p.a.alloc(u8, words.len + 2);
    defer p.a.free(padded);
    @memset(padded[0..2], 0);
    @memcpy(padded[2..], words);
    p.m.trellis = view(try p.rig.input(padded), 2);
}

/// Every row's fp32 sums: the launch of all rows against each row's own launch.
fn requireSums(p: anytype) !void {
    const s = p.shape;
    const own = try ex.scratchBytes(s.k, s.n, 1);
    const own_at = try ex.rotatedBytes(s.k, 1);
    const all = p.rig.bytes(p.scratch_b, try ex.scratchBytes(s.k, s.n, s.rows))[try ex.rotatedBytes(s.k, s.rows)..];
    for (0..s.rows) |r| {
        const one = p.rig.bytes(p.scratch, (r + 1) * own)[r * own + own_at ..][0 .. s.n * 4];
        try checks.requireExact(one, all[r * s.n * 4 ..][0 .. s.n * 4]);
    }
}

const Cell = struct { halves: u16, book: ex.format.Codebook, out: ex.Output = .f32, slices: u32 = 16, n: usize = 512, k: usize = 5120, shift: bool = false, counts: []const usize = &all_counts };

/// One width and slice count at each row count: equal bytes and sums, one observed walk, and the control red.
fn cell(comptime Proj: type, a: std.mem.Allocator, device: m.Device, queue: m.Queue, bad: ex.walk_rows.Pipes, v: Cell) !usize {
    var p = try Proj.init(a, device, queue, .{ .halves = v.halves, .book = v.book, .out = v.out, .split = v.slices }, "dsv41 exl3 walk rows pair");
    defer p.deinit();
    const es: usize = if (v.out == .f32) 4 else 2;
    for (v.counts) |count| {
        const shape: @FieldType(Proj, "shape") = .{ .rows = count, .n = v.n, .k = v.k };
        try std.testing.expect(try p.prepare(shape, .random, 0xd5a0 + count));
        if (v.shift) try shiftTrellis(&p);
        const len = count * v.n * es;
        try p.run();
        const walk = try runRows(&p);
        try walk.requireRotated();
        try checks.requireExact(p.rig.bytes(p.y, len), p.rig.bytes(p.yb, len));
        try requireSums(&p);
        const saved = p.pipes.rows_walk;
        p.pipes.rows_walk = bad;
        defer p.pipes.rows_walk = saved;
        const planted = try runRows(&p);
        try planted.requireRotated();
        try std.testing.expectError(error.InexactSplitOutput, checks.requireExact(p.rig.bytes(p.y, len), p.rig.bytes(p.yb, len)));
    }
    std.debug.print("EXL3_WALK_ROWS halves={d} book={t} slices={d} output={t} n={d} k={d} shifted={d} counts={d} final_equal=true raw_equal=true control=red\n", .{ v.halves, v.book, v.slices, v.out, v.n, v.k, @intFromBool(v.shift), v.counts.len });
    return v.counts.len;
}

/// The shared expert's gate/up launch at each row count against each row's own gate/up launch, and its control.
fn gateUp(comptime Proj: type, a: std.mem.Allocator, device: m.Device, queue: m.Queue, bad: ex.walk_rows.Pipes, halves: u16, book: ex.format.Codebook) !usize {
    var p = try Proj.init(a, device, queue, .{ .halves = halves, .book = book, .split = 16 }, "dsv41 exl3 walk rows gate/up");
    defer p.deinit();
    var q = try ex.gate_up.Pipelines.load(device);
    defer q.deinit();
    const n: usize = 2304;
    const k: usize = 5120;
    for (all_counts) |count| {
        const shape: @FieldType(Proj, "shape") = .{ .rows = count, .n = n, .k = k };
        try std.testing.expect(try p.prepare(shape, .random, 0x6a7e + count));
        const len = count * n * 2;
        const one = try p.rig.scratch(2 * len);
        const all = try p.rig.scratch(2 * len);
        const scratch = try p.rig.scratch(try ex.gate_up.scratchBytes(k, n, count));
        const limit: f32 = 10.0;
        for ([_]bool{ false, true }) |plant| {
            const saved = p.pipes.rows_walk;
            if (plant) p.pipes.rows_walk = bad;
            defer p.pipes.rows_walk = saved;
            const pass = p.rig.begin();
            if (!plant) for (0..count) |r| {
                try ex.gate_up.encode(&p.pipes, &q, pass.e, p.m, p.m, view(p.x, r * k * 2), view(one, r * n * 2), view(one, len + r * n * 2), view(scratch, 0), .{ .count = 1, .x_stride = k, .y_stride = n }, limit);
            };
            try ex.gate_up.encode(&p.pipes, &q, pass.e, p.m, p.m, view(p.x, 0), view(all, 0), view(all, len), view(scratch, 0), .{ .count = count, .x_stride = k, .y_stride = n }, limit);
            try p.rig.finish(pass);
            const equal = checks.requireExact(p.rig.bytes(one, 2 * len), p.rig.bytes(all, 2 * len));
            if (plant) try std.testing.expectError(error.InexactSplitOutput, equal) else try equal;
        }
    }
    std.debug.print("EXL3_WALK_ROWS_GATE_UP halves={d} book={t} slices=16 counts={d} y_equal=true yq_equal=true control=red\n", .{ halves, book, all_counts.len });
    return all_counts.len;
}

pub fn paired(comptime Proj: type) !void {
    const device = try m.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    const kept = "sums[nb + lane] = high + low;";
    if (std.mem.count(u8, sources.core_exl3_walk, kept) != 3) return error.ControlNotPlanted;
    const text = try std.mem.replaceOwned(u8, a, sources.core_exl3_walk, kept, "sums[nb + lane] = 0.0f;");
    defer a.free(text);
    const lib = try m.Library.fromSource(device, text, m.CompileOptions.mlx());
    defer lib.deinit();
    const bad = ex.walk_rows.load(device, lib) orelse return error.ControlNotPlanted;
    defer ex.walk_rows.deinit(&bad);
    var ran: usize = 0;
    // every width class at the served slice count; one-row launches of k <= 8192 are the fused rotate_in walk
    const widths = [_]struct { u16, ex.format.Codebook }{ .{ 12, .mcg }, .{ 16, .mcg }, .{ 6, .mcg }, .{ 5, .mcg }, .{ 4, .mul1 }, .{ 6, .mul1 }, .{ 8, .mul1 }, .{ 10, .mul1 }, .{ 12, .mul1 }, .{ 5, .mul1 }, .{ 12, .inst3 } };
    for (widths) |w| ran += try cell(Proj, a, device, queue, bad, .{ .halves = w[0], .book = w[1] });
    // slice counts that split the K blocks unevenly, bf16 out, 16-bit word loads, and a pre-rotated one-row launch
    for ([_]struct { u16, ex.format.Codebook }{ .{ 12, .mcg }, .{ 16, .mcg }, .{ 6, .mul1 } }) |w| for ([_]u32{ 7, 24 }) |slices| {
        ran += try cell(Proj, a, device, queue, bad, .{ .halves = w[0], .book = w[1], .out = .bf16, .slices = slices, .n = 384, .k = 1408, .shift = true });
        ran += try cell(Proj, a, device, queue, bad, .{ .halves = w[0], .book = w[1], .out = .bf16, .slices = slices, .n = 256, .k = 8320 });
    };
    // a wide output as the vocab head is, at the verify window
    ran += try cell(Proj, a, device, queue, bad, .{ .halves = 16, .book = .mcg, .n = 32768, .counts = &.{8} });
    ran += try gateUp(Proj, a, device, queue, bad, 12, .mcg);
    ran += try gateUp(Proj, a, device, queue, bad, 6, .mul1);
    try std.testing.expectEqual(@as(usize, 11 * 6 + 12 * 6 + 1 + 2 * 6), ran);
}
