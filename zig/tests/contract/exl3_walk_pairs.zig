//! Device pairs use the production emitter with a forwarding observer and a changed-store control in every cell.
const std = @import("std");
const m = @import("metal");
const ex = @import("tensorfold").exl3_projection;
const sources = @import("kernel_sources");
const rig = @import("rig.zig");
const checks = @import("exl3_split_checks.zig");
const Trace = @import("exl3_walk_trace.zig").Trace(m);
fn view(v: rig.Ref) ex.View {
    return .{ .buffer = v.buf, .offset = v.off };
}
fn run(p: anytype) !Trace {
    const pass = p.rig.begin();
    const lean = p.v.book == .mul1;
    var trace: Trace = .{ .inner = pass.e, .walk = if (lean) p.pipes.row_walk_mul1 else p.pipes.row_walk, .fused = .{ p.pipes.row_walk_rot, p.pipes.row_walk_rot_mul1 }, .rotate_in = p.pipes.rotate_in, .split = if (lean) p.pipes.row_split_mul1.? else p.pipes.row_split.?, .reduce = p.pipes.row_reduce.?, .n = p.shape.n, .slices = p.pipes.split_k };
    const rows: ex.Rows = .{ .count = 1, .x_stride = p.shape.k, .y_stride = p.shape.n, .output = p.v.out };
    const a = try ex.matrixArgs(p.m, view(p.x), view(p.y), view(p.scratch), rows);
    ex.stagesOn(&p.pipes, &trace, a, p.m.trellis, p.m.suh, p.m.svh, p.m.bias orelse p.m.svh, view(p.scratch), view(p.x), view(p.y), view(p.scratch), rows, .{ .indexed = false });
    try p.rig.finish(pass);
    return trace;
}

/// One cell: the fused launch against the default projection, its fallback and its planted control.
fn cell(comptime Proj: type, a: std.mem.Allocator, device: m.Device, queue: m.Queue, bad_rot: m.Pipeline, bad_rot_lean: m.Pipeline, halves: u16, book: ex.format.Codebook, out: ex.Output, slices: u32, n: usize, k: usize, signs: bool) !void {
    var p = try Proj.init(a, device, queue, .{ .halves = halves, .book = book, .out = out, .split = slices, .signs = signs }, "dsv41 exl3 observed pair");
    defer p.deinit();
    const shape: @FieldType(Proj, "shape") = .{ .rows = 1, .n = n, .k = k };
    try std.testing.expect(try p.prepare(shape, .random, 0xfa11));
    const sums_at = try ex.rotatedBytes(shape.k, 1);
    const sums_len = shape.n * 4;
    const out_len = shape.n * (if (out == .f32) @as(usize, 4) else 2);
    const default = try a.dupe(u8, try p.replaced());
    defer a.free(default);
    const walk = try run(&p);
    try walk.requireWalk();
    try walk.requireFused();
    const walk_out = try a.dupe(u8, p.rig.bytes(p.y, out_len));
    defer a.free(walk_out);
    const walk_sums = try a.dupe(u8, p.rig.bytes(p.scratch, sums_at + sums_len)[sums_at..]);
    defer a.free(walk_sums);
    try checks.requireExact(default, walk_out);
    {
        const off = checks.WalkOff(ex.Pipelines).init(&p.pipes);
        defer off.deinit();
        const fallback = try run(&p);
        try fallback.requireFallback();
        try checks.requireExact(walk_out, p.rig.bytes(p.y, out_len));
        try checks.requireExact(walk_sums, p.rig.bytes(p.scratch, sums_at + sums_len)[sums_at..]);
    }
    const saved_general = p.pipes.row_walk_rot;
    const saved_lean = p.pipes.row_walk_rot_mul1;
    p.pipes.row_walk_rot = bad_rot;
    p.pipes.row_walk_rot_mul1 = bad_rot_lean;
    defer {
        p.pipes.row_walk_rot = saved_general;
        p.pipes.row_walk_rot_mul1 = saved_lean;
    }
    const planted = try run(&p);
    try planted.requireFused();
    try std.testing.expectError(error.InexactSplitOutput, checks.requireExact(walk_sums, p.rig.bytes(p.scratch, sums_at + sums_len)[sums_at..]));
    try std.testing.expectError(error.InexactSplitOutput, checks.requireExact(walk_out, p.rig.bytes(p.y, out_len)));
    std.debug.print("EXL3_PAIRED halves={d} book={t} slices={d} output={t} k={d} signs={d} walk=1 fused=1 rotations=0 fallback=2 raw_equal=true final_equal=true control=red\n", .{ halves, book, slices, out, k, @intFromBool(signs) });
}

/// One pre-rotated cell: k > 8192 keeps the fused walk off the row, rotate_in + row_walk and its controls run.
fn fallbackCell(comptime Proj: type, a: std.mem.Allocator, device: m.Device, queue: m.Queue, bad_general: m.Pipeline, bad_lean: m.Pipeline, book: ex.format.Codebook) !void {
    var p = try Proj.init(a, device, queue, .{ .halves = 6, .book = book, .out = .f32, .split = 24 }, "dsv41 exl3 pre-rotated fallback");
    defer p.deinit();
    const shape: @FieldType(Proj, "shape") = .{ .rows = 1, .n = 512, .k = 8320 };
    try std.testing.expect(try p.prepare(shape, .random, 0xfa11));
    const sums_at = try ex.rotatedBytes(shape.k, 1);
    const sums_len = shape.n * 4;
    const out_len = shape.n * 4;
    const default = try a.dupe(u8, try p.replaced());
    defer a.free(default);
    const walk = try run(&p);
    try walk.requireRotated();
    const walk_out = try a.dupe(u8, p.rig.bytes(p.y, out_len));
    defer a.free(walk_out);
    const walk_sums = try a.dupe(u8, p.rig.bytes(p.scratch, sums_at + sums_len)[sums_at..]);
    defer a.free(walk_sums);
    try checks.requireExact(default, walk_out);
    {
        const off = checks.WalkOff(ex.Pipelines).init(&p.pipes);
        defer off.deinit();
        const fallback = try run(&p);
        try fallback.requireFallback();
        try checks.requireExact(walk_out, p.rig.bytes(p.y, out_len));
        try checks.requireExact(walk_sums, p.rig.bytes(p.scratch, sums_at + sums_len)[sums_at..]);
    }
    const lean = book == .mul1;
    const saved = if (lean) p.pipes.row_walk_mul1 else p.pipes.row_walk;
    if (lean) p.pipes.row_walk_mul1 = bad_lean else p.pipes.row_walk = bad_general;
    defer {
        if (lean) p.pipes.row_walk_mul1 = saved else p.pipes.row_walk = saved;
    }
    const planted = try run(&p);
    try planted.requireRotated();
    try std.testing.expectError(error.InexactSplitOutput, checks.requireExact(walk_sums, p.rig.bytes(p.scratch, sums_at + sums_len)[sums_at..]));
    try std.testing.expectError(error.InexactSplitOutput, checks.requireExact(walk_out, p.rig.bytes(p.y, out_len)));
    std.debug.print("EXL3_PREROTATED book={t} slices=24 output=f32 k=8320 walk=1 rotations=1 fallback=2 raw_equal=true final_equal=true control=red\n", .{book});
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
    const bad_general = try rig.pipeline(device, text, "tf_exl3_matmul_row_walk");
    defer bad_general.deinit();
    const bad_lean = try rig.pipeline(device, text, "tf_exl3_matmul_row_walk_mul1");
    defer bad_lean.deinit();
    const bad_rot = try rig.pipeline(device, text, "tf_exl3_matmul_row_walk_rot");
    defer bad_rot.deinit();
    const bad_rot_lean = try rig.pipeline(device, text, "tf_exl3_matmul_row_walk_rot_mul1");
    defer bad_rot_lean.deinit();
    var ran: usize = 0;
    for ([_]ex.format.Codebook{ .mcg, .mul1 }) |book| for ([_]u32{ 7, 16, 24 }) |slices| for ([_]ex.Output{ .bf16, .f32 }) |out| {
        try cell(Proj, a, device, queue, bad_rot, bad_rot_lean, 6, book, out, slices, 512, 5120, false);
        ran += 1;
    };
    for ([_]u16{ 4, 8, 10, 12, 16 }) |halves| for ([_]ex.format.Codebook{ .mcg, .mul1, .inst3 }) |book| {
        try cell(Proj, a, device, queue, bad_rot, bad_rot_lean, halves, book, .f32, 24, 512, 5120, false);
        ran += 1;
    };
    for ([_]ex.format.Codebook{ .mcg, .mul1 }) |book| {
        try cell(Proj, a, device, queue, bad_rot, bad_rot_lean, 6, book, .f32, 24, 5120, 8192, false);
        ran += 1;
    }
    for ([_]ex.format.Codebook{ .mcg, .mul1 }) |book| {
        try cell(Proj, a, device, queue, bad_rot, bad_rot_lean, 6, book, .f32, 24, 512, 5120, true);
        ran += 1;
    }
    for ([_]ex.format.Codebook{ .mcg, .mul1 }) |book| {
        try fallbackCell(Proj, a, device, queue, bad_general, bad_lean, book);
        ran += 1;
    }
    try std.testing.expectEqual(@as(usize, 33), ran);
}
