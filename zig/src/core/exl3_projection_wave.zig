//! A wave of unrouted EXL3 projections on the exact lane: each stage for every launch at once, a barrier between.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_projection.zig");
const units = @import("exl3_projection_units.zig");

const View = x3.View;

/// Launches of one wave (wo_a's groups are the most a served layer has).
pub const max_items = 8;

/// One launch: x [rows][k] bf16 through `m` into y [rows][n], bf16 or fp32.
pub const Item = struct { m: x3.Matrix, x: View, y: View, f32_out: bool = false };

fn slice(bytes: usize) usize {
    return (bytes + 15) & ~@as(usize, 15);
}

/// Scratch the wave needs: `x3.scratchBytes` of every launch, each slice 16-byte aligned.
pub fn scratchBytes(items: []const Item, rows: u32) !usize {
    var need: usize = 0;
    for (items) |it| need += slice(try x3.scratchBytes(it.m.k, it.m.n, rows));
    return need;
}

/// One checked launch of a wave: its kernels' arguments and its own slice of the scratch.
pub const Launch = struct { a: x3.Args, m: x3.Matrix, x: View, y: View, scratch: View, r: x3.Rows };

/// Every rotate_in, a barrier, every sums launch, a barrier, every rotate_out; false (nothing encoded): no wave.
pub fn stages(p: *const x3.Pipelines, e: anytype, launches: []const Launch, trail_barrier: bool) bool {
    var rotate_in = false;
    for (launches) |l| rotate_in = (units.waveShape(p, l.a, l.m.trellis) orelse return false) or rotate_in;
    var issued = false;
    for ([_]units.Part{ .rotate_in, .sums, .rotate_out }) |part| {
        if (part == .rotate_in and !rotate_in) continue;
        if (issued) e.barrier();
        issued = true;
        for (launches) |l|
            units.stagePart(p, e, l.a, l.m.trellis, l.m.suh, l.m.svh, l.m.bias orelse l.m.svh, l.x, l.y, l.scratch, l.r, part);
    }
    if (trail_barrier) e.barrier();
    return true;
}

/// `x3.encode` of independent items (none touches another's output), stages side by side; false: nothing encoded.
pub fn encode(p: *const x3.Pipelines, e: mtl.ComputeEncoder, items: []const Item, rows: u32, scratch: View, trail_barrier: bool) !bool {
    if (items.len < 2 or items.len > max_items or rows == 0) return false;
    if (scratch.offset % 16 != 0 or scratch.buffer.length() -| scratch.offset < try scratchBytes(items, rows)) return false;
    var launches: [max_items]Launch = undefined;
    var off = scratch.offset;
    for (items, launches[0..items.len]) |it, *l| {
        const own: View = .{ .buffer = scratch.buffer, .offset = off };
        off += slice(try x3.scratchBytes(it.m.k, it.m.n, rows));
        const r: x3.Rows = .{ .count = rows, .x_stride = it.m.k, .y_stride = it.m.n, .output = if (it.f32_out) .f32 else .bf16 };
        l.* = .{ .a = try x3.matrixArgs(it.m, it.x, it.y, own, r), .m = it.m, .x = it.x, .y = it.y, .scratch = own, .r = r };
    }
    return stages(p, e, launches[0..items.len], trail_barrier);
}
