//! Guarded raw-output parity for the expanded EXLR8 split-K dispatch shape.
const std = @import("std");
const rig_ = @import("rig.zig");

pub const name = "metal EXLR8 v4 split-K exact (32 jobs, 64 blocks, rows 1 and 2)";

pub fn check(comptime ex: type, comptime op: type, rig: *rig_.Rig, p: *const op.Pipelines) !void {
    const blocks = 64;
    const job_count = 32;
    const width = job_count * 128;
    const d = try ex.qualification.Data.init(rig.a, try ex.codec.Trellis.init(8, .mul1), blocks);
    defer d.deinit();
    const w = try rig.input(d.bytes);
    for (d.bases) |*base| base.* += w.off;
    const bases = try rig.input(std.mem.sliceAsBytes(d.bases));
    const scales = try rig.input(std.mem.sliceAsBytes(d.scales));
    var jobs: [job_count]ex.job.Job = undefined;
    for (&jobs, 0..) |*dst, i| {
        dst.* = d.job();
        dst.base = @intCast(bases.off / 8);
        dst.in_scale = @intCast(scales.off / 2);
        dst.y_col = @intCast(i * 128);
    }
    const j = try rig.input(std.mem.sliceAsBytes(&jobs));
    const x = try rig.input(std.mem.sliceAsBytes(d.x[0 .. 2 * blocks * 128]));
    for (1..3) |rows| {
        const len = rows * width * @sizeOf(u32);
        const baseline = try rig.output(len);
        for ([_]usize{ 1, 2, 4 }) |sets| {
            if (sets != 1 and p.splitFor(rows, sets) == null) {
                std.debug.print("N/A {s}: rows={d}, sets={d} exceeds pipeline threadgroup limit\n", .{ name, rows, sets });
                continue;
            }
            const y = if (sets == 1) baseline else try rig.output(len);
            const pass = rig.begin();
            op.encodeProject(p, pass.e, .{ .buf = x.buf, .off = x.off }, .{
                .weights = w.buf,
                .bases = bases.buf,
                .halves = scales.buf,
                .signs = scales.buf,
                .jobs = j.buf,
                .jobs_off = j.off,
                .count = job_count,
                .blocks = blocks,
                .sets = sets,
            }, .{ .buf = y.buf, .off = y.off }, rows, blocks * 128, width, true, null) catch |err| return rig.cancel(pass, err);
            try rig.finish(pass);
            const bytes = rig.bytes(y, len);
            if (sets == 1) {
                const words = std.mem.bytesAsSlice(u32, bytes);
                for (words) |word| if (word == 0xffffffff) return error.Exlr8SplitOutputUnwritten;
            } else if (std.mem.indexOfDiff(u8, rig.bytes(baseline, len), bytes)) |at| {
                std.debug.print("FAIL {s}: rows={d}, sets={d}, first differing word={d}\n", .{ name, rows, sets, at / @sizeOf(u32) });
                return error.Exlr8SplitOutputMismatch;
            }
            if (!try rig.intact()) return error.Exlr8SplitGuardCorrupted;
            if (sets != 1) std.debug.print("PASS {s}: rows={d}, sets={d} vs 1, {d} words bit-exact\n", .{ name, rows, sets, rows * width });
        }
    }
}
