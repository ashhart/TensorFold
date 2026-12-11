//! hip-dense-tune: both BF16 dense tiles at Qwen3-8B's shapes and the WMMA thresholds, BF16 out, weights cold.
const std = @import("std");
const rig = @import("rig.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;
const dense = @import("../launches/dense.zig");
const Event = @import("../stream.zig").Event;
const Shape = dense.Shape;

/// Weight bytes a rotation reads, so launches miss the 64 MiB Infinity Cache and the L2.
const read_target = 512 << 20;
const batches = 7;

const Case = struct { n: usize, k: usize, name: []const u8 };
const shapes = [_]Case{
    .{ .n = 4096, .k = 4096, .name = "q, o" },
    .{ .n = 1024, .k = 4096, .name = "k, v" },
    .{ .n = 12288, .k = 4096, .name = "gate, up" },
    .{ .n = 4096, .k = 12288, .name = "down" },
    // either side of the narrow-output threshold (dense.narrow_cols)
    .{ .n = 960, .k = 4096, .name = "n 960" },
    .{ .n = 1088, .k = 4096, .name = "n 1088" },
};
/// Each WMMA threshold and the row past it (dense.small_rows, cached_rows, narrow_rows), and the served sizes.
const rows = [_]usize{ 1, 2, 4, 16, 64, 65, 96, 97, 128, 192, 256, 257, 276, 384, 385, 512, 2048 };
const max_kernels = 4;

fn kernelsFor(wmma12: bool, m: usize) []const Shape {
    if (wmma12) {
        if (m == 1) return &.{ .dot2, .dot2_dec1, .w12_small, .w12_big };
        if (m >= 2 and m <= 4) return &.{ .dot2, .dot2_dec4, .w12_small, .w12_big };
        return &.{ .dot2, .w12_small, .w12_big };
    }
    if (m == 1) return &.{ .dot2, .dot2_dec1 };
    if (m >= 2 and m <= 4) return &.{ .dot2, .dot2_dec4 };
    return &.{.dot2};
}

fn kernelIndex(kernels: []const Shape, target: Shape) error{MissingKernelShape}!usize {
    return std.mem.indexOfScalar(Shape, kernels, target) orelse error.MissingKernelShape;
}

test "hip-dense-tune: kernel table maps both dot2 decode and WMMA choices by shape" {
    for (1..258) |m| {
        for (shapes) |sh| {
            const dot_pick = dense.shapeOf(.dot2, @intCast(m), @intCast(sh.n), @intCast(sh.k));
            const dot_only = kernelsFor(false, m);
            try std.testing.expectEqual(@as(usize, 0), try kernelIndex(dot_only, .dot2));
            try std.testing.expect((try kernelIndex(dot_only, dot_pick)) < dot_only.len);
            if (m >= 5) try std.testing.expectEqual(Shape.dot2, dot_pick);

            const with_w12 = kernelsFor(true, m);
            try std.testing.expect(with_w12.len <= max_kernels);
            try std.testing.expectEqual(@as(usize, 0), try kernelIndex(with_w12, .dot2));
            try std.testing.expect((try kernelIndex(with_w12, dot_pick)) < with_w12.len);
            const w12_pick = dense.shapeOf(.wmma12, @intCast(m), @intCast(sh.n), @intCast(sh.k));
            try std.testing.expect((try kernelIndex(with_w12, w12_pick)) < with_w12.len);
            try std.testing.expect((try kernelIndex(with_w12, .w12_small)) < with_w12.len);
            try std.testing.expect((try kernelIndex(with_w12, .w12_big)) < with_w12.len);
        }
    }
    try std.testing.expectError(error.MissingKernelShape, kernelIndex(kernelsFor(false, 16), .dot2_dec1));
}

test "hip-dense-tune: both tiles at the served shapes, TFLOPS with cold weights" {
    const t = try Rig.open(64 << 20);
    defer t.close();
    if (!t.bf16) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x7E57 };
    var start = try Event.init(&t.r, true);
    defer start.deinit();
    var end = try Event.init(&t.r, true);
    defer end.deinit();
    for (shapes) |sh| {
        const one = sh.n * sh.k * 2;
        const copies = (read_target + one - 1) / one;
        const hw = try gpa.alloc(u16, sh.n * sh.k);
        defer gpa.free(hw);
        for (hw) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal() * 0.03));
        var w = try t.alloc(one * copies);
        defer w.free();
        for (0..copies) |c| try w.upload(c * one, std.mem.sliceAsBytes(hw));
        const most = rows[rows.len - 1];
        const hx = try gpa.alloc(u16, most * sh.k);
        defer gpa.free(hx);
        for (hx) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal()));
        var x = try t.upload(hx);
        defer x.free();
        var y = try t.alloc(most * sh.n * 2); // BF16 out, as qwen3 serves
        defer y.free();
        for (rows) |m| {
            const kernels = kernelsFor(t.on.dense.wmma12, m);
            const launch = struct {
                fn go(r: *Rig, kn: Shape, xp: u64, wp: u64, yp: u64, mm: usize, s: Case) !void {
                    const tile: dense.Tile = if (kn.isDot2()) .dot2 else .wmma12;
                    try r.on.dense.gemmOn(r.on.r, tile, kn, xp, wp, 0, yp, @intCast(mm), @intCast(s.n), @intCast(s.k), r.stream.handle);
                }
            }.go;
            for (kernels) |kernel| for (0..copies) |c| try launch(t, kernel, at(x), at(w) + c * one, at(y), m, sh); // warm-up
            // batches alternate the kernels' order, so a clock drift between kernels cannot favour one
            var us: [max_kernels][batches]f64 = undefined;
            for (0..batches) |b| for (0..kernels.len) |j| {
                const ki = if (b % 2 == 0) j else kernels.len - 1 - j;
                try start.record(t.stream);
                for (0..copies) |c| try launch(t, kernels[ki], at(x), at(w) + c * one, at(y), m, sh);
                try end.record(t.stream);
                try end.synchronize();
                us[ki][b] = @as(f64, try Event.elapsedMs(start, end)) * 1000 / @as(f64, @floatFromInt(copies));
            };
            var mids: [max_kernels]f64 = undefined;
            for (kernels, 0..) |kernel, ki| {
                std.mem.sort(f64, &us[ki], {}, std.sort.asc(f64));
                const mid = us[ki][batches / 2];
                mids[ki] = mid;
                const flops = 2.0 * @as(f64, @floatFromInt(m * sh.n * sh.k));
                std.debug.print("DENSE {s:>8} n{d:>5} k{d:>5} m{d:>5} {t:>9}: {d:>9.2} us {d:>6.1} TFLOPS (noise {d:.1}%)\n", .{
                    sh.name, sh.n, sh.k, m, kernel, mid, flops / mid / 1e6, (us[ki][batches - 1] / us[ki][0] - 1) * 100,
                });
            }
            if (m <= 4) {
                const chosen = dense.shapeOf(.dot2, @intCast(m), @intCast(sh.n), @intCast(sh.k));
                const took = mids[try kernelIndex(kernels, chosen)];
                const block = mids[try kernelIndex(kernels, .dot2)];
                std.debug.print("DECODE {s:>7} n{d:>5} m{d:>5} {t:>9}: {d:>9.2} us vs dot2 {d:>9.2} us ({d:.2}x)\n", .{
                    sh.name, sh.n, m, chosen, took, block, block / took,
                });
            }
            if (t.on.dense.wmma12) {
                // the geometry shapeOf serves against the faster one: SLOW past 5%
                const chosen = dense.shapeOf(.wmma12, @intCast(m), @intCast(sh.n), @intCast(sh.k));
                const took = mids[try kernelIndex(kernels, chosen)];
                const best = @min(mids[try kernelIndex(kernels, .w12_small)], mids[try kernelIndex(kernels, .w12_big)]);
                std.debug.print("ROUTE {s:>8} n{d:>5} m{d:>5} {t:>9}: {d:>9.2} us, faster {d:>9.2} us {s}\n", .{
                    sh.name, sh.n, m, chosen, took, best, if (took > best * 1.05) "SLOW" else "ok",
                });
            }
        }
    }
}
