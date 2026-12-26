//! Times GGUF affine projection for one published matrix shape and prints a hash of the output bits.
const std = @import("std");
const g = @import("gguf.zig");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 5) return error.Usage;
    const kind = std.meta.stringToEnum(g.TensorKind, args[1]) orelse return error.UnknownKind;
    const rows = try std.fmt.parseInt(usize, args[2], 10);
    const cols = try std.fmt.parseInt(usize, args[3], 10);
    const reps = try std.fmt.parseInt(usize, args[4], 10);
    const block = kind.block();
    const raw = try gpa.alloc(u8, rows * cols / block.values * block.bytes);
    defer gpa.free(raw);
    var prng = std.Random.DefaultPrng.init(17);
    prng.random().bytes(raw);
    for (0..raw.len / block.bytes) |i| {
        const b = raw[i * block.bytes ..][0..block.bytes];
        const at: []const usize = switch (kind) {
            .q8_0, .q4_0, .q5_0 => &.{0},
            .q4_1, .q5_1, .q4_k, .q5_k => &.{ 0, 2 },
            .q6_k => &.{208},
            .q3_k => &.{108},
            .q2_k => &.{ 80, 82 },
            else => return error.UnknownKind,
        };
        for (at) |o| std.mem.writeInt(u16, b[o..][0..2], @bitCast(@as(f16, @floatCast(prng.random().floatNorm(f32) * 0.01))), .little);
    }
    var aff = try g.affine.repack(gpa, kind, raw);
    defer aff.deinit();
    const x = try gpa.alloc(f32, cols);
    defer gpa.free(x);
    for (x) |*v| v.* = prng.random().floatNorm(f32);
    const out = try gpa.alloc(f32, rows);
    defer gpa.free(out);
    try g.dequant.projectAffine(&aff, rows, cols, x, out);
    const start = std.Io.Clock.awake.now(init.io);
    for (0..reps) |_| {
        try g.dequant.projectAffine(&aff, rows, cols, x, out);
        std.mem.doNotOptimizeAway(out.ptr);
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds;
    var line: [256]u8 = undefined;
    const text = try std.fmt.bufPrint(&line, "{s} {d}x{d} {d:.4} ms bits {x}\n", .{ args[1], rows, cols, @as(f64, @floatFromInt(ns)) / 1e6 / @as(f64, @floatFromInt(reps)), std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(out)) });
    try std.Io.File.stdout().writeStreamingAll(init.io, text);
}
