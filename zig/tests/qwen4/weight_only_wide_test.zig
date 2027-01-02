//! The wide Metal projection body matches today's scalar body bit for bit per format, shape, tail and control.
const std = @import("std");
const core = @import("core");
const wo = core.weight_only;
extern fn tf_weight_only_cpu(x: [*]const u16, w: [*]const u8, s: [*]const u8, b: [*]const u8, out: [*]u16, p: wo.Params, control: c_int, repetition: c_int) void;
extern fn tf_weight_only_body_cpu(x: [*]const u16, w: [*]const u8, s: [*]const u8, b: [*]const u8, out: [*]u16, p: wo.Params, cols: [*]const c_int, count: c_int, body: c_int, control: c_int, repetition: c_int, plant: c_int) void;
const a = std.testing.allocator;
const Variant = struct { format: wo.Format, group: c_int = 64, scale_kind: wo.Scale = .bf16 };
const variants = blk: {
    var out: [22]Variant = undefined;
    out[0] = .{ .format = .bf16 };
    out[1] = .{ .format = .fp8 };
    out[2] = .{ .format = .nvfp4 };
    var i: usize = 3;
    for ([_]wo.Format{ .mlx4, .mlx8 }) |format| for ([_]c_int{ 32, 64, 128 }) |group| for (std.enums.values(wo.Scale)) |kind| {
        out[i] = .{ .format = format, .group = group, .scale_kind = kind };
        i += 1;
    };
    out[i] = .{ .format = .f16 };
    break :blk out;
};
/// Tails: a partial last group, fewer groups than one 8-group pass, a lone chunk, odd columns and several rows.
const tails = [_][3]usize{ .{ 1, 7, 2056 }, .{ 3, 13, 72 }, .{ 2, 5, 8 }, .{ 1, 9, 24 }, .{ 2, 3, 2064 }, .{ 3, 11, 384 } };
const big = std.heap.page_allocator;
fn word(r: std.Random) u16 {
    // Full BF16 mantissas with exponents near one keep every FP32 sum inexact, so order changes show.
    return (r.int(u16) & 0x807f) | (@as(u16, r.intRangeAtMost(u8, 0x76, 0x84)) << 7);
}
const Fixture = struct {
    p: wo.Params,
    x: []u16,
    w: []u8,
    s: []u8,
    b: []u8,
    cols: []c_int,
    /// Weights and tables are mapped lazily and only the listed columns are written, so lm_head keeps its width.
    fn init(v: Variant, rows: usize, n: usize, k: usize, seed: u64) !?Fixture {
        const p: wo.Params = .{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .format = v.format, .group = v.group, .scale_kind = v.scale_kind, .global_scale = 0.3712 };
        const sizes = wo.validate(p) catch return null;
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const f: Fixture = .{ .p = p, .x = try a.alloc(u16, sizes.x / 2), .w = try big.alloc(u8, sizes.weight), .s = try big.alloc(u8, sizes.scales), .b = try big.alloc(u8, sizes.biases), .cols = try a.alloc(c_int, @min(n, 48)) };
        for (f.x) |*e| e.* = word(r);
        // Every column for small outputs; else both ends and a seeded spread, so wide offsets and the last column run.
        for (f.cols, 0..) |*c, i| c.* = @intCast(if (n <= 48) i else if (i < 16) i else if (i < 32) n - 32 + i else 16 + r.uintLessThan(usize, n - 32));
        for (f.cols) |col| {
            const c: usize = @intCast(col);
            const wc = f.w[c * (sizes.weight / n) ..][0 .. sizes.weight / n];
            if (v.format == .bf16 or v.format == .f16) {
                for (0..k) |i| std.mem.writeInt(u16, wc[2 * i ..][0..2], word(r), .little);
            } else r.bytes(wc);
            if (v.format == .nvfp4) {
                for (f.s[c * (k / 16) ..][0 .. k / 16]) |*e| e.* = r.intRangeAtMost(u8, 0x20, 0x4f);
                continue;
            }
            if (v.format != .mlx4 and v.format != .mlx8) continue;
            const per = k / @as(usize, @intCast(v.group));
            for (c * per..(c + 1) * per) |i| switch (v.scale_kind) {
                .f32 => {
                    std.mem.writeInt(u32, f.s[4 * i ..][0..4], @bitCast(r.float(f32) / 16 + 0.01), .little);
                    std.mem.writeInt(u32, f.b[4 * i ..][0..4], @bitCast(-r.float(f32) / 4), .little);
                },
                .f16 => {
                    std.mem.writeInt(u16, f.s[2 * i ..][0..2], 0x2000 | (r.int(u16) & 0x3ff), .little);
                    std.mem.writeInt(u16, f.b[2 * i ..][0..2], 0xb000 | (r.int(u16) & 0x3ff), .little);
                },
                .bf16 => {
                    std.mem.writeInt(u16, f.s[2 * i ..][0..2], 0x3c00 | (r.int(u16) & 0x7f), .little);
                    std.mem.writeInt(u16, f.b[2 * i ..][0..2], 0xbe00 | (r.int(u16) & 0x7f), .little);
                },
            };
        }
        return f;
    }
    fn deinit(f: Fixture) void {
        a.free(f.x);
        a.free(f.cols);
        inline for (.{ "w", "s", "b" }) |name| big.free(@field(f, name));
    }
    fn run(f: Fixture, out: []u16, body: c_int, control: c_int, plant: c_int) void {
        @memset(out, 0xffff);
        tf_weight_only_body_cpu(f.x.ptr, f.w.ptr, f.s.ptr, f.b.ptr, out.ptr, f.p, f.cols.ptr, @intCast(f.cols.len), body, control, 3, plant);
    }
};
/// Old and new outputs of one fixture under one control; returns how many listed outputs differ.
fn differ(f: Fixture, control: c_int, plant: c_int) !usize {
    const size: usize = @intCast(f.p.rows * f.p.n);
    const old = try a.alloc(u16, size);
    defer a.free(old);
    const new = try a.alloc(u16, size);
    defer a.free(new);
    f.run(old, 0, control, 0);
    f.run(new, 1, control, plant);
    var count: usize = 0;
    for (0..@intCast(f.p.rows)) |row| for (f.cols) |col| {
        const at = row * @as(usize, @intCast(f.p.n)) + @as(usize, @intCast(col));
        count += @intFromBool(old[at] != new[at]);
    };
    return count;
}
fn agree(v: Variant, rows: usize, n: usize, k: usize, seed: u64) !usize {
    const f = try Fixture.init(v, rows, n, k, seed) orelse return 0;
    defer f.deinit();
    for (0..5) |control| {
        const bad = try differ(f, @intCast(control), 0);
        if (bad != 0) std.debug.print("wide mismatch: {t} g{d} {t} rows={d} n={d} k={d} control={d}: {d}\n", .{ v.format, v.group, v.scale_kind, rows, n, k, control, bad });
        try std.testing.expectEqual(@as(usize, 0), bad);
    }
    return 5;
}
test "weight-only wide: old and new bodies agree bit for bit at the Ultra shapes, tails and every control" {
    var cases: usize = 0;
    for (variants, 0..) |v, vi| {
        for (core.weight_only_wide.ultra, 0..) |shape, si| cases += try agree(v, 1, shape[0], shape[1], vi * 131 + si);
        for (tails, 0..) |shape, si| cases += try agree(v, shape[0], shape[1], shape[2], vi * 131 + 64 + si);
    }
    try std.testing.expect(cases >= variants.len * 5 * 14);
}
test "weight-only wide: the scalar instrument is today's tf_weight_only_cpu" {
    for (variants, 0..) |v, vi| {
        const f = try Fixture.init(v, 3, 13, 384, vi) orelse continue;
        defer f.deinit();
        const want = try a.alloc(u16, 39);
        defer a.free(want);
        const got = try a.alloc(u16, 39);
        defer a.free(got);
        for (0..5) |control| {
            tf_weight_only_cpu(f.x.ptr, f.w.ptr, f.s.ptr, f.b.ptr, want.ptr, f.p, @intCast(control), 3);
            f.run(got, 0, @intCast(control), 0);
            try std.testing.expectEqualSlices(u16, want, got);
        }
    }
}

test "weight-only wide: every row count 1 through 128 preserves all formats across the dispatch boundary" {
    for (variants, 0..) |v, vi| for (1..129) |rows| {
        const f = (try Fixture.init(v, rows, 3, 256, vi * 128 + rows)).?;
        defer f.deinit();
        try std.testing.expectEqual(@as(usize, 0), try differ(f, 0, 0));
    };
}
test "weight-only wide: planted lane order, tree order and group order are each detected" {
    // MLX group 128 gives each virtual lane four FMAs; with group 32 it has one and lane order cannot matter.
    for ([_]c_int{ 1, 2, 3 }) |plant| for ([_]Variant{ variants[0], variants[2], variants[9] }) |v| {
        // The BF16-rounded sums control makes each changed association visible in the stored word.
        const f = (try Fixture.init(v, 1, 64, 2048, @intCast(plant))).?;
        defer f.deinit();
        try std.testing.expect(try differ(f, 4, plant) > 0);
        try std.testing.expectEqual(@as(usize, 0), try differ(f, 4, 0));
    };
}

test "weight-only wide: only one-row BF16 with complete groups takes the lane-per-group path" {
    const Case = struct { rows: usize = 1, n: usize = 7, k: usize = 2048, single: bool = false };
    const cases = [_]Case{
        .{ .single = true }, .{ .k = 4096, .single = true }, .{ .k = 8192, .single = true },
        .{ .rows = 2 },      .{ .k = 1984 },                 .{ .k = 2112 },
        .{ .n = 8193 },
    };
    for (cases, 0..) |c, i| {
        const f = (try Fixture.init(variants[0], c.rows, c.n, c.k, i + 1)).?;
        defer f.deinit();
        try std.testing.expectEqual(@as(usize, 0), try differ(f, 0, 0));
        // Plant 4 drops the last lane of every full pass only in the specialized path.
        try std.testing.expectEqual(c.single, try differ(f, 0, 4) != 0);
    }
}
