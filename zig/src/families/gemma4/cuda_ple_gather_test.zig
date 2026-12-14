//! The fused per-layer gather against this family's host steps (layer_input.zig) and its launcher's arguments.
const std = @import("std");
const contract = @import("core").gemma4_ple_gather;
const li = @import("cuda_layer_input.zig");
const cfg = @import("config_base.zig");
const gather = @import("cuda_ple_gather.zig");
const t = std.testing;

fn bits(v: f32) u16 {
    return @intCast(@as(u32, @bitCast(li.rn(v))) >> 16);
}

fn value(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

test "fused PLE gather: the scalars and width are the CUDA forward's for E4B, and E2B's scale is its hidden width's" {
    const c = contract.scalars(.e4b);
    try t.expectEqual(li.scalar(1.0 / @sqrt(@as(f64, @floatFromInt(cfg.e4b.hidden)))), c.scale);
    try t.expectEqual(li.scalar(@sqrt(@as(f64, @floatFromInt(cfg.e4b.layer_input)))), c.token);
    try t.expectEqual(li.scalar(std.math.sqrt1_2), c.mix);
    try t.expectEqual(cfg.eps, c.eps);
    try t.expectEqual(@as(usize, contract.width), cfg.e4b.layer_input);
    try t.expectEqual(@as(usize, contract.geometry(.e4b).layers), cfg.e4b.layers);
    try t.expectEqual(@as(usize, contract.geometry(.e4b).hidden), cfg.e4b.hidden);
    try t.expectEqual(@as(usize, contract.vocab), cfg.vocab);
    try t.expectEqual(li.scalar(1.0 / @sqrt(1536.0)), contract.scalars(.e2b).scale);
}

test "fused PLE gather: every fused value equals layer_input.zig's host steps on E2B and E4B BF16 tables" {
    var prng = std.Random.DefaultPrng.init(1222);
    const r = prng.random();
    const a = t.allocator;
    for ([_]contract.Variant{ .e2b, .e4b }) |v| for ([_]usize{ 1, 5, 16 }) |rows| {
        const layers = contract.geometry(v).layers;
        const l: contract.Layout = .{ .variant = v, .dtype = .bf16, .vocab = 9, .stride = layers * 256, .first = 2, .count = layers - 2 };
        const n = rows * l.count * 256;
        const p = try a.alloc(u16, n);
        defer a.free(p);
        const out = try a.alloc(u16, n);
        defer a.free(out);
        const table = try a.alloc(u16, 9 * layers * 256);
        defer a.free(table);
        const ids = try a.alloc(u32, rows);
        defer a.free(ids);
        var w: [256]u16 = undefined;
        for (p) |*x| x.* = bits(r.floatNorm(f32) * 3);
        for (table) |*x| x.* = bits(r.floatNorm(f32) * 0.05);
        for (&w) |*x| x.* = bits(1 + 0.5 * r.floatNorm(f32));
        for (ids, 0..) |*id, i| id.* = if (i == 0) 8 else r.uintLessThan(u32, 9);
        const c = contract.scalars(v);
        try contract.fused(l, ids, p, table, &w, out, c);
        var wf: [256]f32 = undefined;
        for (&wf, w) |*f, b| f.* = value(b);
        var row: [256]f32 = undefined;
        for (0..rows * l.count) |j| {
            const id = ids[j / l.count];
            const from = id * l.stride + (l.first + j % l.count) * 256;
            for (&row, p[j * 256 ..][0..256]) |*x, b| x.* = li.rn(value(b) * c.scale);
            li.rms(&row, &wf, &row);
            for (row, table[from..][0..256], out[j * 256 ..][0..256]) |y, tb, got| {
                try t.expectEqual(bits(li.rn(y + li.rn(value(tb) * c.token)) * c.mix), got);
            }
        }
    };
}

test "fused PLE gather: the launcher's arguments follow the kernels' parameters and a bad launch is refused unlaunched" {
    const l: contract.Layout = .{ .variant = .e4b, .dtype = .f16, .stride = 42 * 256, .first = 3, .count = 7 };
    const d: contract.Device = .{ .ids = 0x100, .p = 0x10000, .table = 0x1000000000, .w = 0x200, .out = 0x40000, .fault = 0x300, .table_bytes = contract.vocab * 42 * 256 * 2 };
    const c = contract.scalars(.e4b);
    const a = try gather.args(d, l, 16, c);
    try t.expectEqual(@as(usize, 14), a.count);
    const sizes = [_]u16{ 8, 8, 8, 8, 8, 8, 4, 4, 8, 4, 4, 4, 4, 4 };
    try t.expectEqualSlices(u16, &sizes, a.sizes[0..a.count]);
    for ([_]u64{ d.ids, d.p, d.table, d.w, d.out, d.fault, 7, 3, 42 * 256, contract.vocab }, 0..) |want, i| try t.expectEqual(want, a.integer(i).?);
    for ([_]f32{ c.scale, c.token, c.mix, c.eps }, 10..) |want, i| try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @intCast(a.integer(i).?)));
    try t.expectEqualStrings("tf_gemma4_ple_gather_f16", gather.symbols[@backingInt(l.dtype)]);
    var bad = d;
    bad.table += 8;
    try t.expectError(error.PleGatherTableMisaligned, gather.args(bad, l, 16, c));
    var short = l;
    short.first = 40;
    try t.expectError(error.PleGatherLayerSliceOutOfRange, gather.args(d, short, 16, c));
    try t.expectError(error.PleGatherNonFiniteScalar, gather.args(d, l, 16, .{ .scale = c.scale, .token = c.token, .mix = std.math.nan(f32), .eps = c.eps }));
    _ = &gather.PleGather.run;
    _ = &gather.PleGather.load;
}
