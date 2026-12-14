//! The fused per-layer gather's contract: fused equals unfused bit for bit on E2B and E4B, and every fault by name.
const std = @import("std");
pub const g = @import("gemma4_ple_gather.zig");
const bf = @import("bf16_round");
const t = std.testing;

/// Table rows in a test table: ids 0 and vocab - 1 are the edges every draw reads.
const test_vocab = 24;

fn stored(d: g.Dtype, v: f32) u16 {
    return switch (d) {
        .bf16 => bf.bits(v),
        .f16 => @bitCast(@as(f16, @floatCast(v))),
    };
}

/// One launch's host buffers, filled from `r`; `got` and `want` are the fused and unfused outputs.
pub const Draw = struct {
    ids: []u32,
    p: []u16,
    table: []u16,
    w: [g.width]u16,
    want: []u16,
    got: []u16,

    pub fn init(a: std.mem.Allocator, r: std.Random, l: g.Layout, rows: usize, spread: f32) !Draw {
        const n = rows * l.count * g.width;
        var d: Draw = undefined;
        d.ids = try a.alloc(u32, rows);
        errdefer a.free(d.ids);
        d.p = try a.alloc(u16, n);
        errdefer a.free(d.p);
        d.table = try a.alloc(u16, @intCast(l.vocab * l.stride));
        errdefer a.free(d.table);
        d.want = try a.alloc(u16, n);
        errdefer a.free(d.want);
        d.got = try a.alloc(u16, n);
        for (d.ids, 0..) |*id, i| id.* = if (i == 0) 0 else if (i == rows - 1) l.vocab - 1 else r.uintLessThan(u32, l.vocab);
        for (d.p) |*v| v.* = bf.bits(r.floatNorm(f32) * spread);
        for (d.table) |*v| v.* = stored(l.dtype, r.floatNorm(f32) * 0.05);
        for (&d.w) |*v| v.* = bf.bits(1 + 0.5 * r.floatNorm(f32));
        return d;
    }

    pub fn deinit(d: *Draw, a: std.mem.Allocator) void {
        for ([_][]u16{ d.p, d.table, d.want, d.got }) |s| a.free(s);
        a.free(d.ids);
    }

    pub fn run(d: *Draw, a: std.mem.Allocator, l: g.Layout, c: g.Scalars) !void {
        try g.unfused(a, l, d.ids, d.p, d.table, &d.w, d.want, c);
        try g.fused(l, d.ids, d.p, d.table, &d.w, d.got, c);
    }
};

/// The slices each draw takes: every layer, a tail of three, one inner layer, on a packed and a padded stride.
pub fn slices(v: g.Variant, d: g.Dtype) [4]g.Layout {
    const layers = g.geometry(v).layers;
    const packed_stride: u64 = layers * g.width;
    return .{
        .{ .variant = v, .dtype = d, .vocab = test_vocab, .stride = packed_stride, .first = 0, .count = layers },
        .{ .variant = v, .dtype = d, .vocab = test_vocab, .stride = packed_stride + 8, .first = layers - 3, .count = 3 },
        .{ .variant = v, .dtype = d, .vocab = test_vocab, .stride = packed_stride + 64, .first = 5, .count = 1 },
        .{ .variant = v, .dtype = d, .vocab = test_vocab, .stride = packed_stride, .first = 1, .count = layers - 1 },
    };
}

test "fused PLE gather: E2B and E4B, BF16 and FP16 tables, 1 to 16 rows and four layer slices equal the unfused gather" {
    var prng = std.Random.DefaultPrng.init(7623);
    for ([_]g.Variant{ .e2b, .e4b }) |v| for ([_]g.Dtype{ .bf16, .f16 }) |dt| for (slices(v, dt), 0..) |l, si| {
        for (1..17) |rows| {
            if (si != 0 and rows % 5 != 1) continue; // every batch on the whole table; 1, 6, 11, 16 on the slices
            const spread: f32 = if (rows % 3 == 0) 40 else if (rows % 3 == 1) 1 else 0.02;
            var d = try Draw.init(t.allocator, prng.random(), l, rows, spread);
            defer d.deinit(t.allocator);
            try d.run(t.allocator, l, g.scalars(v));
            try g.compare(d.want, d.got);
            var nonzero: usize = 0;
            for (d.got) |b| nonzero += @intFromBool(b & 0x7fff != 0);
            try t.expect(nonzero * 2 > d.got.len);
        }
    };
}

test "fused PLE gather: NaN and infinite inputs and table values propagate the same bits as the unfused gather" {
    var prng = std.Random.DefaultPrng.init(17);
    const l = slices(.e4b, .bf16)[1];
    var d = try Draw.init(t.allocator, prng.random(), l, 4, 1);
    defer d.deinit(t.allocator);
    d.p[3] = 0x7fc0; // NaN in row 0's first part
    d.p[l.count * g.width + 7] = 0x7f80;
    d.table[@intCast(d.ids[2] * l.stride + (l.first + 1) * g.width + 9)] = 0xff80; // -Inf in row 2's second part
    d.table[@intCast(d.ids[3] * l.stride + l.first * g.width)] = 0x7fc1;
    try d.run(t.allocator, l, g.scalars(.e4b));
    try g.compare(d.want, d.got);
    var nan: usize = 0;
    var inf: usize = 0;
    for (d.got) |b| {
        nan += @intFromBool(std.math.isNan(bf.value(b)));
        inf += @intFromBool(std.math.isInf(bf.value(b)));
    }
    // a NaN row value poisons its part's norm; an infinite one zeroes the norm and leaves one NaN (inf * 0)
    try t.expect(nan >= g.width + 2 and inf >= 1);
}

test "fused PLE gather: the scalars are the CUDA forward's bf16 values and the edge ids of a full table pass" {
    const c = g.scalars(.e4b);
    try t.expectEqual(@as(f32, 16), c.token);
    try t.expectEqual(bf.round32(@floatCast(1.0 / @sqrt(2560.0))), c.scale);
    try t.expectEqual(bf.round32(@floatCast(@as(f64, std.math.sqrt1_2))), c.mix);
    try t.expectEqual(bf.round32(@floatCast(1.0 / @sqrt(1536.0))), g.scalars(.e2b).scale);
    const full: g.Layout = .{ .variant = .e2b, .dtype = .bf16, .stride = 35 * 256, .first = 0, .count = 35 };
    try g.checkIds(full, &.{ 0, g.vocab - 1 });
    try t.expectError(error.PleGatherTokenOutOfRange, g.checkIds(full, &.{g.vocab}));
    try g.check(full, 16);
}

const Fault = struct { name: []const u8, err: g.Error, got: anyerror!void };

fn faults(a: std.mem.Allocator, d: *Draw, l: g.Layout) ![]Fault {
    const c = g.scalars(l.variant);
    const ok: g.Device = .{ .ids = 0x1000, .p = 0x10000, .table = 0x10000000, .w = 0x6000, .out = 0x20000, .fault = 0x8000, .table_bytes = l.vocab * l.stride * 2 };
    var bad_ids = try a.dupe(u32, d.ids);
    defer a.free(bad_ids);
    bad_ids[1] = l.vocab;
    var list: std.ArrayList(Fault) = .empty;
    errdefer list.deinit(a);
    const L = g.Layout;
    const lay = struct {
        fn with(base: L, comptime f: []const u8, v: anytype) L {
            var x = base;
            @field(x, f) = v;
            return x;
        }
    };
    const dev = struct {
        fn with(base: g.Device, comptime f: []const u8, v: u64) g.Device {
            var x = base;
            @field(x, f) = v;
            return x;
        }
    };
    const n = d.ids.len;
    try list.appendSlice(a, &.{
        .{ .name = "token id past the table", .err = error.PleGatherTokenOutOfRange, .got = g.fused(l, bad_ids, d.p, d.table, &d.w, d.got, c) },
        .{ .name = "token id past the table (unfused)", .err = error.PleGatherTokenOutOfRange, .got = g.unfused(a, l, bad_ids, d.p, d.table, &d.w, d.want, c) },
        .{ .name = "no table rows", .err = error.PleGatherVocab, .got = g.check(lay.with(l, "vocab", 0), n) },
        .{ .name = "table rows past 262144", .err = error.PleGatherVocab, .got = g.check(lay.with(l, "vocab", g.vocab + 1), n) },
        .{ .name = "empty layer slice", .err = error.PleGatherLayerSliceEmpty, .got = g.check(lay.with(l, "count", 0), n) },
        .{ .name = "slice past the last layer", .err = error.PleGatherLayerSliceOutOfRange, .got = g.check(lay.with(l, "first", l.first + 1), n) },
        .{ .name = "first layer past the model", .err = error.PleGatherLayerSliceOutOfRange, .got = g.check(lay.with(l, "first", 64), n) },
        .{ .name = "stride shorter than the layers", .err = error.PleGatherStrideTooShort, .got = g.check(lay.with(l, "stride", l.stride - 256 * 4), n) },
        .{ .name = "stride off 16 bytes", .err = error.PleGatherStrideMisaligned, .got = g.check(lay.with(l, "stride", l.stride + 3), n) },
        .{ .name = "table extent past 64 bits", .err = error.PleGatherExtentOverflow, .got = g.check(lay.with(l, "stride", std.math.maxInt(u64) / 8 * 8), n) },
        .{ .name = "table extent past signed 64-bit indexing", .err = error.PleGatherExtentOverflow, .got = g.check(lay.with(lay.with(l, "vocab", 1), "stride", 1 << 62), n) },
        .{ .name = "grid past a 32-bit index", .err = error.PleGatherGridTooLarge, .got = g.check(l, (1 << 31) / 256) },
        .{ .name = "row count overflow", .err = error.PleGatherGridTooLarge, .got = g.check(l, std.math.maxInt(usize)) },
        .{ .name = "misaligned table", .err = error.PleGatherTableMisaligned, .got = g.checkDevice(l, n, dev.with(ok, "table", ok.table + 2)) },
        .{ .name = "misaligned projected rows", .err = error.PleGatherRowsMisaligned, .got = g.checkDevice(l, n, dev.with(ok, "p", ok.p + 8)) },
        .{ .name = "misaligned output", .err = error.PleGatherOutputMisaligned, .got = g.checkDevice(l, n, dev.with(ok, "out", ok.out + 4)) },
        .{ .name = "misaligned ids", .err = error.PleGatherIdsMisaligned, .got = g.checkDevice(l, n, dev.with(ok, "ids", ok.ids + 2)) },
        .{ .name = "misaligned fault word", .err = error.PleGatherIdsMisaligned, .got = g.checkDevice(l, n, dev.with(ok, "fault", ok.fault + 1)) },
        .{ .name = "truncated device table", .err = error.PleGatherTableTruncated, .got = g.checkDevice(l, n, dev.with(ok, "table_bytes", ok.table_bytes - 2)) },
        .{ .name = "truncated host table", .err = error.PleGatherTableTruncated, .got = g.fused(l, d.ids, d.p, d.table[0 .. d.table.len - 1], &d.w, d.got, c) },
        .{ .name = "output over the table", .err = error.PleGatherOutputAliases, .got = g.checkDevice(l, n, dev.with(ok, "out", ok.table + 4096)) },
        .{ .name = "output over the projected rows", .err = error.PleGatherOutputAliases, .got = g.checkDevice(l, n, dev.with(ok, "out", ok.p + 16)) },
        .{ .name = "output over the norm weight", .err = error.PleGatherOutputAliases, .got = g.checkDevice(l, n, dev.with(ok, "out", ok.w + 16)) },
        .{ .name = "output over the ids", .err = error.PleGatherOutputAliases, .got = g.checkDevice(l, n, dev.with(ok, "out", ok.ids)) },
        .{ .name = "output over the fault word", .err = error.PleGatherOutputAliases, .got = g.checkDevice(l, n, dev.with(ok, "out", ok.fault)) },
        .{ .name = "address range past 64 bits", .err = error.PleGatherExtentOverflow, .got = g.checkDevice(l, n, dev.with(ok, "out", std.math.maxInt(u64) - 15)) },
        .{ .name = "short projected rows", .err = error.PleGatherShape, .got = g.fused(l, d.ids, d.p[1..], d.table, &d.w, d.got, c) },
        .{ .name = "short output", .err = error.PleGatherShape, .got = g.fused(l, d.ids, d.p, d.table, &d.w, d.got[1..], c) },
        .{ .name = "short norm weight", .err = error.PleGatherShape, .got = g.fused(l, d.ids, d.p, d.table, d.w[1..], d.got, c) },
        .{ .name = "NaN scale", .err = error.PleGatherNonFiniteScalar, .got = g.checkScalars(.{ .scale = std.math.nan(f32), .token = c.token, .mix = c.mix, .eps = c.eps }) },
        .{ .name = "infinite token scale", .err = error.PleGatherNonFiniteScalar, .got = g.fused(l, d.ids, d.p, d.table, &d.w, d.got, .{ .scale = c.scale, .token = std.math.inf(f32), .mix = c.mix, .eps = c.eps }) },
        .{ .name = "zero epsilon", .err = error.PleGatherEpsilon, .got = g.checkScalars(.{ .scale = c.scale, .token = c.token, .mix = c.mix, .eps = 0 }) },
        .{ .name = "negative epsilon", .err = error.PleGatherEpsilon, .got = g.checkScalars(.{ .scale = c.scale, .token = c.token, .mix = c.mix, .eps = -1e-6 }) },
        .{ .name = "outputs of different lengths", .err = error.PleGatherShape, .got = g.compare(d.want, d.got[1..]) },
    });
    try g.checkDevice(l, n, ok);
    return list.toOwnedSlice(a);
}

test "fused PLE gather: every planted layout, bound, alignment, alias, shape and scalar fault is refused by name" {
    var prng = std.Random.DefaultPrng.init(12);
    const l = slices(.e4b, .bf16)[1];
    var d = try Draw.init(t.allocator, prng.random(), l, 5, 1);
    defer d.deinit(t.allocator);
    const list = try faults(t.allocator, &d, l);
    defer t.allocator.free(list);
    try t.expect(list.len >= 12);
    var seen = std.StringHashMap(void).init(t.allocator);
    defer seen.deinit();
    for (list) |f| {
        f.got catch |e| {
            if (e != f.err) {
                std.debug.print("{s}: got {s}, want {s}\n", .{ f.name, @errorName(e), @errorName(f.err) });
                return error.TestUnexpectedError;
            }
            try seen.put(@errorName(e), {});
            const why = g.describe(f.err);
            try t.expect(std.mem.startsWith(u8, why, g.setting ++ ": ") and why.len <= 120);
            continue;
        };
        std.debug.print("{s}: not refused\n", .{f.name});
        return error.TestExpectedError;
    }
    try t.expectEqual(@as(usize, 17), seen.count());
}

test "fused PLE gather: a corrupted fused value or a row gathered from the wrong id fails parity by name" {
    var prng = std.Random.DefaultPrng.init(99);
    const l = slices(.e2b, .f16)[0];
    var d = try Draw.init(t.allocator, prng.random(), l, 3, 1);
    defer d.deinit(t.allocator);
    try d.run(t.allocator, l, g.scalars(.e2b));
    try g.compare(d.want, d.got);
    d.got[d.got.len / 2] ^= 1;
    try t.expectError(error.PleGatherParity, g.compare(d.want, d.got));
    d.ids[1] = (d.ids[1] + 1) % l.vocab;
    try g.fused(l, d.ids, d.p, d.table, &d.w, d.got, g.scalars(.e2b));
    try t.expectError(error.PleGatherParity, g.compare(d.want, d.got));
}

fn unfusedOnce(a: std.mem.Allocator, d: *Draw, l: g.Layout) !void {
    try g.unfused(a, l, d.ids, d.p, d.table, &d.w, d.want, g.scalars(l.variant));
}

test "fused PLE gather: the unfused reference frees its copies under every allocation failure" {
    var prng = std.Random.DefaultPrng.init(5);
    const l = slices(.e2b, .bf16)[2];
    var d = try Draw.init(t.allocator, prng.random(), l, 2, 1);
    defer d.deinit(t.allocator);
    try t.checkAllAllocationFailures(t.allocator, unfusedOnce, .{ &d, l });
}
