//! Block-FP8 mixer load on the host: permutation, scale expansion and oracle equality at the target's shapes.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const source = @import("cuda_blockfp8_load.zig");
const fp8 = core.quant.fp8;
const testing = std.testing;
const fx = @import("cuda_blockfp8_load_fixture.zig");
const expectOracle = fx.expectOracle;
const Fake = fx.Fake;
const Part = fx.Part;
const attention = fx.attention;
const code = fx.code;
const dims = fx.dims;
const expectPermutation = fx.expectPermutation;
const inverse = fx.inverse;
const join = fx.join;
const linear = fx.linear;
const putGroup = fx.putGroup;

test "permutation: every stored byte sits once at its lane position, at the target checkpoint's shapes" {
    const a = testing.allocator;
    const shapes = [_]struct { rows: usize, k: usize }{ .{ .rows = 2560, .k = 6144 }, .{ .rows = 1280, .k = 2560 }, .{ .rows = 2560, .k = 1280 } };
    for (shapes) |s| {
        var f: Fake = .{ .a = a, .churn = true };
        defer f.deinit();
        const parts = [_]Part{.{ .name = "", .rows = s.rows }};
        _ = try putGroup(&f, "m", s.k, &parts);
        try expectPermutation(&f, "m", &parts, s.rows, s.k);
    }
    {
        var f: Fake = .{ .a = a, .churn = true };
        defer f.deinit();
        const n = try putGroup(&f, "attn", dims, &attention);
        try testing.expectEqual(@as(usize, 13952), n);
        try expectPermutation(&f, "attn", &attention, n, dims);
    }
    {
        var f: Fake = .{ .a = a, .churn = true };
        defer f.deinit();
        const n = try putGroup(&f, "gdn", dims, &linear);
        try testing.expectEqual(@as(usize, 16480), n);
        try expectPermutation(&f, "gdn", &linear, n, dims);
    }
}

test "scale expansion: each row and 64-input group carries its 128 x 128 block's scale, the tail and padding rows 1.0" {
    const a = testing.allocator;
    const cases = [_]struct { prefix: []const u8, parts: []const Part, k: usize }{
        .{ .prefix = "attn", .parts = &attention, .k = dims },
        .{ .prefix = "gdn", .parts = &linear, .k = dims },
        .{ .prefix = "down", .parts = &.{.{ .name = "", .rows = dims }}, .k = 1280 },
        .{ .prefix = "out", .parts = &.{.{ .name = "", .rows = dims }}, .k = 6144 },
    };
    for (cases) |c| {
        var f: Fake = .{ .a = a, .churn = true };
        defer f.deinit();
        const n = try putGroup(&f, c.prefix, c.k, c.parts);
        var names: [6][]const u8 = undefined;
        var fp8_rows: usize = 0;
        for (c.parts, 0..) |p, i| {
            names[i] = p.name;
            if (!p.bf16) fp8_rows += p.rows;
        }
        var value = try source.read(a, &f, c.prefix, names[0..c.parts.len], n, c.k, null);
        defer value.deinit(a);
        const kb = c.k / 128;
        const inv = try a.alloc(f32, fp8_rows / 128 * kb); // the stored scales of the block-FP8 parts, in row order
        defer a.free(inv);
        var at: usize = 0;
        var buf: [256]u8 = undefined;
        for (c.parts) |p| if (!p.bf16) {
            const s = f.stored(join(&buf, c.prefix, p.name, "weight_scale_inv"));
            @memcpy(std.mem.sliceAsBytes(inv[at..][0 .. s.bytes.len / 4]), s.bytes);
            at += s.bytes.len / 4;
        };
        const groups = c.k / 64;
        try testing.expectEqual(cuda.fp8.padded(n) * groups, value.scales.len);
        for (0..cuda.fp8.padded(n)) |r| for (0..groups) |g| {
            const got = value.scales[(r / 64 * groups + g) * 64 + r % 64];
            const want: f32 = if (r < fp8_rows) inv[r / 128 * kb + (g * 64) / 128] else 1.0;
            try testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        };
    }
}

test "oracle equality: the resident weight dequantizes bit for bit to core.quant.fp8.reference at every target shape" {
    const a = testing.allocator;
    const shapes = [_]struct { prefix: []const u8, parts: []const Part, k: usize }{
        .{ .prefix = "attn", .parts = &attention, .k = dims }, // 13,952 rows
        .{ .prefix = "gdn", .parts = &linear, .k = dims }, // 16,480 rows: the last block is partial in n
        .{ .prefix = "out", .parts = &.{.{ .name = "", .rows = dims }}, .k = 6144 },
        .{ .prefix = "gate", .parts = &.{.{ .name = "", .rows = 1280 }}, .k = dims },
        .{ .prefix = "down", .parts = &.{.{ .name = "", .rows = dims }}, .k = 1280 },
    };
    for (shapes) |s| {
        var f: Fake = .{ .a = a, .churn = true };
        defer f.deinit();
        _ = try putGroup(&f, s.prefix, s.k, s.parts);
        try expectOracle(&f, s.prefix, s.parts, s.k);
    }
}

test "oracle equality: scales that differ block to block, a code at the extremes of e4m3 and a subnormal scale" {
    const a = testing.allocator;
    var f: Fake = .{ .a = a };
    defer f.deinit();
    const w = try a.alloc(u8, 256 * 256);
    for (w, 0..) |*c, i| c.* = if (i % 3 == 0) 0x7e else if (i % 3 == 1) 0xfe else 0x01; // 448, -448, 2^-9
    try f.put("x.weight", .f8_e4m3, .{ 256, 256 }, w);
    const s = [_]f32{ 1.0, 0x1p-126, 0x1p-149, 3.0e38 }; // normal, smallest normal, smallest subnormal, near the maximum
    try f.put("x.weight_scale_inv", .f32, .{ 2, 2 }, try a.dupe(u8, std.mem.sliceAsBytes(&s)));
    try expectOracle(&f, "x", &.{.{ .name = "", .rows = 256 }}, 256);
}
