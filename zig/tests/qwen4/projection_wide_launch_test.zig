//! Qwen4's Metal projection picks the wide body only for aligned launches and matches today's body bit for bit.
const std = @import("std");
const metal = @import("metal");
const core = @import("core");
const wo = core.weight_only;
const W = core.weight_only_wide.Adapter(wo, metal);
extern fn tf_weight_only_cpu([*]const u16, [*]const u8, [*]const u8, [*]const u8, [*]u16, wo.Params, c_int, c_int) void;
const T = std.testing;
fn mv(bytes: []u8, offset: usize) W.View {
    return .{ .buffer = .{ .bytes = bytes }, .offset = offset, .len = bytes.len - offset };
}
fn load(a: std.mem.Allocator) !W.Kernels {
    const header = @embedFile("../../kernels/metal/core/weight_only.h");
    const scalar = try W.scalarSource(a, header, @embedFile("../../kernels/metal/core/weight_only.metal"), true);
    defer a.free(scalar);
    const wide = try W.source(a, header, @embedFile("../../kernels/metal/core/weight_only_wide.h"), @embedFile("../../kernels/metal/core/weight_only_wide.metal"), true);
    defer a.free(wide);
    try T.expect(std.mem.indexOf(u8, wide, "TF_WEIGHT_ONLY_WIDE_BODY") != null and std.mem.indexOf(u8, scalar, "TF_WEIGHT_ONLY_WIDE_BODY") == null);
    return W.Kernels.load(.{}, scalar, wide, true);
}
test "weight-only wide launch: aligned launches take the wide body, others and scalar take today's" {
    var k = try load(T.allocator);
    try T.expectEqual(@as(usize, 10), metal.live);
    var prng = std.Random.DefaultPrng.init(7);
    var x: [2 * 80 + 8]u16 align(16) = undefined;
    var w: [5 * 80 * 2 + 16]u8 align(16) = undefined;
    for (&x) |*v| v.* = (prng.random().int(u16) & 0x807f) | 0x3e00;
    for (0..w.len / 2) |i| std.mem.writeInt(u16, w[2 * i ..][0..2], (prng.random().int(u16) & 0x807f) | 0x3d80, .little);
    var empty: [16]u8 align(16) = @splat(0);
    var out: [10]u16 align(16) = undefined;
    var want: [10]u16 = undefined;
    for ([_]c_int{ 80, 72, 77 }) |kk| for ([_]usize{ 0, 2, 16 }) |shift| for ([_]core.weight_only_wide.Body{ .wide, .scalar }) |body| {
        const p: wo.Params = .{ .rows = 2, .n = 5, .k = kk, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        const xv = mv(std.mem.sliceAsBytes(&x), shift);
        const wv = mv(&w, shift);
        const expect: core.weight_only_wide.Body = if (body == .wide and @mod(kk, 8) == 0 and shift % 16 == 0) .wide else .scalar;
        try T.expectEqual(expect, k.pick(body, p, xv, wv));
        for (0..5) |control| {
            @memset(&out, 0xffff);
            try k.testEncode(.{}, body, p, xv, wv, mv(&empty, 0), mv(&empty, 0), mv(std.mem.sliceAsBytes(&out), 0), @fromBackingInt(@intCast(control)), 3);
            try T.expectEqual(if (expect == .wide) metal.Op.wide else metal.Op.projection, metal.selected_op);
            try T.expectEqual(@as(c_int, @intCast(control)), metal.selected);
            try T.expectEqual(@as(usize, 128), metal.threads.width);
            tf_weight_only_cpu(@ptrCast(@alignCast(std.mem.sliceAsBytes(&x)[shift..].ptr)), w[shift..].ptr, &empty, &empty, &want, p, @intCast(control), 3);
            try T.expectEqualSlices(u16, &want, &out);
        }
    };
    const count = metal.calls;
    const p: wo.Params = .{ .rows = 1, .n = 1, .k = 64, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    const xv = mv(std.mem.sliceAsBytes(&x), 0);
    try T.expectError(error.WeightOnlyAlias, k.encode(.{}, .wide, p, xv, mv(&w, 0), mv(&empty, 0), mv(&empty, 0), xv));
    try T.expectError(error.WeightOnlyContext, k.encode(.{ .owner = 2 }, .wide, p, xv, mv(&w, 0), mv(&empty, 0), mv(&empty, 0), mv(std.mem.sliceAsBytes(&out), 0)));
    try T.expectEqual(count, metal.calls);
    k.deinit();
    try T.expectEqual(@as(usize, 0), metal.live);
    metal.fail_pipe = 3;
    try T.expectError(error.PlantedPipelineFailure, load(T.allocator));
    metal.fail_pipe = null;
    try T.expectEqual(@as(usize, 0), metal.live);
}

test "weight-only wide launch: rows 1 through 128 retain small decode and main tiled grids with identical row bits" {
    var k = try load(T.allocator);
    defer k.deinit();
    var prng = std.Random.DefaultPrng.init(6547);
    var x: [128 * 72]u16 align(16) = undefined;
    var w: [5 * 72 * 2]u8 align(16) = undefined;
    for (&x) |*v| v.* = (prng.random().int(u16) & 0x807f) | 0x3e00;
    for (0..w.len / 2) |i| std.mem.writeInt(u16, w[2 * i ..][0..2], (prng.random().int(u16) & 0x807f) | 0x3d80, .little);
    var empty: [16]u8 align(16) = @splat(0);
    var out: [128 * 5]u16 align(16) = undefined;
    var want: [128 * 5]u16 = undefined;
    var solo: [5]u16 align(16) = undefined;
    for (1..129) |rows| for ([_]core.weight_only_wide.Body{ .wide, .scalar }) |body| {
        var p: wo.Params = .{ .rows = @intCast(rows), .n = 5, .k = 72, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        const expect: core.weight_only_wide.Body = if (body == .wide and rows <= 4) .wide else .scalar;
        const xv = mv(std.mem.sliceAsBytes(&x), 0);
        try T.expectEqual(expect, k.pick(body, p, xv, mv(&w, 0)));
        try k.encode(.{}, body, p, xv, mv(&w, 0), mv(&empty, 0), mv(&empty, 0), mv(std.mem.sliceAsBytes(&out), 0));
        try T.expectEqual(if (expect == .wide) metal.Op.wide else metal.Op.projection, metal.selected_op);
        try T.expectEqual(@as(usize, if (expect == .wide) 2 else 1), metal.groups.width);
        try T.expectEqual(if (expect == .wide) rows else (rows + 3) / 4, metal.groups.height);
        tf_weight_only_cpu(&x, &w, &empty, &empty, &want, p, 0, 0);
        try T.expectEqualSlices(u16, want[0 .. rows * 5], out[0 .. rows * 5]);
        p.rows = 1;
        for (0..rows) |row| {
            try k.encode(.{}, body, p, mv(std.mem.sliceAsBytes(&x), row * 72 * 2), mv(&w, 0), mv(&empty, 0), mv(&empty, 0), mv(std.mem.sliceAsBytes(&solo), 0));
            try T.expectEqualSlices(u16, out[row * 5 ..][0..5], &solo);
        }
    };
}

test "weight-only wide launch: short tails of larger projections retain main and invalid rows are refused" {
    var k = try load(T.allocator);
    defer k.deinit();
    var data: [256]u8 align(16) = @splat(0);
    const v = mv(&data, 0);
    var p: wo.Params = .{ .rows = 1, .n = 1, .k = 64, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    for (129..133) |rows| {
        p.rows = @intCast(rows - 128);
        const body = core.weight_only_wide.forRows(.wide, rows);
        try T.expectEqual(core.weight_only_wide.Body.scalar, k.pick(body, p, v, v));
    }
    for ([_]c_int{ -1, 0, 129 }) |rows| {
        p.rows = rows;
        const before = metal.calls;
        try T.expectError(error.WeightOnlyShape, k.encode(.{}, .wide, p, v, v, v, v, v));
        try T.expectEqual(before, metal.calls);
    }
}

test "weight-only wide launch: unset/blank keeps wide, explicit auto picks Ultra vs scalar, and TF_QWEN4_METAL_PROJECTION is strict" {
    const env = @import("sys").environment;
    const ultra_devices = [_][]const u8{ "Apple M5 Ultra", "Apple M4 Ultra", "Apple M3 Ultra", "Apple M2 Ultra", "Apple M1 Ultra", "Apple M5 ultra", "APPLE M3 ULTRA" };
    const non_ultra_devices = [_][]const u8{ "Apple M5 Max", "Apple M4 Max", "Apple M3 Pro", "Apple M5", "Unknown GPU", "" };
    for (ultra_devices) |dev| {
        try T.expectEqual(core.weight_only_wide.Body.wide, core.weight_only_wide.autoForDevice(dev));
        for ([_]?[]const u8{ null, "", " ", "auto", "wide" }) |raw| {
            const parsed = try env.value(?u32, "TF_QWEN4_METAL_PROJECTION", raw, null);
            try T.expectEqual(core.weight_only_wide.Body.wide, core.weight_only_wide.resolveBody(parsed, dev));
        }
        const forced_scalar = try env.value(?u32, "TF_QWEN4_METAL_PROJECTION", "scalar", null);
        try T.expectEqual(core.weight_only_wide.Body.scalar, core.weight_only_wide.resolveBody(forced_scalar, dev));
    }
    for (non_ultra_devices) |dev| {
        try T.expectEqual(core.weight_only_wide.Body.scalar, core.weight_only_wide.autoForDevice(dev));
        for ([_]?[]const u8{ null, "", " ", "wide" }) |raw| {
            const parsed = try env.value(?u32, "TF_QWEN4_METAL_PROJECTION", raw, null);
            try T.expectEqual(core.weight_only_wide.Body.wide, core.weight_only_wide.resolveBody(parsed, dev));
        }
        for ([_]?[]const u8{ "auto", "scalar" }) |raw| {
            const parsed = try env.value(?u32, "TF_QWEN4_METAL_PROJECTION", raw, null);
            try T.expectEqual(core.weight_only_wide.Body.scalar, core.weight_only_wide.resolveBody(parsed, dev));
        }
    }
    for ([_][]const u8{ "WIDE", "SCALAR", "AUTO", "tiled" }) |bad| {
        try T.expectError(error.InvalidEnvironment, env.value(?u32, "TF_QWEN4_METAL_PROJECTION", bad, null));
    }
}

test "weight-only wide launch: paired wide vs scalar bytes across formats, asymmetric offsets, tail skips and Qwen4 shapes" {
    var k = try load(T.allocator);
    defer k.deinit();
    var prng = std.Random.DefaultPrng.init(7773);
    const rng = prng.random();
    var x: [8 * 128 + 16]u16 align(16) = undefined;
    var w: [9 * 128 * 2 + 160]u8 align(16) = undefined;
    var s: [9 * 8 * 4 + 32]u8 align(16) = undefined;
    var b: [9 * 8 * 4 + 32]u8 align(16) = undefined;
    var out_scalar: [8 * 9]u16 align(16) = undefined;
    var out_wide: [8 * 9]u16 align(16) = undefined;
    for (&x) |*v| v.* = (rng.int(u16) & 0x807f) | (@as(u16, rng.intRangeAtMost(u8, 0x76, 0x84)) << 7);
    rng.bytes(&w);
    for (0..s.len / 2) |i| {
        std.mem.writeInt(u16, s[2 * i ..][0..2], 0x3c00 | (rng.int(u16) & 0x7f), .little);
        std.mem.writeInt(u16, b[2 * i ..][0..2], 0xbe00 | (rng.int(u16) & 0x7f), .little);
    }
    var nv_scales: [9 * 8 + 32]u8 align(16) = undefined;
    for (&nv_scales) |*v| v.* = rng.intRangeAtMost(u8, 0x20, 0x4f);

    const shifts = [_][2]usize{ .{ 0, 0 }, .{ 16, 0 }, .{ 0, 16 }, .{ 16, 16 }, .{ 2, 0 }, .{ 8, 0 }, .{ 0, 1 }, .{ 0, 2 }, .{ 0, 8 } };
    for ([_]wo.Format{ .bf16, .f16, .fp8, .nvfp4, .mlx4, .mlx8 }) |fmt| {
        if (fmt == .bf16 or fmt == .f16) {
            for (0..w.len / 2) |i| {
                const bits: u16 = if (fmt == .bf16) (rng.int(u16) & 0x807f) | 0x3d80 else 0x3400 | (rng.int(u16) & 0x3ff);
                std.mem.writeInt(u16, w[2 * i ..][0..2], bits, .little);
            }
        } else if (fmt == .fp8) {
            for (&w) |*v| {
                var code = rng.int(u8);
                if ((code & 0x7f) == 0x7f) code ^= 1;
                v.* = code;
            }
        } else rng.bytes(&w);
        const sb_view = if (fmt == .nvfp4) mv(&nv_scales, 0) else mv(&s, 0);
        for (shifts) |sh| {
            const p: wo.Params = .{ .rows = 2, .n = 9, .k = 128, .format = fmt, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 };
            const xv = mv(std.mem.sliceAsBytes(&x), sh[0]);
            const wv = mv(&w, sh[1]);
            const expect: core.weight_only_wide.Body = if (sh[0] % 16 == 0 and sh[1] % 16 == 0) .wide else .scalar;
            try T.expectEqual(expect, k.pick(.wide, p, xv, wv));
            @memset(&out_scalar, 0xffff);
            @memset(&out_wide, 0xffff);
            try k.testEncode(.{}, .scalar, p, xv, wv, sb_view, mv(&b, 0), mv(std.mem.sliceAsBytes(&out_scalar), 0), .production, 0);
            try T.expectEqual(metal.Op.projection, metal.selected_op);
            try k.testEncode(.{}, .wide, p, xv, wv, sb_view, mv(&b, 0), mv(std.mem.sliceAsBytes(&out_wide), 0), .production, 0);
            try T.expectEqual(if (expect == .wide) metal.Op.wide else metal.Op.projection, metal.selected_op);
            try T.expectEqualSlices(u16, out_scalar[0 .. 2 * 9], out_wide[0 .. 2 * 9]);
        }
        for ([_]c_int{ 1, 2, 3, 4, 5, 8 }) |rows| {
            const p: wo.Params = .{ .rows = rows, .n = 9, .k = 128, .format = fmt, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 };
            const xv = mv(std.mem.sliceAsBytes(&x), 0);
            const wv = mv(&w, 0);
            const expect: core.weight_only_wide.Body = if (rows <= 4) .wide else .scalar;
            try T.expectEqual(expect, k.pick(.wide, p, xv, wv));
            try k.testEncode(.{}, .scalar, p, xv, wv, sb_view, mv(&b, 0), mv(std.mem.sliceAsBytes(&out_scalar), 0), .production, 0);
            try k.testEncode(.{}, .wide, p, xv, wv, sb_view, mv(&b, 0), mv(std.mem.sliceAsBytes(&out_wide), 0), .production, 0);
            try T.expectEqual(if (expect == .wide) metal.Op.wide else metal.Op.projection, metal.selected_op);
            const elems: usize = @intCast(rows * 9);
            try T.expectEqualSlices(u16, out_scalar[0..elems], out_wide[0..elems]);
        }
    }
    // projectTail skip edge: nvfp4 k=80 skip=1 (w_off=40, s_off=5) falls back; skip=2 (80, 10) stays wide.
    for ([_]struct { w_off: usize, s_off: usize, expect: core.weight_only_wide.Body }{
        .{ .w_off = 40, .s_off = 5, .expect = .scalar },
        .{ .w_off = 80, .s_off = 10, .expect = .wide },
    }) |tc| {
        const p: wo.Params = .{ .rows = 2, .n = 7, .k = 80, .format = .nvfp4, .group = 64, .scale_kind = .bf16, .global_scale = 0.3712 };
        const xv = mv(std.mem.sliceAsBytes(&x), 0);
        const wv = mv(&w, tc.w_off);
        const sv = mv(&nv_scales, tc.s_off);
        try T.expectEqual(tc.expect, k.pick(.wide, p, xv, wv));
        try k.testEncode(.{}, .scalar, p, xv, wv, sv, mv(&b, 0), mv(std.mem.sliceAsBytes(&out_scalar), 0), .production, 0);
        try k.testEncode(.{}, .wide, p, xv, wv, sv, mv(&b, 0), mv(std.mem.sliceAsBytes(&out_wide), 0), .production, 0);
        try T.expectEqual(if (tc.expect == .wide) metal.Op.wide else metal.Op.projection, metal.selected_op);
        try T.expectEqualSlices(u16, out_scalar[0..14], out_wide[0..14]);
    }
    // Every Qwen4-35B-A3B Ultra dense shape picks wide at decode rows 1..4 and scalar at rows>=5 or misaligned offsets.
    const xv0 = mv(std.mem.sliceAsBytes(&x), 0);
    const wv0 = mv(&w, 0);
    const wv2 = mv(&w, 2);
    for (core.weight_only_wide.ultra) |shape| {
        for ([_]c_int{ 1, 4, 5 }) |rows| {
            const p: wo.Params = .{ .rows = rows, .n = @intCast(shape[0]), .k = @intCast(shape[1]), .format = .nvfp4, .group = 64, .scale_kind = .bf16 };
            try T.expectEqual(if (rows <= 4) core.weight_only_wide.Body.wide else core.weight_only_wide.Body.scalar, k.pick(.wide, p, xv0, wv0));
            try T.expectEqual(core.weight_only_wide.Body.scalar, k.pick(.wide, p, xv0, wv2));
            try T.expectEqual(core.weight_only_wide.Body.scalar, k.pick(.scalar, p, xv0, wv0));
        }
    }
}
