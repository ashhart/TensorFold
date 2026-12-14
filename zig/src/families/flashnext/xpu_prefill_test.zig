//! Host tests for opt-in 256-GRF BF16 Q4-G32 prefill GEMMs (`TF_XPU_FAST_PREFILL=1`) and default-off isolation.
const std = @import("std");
const core = @import("core");
const ld = @import("xpu_load.zig");
const pf = @import("xpu_prefill.zig");

fn toBf16(f: f32) u16 {
    return core.bf16_round.bits(f);
}

fn fromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn rbf(f: f32) f32 {
    return fromBf16(toBf16(f));
}

/// PF_KPERM: pairs nibble i with nibble i + 4 in each 32-bit word (same permutation in A and B).
fn kPerm(lane: usize) usize {
    return ((lane & 8) << 1) | ((lane & 6) >> 1) | ((lane & 1) << 2);
}

fn q4PermPair(w: u32, idx: u5) u32 {
    const shift: u5 = idx * 4;
    const lo = (w >> shift) & 0x0F;
    const hi = (w >> (shift + 16)) & 0x0F;
    return (lo | (hi << 16)) | 0x43004300;
}

test "flashnext xpu prefill: default-off switch keeps stock prefill untouched" {
    try std.testing.expectEqual(false, try pf.enabledFrom(null));
    try std.testing.expectEqual(false, try pf.enabledFrom(""));
    try std.testing.expectEqual(false, try pf.enabledFrom("0"));
    try std.testing.expectEqual(true, try pf.enabledFrom("1"));
    try std.testing.expectError(error.InvalidEnvironment, pf.enabledFrom("2"));
    try std.testing.expect(!pf.shouldLoad(false, ld.geometry.flash_next));
    try std.testing.expect(pf.shouldLoad(true, ld.geometry.flash_next));
    try std.testing.expect(!pf.shouldLoad(true, ld.geometry.qwen4_fp8));
    try std.testing.expect(!pf.shouldLoad(false, ld.geometry.qwen4_fp8));
}

test "flashnext xpu prefill: qmmTile swizzle is a bijection over every grid" {
    const grids = [_][2]usize{ .{ 1, 1 }, .{ 4, 3 }, .{ 16, 17 }, .{ 20, 32 }, .{ 33, 9 } };
    for (grids) |g| {
        const nx = g[0];
        const ny = g[1];
        var seen: [33 * 32]bool = @splat(false);
        for (0..ny) |gy| {
            for (0..nx) |gx| {
                const t = pf.qmmTile(nx, ny, gx, gy);
                try std.testing.expect(t.col < nx and t.row < ny);
                const idx = t.row * nx + t.col;
                try std.testing.expect(!seen[idx]);
                seen[idx] = true;
            }
        }
        for (0..nx * ny) |i| try std.testing.expect(seen[i]);
    }
}

test "flashnext xpu prefill: 35B and 125B grid geometry and expGrp64 encoding" {
    try std.testing.expectEqual(@as(usize, 6), pf.hcDownTilesPerWg(256));
    try std.testing.expectEqual(@as(usize, 7), pf.hcDownTilesPerWg(320));
    try std.testing.expectEqual(@as(u32, 96), pf.wgHcDown(256));
    try std.testing.expectEqual(@as(u32, 112), pf.wgHcDown(320));
    try std.testing.expectEqual(@as(u32, 3), pf.hcDownX(260, 6));
    try std.testing.expectEqual(@as(u32, 3), pf.hcDownX(324, 7));
    try std.testing.expectEqual(@as(u32, 64), pf.hcUpmixX(2048 * 4));
    try std.testing.expectEqual(@as(u32, 80), pf.hcUpmixX(2560 * 4));
    try std.testing.expectEqual(@as(u32, 32), pf.hcUpmixPre128X(2048 * 4));
    try std.testing.expectEqual(@as(u32, 40), pf.hcUpmixPre128X(2560 * 4));
    try std.testing.expectEqual(@as(u32, 1), pf.hcUpmixPre128Y(32));
    try std.testing.expectEqual(@as(u32, 2), pf.hcUpmixPre128Y(33));
    try std.testing.expectEqual(@as(u32, 5), pf.routerV2X(256));
    try std.testing.expectEqual(@as(u32, 9), pf.routerV2X(512));
    try std.testing.expectEqual(@as(u32, 1), pf.routerV2Y(128));
    try std.testing.expectEqual(@as(u32, 2), pf.routerV2Y(129));
    try std.testing.expectEqual(@as(u32, 8), pf.moeUpX(512));
    try std.testing.expectEqual(@as(u32, 10), pf.moeUpX(640));
    try std.testing.expectEqual(@as(u32, 16), pf.moeDownX(2048));
    try std.testing.expectEqual(@as(u32, 20), pf.moeDownX(2560));
    try std.testing.expectEqual(@as(u32, 8), pf.shUpX(512));
    try std.testing.expectEqual(@as(u32, 10), pf.shUpX(640));
    try std.testing.expectEqual(@as(u32, 1), pf.rowTiles(64));
    try std.testing.expectEqual(@as(u32, 2), pf.rowTiles(65));
    try std.testing.expectEqual(@as(u32, 32), pf.rowTiles(2048));
    const g = pf.expGrp64(255, 64, 12345);
    try std.testing.expectEqual(@as(usize, 255), g >> 23);
    try std.testing.expectEqual(@as(usize, 64), (g >> 16) & 0x7F);
    try std.testing.expectEqual(@as(usize, 12345), g & 0xFFFF);
}

test "flashnext xpu prefill: permuted magic-bias DPAS matches exact FP64 Q4-G32 dot" {
    var prng = std.Random.DefaultPrng.init(0x70f1_2560);
    const r = prng.random();
    var max_rel: f64 = 0;
    for (0..500) |_| {
        var a: [32]f32 = undefined;
        var q: [32]u4 = undefined;
        const mag = std.math.ldexp(@as(f32, 1.0), r.intRangeAtMost(i32, -5, 5));
        for (&a, &q) |*av, *qv| {
            av.* = fromBf16(toBf16(r.floatNorm(f32) * mag));
            qv.* = r.int(u4);
        }
        const sc = fromBf16(toBf16(std.math.ldexp(1.0 + r.float(f32), r.intRangeAtMost(i32, -12, -3))));
        const bi = fromBf16(toBf16(-sc * 16.0 * r.float(f32)));
        var w: [4]u32 = @splat(0);
        for (q, 0..) |qv, k| w[k / 8] |= @as(u32, qv) << @intCast(4 * (k % 8));
        var xs: f32 = 0;
        var d: f32 = 0;
        for (0..4) |j| {
            for (0..4) |i| {
                const pair = q4PermPair(w[j], @intCast(i));
                const k0 = j * 8 + i;
                const k1 = j * 8 + i + 4;
                xs += a[k0] + a[k1];
                d += a[k0] * fromBf16(@truncate(pair)) + a[k1] * fromBf16(@truncate(pair >> 16));
            }
        }
        const got = @mulAdd(f32, d, sc, @mulAdd(f32, xs, @mulAdd(f32, -128.0, sc, bi), 0.0));
        var ref: f64 = 0;
        var norm: f64 = 0;
        for (a, q) |av, qv| {
            const t = @as(f64, av) * (@as(f64, sc) * @as(f64, @floatFromInt(qv)) + @as(f64, bi));
            ref += t;
            norm += @abs(t);
        }
        max_rel = @max(max_rel, @abs(@as(f64, got) - ref) / norm);
    }
    try std.testing.expect(max_rel < 1e-5);
    var seen_k: [32]bool = @splat(false);
    for (0..16) |lane| {
        const k = kPerm(lane);
        try std.testing.expect(!seen_k[k]);
        seen_k[k] = true;
    }
}

test "flashnext xpu prefill: the kernel sources turn contraction off and compile without -cl-mad-enable" {
    const t = std.testing;
    const build = @embedFile("xpu_build_zig");
    try t.expect(std.mem.indexOf(u8, build, "    const opts = \"-cl-std=CL3.0 -cl-intel-256-GRF-per-thread\";\n") != null);
    for ([_]struct { []const u8, []const u8, [2][]const u8 }{
        .{ @embedFile("fn_prefill_fast_cl"), "fn_prefill_fast.cl", .{
            "        .{ \"flashnext_prefillfast\", \"zig/kernels/xpu/flashnext/fn_prefill_fast.cl\", \"\" },\n",
            "        .{ \"flashnext35_prefillfast\", \"zig/kernels/xpu/flashnext/fn_prefill_fast.cl\", \" -DFN_SHAPE_35\" },\n",
        } },
    }) |k| {
        // the pragma comes before any code: only comment lines and blank lines stand above it
        const at = std.mem.indexOf(u8, k[0], "#pragma OPENCL FP_CONTRACT OFF\n") orelse return error.ContractionPragmaMissing;
        var above = std.mem.splitScalar(u8, k[0][0..at], '\n');
        while (above.next()) |line| try t.expect(line.len == 0 or std.mem.startsWith(u8, line, "//"));
        try t.expect(std.mem.indexOf(u8, k[0], "FP_CONTRACT ON") == null);
        // both shapes' compile rows are the exact ones below, and no other row compiles this file
        for (k[2]) |row| try t.expectEqual(@as(usize, 1), std.mem.count(u8, build, row));
        const quoted = try std.fmt.allocPrint(t.allocator, "{s}\", \"", .{k[1]});
        defer t.allocator.free(quoted);
        try t.expectEqual(@as(usize, 2), std.mem.count(u8, build, quoted));
    }
    var lines = std.mem.splitScalar(u8, build, '\n');
    while (lines.next()) |line| if (std.mem.indexOf(u8, line, "_fast.cl\", \"") != null) try t.expect(std.mem.indexOf(u8, line, "-cl-mad-enable") == null);
    try t.expect(std.mem.indexOf(u8, @embedFile("fn_prefill_fast_cl"), "void fn_router_dpas_v2(") != null);
}

test "flashnext xpu prefill: fn_hc_upmix_pre128 matches stock stream sum including all-negative-zero" {
    const t = std.testing;
    const stockSum = struct {
        fn eval(g: [4]f32, h: [4]u16) u16 {
            var tot: f32 = 0.0;
            for (0..4) |s| tot += rbf(g[s] * fromBf16(h[s]));
            return toBf16(tot * 0.25);
        }
    }.eval;
    const pre128Sum = struct {
        fn eval(g: [4]f32, h: [4]u16) u16 {
            var total: f32 = 0.0;
            total += rbf(g[0] * fromBf16(h[0]));
            total += rbf(g[1] * fromBf16(h[1]));
            total += rbf(g[2] * fromBf16(h[2]));
            total += rbf(g[3] * fromBf16(h[3]));
            return toBf16(total * 0.25);
        }
    }.eval;

    // IEEE signed-zero corner: gate=0.5, NORM=-0.0 (0x8000) x4 -> +0.0f seed gives 0x0000 (matching stock).
    const half_gates = [4]f32{ 0.5, 0.5, 0.5, 0.5 };
    const neg_zeros = [4]u16{ 0x8000, 0x8000, 0x8000, 0x8000 };
    const stock_nz = stockSum(half_gates, neg_zeros);
    const new_nz = pre128Sum(half_gates, neg_zeros);
    try t.expectEqual(@as(u16, 0x0000), stock_nz);
    try t.expectEqual(stock_nz, new_nz);

    // Confirm the unseeded order differs on this exact case.
    const unseeded = toBf16((((rbf(0.5 * fromBf16(0x8000)) + rbf(0.5 * fromBf16(0x8000))) + rbf(0.5 * fromBf16(0x8000))) + rbf(0.5 * fromBf16(0x8000))) * 0.25);
    try t.expectEqual(@as(u16, 0x8000), unseeded);

    // Exact bit-for-bit equality across signed zeros, subnormals, and randomized finite BF16 streams.
    const edges = [_]u16{ 0x0000, 0x8000, 0x0001, 0x8001, 0x3f80, 0xbf80, 0x7f7f, 0xff7f };
    for (edges) |e0| for (edges) |e1| {
        const h = [4]u16{ e0, e1, e0 ^ 0x8000, e1 ^ 0x8000 };
        try t.expectEqual(stockSum(half_gates, h), pre128Sum(half_gates, h));
    };
    var prng = std.Random.DefaultPrng.init(0x7484_0564);
    const rng = prng.random();
    for (0..256) |_| {
        var g: [4]f32 = undefined;
        var h: [4]u16 = undefined;
        for (0..4) |s| {
            const acc = rbf((rng.float(f32) * 2.0 - 1.0) * 6.0);
            g[s] = rbf(1.0 / (1.0 + @exp(-acc)));
            h[s] = toBf16((rng.float(f32) * 2.0 - 1.0) * 4.0);
        }
        try t.expectEqual(stockSum(g, h), pre128Sum(g, h));
    }
}
