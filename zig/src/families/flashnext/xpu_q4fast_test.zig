//! Host tests for opt-in fast Q4-G32 decode/verify kernels (`TF_XPU_FAST_Q4=1`) and default-off isolation.
const std = @import("std");
const ld = @import("xpu_load.zig");
const q4f = @import("xpu_q4fast.zig");

fn toBf16(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    return @truncate((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

fn fromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn q4Pair(w: u32, p: u5) u32 {
    const b = w >> (8 * p);
    return ((b & 0x0F) | ((b & 0xF0) << 12)) | 0x43004300;
}

const Group = struct {
    a: [32]f32,
    q: [32]u4,
    sc: f32,
    bi: f32,

    fn random(r: std.Random) Group {
        var g: Group = undefined;
        const mag = std.math.ldexp(@as(f32, 1.0), r.intRangeAtMost(i32, -6, 6));
        for (&g.a, &g.q) |*a, *q| {
            a.* = fromBf16(toBf16(r.floatNorm(f32) * mag));
            q.* = r.int(u4);
        }
        g.sc = fromBf16(toBf16(std.math.ldexp(1.0 + r.float(f32), r.intRangeAtMost(i32, -12, -3))));
        g.bi = fromBf16(toBf16(-g.sc * 16.0 * r.float(f32)));
        return g;
    }

    fn words(g: Group) [4]u32 {
        var w: [4]u32 = @splat(0);
        for (g.q, 0..) |q, k| w[k / 8] |= @as(u32, q) << @intCast(4 * (k % 8));
        return w;
    }

    fn exact(g: Group) struct { dot: f64, norm: f64 } {
        var dot: f64 = 0;
        var norm: f64 = 0;
        for (g.a, g.q) |a, q| {
            const t = @as(f64, a) * (@as(f64, g.sc) * @as(f64, @floatFromInt(q)) + @as(f64, g.bi));
            dot += t;
            norm += @abs(t);
        }
        return .{ .dot = dot, .norm = norm };
    }
};

fn fastGroup(g: Group, q_in: f32) f32 {
    const w = g.words();
    var xs: f32 = 0;
    var d: f32 = 0;
    for (0..32) |k| {
        const pair = q4Pair(w[k / 8], @intCast((k % 8) / 2));
        const half: u16 = @truncate(if (k % 2 == 0) pair else pair >> 16);
        xs += g.a[k];
        d += g.a[k] * fromBf16(half);
    }
    const bi_adj = @mulAdd(f32, -128.0, g.sc, g.bi);
    return @mulAdd(f32, xs, bi_adj, @mulAdd(f32, d, g.sc, q_in));
}

fn stockGroup(g: Group, q_in: f32) f32 {
    var xs: f32 = 0;
    var d: f32 = 0;
    for (g.a, g.q) |a, q| {
        xs += a;
        d += a * @as(f32, @floatFromInt(q));
    }
    return @mulAdd(f32, xs, g.bi, @mulAdd(f32, d, g.sc, q_in));
}

test "flashnext xpu q4fast: default-off switch keeps stock bit-exact dispatch untouched" {
    try std.testing.expectEqual(false, try q4f.enabledFrom(null));
    try std.testing.expectEqual(false, try q4f.enabledFrom(""));
    try std.testing.expectEqual(false, try q4f.enabledFrom("0"));
    try std.testing.expectEqual(true, try q4f.enabledFrom("1"));
    try std.testing.expectError(error.InvalidEnvironment, q4f.enabledFrom("2"));
    try std.testing.expect(!q4f.shouldLoad(false, ld.geometry.flash_next));
    try std.testing.expect(q4f.shouldLoad(true, ld.geometry.flash_next));
    try std.testing.expect(!q4f.shouldLoad(true, ld.geometry.qwen4_fp8));
    try std.testing.expect(!q4f.shouldLoad(false, ld.geometry.qwen4_fp8));
}

test "flashnext xpu q4fast: magic-bias pairs decode to 128 + q in stock K order" {
    for (0..16) |q| try std.testing.expectEqual(@as(f32, @floatFromInt(128 + q)), fromBf16(@intCast(0x4300 | q)));
    var prng = std.Random.DefaultPrng.init(0x5134_f0a5);
    const r = prng.random();
    for (0..1000) |_| {
        const w = r.int(u32);
        for (0..4) |p| {
            const pair = q4Pair(w, @intCast(p));
            try std.testing.expectEqual(@as(f32, @floatFromInt(128 + ((w >> @intCast(8 * p)) & 15))), fromBf16(@truncate(pair)));
            try std.testing.expectEqual(@as(f32, @floatFromInt(128 + ((w >> @intCast(8 * p + 4)) & 15))), fromBf16(@truncate(pair >> 16)));
        }
    }
}

test "flashnext xpu q4fast: magic-bias group dot matches exact Q4-G32 reference" {
    var prng = std.Random.DefaultPrng.init(0x0b70_4f45);
    const r = prng.random();
    var max_rel: f64 = 0;
    var max_rel_stock: f64 = 0;
    for (0..1000) |_| {
        const g = Group.random(r);
        const ref = g.exact();
        const got = fastGroup(g, 0.0);
        try std.testing.expect(std.math.isFinite(got));
        max_rel = @max(max_rel, @abs(@as(f64, got) - ref.dot) / ref.norm);
        max_rel_stock = @max(max_rel_stock, @abs(@as(f64, stockGroup(g, 0.0)) - ref.dot) / ref.norm);
    }
    try std.testing.expect(max_rel < 1e-5);
    try std.testing.expect(max_rel_stock < 1e-5);
    var row_max: f64 = 0;
    for (0..50) |_| {
        var acc: f32 = 0;
        var dot: f64 = 0;
        var norm: f64 = 0;
        for (0..64) |_| {
            const g = Group.random(r);
            const ref = g.exact();
            acc = fastGroup(g, acc);
            dot += ref.dot;
            norm += ref.norm;
        }
        try std.testing.expect(std.math.isFinite(acc));
        row_max = @max(row_max, @abs(@as(f64, acc) - dot) / norm);
    }
    try std.testing.expect(row_max < 1e-5);
}

test "flashnext xpu q4fast: launch geometry, split-K and SLM fit Xe2 for 35B and 125B" {
    const cases = [_]struct { model: ld.geometry.Shape, router_tiles: u32, batch: usize }{
        .{ .model = ld.geometry.qwen4_fp8, .router_tiles = 17, .batch = 4 },
        .{ .model = ld.geometry.flash_next, .router_tiles = 33, .batch = 5 },
    };
    for (cases) |c| {
        try std.testing.expectEqual(c.batch, q4f.batch(c.model.hidden));
        try std.testing.expectEqual(c.router_tiles, q4f.routerTiles(c.model.experts));
        try std.testing.expectEqual(@as(u32, @intCast((c.model.low + 4 + 15) / 16)), q4f.hcDownTiles(c.model.low + 4));
        try std.testing.expectEqual(@as(u32, @intCast(c.model.hidden / 16)), q4f.hcUpmixTiles(c.model.wide()));
        try std.testing.expectEqual(@as(u32, @intCast(c.model.expert_width / 16)), q4f.shUpTiles(c.model.expert_width));
        try std.testing.expectEqual(@as(u32, @intCast((c.model.topk + 1) * 64)), q4f.fuseWgDownCombine1(c.model.topk));
        const p_head = q4f.qmvPlan(c.model.hidden, ld.vocab);
        try std.testing.expectEqual(@as(u32, 1), p_head.ks);
        const p_small = q4f.qmvPlan(c.model.hidden, c.model.hidden);
        try std.testing.expectEqual(@as(u32, 8), p_small.ks);
        try std.testing.expectEqual(@as(u32, @intCast(c.model.hidden / 16)), p_small.x);
    }
    for ([_]q4f.Kernel{ .hc_down, .hc_upmix, .sh_up, .router, .qmv, .moe_up, .moe_down }) |k| {
        try std.testing.expect(q4f.slmBytes(k, false) <= 32768);
        try std.testing.expect(q4f.slmBytes(k, true) <= 65536);
    }
}

test "flashnext xpu q4fast: fused MoE plan splits 1-row combine from 2..16-row up-only" {
    const p1 = q4f.moePlan(1, true, true, true);
    try std.testing.expect(p1.fused_route and p1.up_all and p1.down_combine);
    const p8 = q4f.moePlan(8, true, true, true);
    try std.testing.expect(p8.fused_route and p8.up_all and !p8.down_combine);
    const p17 = q4f.moePlan(17, true, true, true);
    try std.testing.expect(!p17.fused_route and !p17.up_all and !p17.down_combine);
    const p_off = q4f.moePlan(1, false, false, true);
    try std.testing.expect(!p_off.fused_route and !p_off.up_all and !p_off.down_combine);
}

test "flashnext xpu q4fast: the kernel sources turn contraction off and compile without -cl-mad-enable" {
    const t = std.testing;
    const build = @embedFile("xpu_build_zig");
    try t.expect(std.mem.indexOf(u8, build, "    const opts_rows = \"-cl-std=CL3.0 -cl-intel-128-GRF-per-thread\";\n") != null);
    for ([_]struct { []const u8, []const u8, [2][]const u8 }{
        .{ @embedFile("fn_q4_fast_cl"), "fn_q4_fast.cl", .{
            "        .{ \"flashnext_q4fast\", \"zig/kernels/xpu/flashnext/fn_q4_fast.cl\", \"\" },\n",
            "        .{ \"flashnext35_q4fast\", \"zig/kernels/xpu/flashnext/fn_q4_fast.cl\", \" -DFN_SHAPE_35\" },\n",
        } },
        .{ @embedFile("fn_fuse_fast_cl"), "fn_fuse_fast.cl", .{
            "        .{ \"flashnext_fusefast\", \"zig/kernels/xpu/flashnext/fn_fuse_fast.cl\", \"\" },\n",
            "        .{ \"flashnext35_fusefast\", \"zig/kernels/xpu/flashnext/fn_fuse_fast.cl\", \" -DFN_SHAPE_35\" },\n",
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
}
