//! The TFQ3 grouped MoE and fused dense SwiGLU host contract's cases: bytes, planted faults and launch bounds.
const std = @import("std");
const host = @import("contract_tfq3_grouped_host.zig");
const ref = @import("contract_tfq3_grouped_ref.zig");
const faults = @import("tfq3_grouped_faults.zig");
const data = @import("tfq3_test_data.zig");

const t = std.testing;

extern fn tf_tq3h_run(
    variant: c_int,
    kernel: c_int,
    bits: c_uint,
    args: *const [17]u64,
    gx: c_uint,
    gy: c_uint,
    threads: c_uint,
) c_int;
extern fn tf_tq3h_glu(shared: c_int, g: f32, u: f32, lim: f32, mode: c_uint) f32;

/// Mode 0 with a clamp, FP32 rows and routing weights; mode 2 with a tight clamp, bfloat16 rows, PDL, no weights.
fn moeCases(f: anytype) ![2]*host.Moe {
    const a = try host.Moe.init(f, 7.0, 0, true, true, false);
    errdefer a.deinit();
    return .{ a, try host.Moe.init(f, 0.75, 2, false, false, true) };
}

/// Each width once: unsplit signs, split and offset signs with a padded row stride, and mode 1 without a clamp.
fn denseCases(f: anytype) ![3]*host.Dense {
    const a = try host.Dense.init(f, 0, .{ .{}, .{} }, 256, 7.0, 0, false);
    errdefer a.deinit();
    const b = try host.Dense.init(f, 1, .{ .{ .row_off = 128 }, .{ .row_off = 300, .split = 384 } }, 272, 0.5, 2, true);
    errdefer b.deinit();
    return .{ a, b, try host.Dense.init(f, 2, .{ .{ .row_off = 640 }, .{} }, 256, 0.0, 1, false) };
}

test "TFQ3 grouped contract: fixture sums are exact, so gate, up and dense bytes do not depend on MMA order" {
    const f = try host.Fixture.init();
    defer f.deinit();
    var x: [8 * 128]f16 = undefined;
    for (0..data.mixed_unique) |u| for (0..2) |which| {
        const m = f.mats[u][which];
        for (0..8) |r| {
            ref.dyadic(x[r * 128 ..][0..128], r + u);
            const n_bc = m.k / 128;
            for (0..m.w.len / m.k) |row| {
                const w = m.w[row * m.k ..][0..m.k];
                try t.expect(ref.exactDot(x[r * 128 ..][0..128], w, m.scales[row / 128 * n_bc ..][0..n_bc]));
            }
        }
    };
}

test "TFQ3 grouped contract: grouped gate+up and down write the oracle's bytes at 3, 4 and 5 bits" {
    host.setMath();
    const f = try host.Fixture.init();
    defer f.deinit();
    const cases = try moeCases(f);
    defer for (cases) |c| c.deinit();
    for (cases) |c| {
        try t.expectEqual(@as(usize, 0), try c.run(f, 0));
        try t.expectEqual(@as(usize, 6), host.Rig.len);
        for (host.Rig.launches[0..6], 0..) |l, i| {
            try t.expectEqual(@as(u32, @intCast(i / 2 + 3)), l.bits);
            try t.expectEqual(c.pdl, l.pdl);
            try host.checkLaunch(l, if (l.kind == .gate_up) host.inter else host.dims);
        }
    }
    try t.expect(cases[0].counts[0] >= 7);
}

test "TFQ3 grouped contract: fused dense SwiGLU writes the oracle's bytes at 3, 4 and 5 bits" {
    host.setMath();
    const f = try host.Fixture.init();
    defer f.deinit();
    const cases = try denseCases(f);
    defer for (cases) |c| c.deinit();
    for (cases, 0..) |c, i| {
        try t.expectEqual(@as(usize, 0), try c.run(f, 0));
        try t.expectEqual(@as(usize, 1), host.Rig.len);
        try t.expectEqual(@as(u32, @intCast(data.Mixed.bitsOf(i))), host.Rig.launches[0].bits);
        try host.checkLaunch(host.Rig.launches[0], host.inter);
    }
}

test "TFQ3 grouped contract: every planted fault in the CUDA source changes output bytes" {
    host.setMath();
    const f = try host.Fixture.init();
    defer f.deinit();
    const moe = try moeCases(f);
    defer for (moe) |c| c.deinit();
    const dense = try denseCases(f);
    defer for (dense) |c| c.deinit();
    for (faults.list, 1..) |fault, i| {
        const v: c_int = @intCast(i);
        var caught: usize = 0;
        for (moe) |c| if (caught == 0) {
            caught += try c.run(f, v);
        };
        for (dense) |c| if (caught == 0) {
            caught += try c.run(f, v);
        };
        if (caught == 0) std.debug.print("planted fault not caught: {s}\n", .{fault.name});
        try t.expect(caught > 0);
    }
}

/// tfq3_opt_glu as it was: fminf and fmaxf (Zig's @min and @max) return the operand that is not NaN.
fn oldGlu(g: f32, u: f32, lim: f32, mode: u32) f32 {
    @setFloatMode(.strict);
    var gv = ref.fromBf16(ref.bf16(g));
    var uv = ref.fromBf16(ref.bf16(u));
    if (mode != 1 and lim > 0.0) {
        const fl = if (mode == 2) lim else ref.fromBf16(ref.bf16(lim));
        gv = @min(gv, fl);
        uv = @min(@max(uv, -fl), fl);
    }
    const s = ref.fromBf16(ref.bf16(gv / (1.0 + ref.expF(-gv))));
    return ref.fromBf16(ref.bf16(s * uv));
}

fn bitsOf(x: f32) u32 {
    return @bitCast(x);
}

test "TFQ3 grouped contract: the opt-in SwiGLU keeps a NaN as tfq3_glu does, and every other bf16 input's bits" {
    host.setMath();
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);
    const others = [_]f32{ nan, -nan, -inf, -30, -7, -0.0, 0.0, 1, 7, inf };
    const cases = [_]struct { f32, u32 }{ .{ 7, 0 }, .{ inf, 0 }, .{ 0.75, 2 }, .{ 7, 1 } };
    var hidden: usize = 0; // NaN inputs the old clamps turned into a number
    for (cases) |c| for (0..1 << 16) |b| {
        const lim, const mode = c;
        const v: f32 = @bitCast(@as(u32, @intCast(b)) << 16);
        for (others) |o| for ([_][2]f32{ .{ v, o }, .{ o, v } }) |p| {
            const got = tf_tq3h_glu(0, p[0], p[1], lim, mode);
            try t.expectEqual(bitsOf(ref.glu(p[0], p[1], lim, mode)), bitsOf(got));
            if (mode == 0) try t.expectEqual(bitsOf(tf_tq3h_glu(1, p[0], p[1], lim, mode)), bitsOf(got));
            const old = oldGlu(p[0], p[1], lim, mode);
            if (std.math.isNan(p[0]) or std.math.isNan(p[1])) {
                try t.expect(std.math.isNan(got));
                hidden += @intFromBool(!std.math.isNan(old));
            } else if (!std.math.isNan(old)) try t.expectEqual(bitsOf(old), bitsOf(got)) else try t.expect(std.math.isNan(got));
        };
    };
    try t.expect(hidden > 0);
}

test "TFQ3 grouped contract: shipped tfq3 and tfq3_moe sources hold no opt-in code; only the tfq3_grouped unit does" {
    const src = @import("shipped_tfq3");
    const markers = [_][]const u8{
        "griddepcontrol", "createpolicy", "cache_hint",       "tfq3_pdl",         "tfq3_opt_",
        "tfq3_dense_pdl", "tfq3_mma.cuh", "tfq3_moe_grouped", "prefill64_swiglu",
    };
    for (src.shipped) |text| {
        for (markers) |m| try t.expect(std.mem.indexOf(u8, text, m) == null);
    }
    const entries = [_][]const u8{
        "tf_tfq3_pdl_fwht_x(",                "tf_tfq3_pdl_fwht_y(",                   "tf_tfq3_pdl_moe_gu_swiglu(",
        "tf_tfq3_pdl_moe_down(",              "tf_tfq3_pdl_wmma_sk8_##B##b(",          "tf_tfq3_pdl_wmma_fused_##B##b(",
        "tf_tfq3_pdl_wmma_prefill64_##B##b(", "tf_tfq3_wmma_prefill64_swiglu_##B##b(", "tf_tfq3_moe_grouped_gateup_##B##b(",
        "tf_tfq3_moe_grouped_down_##B##b(",
    };
    for (entries) |e| try t.expect(std.mem.indexOf(u8, src.opt_in, e) != null);
}

test "TFQ3 grouped contract: launch bounds are the kernels' own, and other launches lose bytes" {
    host.setMath();
    const f = try host.Fixture.init();
    defer f.deinit();
    const moe = try host.Moe.init(f, 7.0, 0, true, true, false);
    defer moe.deinit();
    try t.expectEqual(@as(usize, 0), try moe.run(f, 0));
    const good = host.Rig.launches[0];
    try t.expectEqual(host.Kind.gate_up, good.kind);
    var shapes = [_]host.Launch{ good, good, good, good };
    shapes[0].block[0] = 128;
    shapes[1].grid[1] = @intCast(moe.counts[0] - 1);
    shapes[2].grid[0] = 1;
    shapes[3].block[1] = 2;
    for (shapes) |l| try t.expectError(error.Tfq3GroupedLaunch, host.checkLaunch(l, host.inter));
    for (shapes[0..3]) |l| {
        @memset(std.mem.sliceAsBytes(moe.act), 0xA5);
        for (0..3) |bi| {
            var each = l;
            each.bits = @intCast(bi + 3);
            try t.expectEqual(@as(c_int, 0), tf_tq3h_run(
                0,
                0,
                each.bits,
                &each.args,
                each.grid[0],
                each.grid[1],
                each.block[0],
            ));
        }
        try t.expect(differ(std.mem.sliceAsBytes(moe.act), std.mem.sliceAsBytes(moe.want_act)) > 0);
    }
}

fn differ(got: []const u8, want: []const u8) usize {
    var n: usize = 0;
    for (got, want) |g, w| n += @intFromBool(g != w);
    return n;
}
