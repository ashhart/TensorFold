//! TF_DSV41_EXL3_ROUND on this GPU: sums against a big-integer host sum, the same at every row count and path.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const ex = @import("exl3_proj").exl3_projection;
const sources = @import("kernel_sources");

const testing = std.testing;
const lane = pkg.exl3_lane;
const xr = lane.round_dense;
const Ref = pkg.ctx.Ref;
const R: u32 = xr.max_rows;
const counts = [_]u32{ 256, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65, 128 };

test {
    _ = @import("exl3_round_sites_test.zig");
}

const Pass = struct {
    pool: mtl.objc.Pool,
    cb: mtl.CommandBuffer,
    e: mtl.ComputeEncoder,

    fn begin(q: mtl.Queue) Pass {
        const pool = mtl.objc.Pool.push();
        const cb = q.commandBuffer();
        return .{ .pool = pool, .cb = cb, .e = cb.compute(.concurrent) };
    }

    fn finish(p: Pass) !void {
        defer p.pool.pop();
        p.e.end();
        p.cb.commit();
        p.cb.wait();
        if (p.cb.failure()) |msg| {
            std.debug.print("command buffer failed: {s}\n", .{msg});
            return error.CommandBufferFailed;
        }
    }
};

/// A trellis, random or one byte throughout (weights near -1.93: the largest sums), with +-1/sqrt(K) scales.
const Mat = struct {
    tb: mtl.Buffer,
    su: mtl.Buffer,
    sv: mtl.Buffer,
    m: ex.Matrix,

    fn init(device: mtl.Device, k: usize, n: usize, halves: u16, seed: u64, random: bool) !Mat {
        const probe: ex.Matrix = .{ .trellis = undefined, .suh = undefined, .svh = undefined, .k = k, .n = n, .width = .{ .halves = halves }, .codebook = .mcg };
        const bytes = try probe.storageBytes();
        const tb = try device.buffer(bytes, mtl.ResourceOptions.shared);
        errdefer tb.deinit();
        const su = try device.buffer(k * 2, mtl.ResourceOptions.shared);
        errdefer su.deinit();
        const sv = try device.buffer(n * 2, mtl.ResourceOptions.shared);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (random) rng.bytes(tb.contents()[0..bytes]) else @memset(tb.contents()[0..bytes], 0xaa);
        const scale: f16 = @floatCast(1.0 / @sqrt(@as(f32, @floatFromInt(k))));
        for (su.slice(u16, k)) |*v| v.* = @bitCast(if (rng.boolean()) @as(f16, 1) else @as(f16, -1));
        for (sv.slice(u16, n)) |*v| v.* = @bitCast(if (rng.boolean()) scale else -scale);
        return .{ .tb = tb, .su = su, .sv = sv, .m = .{ .trellis = .{ .buffer = tb }, .suh = .{ .buffer = su }, .svh = .{ .buffer = sv }, .k = k, .n = n, .width = .{ .halves = halves }, .codebook = .mcg } };
    }

    fn deinit(m: Mat) void {
        m.sv.deinit();
        m.su.deinit();
        m.tb.deinit();
    }
};

fn half(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

/// Rotated rows as the sums kernels read them. 0 plain; 1 cancelling pairs; 2 past the digits, Inf, NaN; 3 by 128.
fn fill(x: []u16, k: usize, family: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (x, 0..) |*v, i| {
        const row = i / k;
        const col = i % k;
        const u = rng.float(f32) * 2 - 1;
        switch (family) {
            0 => v.* = half(u * std.math.pow(f32, 2, -@as(f32, @floatFromInt(row % 12)))),
            1 => {
                // pairs of +a, -a an eighth of K apart leave the small terms alone in the exact sum
                const big = 1 + @as(f32, @floatFromInt((col % (k / 8)) % 97)) * 1.25;
                const small = u * std.math.pow(f32, 2, -@as(f32, @floatFromInt(6 + row % 14)));
                v.* = half(if (col % 5 == 0) small else if ((col / (k / 8)) % 2 == 0) big else -big);
            },
            // halves from 127.5 up to 128: the digits leave them to the wide kernel, the one-row kernel keeps them
            3 => v.* = switch (row % 4) {
                // the largest half under 128 throughout: on the one-weight matrix the int64 sum's largest
                0 => 0x57ff,
                1 => (0x57f8 + @as(u16, rng.int(u3))) | (@as(u16, rng.int(u1)) << 15),
                2 => if (col % 5 == 0) (0x57f8 + @as(u16, rng.int(u3))) | (@as(u16, rng.int(u1)) << 15) else half(u * 127),
                // 128 itself now and then: the first half of the one-row kernel's wide arm
                else => if (col == 3 and row % 8 == 7) 0x5800 else half(u * 127.9),
            },
            else => v.* = switch (row % 8) {
                0 => half(u * 60000),
                1 => if (col == 77) 0x7c00 else half(u),
                2 => if (col == k - 3) 0x7e01 else half(u * 3),
                3 => if (col == 5) 0x7c00 else if (col == k / 2) 0xfc00 else half(u),
                4 => half(if (u < 0) u * 72 - 127.5 else u * 72 + 127.5),
                5 => if (col % 3 == 0) @as(u16, @truncate(rng.int(u16) & 0x83ff)) else half(u * 0.01),
                // both sides of the flag: 127.4375 is the digits' last half, 127.5 the wide kernel's first
                6 => if (col % 7 == 0) 0x57f7 + @as(u16, @intFromBool(row >= 8)) else if (col % 7 == 1) 0xd7f7 + @as(u16, @intFromBool(row >= 8)) else half(u * 127),
                // the largest half: on the one-weight matrix a sum passes 2^63 units (the wide sticky arm)
                else => 0x7bff,
            },
        }
    }
}

/// The one-row kernel's launches of the rig's lane.
var row_count: u64 = 0;

const Rig = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    p: lane.Pipes,
    scratch: mtl.Buffer,
    /// rows launched, and rows of units launches that went to the wide kernel
    launches: u64 = 0,
    wide: u64 = 0,

    fn init() !Rig {
        return initMode(.off);
    }

    fn initMode(mode: lane.Mode) !Rig {
        const device = try mtl.Device.init();
        errdefer device.deinit();
        if (!device.tensorUnits()) return error.SkipZigTest;
        const queue = try pkg.boot.openQueue(device, true);
        errdefer queue.deinit();
        var p = try lane.Pipes.loadWith(device, .{ .round = true, .split_k = 16, .prefill_tensorops = mode });
        errdefer p.deinit();
        p.round.?.row_seen = &row_count;
        return .{ .device = device, .queue = queue, .p = p, .scratch = try device.buffer(96 << 20, mtl.ResourceOptions.shared) };
    }

    fn deinit(r: *Rig) void {
        r.scratch.deinit();
        r.p.deinit();
        r.queue.deinit();
        r.device.deinit();
    }

    /// The fp32 sums of `rows` rotated rows `x`, as the lane leaves them in the scratch.
    fn sums(r: *Rig, m: ex.Matrix, x: []const u16, rows: u32, path: xr.Path) ![]const u32 {
        const s = try xr.Slices.of(m.k, m.n, rows);
        @memcpy(r.scratch.slice(u16, rows * m.k), x[0 .. rows * m.k]);
        @memset(r.scratch.contents()[s.sums..s.end], 0xa5);
        const pass = Pass.begin(r.queue);
        ex.useMatrix(pass.e, m);
        _ = try r.p.round.?.sumsOf(pass.e, m, r.p.round.?.find(m).?, rows, .{ .buf = r.scratch }, path);
        try pass.finish();
        r.launches += rows;
        if (path == .units) r.wide += try xr.listed(.{ .buf = r.scratch }, m.k, m.n, rows);
        return @as([*]const u32, @ptrCast(@alignCast(r.scratch.contents() + s.sums)))[0 .. rows * m.n];
    }
};

const Shape = struct { k: usize, n: usize, halves: u16, random: bool = true, most: u32 = R, ref_rows: u32 = 24 };
const shapes = [_]Shape{
    .{ .k = 5120, .n = 1280, .halves = 12, .ref_rows = R }, .{ .k = 5120, .n = 512, .halves = 12, .ref_rows = R },
    .{ .k = 1280, .n = 32768, .halves = 12 },               .{ .k = 4096, .n = 1024, .halves = 12, .ref_rows = R },
    .{ .k = 8192, .n = 5120, .halves = 12 },                .{ .k = 1280, .n = 4096, .halves = 12, .ref_rows = R },
    .{ .k = 512, .n = 128, .halves = 12, .ref_rows = R },   .{ .k = 5120, .n = 2304, .halves = 12 },
    .{ .k = 2304, .n = 5120, .halves = 12 },                .{ .k = 5120, .n = 129280, .halves = 16, .most = 16, .ref_rows = 3 },
    .{ .k = 256, .n = 128, .halves = 16, .ref_rows = R },   .{ .k = 8192, .n = 256, .halves = 12, .random = false, .ref_rows = R },
};

const Tally = struct {
    checked: u64 = 0,
    wrong: u64 = 0,
    differ: u64 = 0,
    compared: u64 = 0,
    huge: u64 = 0,
    /// one-row launches whose row holds a half from 128, and those whose largest is in 127.5 up to 128
    arm: u64 = 0,
    band: u64 = 0,

    fn add(t: *Tally, o: Tally) void {
        t.checked += o.checked;
        t.wrong += o.wrong;
        t.differ += o.differ;
        t.compared += o.compared;
        t.huge += o.huge;
        t.arm += o.arm;
        t.band += o.band;
    }
};

/// One shape over the three input families: the 256-row launch against the host, every other count against it.
fn run(r: *Rig, s: Shape, si: usize, only_full: bool, say: bool) !Tally {
    const a = testing.allocator;
    var all: Tally = .{};
    const mat = try Mat.init(r.device, s.k, s.n, s.halves, 0x726e + si, s.random);
    defer mat.deinit();
    try testing.expectEqual(@as(usize, 1), try r.p.round.?.repack(a, r.device, &.{mat.m}));
    defer r.p.round.?.copies.clear();
    const wf = try a.alloc(f16, s.k * s.n);
    defer a.free(wf);
    const words = @as([*]const i16, @ptrCast(@alignCast(mat.tb.contents())))[0 .. try mat.m.storageBytes() / 2];
    const w = try a.alloc(i16, s.k * s.n);
    defer a.free(w);
    xr.check.integers(mat.m.width, words, s.k, s.n, wf, w);
    const x = try a.alloc(u16, R * s.k);
    defer a.free(x);
    const full = try a.alloc(u32, @as(usize, s.most) * s.n);
    defer a.free(full);
    for (0..3) |family| {
        fill(x, s.k, family, 0x900 + si * 8 + family);
        var t: Tally = .{};
        for (counts) |count| {
            const rows = @min(count, s.most);
            if (only_full and count != R) continue;
            const got = try r.sums(mat.m, x, rows, .units);
            if (count == R) {
                @memcpy(full, got);
                // every place of a 16-row group, rows of other groups, and the last
                for (0..s.most) |row| {
                    if (s.ref_rows < R and row + 4 >= s.ref_rows and row % 37 != 0 and row != s.most - 1) continue;
                    for (0..s.n) |col| {
                        const want = xr.check.rounded(x[row * s.k ..][0..s.k], w, s.n, col);
                        t.wrong += @intFromBool(want != full[row * s.n + col]);
                        // finite and at least 2^26: more than 2^63 units of 2^-37
                        t.huge += @intFromBool((want & 0x7fffffff) >= 0x4c800000 and (want & 0x7fffffff) < 0x7f800000);
                    }
                    t.checked += s.n;
                }
            } else {
                for (got, full[0..got.len]) |g, f| t.differ += @intFromBool(g != f);
                t.compared += got.len;
                // up to 16 rows, also the wide kernel alone on every row
                if (rows <= 16) {
                    for (try r.sums(mat.m, x, rows, .direct), full[0 .. rows * s.n]) |g, f| t.differ += @intFromBool(g != f);
                    t.compared += rows * s.n;
                }
            }
        }
        if (say) std.debug.print("dsv41 exl3 round {d}x{d} family {d}: {d} sums against the host, {d} wrong; other row counts and paths differ in {d}\n", .{ s.k, s.n, family, t.checked, t.wrong, t.differ });
        all.checked += t.checked;
        all.wrong += t.wrong;
        all.differ += t.differ;
        all.compared += t.compared;
        all.huge += t.huge;
    }
    return all;
}

test "dsv41 exl3 round device: sums equal rn of the big-integer sum and do not depend on the row count" {
    var r = try Rig.init();
    defer r.deinit();
    var bad: u64 = 0;
    var checked: u64 = 0;
    var compared: u64 = 0;
    var huge: u64 = 0;
    for (shapes, 0..) |s, si| {
        const t = try run(&r, s, si, false, true);
        bad += t.wrong + t.differ;
        checked += t.checked;
        compared += t.compared;
        huge += t.huge;
    }
    std.debug.print("{s} dsv41 exl3 round: {d} sums against the host, {d} against the 256-row launch, {d} wrong; {d} rows launched, {d} of the units' through the wide kernel, {d} sums past 2^26\n", .{ if (bad == 0) "PASS" else "FAIL", checked, compared, bad, r.launches, r.wide, huge });
    try testing.expect(r.wide > 0 and checked > 0 and compared > 0 and huge > 0);
    try testing.expectEqual(@as(u64, 0), bad);
}

/// One 6 bpw shape through the one-row kernel, a row a launch: against the host and the 256-row launch's rows.
fn runRow(r: *Rig, s: Shape, si: usize, say: bool) !Tally {
    const a = testing.allocator;
    var all: Tally = .{};
    const mat = try Mat.init(r.device, s.k, s.n, s.halves, 0x726e + si, s.random);
    defer mat.deinit();
    try testing.expectEqual(@as(usize, 1), try r.p.round.?.repack(a, r.device, &.{mat.m}));
    defer r.p.round.?.copies.clear();
    try testing.expect(xr.rowTakes(mat.m, 1) and !xr.rowTakes(mat.m, 2));
    const wf = try a.alloc(f16, s.k * s.n);
    defer a.free(wf);
    const words = @as([*]const i16, @ptrCast(@alignCast(mat.tb.contents())))[0 .. try mat.m.storageBytes() / 2];
    const w = try a.alloc(i16, s.k * s.n);
    defer a.free(w);
    xr.check.integers(mat.m.width, words, s.k, s.n, wf, w);
    const x = try a.alloc(u16, R * s.k);
    defer a.free(x);
    const full = try a.alloc(u32, @as(usize, R) * s.n);
    defer a.free(full);
    for (0..4) |family| {
        fill(x, s.k, family, 0x900 + si * 8 + family);
        @memcpy(full, try r.sums(mat.m, x, R, .units));
        var t: Tally = .{};
        for (0..R) |row| {
            const xs = x[row * s.k ..][0..s.k];
            var top: u16 = 0;
            for (xs) |h| top = @max(top, h & 0x7fff);
            // a half from 128 sends the row to the kernel's wide arm; from 127.5 the 256-row launch flags it
            t.arm += @intFromBool(top >= 0x5800);
            t.band += @intFromBool(top >= 0x57f8 and top < 0x5800);
            const got = try r.sums(mat.m, xs, 1, .row);
            for (got, full[row * s.n ..][0..s.n]) |g, f| t.differ += @intFromBool(g != f);
            t.compared += s.n;
            if (s.ref_rows < R and row >= 16 and row % 37 != 0 and row != R - 1) continue;
            for (got, 0..) |g, col| {
                const want = xr.check.rounded(xs, w, s.n, col);
                t.wrong += @intFromBool(want != g);
                t.huge += @intFromBool((want & 0x7fffffff) >= 0x4c800000 and (want & 0x7fffffff) < 0x7f800000);
            }
            t.checked += s.n;
        }
        if (say) std.debug.print("dsv41 exl3 round one row {d}x{d} family {d}: {d} sums against the host, {d} wrong; {d} against the 256-row launch, {d} differ; {d} rows in the wide arm, {d} in the 127.5 band\n", .{ s.k, s.n, family, t.checked, t.wrong, t.compared, t.differ, t.arm, t.band });
        all.add(t);
    }
    return all;
}

test "dsv41 exl3 round device: the one-row kernel gives rn of the big-integer sum and the 256-row launch's rows" {
    var r = try Rig.init();
    defer r.deinit();
    var all: Tally = .{};
    const before = row_count;
    for (shapes, 0..) |s, si| {
        if (s.halves != 12) continue;
        const t = try runRow(&r, s, si, true);
        all.add(t);
    }
    const launched = row_count - before;
    const bad = all.wrong + all.differ;
    std.debug.print("{s} dsv41 exl3 round one row: {d} launches, {d} sums against the host, {d} against the 256-row launch, {d} wrong; {d} rows in the wide arm, {d} in the 127.5 band, {d} sums past 2^26\n", .{ if (bad == 0) "PASS" else "FAIL", launched, all.checked, all.compared, bad, all.arm, all.band, all.huge });
    try testing.expect(launched > 0 and all.checked > 0 and all.arm > 0 and all.band > 0 and all.huge > 0);
    try testing.expectEqual(@as(u64, 0), bad);
    // a 16-halves matrix and two rows are not the kernel's
    const head = try Mat.init(r.device, 256, 128, 16, 1, true);
    defer head.deinit();
    try testing.expect(!xr.rowTakes(head.m, 1));
    // a raw row reads the scales: a view too short for them, as f16 or as packed signs, or off 2 bytes is refused
    const six = try Mat.init(r.device, 256, 128, 12, 2, true);
    defer six.deinit();
    const v = try xr.Slices.of(256, 128, 1);
    const pass = Pass.begin(r.queue);
    const l = &r.p.round.?;
    var m = six.m;
    const item: lane.Wave = .{ .m = m, .in = .{ .buf = six.su }, .out = .{ .buf = r.scratch } };
    var short = item;
    // a matrix the kernel is not written for is refused, not summed
    try testing.expectError(error.InvalidExl3View, l.row(pass.e, .{ .m = head.m, .in = item.in, .out = item.out }, .{ .buf = r.scratch }, v, false));
    short.m.suh.offset = 2;
    try testing.expectError(error.InvalidExl3View, l.row(pass.e, short, .{ .buf = r.scratch }, v, false));
    short.m.suh.offset = 1;
    try testing.expectError(error.InvalidExl3View, l.row(pass.e, short, .{ .buf = r.scratch }, v, false));
    m.suh_format = .packed_signs;
    short = .{ .m = m, .in = item.in, .out = item.out };
    short.m.suh.offset = 256 * 2 - 30;
    try testing.expectError(error.InvalidExl3View, l.row(pass.e, short, .{ .buf = r.scratch }, v, false));
    short.m.suh.offset = 256 * 2 - 32;
    try l.row(pass.e, short, .{ .buf = r.scratch }, v, false);
    try l.row(pass.e, item, .{ .buf = r.scratch, .off = 1 << 20 }, v, false);
    try pass.finish();
}

test "dsv41 exl3 round device: one-row controls - a dropped product, a late flag, a short shift, a dropped wide limb, Inf - Inf" {
    var r = try Rig.init();
    defer r.deinit();
    const controls = [_][2][]const u8{
        .{ "TF_DSV41_X3R_MAC(s1, x3, 7);", "" },
        .{ "& 31u) >= 22u); }", "& 31u) >= 23u); }" },
        .{ "(min(e, 21u) - 1u)) : m;\n  return", "(min(e, 20u) - 1u)) : m;\n  return" },
        .{ "sl[c] += (X & 0xFFFFFl) * n;", "" },
        .{ "if ((f & 1u) || (f & 6u) == 6u) y", "if (f & 1u) y" },
    };
    for (controls, 0..) |c, i| {
        try plant(&r, c[0], c[1]);
        const t = try runRow(&r, shapes[1], 1, false);
        std.debug.print("PASS dsv41 exl3 round one-row control {d}: {d} of {d} sums wrong, as planted\n", .{ i, t.wrong, t.checked });
        try testing.expect(t.wrong > 0);
    }
}

/// The lane's kernels from edited text.
fn plant(r: *Rig, from: []const u8, to: []const u8) !void {
    const a = testing.allocator;
    const units = try std.mem.replaceOwned(u8, a, xr.units_text, from, to);
    defer a.free(units);
    const wide = try std.mem.replaceOwned(u8, a, xr.wide_text, from, to);
    defer a.free(wide);
    if (std.mem.count(u8, xr.units_text, from) + std.mem.count(u8, xr.wide_text, from) != 1) return error.ControlNotPlanted;
    const pipes = try xr.Pipes.loadSource(r.device, units, wide);
    r.p.round.?.pipes.deinit();
    r.p.round.?.pipes = pipes;
}

test "dsv41 exl3 round device: controls - a truncating round, a dropped digit, a dropped wide limb and Inf - Inf as +Inf" {
    var r = try Rig.init();
    defer r.deinit();
    const controls = [_][2][]const u8{
        .{ "if (rem > hb || (rem == hb && (keep & 1ul))) ++keep;\n  const float r = float(uint(keep)) * tf_dsv41_x3x_pow2", "const float r = float(uint(keep)) * tf_dsv41_x3x_pow2" },
        .{ "for (uint d = 0; d < 4u; ++d) t += val(4u * B + d, e) << (8u * d);\n      } else {\n        const long u = val(4u * NF, e) + (val(4u * NF + 1u, e) << 16);\n        lay", "for (uint d = 1; d < 4u; ++d) t += val(4u * B + d, e) << (8u * d);\n      } else {\n        const long u = val(4u * NF, e) + (val(4u * NF + 1u, e) << 16);\n        lay" },
        .{ "sl += (X & 0xFFFFFl) * n;", "" },
        .{ "if ((f & 1u) || (f & 6u) == 6u) y", "if (f & 1u) y" },
    };
    for (controls, 0..) |c, i| {
        try plant(&r, c[0], c[1]);
        const t = try run(&r, shapes[1], 1, true, false);
        std.debug.print("PASS dsv41 exl3 round control {d}: {d} of {d} sums wrong, as planted\n", .{ i, t.wrong, t.checked });
        try testing.expect(t.wrong > 0);
    }
}

test "dsv41 exl3 round device: every row count from 1 to 256 gives the rows of the 256-row launch" {
    const a = testing.allocator;
    var r = try Rig.init();
    defer r.deinit();
    var differ: u64 = 0;
    var compared: u64 = 0;
    for ([_]usize{ 1, 3, 10 }) |si| {
        const s = shapes[si];
        const mat = try Mat.init(r.device, s.k, s.n, s.halves, 0x726e + si, s.random);
        defer mat.deinit();
        _ = try r.p.round.?.repack(a, r.device, &.{mat.m});
        defer r.p.round.?.copies.clear();
        const x = try a.alloc(u16, R * s.k);
        defer a.free(x);
        const full = try a.alloc(u32, @as(usize, R) * s.n);
        defer a.free(full);
        for ([_]usize{ 0, 2 }) |family| {
            fill(x, s.k, family, 0x900 + si * 8 + family);
            @memcpy(full, try r.sums(mat.m, x, R, .units));
            for (1..R) |rows| {
                for (try r.sums(mat.m, x, @intCast(rows), .units), full[0 .. rows * s.n]) |g, f| differ += @intFromBool(g != f);
                compared += rows * s.n;
            }
        }
    }
    std.debug.print("{s} dsv41 exl3 round sweep: launches of 1 to 255 rows, {d} sums against the 256-row launch's, {d} differ\n", .{ if (differ == 0) "PASS" else "FAIL", compared, differ });
    try testing.expectEqual(@as(u64, 0), differ);
}

// run the reference kernels before reading the dispatch counters
fn reference(r: *Rig, e: mtl.ComputeEncoder, it: lane.Wave, rows: u32, tensor: bool) !void {
    if (tensor) {
        const rs: ex.Rows = .{ .count = rows, .x_stride = it.m.k, .y_stride = it.m.n, .output = if (it.f32_out) .f32 else .bf16 };
        try testing.expect(try lane.x3_to.encodeDense(&r.p.tensorops.?, e, it.m, lane.view(it.in), lane.view(it.out), rs));
    } else {
        const l = &r.p.round.?;
        try l.wave(&r.p.proj, e, &.{it}, &.{l.find(it.m).?}, rows, .{ .buf = r.scratch }, true);
    }
}

const Call = enum { proj, proj_wave, batch, gate_up };

fn checkHandoff(r: *Rig, call: Call, rows: u32, items: []const lane.Wave, want: mtl.Buffer) !void {
    const first = items[0];
    const m = first.m;
    const sc: Ref = .{ .buf = r.scratch };
    var expected: u64 = 0;
    var tensor: [4]bool = undefined;
    var ref: [4]lane.Wave = undefined;
    for (items, 0..) |it, i| {
        ref[i] = it;
        ref[i].out.buf = want;
        const bytes = rows * it.m.n * @as(usize, if (it.f32_out) 4 else 2);
        @memset(it.out.buf.contents()[it.out.off..][0..bytes], 0xa5);
        @memset(want.contents()[it.out.off..][0..bytes], 0x5a);
        tensor[i] = r.p.tensorops != null and rows > 16 and it.m.width.halves == 12;
        expected += @intFromBool(tensor[i]);
    }
    try testing.expectEqual(expected == 0, xr.takesRows(&r.p, items, rows));
    const base = Pass.begin(r.queue);
    if (call == .gate_up and expected == 0) {
        const l = &r.p.round.?;
        const up = items[1].m;
        try l.gateUp(&r.p.proj, &r.p.gate_up, base.e, m, up, l.find(m).?, l.find(up).?, first.in, ref[0].out, ref[1].out, rows, 10, sc);
    } else {
        for (ref[0..items.len], 0..) |it, i| try reference(r, base.e, it, rows, tensor[i]);
        if (call == .gate_up) {
            const y = lane.view(ref[0].out);
            const yq = lane.view(ref[1].out);
            lane.x3_to_moe.encodeSwigluActq(&r.p.tensorops_moe.?, base.e, y, yq, y, yq, rows, @intCast(m.n), 10);
        }
    }
    try base.finish();

    // give the head 16 rows of scratch so larger batches must reuse it
    var scratch = sc;
    if (m.n == 129280) scratch.off = r.scratch.length() - try xr.span(m.k, m.n, lane.head_max_rows);
    const last = if (m.n == 129280) (rows - 1) % lane.head_max_rows + 1 else rows;
    // the last ROUND item of a mixed wave writes the shared slice
    var grid_n = m.n;
    if (expected > 0) for (items, 0..) |it, i| {
        if (!tensor[i]) grid_n = it.m.n;
    };
    const grid = scratch.off + (try xr.Slices.of(m.k, grid_n, last)).count;
    @memset(r.scratch.contents()[grid..][0..12], 0xff);
    const before = lane.x3_to.stats();
    const pass = Pass.begin(r.queue);
    switch (call) {
        .proj => try lane.proj(&r.p, pass.e, m, first.in, first.out, rows, first.f32_out, scratch),
        .proj_wave => try lane.projWave(&r.p, pass.e, m, first.in, first.out, rows, first.f32_out, scratch),
        .batch => try lane.projWaveBatch(&r.p, pass.e, items, rows, scratch, false),
        .gate_up => try lane.gateUp(&r.p, pass.e, m, items[1].m, first.in, first.out, items[1].out, rows, 10, scratch),
    }
    try pass.finish();
    const after = lane.x3_to.stats();
    try testing.expectEqual(before.tensorops + expected, after.tensorops);
    try testing.expectEqual(before.fallback, after.fallback);
    if (expected < items.len) {
        // only ROUND writes this indirect grid
        try testing.expectEqual(grid_n, std.mem.readInt(u32, r.scratch.contents()[grid..][0..4], .little));
    }
    for (items) |it| {
        const bytes = rows * it.m.n * @as(usize, if (it.f32_out) 4 else 2);
        const g = it.out.buf.contents()[it.out.off..][0..bytes];
        const w = want.contents()[it.out.off..][0..bytes];
        if (std.mem.indexOfDiff(u8, w, g)) |i| {
            std.debug.print("{t} R{d} H{d}: byte {d} differs from the reference\n", .{ call, rows, it.m.width.halves, i });
            return error.ProjectionMismatch;
        }
    }
}

test "dsv41 exl3 round device: TensorOps handoff by matrix for projections, mixed waves, gate/up and the fp32 head" {
    const k = 5120;
    const n = 1280;
    const vocab = 129280;
    for ([_]lane.Mode{ .turbo, .twosum, .off }) |mode| {
        var r = try Rig.initMode(mode);
        defer r.deinit();
        try testing.expectEqual(mode != .off, r.p.tensorops != null);
        try testing.expectEqual(mode != .off, r.p.tensorops_moe != null);
        const a = try Mat.init(r.device, k, n, 12, 0x70b5, true);
        defer a.deinit();
        const b = try Mat.init(r.device, k, n, 12, 0x70b6, true);
        defer b.deinit();
        const c = try Mat.init(r.device, k, n, 16, 0x70b7, true);
        defer c.deinit();
        const h = try Mat.init(r.device, k, vocab, 16, 0x70b8, true);
        defer h.deinit();
        try testing.expectEqual(@as(usize, 4), try r.p.round.?.repack(testing.allocator, r.device, &.{ a.m, b.m, c.m, h.m }));
        const x = try r.device.buffer(32 * k * 2, mtl.ResourceOptions.shared);
        defer x.deinit();
        var prng = std.Random.DefaultPrng.init(0x70b9);
        for (x.slice(u16, 32 * k)) |*v| v.* = pkg.weights.bf16Round(prng.random().float(f32) * 2 - 1);
        const got = try r.device.buffer(32 * (3 * n + vocab) * 4, mtl.ResourceOptions.shared);
        defer got.deinit();
        const want = try r.device.buffer(got.length(), mtl.ResourceOptions.shared);
        defer want.deinit();
        const in: Ref = .{ .buf = x };
        const gate: lane.Wave = .{ .m = a.m, .in = in, .out = .{ .buf = got } };
        var fp32 = gate;
        fp32.f32_out = true;
        const up: lane.Wave = .{ .m = b.m, .in = in, .out = .{ .buf = got, .off = 32 * n * 4 } };
        const wide: lane.Wave = .{ .m = c.m, .in = in, .out = .{ .buf = got, .off = 64 * n * 4 } };
        const head: lane.Wave = .{ .m = h.m, .in = in, .out = .{ .buf = got, .off = 96 * n * 4 }, .f32_out = true };
        // compare the same input row through the real plain and verify dispatches
        const before = lane.x3_to.stats();
        const plain = Pass.begin(r.queue);
        try lane.proj(&r.p, plain.e, a.m, in, .{ .buf = want }, 1, true, .{ .buf = r.scratch });
        try plain.finish();
        for (2..17) |rows| {
            @memset(got.contents()[0 .. n * 4], 0xa5);
            const verify = Pass.begin(r.queue);
            try lane.proj(&r.p, verify.e, a.m, in, .{ .buf = got }, @intCast(rows), true, .{ .buf = r.scratch });
            try verify.finish();
            try testing.expectEqualSlices(u32, want.slice(u32, n), got.slice(u32, n));
        }
        try testing.expectEqual(before.tensorops, lane.x3_to.stats().tensorops);

        for ([_]u32{ 15, 16, 17, 32 }) |rows| {
            for ([_]Call{ .proj, .proj_wave }) |call| {
                try checkHandoff(&r, call, rows, &.{gate}, want);
                try checkHandoff(&r, call, rows, &.{fp32}, want);
                try checkHandoff(&r, call, rows, &.{head}, want);
            }
            for ([_]Call{ .batch, .gate_up }) |call| {
                try checkHandoff(&r, call, rows, &.{ gate, up }, want);
                try checkHandoff(&r, call, rows, &.{ gate, wide }, want);
                try checkHandoff(&r, call, rows, &.{ wide, up }, want);
            }
            try checkHandoff(&r, .batch, rows, &.{ gate, head, wide, up }, want);
        }
    }
}
