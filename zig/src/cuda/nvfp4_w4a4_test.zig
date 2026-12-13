//! Host contract tests for W4A4 NVFP4 expert tiles: quantizer, fragments, arithmetic, and launch ABI.
const std = @import("std");
const t = std.testing;
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const memory = @import("memory.zig");
const experts = @import("experts.zig");
const w4a4 = @import("nvfp4_w4a4.zig");
const ref = w4a4.reference;

fn rng(seed: u64) std.Random.DefaultPrng {
    return std.Random.DefaultPrng.init(seed);
}

fn gauss(r: *std.Random.DefaultPrng) f32 {
    return r.random().floatNorm(f32);
}

test "w4a4: e4m3 scales encode back to their codes and saturate at 448" {
    for (0..0x7F) |c| try t.expectEqual(@as(u8, @intCast(c)), ref.e4m3Encode(ref.e4m3(@intCast(c))));
    try t.expectEqual(@as(u8, 0x7E), ref.e4m3Encode(1.0e6));
    try t.expectEqual(@as(f32, 448.0), ref.e4m3(0x7E));
    try t.expectEqual(@as(u8, 0), ref.e4m3Encode(0.0));
    // a tie between 0.5 (0x30) and 0.5625 (0x31) at 0.53125 goes to the even code
    try t.expectEqual(@as(u8, 0x30), ref.e4m3Encode(0.53125));
}

test "w4a4: e2m1 codes take nvfp4q's thresholds and ties" {
    const cases = [_]struct { v: f32, c: u32 }{
        .{ .v = 0.25, .c = 0 }, .{ .v = 0.26, .c = 1 },  .{ .v = 0.75, .c = 2 },  .{ .v = 1.25, .c = 2 },
        .{ .v = 1.26, .c = 3 }, .{ .v = 1.75, .c = 4 },  .{ .v = 2.5, .c = 4 },   .{ .v = 2.51, .c = 5 },
        .{ .v = 3.5, .c = 6 },  .{ .v = 5.0, .c = 6 },   .{ .v = 5.01, .c = 7 },  .{ .v = 100.0, .c = 7 },
        .{ .v = -0.1, .c = 0 }, .{ .v = -1.0, .c = 10 }, .{ .v = -6.0, .c = 15 },
    };
    for (cases) |c| try t.expectEqual(c.c, ref.e2m1(c.v));
}

test "w4a4: scale quads lose sign bits and the NaN byte" {
    try t.expectEqual(@as(u32, 0x7E7E7E7E), ref.cleanScales(0xFF7F7EFF));
    try t.expectEqual(@as(u32, 0x00007E30), ref.cleanScales(0x8000FF30));
    try t.expectEqual(@as(u32, 0x01020304), ref.cleanScales(0x81828384));
    try t.expectEqual(@as(u32, 0x7E7E7E7E), ref.cleanScales(0x7F7F7F7F));
}

test "w4a4: byte_perm picks bytes of the pair as the kernel's selectors do" {
    try t.expectEqual(@as(u32, 0x66442200), ref.bytePerm(0x33221100, 0x77665544, 0x6420));
    try t.expectEqual(@as(u32, 0x33117755), ref.bytePerm(0x33221100, 0x77665544, 0x3175));
}

test "w4a4: a quantized row keeps its inputs near and each scale block whole" {
    var r = rng(1);
    var x: [128]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = gauss(&r) * (if (i / 16 == 3) @as(f32, 0.001) else 1.0);
    var codes: [128]u32 = undefined;
    var scales: [8]u8 = undefined;
    const inv = ref.quantPlain(&x, &codes, &scales);
    var amax: f32 = 0;
    for (x) |v| amax = @max(amax, @abs(v));
    // the largest block's scale is e4m3(448): g * amax / 6 = 448
    try t.expectEqual(@as(u8, 0x7E), std.mem.max(u8, &scales));
    try t.expectApproxEqRel(amax / 2688.0, inv, 1e-6);
    var err: f64 = 0;
    var norm: f64 = 0;
    for (x, codes, 0..) |v, c, i| {
        const dq = ref.e2m1Value(c) * ref.e4m3(scales[i / 16]) * inv;
        err += (dq - v) * (dq - v);
        norm += v * v;
    }
    try t.expect(@sqrt(err / norm) < 0.12);
}

const Case = struct {
    k: usize,
    rows: usize,
    seed: u64,
};

/// One 16-row tile x one column block: the lane-level kernel against exact NVFP4 sums and against bf16 inputs.
fn checkTile(c: Case) !void {
    const gpa = t.allocator;
    var r = rng(c.seed);
    const n = 32;
    const k = c.k;
    const x = try gpa.alloc(f32, c.rows * k);
    defer gpa.free(x);
    for (x, 0..) |*v, i| v.* = ref.bf16(gauss(&r) * (if ((i / 16) % 5 == 0) @as(f32, 3.0) else 0.7));
    const codes = try gpa.alloc(u8, n * k / 2);
    defer gpa.free(codes);
    r.random().bytes(codes);
    const wscales = try gpa.alloc(u8, n * k / 16);
    defer gpa.free(wscales);
    for (wscales) |*s| s.* = 0x30 + r.random().uintLessThan(u8, 0x14);
    const packed_w = try gpa.alloc(u32, n / 32 * (k / 32) * experts.Nvfp4Experts.words);
    defer gpa.free(packed_w);
    experts.Nvfp4Experts.packOne(packed_w, codes, wscales, n, k);

    const xc = try gpa.alloc(u8, c.rows * k / 2);
    defer gpa.free(xc);
    const xs = try gpa.alloc(u8, c.rows * k / 16);
    defer gpa.free(xs);
    const inv = try gpa.alloc(f32, c.rows);
    defer gpa.free(inv);
    const plain = try gpa.alloc(u32, c.rows * k);
    defer gpa.free(plain);
    const scratch = try gpa.alloc(u32, k);
    defer gpa.free(scratch);
    var tmp_scales: [1024]u8 = undefined;
    for (0..c.rows) |row| {
        const xr = x[row * k ..][0..k];
        inv[row] = ref.quantRow(xr, xc[row * k / 2 ..][0 .. k / 2], xs[row * k / 16 ..][0 .. k / 16], scratch);
        const again = ref.quantPlain(xr, plain[row * k ..][0..k], tmp_scales[0 .. k / 16]);
        try t.expectEqual(inv[row], again);
        try t.expectEqualSlices(u8, xs[row * k / 16 ..][0 .. k / 16], tmp_scales[0 .. k / 16]);
    }
    var out: [16][32]f32 = undefined;
    ref.tileDot(&out, xc, xs, c.rows, k, packed_w);

    var exact_err: f64 = 0;
    var exact_norm: f64 = 0;
    var dot_xy: f64 = 0;
    var bf_err: f64 = 0;
    var bf_norm: f64 = 0;
    var bf_ref_norm: f64 = 0;
    const gs: f32 = 0.37;
    for (0..c.rows) |row| for (0..n) |col| {
        var exact: f64 = 0; // the NVFP4 rows' own values times the weights
        var plain_bf: f64 = 0; // the bf16 rows times the same weights
        for (0..k) |kk| {
            const byte = codes[col * (k / 2) + kk / 2];
            const nib: u32 = if (kk & 1 == 0) byte & 0xF else byte >> 4;
            const wv: f64 = ref.e2m1Value(nib) * ref.e4m3(wscales[col * (k / 16) + kk / 16]);
            const xq: f64 = ref.e2m1Value(plain[row * k + kk]) * ref.e4m3(xs[row * (k / 16) + kk / 16]) * inv[row];
            exact += xq * wv;
            plain_bf += @as(f64, x[row * k + kk]) * wv;
        }
        const got: f64 = out[row][col] * inv[row] * gs;
        exact *= gs;
        plain_bf *= gs;
        exact_err += (got - exact) * (got - exact);
        exact_norm += exact * exact;
        bf_err += (got - plain_bf) * (got - plain_bf);
        bf_norm += got * got;
        bf_ref_norm += plain_bf * plain_bf;
        dot_xy += got * plain_bf;
    };
    // the kernel's sums are the NVFP4 definition's, up to fp32 order
    try t.expect(@sqrt(exact_err / exact_norm) < 1e-5);
    // Against bf16 inputs, error is solely 4-bit input quantization (~10% rel L2, cosine ~0.994).
    const cosine = dot_xy / (@sqrt(bf_norm) * @sqrt(bf_ref_norm));
    try t.expect(cosine > 0.99);
    try t.expect(@sqrt(bf_err / bf_ref_norm) < 0.15);
}

test "w4a4: the lane-level tile is the NVFP4 dot product of the packed weights" {
    try checkTile(.{ .k = 64, .rows = 16, .seed = 11 });
    try checkTile(.{ .k = 256, .rows = 16, .seed = 12 });
    try checkTile(.{ .k = 512, .rows = 16, .seed = 13 });
}

test "w4a4: rows past the item are zero and change nothing" {
    try checkTile(.{ .k = 128, .rows = 5, .seed = 21 });
    try checkTile(.{ .k = 128, .rows = 9, .seed = 22 });
}

test "w4a4: a block's B registers hold one scale block, as the scale byte of the same step says" {
    // weights equal 1.0 (code 2) in block (g, h) = (0, 0) only, the rest 0: only scale byte 0 may matter
    const k = 64;
    var codes: [32 * k / 2]u8 = undefined;
    @memset(&codes, 0);
    for (0..32) |row| for (0..16) |kk| {
        const idx = row * (k / 2) + kk / 2;
        codes[idx] |= if (kk & 1 == 0) 2 else 2 << 4;
    };
    var scales: [32 * k / 16]u8 = undefined;
    for (&scales, 0..) |*s, i| s.* = if (i % 4 == 0) 0x38 else 0x20; // block 0 scale 1.0, others tiny but not zero
    var packed_w: [2 * experts.Nvfp4Experts.words]u32 = undefined;
    experts.Nvfp4Experts.packOne(&packed_w, &codes, &scales, 32, k);
    const f = ref.bFragments(.{ packed_w[0..144], packed_w[144..288] });
    for (0..32) |lane| for (0..4) |j| {
        const sb = f.sb[lane][j];
        try t.expectEqual(@as(u32, 0x38), sb & 0xFF); // (g0, h0)
        try t.expectEqual(@as(u32, 0x20), (sb >> 8) & 0xFF);
        // Lanes with h = 0 (t < 2) hold block (0, 0) nibbles of 2 (1.0); lanes with h = 1 hold zero.
        const t_lane = lane & 3;
        const want: u32 = if (t_lane < 2) 0x22222222 else 0;
        try t.expectEqual(want, f.b[lane][j][0]);
        try t.expectEqual(@as(u32, 0), f.b[lane][j][1]);
    };
}

const Mock = struct {
    var calls: usize = 0;
    var cfg: [2][7]u32 = undefined;
    var values: [2][15]u64 = undefined;
    var quant: [7]u64 = undefined;
    fn read(comptime T: type, args: ?[*]?*anyopaque, i: usize) T {
        return @as(*const T, @ptrCast(@alignCast(args.?[i].?))).*;
    }
    fn launch(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, stream: abi.Stream, args: ?[*]?*anyopaque, extra: ?[*]?*anyopaque) callconv(.c) abi.Result {
        std.debug.assert(stream == null and extra == null);
        const id = @intFromPtr(f.?);
        if (id == 1) {
            cfg[0] = .{ gx, gy, gz, bx, by, bz, shared };
            for (0..7) |i| quant[i] = if (i == 0 or i >= 4) read(u64, args, i) else @intCast(read(i32, args, i));
        } else {
            const slot: usize = id - 2;
            cfg[1] = .{ gx, gy, gz, bx, by, bz, shared };
            for (0..15) |i| values[slot][i] = switch (i) {
                0, 1, 2, 4, 5, 8, 9, 10, 11 => read(u64, args, i),
                13 => @as(u32, @bitCast(read(f32, args, i))),
                else => @intCast(@as(u32, @bitCast(read(i32, args, i)))),
            };
        }
        calls += 1;
        return 0;
    }
};

test "w4a4: actual launches quantize the rows then pass the plan and scales through" {
    var d: Driver = undefined;
    d.api.cuLaunchKernel = Mock.launch;
    var w: w4a4.W4a4 = .{
        .mod = undefined,
        .quant = .{ .d = &d, .handle = @ptrFromInt(1) },
        .fns = .{ .{ .d = &d, .handle = @ptrFromInt(2) }, .{ .d = &d, .handle = @ptrFromInt(3) } },
        .codes = .{ .d = &d, .ptr = 0x1000, .len = 1 << 30 },
        .scales = .{ .d = &d, .ptr = 0x2000, .len = 1 << 30 },
        .inv_g = .{ .d = &d, .ptr = 0x3000, .len = 1 << 30 },
    };
    const layer: experts.Layer = .{ .format = .nvfp4, .up = 20, .down = 30, .up_scale = 40, .down_scale = 50, .width = 512, .dims = 2048, .experts = 256, .limit = 7 };
    const plan: @import("grouped.zig").Plan = .{ .items = 60, .counts = 70, .members = 80, .rank = 90, .hist = 100 };
    const s: @import("stream.zig").Stream = .{ .d = &d, .handle = null };
    Mock.calls = 0;
    try w.run(s, .up, .{ .x = 10, .stride = 2048, .slots = 9 }, layer, plan, 110, 5, -1, 1000);
    try t.expectEqual(@as(usize, 2), Mock.calls);
    try t.expectEqual([7]u32{ 125, 1, 1, 256, 1, 1, 0 }, Mock.cfg[0]);
    try t.expectEqual([7]u64{ 10, 2048, 1000, 2048, 0x1000, 0x2000, 0x3000 }, Mock.quant);
    // 5 items x ceil(16 column blocks / 2) CTAs of 256 threads, no dynamic shared
    try t.expectEqual([7]u32{ 40, 1, 1, 256, 1, 1, 0 }, Mock.cfg[1]);
    try t.expectEqual([15]u64{ 0x1000, 0x2000, 0x3000, 9, 20, 40, 64, 16, 60, 70, 80, 110, 512, @as(u32, @bitCast(@as(f32, 7))), 0xffffffff }, Mock.values[0]);
    try w.run(s, .down_f32, .{ .x = 120, .stride = 512 }, layer, plan, 130, 3, 5, 9000);
    try t.expectEqual([7]u32{ 1125, 1, 1, 256, 1, 1, 0 }, Mock.cfg[0]);
    try t.expectEqual([7]u32{ 96, 1, 1, 256, 1, 1, 0 }, Mock.cfg[1]);
    try t.expectEqual([15]u64{ 0x1000, 0x2000, 0x3000, 0, 30, 50, 16, 64, 60, 70, 80, 130, 2048, 0, 5 }, Mock.values[1]);
    const calls = Mock.calls;
    try w.run(s, .up, .{ .x = 10, .stride = 2048 }, layer, plan, 110, 0, -1, 100);
    try t.expectEqual(calls, Mock.calls);
    var bad = layer;
    bad.dims = 2000;
    try t.expectError(error.BadExpertShape, w.run(s, .up, .{ .x = 10, .stride = 2048 }, bad, plan, 110, 1, -1, 100));
    try t.expectError(error.EpilogueNotBuilt, w.run(s, .down_bf16, .{ .x = 10, .stride = 512 }, layer, plan, 110, 1, -1, 100));
    bad = layer;
    bad.relu2 = true;
    try t.expectError(error.EpilogueNotBuilt, w.run(s, .up, .{ .x = 10, .stride = 2048 }, bad, plan, 110, 1, -1, 100));
    try t.expectEqual(calls, Mock.calls);
}

test "w4a4: a call takes the tiles only on Blackwell with enough rows on built shapes" {
    var w: w4a4.W4a4 = undefined;
    const layer: experts.Layer = .{ .format = .nvfp4, .up = 20, .down = 30, .width = 512, .dims = 2048, .experts = 256 };
    try t.expect(w.takes(120, .up, layer, 32));
    try t.expect(w.takes(121, .down_f32, layer, 4096));
    try t.expect(!w.takes(120, .up, layer, 31));
    try t.expect(!w.takes(89, .up, layer, 4096));
    try t.expect(!w.takes(120, .down_bf16, layer, 4096));
    var odd = layer;
    odd.width = 448; // down's inputs are whole 64-input steps: 7 of them
    try t.expect(w.takes(120, .down_f32, odd, 64));
    odd.width = 480; // 7.5 steps: not built
    try t.expect(!w.takes(120, .down_f32, odd, 64));
    odd.width = 500; // not whole column blocks of 32
    try t.expect(!w.takes(120, .up, odd, 64));
    odd = layer;
    odd.relu2 = true;
    try t.expect(!w.takes(120, .up, odd, 64));
}
