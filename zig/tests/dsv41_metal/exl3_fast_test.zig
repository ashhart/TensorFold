//! End-to-end DeepSeek-V4.1 EXL3 fast MoE + fused epilogues + gate_fast parity against the exact TwoSum layer.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const testing = std.testing;
const x3 = pkg.exl3_lane.x3;
const x3_fd = pkg.exl3_lane.x3_fd;
const fmt = x3.format;
const shared = mtl.ResourceOptions.shared;

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn maxRelBf16(got: []const u16, want: []const u16) f32 {
    var mag: f32 = 1.0;
    for (want) |u| mag = @max(mag, @abs(bf16ToF32(u)));
    var worst: f32 = 0.0;
    for (got, want) |gu, wu| worst = @max(worst, @abs(bf16ToF32(gu) - bf16ToF32(wu)) / mag);
    return worst;
}

fn maxRelF32(got: []const f32, want: []const f32) f32 {
    var mag: f32 = 1.0;
    for (want) |w| mag = @max(mag, @abs(w));
    var worst: f32 = 0.0;
    for (got, want) |g, w| worst = @max(worst, @abs(g - w) / mag);
    return worst;
}

test "dsv41 metal exl3 fast: full layer (gate_fast + moe16/moe128 + fused epilogues) matches exact TwoSum layer" {
    const a = testing.allocator;
    var c = fixture.config();
    c.format = .exl3;
    const r = try fixture.Rig.initWith(a, testing.io, c, 2048, 53);
    defer r.deinit();

    var p_w8 = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .exl3_moe128 = false });
    defer p_w8.deinit();
    var p_128 = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .exl3_moe128 = true });
    defer p_128.deinit();
    var p_fd = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .exl3_moe128 = false, .fast_decode = true });
    defer p_fd.deinit();
    try testing.expect(!p_w8.x3.?.fast.?.prefer_moe128);
    try testing.expect(p_128.x3.?.fast.?.prefer_moe128);
    try testing.expect(p_fd.x3.?.fast_decode != null);

    const p0: u32 = 1101;
    const w = &r.layers[1];
    const H = r.c.hidden;
    const E = r.c.experts;

    for ([_]u32{ 1, 5, 16 }) |rows| {
        fixture.fillInput(r, rows, 31 + rows);
        const x_in = try a.dupe(u16, r.io[0].slice(u16, rows * 4 * H));
        defer a.free(x_in);
        const pre_in = try a.dupe(f32, r.io[2].slice(f32, rows * 4));
        defer a.free(pre_in);
        try r.s.writeRows(&r.c, p0, rows);

        // 1. Exact TwoSum reference layer
        {
            fixture.fillPast(&r.c, &r.slot, p0, 7);
            const ctx = r.ctx(&r.slot, p0, rows);
            const pass = fixture.Pass.begin(r.queue);
            try pkg.layer.encode(&ctx, pass.e, w, .{ .x = r.streams()[0], .pre = r.pres()[0], .x_out = r.streams()[1], .pre_out = r.pres()[1] });
            try pass.finish();
        }
        const ref_out = try a.dupe(u16, r.io[1].slice(u16, rows * 4 * H));
        defer a.free(ref_out);
        const ref_logits = try a.dupe(f32, @as([*]const f32, @ptrCast(@alignCast(r.s.buf.contents() + r.s.logits.off)))[0 .. rows * E]);
        defer a.free(ref_logits);

        // 2. Fast path with BOTH 16-col W=8 and 128-col moe128
        for ([_]struct { name: []const u8, p: *const pkg.pipelines.Pipelines }{
            .{ .name = "16-col W=8", .p = &p_w8 },
            .{ .name = "128-col moe128", .p = &p_128 },
            .{ .name = "fast decode", .p = &p_fd },
        }) |mode| {
            fixture.fillPast(&r.c, &r.slot, p0, 7);
            @memcpy(r.io[0].slice(u16, rows * 4 * H), x_in);
            @memcpy(r.io[2].slice(f32, rows * 4), pre_in);
            var ctx = r.ctx(&r.slot, p0, rows);
            ctx.p = mode.p;
            const pass = fixture.Pass.begin(r.queue);
            try pkg.layer.encode(&ctx, pass.e, w, .{ .x = r.streams()[0], .pre = r.pres()[0], .x_out = r.streams()[1], .pre_out = r.pres()[1] });
            try pass.finish();

            const got_out = r.io[1].slice(u16, rows * 4 * H);
            const got_logits = @as([*]const f32, @ptrCast(@alignCast(r.s.buf.contents() + r.s.logits.off)))[0 .. rows * E];
            const err_logits = maxRelF32(got_logits, ref_logits);
            const err_out = maxRelBf16(got_out, ref_out);
            std.debug.print("PASS dsv41 metal exl3 fast layer (rows={d}, {s}): gate_fast rel={e:.2}, stream rel={e:.2}\n", .{ rows, mode.name, err_logits, err_out });
            try testing.expect(err_logits < 1e-4);
            try testing.expect(err_out < 2e-2);
        }
    }
}

fn f16ToF32(u: u16) f32 {
    return @floatCast(@as(f16, @bitCast(u)));
}

/// A synthetic mul1 matrix and its host images: random trellis, f16 input/output scales.
const FdMatrix = struct {
    m: x3.Matrix,
    trellis: mtl.Buffer,
    suh: mtl.Buffer,
    svh: mtl.Buffer,
    words: []i16,
    su: []u16,
    sv: []u16,

    fn init(a: std.mem.Allocator, device: mtl.Device, k: usize, n: usize, halves: u16, seed: u64) !FdMatrix {
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const width = fmt.Width{ .halves = halves };
        const words = try a.alloc(i16, (k / 16) * (n / 16) * width.tileWords());
        errdefer a.free(words);
        for (words) |*w| w.* = rng.int(i16);
        const su = try a.alloc(u16, k);
        errdefer a.free(su);
        const sv = try a.alloc(u16, n);
        errdefer a.free(sv);
        for (su) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
        for (sv) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
        const tb = try device.buffer(words.len * 2, shared);
        errdefer tb.deinit();
        const sb = try device.buffer(su.len * 2, shared);
        errdefer sb.deinit();
        const vb = try device.buffer(sv.len * 2, shared);
        errdefer vb.deinit();
        @memcpy(tb.contents()[0 .. words.len * 2], std.mem.sliceAsBytes(words));
        @memcpy(sb.contents()[0 .. su.len * 2], std.mem.sliceAsBytes(su));
        @memcpy(vb.contents()[0 .. sv.len * 2], std.mem.sliceAsBytes(sv));
        return .{
            .m = .{
                .trellis = .{ .buffer = tb },
                .suh = .{ .buffer = sb },
                .svh = .{ .buffer = vb },
                .k = k,
                .n = n,
                .width = width,
                .codebook = .mul1,
            },
            .trellis = tb,
            .suh = sb,
            .svh = vb,
            .words = words,
            .su = su,
            .sv = sv,
        };
    }

    fn deinit(self: *FdMatrix, a: std.mem.Allocator) void {
        self.trellis.deinit();
        self.suh.deinit();
        self.svh.deinit();
        a.free(self.words);
        a.free(self.su);
        a.free(self.sv);
    }
};

fn sumsBytes(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, p: *const x3_fd.Pipelines, m: x3.Matrix, x: mtl.Buffer, x_off: usize, rows: u32, which: x3_fd.Group) ![]u8 {
    const out = try device.buffer(rows * m.n * 4, shared);
    defer out.deinit();
    const pass = fixture.Pass.begin(queue);
    try x3_fd.encodeSumsAs(p, pass.e, m, .{ .buffer = x, .offset = x_off }, .{ .buffer = out }, rows, which);
    try pass.finish();
    return a.dupe(u8, out.contents()[0 .. rows * m.n * 4]);
}

fn outBytes(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, p: *const x3_fd.Pipelines, m: x3.Matrix, x: mtl.Buffer, x_off: usize, rows: u32, which: x3_fd.Group) ![]u8 {
    const out = try device.buffer(rows * m.n * 4, shared);
    defer out.deinit();
    const pass = fixture.Pass.begin(queue);
    try x3_fd.encodeOutAs(p, pass.e, m, .{ .buffer = x, .offset = x_off }, .{ .buffer = out }, rows, true, which, true);
    try pass.finish();
    return a.dupe(u8, out.contents()[0 .. rows * m.n * 4]);
}

fn f32s(bytes: []const u8) []const f32 {
    return @as([*]const f32, @ptrCast(@alignCast(bytes.ptr)))[0 .. bytes.len / 4];
}

fn hybridBytes(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, p: *const x3_fd.Pipelines, proj: *const x3.Pipelines, m: x3.Matrix, x: mtl.Buffer, x_off: usize, scratch: mtl.Buffer, rows: u32) ![]u8 {
    const out = try device.buffer(rows * m.n * 4, shared);
    defer out.deinit();
    const pass = fixture.Pass.begin(queue);
    try x3_fd.encodeHybrid(p, proj, pass.e, m, .{ .buffer = x, .offset = x_off }, .{ .buffer = out }, .{ .buffer = scratch }, rows, true, true);
    try pass.finish();
    return a.dupe(u8, out.contents()[0 .. rows * m.n * 4]);
}

fn checkInvariance(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, p: *const x3_fd.Pipelines, proj: ?*const x3.Pipelines, name: []const u8, k: usize, n: usize, comptime fused: bool) !void {
    var tm = try FdMatrix.init(a, device, k, n, 6, 0x0f32 + @as(u64, @intCast(k)) + @as(u64, @intCast(n)));
    defer tm.deinit(a);
    const x = try a.alloc(u16, 8 * k);
    defer a.free(x);
    var prng = std.Random.DefaultPrng.init(0x51a7 +% @as(u64, @intCast(k)) +% @as(u64, @intCast(n)));
    const rng = prng.random();
    for (x) |*v| {
        const f: f32 = rng.float(f32) * 2.0 - 1.0;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    const xb = try device.buffer(x.len * 2, shared);
    defer xb.deinit();
    @memcpy(xb.contents()[0 .. x.len * 2], std.mem.sliceAsBytes(x));
    var scratch_buf: ?mtl.Buffer = if (fused) try device.buffer(8 * n * 4, shared) else null;
    defer if (scratch_buf) |*b| b.deinit();
    const groups = [_]x3_fd.Group{ .r1, .r2, .r4, .r8 };
    const rows_list = [_]u32{ 1, 2, 4, 5, 8 };
    const base = if (fused)
        try outBytes(a, device, queue, p, tm.m, xb, 0, 8, .r1)
    else
        try sumsBytes(a, device, queue, p, tm.m, xb, 0, 8, .r1);
    defer a.free(base);
    const hbase: ?[]u8 = if (fused)
        try hybridBytes(a, device, queue, p, proj.?, tm.m, xb, 0, scratch_buf.?, 8)
    else
        null;
    defer if (hbase) |b| a.free(b);
    if (fused and n >= x3_fd.narrow_max_n) try testing.expectEqualSlices(u8, base, hbase.?);
    var checks: usize = 0;
    for (rows_list) |rows| {
        for (groups) |g| {
            const got = if (fused)
                try outBytes(a, device, queue, p, tm.m, xb, 0, rows, g)
            else
                try sumsBytes(a, device, queue, p, tm.m, xb, 0, rows, g);
            defer a.free(got);
            try testing.expectEqualSlices(u8, base[0 .. rows * n * 4], got);
            checks += 1;
        }
        if (fused) {
            const got = try hybridBytes(a, device, queue, p, proj.?, tm.m, xb, 0, scratch_buf.?, rows);
            defer a.free(got);
            try testing.expectEqualSlices(u8, hbase.?[0 .. rows * n * 4], got);
            checks += 1;
        }
    }
    const label: []const u8 = if (fused) "out_r1/r2/r4/r8+hybrid" else "r1/r2/r4/r8";
    std.debug.print("PLAIN_FP32 {s} k={d} n={d} rows=1/2/4/5/8 {s} byte-identical ({d} checks)\n", .{ name, k, n, label, checks });
}

/// Exact f64 sums (or rotate_out outputs) and the Higham magnitude: every |product| the accumulation adds.
fn reference(a: std.mem.Allocator, tm: *const FdMatrix, x: []const u16, rows: usize, fused: bool, want: []f64, mag: []f64) !void {
    const k = tm.m.k;
    const n = tm.m.n;
    const wq = try a.alloc(f16, k * n);
    defer a.free(wq);
    fmt.unpack(tm.m.width, .mul1, tm.words, k / 16, n / 16, wq);
    const rot = try a.alloc(f16, k);
    defer a.free(rot);
    const sums = try a.alloc(f64, n);
    defer a.free(sums);
    const abs = try a.alloc(f64, n);
    defer a.free(abs);
    var blk: [128]f32 = undefined;
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < k) : (b += 128) {
            for (0..128) |i| blk[i] = bf16ToF32(x[r * k + b + i]) * f16ToF32(tm.su[b + i]);
            x3.decoder.hadamard(&blk);
            for (0..128) |i| rot[b + i] = @floatCast(blk[i]);
        }
        for (0..n) |j| {
            var sum: f64 = 0;
            var m: f64 = 0;
            for (0..k) |kk| {
                const prod = @as(f64, @floatCast(rot[kk])) * @as(f64, @floatCast(wq[kk * n + j]));
                sum += prod;
                m += @abs(prod);
            }
            sums[j] = sum;
            abs[j] = m;
        }
        if (!fused) {
            @memcpy(want[r * n ..][0..n], sums);
            @memcpy(mag[r * n ..][0..n], abs);
            continue;
        }
        var nb: usize = 0;
        while (nb < n) : (nb += 128) {
            var h: [128]f64 = sums[nb..][0..128].*;
            var step: usize = 1;
            while (step < 128) : (step *= 2) {
                var base_i: usize = 0;
                while (base_i < 128) : (base_i += 2 * step) {
                    for (0..step) |i| {
                        const u = h[base_i + i];
                        const v = h[base_i + i + step];
                        h[base_i + i] = u + v;
                        h[base_i + i + step] = u - v;
                    }
                }
            }
            var blk_abs: f64 = 0;
            for (0..128) |i| blk_abs += abs[nb + i];
            for (0..128) |i| {
                const sv = f16ToF32(tm.sv[nb + i]);
                want[r * n + nb + i] = h[i] * 0.08838834764831845 * sv;
                mag[r * n + nb + i] = @abs(sv) * blk_abs * 0.08838834764831845;
            }
        }
    }
}

/// Higham's gamma(depth) bound on the FP32 FMA accumulation plus the exact lane's store rounding.
fn highamBound(k: usize, fused: bool, want: f64, mag: f64) f64 {
    const u = 0x1p-24;
    const d: f64 = @floatFromInt(if (fused) k + 32 else k);
    const g = if (d * u < 0.5) d * u / (1.0 - d * u) else 1.0;
    const ops: f64 = if (fused) 4.0 else 0.0;
    const work = g * mag + ops * u * @abs(want);
    return work + u * (@abs(want) + work) + 0x1p-149;
}

fn checkCase(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, plain: *const x3_fd.Pipelines, twosum: *const x3_fd.Pipelines, name: []const u8, k: usize, n: usize, rows: u32, comptime fused: bool) !void {
    var tm = try FdMatrix.init(a, device, k, n, 6, 0x0f32 + @as(u64, @intCast(k)));
    defer tm.deinit(a);
    const x = try a.alloc(u16, rows * k);
    defer a.free(x);
    var prng = std.Random.DefaultPrng.init(0x51a7 +% @as(u64, @intCast(k)));
    const rng = prng.random();
    for (x) |*v| {
        const f: f32 = rng.float(f32) * 2.0 - 1.0;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    const xb = try device.buffer(rows * k * 2, shared);
    defer xb.deinit();
    @memcpy(xb.contents()[0 .. rows * k * 2], std.mem.sliceAsBytes(x));

    const groups = [_]x3_fd.Group{ .r1, .r2, .r4 };
    var plain_batch: [3]?[]u8 = .{ null, null, null };
    var twosum_batch: [3]?[]u8 = .{ null, null, null };
    defer {
        for (plain_batch) |b| if (b) |s| a.free(s);
        for (twosum_batch) |b| if (b) |s| a.free(s);
    }
    for (groups, 0..) |g, gi| {
        plain_batch[gi] = if (fused)
            try outBytes(a, device, queue, plain, tm.m, xb, 0, rows, g)
        else
            try sumsBytes(a, device, queue, plain, tm.m, xb, 0, rows, g);
        twosum_batch[gi] = if (fused)
            try outBytes(a, device, queue, twosum, tm.m, xb, 0, rows, g)
        else
            try sumsBytes(a, device, queue, twosum, tm.m, xb, 0, rows, g);
        for (0..rows) |r| {
            const one = if (fused)
                try outBytes(a, device, queue, plain, tm.m, xb, r * k * 2, 1, g)
            else
                try sumsBytes(a, device, queue, plain, tm.m, xb, r * k * 2, 1, g);
            defer a.free(one);
            try testing.expectEqualSlices(u8, plain_batch[gi].?[r * n * 4 ..][0 .. n * 4], one);
        }
    }
    for (1..groups.len) |gi| {
        try testing.expectEqualSlices(u8, plain_batch[0].?, plain_batch[gi].?);
        try testing.expectEqualSlices(u8, twosum_batch[0].?, twosum_batch[gi].?);
    }

    const want = try a.alloc(f64, rows * n);
    defer a.free(want);
    const mag = try a.alloc(f64, rows * n);
    defer a.free(mag);
    try reference(a, &tm, x, rows, fused, want, mag);
    var max_abs: f64 = 0;
    var higham: f64 = 0;
    var ratio: f64 = 0;
    for (0..groups.len) |gi| {
        const got = f32s(plain_batch[gi].?);
        const ref = f32s(twosum_batch[gi].?);
        for (0..rows * n) |i| {
            const bound = highamBound(k, fused, want[i], mag[i]);
            const err = @abs(@as(f64, got[i]) - ref[i]);
            try testing.expect(err < bound);
            max_abs = @max(max_abs, err);
            higham = @max(higham, bound);
            ratio = @max(ratio, err / bound);
        }
    }
    std.debug.print("PLAIN_FP32 {s} k={d} n={d} rows=1..8 r1/r2/r4 byte-identical " ++
        "max_abs={e:.3} higham={e:.3} ratio={e:.3}\n", .{ name, k, n, max_abs, higham, ratio });
}

test "dsv41 metal exl3 fast decode plain fp32: opt-in FMA is row-invariant and Higham-bounded" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var plain = try x3_fd.Pipelines.loadWith(device, .{ .plain_fp32 = true });
    defer plain.deinit();
    var twosum = try x3_fd.Pipelines.load(device);
    defer twosum.deinit();
    try checkCase(a, device, queue, &plain, &twosum, "q_b", 128, 2048, 8, false);
    try checkCase(a, device, queue, &plain, &twosum, "wo_b", 256, 256, 8, false);
    try checkCase(a, device, queue, &plain, &twosum, "lm_head", 256, 256, 8, true);
}

test "dsv41 metal exl3 fast decode plain fp32: sums and out r8 are row-invariant across widths" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var plain = try x3_fd.Pipelines.loadWith(device, .{ .plain_fp32 = true });
    defer plain.deinit();
    try checkInvariance(a, device, queue, &plain, null, "q_b", 1536, 2304, false);
    try checkInvariance(a, device, queue, &plain, null, "kv_width", 1536, 1024, false);
}

test "dsv41 metal exl3 fast decode plain fp32: fused hybrid r8 is row-invariant across widths" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var plain = try x3_fd.Pipelines.loadWith(device, .{ .plain_fp32 = true });
    defer plain.deinit();
    var proj = try x3.Pipelines.load(device);
    defer proj.deinit();
    try checkInvariance(a, device, queue, &plain, &proj, "wo_b", 1536, 5120, true);
    try checkInvariance(a, device, queue, &plain, &proj, "wide_16384", 1536, 16384, true);
}

test "dsv41 metal exl3 fast decode: TF_EXL3_FAST_DECODE_FP32 is off by default and enables plain_fp32 r8" {
    const device = try mtl.Device.init();
    defer device.deinit();
    _ = unsetenv("TF_EXL3_FAST_DECODE_FP32");
    var off = try pkg.exl3_lane.Pipes.loadWith(device, .{ .fast_decode = true });
    defer off.deinit();
    try testing.expect(off.fast_decode != null);
    try testing.expectEqual(false, off.fast_decode.?.plain_fp32);
    try testing.expect(off.fast_decode.?.r8 == null and off.fast_decode.?.out_r8 == null);
    _ = setenv("TF_EXL3_FAST_DECODE_FP32", "1", 1);
    defer _ = unsetenv("TF_EXL3_FAST_DECODE_FP32");
    var on = try pkg.exl3_lane.Pipes.loadWith(device, .{ .fast_decode = true });
    defer on.deinit();
    try testing.expectEqual(true, on.fast_decode.?.plain_fp32);
    try testing.expect(on.fast_decode.?.r8 != null and on.fast_decode.?.out_r8 != null);
}
