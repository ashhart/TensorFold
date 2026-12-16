//! The fused 128-column decode under the contract: row-invariance, unaligned trellis, exact-lane accuracy, default-off.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const dec = @import("metal_dsv41_exl3_fast_decode.zig");

const c = contract.spec;
const fd = tf.exl3_fast_decode;
const lane = tf.dsv41_metal.exl3_lane;
const xe = tf.dsv41_metal.experts_exl3;
const x3_fast = tf.exl3_fast;
const ex = tf.exl3_projection;
const fmt = ex.format;

/// The contract rig's payload as a projection view.
fn view(r: rig_.Ref) ex.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

test "dsv41 exl3 suite: fused decode is row-invariant 1..8 on f32 and bf16 outputs, both scale formats and bias" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const shape: c.Shape = .{ .rows = 8, .n = 256, .k = 512 };
    const seed: u64 = 0xfe00;
    for ([_]bool{ false, true }) |f32_out| {
        for ([_]bool{ false, true }) |signs| {
            const x = try a.alloc(u16, shape.rows * shape.k);
            defer a.free(x);
            const salt: u64 = @as(u64, @intFromBool(f32_out)) * 7919 + @as(u64, @intFromBool(signs)) * 104729;
            var prng = std.Random.DefaultPrng.init(seed +% salt);
            for (x) |*v| v.* = c.toBf16(prng.random().float(f32) * 2.0 - 1.0);
            const batch = try dec.runFused(a, device, queue, .{ .r = .r4, .signs = signs }, shape, seed, x, f32_out, true);
            defer a.free(batch);
            const es: usize = if (f32_out) 4 else 2;
            for (0..shape.rows) |r| {
                const one = try dec.runFused(a, device, queue, .{ .r = .r1, .signs = signs }, .{ .rows = 1, .n = shape.n, .k = shape.k }, seed, x[r * shape.k ..][0..shape.k], f32_out, true);
                defer a.free(one);
                try std.testing.expectEqualSlices(u8, one, batch[r * shape.n * es ..][0 .. shape.n * es]);
            }
            const two = try dec.runFused(a, device, queue, .{ .r = .r2, .signs = signs }, .{ .rows = 8, .n = shape.n, .k = shape.k }, seed, x, f32_out, true);
            defer a.free(two);
            try std.testing.expectEqualSlices(u8, batch, two[0 .. shape.rows * shape.n * es]);
        }
    }
    std.debug.print("FUSED_DECODE_ROW_INVARIANT rows=1..8 r1/r2/r4 f32+bf16 f16+packed_signs bias bytes=identical\n", .{});
}

test "dsv41 exl3 suite: fused decode reads a trellis based at 2 mod 4 identically to the aligned copy" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const got = try dec.runFusedUnaligned(a, device, queue, true);
    const want = try dec.runFusedUnaligned(a, device, queue, false);
    defer a.free(got);
    defer a.free(want);
    try std.testing.expectEqualSlices(u8, want, got);
    std.debug.print("FUSED_DECODE_UNALIGNED base=2mod4 bytes=identical\n", .{});
}

test "dsv41 exl3 suite: fused decode accuracy vs the exact TwoSum lane across widths and DSV41 shapes" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const shapes = [_]c.Shape{
        .{ .rows = 8, .n = 32768, .k = 1280 },
        .{ .rows = 8, .n = 1024, .k = 4096 },
        .{ .rows = 8, .n = 5120, .k = 8192 },
        .{ .rows = 8, .n = 25600, .k = 6144 },
    };
    var worst: f64 = 0;
    for ([_]u16{ 4, 6, 8, 10, 12 }) |halves| {
        for (shapes) |shape| {
            const rel = try dec.fusedAccuracy(a, device, queue, halves, shape, 0x0f00 + halves);
            worst = @max(worst, rel);
            std.debug.print("FUSED_DECODE_ACC halves={d} n={d} k={d} rel_peak={e:.3}\n", .{ halves, shape.n, shape.k, rel });
            try std.testing.expectEqual(@as(f64, 0.0), rel);
        }
    }
    std.debug.print("FUSED_DECODE_ACC worst_rel_peak={e:.3}\n", .{worst});
}

test "dsv41 exl3 suite: encodeWave batches two and eight projections exactly and row-invariantly" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try fd.Pipelines.load(device);
    defer pipes.deinit();
    var proj = try ex.Pipelines.loadWith(device, .{});
    defer proj.deinit();
    const rig = try a.create(rig_.Rig);
    defer {
        rig.deinit();
        a.destroy(rig);
    }
    rig.* = .{ .a = a, .device = device, .queue = queue };
    for ([_]usize{ 2, 8 }) |count| {
        // a wave of `count` projections over two widths, each its own trellis and scales
        const shape: c.Shape = .{ .rows = 8, .n = 256, .k = 512 };
        var mats: [8]ex.Matrix = undefined;
        for (0..count) |i| {
            var prng = std.Random.DefaultPrng.init(0x7a00 + i);
            const w = try a.alloc(u32, shape.k * shape.n / 16 * 6 / 4);
            defer a.free(w);
            for (w) |*v| v.* = prng.random().int(u32);
            const su = try a.alloc(u16, shape.k);
            defer a.free(su);
            for (su) |*v| v.* = @bitCast(@as(f16, 1.0));
            const sv = try a.alloc(u16, shape.n);
            defer a.free(sv);
            for (sv) |*v| v.* = @bitCast(@as(f16, 1.0));
            const tr = try rig.input(std.mem.sliceAsBytes(w));
            const sr = try rig.input(std.mem.sliceAsBytes(su));
            const vr = try rig.input(std.mem.sliceAsBytes(sv));
            mats[i] = .{ .trellis = view(tr), .suh = view(sr), .svh = view(vr), .k = shape.k, .n = shape.n, .width = .{ .halves = 6 }, .codebook = .mul1 };
        }
        const out = shape.rows * shape.n * 4;
        const ys = try a.alloc(rig_.Ref, count);
        defer a.free(ys);
        for (ys) |*y| y.* = try rig.output(out);
        const scratch_bytes = try ex.scratchBytes(shape.k, shape.n, 8) * count;
        const scr = try rig.scratch(scratch_bytes);
        const xs = try a.alloc(rig_.Ref, count);
        defer a.free(xs);
        for (xs) |*x| {
            const xr = try a.alloc(u16, 8 * shape.k);
            defer a.free(xr);
            var prng = std.Random.DefaultPrng.init(0x9b00);
            for (xr) |*v| v.* = @bitCast(@as(f16, @floatCast(prng.random().float(f32) * 2.0 - 1.0)));
            x.* = try rig.input(std.mem.sliceAsBytes(xr));
        }
        // the batch, then each projection alone through the exact lane
        {
            var items: [8]fd.WaveItem = undefined;
            for (0..count) |i| items[i] = .{ .m = mats[i], .in = view(xs[i]), .out = view(ys[i]), .f32_out = true };
            const pass = rig.begin();
            try fd.encodeWave(&pipes, &proj, pass.e, items[0..count], 8, view(scr), true);
            try rig.finish(pass);
        }
        var batch: [8][]u8 = undefined;
        for (0..count) |i| batch[i] = try a.dupe(u8, rig.bytes(ys[i], out));
        defer for (batch[0..count]) |b| a.free(b);
        var worst_rel: f64 = 0;
        for (0..count) |i| {
            const ref = try rig.output(out);
            const scr2 = try rig.scratch(try ex.scratchBytes(shape.k, shape.n, 8));
            {
                const pass = rig.begin();
                const rs: ex.Rows = .{ .count = 8, .x_stride = shape.k, .y_stride = shape.n, .output = .f32 };
                try ex.encode(&proj, pass.e, mats[i], view(xs[i]), view(ref), view(scr2), rs);
                try rig.finish(pass);
            }
            const got = rig.bytes(ys[i], out);
            const want = rig.bytes(ref, out);
            var worst: f64 = 0;
            var peak: f64 = 0;
            for (0..shape.rows * shape.n) |j| {
                const gv: f64 = @as([*]const f32, @ptrCast(@alignCast(got.ptr)))[j];
                const wv: f64 = @as([*]const f32, @ptrCast(@alignCast(want.ptr)))[j];
                worst = @max(worst, @abs(gv - wv));
                peak = @max(peak, @abs(wv));
            }
            worst_rel = @max(worst_rel, worst / @max(peak, 1e-30));
        }
        try std.testing.expectEqual(@as(f64, 0.0), worst_rel);
        // row invariance: rows 1..8 of the batch equal that row alone through the same wave
        for (0..shape.rows) |r| {
            var items: [8]fd.WaveItem = undefined;
            for (0..count) |i| items[i] = .{ .m = mats[i], .in = .{ .buffer = xs[i].buf, .offset = xs[i].off + r * shape.k * 2 }, .out = .{ .buffer = ys[i].buf, .offset = ys[i].off }, .f32_out = true };
            const pass = rig.begin();
            try fd.encodeWave(&pipes, &proj, pass.e, items[0..count], 1, view(scr), true);
            try rig.finish(pass);
            for (0..count) |i| try std.testing.expectEqualSlices(u8, batch[i][r * shape.n * 4 ..][0 .. shape.n * 4], rig.bytes(ys[i], shape.n * 4));
        }
        std.debug.print("WAVE_BATCH count={d} rows=1..8 rel={e:.2} bytes=identical\n", .{ count, worst_rel });
    }
}

test "dsv41 exl3 suite: fused decode default-off allocates nothing and leaves the lane exact" {
    const device = try mtl.Device.init();
    defer device.deinit();
    var p = try tf.dsv41_metal.exl3_lane.Pipes.loadWith(device, .{});
    defer p.deinit();
    try std.testing.expect(p.fast_decode == null and p.fast == null);
    try std.testing.expect(p.proj.split_k == 0);
}

/// The contract rig's payload as the lane's ref.
fn lr(r: rig_.Ref) tf.dsv41_metal.glue_tmp.Ref {
    return .{ .buf = r.buf, .off = r.off };
}

/// A mul1 matrix whose trellis and unit scales are laid out as the exact and tensor paths read them.
fn probeMatrix(a: std.mem.Allocator, rig: *rig_.Rig, k: usize, n: usize, halves: u16, seed: u64) !ex.Matrix {
    const words = try a.alloc(i16, (k / 16) * n * halves / 2);
    defer a.free(words);
    var prng = std.Random.DefaultPrng.init(seed);
    for (words) |*w| w.* = @bitCast(prng.random().int(u16));
    const tr = try rig.input(std.mem.sliceAsBytes(words));
    const su = try a.alloc(u16, k);
    defer a.free(su);
    for (su) |*v| v.* = @bitCast(@as(f16, 1.0));
    const sv = try a.alloc(u16, n);
    defer a.free(sv);
    for (sv) |*v| v.* = @bitCast(@as(f16, 1.0));
    const sur = try rig.input(std.mem.sliceAsBytes(su));
    const svr = try rig.input(std.mem.sliceAsBytes(sv));
    return .{
        .trellis = view(tr),
        .suh = view(sur),
        .svh = view(svr),
        .k = k,
        .n = n,
        .width = .{ .halves = halves },
        .codebook = .mul1,
    };
}

test "dsv41 exl3 suite: later-load failure frees every EXL3 pipeline and buffer" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const base_alloc = device.allocated();
    const to_loaded = lane.x3_to.loaded();
    const tom_loaded = lane.x3_to_moe.loaded();
    try std.testing.expectError(
        error.InjectedLoadFailure,
        lane.Pipes.loadWithChecked(device, .{
            .fast_moe = true,
            .prefill_tensorops = true,
            .fast_decode = true,
        }, true),
    );
    try std.testing.expectEqual(to_loaded, lane.x3_to.loaded());
    try std.testing.expectEqual(tom_loaded, lane.x3_to_moe.loaded());
    try std.testing.expect(device.allocated() <= base_alloc);
    var p = try lane.Pipes.loadWith(device, .{ .fast_moe = true, .prefill_tensorops = true, .fast_decode = true });
    p.deinit();
    try std.testing.expect(device.allocated() <= base_alloc);
    std.debug.print("EXL3_LATER_LOAD_FAILURE allocations=clean loaded=unchanged\n", .{});
}

test "dsv41 exl3 suite: fast decode env parsing and tensorops dispatch parity" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const env = @import("sys").environment;
    const rig = try a.create(rig_.Rig);
    defer {
        rig.deinit();
        a.destroy(rig);
    }
    rig.* = .{ .a = a, .device = device, .queue = queue };
    const k: usize = 512;
    const n: usize = 256;
    const m = try probeMatrix(a, rig, k, n, 6, 0x7d58);
    const xs = try a.alloc(u16, 16 * k);
    defer a.free(xs);
    var prng = std.Random.DefaultPrng.init(0x7d59);
    for (xs) |*v| v.* = @bitCast(@as(f16, @floatCast(prng.random().float(f32) * 2.0 - 1.0)));
    const x = try rig.input(std.mem.sliceAsBytes(xs));
    const scr = try rig.scratch(try ex.scratchBytes(k, n, 16));
    var base = try lane.Pipes.loadWith(device, .{});
    defer base.deinit();
    const row_counts = [_]u32{ 1, 8, 16 };
    var exact: [3][]u8 = undefined;
    for (row_counts, 0..) |rows, ri| {
        const y = try rig.output(rows * n * 2);
        const pass = rig.begin();
        try lane.proj(&base, pass.e, m, lr(x), lr(y), rows, false, lr(scr));
        try rig.finish(pass);
        exact[ri] = try a.dupe(u8, rig.bytes(y, rows * n * 2));
    }
    defer for (exact) |b| a.free(b);
    const out16 = 16 * n * 2;
    var tensor16: [3][out16]u8 = undefined;
    var have_tensor16 = false;
    const raw_modes = [3]?[]const u8{ null, "0", "1" };
    for (raw_modes) |raw| {
        const fast = try env.value(bool, "TF_EXL3_FAST_DECODE", raw, false);
        try std.testing.expectEqual(raw != null and std.mem.eql(u8, raw.?, "1"), fast);
        for ([2]bool{ false, true }) |pt| {
            var p = try lane.Pipes.loadWith(device, .{ .prefill_tensorops = pt, .fast_decode = fast });
            defer p.deinit();
            for (row_counts, 0..) |rows, ri| {
                const yp = try rig.output(rows * n * 2);
                const yw = try rig.output(rows * n * 2);
                const yb0 = try rig.output(rows * n * 2);
                const yb1 = try rig.output(rows * n * 2);
                const before = lane.x3_to.stats().tensorops;
                const p1 = rig.begin();
                try lane.proj(&p, p1.e, m, lr(x), lr(yp), rows, false, lr(scr));
                try rig.finish(p1);
                const after_proj = lane.x3_to.stats().tensorops;
                const p2 = rig.begin();
                try lane.projWave(&p, p2.e, m, lr(x), lr(yw), rows, false, lr(scr));
                try rig.finish(p2);
                const after_wave = lane.x3_to.stats().tensorops;
                var items = [_]lane.Wave{
                    .{ .m = m, .in = lr(x), .out = lr(yb0), .f32_out = false },
                    .{ .m = m, .in = lr(x), .out = lr(yb1), .f32_out = false },
                };
                const p3 = rig.begin();
                try lane.projWaveBatch(&p, p3.e, items[0..2], rows, lr(scr), true);
                try rig.finish(p3);
                const after_batch = lane.x3_to.stats().tensorops;
                const d1 = after_proj - before;
                const d2 = after_wave - after_proj;
                const d3 = after_batch - after_wave;
                const special = pt and rows == 16 and device.tensorUnits();
                if (special) {
                    try std.testing.expectEqual(@as(u64, 1), d1);
                    try std.testing.expectEqual(@as(u64, 1), d2);
                    try std.testing.expectEqual(@as(u64, 2), d3);
                    if (!fast) {
                        if (!have_tensor16) {
                            @memcpy(&tensor16[0], rig.bytes(yp, rows * n * 2));
                            @memcpy(&tensor16[1], rig.bytes(yw, rows * n * 2));
                            @memcpy(&tensor16[2], rig.bytes(yb0, rows * n * 2));
                            have_tensor16 = true;
                        } else {
                            try std.testing.expectEqualSlices(u8, &tensor16[0], rig.bytes(yp, rows * n * 2));
                            try std.testing.expectEqualSlices(u8, &tensor16[1], rig.bytes(yw, rows * n * 2));
                            try std.testing.expectEqualSlices(u8, &tensor16[2], rig.bytes(yb0, rows * n * 2));
                        }
                    } else {
                        try std.testing.expectEqualSlices(u8, &tensor16[0], rig.bytes(yp, rows * n * 2));
                        try std.testing.expectEqualSlices(u8, &tensor16[1], rig.bytes(yw, rows * n * 2));
                        try std.testing.expectEqualSlices(u8, &tensor16[2], rig.bytes(yb0, rows * n * 2));
                    }
                    try std.testing.expectEqualSlices(u8, rig.bytes(yb0, rows * n * 2), rig.bytes(yb1, rows * n * 2));
                } else {
                    try std.testing.expectEqual(@as(u64, 0), d1);
                    try std.testing.expectEqual(@as(u64, 0), d2);
                    try std.testing.expectEqual(@as(u64, 0), d3);
                    try std.testing.expectEqualSlices(u8, exact[ri], rig.bytes(yp, rows * n * 2));
                    try std.testing.expectEqualSlices(u8, exact[ri], rig.bytes(yw, rows * n * 2));
                    try std.testing.expectEqualSlices(u8, exact[ri], rig.bytes(yb0, rows * n * 2));
                    try std.testing.expectEqualSlices(u8, exact[ri], rig.bytes(yb1, rows * n * 2));
                }
            }
        }
    }
    std.debug.print("EXL3_FAST_DECODE_ENV_AND_TENSOROPS modes=6 rows=1,8,16 tensorops=+1/+1/+2 exact=identical\n", .{});
}

/// A tiny EXL3 layer's routed MoE: shared w1/w3/w2, eight experts' gate, up and down, picks and weights.
const Moe = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    rig: *rig_.Rig,
    p: lane.Pipes,
    hidden: usize = 512,
    ew: usize = 256,
    count: u32 = 8,
    topk: u32 = 6,
    w1: ex.Matrix = undefined,
    w3: ex.Matrix = undefined,
    w2: ex.Matrix = undefined,
    t: xe.Tables = undefined,
    x: rig_.Ref = undefined,
    sact: rig_.Ref = undefined,
    sactq: rig_.Ref = undefined,
    sout: rig_.Ref = undefined,
    mout: rig_.Ref = undefined,
    picks: rig_.Ref = undefined,
    wts: rig_.Ref = undefined,
    scratch: rig_.Ref = undefined,

    fn matrix(f: *Moe, k: usize, n: usize, halves: u16, seed: u64) !ex.Matrix {
        const words = try f.a.alloc(i16, (k / 16) * n * halves / 2);
        defer f.a.free(words);
        var prng = std.Random.DefaultPrng.init(seed);
        for (words) |*w| w.* = @bitCast(prng.random().int(u16));
        const tr = try f.rig.input(std.mem.sliceAsBytes(words));
        const su = try f.a.alloc(u16, k);
        defer f.a.free(su);
        for (su) |*v| v.* = @bitCast(@as(f16, 1.0));
        const sv = try f.a.alloc(u16, n);
        defer f.a.free(sv);
        for (sv) |*v| v.* = @bitCast(@as(f16, 1.0));
        const sur = try f.rig.input(std.mem.sliceAsBytes(su));
        const svr = try f.rig.input(std.mem.sliceAsBytes(sv));
        return .{
            .trellis = view(tr),
            .suh = view(sur),
            .svh = view(svr),
            .k = k,
            .n = n,
            .width = .{ .halves = halves },
            .codebook = .mul1,
        };
    }

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, rows: u32) !*Moe {
        const f = try a.create(Moe);
        errdefer a.destroy(f);
        const rig = try a.create(rig_.Rig);
        errdefer a.destroy(rig);
        rig.* = .{ .a = a, .device = device, .queue = queue };
        f.* = .{ .a = a, .device = device, .queue = queue, .rig = rig, .p = undefined };
        f.p = try lane.Pipes.loadWith(device, .{ .fast_moe = true, .moe128 = false, .fast_decode = true });
        errdefer f.p.deinit();
        f.w1 = try f.matrix(f.hidden, f.ew, 6, 0x6a01);
        f.w3 = try f.matrix(f.hidden, f.ew, 6, 0x6a02);
        f.w2 = try f.matrix(f.ew, f.hidden, 6, 0x6a03);
        var gate: [8]ex.Matrix = undefined;
        var up: [8]ex.Matrix = undefined;
        var down: [8]ex.Matrix = undefined;
        for (0..f.count) |i| {
            gate[i] = try f.matrix(f.hidden, f.ew, 6, 0x6b00 + i);
            up[i] = try f.matrix(f.hidden, f.ew, 6, 0x6c00 + i);
            down[i] = try f.matrix(f.ew, f.hidden, 6, 0x6d00 + i);
        }
        const one = @sizeOf(ex.ExpertDescriptor);
        const gu_buf = try device.buffer(2 * f.count * one, mtl.ResourceOptions.shared);
        errdefer gu_buf.deinit();
        const gu = gu_buf.slice(ex.ExpertDescriptor, 2 * f.count);
        for (0..f.count) |i| {
            gu[i] = try ex.descriptor(gate[i]);
            gu[f.count + i] = try ex.descriptor(up[i]);
        }
        const dn_buf = try device.buffer(f.count * one, mtl.ResourceOptions.shared);
        errdefer dn_buf.deinit();
        const dn = dn_buf.slice(ex.ExpertDescriptor, f.count);
        for (0..f.count) |i| dn[i] = try ex.descriptor(down[i]);
        f.t = .{
            .gate = .{ .buf = gu_buf },
            .up = .{ .buf = gu_buf, .off = f.count * one },
            .down = .{ .buf = dn_buf },
            .count = f.count,
        };
        f.sact = try f.rig.output(rows * f.ew * 2);
        f.sactq = try f.rig.output(rows * f.ew * 2);
        f.sout = try f.rig.output(rows * f.hidden * 2);
        f.mout = try f.rig.output(rows * f.hidden * 2);
        const slots = rows * f.topk;
        const ids = try f.a.alloc(u32, slots);
        defer f.a.free(ids);
        var prng = std.Random.DefaultPrng.init(0x6e00);
        for (ids) |*v| v.* = prng.random().uintLessThan(u32, f.count);
        f.picks = try f.rig.input(std.mem.sliceAsBytes(ids));
        const w = try f.a.alloc(f32, slots);
        defer f.a.free(w);
        for (w) |*v| v.* = prng.random().float(f32);
        f.wts = try f.rig.input(std.mem.sliceAsBytes(w));
        f.scratch = try f.rig.scratch(1 << 20);
        // a row of bf16 activations, so both paths read the same input
        const xs = try f.a.alloc(u16, rows * f.hidden);
        defer f.a.free(xs);
        for (xs) |*v| v.* = @bitCast(@as(f16, @floatCast(prng.random().float(f32) * 2.0 - 1.0)));
        f.x = try f.rig.input(std.mem.sliceAsBytes(xs));
        return f;
    }

    fn deinit(f: *Moe) void {
        f.p.deinit();
        f.rig.deinit();
        f.a.destroy(f.rig);
        f.a.destroy(f);
    }

    fn sequential(f: *Moe, e: mtl.ComputeEncoder, rows: u32) !void {
        try lane.gateUp(&f.p, e, f.w1, f.w3, lr(f.x), lr(f.sact), lr(f.sactq), rows, 30.0, lr(f.scratch));
        try lane.proj(&f.p, e, f.w2, lr(f.sactq), lr(f.sout), rows, false, lr(f.scratch));
        try lane.expertsFast(&f.p.fast.?, e, lr(f.x), f.t, lr(f.picks), lr(f.wts), lr(f.sout), lr(f.mout), lr(f.scratch), rows, @intCast(f.hidden), @intCast(f.ew), f.topk, 30.0, true);
    }

    fn fastPath(f: *Moe, e: mtl.ComputeEncoder, rows: u32, in: rig_.Ref, picks: rig_.Ref, wts: rig_.Ref, out: rig_.Ref) !void {
        try lane.moeFastDecode(&f.p, e, f.w1, f.w3, f.w2, f.t, lr(in), lr(picks), lr(wts), lr(f.sact), lr(f.sactq), lr(f.sout), lr(out), lr(f.scratch), rows, @intCast(f.hidden), @intCast(f.ew), f.topk, 30.0);
    }

    fn overlappedPath(f: *Moe, e: mtl.ComputeEncoder, rows: u32, in: rig_.Ref, picks: rig_.Ref, wts: rig_.Ref, out: rig_.Ref) !void {
        const sv = try lane.fastDecodeSharedViews(f.w1, f.w2, lr(f.scratch), rows, @intCast(f.hidden), @intCast(f.ew), f.topk);
        try lane.fastDecodeSums(&f.p, e, f.w1, lr(in), sv.sg, rows);
        e.barrier();
        try lane.fastDecodeSums(&f.p, e, f.w3, lr(in), sv.su, rows);
        e.barrier();
        try lane.moeFastDecodeRest(&f.p, e, f.w1, f.w3, f.w2, f.t, lr(in), lr(picks), lr(wts), lr(f.sact), lr(f.sactq), lr(f.sout), lr(out), lr(f.scratch), rows, @intCast(f.hidden), @intCast(f.ew), f.topk, 30.0);
    }
};

test "dsv41 exl3 suite: moeFastDecode matches the sequential shared plus routed path and is row-invariant" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const f = try Moe.init(a, device, queue, 8);
    defer f.deinit();
    const bytes = 8 * f.hidden * 2;
    {
        const pass = f.rig.begin();
        try f.sequential(pass.e, 1);
        try f.rig.finish(pass);
    }
    const seq = try a.dupe(u8, f.rig.bytes(f.mout, f.hidden * 2));
    defer a.free(seq);
    // the same row through the overlapped path
    {
        const pass = f.rig.begin();
        try f.fastPath(pass.e, 1, f.x, f.picks, f.wts, f.mout);
        try f.rig.finish(pass);
    }
    try std.testing.expectEqualSlices(u8, seq, f.rig.bytes(f.mout, f.hidden * 2));
    // eight rows at once, then every row alone through the same path
    {
        const pass = f.rig.begin();
        try f.fastPath(pass.e, 8, f.x, f.picks, f.wts, f.mout);
        try f.rig.finish(pass);
    }
    const batch = try a.dupe(u8, f.rig.bytes(f.mout, bytes));
    defer a.free(batch);
    for (0..8) |r| {
        const one = try f.rig.output(f.hidden * 2);
        {
            const pass = f.rig.begin();
            try f.fastPath(pass.e, 1, .{ .buf = f.x.buf, .off = f.x.off + r * f.hidden * 2 }, .{ .buf = f.picks.buf, .off = f.picks.off + r * f.topk * 4 }, .{ .buf = f.wts.buf, .off = f.wts.off + r * f.topk * 4 }, one);
            try f.rig.finish(pass);
        }
        try std.testing.expectEqualSlices(u8, f.rig.bytes(one, f.hidden * 2), batch[r * f.hidden * 2 ..][0 .. f.hidden * 2]);
    }
    std.debug.print("MOE_FAST_DECODE_PARITY_AND_INVARIANT rows=1..8 bytes=identical\n", .{});
}

test "dsv41 exl3 suite: overlapped fast decode matches sequential at rows 1 through 8" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const f = try Moe.init(a, device, queue, 8);
    defer f.deinit();
    for (1..9) |rows| {
        const r: u32 = @intCast(rows);
        {
            const pass = f.rig.begin();
            try f.sequential(pass.e, r);
            try f.rig.finish(pass);
        }
        const want = try a.dupe(u8, f.rig.bytes(f.mout, rows * f.hidden * 2));
        defer a.free(want);
        {
            const pass = f.rig.begin();
            try f.overlappedPath(pass.e, r, f.x, f.picks, f.wts, f.mout);
            try f.rig.finish(pass);
        }
        try std.testing.expectEqualSlices(u8, want, f.rig.bytes(f.mout, rows * f.hidden * 2));
    }
    std.debug.print("OVERLAPPED_FAST_DECODE_PARITY rows=1..8 bytes=identical\n", .{});
}
