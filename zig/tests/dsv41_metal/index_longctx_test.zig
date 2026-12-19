//! DeepSeek V4.1 long-context indexer: 0-ULP decode chunks, deterministic 2-stage top-512, GPU timing.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");

const testing = std.testing;
const ix = pkg.pipelines.index;

fn bytesOf(buf: mtl.Buffer, n: usize) []u8 {
    return buf.contents()[0..n];
}

fn f32s(buf: mtl.Buffer, n: usize) []f32 {
    return @as([*]f32, @ptrCast(@alignCast(buf.contents())))[0..n];
}

fn i32s(buf: mtl.Buffer, n: usize) []i32 {
    return @as([*]i32, @ptrCast(@alignCast(buf.contents())))[0..n];
}

fn ref(b: mtl.Buffer) ix.Ref {
    return .{ .buf = b, .off = 0 };
}

fn fillRepeat(row: []f32, pattern: []const f32) void {
    var at: usize = 0;
    while (at + pattern.len <= row.len) : (at += pattern.len) {
        @memcpy(row[at..][0..pattern.len], pattern);
    }
    if (at < row.len) @memcpy(row[at..], pattern[0 .. row.len - at]);
}

fn topkSingle(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, scores: mtl.Buffer, visible: mtl.Buffer, out: mtl.Buffer, rows: u32, width: u32) void {
    e.setPipeline(pipe);
    e.setValue([1]u32{width}, 0);
    e.setBuffer(scores, 0, 1);
    e.setBuffer(visible, 0, 2);
    e.setBuffer(out, 0, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

const Style = enum { ties_cross, mixed_nonfinite, visible_half, visible_zero };
const nan_val: f32 = std.math.nan(f32);
const neg_zero: f32 = @bitCast(@as(u32, 0x80000000));

fn fillTopkRow(row: []f32, style: Style, width: usize, scratch_bytes: usize, vis: *i32) void {
    const parts: usize = ix.topkParts(@intCast(width), scratch_bytes);
    switch (style) {
        .ties_cross => {
            @memset(std.mem.sliceAsBytes(row), 0);
            const high_per = @max(@as(usize, 1), 400 / parts);
            for (0..parts) |p| {
                const lo = (width * p) / parts;
                for (0..high_per) |k| row[lo + 2048 + k] = 2.0;
                for (0..10) |k| row[lo + 16 + 64 * k] = 1.5;
            }
            vis.* = @intCast(width);
        },
        .mixed_nonfinite => {
            fillRepeat(row, &[_]f32{ 1.25, neg_zero, 2.5, nan_val, 0.0, -1.5, 1.5, 3.0 });
            for (0..parts) |p| {
                const lo = (width * p) / parts;
                if (lo + 3 < width) row[lo + 3] = nan_val;
                if (lo + 5 < width) row[lo + 5] = neg_zero;
            }
            vis.* = @intCast(width);
        },
        .visible_half => {
            const vis_n = width / 2 + 13;
            fillRepeat(row, &[_]f32{1e30});
            fillRepeat(row[0..vis_n], &[_]f32{ 1.5, 2.0, 1.5, 0.5, neg_zero, nan_val, 1.5, -1.0 });
            vis.* = @intCast(vis_n);
        },
        .visible_zero => {
            fillRepeat(row, &[_]f32{ 1.25, neg_zero, 2.5, nan_val, 0.0, -1.5, 1.5, 3.0 });
            vis.* = 0;
        },
    }
}

fn checkTopkExact(device: mtl.Device, queue: mtl.Queue, ref_pipe: mtl.Pipeline, pipes: *const ix.Pipelines, width: usize, rows: usize, style_offset: usize, scratch_bytes: usize) !void {
    const n = rows * width;
    const scores = try device.buffer(n * 4, mtl.ResourceOptions.shared);
    defer scores.deinit();
    const vis = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer vis.deinit();
    const ref_out = try device.buffer(rows * 512 * 4, mtl.ResourceOptions.shared);
    defer ref_out.deinit();
    const par_out = try device.buffer(rows * 512 * 4, mtl.ResourceOptions.shared);
    defer par_out.deinit();
    const parts: usize = ix.topkParts(@intCast(width), scratch_bytes);
    const stage = try device.buffer(rows * parts * 512 * 4, mtl.ResourceOptions.shared);
    defer stage.deinit();
    const s = f32s(scores, n);
    const v = i32s(vis, rows);
    for (0..rows) |r| {
        const style: Style = @fromBackingInt(@intCast((r + style_offset) % 4));
        fillTopkRow(s[r * width ..][0..width], style, width, scratch_bytes, &v[r]);
    }
    @memset(bytesOf(ref_out, rows * 512 * 4), 0x55);
    @memset(bytesOf(par_out, rows * 512 * 4), 0x55);
    const pass = fixture.Pass.begin(queue);
    topkSingle(ref_pipe, pass.e, scores, vis, ref_out, @intCast(rows), @intCast(width));
    pass.e.barrier();
    ix.encodeTopk512Parallel(pipes, ref_pipe, pass.e, ref(scores), ref(vis), ref(par_out), ref(stage), @intCast(rows), @intCast(width), scratch_bytes);
    try fixture.Pass.finish(pass);
    try testing.expectEqualSlices(i32, i32s(ref_out, rows * 512), i32s(par_out, rows * 512));
}

test "dsv41 metal index longctx: parallel topk512 matches one-group bit for bit" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try ix.Pipelines.load(device);
    defer pipes.deinit();
    const ref_pipe = try ix.loadTopk512(device);
    defer ref_pipe.deinit();
    try testing.expectEqual(@as(u32, 1), ix.topkParts(8192, 1 << 20));
    try testing.expectEqual(@as(u32, 1), ix.topkParts(65536, 8191));
    try testing.expectEqual(@as(u32, 4), ix.topkParts(16384, 8192));
    const widths = [_]usize{ 16384, 32768, 65536, 131072, 262144, 1048576 };
    const rows_list = [_]usize{ 1, 4, 8 };
    var calls: usize = 0;
    for (widths) |width| {
        const scratch_bytes = width / 2;
        for (rows_list) |rows| {
            try checkTopkExact(device, queue, ref_pipe, &pipes, width, rows, 0, scratch_bytes);
            calls += 1;
            if (rows == 1) {
                for (1..4) |offset| {
                    try checkTopkExact(device, queue, ref_pipe, &pipes, width, rows, offset, scratch_bytes);
                    calls += 1;
                }
            }
        }
    }
    std.debug.print("PASS dsv41 metal index longctx: parallel topk512 == tf_topk512 bit for bit over {d} cases (widths 16K..1M, rows 1/4/8, ties/NaN/-0/visible)\n", .{calls});
}

const DecArgs = extern struct {
    rows: u32,
    keys: u32,
    start: u32,
    ratio: u32,
    chunk: u32,
    out_stride: u32,
    w_stride: u32,
    ik_stride: u32,
    mask_stride: u32,
    w_scale: f32,
};

const DecRig = struct {
    device: mtl.Device,
    q: mtl.Buffer,
    qs: mtl.Buffer,
    w: mtl.Buffer,
    ik: mtl.Buffer,
    ref_s: mtl.Buffer,
    dec_s: mtl.Buffer,
    keys: u32,
    ik_stride: u32,

    fn init(device: mtl.Device, keys: u32, ik_stride: u32, max_rows: usize) !DecRig {
        const q = try device.buffer(max_rows * 2048, mtl.ResourceOptions.shared);
        errdefer q.deinit();
        const qs = try device.buffer(max_rows * 128, mtl.ResourceOptions.shared);
        errdefer qs.deinit();
        const w = try device.buffer(max_rows * 32 * 2, mtl.ResourceOptions.shared);
        errdefer w.deinit();
        const ik = try device.buffer(@as(usize, keys) * ik_stride, mtl.ResourceOptions.shared);
        errdefer ik.deinit();
        const s_len = max_rows * @as(usize, keys) * 4;
        const ref_s = try device.buffer(s_len, mtl.ResourceOptions.shared);
        errdefer ref_s.deinit();
        const dec_s = try device.buffer(s_len, mtl.ResourceOptions.shared);
        errdefer dec_s.deinit();
        var prng = std.Random.DefaultPrng.init(0x51a7c0de);
        const rng = prng.random();
        rng.bytes(bytesOf(q, max_rows * 2048));
        const qsb = bytesOf(qs, max_rows * 128);
        for (qsb, 0..) |*b, i| b.* = @intCast(124 + (i % 5));
        const wb = bytesOf(w, max_rows * 32 * 2);
        const wvals = [_]u16{ 0x3f80, 0xbf80, 0x3f00, 0xbf00, 0x4000, 0xc000 };
        for (0..max_rows * 32) |i| std.mem.writeInt(u16, wb[2 * i ..][0..2], wvals[i % wvals.len], .little);
        const ikb = bytesOf(ik, @as(usize, keys) * ik_stride);
        @memset(ikb, 0x5a);
        for (0..keys) |k| {
            const base = k * ik_stride;
            for (0..4) |j| ikb[base + 64 + j] = @intCast(124 + ((k + j) % 5));
        }
        return .{ .device = device, .q = q, .qs = qs, .w = w, .ik = ik, .ref_s = ref_s, .dec_s = dec_s, .keys = keys, .ik_stride = ik_stride };
    }

    fn deinit(self: *DecRig) void {
        self.q.deinit();
        self.qs.deinit();
        self.w.deinit();
        self.ik.deinit();
        self.ref_s.deinit();
        self.dec_s.deinit();
    }

    fn callFor(self: *const DecRig, rows: u32, chunk: u32) ix.Call {
        return .{ .rows = rows, .keys = self.keys, .start = self.keys, .ratio = 1, .chunk = chunk, .ik_stride = self.ik_stride };
    }

    fn encodeScalar(self: *const DecRig, pipes: *const ix.Pipelines, e: mtl.ComputeEncoder, rows: u32, chunk: u32) void {
        const ch = if (chunk != 0) chunk else ix.decChunkOf(rows, self.keys);
        const args = DecArgs{ .rows = rows, .keys = self.keys, .start = self.keys, .ratio = 1, .chunk = ch, .out_stride = self.keys, .w_stride = 32, .ik_stride = self.ik_stride, .mask_stride = 0, .w_scale = 0x1p-6 };
        e.setPipeline(pipes.dec);
        for ([_]ix.Ref{ ref(self.q), ref(self.qs), ref(self.w), ref(self.ik), ref(self.dec_s), ref(self.dec_s) }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setValue(args, 6);
        e.dispatchGroups(mtl.Size.of((self.keys + ch - 1) / ch, rows, 1), mtl.Size.of(256, 1, 1));
    }

    fn runPair(self: *const DecRig, pipes: *const ix.Pipelines, queue: mtl.Queue, rows: u32, chunk: u32) !void {
        const pass = fixture.Pass.begin(queue);
        try ix.encode(pipes, pass.e, ref(self.q), ref(self.qs), ref(self.w), ref(self.ik), ref(self.ref_s), ref(self.ref_s), self.callFor(rows, 0));
        pass.e.barrier();
        self.encodeScalar(pipes, pass.e, rows, chunk);
        try fixture.Pass.finish(pass);
    }

    fn check(self: *const DecRig, rows: u32) !f32 {
        const n = @as(usize, rows) * self.keys;
        const a = f32s(self.ref_s, n);
        const b = f32s(self.dec_s, n);
        var max_diff: f32 = 0;
        for (a, b) |x, y| {
            if (!std.math.isNan(x) and !std.math.isNan(y)) max_diff = @max(max_diff, @abs(x - y));
        }
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
        try testing.expectEqual(@as(f32, 0), max_diff);
        return max_diff;
    }
};

test "dsv41 metal index longctx: decChunkOf decode matches prompt scores bit for bit" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try ix.Pipelines.load(device);
    defer pipes.deinit();
    try testing.expectEqual(@as(u32, 1024), ix.decChunkOf(1, 1048576));
    try testing.expectEqual(@as(u32, 512), ix.decChunkOf(1, 262144));
    try testing.expectEqual(@as(u32, 32), ix.decChunkOf(1, 32));
    const keys_list = [_]u32{ 1024, 16384, 65536, 131072, 262144, 1048576 };
    const rows_list = [_]u32{ 1, 2, 4, 8 };
    var max_diff: f32 = 0;
    var cases: usize = 0;
    for (keys_list) |keys| {
        var rig = try DecRig.init(device, keys, 68, 8);
        defer rig.deinit();
        for (rows_list) |rows| {
            try rig.runPair(&pipes, queue, rows, 0);
            max_diff = @max(max_diff, try rig.check(rows));
            cases += 1;
        }
    }
    var mis = try DecRig.init(device, 4096, 69, 2);
    defer mis.deinit();
    try mis.runPair(&pipes, queue, 2, 0);
    max_diff = @max(max_diff, try mis.check(2));
    cases += 1;
    var fixed = try DecRig.init(device, 16384, 68, 2);
    defer fixed.deinit();
    try fixed.runPair(&pipes, queue, 2, 32);
    max_diff = @max(max_diff, try fixed.check(2));
    cases += 1;
    std.debug.print("PASS dsv41 metal index longctx: scalar dec == MMA scores bit for bit over {d} cases (keys up to 1048576, rows 1/2/4/8), max abs diff {d:.1}\n", .{ cases, max_diff });
}

fn median(samples: []f64) f64 {
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    return samples[samples.len / 2];
}

test "dsv41 metal index longctx: isolated GPU timing old vs dynamic decode and single vs parallel topk" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try ix.Pipelines.load(device);
    defer pipes.deinit();
    const ref_pipe = try ix.loadTopk512(device);
    defer ref_pipe.deinit();
    const widths = [_]usize{ 262144, 1048576 };
    const rows_list = [_]usize{ 1, 4, 8 };
    for (widths) |width| {
        const scratch_bytes = width / 2;
        const parts: usize = ix.topkParts(@intCast(width), scratch_bytes);
        const max_rows = 8;
        const scores = try device.buffer(max_rows * width * 4, mtl.ResourceOptions.shared);
        defer scores.deinit();
        const vis = try device.buffer(max_rows * 4, mtl.ResourceOptions.shared);
        defer vis.deinit();
        const ref_out = try device.buffer(max_rows * 512 * 4, mtl.ResourceOptions.shared);
        defer ref_out.deinit();
        const par_out = try device.buffer(max_rows * 512 * 4, mtl.ResourceOptions.shared);
        defer par_out.deinit();
        const stage = try device.buffer(max_rows * parts * 512 * 4, mtl.ResourceOptions.shared);
        defer stage.deinit();
        for (0..max_rows) |r| {
            fillRepeat(f32s(scores, max_rows * width)[r * width ..][0..width], &[_]f32{ 1.5, 2.0, 1.5, 0.5, 3.0, 1.5, -1.0, 0.0 });
            i32s(vis, max_rows)[r] = @intCast(width);
        }
        for (rows_list) |rows| {
            const f_rows: u32 = @intCast(rows);
            const reps: usize = if (width >= 1048576) 1 else 2;
            var single_samples: [3]f64 = undefined;
            for (&single_samples) |*out| {
                const t0 = std.Io.Clock.awake.now(testing.io);
                const pass = fixture.Pass.begin(queue);
                for (0..reps) |_| {
                    topkSingle(ref_pipe, pass.e, scores, vis, ref_out, f_rows, @intCast(width));
                    pass.e.barrier();
                }
                try fixture.Pass.finish(pass);
                const ns: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(testing.io)).toNanoseconds());
                out.* = ns / 1000.0 / @as(f64, @floatFromInt(reps));
            }
            var parallel_samples: [3]f64 = undefined;
            for (&parallel_samples) |*out| {
                const t0 = std.Io.Clock.awake.now(testing.io);
                const pass = fixture.Pass.begin(queue);
                for (0..reps) |_| {
                    ix.encodeTopk512Parallel(&pipes, ref_pipe, pass.e, ref(scores), ref(vis), ref(par_out), ref(stage), f_rows, @intCast(width), scratch_bytes);
                    pass.e.barrier();
                }
                try fixture.Pass.finish(pass);
                const ns: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(testing.io)).toNanoseconds());
                out.* = ns / 1000.0 / @as(f64, @floatFromInt(reps));
            }
            const single = median(&single_samples);
            const parallel = median(&parallel_samples);
            try testing.expectEqualSlices(i32, i32s(ref_out, rows * 512), i32s(par_out, rows * 512));
            std.debug.print("TIME dsv41 topk512 width {d} rows {d} parts {d}: single {d:.1} us, parallel {d:.1} us, speedup {d:.2}x\n", .{ width, rows, parts, single, parallel, single / parallel });
        }
    }
    const keys_list = [_]u32{ 262144, 1048576 };
    for (keys_list) |keys| {
        var rig = try DecRig.init(device, keys, 68, 8);
        defer rig.deinit();
        for (rows_list) |rows| {
            const f_rows: u32 = @intCast(rows);
            const reps: usize = if (keys >= 1048576 and rows >= 4) 1 else 2;
            var old_samples: [3]f64 = undefined;
            for (&old_samples) |*out| {
                const t0 = std.Io.Clock.awake.now(testing.io);
                const pass = fixture.Pass.begin(queue);
                for (0..reps) |_| {
                    rig.encodeScalar(&pipes, pass.e, f_rows, 32);
                    pass.e.barrier();
                }
                try fixture.Pass.finish(pass);
                const ns: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(testing.io)).toNanoseconds());
                out.* = ns / 1000.0 / @as(f64, @floatFromInt(reps));
            }
            var new_samples: [3]f64 = undefined;
            for (&new_samples) |*out| {
                const t0 = std.Io.Clock.awake.now(testing.io);
                const pass = fixture.Pass.begin(queue);
                for (0..reps) |_| {
                    rig.encodeScalar(&pipes, pass.e, f_rows, 0);
                    pass.e.barrier();
                }
                try fixture.Pass.finish(pass);
                const ns: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(testing.io)).toNanoseconds());
                out.* = ns / 1000.0 / @as(f64, @floatFromInt(reps));
            }
            const old = median(&old_samples);
            const new = median(&new_samples);
            std.debug.print("TIME dsv41 ix scores_dec keys {d} rows {d}: chunk32 {d:.1} us, decChunkOf {d:.1} us ({d} keys), speedup {d:.2}x\n", .{ keys, rows, old, new, ix.decChunkOf(f_rows, keys), old / new });
        }
    }
    const mma_rows = [_]usize{ 1, 2, 4, 8 };
    for (keys_list) |keys| {
        var rig = try DecRig.init(device, keys, 68, 8);
        defer rig.deinit();
        for (mma_rows) |rows| {
            const f_rows: u32 = @intCast(rows);
            const reps: usize = if (keys >= 1048576 and rows >= 4) 1 else 2;
            var dec_samples: [3]f64 = undefined;
            for (&dec_samples) |*out| {
                const t0 = std.Io.Clock.awake.now(testing.io);
                const pass = fixture.Pass.begin(queue);
                for (0..reps) |_| {
                    rig.encodeScalar(&pipes, pass.e, f_rows, 0);
                    pass.e.barrier();
                }
                try fixture.Pass.finish(pass);
                const ns: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(testing.io)).toNanoseconds());
                out.* = ns / 1000.0 / @as(f64, @floatFromInt(reps));
            }
            var mma_samples: [3]f64 = undefined;
            for (&mma_samples) |*out| {
                const t0 = std.Io.Clock.awake.now(testing.io);
                const pass = fixture.Pass.begin(queue);
                for (0..reps) |_| {
                    try ix.encode(&pipes, pass.e, ref(rig.q), ref(rig.qs), ref(rig.w), ref(rig.ik), ref(rig.ref_s), ref(rig.ref_s), rig.callFor(f_rows, 0));
                    pass.e.barrier();
                }
                try fixture.Pass.finish(pass);
                const ns: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(testing.io)).toNanoseconds());
                out.* = ns / 1000.0 / @as(f64, @floatFromInt(reps));
            }
            const dec = median(&dec_samples);
            const mma = median(&mma_samples);
            std.debug.print("TIME dsv41 ix scores MMA vs dec keys {d} rows {d}: dec {d:.1} us, p.score {d:.1} us, dec/MMA {d:.2}x\n", .{ keys, rows, dec, mma, dec / mma });
        }
    }
}

const R1Bench = struct {
    pipes: *const ix.Pipelines,
    q: ix.Ref,
    qs: ix.Ref,
    w: ix.Ref,
    ik: ix.Ref,
    scalar_s: ix.Ref,
    new_s: ix.Ref,
    cm: ix.Ref,
    call: ix.Call,

    fn scalar(self: R1Bench, e: mtl.ComputeEncoder) void {
        const ch = if (self.call.chunk != 0) self.call.chunk else ix.decChunkOf(self.call.rows, self.call.keys);
        const args = DecArgs{ .rows = self.call.rows, .keys = self.call.keys, .start = self.call.start, .ratio = self.call.ratio, .chunk = ch, .out_stride = self.call.keys, .w_stride = self.call.w_stride, .ik_stride = self.call.ik_stride, .mask_stride = self.call.mask_stride, .w_scale = self.call.w_scale };
        e.setPipeline(self.pipes.dec);
        for ([_]ix.Ref{ self.q, self.qs, self.w, self.ik, self.scalar_s, self.cm }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setValue(args, 6);
        e.dispatchGroups(mtl.Size.of((self.call.keys + ch - 1) / ch, self.call.rows, 1), mtl.Size.of(256, 1, 1));
    }

    fn r1(self: R1Bench, e: mtl.ComputeEncoder) void {
        ix.encodeDecode(self.pipes, e, self.q, self.qs, self.w, self.ik, self.new_s, self.cm, self.call) catch @panic("r1 encodeDecode");
    }
};

fn benchR1(io: std.Io, queue: mtl.Queue, reps: usize, comptime launch: anytype, ctx: anytype) !f64 {
    var samples: [3]f64 = undefined;
    for (&samples) |*out| {
        const t0 = std.Io.Clock.awake.now(io);
        const pass = fixture.Pass.begin(queue);
        for (0..reps) |_| launch(ctx, pass.e);
        try fixture.Pass.finish(pass);
        const ns: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());
        out.* = ns / 1000.0 / @as(f64, @floatFromInt(reps));
    }
    return median(&samples);
}

test "dsv41 metal index longctx: r=1 key-major MMA decode matches scalar and top-512" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try ix.Pipelines.load(device);
    defer pipes.deinit();
    const ref_pipe = try ix.loadTopk512(device);
    defer ref_pipe.deinit();
    const cases = [_]struct { keys: u32, stride: u32, masked: bool, chunk: u32 }{
        .{ .keys = 16384, .stride = 68, .masked = false, .chunk = 0 },
        .{ .keys = 16384, .stride = 68, .masked = true, .chunk = 0 },
        .{ .keys = 65536, .stride = 68, .masked = false, .chunk = 0 },
        .{ .keys = 65536, .stride = 68, .masked = true, .chunk = 0 },
        .{ .keys = 262144, .stride = 68, .masked = false, .chunk = 0 },
        .{ .keys = 262144, .stride = 68, .masked = true, .chunk = 0 },
        .{ .keys = 1048576, .stride = 68, .masked = false, .chunk = 0 },
        .{ .keys = 1048576, .stride = 68, .masked = true, .chunk = 0 },
        .{ .keys = 16391, .stride = 69, .masked = true, .chunk = 32 },
    };
    for (cases) |cs| {
        var rig = try DecRig.init(device, cs.keys, cs.stride, 1);
        defer rig.deinit();
        const blocks: u32 = (cs.keys + 7) / 8;
        const cm = if (cs.masked) try device.buffer(blocks, mtl.ResourceOptions.shared) else null;
        defer if (cm) |b| b.deinit();
        if (cm) |b| {
            for (bytesOf(b, blocks), 0..) |*x, i| x.* = @intFromBool((i % 3) != 0);
        }
        const call: ix.Call = .{ .rows = 1, .keys = cs.keys, .start = cs.keys, .ratio = 1, .chunk = cs.chunk, .ik_stride = cs.stride, .mask_stride = if (cs.masked) blocks else 0 };
        const cm_ref = if (cm) |b| ref(b) else ref(rig.ref_s);
        const bench = R1Bench{ .pipes = &pipes, .q = ref(rig.q), .qs = ref(rig.qs), .w = ref(rig.w), .ik = ref(rig.ik), .scalar_s = ref(rig.ref_s), .new_s = ref(rig.dec_s), .cm = cm_ref, .call = call };
        const pass = fixture.Pass.begin(queue);
        bench.scalar(pass.e);
        bench.r1(pass.e);
        pass.e.barrier();
        try fixture.Pass.finish(pass);
        const want = f32s(rig.ref_s, cs.keys);
        const got = f32s(rig.dec_s, cs.keys);
        var max_abs: f32 = 0;
        var max_ulp: u32 = 0;
        for (want, got) |x, y| {
            if (std.math.isNan(x) or std.math.isNan(y)) continue;
            max_abs = @max(max_abs, @abs(x - y));
            const ux: u32 = @bitCast(x);
            const uy: u32 = @bitCast(y);
            max_ulp = @max(max_ulp, if (ux > uy) ux - uy else uy - ux);
        }
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
        const vis = try device.buffer(4, mtl.ResourceOptions.shared);
        defer vis.deinit();
        i32s(vis, 1)[0] = @intCast(cs.keys);
        const sel_want = try device.buffer(512 * 4, mtl.ResourceOptions.shared);
        defer sel_want.deinit();
        const sel_got = try device.buffer(512 * 4, mtl.ResourceOptions.shared);
        defer sel_got.deinit();
        const topk = fixture.Pass.begin(queue);
        topkSingle(ref_pipe, topk.e, rig.ref_s, vis, sel_want, 1, cs.keys);
        topkSingle(ref_pipe, topk.e, rig.dec_s, vis, sel_got, 1, cs.keys);
        try fixture.Pass.finish(topk);
        try testing.expectEqualSlices(i32, i32s(sel_want, 512), i32s(sel_got, 512));
        const reps: usize = if (cs.keys >= 1048576) 1 else 2;
        const old = try benchR1(testing.io, queue, reps, R1Bench.scalar, bench);
        const new = try benchR1(testing.io, queue, reps, R1Bench.r1, bench);
        std.debug.print("TIME dsv41 ix dec r1 keys {d} stride {d} masked {any} chunk {d}: scalar {d:.1} us, r1 {d:.1} us, speedup {d:.2}x\n", .{ cs.keys, cs.stride, cs.masked, cs.chunk, old, new, old / new });
        std.debug.print("PASS dsv41 ix dec r1 keys {d} masked {any}: max_abs {d:.1}, max_ulp {d}, top-512 512/512 exact\n", .{ cs.keys, cs.masked, max_abs, max_ulp });
    }
}

test {
    _ = @import("index_longctx_ext_test.zig");
}
