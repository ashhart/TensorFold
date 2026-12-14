//! MLX affine-quantized projections for the contract: synthetic weights and rows, float64 reference, simulated sums.
const std = @import("std");
const c = @import("contract.zig");
const rows = @import("rows.zig");
const reference_threads = @import("reference_threads.zig");

/// The formula a kernel computes: MLX's per-group s*sum(q x) + b*sum(x), or each weight s*q + b first.
pub const Form = enum { factored, dequantized };

/// Host inputs of y = x W^T: x [rows, k] bf16, codes [n, k], scales and biases [n, k / group] bf16.
pub const Affine = struct {
    a: std.mem.Allocator,
    shape: c.Shape,
    bits: u8,
    group: usize,
    form: Form = .factored,
    /// What the kernel adds to each code before its sums (affine_mm's 4-bit codes enter as q + 128): the sums' size.
    off: f64 = 0,
    x: []u16,
    codes: []u8,
    scales: []u16,
    biases: []u16,

    pub fn init(a: std.mem.Allocator, shape: c.Shape, bits: u8, group: usize) !Affine {
        if (shape.k % group != 0) return error.GroupSplitsRow;
        const x = try a.alloc(u16, shape.rows * shape.k);
        errdefer a.free(x);
        const codes = try a.alloc(u8, shape.n * shape.k);
        errdefer a.free(codes);
        const scales = try a.alloc(u16, shape.n * (shape.k / group));
        errdefer a.free(scales);
        return .{ .a = a, .shape = shape, .bits = bits, .group = group, .x = x, .codes = codes, .scales = scales, .biases = try a.alloc(u16, scales.len) };
    }

    pub fn deinit(f: Affine) void {
        f.a.free(f.x);
        f.a.free(f.codes);
        f.a.free(f.scales);
        f.a.free(f.biases);
    }

    pub fn outputs(f: Affine) usize {
        return f.shape.rows * f.shape.n;
    }

    pub fn fill(f: Affine, mode: rows.Fill, seed: u64) !void {
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const top: u32 = @as(u32, 1) << @intCast(f.bits);
        for (f.codes) |*q| q.* = @intCast(rng.uintLessThan(u32, top));
        for (f.scales) |*s| s.* = c.toBf16(rng.float(f32) * 0.02 + 0.001);
        for (f.biases) |*b| b.* = c.toBf16((rng.float(f32) - 0.66) * 0.15);
        for (f.x, 0..) |*v, i| v.* = if (i % 29 == 0) 0 else c.toBf16(rng.float(f32) * 4 - 2);
        switch (mode) {
            .random => {},
            .nonfinite => {
                const k = f.shape.k;
                const at = [_][2]usize{ .{ 0, k / 3 }, .{ 1, k / 2 }, .{ 2, k - 1 }, .{ 3, 0 }, .{ 3, k - 1 } };
                const put = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), std.math.inf(f32), -std.math.inf(f32) };
                for (at, put) |p, v| if (p[0] < f.shape.rows) {
                    f.x[p[0] * k + p[1]] = c.toBf16(v);
                };
            },
            .stress => try f.stress(rng),
        }
    }

    /// Gate 4's inputs: s 1, b -2^(bits-1); the second half mirrors the first, w negated and 8 inputs nudged by one.
    fn stress(f: Affine, rng: std.Random) !void {
        const k = f.shape.k;
        const h = k / 2;
        const half: u64 = @as(u64, 1) << @intCast(f.bits - 1);
        const top: u64 = 2 * half + @as(u64, @intFromFloat(f.off));
        const xmax: u64 = @min(255, ((1 << 24) - 1) / (top * k)); // every sum of |(q + off) x| under 2^24, x + 1 a bf16
        if (xmax == 0) return error.StressPastFp32;
        @memset(f.scales, c.toBf16(1));
        @memset(f.biases, c.toBf16(-@as(f32, @floatFromInt(half))));
        for (0..f.shape.n) |j| for (0..h) |i| {
            const q = half + 1 + rng.uintLessThan(u64, half - 1);
            f.codes[j * k + i] = @intCast(q);
            f.codes[j * k + h + i] = @intCast(2 * half - q);
        };
        for (0..f.shape.rows) |r| for (0..h) |i| {
            const v = 1 + rng.uintLessThan(u64, xmax);
            f.x[r * k + i] = c.toBf16(@floatFromInt(v));
            f.x[r * k + h + i] = c.toBf16(@floatFromInt(v + @intFromBool(i < 8)));
        };
        if (k % 2 == 1) for (0..f.shape.rows) |r| {
            f.x[r * k + k - 1] = 0;
        };
    }

    /// The codes as MLX packs them: a little-endian bit stream, k * bits / 32 words a row.
    pub fn words(f: Affine, out: []u32) void {
        if (f.bits == 4 and f.codes.len == out.len * 8) {
            const jobs_count = if (out.len >= 65536) reference_threads.count(reference_threads.maximum, out.len) else 1;
            if (jobs_count == 1) {
                packWords4(f.codes, out);
                return;
            }
            var jobs: [reference_threads.maximum]Pack4Job = undefined;
            for (jobs[0..jobs_count], 0..) |*job, worker| {
                const lo = worker * out.len / jobs_count;
                const hi = (worker + 1) * out.len / jobs_count;
                job.* = .{ .codes = f.codes[lo * 8 .. hi * 8], .out = out[lo..hi] };
            }
            reference_threads.run(Pack4Job, jobs[0..jobs_count], .normal);
            return;
        }
        @memset(out, 0);
        for (f.codes, 0..) |q, i| for (0..f.bits) |b| if (q >> @intCast(b) & 1 != 0) {
            const at = i * f.bits + b;
            out[at / 32] |= @as(u32, 1) << @intCast(at % 32);
        };
    }

    fn xv(f: Affine, r: usize, i: usize) f64 {
        return c.fromBf16(f.x[r * f.shape.k + i]);
    }

    fn sb(f: Affine, j: usize, g: usize) [2]f64 {
        const at = j * (f.shape.k / f.group) + g;
        return .{ c.fromBf16(f.scales[at]), c.fromBf16(f.biases[at]) };
    }

    /// Output (r, j) in float64 by the kernel's form, and the magnitude of the terms its sums add.
    pub fn one(f: Affine, r: usize, j: usize) [2]f64 {
        return f.oneWithRow(r, j, null);
    }

    fn oneWithRow(f: Affine, r: usize, j: usize, row_x: ?[]const f64) [2]f64 {
        const k = f.shape.k;
        var y: f64 = 0;
        var mag: f64 = 0;
        for (0..k / f.group) |g| {
            const p = f.sb(j, g);
            var qx: f64 = 0;
            var xs: f64 = 0;
            var qa: f64 = 0;
            var xa: f64 = 0;
            for (g * f.group..(g + 1) * f.group) |i| {
                const x = if (row_x) |rx| rx[i] else f.xv(r, i);
                const q: f64 = @floatFromInt(f.codes[j * k + i]);
                switch (f.form) {
                    .factored => {
                        qx += q * x;
                        xs += x;
                    },
                    .dequantized => qx += (p[0] * q + p[1]) * x,
                }
                qa += @abs((q + f.off) * x);
                xa += @abs(x);
            }
            y += if (f.form == .factored) p[0] * qx + p[1] * xs else qx;
            mag += @abs(p[0]) * qa + @abs(p[1] - f.off * p[0]) * xa;
        }
        return .{ y, mag };
    }

    pub fn reference(f: Affine, want: []f64, mag: []f64) !void {
        f.referenceParallel(want, mag, reference_threads.maximum, .normal);
    }

    fn referenceParallel(f: Affine, want: []f64, mag: []f64, requested: usize, mode: reference_threads.Mode) void {
        const jobs_count = reference_threads.count(requested, f.outputs());
        if (jobs_count == 0) return;
        var jobs: [reference_threads.maximum]ReferenceJob = undefined;
        for (jobs[0..jobs_count], 0..) |*job, worker| job.* = .{
            .f = f,
            .first = worker * f.outputs() / jobs_count,
            .end = (worker + 1) * f.outputs() / jobs_count,
            .want = want,
            .mag = mag,
        };
        reference_threads.run(ReferenceJob, jobs[0..jobs_count], mode);
    }

    pub fn referenceSerial(f: Affine, want: []f64, mag: []f64) !void {
        for (0..f.shape.rows) |r| for (0..f.shape.n) |j| {
            const o = f.one(r, j);
            want[r * f.shape.n + j] = o[0];
            mag[r * f.shape.n + j] = o[1];
        };
    }

    /// On gate 4's inputs (one scale and bias): each output as an accumulator leaves it, closest of three structures.
    pub fn simulate(f: Affine, acc: c.Accum, order: rows.Order, out: []f64) !void {
        try f.simulateParallel(acc, order, out, reference_threads.maximum, .normal);
    }

    fn simulateParallel(f: Affine, acc: c.Accum, order: rows.Order, out: []f64, requested: usize, mode: reference_threads.Mode) !void {
        const total = f.outputs();
        const jobs_count = reference_threads.count(requested, total);
        if (jobs_count == 0) return;
        const k = f.shape.k;
        const groups = k / f.group;
        const t_all = try f.a.alloc(f64, jobs_count * 2 * k);
        defer f.a.free(t_all);
        const gs_all = try f.a.alloc(f64, jobs_count * groups);
        defer f.a.free(gs_all);
        var jobs: [reference_threads.maximum]SimulateJob = undefined;
        for (jobs[0..jobs_count], 0..) |*job, worker| job.* = .{
            .f = f,
            .acc = acc,
            .order = order,
            .first = worker * total / jobs_count,
            .end = (worker + 1) * total / jobs_count,
            .out = out,
            .t = t_all[worker * 2 * k ..][0 .. 2 * k],
            .gs = gs_all[worker * groups ..][0..groups],
        };
        reference_threads.run(SimulateJob, jobs[0..jobs_count], mode);
    }

    pub fn simulateSerial(f: Affine, acc: c.Accum, order: rows.Order, out: []f64) !void {
        try f.simulateParallel(acc, order, out, 1, .normal);
    }
};

fn packWords4(codes: []const u8, out: []u32) void {
    for (out, 0..) |*word, w| {
        const s = codes[w * 8 ..][0..8];
        word.* = (@as(u32, s[0]) & 0xf) | ((@as(u32, s[1]) & 0xf) << 4) | ((@as(u32, s[2]) & 0xf) << 8) | ((@as(u32, s[3]) & 0xf) << 12) |
            ((@as(u32, s[4]) & 0xf) << 16) | ((@as(u32, s[5]) & 0xf) << 20) | ((@as(u32, s[6]) & 0xf) << 24) | ((@as(u32, s[7]) & 0xf) << 28);
    }
}

const Pack4Job = struct {
    codes: []const u8,
    out: []u32,

    pub fn run(job: *@This()) void {
        packWords4(job.codes, job.out);
    }
};

const ReferenceJob = struct {
    f: Affine,
    first: usize,
    end: usize,
    want: []f64,
    mag: []f64,

    pub fn run(job: *@This()) void {
        const k = job.f.shape.k;
        var row_buf: [8192]f64 = undefined;
        var cached_r: usize = std.math.maxInt(usize);
        for (job.first..job.end) |index| {
            const r = index / job.f.shape.n;
            const j = index % job.f.shape.n;
            const row_x: ?[]const f64 = if (k <= row_buf.len) blk: {
                if (r != cached_r) {
                    for (0..k) |i| row_buf[i] = job.f.xv(r, i);
                    cached_r = r;
                }
                break :blk row_buf[0..k];
            } else null;
            const result = job.f.oneWithRow(r, j, row_x);
            job.want[index] = result[0];
            job.mag[index] = result[1];
        }
    }
};

const SimulateJob = struct {
    f: Affine,
    acc: c.Accum,
    order: rows.Order,
    first: usize,
    end: usize,
    out: []f64,
    t: []f64,
    gs: []f64,

    pub fn run(job: *@This()) void {
        const f = job.f;
        const k = f.shape.k;
        const t = job.t;
        const gs = job.gs;
        var cached_r: usize = std.math.maxInt(usize);
        for (job.first..job.end) |index| {
            const r = index / f.shape.n;
            const j = index % f.shape.n;
            if (r != cached_r) {
                for (0..k) |i| t[k + i] = f.xv(r, i);
                cached_r = r;
            }
            const want = f.oneWithRow(r, j, t[k..][0..k])[0];
            const p = f.sb(j, 0);
            for (0..k) |i| {
                const q: f64 = @floatFromInt(f.codes[j * k + i]);
                t[i] = (q + f.off) * t[k + i];
            }
            const whole = rows.sumIn(job.acc, job.order, t[0..k]) * p[0] + rows.sumIn(job.acc, job.order, t[k..]) * (p[1] - f.off * p[0]);
            for (gs, 0..) |*y, g| {
                const pg = f.sb(j, g);
                y.* = rows.sumIn(job.acc, .sequential, t[g * f.group ..][0..f.group]) * pg[0] + rows.sumIn(job.acc, .sequential, t[k + g * f.group ..][0..f.group]) * (pg[1] - f.off * pg[0]);
            }
            const grouped = rows.sumIn(job.acc, job.order, gs);
            for (0..k) |i| t[i] = (p[0] * @as(f64, @floatFromInt(f.codes[j * k + i])) + p[1]) * t[k + i];
            const direct = rows.sumIn(job.acc, job.order, t[0..k]);
            var best = whole;
            for ([_]f64{ grouped, direct }) |v| if (!std.math.isFinite(best) or @abs(v - want) < @abs(best - want)) {
                best = v;
            };
            job.out[index] = best;
        }
    }
};

test "the stress weights: exact fp32 sums, every fp16 and bf16 structure far off" {
    const a = std.testing.allocator;
    for ([_]u8{ 2, 4, 8, 4 }, 0..) |bits, i| {
        var f = try Affine.init(a, .{ .rows = 2, .n = 8, .k = 4096 }, bits, 64);
        defer f.deinit();
        if (i == 3) f.off = 128;
        try f.fill(.stress, bits);
        var want: [16]f64 = undefined;
        var mag: [16]f64 = undefined;
        try f.reference(&want, &mag);
        var got: [16]f64 = undefined;
        for ([_]rows.Order{ .sequential, .pairwise, .strided }) |o| {
            try f.simulate(.f32, o, &got);
            try std.testing.expectEqualSlices(f64, &want, &got);
            for ([_]c.Accum{ .f16, .bf16 }) |acc| {
                try f.simulate(acc, o, &got);
                var most: f64 = 0;
                for (got, want) |g, w| most = @max(most, if (std.math.isFinite(g)) @abs(g - w) / (0x1p-8 * @abs(w) + 0x1p-133) else std.math.inf(f64));
                try std.testing.expect(most >= 100);
            }
        }
    }
}

test "MLX's bit stream: 3-bit codes cross word boundaries" {
    const a = std.testing.allocator;
    const f = try Affine.init(a, .{ .rows = 1, .n = 1, .k = 32 }, 3, 32);
    defer f.deinit();
    for (f.codes, 0..) |*q, i| q.* = @intCast(i % 8);
    var w: [3]u32 = undefined;
    f.words(&w);
    try std.testing.expectEqual(@as(u32, 0b10_001_000) | (0b011 << 9) | (0b100 << 12), w[0] & 0x7fff);
    try std.testing.expectEqual(@as(u32, 2), (w[0] >> 30) | ((w[1] & 1) << 2)); // code 10 = 2 at bits 30-32
}

fn checkParallel(f: Affine) !void {
    const a = std.testing.allocator;
    const n = f.outputs();
    const values = try a.alloc(f64, 4 * n);
    defer a.free(values);
    const want = values[0..n];
    const mag = values[n .. 2 * n];
    const got = values[2 * n .. 3 * n];
    const got_mag = values[3 * n ..];
    try f.referenceSerial(want, mag);
    for ([_]usize{ 1, 2, 4, 8 }) |workers| {
        for ([_]reference_threads.Mode{ .normal, .partial_failure, .all_failure }) |mode| {
            @memset(got, -517);
            @memset(got_mag, -519);
            f.referenceParallel(got, got_mag, workers, mode);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(mag), std.mem.sliceAsBytes(got_mag));
        }
    }
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var borrowed = f;
    borrowed.a = failing.allocator();
    try borrowed.reference(got, got_mag);
    try std.testing.expect(!failing.has_induced_failure);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(mag), std.mem.sliceAsBytes(got_mag));
}

test "affine parallel reference retains all forms bits groups offsets mutation and failure bytes" {
    const a = std.testing.allocator;
    for ([_]u8{ 2, 3, 4, 5, 6, 8 }) |bits| for ([_]Form{ .factored, .dequantized }) |form| {
        for ([_]usize{ 128, 32, 64, 32 }) |group| {
            var f = try Affine.init(a, .{ .rows = 5, .n = 7, .k = 256 }, bits, group);
            defer f.deinit();
            f.form = form;
            for ([_]f64{ 0, 128 }) |off| {
                f.off = off;
                for ([_]rows.Fill{ .random, .stress, .nonfinite }) |fill| {
                    try f.fill(fill, bits + group);
                    try checkParallel(f);
                    f.x[0] = c.toBf16(7);
                    f.scales[0] = c.toBf16(-0.5);
                    f.biases[0] = c.toBf16(0.25);
                    try checkParallel(f);
                }
            }
        }
    };
}

test "affine parallel reference preserves signed nonfinite classes and empty single row shapes" {
    const a = std.testing.allocator;
    for ([_]Form{ .factored, .dequantized }) |form| {
        var f = try Affine.init(a, .{ .rows = 3, .n = 3, .k = 128 }, 6, 64);
        defer f.deinit();
        f.form = form;
        @memset(f.x, c.toBf16(1));
        @memset(f.codes, 1);
        @memset(f.scales, c.toBf16(1));
        @memset(f.biases, 0);
        f.scales[0] = c.toBf16(std.math.inf(f32));
        f.scales[2] = c.toBf16(-std.math.inf(f32));
        f.biases[4] = c.toBf16(std.math.nan(f32));
        try checkParallel(f);
        try std.testing.expectEqual(c.Class.pos_inf, c.classOf(f.one(0, 0)[0]));
        try std.testing.expectEqual(c.Class.neg_inf, c.classOf(f.one(0, 1)[0]));
        try std.testing.expectEqual(c.Class.nan, c.classOf(f.one(0, 2)[0]));
    }
    for ([_]c.Shape{ .{ .rows = 0, .n = 3, .k = 64 }, .{ .rows = 3, .n = 0, .k = 64 }, .{ .rows = 1, .n = 7, .k = 64 } }) |shape| {
        const f = try Affine.init(a, shape, 4, 32);
        defer f.deinit();
        try f.fill(.random, 517);
        try checkParallel(f);
    }
}

test "affine parallel simulate and 4-bit word packing match serial bytes exactly" {
    const a = std.testing.allocator;
    var f = try Affine.init(a, .{ .rows = 3, .n = 11, .k = 128 }, 4, 64);
    defer f.deinit();
    try f.fill(.stress, 99);
    const serial = try a.alloc(f64, f.outputs());
    defer a.free(serial);
    const par = try a.alloc(f64, f.outputs());
    defer a.free(par);
    for ([_]rows.Order{ .sequential, .pairwise, .strided }) |order| {
        for ([_]c.Accum{ .f32, .f16, .bf16 }) |acc| {
            try f.simulateSerial(acc, order, serial);
            for ([_]reference_threads.Mode{ .normal, .partial_failure, .all_failure }) |mode| {
                @memset(par, -517);
                try f.simulateParallel(acc, order, par, 4, mode);
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(serial), std.mem.sliceAsBytes(par));
            }
        }
    }
    const got_words = try a.alloc(u32, f.codes.len / 8);
    defer a.free(got_words);
    const ref_words = try a.alloc(u32, f.codes.len / 8);
    defer a.free(ref_words);
    f.words(got_words);
    @memset(ref_words, 0);
    for (f.codes, 0..) |q, i| for (0..4) |b| if (q >> @intCast(b) & 1 != 0) {
        const at = i * 4 + b;
        ref_words[at / 32] |= @as(u32, 1) << @intCast(at % 32);
    };
    try std.testing.expectEqualSlices(u32, ref_words, got_words);
}
