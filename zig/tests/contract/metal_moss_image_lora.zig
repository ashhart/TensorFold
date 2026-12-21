//! MOSS-Image runtime LoRA and rounding Metal contracts: mi_lora_a, mi_lora_b and mi_round_f32_bf16.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const mi = @import("metal_moss_image_common.zig");

const c = mi.c;
const g = mi.g;
const ks = mi.ks;
const cfg = mi.cfg;
const Range = mi.Range;
const Ends = mi.Ends;
const bf = mi.bf;
const kref = mi.kref;

fn loraADepth(s: c.Shape) usize {
    return (s.k + 31) / 32 + 5;
}

fn loraBDepth(s: c.Shape) usize {
    return s.k + 2;
}

// --- mi_lora_a: low [rows, rank] fp32 (+)= x [rows, k] bf16 . a [rank, k]^T bf16 -----------------------------

pub const LoraA = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    add: bool,
    name: []const u8,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    mat: []u16 = &.{},
    init_low: []f32 = &.{},
    ins: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    pub fn spec(name: []const u8, add: bool) c.Spec {
        return .{
            .name = name,
            .accum = .f32,
            .depth = loraADepth,
            .ops = if (add) 1 else 0,
            .out = .f32,
            .in_place = add,
            .tiles = .{ .{}, .{ .size = 8, .step = 1, .min = 1 }, .{ .size = 32, .step = 1, .min = 1 } },
            .served = &.{ .{ .rows = 16, .n = 16, .k = 256 }, .{ .rows = 5, .n = 9, .k = 128 } },
        };
    }

    pub fn deinit(t: *LoraA) void {
        t.free();
        t.rig.deinit();
    }
    fn free(t: *LoraA) void {
        t.a.free(t.x);
        t.a.free(t.mat);
        t.a.free(t.init_low);
        t.x = &.{};
        t.mat = &.{};
        t.init_low = &.{};
    }
    pub fn kernel(t: *LoraA, control: ?g.Gate) g.Kernel {
        return .{ .spec = spec(t.name, t.add), .ctx = t, .vt = &vt, .control = control };
    }
    const vt = blk: {
        var hooks = g.hooks(LoraA);
        hooks.overlap = overlap;
        break :blk hooks;
    };
    fn overlap(ctx: *anyopaque) bool {
        const t: *LoraA = @ptrCast(@alignCast(ctx));
        return t.add;
    }

    pub fn prepare(t: *LoraA, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        t.x = try t.a.alloc(u16, shape.rows * shape.k);
        t.mat = try t.a.alloc(u16, shape.n * shape.k);
        t.init_low = try t.a.alloc(f32, shape.rows * shape.n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (fill == .stress) {
            const half = shape.k / 2;
            for (0..shape.rows) |r| for (0..shape.k) |j| {
                t.x[r * shape.k + j] = c.toBf16(if (j == 1) 1.0 else 256.0);
            };
            for (0..shape.n) |r| for (0..shape.k) |j| {
                const v: f32 = if (j == 1) 1.0 else if (j == half) 0.0 else if (j < half) 256.0 else -256.0;
                t.mat[r * shape.k + j] = c.toBf16(v);
            };
            @memset(t.init_low, 0);
        } else {
            mi.randomBf16(rng, t.x, -2, 2);
            mi.randomBf16(rng, t.mat, -2, 2);
            for (t.init_low) |*v| v.* = (rng.float(f32) * 2 - 1) * 4;
        }
        if (fill == .nonfinite) {
            t.x[0] = mi.nan16;
            if (shape.rows > 1) t.x[shape.k] = mi.inf16;
            if (shape.rows > 2) t.x[2 * shape.k] = mi.ninf16;
        }
        t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.x));
        t.ins[1] = try t.rig.input(std.mem.sliceAsBytes(t.mat));
        t.out = try t.rig.output(t.init_low.len * 4);
        return true;
    }

    pub fn run(t: *LoraA) !void {
        if (t.add) @memcpy(t.rig.bytes(t.out, t.init_low.len * 4), std.mem.sliceAsBytes(t.init_low));
        const p = t.rig.begin();
        ks.loraAPipe(p.e, t.pipe, kref(t.ins[0]), kref(t.ins[1]), kref(t.out), t.shape.rows, t.shape.n, t.shape.k, t.add);
        try t.rig.finish(p);
    }

    pub fn count(t: *LoraA) usize {
        return t.shape.rows * t.shape.n;
    }

    pub fn reference(t: *LoraA, want: []f64, mag: []f64) !void {
        for (0..t.shape.rows) |r| for (0..t.shape.n) |col| {
            var s: f64 = 0;
            var m: f64 = 0;
            for (0..t.shape.k) |j| {
                const prod = @as(f64, c.fromBf16(t.x[r * t.shape.k + j])) * @as(f64, c.fromBf16(t.mat[col * t.shape.k + j]));
                s += prod;
                m += @abs(prod);
            }
            const idx = r * t.shape.n + col;
            if (t.add) {
                s += t.init_low[idx];
                m += @abs(t.init_low[idx]);
            }
            want[idx] = s;
            mag[idx] = m;
        };
    }

    pub fn simulate(t: *LoraA, acc: c.Accum, order: g.Order, out: []f64) !void {
        const terms = try t.a.alloc(f64, t.shape.k);
        defer t.a.free(terms);
        for (0..t.shape.rows) |r| for (0..t.shape.n) |col| {
            for (terms, 0..) |*v, j| {
                v.* = @as(f64, c.fromBf16(t.x[r * t.shape.k + j])) * @as(f64, c.fromBf16(t.mat[col * t.shape.k + j]));
            }
            const idx = r * t.shape.n + col;
            const tot = contract.rows.sumIn(acc, order, terms);
            out[idx] = if (t.add) tot + t.init_low[idx] else tot;
        };
    }
};

// --- mi_lora_b: sums [rows, n] fp32 += scale * low [rows, rank] fp32 . b [n, rank]^T fp32 --------------------

pub const LoraB = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    name: []const u8,
    scale: f32 = 0.75,
    shape: c.Shape = undefined,
    low: []f32 = &.{},
    bmat: []f32 = &.{},
    init_sums: []f32 = &.{},
    ins: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    pub fn spec(name: []const u8) c.Spec {
        return .{
            .name = name,
            .accum = .f32,
            .depth = loraBDepth,
            .ops = 2,
            .out = .f32,
            .in_place = true,
            .tiles = .{ .{}, .{ .size = 256, .step = 1, .min = 1 }, .{} },
            .served = &.{ .{ .rows = 16, .n = 256, .k = 64 }, .{ .rows = 5, .n = 129, .k = 16 } },
        };
    }

    pub fn deinit(t: *LoraB) void {
        t.free();
        t.rig.deinit();
    }
    fn free(t: *LoraB) void {
        t.a.free(t.low);
        t.a.free(t.bmat);
        t.a.free(t.init_sums);
        t.low = &.{};
        t.bmat = &.{};
        t.init_sums = &.{};
    }
    pub fn kernel(t: *LoraB, control: ?g.Gate) g.Kernel {
        return .{ .spec = spec(t.name), .ctx = t, .vt = &vt, .control = control };
    }
    const vt = blk: {
        var hooks = g.hooks(LoraB);
        hooks.overlap = overlap;
        break :blk hooks;
    };
    fn overlap(_: *anyopaque) bool {
        return true;
    }

    pub fn prepare(t: *LoraB, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        t.low = try t.a.alloc(f32, shape.rows * shape.k);
        t.bmat = try t.a.alloc(f32, shape.n * shape.k);
        t.init_sums = try t.a.alloc(f32, shape.rows * shape.n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (fill == .stress) {
            const half = shape.k / 2;
            for (0..shape.rows) |r| for (0..shape.k) |j| {
                t.low[r * shape.k + j] = if (j == 1) 1.0 else 256.0;
            };
            for (0..shape.n) |col| for (0..shape.k) |j| {
                t.bmat[col * shape.k + j] = if (j == 1) 1.0 else if (j == half) 0.0 else if (j < half) 256.0 else -256.0;
            };
            @memset(t.init_sums, 0);
        } else {
            for (t.low) |*v| v.* = (rng.float(f32) * 2 - 1) * 2;
            for (t.bmat) |*v| v.* = (rng.float(f32) * 2 - 1) * 2;
            for (t.init_sums) |*v| v.* = (rng.float(f32) * 2 - 1) * 8;
        }
        if (fill == .nonfinite) {
            t.low[0] = std.math.nan(f32);
            if (shape.rows > 1) t.low[shape.k] = std.math.inf(f32);
            if (shape.rows > 2) t.low[2 * shape.k] = -std.math.inf(f32);
        }
        t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.low));
        t.ins[1] = try t.rig.input(std.mem.sliceAsBytes(t.bmat));
        t.out = try t.rig.output(t.init_sums.len * 4);
        return true;
    }

    pub fn run(t: *LoraB) !void {
        @memcpy(t.rig.bytes(t.out, t.init_sums.len * 4), std.mem.sliceAsBytes(t.init_sums));
        const p = t.rig.begin();
        ks.loraBPipe(p.e, t.pipe, kref(t.ins[0]), kref(t.ins[1]), kref(t.out), t.shape.rows, t.shape.n, t.shape.k, t.scale);
        try t.rig.finish(p);
    }

    pub fn count(t: *LoraB) usize {
        return t.shape.rows * t.shape.n;
    }

    pub fn reference(t: *LoraB, want: []f64, mag: []f64) !void {
        const sc: f64 = t.scale;
        for (0..t.shape.rows) |r| for (0..t.shape.n) |col| {
            var s: f64 = 0;
            var m: f64 = 0;
            for (0..t.shape.k) |j| {
                const prod = @as(f64, t.low[r * t.shape.k + j]) * @as(f64, t.bmat[col * t.shape.k + j]);
                s += prod;
                m += @abs(prod);
            }
            const idx = r * t.shape.n + col;
            want[idx] = t.init_sums[idx] + sc * s;
            mag[idx] = @abs(t.init_sums[idx]) + @abs(sc) * m;
        };
    }

    pub fn simulate(t: *LoraB, acc: c.Accum, order: g.Order, out: []f64) !void {
        const terms = try t.a.alloc(f64, t.shape.k);
        defer t.a.free(terms);
        const sc: f64 = t.scale;
        for (0..t.shape.rows) |r| for (0..t.shape.n) |col| {
            for (terms, 0..) |*v, j| v.* = @as(f64, t.low[r * t.shape.k + j]) * @as(f64, t.bmat[col * t.shape.k + j]);
            const idx = r * t.shape.n + col;
            out[idx] = t.init_sums[idx] + sc * contract.rows.sumIn(acc, order, terms);
        };
    }
};

// --- mi_round_f32_bf16: exact single-rounding f32 -> bf16 ----------------------------------------------------

pub const RoundBf16 = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    name: []const u8,
    shape: c.Shape = undefined,
    sums: []f32 = &.{},
    ins: [1]rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    ends: Ends,

    pub fn spec(name: []const u8) c.Spec {
        return .{
            .name = name,
            .accum = .none,
            .depth = mi.noSums,
            .ops = 0,
            .out = .bf16,
            .tiles = .{ .{}, .{ .size = 256, .step = 1, .min = 1 }, .{} },
            .served = &.{ .{ .rows = 16, .n = cfg.hidden, .k = 1 }, .{ .rows = 5, .n = 129, .k = 1 } },
        };
    }

    pub fn deinit(t: *RoundBf16) void {
        t.a.free(t.sums);
        t.sums = &.{};
        t.ends.deinit();
        t.rig.deinit();
    }
    pub fn kernel(t: *RoundBf16, control: ?g.Gate) g.Kernel {
        return .{ .spec = spec(t.name), .ctx = t, .vt = &vt, .control = control };
    }
    const vt = g.hooks(RoundBf16);

    pub fn prepare(t: *RoundBf16, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0) return false;
        t.rig.reset();
        t.a.free(t.sums);
        t.shape = shape;
        const n = shape.rows * shape.n;
        t.sums = try t.a.alloc(f32, n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (t.sums) |*v| v.* = (rng.float(f32) * 2 - 1) * 32;
        if (fill == .nonfinite) {
            for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, i| t.sums[(i * 13) % n] = v;
        }
        t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.sums));
        t.out = try t.rig.output(n * 2);
        return true;
    }

    pub fn run(t: *RoundBf16) !void {
        const p = t.rig.begin();
        ks.roundBf16Pipe(p.e, t.pipe, kref(t.ins[0]), kref(t.out), t.shape.rows, t.shape.n);
        try t.rig.finish(p);
    }

    pub fn count(t: *RoundBf16) usize {
        return t.shape.rows * t.shape.n;
    }

    pub fn reference(t: *RoundBf16, want: []f64, mag: []f64) !void {
        try t.ends.size(t.count());
        for (t.sums, 0..) |s, i| t.ends.put(want, mag, i, bf(s), Range.of(s).bf16());
    }
    pub fn bounds(t: *RoundBf16, want: []const f64, _: []const f64, allow: []f64) !void {
        t.ends.bounds(want, allow);
    }
    pub fn intervals(t: *RoundBf16, low: []f64, high: []f64) !void {
        t.ends.intervals(low, high);
    }
};
