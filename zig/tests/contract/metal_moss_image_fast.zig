//! MOSS-Image fused and NAX GEMM Metal contracts: mi_situ_v4, mi_gate_add_norm and mi_nax_gemm.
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
const kat = mi.kat;

const norm_why = "a bf16 output follows the sum of squares as ss^-1/2: a bf16 sum's error is a few output ulps";

fn normDepth(s: c.Shape) usize {
    return (s.k + 255) / 256 + 10;
}

fn gemmDepth(s: c.Shape) usize {
    return s.k;
}

// --- mi_situ_v4: vectorized bfloat4 situ, bit-exact to mi_situ -----------------------------------------------

pub const SituV4 = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    halves: bool,
    name: []const u8,
    shape: c.Shape = undefined,
    h: []u16 = &.{},
    gv: []u16 = &.{},
    ins: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    ends: Ends,

    pub fn spec(name: []const u8, halves: bool) c.Spec {
        return .{
            .name = name,
            .accum = .none,
            .depth = mi.noSums,
            .ops = 2 * (mi.exp_ulps + 2 * mi.tanh_ulps + mi.div_ulps) + 4,
            .mids = 8,
            .out = .bf16,
            .tiles = .{ .{}, .{ .size = 256, .step = 4, .min = 4 }, .{} },
            .served = if (halves)
                &.{ .{ .rows = 64, .n = cfg.ffn, .k = 1 }, .{ .rows = 10, .n = 1024, .k = 1 } }
            else
                &.{ .{ .rows = 63, .n = cfg.ffn, .k = 1 }, .{ .rows = 10, .n = 1024, .k = 1 } },
        };
    }

    pub fn deinit(t: *SituV4) void {
        t.free();
        t.ends.deinit();
        t.rig.deinit();
    }
    fn free(t: *SituV4) void {
        t.a.free(t.h);
        t.a.free(t.gv);
        t.h = &.{};
        t.gv = &.{};
    }
    pub fn kernel(t: *SituV4, control: ?g.Gate) g.Kernel {
        return .{ .spec = spec(t.name, t.halves), .ctx = t, .vt = &vt, .control = control };
    }
    const vt = g.hooks(SituV4);

    pub fn prepare(t: *SituV4, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 4 != 0) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        const n = shape.rows * shape.n;
        t.h = try t.a.alloc(u16, n);
        t.gv = try t.a.alloc(u16, n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        mi.randomBf16(rng, t.h, -80, 80);
        mi.randomBf16(rng, t.gv, -24, 24);
        if (fill == .nonfinite) {
            for ([_]usize{ 0, 1, 2 }, [_]u16{ mi.nan16, mi.inf16, mi.ninf16 }) |p, v| {
                t.h[(p * 7) % n] = v;
                t.gv[(p * 11 + 3) % n] = v;
            }
        }
        if (t.halves) {
            const both = try t.a.alloc(u16, 2 * n);
            defer t.a.free(both);
            for (0..shape.rows) |r| {
                @memcpy(both[2 * r * shape.n ..][0..shape.n], t.h[r * shape.n ..][0..shape.n]);
                @memcpy(both[(2 * r + 1) * shape.n ..][0..shape.n], t.gv[r * shape.n ..][0..shape.n]);
            }
            t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(both));
        } else {
            t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.h));
            t.ins[1] = try t.rig.input(std.mem.sliceAsBytes(t.gv));
        }
        t.out = try t.rig.output(n * 2);
        return true;
    }

    pub fn run(t: *SituV4) !void {
        const p = t.rig.begin();
        const w = t.shape.n;
        const gate = if (t.halves) kat(t.ins[0], w * 2) else kref(t.ins[1]);
        ks.situV4(p.e, t.pipe, kref(t.ins[0]), gate, kref(t.out), t.shape.rows, w, if (t.halves) 2 * w else w);
        try t.rig.finish(p);
    }

    pub fn count(t: *SituV4) usize {
        return t.shape.rows * t.shape.n;
    }

    pub fn reference(t: *SituV4, want: []f64, mag: []f64) !void {
        try t.ends.size(t.count());
        const fifth: f64 = @as(f32, 1.0 / 25.0);
        for (t.h, t.gv, 0..) |hb, gb, i| {
            const h: f64 = c.fromBf16(hb);
            const gv: f64 = c.fromBf16(gb);
            const sig = bf(1 / (1 + @exp(-gv)));
            const left = bf(bf(4 * bf(mi.tanh(bf(gv * 0.25)))) * sig);
            const right = bf(25 * bf(mi.tanh(bf(h * fifth))));
            const sr = Range.of(@exp(-gv)).fp32(mi.exp_ulps).add(Range.of(1)).fp32(0.5).recip().fp32(mi.div_ulps).bf16();
            const lr = Range.of(gv * 0.25).fp32(0.5).bf16().up(mi.tanh).fp32(mi.tanh_ulps).bf16().mul(Range.of(4)).fp32(0.5).bf16().mul(sr).fp32(0.5).bf16();
            const rr = Range.of(h * fifth).fp32(0.5).bf16().up(mi.tanh).fp32(mi.tanh_ulps).bf16().mul(Range.of(25)).fp32(0.5).bf16();
            t.ends.put(want, mag, i, bf(left * right), lr.mul(rr).fp32(0.5).bf16());
        }
    }
    pub fn bounds(t: *SituV4, want: []const f64, _: []const f64, allow: []f64) !void {
        t.ends.bounds(want, allow);
    }
    pub fn intervals(t: *SituV4, low: []f64, high: []f64) !void {
        t.ends.intervals(low, high);
    }
};

// --- mi_gate_add_norm: fused in-place x += g * y and RMSNorm (+ optional modulation) into xn -----------------

pub const GateAddNorm = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    modulated: bool,
    name: []const u8,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    old: []u16 = &.{},
    y: []u16 = &.{},
    gv: []u16 = &.{},
    v: []u16 = &.{},
    ins: [5]rig_.Ref = undefined,
    outs: [2]rig_.Ref = undefined,
    ends: Ends,

    pub fn spec(name: []const u8, modulated: bool) c.Spec {
        return .{
            .name = name,
            .accum = .f32,
            .depth = normDepth,
            .ops = 2 * (mi.div_ulps + mi.rsqrt_ulps) + 2,
            .mids = if (modulated) 4 else 2,
            .out = .bf16,
            .in_place = true,
            .tiles = .{ .{}, .{}, .{ .size = 256, .step = 4, .min = 4 } },
            .served = &.{ .{ .rows = 64, .n = cfg.hidden, .k = cfg.hidden }, .{ .rows = 10, .n = cfg.hidden, .k = cfg.hidden } },
            .sums = .{ .bf16 = 0, .why = norm_why },
        };
    }

    pub fn deinit(t: *GateAddNorm) void {
        t.free();
        t.ends.deinit();
        t.rig.deinit();
    }
    fn free(t: *GateAddNorm) void {
        for ([_]*[]u16{ &t.old, &t.y, &t.gv, &t.v }) |s| {
            t.a.free(s.*);
            s.* = &.{};
        }
    }
    pub fn kernel(t: *GateAddNorm, control: ?g.Gate) g.Kernel {
        return .{ .spec = spec(t.name, t.modulated), .ctx = t, .vt = &vt, .control = control };
    }
    const vt = blk: {
        var hooks = g.hooks(GateAddNorm);
        hooks.overlap = overlap;
        break :blk hooks;
    };
    fn overlap(_: *anyopaque) bool {
        return true;
    }

    pub fn prepare(t: *GateAddNorm, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k == 0 or shape.k % 4 != 0 or shape.k > cfg.hidden) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        t.fill = fill;
        const k = shape.k;
        const n = shape.rows * k;
        t.old = try t.a.alloc(u16, n);
        t.y = try t.a.alloc(u16, n);
        t.gv = try t.a.alloc(u16, k);
        t.v = try t.a.alloc(u16, 3 * k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (fill == .stress) {
            mi.integers(rng, t.old, 24);
            mi.integers(rng, t.y, 8);
            @memset(t.gv, c.toBf16(1.0));
        } else {
            mi.randomBf16(rng, t.old, -3, 3);
            mi.randomBf16(rng, t.y, -2, 2);
            mi.randomBf16(rng, t.gv, -1.5, 1.5);
        }
        mi.randomBf16(rng, t.v[0..k], 0.25, 2);
        mi.randomBf16(rng, t.v[k .. 2 * k], 0.5, 1.5);
        mi.randomBf16(rng, t.v[2 * k ..], -1, 1);
        if (fill == .nonfinite) {
            const at = [_][2]usize{ .{ 0, k / 3 }, .{ 1, k / 2 }, .{ 2, k - 1 }, .{ 3, 0 }, .{ 3, k - 1 } };
            for (at, [_]u16{ mi.nan16, mi.inf16, mi.ninf16, mi.inf16, mi.ninf16 }) |p, val| if (p[0] < shape.rows) {
                t.old[p[0] * k + p[1]] = val;
            };
            if (k > 7) {
                t.v[5] = mi.nan16;
                t.v[k + 6] = mi.inf16;
                t.v[2 * k + 7] = mi.ninf16;
            }
        }
        t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.y));
        t.ins[1] = try t.rig.input(std.mem.sliceAsBytes(t.gv));
        for (0..3) |i| t.ins[2 + i] = try t.rig.input(std.mem.sliceAsBytes(t.v[i * k ..][0..k]));
        t.outs[0] = try t.rig.output(n * 2);
        t.outs[1] = try t.rig.output(n * 2);
        return true;
    }

    pub fn run(t: *GateAddNorm) !void {
        const n = t.shape.rows * t.shape.k;
        @memcpy(t.rig.bytes(t.outs[0], n * 2), std.mem.sliceAsBytes(t.old));
        const p = t.rig.begin();
        ks.gateAddNorm(p.e, t.pipe, kref(t.outs[0]), kref(t.ins[0]), kref(t.ins[1]), kref(t.ins[2]), kref(t.ins[3]), kref(t.ins[4]), kref(t.outs[1]), t.shape.rows, t.shape.k, cfg.eps, t.modulated);
        try t.rig.finish(p);
    }

    pub fn count(t: *GateAddNorm) usize {
        return 2 * t.shape.rows * t.shape.k;
    }

    fn computeRow(t: *GateAddNorm, ends: *Ends, r: usize, xv: []const u16, ss: f64, ssr: Range, want: []f64, mag: []f64) void {
        const k = t.shape.k;
        const base_xn = t.shape.rows * k + r * k;
        const inv = mi.invNorm(ss, ssr, @floatFromInt(k));
        for (0..k) |j| {
            const x: f64 = c.fromBf16(xv[j]);
            const w: f64 = c.fromBf16(t.v[j]);
            var y = bf(bf(x * inv.inv) * w);
            var yr = Range.of(x).mul(inv.r).fp32(0.5).bf16().mul(Range.of(w)).fp32(0.5).bf16();
            if (t.modulated) {
                const s: f64 = c.fromBf16(t.v[k + j]);
                const b: f64 = c.fromBf16(t.v[2 * k + j]);
                y = bf(bf(y * s) + b);
                yr = yr.mul(Range.of(s)).fp32(0.5).bf16().add(Range.of(b)).fp32(0.5).bf16();
            }
            ends.put(want, mag, base_xn + j, y, yr);
        }
    }

    pub fn reference(t: *GateAddNorm, want: []f64, mag: []f64) !void {
        try t.ends.size(t.count());
        const k = t.shape.k;
        const xv = try t.a.alloc(u16, k);
        defer t.a.free(xv);
        for (0..t.shape.rows) |r| {
            for (0..k) |j| {
                const idx = r * k + j;
                const x0: f64 = c.fromBf16(t.old[idx]);
                const y0: f64 = c.fromBf16(t.y[idx]);
                const g0: f64 = c.fromBf16(t.gv[j]);
                const v = bf(x0 + bf(g0 * y0));
                const vr = Range.of(g0 * y0).fp32(0.5).bf16().add(Range.of(x0)).fp32(0.5).bf16();
                t.ends.put(want, mag, idx, v, vr);
                xv[j] = c.toBf16(@floatCast(v));
            }
            const s = mi.squares(xv, normDepth(t.shape), t.fill == .stress);
            t.computeRow(&t.ends, r, xv, s.ss, s.r, want, mag);
        }
    }
    pub fn bounds(t: *GateAddNorm, want: []const f64, _: []const f64, allow: []f64) !void {
        t.ends.bounds(want, allow);
    }
    pub fn intervals(t: *GateAddNorm, low: []f64, high: []f64) !void {
        t.ends.intervals(low, high);
    }

    pub fn simulate(t: *GateAddNorm, acc: c.Accum, order: g.Order, out: []f64) !void {
        const k = t.shape.k;
        const xv = try t.a.alloc(u16, k);
        defer t.a.free(xv);
        const terms = try t.a.alloc(f64, k);
        defer t.a.free(terms);
        const mag = try t.a.alloc(f64, out.len);
        defer t.a.free(mag);
        var scratch: Ends = .{ .a = t.a };
        defer scratch.deinit();
        try scratch.size(t.count());
        for (0..t.shape.rows) |r| {
            for (0..k) |j| {
                const idx = r * k + j;
                const v = bf(c.fromBf16(t.old[idx]) + bf(c.fromBf16(t.gv[j]) * c.fromBf16(t.y[idx])));
                scratch.put(out, mag, idx, v, Range.of(v));
                xv[j] = c.toBf16(@floatCast(v));
                const f: f64 = c.fromBf16(xv[j]);
                terms[j] = f * f;
            }
            const ss = contract.rows.sumIn(acc, order, terms);
            t.computeRow(&scratch, r, xv, ss, Range.of(ss), out, mag);
        }
    }
};

// --- mi_nax_gemm: Metal 4 tensor_ops matmul2d BF16 GEMM (BM=64, BN=128) --------------------------------------

pub const NaxGemm = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    name: []const u8,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    w: []u16 = &.{},
    ins: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    pub fn spec(name: []const u8) c.Spec {
        return .{
            .name = name,
            .accum = .f32,
            .depth = gemmDepth,
            .ops = 1,
            .out = .bf16,
            .tiles = .{ .{ .size = 64, .step = 1, .min = 1 }, .{ .size = 128, .step = 1, .min = 1 }, .{ .size = 64, .step = 16, .min = 16 } },
            .served = &.{ .{ .rows = 64, .n = 256, .k = 128 }, .{ .rows = 65, .n = 129, .k = 128 } },
        };
    }

    pub fn deinit(t: *NaxGemm) void {
        t.a.free(t.x);
        t.a.free(t.w);
        t.x = &.{};
        t.w = &.{};
        t.rig.deinit();
    }
    pub fn kernel(t: *NaxGemm, control: ?g.Gate) g.Kernel {
        return .{ .spec = spec(t.name), .ctx = t, .vt = &vt, .control = control };
    }
    const vt = g.hooks(NaxGemm);

    pub fn prepare(t: *NaxGemm, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        t.rig.reset();
        t.a.free(t.x);
        t.a.free(t.w);
        t.shape = shape;
        t.x = try t.a.alloc(u16, shape.rows * shape.k);
        t.w = try t.a.alloc(u16, shape.n * shape.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (fill == .stress) {
            // Products of +-65536 cancel to +1: exact in fp32, overflow fp16, drop +1 in bf16 in every order.
            const half = shape.k / 2;
            for (0..shape.rows) |r| for (0..shape.k) |j| {
                t.x[r * shape.k + j] = c.toBf16(if (j == 1) 1.0 else 256.0);
            };
            for (0..shape.n) |col| for (0..shape.k) |j| {
                const v: f32 = if (j == 1) 1.0 else if (j == half) 0.0 else if (j < half) 256.0 else -256.0;
                t.w[col * shape.k + j] = c.toBf16(v);
            };
        } else {
            mi.randomBf16(rng, t.x, -1, 1);
            mi.randomBf16(rng, t.w, -1, 1);
        }
        if (fill == .nonfinite) {
            t.x[0] = mi.nan16;
            if (shape.rows > 1) t.x[shape.k] = mi.inf16;
            if (shape.rows > 2) t.x[2 * shape.k] = mi.ninf16;
            if (shape.rows > 3) {
                t.x[3 * shape.k] = mi.inf16;
                t.x[3 * shape.k + 1] = mi.ninf16;
            }
        }
        t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.x));
        t.ins[1] = try t.rig.input(std.mem.sliceAsBytes(t.w));
        t.out = try t.rig.output(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(t: *NaxGemm) !void {
        const p = t.rig.begin();
        ks.naxGemm(p.e, t.pipe, kref(t.ins[0]), kref(t.ins[1]), kref(t.out), t.shape.rows, t.shape.n, t.shape.k, t.shape.n);
        try t.rig.finish(p);
    }

    pub fn count(t: *NaxGemm) usize {
        return t.shape.rows * t.shape.n;
    }

    pub fn reference(t: *NaxGemm, want: []f64, mag: []f64) !void {
        for (0..t.shape.rows) |r| for (0..t.shape.n) |col| {
            var s: f64 = 0;
            var m: f64 = 0;
            for (0..t.shape.k) |j| {
                const prod = @as(f64, c.fromBf16(t.x[r * t.shape.k + j])) * @as(f64, c.fromBf16(t.w[col * t.shape.k + j]));
                s += prod;
                m += @abs(prod);
            }
            want[r * t.shape.n + col] = s;
            mag[r * t.shape.n + col] = m;
        };
    }

    pub fn simulate(t: *NaxGemm, acc: c.Accum, order: g.Order, out: []f64) !void {
        const terms = try t.a.alloc(f64, t.shape.k);
        defer t.a.free(terms);
        for (0..t.shape.rows) |r| for (0..t.shape.n) |col| {
            for (terms, 0..) |*v, j| v.* = @as(f64, c.fromBf16(t.x[r * t.shape.k + j])) * @as(f64, c.fromBf16(t.w[col * t.shape.k + j]));
            out[r * t.shape.n + col] = contract.rows.sumIn(acc, order, terms);
        };
    }
};
