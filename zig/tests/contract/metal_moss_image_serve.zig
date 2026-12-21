//! MOSS-Image GPU-resident sampler Metal contracts: mi_f32_to_bf16, mi_cfg_euler and mi_cfg_dpmpp2m.
const std = @import("std");
const mtl = @import("metal");
const rig_ = @import("rig.zig");
const mi = @import("metal_moss_image_common.zig");

const c = mi.c;
const g = mi.g;
const ks = mi.ks;
const Range = mi.Range;
const Ends = mi.Ends;
const bf = mi.bf;
const kref = mi.kref;

// --- mi_f32_to_bf16: vectorized f32 -> bf16 cast -------------------------------------------------------------

pub const F32ToBf16 = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    name: []const u8,
    shape: c.Shape = undefined,
    src: []f32 = &.{},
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
            .tiles = .{ .{}, .{ .size = 256, .step = 4, .min = 4 }, .{} },
            .served = &.{ .{ .rows = 16, .n = 128, .k = 1 }, .{ .rows = 5, .n = 260, .k = 1 } },
        };
    }

    pub fn deinit(t: *F32ToBf16) void {
        t.a.free(t.src);
        t.src = &.{};
        t.ends.deinit();
        t.rig.deinit();
    }
    pub fn kernel(t: *F32ToBf16, control: ?g.Gate) g.Kernel {
        return .{ .spec = spec(t.name), .ctx = t, .vt = &vt, .control = control };
    }
    const vt = g.hooks(F32ToBf16);

    pub fn prepare(t: *F32ToBf16, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const n = shape.rows * shape.n;
        if (n == 0 or n % 4 != 0) return false;
        t.rig.reset();
        t.a.free(t.src);
        t.shape = shape;
        t.src = try t.a.alloc(f32, n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (t.src) |*v| v.* = (rng.float(f32) * 2 - 1) * 16;
        if (fill == .nonfinite) {
            for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, i| t.src[(i * 11) % n] = v;
        }
        t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.src));
        t.out = try t.rig.output(n * 2);
        return true;
    }

    pub fn run(t: *F32ToBf16) !void {
        const p = t.rig.begin();
        ks.f32ToBf16Pipe(p.e, t.pipe, kref(t.ins[0]), kref(t.out), t.count());
        try t.rig.finish(p);
    }

    pub fn count(t: *F32ToBf16) usize {
        return t.shape.rows * t.shape.n;
    }

    pub fn reference(t: *F32ToBf16, want: []f64, mag: []f64) !void {
        try t.ends.size(t.count());
        for (t.src, 0..) |v, i| t.ends.put(want, mag, i, bf(v), Range.of(v).bf16());
    }
    pub fn bounds(t: *F32ToBf16, want: []const f64, _: []const f64, allow: []f64) !void {
        t.ends.bounds(want, allow);
    }
    pub fn intervals(t: *F32ToBf16, low: []f64, high: []f64) !void {
        t.ends.intervals(low, high);
    }
};

// --- mi_cfg_euler: GPU-resident CFG + Euler latent update with optional clean preview ------------------------

pub const CfgEuler = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    guidance: f32,
    write_preview: bool,
    name: []const u8,
    dt: f32 = -0.125,
    sigma_next: f32 = 0.625,
    shape: c.Shape = undefined,
    old_x: []f32 = &.{},
    cond: []u16 = &.{},
    uncond: []u16 = &.{},
    ins: [2]rig_.Ref = undefined,
    outs: [2]rig_.Ref = undefined,
    ends: Ends,

    pub fn spec(name: []const u8) c.Spec {
        return .{
            .name = name,
            .accum = .none,
            .depth = mi.noSums,
            .ops = 6,
            .out = .f32,
            .in_place = true,
            .tiles = .{ .{}, .{ .size = 256, .step = 1, .min = 1 }, .{} },
            .served = &.{ .{ .rows = 16, .n = 128, .k = 1 }, .{ .rows = 5, .n = 257, .k = 1 } },
        };
    }

    pub fn deinit(t: *CfgEuler) void {
        t.a.free(t.old_x);
        t.a.free(t.cond);
        t.a.free(t.uncond);
        t.old_x = &.{};
        t.cond = &.{};
        t.uncond = &.{};
        t.ends.deinit();
        t.rig.deinit();
    }
    pub fn kernel(t: *CfgEuler, control: ?g.Gate) g.Kernel {
        return .{ .spec = spec(t.name), .ctx = t, .vt = &vt, .control = control };
    }
    const vt = blk: {
        var hooks = g.hooks(CfgEuler);
        hooks.overlap = overlap;
        break :blk hooks;
    };
    fn overlap(_: *anyopaque) bool {
        return true;
    }

    pub fn prepare(t: *CfgEuler, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const n = shape.rows * shape.n;
        if (n == 0) return false;
        t.rig.reset();
        t.a.free(t.old_x);
        t.a.free(t.cond);
        t.a.free(t.uncond);
        t.shape = shape;
        t.old_x = try t.a.alloc(f32, n);
        t.cond = try t.a.alloc(u16, n);
        t.uncond = try t.a.alloc(u16, n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (t.old_x) |*v| v.* = (rng.float(f32) * 2 - 1) * 4;
        mi.randomBf16(rng, t.cond, -4, 4);
        mi.randomBf16(rng, t.uncond, -4, 4);
        if (fill == .nonfinite) {
            for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, i| t.old_x[(i * 11) % n] = v;
            t.cond[5 % n] = mi.nan16;
            t.uncond[7 % n] = mi.inf16;
        }
        t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.cond));
        t.ins[1] = try t.rig.input(std.mem.sliceAsBytes(t.uncond));
        t.outs[0] = try t.rig.output(n * 4);
        t.outs[1] = try t.rig.output(n * 4);
        return true;
    }

    pub fn run(t: *CfgEuler) !void {
        const n = t.shape.rows * t.shape.n;
        @memcpy(t.rig.bytes(t.outs[0], n * 4), std.mem.sliceAsBytes(t.old_x));
        @memset(t.rig.bytes(t.outs[1], n * 4), 0);
        const p = t.rig.begin();
        ks.cfgEulerPipe(p.e, t.pipe, kref(t.outs[0]), kref(t.ins[0]), kref(t.ins[1]), kref(t.outs[1]), n, t.guidance, t.dt, t.sigma_next, t.write_preview);
        try t.rig.finish(p);
    }

    pub fn count(t: *CfgEuler) usize {
        return 2 * t.shape.rows * t.shape.n;
    }

    pub fn reference(t: *CfgEuler, want: []f64, mag: []f64) !void {
        const n = t.shape.rows * t.shape.n;
        try t.ends.size(2 * n);
        const g_val: f64 = t.guidance;
        const dt: f64 = t.dt;
        const sn: f64 = t.sigma_next;
        for (0..n) |i| {
            const x0: f64 = t.old_x[i];
            const vc: f64 = c.fromBf16(t.cond[i]);
            const vu: f64 = c.fromBf16(t.uncond[i]);
            const v = if (t.guidance == 1.0) vc else vu + g_val * (vc - vu);
            const vr = if (t.guidance == 1.0)
                Range.of(vc)
            else
                Range.of(vc).add(Range.of(-vu)).fp32(0.5).mul(Range.of(g_val)).fp32(0.5).add(Range.of(vu)).fp32(1.0);
            const nx = x0 + v * dt;
            const nxr = vr.mul(Range.of(dt)).fp32(0.5).add(Range.of(x0)).fp32(1.0);
            t.ends.put(want, mag, i, nx, nxr);
            if (t.write_preview) {
                const px = nx - sn * v;
                const pxr = nxr.add(vr.mul(Range.of(-sn)).fp32(0.5)).fp32(1.0);
                t.ends.put(want, mag, n + i, px, pxr);
            } else {
                t.ends.put(want, mag, n + i, 0, Range.of(0));
            }
        }
    }
    pub fn bounds(t: *CfgEuler, want: []const f64, _: []const f64, allow: []f64) !void {
        t.ends.bounds(want, allow);
    }
    pub fn intervals(t: *CfgEuler, low: []f64, high: []f64) !void {
        t.ends.intervals(low, high);
    }
};

// --- mi_cfg_dpmpp2m: GPU-resident 2nd-order FlowMatch DPM++ 2M step ------------------------------------------

pub const CfgDpm2m = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    has_prev: bool,
    write_preview: bool,
    name: []const u8,
    guidance: f32 = 3.0,
    dt: f32 = -0.1,
    c_curr: f32 = 1.4,
    c_prev: f32 = -0.4,
    sigma_next: f32 = 0.5,
    shape: c.Shape = undefined,
    old_x: []f32 = &.{},
    old_prev: []f32 = &.{},
    cond: []u16 = &.{},
    uncond: []u16 = &.{},
    ins: [2]rig_.Ref = undefined,
    outs: [3]rig_.Ref = undefined,
    ends: Ends,

    pub fn spec(name: []const u8) c.Spec {
        return .{
            .name = name,
            .accum = .none,
            .depth = mi.noSums,
            .ops = 10,
            .out = .f32,
            .in_place = true,
            .tiles = .{ .{}, .{ .size = 256, .step = 1, .min = 1 }, .{} },
            .served = &.{ .{ .rows = 16, .n = 128, .k = 1 }, .{ .rows = 5, .n = 257, .k = 1 } },
        };
    }

    pub fn deinit(t: *CfgDpm2m) void {
        t.a.free(t.old_x);
        t.a.free(t.old_prev);
        t.a.free(t.cond);
        t.a.free(t.uncond);
        t.old_x = &.{};
        t.old_prev = &.{};
        t.cond = &.{};
        t.uncond = &.{};
        t.ends.deinit();
        t.rig.deinit();
    }
    pub fn kernel(t: *CfgDpm2m, control: ?g.Gate) g.Kernel {
        return .{ .spec = spec(t.name), .ctx = t, .vt = &vt, .control = control };
    }
    const vt = blk: {
        var hooks = g.hooks(CfgDpm2m);
        hooks.overlap = overlap;
        break :blk hooks;
    };
    fn overlap(_: *anyopaque) bool {
        return true;
    }

    pub fn prepare(t: *CfgDpm2m, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const n = shape.rows * shape.n;
        if (n == 0) return false;
        t.rig.reset();
        t.a.free(t.old_x);
        t.a.free(t.old_prev);
        t.a.free(t.cond);
        t.a.free(t.uncond);
        t.shape = shape;
        t.old_x = try t.a.alloc(f32, n);
        t.old_prev = try t.a.alloc(f32, n);
        t.cond = try t.a.alloc(u16, n);
        t.uncond = try t.a.alloc(u16, n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (t.old_x) |*v| v.* = (rng.float(f32) * 2 - 1) * 4;
        for (t.old_prev) |*v| v.* = (rng.float(f32) * 2 - 1) * 4;
        mi.randomBf16(rng, t.cond, -4, 4);
        mi.randomBf16(rng, t.uncond, -4, 4);
        if (fill == .nonfinite) {
            t.old_x[0] = std.math.nan(f32);
            t.old_prev[1 % n] = std.math.inf(f32);
            t.cond[2 % n] = mi.ninf16;
        }
        t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.cond));
        t.ins[1] = try t.rig.input(std.mem.sliceAsBytes(t.uncond));
        for (&t.outs) |*o| o.* = try t.rig.output(n * 4);
        return true;
    }

    pub fn run(t: *CfgDpm2m) !void {
        const n = t.shape.rows * t.shape.n;
        @memcpy(t.rig.bytes(t.outs[0], n * 4), std.mem.sliceAsBytes(t.old_x));
        @memcpy(t.rig.bytes(t.outs[1], n * 4), std.mem.sliceAsBytes(t.old_prev));
        @memset(t.rig.bytes(t.outs[2], n * 4), 0);
        const p = t.rig.begin();
        ks.cfgDpm2mPipe(p.e, t.pipe, kref(t.outs[0]), kref(t.ins[0]), kref(t.ins[1]), kref(t.outs[1]), kref(t.outs[2]), n, t.guidance, t.dt, t.c_curr, t.c_prev, t.sigma_next, t.has_prev, t.write_preview);
        try t.rig.finish(p);
    }

    pub fn count(t: *CfgDpm2m) usize {
        return 3 * t.shape.rows * t.shape.n;
    }

    pub fn reference(t: *CfgDpm2m, want: []f64, mag: []f64) !void {
        const n = t.shape.rows * t.shape.n;
        try t.ends.size(3 * n);
        const g_val: f64 = t.guidance;
        const dt: f64 = t.dt;
        const cc: f64 = t.c_curr;
        const cp: f64 = t.c_prev;
        const sn: f64 = t.sigma_next;
        for (0..n) |i| {
            const x0: f64 = t.old_x[i];
            const pv: f64 = t.old_prev[i];
            const vc: f64 = c.fromBf16(t.cond[i]);
            const vu: f64 = c.fromBf16(t.uncond[i]);
            const v = vu + g_val * (vc - vu);
            const vr = Range.of(vc).add(Range.of(-vu)).fp32(0.5).mul(Range.of(g_val)).fp32(0.5).add(Range.of(vu)).fp32(1.0);
            const ve = if (t.has_prev) cc * v + cp * pv else v;
            const ver = if (t.has_prev)
                vr.mul(Range.of(cc)).fp32(0.5).add(Range.of(pv * cp).fp32(0.5)).fp32(1.0)
            else
                vr;
            const nx = x0 + ve * dt;
            const nxr = ver.mul(Range.of(dt)).fp32(0.5).add(Range.of(x0)).fp32(1.0);
            t.ends.put(want, mag, i, nx, nxr);
            t.ends.put(want, mag, n + i, v, vr);
            if (t.write_preview) {
                const px = nx - sn * v;
                const pxr = nxr.add(vr.mul(Range.of(-sn)).fp32(0.5)).fp32(1.0);
                t.ends.put(want, mag, 2 * n + i, px, pxr);
            } else {
                t.ends.put(want, mag, 2 * n + i, 0, Range.of(0));
            }
        }
    }
    pub fn bounds(t: *CfgDpm2m, want: []const f64, _: []const f64, allow: []f64) !void {
        t.ends.bounds(want, allow);
    }
    pub fn intervals(t: *CfgDpm2m, low: []f64, high: []f64) !void {
        t.ends.intervals(low, high);
    }
};
