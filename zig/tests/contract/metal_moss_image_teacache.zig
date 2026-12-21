//! MOSS-Image TeaCache Metal contracts: mi_sub_bf16_v4, mi_add_bf16_v4, mi_copy_bf16_v4 and mi_rel_l1_part.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const mi = @import("metal_moss_image_common.zig");

const c = mi.c;
const g = mi.g;
const ks = mi.ks;
const Range = mi.Range;
const Ends = mi.Ends;
const bf = mi.bf;
const kref = mi.kref;

fn l1Depth(s: c.Shape) usize {
    const groups = @max(s.rows, 1);
    const count4 = s.k / 4;
    const per_thread = (count4 + groups * 256 - 1) / (groups * 256);
    return per_thread * 4 + 8;
}

// --- mi_sub_bf16_v4, mi_add_bf16_v4, mi_copy_bf16_v4: vectorized TeaCache bf16 ops ---------------------------

pub const Bf16Op = enum { sub, add, copy };

pub const Bf16Vec = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    op: Bf16Op,
    name: []const u8,
    shape: c.Shape = undefined,
    lhs: []u16 = &.{},
    rhs: []u16 = &.{},
    ins: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    ends: Ends,

    pub fn spec(name: []const u8, op: Bf16Op) c.Spec {
        return .{
            .name = name,
            .accum = .none,
            .depth = mi.noSums,
            .ops = if (op == .copy) 0 else 1,
            .out = .bf16,
            .in_place = op == .add,
            .tiles = .{ .{}, .{ .size = 256, .step = 4, .min = 4 }, .{} },
            .served = &.{ .{ .rows = 16, .n = 3072, .k = 1 }, .{ .rows = 5, .n = 260, .k = 1 } },
        };
    }

    pub fn deinit(t: *Bf16Vec) void {
        t.a.free(t.lhs);
        t.a.free(t.rhs);
        t.lhs = &.{};
        t.rhs = &.{};
        t.ends.deinit();
        t.rig.deinit();
    }
    pub fn kernel(t: *Bf16Vec, control: ?g.Gate) g.Kernel {
        return .{ .spec = spec(t.name, t.op), .ctx = t, .vt = &vt, .control = control };
    }
    const vt = blk: {
        var hooks = g.hooks(Bf16Vec);
        hooks.overlap = overlap;
        break :blk hooks;
    };
    fn overlap(ctx: *anyopaque) bool {
        const t: *Bf16Vec = @ptrCast(@alignCast(ctx));
        return t.op == .add;
    }

    pub fn prepare(t: *Bf16Vec, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const n = shape.rows * shape.n;
        if (n == 0 or n % 4 != 0) return false;
        t.rig.reset();
        t.a.free(t.lhs);
        t.a.free(t.rhs);
        t.shape = shape;
        t.lhs = try t.a.alloc(u16, n);
        t.rhs = try t.a.alloc(u16, n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        mi.randomBf16(rng, t.lhs, -8, 8);
        mi.randomBf16(rng, t.rhs, -4, 4);
        if (fill == .nonfinite) {
            for ([_]u16{ mi.nan16, mi.inf16, mi.ninf16 }, 0..) |v, i| {
                t.lhs[(i * 11) % n] = v;
                t.rhs[(i * 13 + 1) % n] = v;
            }
        }
        if (t.op == .add) {
            t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.rhs));
        } else if (t.op == .copy) {
            t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.lhs));
        } else {
            t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.lhs));
            t.ins[1] = try t.rig.input(std.mem.sliceAsBytes(t.rhs));
        }
        t.out = try t.rig.output(n * 2);
        return true;
    }

    pub fn run(t: *Bf16Vec) !void {
        const n = t.count();
        if (t.op == .add) @memcpy(t.rig.bytes(t.out, n * 2), std.mem.sliceAsBytes(t.lhs));
        const p = t.rig.begin();
        switch (t.op) {
            .sub => ks.subBf16Pipe(p.e, t.pipe, kref(t.ins[0]), kref(t.ins[1]), kref(t.out), n),
            .add => ks.addBf16Pipe(p.e, t.pipe, kref(t.out), kref(t.ins[0]), n),
            .copy => ks.copyBf16Pipe(p.e, t.pipe, kref(t.ins[0]), kref(t.out), n),
        }
        try t.rig.finish(p);
    }

    pub fn count(t: *Bf16Vec) usize {
        return t.shape.rows * t.shape.n;
    }

    pub fn reference(t: *Bf16Vec, want: []f64, mag: []f64) !void {
        try t.ends.size(t.count());
        for (t.lhs, t.rhs, 0..) |lb, rb, i| {
            const x: f64 = c.fromBf16(lb);
            const y: f64 = c.fromBf16(rb);
            switch (t.op) {
                .copy => t.ends.put(want, mag, i, x, Range.of(x)),
                .sub => t.ends.put(want, mag, i, bf(x - y), Range.of(x).add(Range.of(-y)).fp32(0.5).bf16()),
                .add => t.ends.put(want, mag, i, bf(x + y), Range.of(x).add(Range.of(y)).fp32(0.5).bf16()),
            }
        }
    }
    pub fn bounds(t: *Bf16Vec, want: []const f64, _: []const f64, allow: []f64) !void {
        t.ends.bounds(want, allow);
    }
    pub fn intervals(t: *Bf16Vec, low: []f64, high: []f64) !void {
        t.ends.intervals(low, high);
    }
};

// --- mi_rel_l1_part: TeaCache partial L1 diff and ref sums per threadgroup -----------------------------------

pub const RelL1Part = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    name: []const u8,
    shape: c.Shape = undefined,
    curr: []u16 = &.{},
    prev: []u16 = &.{},
    ins: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    /// Rows: threadgroups; n: 2 (diff and ref); k: total bf16 elements (multiple of 4).
    pub fn spec(name: []const u8) c.Spec {
        return .{
            .name = name,
            .accum = .f32,
            .depth = l1Depth,
            .ops = 1,
            .out = .f32,
            .tiles = .{ .{}, .{}, .{ .size = 1024, .step = 4, .min = 4 } },
            .served = &.{ .{ .rows = 4, .n = 2, .k = 65536 }, .{ .rows = 8, .n = 2, .k = 12288 } },
        };
    }

    pub fn deinit(t: *RelL1Part) void {
        t.a.free(t.curr);
        t.a.free(t.prev);
        t.curr = &.{};
        t.prev = &.{};
        t.rig.deinit();
    }
    pub fn kernel(t: *RelL1Part, control: ?g.Gate) g.Kernel {
        return .{ .spec = spec(t.name), .ctx = t, .vt = &vt, .control = control };
    }
    const vt = g.hooks(RelL1Part);

    pub fn prepare(t: *RelL1Part, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n != 2 or shape.k == 0 or shape.k % 4 != 0) return false;
        t.rig.reset();
        t.a.free(t.curr);
        t.a.free(t.prev);
        t.shape = shape;
        t.curr = try t.a.alloc(u16, shape.k);
        t.prev = try t.a.alloc(u16, shape.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (fill == .stress) {
            // Non-negative integer terms: fp32 sums exactly, fp16 overflows 65504, bf16 drops 1s beside 4064.
            for (0..shape.k) |idx| {
                const v: f32 = if (idx % 16 == 0) 4064 else 1;
                t.prev[idx] = c.toBf16(v);
                t.curr[idx] = 0;
            }
        } else {
            mi.randomBf16(rng, t.curr, -2, 2);
            mi.randomBf16(rng, t.prev, -2, 2);
        }
        if (fill == .nonfinite) {
            t.curr[0] = mi.nan16;
            if (shape.k > 1024) t.prev[1024] = mi.inf16;
        }
        t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.curr));
        t.ins[1] = try t.rig.input(std.mem.sliceAsBytes(t.prev));
        t.out = try t.rig.output(shape.rows * 2 * 4);
        return true;
    }

    pub fn run(t: *RelL1Part) !void {
        const p = t.rig.begin();
        ks.relL1PartPipe(p.e, t.pipe, kref(t.ins[0]), kref(t.ins[1]), kref(t.out), t.shape.k, t.shape.rows);
        try t.rig.finish(p);
    }

    pub fn count(t: *RelL1Part) usize {
        return t.shape.rows * 2;
    }

    pub fn reference(t: *RelL1Part, want: []f64, mag: []f64) !void {
        const tgs = t.shape.rows;
        const count4 = t.shape.k / 4;
        const stride = tgs * 256;
        for (0..tgs) |tg| {
            var d_tot: f64 = 0;
            var r_tot: f64 = 0;
            for (0..256) |tid| {
                var i = tg * 256 + tid;
                while (i < count4) : (i += stride) {
                    for (0..4) |lane4| {
                        const vc: f64 = c.fromBf16(t.curr[i * 4 + lane4]);
                        const vp: f64 = c.fromBf16(t.prev[i * 4 + lane4]);
                        d_tot += @abs(vc - vp);
                        r_tot += @abs(vp);
                    }
                }
            }
            want[tg * 2 + 0] = d_tot;
            want[tg * 2 + 1] = r_tot;
            mag[tg * 2 + 0] = d_tot;
            mag[tg * 2 + 1] = r_tot;
        }
    }

    pub fn simulate(t: *RelL1Part, acc: c.Accum, order: g.Order, out: []f64) !void {
        const tgs = t.shape.rows;
        const count4 = t.shape.k / 4;
        const stride = tgs * 256;
        var d_list: std.ArrayList(f64) = .empty;
        defer d_list.deinit(t.a);
        var r_list: std.ArrayList(f64) = .empty;
        defer r_list.deinit(t.a);
        for (0..tgs) |tg| {
            d_list.clearRetainingCapacity();
            r_list.clearRetainingCapacity();
            for (0..256) |tid| {
                var i = tg * 256 + tid;
                while (i < count4) : (i += stride) {
                    for (0..4) |lane4| {
                        const vc: f64 = c.fromBf16(t.curr[i * 4 + lane4]);
                        const vp: f64 = c.fromBf16(t.prev[i * 4 + lane4]);
                        try d_list.append(t.a, @abs(vc - vp));
                        try r_list.append(t.a, @abs(vp));
                    }
                }
            }
            out[tg * 2 + 0] = contract.rows.sumIn(acc, order, d_list.items);
            out[tg * 2 + 1] = contract.rows.sumIn(acc, order, r_list.items);
        }
    }
};
