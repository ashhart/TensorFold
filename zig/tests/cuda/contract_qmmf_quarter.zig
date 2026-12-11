//! BF16 16-col quarter tiles and grouped BF16 quarter launches bit-equal to 64-col tiles; controls: 1.5x scale.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const Dense = contract.dense.Dense;
const q = cuda.qmmf;
const qg = cuda.qmmf_group;

fn depth(shape: c.Shape) usize {
    return shape.k / 16 + 24;
}

const served_lane = [_]c.Shape{
    .{ .rows = 1, .n = 48, .k = 512 },
    .{ .rows = 1, .n = 256, .k = 2560 },
    .{ .rows = 7, .n = 324, .k = 2560 },
    .{ .rows = 16, .n = 128, .k = 2048 },
    .{ .rows = 3, .n = 31, .k = 512 },
};

const served_group = [_]c.Shape{
    .{ .rows = 1, .n = 48, .k = 512 },
    .{ .rows = 1, .n = 48, .k = 2560 },
    .{ .rows = 7, .n = 64, .k = 2048 },
    .{ .rows = 16, .n = 96, .k = 2560 },
};

fn fillBf16Weight(a: std.mem.Allocator, rig: *Rig, d: Dense, fill: g.Fill, seed: u64, tag: u64) !q.Weight {
    const n = d.shape.n;
    const k = d.shape.k;
    var prng = std.Random.DefaultPrng.init(seed ^ tag);
    const rng = prng.random();
    const w = try a.alloc(u16, n * k);
    defer a.free(w);
    for (w) |*v| {
        const f: f32 = if (fill == .stress) @floatFromInt(@as(i32, 1) + @as(i32, @intCast(rng.uintLessThan(u32, 8)))) else rng.float(f32) * 0.1 - 0.05;
        v.* = c.toBf16(f);
    }
    if (fill == .stress) for (0..n) |j| for (k / 2..k) |i| {
        w[j * k + i] = w[j * k + i - k / 2] | 0x8000;
    };
    for (d.w, w) |*o, v| o.* = c.fromBf16(v);
    const tiled = try a.alloc(u16, cuda.nvfp4.padded(n) * k);
    defer a.free(tiled);
    q.packBf16(tiled, w, n, k);
    return cuda.modelopt.bf16Weight(try rig.input(std.mem.sliceAsBytes(tiled)), n, k);
}

const Quarter = struct {
    rig: Rig,
    lane: *q.Lane,
    format: q.Out,
    control: bool,
    d: ?Dense = null,
    weight: q.Weight = undefined,
    x: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    part: u64 = 0,

    fn deinit(self: *Quarter) void {
        if (self.d) |d| d.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(Quarter);

    fn kernel(self: *Quarter) g.Kernel {
        const name = switch (self.format) {
            .bf16 => if (self.control) "control: BF16 quarter tile at 1.5x scale posing as 64-col tile" else "cuda BF16 lane quarter tiles (16 columns, 16 rows)",
            .f32 => if (self.control) "control: BF16 quarter tile fp32 out at 1.5x scale posing as 64-col tile" else "cuda BF16 lane quarter tiles (16 columns, 16 rows), fp32 out",
        };
        return .{
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = depth,
                .out = if (self.format == .f32) .f32 else .bf16,
                .replaces = "the 64-column 16-row BF16 tile",
                .tiles = .{ .{ .size = 16 }, .{ .size = 16, .step = 16, .min = 16 }, .{ .size = 512, .step = 64, .min = 64 } },
                .served = &served_lane,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    fn width(self: *const Quarter) usize {
        return if (self.format == .f32) 4 else 2;
    }

    pub fn prepare(self: *Quarter, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.reset();
        self.part = 0;
        if (shape.rows == 0 or shape.rows > 16 or shape.n == 0 or shape.k == 0 or shape.k % 64 != 0) return false;
        const a = self.rig.gpu.gpa;
        const d = try Dense.init(a, shape, 1);
        self.d = d;
        d.fillX(fill, seed, 16);
        self.weight = try fillBf16Weight(a, &self.rig, d, fill, seed, 0x90a7);
        self.x = try self.rig.input(std.mem.sliceAsBytes(d.x));
        const bytes = self.count() * self.width();
        self.out = try self.rig.output(bytes);
        self.base = try self.rig.scratch(bytes);
        const pb = self.lane.partBytes(shape.rows, self.weight);
        if (pb > 0) self.part = try self.rig.scratch(pb);
        return true;
    }

    pub fn run(self: *Quarter) !void {
        const sh = self.d.?.shape;
        var w = self.weight;
        if (self.control) w.scale = 1.5;
        var lane = self.lane.*;
        lane.half_below = 256;
        lane.quarter_below = 256;
        try check.expect(q.planFor(sh.rows, w, lane.clusters).bm == 16, "quarter contract expects bm=16", .{});
        try lane.matmulOut(self.rig.s, self.x, sh.k, sh.rows, w, self.out, self.format, self.part);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Quarter) ![]const u8 {
        const sh = self.d.?.shape;
        var lane = self.lane.*;
        lane.half_below = 0;
        lane.quarter_below = 0;
        try lane.matmulOut(self.rig.s, self.x, sh.k, sh.rows, self.weight, self.base, self.format, self.part);
        return self.rig.bytes(self.base, self.count() * self.width());
    }

    pub fn count(self: *Quarter) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *Quarter, want: []f64, mag: []f64) !void {
        return self.d.?.reference(want, mag);
    }

    pub fn simulate(self: *Quarter, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.d.?.simulate(acc, order, out);
    }
};

const GroupQuarter = struct {
    rig: Rig,
    lane: *q.Lane,
    group: *const qg.Group,
    control: bool,
    d: [2]?Dense = @splat(null),
    ws: [2]q.Weight = undefined,
    outs: [2]u64 = @splat(0),
    bases: [2]u64 = @splat(0),
    x: u64 = 0,
    baseline: std.ArrayList(u8) = .empty,

    fn drop(self: *GroupQuarter) void {
        for (&self.d) |*d| {
            if (d.*) |v| v.deinit();
            d.* = null;
        }
        self.rig.reset();
    }

    fn deinit(self: *GroupQuarter) void {
        self.drop();
        self.rig.deinit();
        self.baseline.deinit(self.rig.gpu.gpa);
    }

    const vt = g.hooks(GroupQuarter);

    fn kernel(self: *GroupQuarter) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: grouped BF16 quarter at 1.5x scale posing as separate 64-col launches" else "cuda BF16 grouped quarter projections tf_qmmf_group_bf16_quarter",
                .accum = .f32,
                .depth = depth,
                .out = .bf16,
                .replaces = "each member's separate 64-column BF16 matmulOut launch",
                .tiles = .{ .{ .size = 16 }, .{ .size = 16, .step = 16, .min = 16 }, .{ .size = 512, .step = 64, .min = 64 } },
                .served = &served_group,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *GroupQuarter, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.drop();
        if (shape.rows == 0 or shape.rows > 16 or shape.n == 0 or shape.k == 0 or shape.k % 64 != 0) return false;
        const a = self.rig.gpu.gpa;
        for (0..2) |m| {
            const n = shape.n + m * 16;
            const d = try Dense.init(a, .{ .rows = shape.rows, .n = n, .k = shape.k }, 1);
            self.d[m] = d;
            d.fillX(fill, seed, 16);
            if (m == 0) self.x = try self.rig.input(std.mem.sliceAsBytes(d.x));
            self.ws[m] = try fillBf16Weight(a, &self.rig, d, fill, seed, 0x9100 + m);
            self.outs[m] = try self.rig.output(d.outputs() * 2);
            self.bases[m] = try self.rig.scratch(d.outputs() * 2);
        }
        return true;
    }

    pub fn run(self: *GroupQuarter) !void {
        const sh = self.d[0].?.shape;
        var ws = self.ws;
        if (self.control) ws[0].scale = 1.5;
        var lane = self.lane.*;
        lane.half_below = 256;
        lane.quarter_below = 256;
        const plan = qg.plan(lane, &ws, &self.outs, sh.rows) orelse return error.QuarterGroupNotSelected;
        try check.expect(plan.kind == .bf16_quarter, "grouped quarter contract must select bf16_quarter", .{});
        try self.group.launch(self.rig.s, self.x, sh.rows, sh.k, plan, false);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *GroupQuarter) ![]const u8 {
        self.baseline.clearRetainingCapacity();
        const sh = self.d[0].?.shape;
        var lane = self.lane.*;
        lane.half_below = 0;
        lane.quarter_below = 0;
        for (self.ws, 0..) |w, i| {
            try lane.matmulOut(self.rig.s, self.x, sh.k, sh.rows, w, self.bases[i], .bf16, 0);
            try self.baseline.appendSlice(self.rig.gpu.gpa, try self.rig.bytes(self.bases[i], self.d[i].?.outputs() * 2));
        }
        return self.baseline.items;
    }

    pub fn count(self: *GroupQuarter) usize {
        return self.d[0].?.outputs() + self.d[1].?.outputs();
    }

    pub fn reference(self: *GroupQuarter, want: []f64, mag: []f64) !void {
        const n0 = self.d[0].?.outputs();
        try self.d[0].?.reference(want[0..n0], mag[0..n0]);
        try self.d[1].?.reference(want[n0..], mag[n0..]);
    }

    pub fn simulate(self: *GroupQuarter, acc: c.Accum, order: g.Order, out: []f64) !void {
        const n0 = self.d[0].?.outputs();
        try self.d[0].?.simulate(acc, order, out[0..n0]);
        try self.d[1].?.simulate(acc, order, out[n0..]);
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    lane: q.Lane,
    group: qg.Group,
    quarters: [4]Quarter,
    grouped: [2]GroupQuarter,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        const cap = try gpu.ctx.capability();
        self.a = a;
        self.lane = try q.Lane.load(gpu.d, cap / 10);
        errdefer self.lane.unload();
        self.group = try qg.Group.load(&self.lane);
        const cfgs = [_]struct { q.Out, bool }{ .{ .bf16, false }, .{ .f32, false }, .{ .bf16, true }, .{ .f32, true } };
        for (&self.quarters, cfgs) |*x, cfg| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .lane = &self.lane, .format = cfg[0], .control = cfg[1] };
        for (&self.grouped, [_]bool{ false, true }) |*x, ctl| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .lane = &self.lane, .group = &self.group, .control = ctl };
        errdefer self.deinitEntries();
        for (&self.quarters) |*x| try kernels.append(a, x.kernel());
        if (self.lane.clusters) for (&self.grouped) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    fn deinitEntries(self: *Set) void {
        for (&self.quarters) |*x| x.deinit();
        for (&self.grouped) |*x| x.deinit();
    }

    pub fn deinit(self: *Set) void {
        self.deinitEntries();
        self.lane.unload();
        self.a.destroy(self);
    }
};
