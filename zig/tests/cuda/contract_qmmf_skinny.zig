//! Normal CUDA contracts for qmmf_skinny_sm120 GEMV (BF16/F32) and fused shared SwiGLU with predecessor checks.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_qmmf_skinny_ref.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const Dense = core.contract.dense.Dense;
const q = cuda.qmmf;
const skinny = cuda.qmmf_skinny;

pub const GemvFault = enum { none, scale, tail };
pub const SwigluFault = enum { none, swapped };

const gemv_served = [_]c.Shape{
    .{ .rows = 1, .n = 32, .k = 512 },
    .{ .rows = 2, .n = 64, .k = 512 },
    .{ .rows = 4, .n = 128, .k = 1024 },
    .{ .rows = 5, .n = 256, .k = 1024 },
    .{ .rows = 8, .n = 512, .k = 2048 },
    .{ .rows = 16, .n = 512, .k = 2048 },
};

const swiglu_served = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 512 },
    .{ .rows = 4, .n = 256, .k = 1024 },
    .{ .rows = 8, .n = 512, .k = 2048 },
    .{ .rows = 16, .n = 512, .k = 2048 },
};

fn depth(s: c.Shape) usize {
    return s.k / 16 + 32;
}

fn packWeight(a: std.mem.Allocator, rig: *rig_.Rig, raw: []const u16, n: usize, k: usize) !q.Weight {
    const tiled = try a.alloc(u16, cuda.nvfp4.padded(n) * k);
    defer a.free(tiled);
    q.packBf16(tiled, raw, n, k);
    return cuda.modelopt.bf16Weight(try rig.input(std.mem.sliceAsBytes(tiled)), n, k);
}

fn fillBf16Matrix(a: std.mem.Allocator, n: usize, k: usize, fill: g.Fill, seed: u64, tag: u64) ![]u16 {
    var prng = std.Random.DefaultPrng.init(seed ^ tag);
    const rng = prng.random();
    const w = try a.alloc(u16, n * k);
    for (w) |*v| {
        const f: f32 = if (fill == .stress)
            @floatFromInt(@as(i32, 1) + @as(i32, @intCast(rng.uintLessThan(u32, 8))))
        else
            rng.float(f32) * 0.1 - 0.05;
        v.* = c.toBf16(f);
    }
    if (fill == .stress) {
        for (0..n) |j| for (k / 2..k) |i| {
            w[j * k + i] = w[j * k + i - k / 2] | 0x8000;
        };
    }
    return w;
}

fn readScalar(bytes: []const u8, idx: usize, out: q.Out) f64 {
    return switch (out) {
        .bf16 => @as(f64, c.fromBf16(std.mem.bytesAsSlice(u16, bytes)[idx])),
        .f32 => @as(f64, std.mem.bytesAsSlice(f32, bytes)[idx]),
    };
}

pub const GemvCase = struct {
    rig: rig_.Rig,
    lane: *q.Lane,
    set: skinny.Set,
    format: q.Out,
    clusters: bool,
    fault: GemvFault = .none,
    d: ?Dense = null,
    weight: q.Weight = undefined,
    x: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    part: u64 = 0,
    fill: g.Fill = .random,
    message: [160]u8 = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, lane: *q.Lane, set: skinny.Set, format: q.Out, clusters: bool, fault: GemvFault) GemvCase {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .lane = lane, .set = set, .format = format, .clusters = clusters, .fault = fault };
    }

    pub fn deinit(self: *GemvCase) void {
        if (self.d) |d| d.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(GemvCase);

    pub fn kernel(self: *GemvCase) g.Kernel {
        const name = switch (self.fault) {
            .scale => if (self.format == .f32) "control: CUDA qmmf_skinny f32 scale 1.5x" else "control: CUDA qmmf_skinny bf16 scale 1.5x",
            .tail => "control: CUDA qmmf_skinny drops last row",
            .none => if (self.clusters)
                (if (self.format == .f32) "cuda qmmf_skinny cluster f32" else "cuda qmmf_skinny cluster bf16")
            else
                (if (self.format == .f32) "cuda qmmf_skinny reduce f32" else "cuda qmmf_skinny reduce bf16"),
        };
        return .{
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = depth,
                .ops = 1,
                .out = if (self.format == .f32) .f32 else .bf16,
                .served = &gemv_served,
                .tiles = .{ .{ .size = 16, .min = 1 }, .{ .size = 8, .min = 8, .step = 8 }, .{ .size = 64, .min = 64, .step = 64 } },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.fault == .none) null else .shapes,
        };
    }

    fn width(self: *const GemvCase) usize {
        return if (self.format == .f32) 4 else 2;
    }

    pub fn prepare(self: *GemvCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.reset();
        self.part = 0;
        self.fill = fill;
        if (shape.rows == 0 or shape.rows > skinny.max_m or shape.n == 0 or shape.n > skinny.max_n or shape.k == 0 or shape.k % q.group != 0) return false;
        const a = self.rig.gpu.gpa;
        const d = try Dense.init(a, shape, 1);
        self.d = d;
        d.fillX(fill, seed, 16);
        const w_raw = try fillBf16Matrix(a, shape.n, shape.k, fill, seed, 0x51a7);
        defer a.free(w_raw);
        for (d.w, w_raw) |*o, v| o.* = c.fromBf16(v);
        self.weight = try packWeight(a, &self.rig, w_raw, shape.n, shape.k);
        self.x = try self.rig.input(std.mem.sliceAsBytes(d.x));
        const bytes = self.count() * self.width();
        self.out = try self.rig.output(bytes);
        self.base = try self.rig.scratch(bytes);
        var sk = self.set;
        sk.clusters = self.clusters;
        sk.enable_na128 = true;
        const pb = @max(self.lane.partBytes(shape.rows, self.weight), sk.partBytes(shape.rows, self.weight));
        if (pb > 0) self.part = try self.rig.scratch(pb);
        return true;
    }

    pub fn run(self: *GemvCase) !void {
        const sh = self.d.?.shape;
        var w = self.weight;
        if (self.fault == .scale) w.scale = 1.5;
        const launch_m = if (self.fault == .tail and sh.rows > 1) sh.rows - 1 else sh.rows;
        var sk = self.set;
        sk.clusters = self.clusters;
        sk.enable_na128 = true;
        try sk.matmul(self.rig.s, self.x, sh.k, launch_m, w, self.out, self.format, self.part);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *GemvCase, at: g.Gate) !?[]const u8 {
        if (at != .shapes or self.fill == .nonfinite or self.fill == .stress) return null;
        const d = self.d.?;
        const sh = d.shape;
        var base_lane = self.lane.*;
        base_lane.skinny = null;
        try base_lane.matmulOut(self.rig.s, self.x, sh.k, sh.rows, self.weight, self.base, self.format, self.part);
        const bytes = self.count() * self.width();
        const got_b = try self.rig.outputBytes();
        const pred_b = try self.rig.bytes(self.base, bytes);
        const spec = self.kernel().spec;
        for (0..self.count()) |i| {
            const got = readScalar(got_b, i, self.format);
            const pred = readScalar(pred_b, i, self.format);
            const allow = c.bound(spec, sh, pred, @abs(pred) + 1.0) * 4.0 + 1e-4;
            if (!std.math.isFinite(got) or @abs(got - pred) > allow) {
                return try std.fmt.bufPrint(&self.message, "predecessor mismatch at [{d}]: got {e:.5} vs qmmf {e:.5} (allow {e:.3})", .{ i, got, pred, allow });
            }
        }
        return null;
    }

    pub fn count(self: *GemvCase) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *GemvCase, want: []f64, mag: []f64) !void {
        return self.d.?.reference(want, mag);
    }

    pub fn simulate(self: *GemvCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.d.?.simulate(acc, order, out);
    }
};

pub const SwigluCase = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    lane: *q.Lane,
    set: skinny.Set,
    clusters: bool,
    fault: SwigluFault = .none,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    fill: g.Fill = .random,
    x_h: []u16 = &.{},
    wg_h: []u16 = &.{},
    wu_h: []u16 = &.{},
    w_gate: q.Weight = undefined,
    w_up: q.Weight = undefined,
    x: u64 = 0,
    out: u64 = 0,
    base_g: u64 = 0,
    base_u: u64 = 0,
    part: u64 = 0,
    message: [160]u8 = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, lane: *q.Lane, set: skinny.Set, clusters: bool, fault: SwigluFault) SwigluCase {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .lane = lane, .set = set, .clusters = clusters, .fault = fault };
    }

    pub fn deinit(self: *SwigluCase) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(SwigluCase);

    pub fn kernel(self: *SwigluCase) g.Kernel {
        const name = switch (self.fault) {
            .swapped => "control: CUDA qmmf_shared_swiglu swaps gate and up",
            .none => if (self.clusters) "cuda qmmf_shared_swiglu cluster bf16" else "cuda qmmf_shared_swiglu reduce bf16",
        };
        return .{
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = depth,
                .ops = 2,
                .out = .bf16,
                .nan = .{ .stated = "NaN in x propagates through SiLU(gate)*up; finite rows stay finite" },
                .served = &swiglu_served,
                .tiles = .{ .{ .size = 16, .min = 1 }, .{ .size = 8, .min = 8, .step = 8 }, .{ .size = 64, .min = 64, .step = 64 } },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.fault == .none) null else .shapes,
        };
    }

    pub fn prepare(self: *SwigluCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.part = 0;
        self.shape = shape;
        self.fill = fill;
        if (shape.rows == 0 or shape.rows > skinny.max_m or shape.n == 0 or shape.n > skinny.max_n or shape.k == 0 or shape.k % q.group != 0) return false;
        const a = self.arena.allocator();
        self.x_h = try a.alloc(u16, shape.rows * shape.k);
        self.wg_h = try a.alloc(u16, shape.n * shape.k);
        self.wu_h = try a.alloc(u16, shape.n * shape.k);
        if (fill == .stress) {
            ref.fillSwigluStress(self.x_h, self.wg_h, self.wu_h, shape.rows, shape.n, shape.k);
        } else {
            var prng = std.Random.DefaultPrng.init(seed ^ 0x5719);
            const rng = prng.random();
            for (self.x_h) |*v| v.* = c.toBf16(rng.float(f32) * 0.4 - 0.2);
            for (self.wg_h) |*v| v.* = c.toBf16(rng.float(f32) * 0.1 - 0.05);
            for (self.wu_h) |*v| v.* = c.toBf16(rng.float(f32) * 0.1 - 0.05);
            if (fill == .nonfinite and shape.rows > 0 and shape.k > 0) self.x_h[0] = 0x7fc0;
        }
        self.w_gate = try packWeight(a, &self.rig, self.wg_h, shape.n, shape.k);
        self.w_up = try packWeight(a, &self.rig, self.wu_h, shape.n, shape.k);
        self.x = try self.rig.input(std.mem.sliceAsBytes(self.x_h));
        const bytes = self.count() * 2;
        self.out = try self.rig.output(bytes);
        self.base_g = try self.rig.scratch(bytes);
        self.base_u = try self.rig.scratch(bytes);
        var sk = self.set;
        sk.clusters = self.clusters;
        const pb = @max(self.lane.partBytes(shape.rows, self.w_gate), sk.sharedSwigluPartBytes(shape.rows, self.w_gate, self.w_up, shape.k));
        if (pb > 0) self.part = try self.rig.scratch(pb);
        return true;
    }

    pub fn run(self: *SwigluCase) !void {
        var sk = self.set;
        sk.clusters = self.clusters;
        const wg = if (self.fault == .swapped) self.w_up else self.w_gate;
        const wu = if (self.fault == .swapped) self.w_gate else self.w_up;
        try sk.sharedSwiGLU(self.rig.s, self.x, self.shape.k, self.shape.rows, wg, wu, self.out, self.part);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *SwigluCase, at: g.Gate) !?[]const u8 {
        if (at != .shapes or self.fill == .nonfinite or self.fill == .stress) return null;
        var base_lane = self.lane.*;
        base_lane.skinny = null;
        try base_lane.matmulOut(self.rig.s, self.x, self.shape.k, self.shape.rows, self.w_gate, self.base_g, .bf16, self.part);
        try base_lane.matmulOut(self.rig.s, self.x, self.shape.k, self.shape.rows, self.w_up, self.base_u, .bf16, self.part);
        const bytes = self.count() * 2;
        const got_b = try self.rig.outputBytes();
        const g_b = try self.rig.bytes(self.base_g, bytes);
        const u_b = try self.rig.bytes(self.base_u, bytes);
        const spec = self.kernel().spec;
        for (0..self.count()) |i| {
            const got = readScalar(got_b, i, .bf16);
            const pred = ref.swigluFromSums(readScalar(g_b, i, .bf16), readScalar(u_b, i, .bf16));
            const allow = c.bound(spec, self.shape, pred, @abs(pred) + 1.0) * 4.0 + 1e-3;
            if (!std.math.isFinite(got) or @abs(got - pred) > allow) {
                return try std.fmt.bufPrint(&self.message, "predecessor SwiGLU mismatch at [{d}]: got {e:.5} vs qmmf {e:.5}", .{ i, got, pred });
            }
        }
        return null;
    }

    pub fn count(self: *SwigluCase) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *SwigluCase, want: []f64, mag: []f64) !void {
        ref.sharedSwigluRef(self.x_h, self.wg_h, self.wu_h, self.shape.rows, self.shape.n, self.shape.k, self.shape.k, 1.0, 1.0, want, mag);
    }

    pub fn simulate(self: *SwigluCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.arena.allocator();
        const tg = try a.alloc(f64, self.shape.k);
        const tu = try a.alloc(f64, self.shape.k);
        ref.simulateSwiglu(self.x_h, self.wg_h, self.wu_h, self.shape.rows, self.shape.n, self.shape.k, self.shape.k, acc, order, tg, tu, out);
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    active: bool = false,
    lane: q.Lane = undefined,
    set: skinny.Set = undefined,
    gemvs: [7]GemvCase = undefined,
    swiglus: [3]SwigluCase = undefined,
    has_clusters: bool = false,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.* = .{ .a = a };
        const cap = try gpu.ctx.capability();
        if (cap < 80 or cuda.kernels.qmmf_skinny_sm120.len == 0) return self;
        self.lane = try q.Lane.load(gpu.d, cap / 10);
        errdefer self.lane.unload();
        self.set = try skinny.Set.load(gpu.d, cap / 10, false);
        errdefer self.set.unload();
        self.has_clusters = cap >= 90;
        self.gemvs = .{
            .init(gpu, s, &self.lane, self.set, .bf16, false, .none),
            .init(gpu, s, &self.lane, self.set, .f32, false, .none),
            .init(gpu, s, &self.lane, self.set, .bf16, true, .none),
            .init(gpu, s, &self.lane, self.set, .f32, true, .none),
            .init(gpu, s, &self.lane, self.set, .bf16, false, .scale),
            .init(gpu, s, &self.lane, self.set, .f32, false, .scale),
            .init(gpu, s, &self.lane, self.set, .bf16, false, .tail),
        };
        self.swiglus = .{
            .init(gpu, s, &self.lane, self.set, false, .none),
            .init(gpu, s, &self.lane, self.set, true, .none),
            .init(gpu, s, &self.lane, self.set, false, .swapped),
        };
        self.active = true;
        errdefer self.deinitCases();
        for (&self.gemvs, 0..) |*item, i| {
            if ((i == 2 or i == 3) and !self.has_clusters) continue;
            try kernels.append(a, item.kernel());
        }
        for (&self.swiglus, 0..) |*item, i| {
            if (i == 1 and !self.has_clusters) continue;
            try kernels.append(a, item.kernel());
        }
        return self;
    }

    fn deinitCases(self: *Set) void {
        for (&self.gemvs) |*item| item.deinit();
        for (&self.swiglus) |*item| item.deinit();
    }

    pub fn deinit(self: *Set) void {
        if (self.active) {
            self.deinitCases();
            self.set.unload();
            self.lane.unload();
        }
        self.a.destroy(self);
    }
};

pub fn run(gpu: check_.Gpu) !void {
    try check_.expect(try gpu.ctx.capability() >= 80, "qmmf_skinny requires sm_80 or newer", .{});
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const set = try Set.init(gpu, stream, gpu.gpa, &list);
    defer set.deinit();
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, list.items, 0x534b494e, &tally);
    std.debug.print("SUMMARY qmmf_skinny gates 1-4: {d} pass, {d} fail; {d} controls red, {d} missed\n", .{ tally.passed, tally.failed, tally.controls_red, tally.controls_missed });
    try check_.expect(tally.failed == 0 and tally.controls_missed == 0, "qmmf_skinny contract failed", .{});
}
