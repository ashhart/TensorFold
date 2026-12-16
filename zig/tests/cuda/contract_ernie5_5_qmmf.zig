//! Compare the three ERNIE FP8G bulk entries with the same K slices on the ordinary lane.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;
const Dense = core.contract.dense.Dense;
const q = cuda.qmmf;
const Bulk = @import("ernie5_5").qmmf_bulk.Bulk;

const plain = [_]c.Shape{
    .{ .rows = 2048, .n = 8192, .k = 1024 },
    .{ .rows = 1024, .n = 7168, .k = 4096 },
};
const fused_bf16 = [_]c.Shape{
    .{ .rows = 1024, .n = 576, .k = 4096 },
    .{ .rows = 2048, .n = 1024, .k = 4096 },
    .{ .rows = 1024, .n = 4096, .k = 1024 },
};
const fused_fp32 = [_]c.Shape{
    .{ .rows = 1024, .n = 4096, .k = 4096 },
    .{ .rows = 2048, .n = 4096, .k = 7168 },
};

fn depth(shape: c.Shape) usize {
    return shape.k / 16 + 24;
}

fn spec(out: q.Out, fused: bool, control: bool) c.Spec {
    return .{
        .name = if (control) "control: ERNIE FP8G bulk scaled 1.5x" else switch (out) {
            .bf16 => if (fused) "ernie5_5 FP8G bulk bf16 fused" else "ernie5_5 FP8G bulk bf16 plain",
            .f32 => "ernie5_5 FP8G bulk fp32 fused",
        },
        .accum = .f32,
        .depth = depth,
        .ops = 1,
        .out = if (out == .f32) .f32 else .bf16,
        .replaces = "qmmf FP8G 64x64 with identical pinned K slices",
        .tiles = .{
            .{ .size = 128 },
            .{ .size = 128, .min = 128 },
            .{ .size = 1024, .step = 256, .min = 1024 },
        },
        .served = if (!fused) &plain else if (out == .bf16) &fused_bf16 else &fused_fp32,
    };
}

pub const Product = struct {
    rig: Rig,
    lane: *const q.Lane,
    bulk: Bulk,
    format: q.Out,
    fused: bool,
    control: bool = false,
    d: ?Dense = null,
    w: q.Weight = undefined,
    x: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    part: u64 = 0,

    pub fn deinit(self: *Product) void {
        if (self.d) |d| d.deinit();
        self.rig.deinit();
    }
    const vt = g.hooks(Product);
    pub fn kernel(self: *Product) g.Kernel {
        return .{ .spec = spec(self.format, self.fused, self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }
    fn width(self: *const Product) usize {
        return if (self.format == .f32) 4 else 2;
    }
    pub fn prepare(self: *Product, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.reset();
        const n = shape.n;
        const k = shape.k;
        if (shape.rows == 0 or n < 128 or k < 1024 or k % 256 != 0) return false;
        const sk = if (self.fused) q.splitK(n, k) else 1;
        if (self.fused and sk == 1) return false;
        const a = self.rig.gpu.gpa;
        const d = try Dense.init(a, shape, 1);
        self.d = d;
        d.fillX(fill, seed, 16);
        const weights = try a.alloc(u8, n * k);
        defer a.free(weights);
        var prng = std.Random.DefaultPrng.init(seed ^ 0xe43);
        const rng = prng.random();
        const integers = [_]u8{ 0x38, 0x40, 0x44, 0x48, 0x4a, 0x4c, 0x4e };
        for (weights) |*v| {
            v.* = if (fill == .stress) integers[rng.uintLessThan(usize, integers.len)] else rng.int(u8);
            if ((v.* & 127) == 127) v.* ^= 1;
        }
        if (fill == .stress) for (0..n) |j| for (k / 2..k) |i| {
            weights[j * k + i] = weights[j * k + i - k / 2] | 0x80;
        };
        const npad = cuda.fp8.padded(n);
        const kb = k / 128;
        const inv = try a.alloc(f32, npad / 128 * kb);
        defer a.free(inv);
        for (inv) |*v| v.* = if (fill == .stress) 1 else 0.25 + rng.float(f32);
        for (d.w, weights, 0..) |*o, v, i| {
            o.* = core.quant.fp8.e4m3(v) * inv[(i / k / 128) * kb + (i % k) / 128];
        }
        const pack = try a.alloc(u8, npad * k);
        defer a.free(pack);
        const tiles = try a.alloc(f32, npad * (k / q.group));
        defer a.free(tiles);
        cuda.fp8.packCodes(pack, weights, n, k);
        cuda.fp8.packScales(tiles, inv, n, k);
        const codes = try self.rig.input(pack);
        const scales = try self.rig.input(std.mem.sliceAsBytes(tiles));
        self.w = try q.pinned(cuda.fp8.weight(codes, scales, n, k), sk);
        self.x = try self.rig.input(std.mem.sliceAsBytes(d.x));
        const bytes = self.count() * self.width();
        self.out = try self.rig.output(bytes);
        self.base = try self.rig.scratch(bytes);
        const partials = self.lane.partBytes(shape.rows, self.w);
        self.part = if (partials == 0) 0 else try self.rig.scratch(partials);
        return true;
    }
    pub fn run(self: *Product) !void {
        const shape = self.d.?.shape;
        var w = self.w;
        if (self.control) w.scale = 1.5;
        try self.bulk.tile(self.rig.s, self.x, shape.k, shape.rows, w, self.out, self.format);
        try self.rig.s.synchronize();
    }
    pub fn replaced(self: *Product) ![]const u8 {
        const h = self.d.?.shape;
        try self.lane.matmulOut(self.rig.s, self.x, h.k, h.rows, self.w, self.base, self.format, self.part);
        return self.rig.bytes(self.base, self.count() * self.width());
    }
    pub fn count(self: *Product) usize {
        return self.d.?.outputs();
    }
    pub fn reference(self: *Product, want: []f64, magnitude: []f64) !void {
        try self.d.?.reference(want, magnitude);
    }
    pub fn simulate(self: *Product, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.d.?.simulate(acc, order, out);
    }
};

pub const Set = struct {
    products: [4]Product,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, lane: *const q.Lane, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !?*Set {
        if (try gpu.ctx.capability() != 121 or try gpu.ctx.attribute(.multiprocessor_count) != 48) return null;
        const bulk = try Bulk.load(lane, gpu.ctx);
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        for (&set.products, 0..) |*p, i| {
            p.* = .{
                .rig = .{ .gpu = gpu, .s = s },
                .lane = lane,
                .bulk = bulk,
                .format = if (i == 2) .f32 else .bf16,
                .fused = i != 0,
                .control = i == 3,
            };
            try list.append(a, p.kernel());
        }
        return set;
    }
    pub fn deinit(self: *Set) void {
        const a = self.products[0].rig.gpu.gpa;
        for (&self.products) |*p| p.deinit();
        a.destroy(self);
    }
};

pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var lane = try q.Lane.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer lane.unload();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(gpu.gpa);
    const set = try Set.init(gpu, s, &lane, gpu.gpa, &kernels) orelse return error.ExpectedGb10;
    defer set.deinit();
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, kernels.items, 0xe43, &tally);
    std.debug.print("SUMMARY ernie5_5 FP8G bulk: {d} pass, {d} fail, {d} controls red, {d} missed\n", .{
        tally.passed, tally.failed, tally.caught, tally.missed,
    });
    try check.expect(tally.problems() == 0 and tally.passed == 3 and tally.caught == 1, "FP8G bulk contract", .{});
}
