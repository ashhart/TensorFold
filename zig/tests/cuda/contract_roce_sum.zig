//! Flash Next's TP2 FP32 rank sum over RoCE: the real stripe/epoch kernel against rank 0 + rank 1, without a NIC.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const Gather = cuda.roce.Gather;
const Layout = cuda.roce.Layout;

/// One fp32 add a value: rank 0's shard plus rank 1's.
fn depth(_: c.Shape) usize {
    return 1;
}
/// cuda_moe_native.zig's rank sum: y [pairs, 2560] with 11 slots a decode row, every size within the 4 MiB cap.
pub const served = blk: {
    var out: [6]c.Shape = undefined;
    for (&out, 0..) |*s, i| s.* = .{ .rows = 11 << i, .n = 2560, .k = 2 };
    break :blk out;
};
pub const Case = struct {
    rig: rig_.Rig,
    sum_fn: cuda.Function,
    rank: u8,
    bad_peer: bool,
    stripes: u32,
    name: []const u8,
    seq: u32 = 0,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    parts: []f32 = &.{},
    oracle: []f32 = &.{},
    dp: u64 = 0,
    out: u64 = 0,
    region: cuda.DeviceBuffer = undefined,
    wire: Gather = undefined,
    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = .{
            .name = self.name,
            .accum = .f32,
            .depth = depth,
            .out = .f32,
            .in_place = true,
            .replaces = "NCCL's TP2 FP32 all-reduce sum (one IEEE fp32 add of rank 0's and rank 1's values)",
            .tiles = .{ .{ .size = 11, .step = 1, .min = 1 }, .{ .size = 1024, .step = 4, .min = 4 }, .{} },
            .served = &served,
            .sums = .{ .exact = true, .why = "2^20 and 1024 - 2^20 sum exactly in fp32; fp16 overflows and bf16 drops the 1024" },
        }, .ctx = self, .vt = &vt, .control = if (self.bad_peer) .shapes else null };
    }
    pub fn deinit(self: *Case) void {
        self.rig.s.synchronize() catch {};
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }
    pub fn count(self: *const Case) usize {
        return self.shape.rows * self.shape.n;
    }
    /// The exact replacement oracle: rank 0's value plus rank 1's, one fp32 add rounded to nearest even.
    pub fn rankSum(parts: []const f32, n: usize, out: []f32) void {
        for (out, parts[0..n], parts[n..][0..n]) |*o, a, b| o.* = a + b;
    }
    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 4 != 0 or shape.k != 2 or shape.rows * shape.n * 4 > 4 << 20) return false;
        self.rig.s.synchronize() catch {};
        self.seq = 0;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        const n = self.count();
        self.parts = try a.alloc(f32, 2 * n);
        self.oracle = try a.alloc(f32, n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.parts) |*v| v.* = rng.float(f32) * 4 - 2;
        if (fill == .stress) {
            @memset(self.parts[0..n], 1048576);
            @memset(self.parts[n..], -1047552);
        } else if (n > 3) {
            // Signed zeros and an fp32 subnormal ride along in the exact replacement comparison.
            self.parts[1] = -0.0;
            self.parts[n + 1] = 0.0;
            self.parts[2] = @bitCast(@as(u32, 0x00010000));
            self.parts[n + 2] = 0;
        }
        if (fill == .nonfinite) for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, i| {
            if (i * 4 < n) self.parts[i * 4] = v;
        };
        rankSum(self.parts, n, self.oracle);
        self.dp = try self.rig.input(std.mem.sliceAsBytes(self.parts));
        self.out = try self.rig.output(n * 4);
        self.wire = undefined;
        self.wire.d = self.rig.gpu.d;
        self.wire.sum_f32_fn = self.sum_fn;
        self.wire.rank = self.rank;
        self.wire.world = 2;
        self.wire.layout = Layout.of(n * 4, 2);
        self.region = .{ .d = self.rig.gpu.d, .ptr = try self.rig.scratch(self.wire.layout.total), .len = self.wire.layout.total };
        self.wire.region_dev = self.region.ptr;
        self.wire.counters = .{ .d = self.rig.gpu.d, .ptr = try self.rig.scratch(256), .len = 256 };
        self.wire.plan = .{};
        self.wire.plan.stripes = self.stripes;
        self.wire.max_bytes = n * 4;
        self.wire.gathers = 0;
        return true;
    }
    /// The peer's shard in both recv slots, its stripes' flags at the next epoch, this rank's shard into the output.
    fn resetWire(self: *Case) !void {
        const n = self.count();
        const peer: usize = if (self.bad_peer) self.rank else 1 - self.rank;
        const bytes = std.mem.sliceAsBytes(self.parts[peer * n ..][0..n]);
        for (0..2) |slot| try self.region.uploadAsync(self.wire.layout.recv + slot * self.wire.layout.slot_bytes, bytes, self.rig.s.handle);
        var flags: [128]u32 = @splat(0);
        for (0..2) |slot| {
            for (0..self.stripes) |h| flags[((slot * self.stripes) + h) * 32] = self.seq + 1;
        }
        try self.region.uploadAsync(self.wire.layout.flags, std.mem.sliceAsBytes(&flags), self.rig.s.handle);
        const own = self.dp + @as(u64, self.rank) * n * 4;
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(self.out, own, n * 4, self.rig.s.handle), "cuMemcpyDtoDAsync");
    }
    pub fn run(self: *Case) !void {
        try self.resetWire();
        if (!try self.wire.sumF32(self.rig.s.handle, self.out, self.count() * 4)) return error.RoceSumNotSelected;
        self.seq += 1;
        try self.rig.s.synchronize();
    }
    pub fn replaced(self: *Case) ![]const u8 {
        return std.mem.sliceAsBytes(self.oracle);
    }
    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        const n = self.count();
        for (want, mag, 0..) |*w, *m, i| {
            const a: f64 = self.parts[i];
            const b: f64 = self.parts[n + i];
            w.* = a + b;
            m.* = @abs(a) + @abs(b);
        }
    }
    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const n = self.count();
        for (out, 0..) |*w, i| {
            const terms = [2]f64{ self.parts[i], self.parts[n + i] };
            w.* = core.contract.rows.sumIn(acc, order, &terms);
        }
    }
};

const Entry = struct { rank: u8, stripes: u32, bad: bool, name: []const u8 };
pub const entries = blk: {
    var values: [8]Entry = undefined;
    var i: usize = 0;
    for (0..2) |rank| for ([_]u32{ 1, 2 }) |stripes| for ([_]bool{ false, true }) |bad| {
        values[i] = .{ .rank = rank, .stripes = stripes, .bad = bad, .name = std.fmt.comptimePrint("{s}Flash Next TP2 roce_sum_f32 rank {d}, {d} stripe(s){s}", .{ if (bad) "control: " else "cuda ", rank, stripes, if (bad) ": own shard twice" else "" }) };
        i += 1;
    };
    break :blk values;
};
pub const Set = struct {
    mod: ?cuda.Module = null,
    cases: [entries.len]Case = undefined,
    used: usize = 0,
    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.roce_gather);
        for (entries) |e| {
            const x = &self.cases[self.used];
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .sum_fn = try self.mod.?.function("roce_sum_f32"), .rank = e.rank, .stripes = e.stripes, .bad_peer = e.bad, .name = e.name };
            self.used += 1;
            try kernels.append(gpu.gpa, x.kernel());
        }
    }

    pub fn deinit(self: *Set) void {
        for (self.cases[0..self.used]) |*x| x.deinit();
        if (self.mod) |*m| m.unload();
    }
};
