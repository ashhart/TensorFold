//! act_rows.cu's tf_situ_rows under the contract against act_ref.situ, and controls launching it with wrong arguments.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const round_ = @import("act_round_check.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const bfr = core.bf16_round;
const aref = core.act_ref;

/// ERNIE 5.5's activation_situ_beta and activation_situ_linear_beta (Kimi K3's too).
const beta = 4;
const lin = 25;
/// The fp32 steps after the bf16 inputs: two divisions, two tanhf, expf, the sigmoid's add and division, four products.
const situ_ops = 20;

/// A launch with wrong arguments, so the reference at beta 4 and lin 25 must go red.
pub const Fault = enum { none, swapped_rows, no_clamp, swapped_betas };

/// A registration: the served kernel at ERNIE's betas or at another pair, or a control (a fault in its arguments).
pub const Entry = struct { name: []const u8, beta: f32 = beta, lin: f32 = lin, fault: Fault = .none };

pub const entries = [_]Entry{
    .{ .name = "cuda act tf_situ_rows (SiTU at beta 4, linear beta 25: ERNIE 5.5's shared expert and dense MLP)" },
    .{ .name = "cuda act tf_situ_rows at beta 2, linear beta 8", .beta = 2, .lin = 8 },
    .{ .name = "control: SiTU reading the up rows as the gate and the gate rows as the up", .fault = .swapped_rows },
    .{ .name = "control: SiTU with its up unclamped (linear beta 1e30)", .fault = .no_clamp },
    .{ .name = "control: SiTU with beta and linear beta swapped", .fault = .swapped_betas },
};

fn depth(_: c.Shape) usize {
    return 0;
}

pub fn spec(e: Entry) c.Spec {
    // rows x the MLP's width: the shared expert's 2,048 and layer 0's dense 14,336, decode rounds and prompt chunks
    return .{ .name = e.name, .accum = .none, .depth = depth, .ops = situ_ops, .out = .bf16, .tiles = .{ .{ .size = 16 }, .{ .size = 1024, .step = 64, .min = 64 }, .{} }, .served = &.{ .{ .rows = 1, .n = 2048, .k = 1 }, .{ .rows = 16, .n = 2048, .k = 1 }, .{ .rows = 512, .n = 2048, .k = 1 }, .{ .rows = 1, .n = 14336, .k = 1 }, .{ .rows = 128, .n = 14336, .k = 1 } } };
}

pub const Act = struct {
    rig: rig_.Rig,
    entry: Entry,
    act: *const cuda.act_rows.ActRows,
    arena: ?std.heap.ArenaAllocator = null,
    rows: usize = 0,
    n: usize = 0,
    a: []u16 = &.{}, // [gate | up] rows, as a fused gate_up projection writes them
    in: u64 = 0,
    out: u64 = 0,
    xs: u64 = 0,
    msg: [200]u8 = undefined,

    pub fn deinit(self: *Act) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(Act);

    pub fn kernel(self: *Act) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.fault != .none) .shapes else null };
    }

    pub fn prepare(self: *Act, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 64 != 0) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = std.heap.ArenaAllocator.init(self.rig.gpu.gpa);
        const al = self.arena.?.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.rows = shape.rows;
        self.n = shape.n;
        const n = shape.n;
        // gates in [-8, 8), some to 40 (tanh and the sigmoid saturated); ups in [-4, 4), some to 120 (past lin's knee)
        self.a = try al.alloc(u16, shape.rows * 2 * n);
        for (self.a, 0..) |*v, i| {
            const up = i % (2 * n) >= n;
            const big: f32 = if (i % 64 == 7) (if (up) 30 else 5) else 1;
            v.* = bfr.bits((rng.float(f32) * 2 - 1) * (if (up) @as(f32, 4) else 8) * big);
        }
        if (fill == .nonfinite) {
            const nan = std.math.nan(f32);
            const inf = std.math.inf(f32);
            const planted = [_]struct { usize, usize, f32 }{ .{ 0, n / 3, nan }, .{ 1, n / 2, inf }, .{ 2, n - 1, -inf }, .{ 3, n + 5, inf }, .{ 3, n + 9, nan } };
            for (planted) |p| if (p[0] < shape.rows) {
                self.a[p[0] * 2 * n + p[1]] = bfr.bits(p[2]);
            };
        }
        self.in = try self.rig.input(std.mem.sliceAsBytes(self.a));
        self.out = try self.rig.output(shape.rows * n * 2);
        self.xs = try self.rig.output(shape.rows * n / 64 * 4);
        return true;
    }

    pub fn run(self: *Act) !void {
        const e = self.entry;
        const ld = 2 * self.n;
        const swap = e.fault == .swapped_rows;
        const gate = if (swap) self.in + 2 * self.n else self.in;
        const up = if (swap) self.in else self.in + 2 * self.n;
        const b: f32 = if (e.fault == .swapped_betas) e.lin else e.beta;
        const l: f32 = switch (e.fault) {
            .no_clamp => 1e30,
            .swapped_betas => e.beta,
            else => e.lin,
        };
        try self.act.situ(self.rig.s, gate, ld, up, ld, self.out, self.xs, self.rows, self.n, b, l);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Act) usize {
        return self.rows * self.n;
    }

    /// act_ref.situ of output i of row `row`'s stored bf16 gate and up, at the entry's betas (a control keeps them).
    fn want(self: *const Act, row: usize, i: usize) f64 {
        const x: f64 = bfr.value(self.a[row * 2 * self.n + i]);
        const u: f64 = bfr.value(self.a[row * 2 * self.n + self.n + i]);
        return aref.situ(x, u, self.entry.beta, self.entry.lin);
    }

    pub fn reference(self: *Act, out: []f64, mag: []f64) !void {
        for (0..self.rows) |row| for (0..self.n) |i| {
            out[row * self.n + i] = self.want(row, i);
        };
        @memset(mag, 0);
    }

    /// Outputs within the bound of float64's SiTU (non-finite in its class), 64-value sums equal to the fp32 tree.
    pub fn check(self: *Act, _: g.Gate) !?[]const u8 {
        const al = self.arena.?.allocator();
        const total = self.count();
        const out = try al.alloc(u16, total);
        const xs = try al.alloc(f32, total / 64);
        @memcpy(std.mem.sliceAsBytes(out), try self.rig.bytes(self.out, total * 2));
        @memcpy(std.mem.sliceAsBytes(xs), try self.rig.bytes(self.xs, total / 64 * 4));
        const sp = spec(self.entry);
        for (0..self.rows) |row| {
            for (0..self.n) |i| {
                const w = self.want(row, i);
                const got: f64 = bfr.value(out[row * self.n + i]);
                const ok = if (std.math.isFinite(w)) std.math.isFinite(got) and @abs(got - w) <= c.boundExact(sp, w) else c.classOf(got) == c.classOf(w);
                if (!ok) return try std.fmt.bufPrint(&self.msg, "row {d} out[{d}] = {e} where float64's SiTU is {e}", .{ row, i, got, w });
            }
            for (0..self.n / 64) |j| {
                const t = round_.groupSum(out[row * self.n + 64 * j ..][0..64]);
                const s = xs[row * (self.n / 64) + j];
                if (@as(u32, @bitCast(s)) != @as(u32, @bitCast(t)) and !(std.math.isNan(s) and std.math.isNan(t)))
                    return try std.fmt.bufPrint(&self.msg, "row {d} sum {d} = {e} where the fp32 tree of the stored out gives {e}", .{ row, j, s, t });
            }
        }
        return null;
    }
};

/// Every entry's case, on the heap so the kernels' contexts stay put; appended to `kernels` as made.
pub const Group = struct {
    gpa: std.mem.Allocator,
    acts: [entries.len]Act = undefined,
    made: usize = 0,

    pub fn create(gpa: std.mem.Allocator, gpu: anytype, s: cuda.Stream, act: *const cuda.act_rows.ActRows, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const group = try gpa.create(Group);
        group.* = .{ .gpa = gpa };
        errdefer group.destroy();
        for (entries) |e| {
            group.acts[group.made] = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .act = act };
            group.made += 1;
            try kernels.append(gpa, group.acts[group.made - 1].kernel());
        }
        return group;
    }

    pub fn destroy(group: *Group) void {
        for (group.acts[0..group.made]) |*x| x.deinit();
        group.gpa.destroy(group);
    }
};

test "two served pairs of betas and one control a fault" {
    var served: usize = 0;
    var seen: std.EnumSet(Fault) = .empty;
    for (entries) |e| {
        if (e.fault == .none) served += 1 else seen.insert(e.fault);
    }
    try std.testing.expectEqual(@as(usize, 2), served);
    try std.testing.expectEqual(@as(usize, 3), seen.count());
}
