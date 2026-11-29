//! TP2 gather plus GLM post: the real stripe/epoch kernel versus the parent's frozen post, without a NIC.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const b16 = core.bf16_round;
const Gather = cuda.roce.Gather;
const Layout = cuda.roce.Layout;

fn depth(_: c.Shape) usize {
    return 7;
}
fn shapes(comptime hc: bool) [32]c.Shape {
    var out: [32]c.Shape = undefined;
    for (&out, 1..) |*s, rows| s.* = .{ .rows = rows, .n = if (hc) 4096 else 6144, .k = if (hc) 4 else 1 };
    return out;
}
const hc_shapes = shapes(true);
const residual_shapes = shapes(false);
pub const Case = struct {
    rig: rig_.Rig,
    raw: cuda.Function,
    fused: cuda.Function,
    baseline: cuda.Function,
    hc: bool,
    rank: u8,
    bad_peer: bool,
    stripes: u32,
    name: []const u8,
    seq: u32 = 0,
    graph: ?cuda.graph.Exec = null,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    parts: []f32 = &.{},
    x: []u16 = &.{},
    post: []f32 = &.{},
    comb: []f32 = &.{},
    dx: u64 = 0,
    dp: u64 = 0,
    dpost: u64 = 0,
    dcomb: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    region: cuda.DeviceBuffer = undefined,
    wire: Gather = undefined,
    gathered: u64 = 0,
    msg: [160]u8 = undefined,
    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = .{
            .name = self.name,
            .accum = .f32,
            .depth = depth,
            .ops = 6,
            .mids = 1,
            .out = .bf16,
            .in_place = true,
            .replaces = "roce_gather then the parent's GLM HC post or residual add",
            .nan = .{ .stated = "the parent's exceptional bytes and independent FP64 output classes" },
            .tiles = .{ .{ .size = 1, .step = 1, .min = 1 }, .{ .size = 1024, .step = 8, .min = 8 }, .{} },
            .served = if (self.hc) &hc_shapes else &residual_shapes,
            .sums = .{ .exact = true, .why = "rank-fold cancellation distinguishes FP16/BF16 sums; unchanged post FMAs also match frozen bytes" },
        }, .ctx = self, .vt = &vt, .control = if (self.bad_peer) .shapes else null };
    }
    pub fn deinit(self: *Case) void {
        self.rig.s.synchronize() catch {};
        if (self.graph) |*x| x.deinit();
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }
    fn streams(self: *const Case) usize {
        return if (self.hc) 4 else 1;
    }
    fn cells(self: *const Case) usize {
        return self.shape.rows * self.shape.n;
    }
    pub fn count(self: *const Case) usize {
        return self.cells() * self.streams();
    }
    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 32 or shape.n == 0 or shape.n % 8 != 0 or shape.n > 6144 or shape.k != self.streams()) return false;
        self.rig.s.synchronize() catch {};
        if (self.graph) |*x| x.deinit();
        self.graph = null;
        self.seq = 0;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        const n = self.cells();
        self.parts = try a.alloc(f32, 2 * n);
        self.x = try a.alloc(u16, self.count());
        self.post = try a.alloc(f32, shape.rows * 4);
        self.comb = try a.alloc(f32, shape.rows * 16);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.parts) |*v| v.* = rng.float(f32) * 4 - 2;
        for (self.x) |*v| v.* = b16.bits(rng.float(f32) * 4 - 2);
        for (self.post) |*v| v.* = 0.25 + rng.float(f32);
        for (self.comb) |*v| v.* = rng.float(f32) * 2 - 1;
        if (fill == .stress) {
            @memset(self.parts[0..n], 1048576);
            @memset(self.parts[n..], -1047552);
            @memset(self.x, 0);
            @memset(self.post, 1);
            @memset(self.comb, 0);
        } else {
            self.parts[0] = 1;
            self.parts[n] = 3;
            for (0..self.streams()) |s| self.x[s * shape.n] = 0;
            self.post[0] = 1;
            // Signed zeros and BF16 subnormal nodes accompany ordinary rows in the exact replacement comparison.
            if (n > 7) {
                self.parts[1] = -0.0;
                self.parts[n + 1] = 0.0;
                self.parts[2] = @bitCast(@as(u32, 0x00010000));
                self.parts[n + 2] = 0;
            }
        }
        if (fill == .nonfinite) for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, i| {
            if (i * 8 < n) self.parts[i * 8] = v;
        };
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.dp = try self.rig.input(std.mem.sliceAsBytes(self.parts));
        self.dpost = try self.rig.input(std.mem.sliceAsBytes(self.post));
        self.dcomb = try self.rig.input(std.mem.sliceAsBytes(self.comb));
        self.out = try self.rig.output(self.count() * 2);
        self.base = try self.rig.scratch(self.count() * 2);
        self.gathered = try self.rig.scratch(n * 2 * 4);
        self.wire = undefined;
        self.wire.d = self.rig.gpu.d;
        self.wire.f = self.raw;
        self.wire.post_fn = self.fused;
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
    fn resetWire(self: *Case, bad: bool, out: u64) !void {
        const n = self.cells();
        const peer: usize = if (bad) self.rank else 1 - self.rank;
        const bytes = std.mem.sliceAsBytes(self.parts[peer * n ..][0..n]);
        for (0..2) |slot| try self.region.uploadAsync(self.wire.layout.recv + slot * self.wire.layout.slot_bytes, bytes, self.rig.s.handle);
        var flags: [128]u32 = @splat(0);
        const seq = self.seq + 1;
        for (0..2) |slot| {
            for (0..self.stripes) |h| flags[((slot * self.stripes) + h) * 32] = seq;
        }
        try self.region.uploadAsync(self.wire.layout.flags, std.mem.sliceAsBytes(&flags), self.rig.s.handle);
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(out, self.dx, self.count() * 2, self.rig.s.handle), "cuMemcpyDtoDAsync");
    }
    pub fn run(self: *Case) !void {
        try self.resetWire(self.bad_peer, self.out);
        if (self.graph == null) {
            try cuda.graph.beginCapture(self.rig.s, .thread_local);
            var capturing = true;
            defer if (capturing) {
                if (cuda.graph.endCapture(self.rig.s)) |raw| {
                    var gg = raw;
                    gg.deinit();
                } else |_| {}
            };
            if (!try self.wire.gatherPost(self.rig.s.handle, self.dp + self.rank * self.cells() * 4, self.gathered, .{ .x = self.out, .out = self.out, .post = self.dpost, .comb = self.dcomb, .rows = self.shape.rows, .dims = self.shape.n, .hc = self.hc })) return error.GatherPostNotSelected;
            var graph = try cuda.graph.endCapture(self.rig.s);
            capturing = false;
            defer graph.deinit();
            self.graph = try graph.instantiate();
        }
        try self.graph.?.launchOn(self.rig.s);
        self.seq += 1;
        try self.rig.s.synchronize();
    }
    pub fn replaced(self: *Case) ![]const u8 {
        try self.resetWire(false, self.base);
        try self.wire.gather(self.rig.s.handle, self.dp + self.rank * self.cells() * 4, self.gathered, self.cells() * 4);
        self.seq += 1;
        var args: cuda.Args = .{};
        inline for (.{ self.base, self.base, self.gathered }) |v| args.add(v);
        if (self.hc) inline for (.{ self.dpost, self.dcomb }) |v| args.add(v);
        args.add(@as(i64, @intCast(self.cells())));
        args.add(@as(i64, @intCast(self.shape.n)));
        args.add(@as(i32, 2));
        try cuda.launch.launch(self.baseline, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast((self.shape.n + 1023) / 1024) }, .block = .{ .x = 128 } }, self.rig.s, &args);
        return self.rig.bytes(self.base, self.count() * 2);
    }
    fn expected(self: *const Case, at: usize, acc: ?c.Accum, order: g.Order) struct { value: f64, mag: f64 } {
        const d = self.shape.n;
        const r = at / (self.streams() * d);
        const s = at / d % self.streams();
        const col = at % d;
        const i = r * d + col;
        const terms = [2]f64{ self.parts[i], self.parts[self.cells() + i] };
        const sum = if (acc) |a| core.contract.rows.sumIn(a, order, &terms) else terms[0] + terms[1];
        const branch: f64 = b16.value(b16.bits(@floatCast(sum)));
        if (!self.hc) {
            const x: f64 = b16.value(self.x[at]);
            return .{ .value = x + branch, .mag = @abs(x) + @abs(terms[0]) + @abs(terms[1]) };
        }
        var value: f64 = branch * self.post[r * 4 + s];
        var mag: f64 = (@abs(terms[0]) + @abs(terms[1])) * @abs(self.post[r * 4 + s]);
        for (0..4) |t| {
            const term = @as(f64, b16.value(self.x[(r * 4 + t) * d + col])) * self.comb[r * 16 + t * 4 + s];
            value += term;
            mag += @abs(term);
        }
        return .{ .value = value, .mag = mag };
    }
    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*w, *m, i| {
            const e = self.expected(i, null, .sequential);
            w.* = e.value;
            m.* = e.mag;
        }
    }
    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (out, 0..) |*w, i| w.* = self.expected(i, acc, order).value;
    }
    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        if (gate != .nonfinite) return null;
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const base = try self.replaced();
        if (!std.mem.eql(u8, got, base)) return "exceptional bytes differ from frozen post";
        for (0..self.count()) |i| if (c.classOf(c.read(.bf16, got, i)) != c.classOf(self.expected(i, null, .sequential).value)) return "exceptional class differs from independent FP64";
        return null;
    }
};

const Entry = struct { hc: bool, rank: u8, stripes: u32, bad: bool, name: []const u8 };
pub const entries = blk: {
    var values: [16]Entry = undefined;
    var i: usize = 0;
    for ([_]bool{ true, false }) |hc| for (0..2) |rank| for ([_]u32{ 1, 2 }) |stripes| for ([_]bool{ false, true }) |bad| {
        values[i] = .{ .hc = hc, .rank = rank, .stripes = stripes, .bad = bad, .name = std.fmt.comptimePrint("{s}GLM TP2 {s} gather/post rank {d}, {d} stripe(s){s}", .{ if (bad) "control: " else "cuda ", if (hc) "HC" else "residual", rank, stripes, if (bad) ": own shard twice" else "" }) };
        i += 1;
    };
    break :blk values;
};
pub const Set = struct {
    mod: ?cuda.Module = null,
    cases: [entries.len]Case = undefined,
    used: usize = 0,
    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, controls: cuda.Module, kernels: *std.ArrayList(g.Kernel)) !void {
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.roce_gather);
        for (entries) |e| {
            const x = &self.cases[self.used];
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .raw = try self.mod.?.function("roce_gather"), .fused = try self.mod.?.function("roce_gather_post"), .baseline = try controls.function(if (e.hc) "tf_ctl_glm_hc_post_base" else "tf_ctl_glm_residual_base"), .hc = e.hc, .rank = e.rank, .stripes = e.stripes, .bad_peer = e.bad, .name = e.name };
            self.used += 1;
            try kernels.append(gpu.gpa, x.kernel());
        }
    }

    pub fn deinit(self: *Set) void {
        for (self.cases[0..self.used]) |*x| x.deinit();
        if (self.mod) |*m| m.unload();
    }
};
