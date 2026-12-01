//! The separate shared slot, captured with event edges, versus the frozen slot-copy/combine path.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const c = core.contract.spec;
const g = core.contract.gates;
fn depth(_: c.Shape) usize {
    return 9;
}
const served = blk: {
    var v: [64]c.Shape = undefined;
    for ([_]usize{ 4096, 6144 }, 0..) |n, w| for (1..33) |rows| {
        v[w * 32 + rows - 1] = .{ .rows = rows, .n = n, .k = 9 };
    };
    break :blk v;
};
pub const Case = struct {
    rig: rig_.Rig,
    side: cuda.Stream,
    fork: cuda.Event,
    join: cuda.Event,
    raw: cuda.Function,
    fused: cuda.Function,
    put: cuda.Function,
    bad: bool,
    graph: ?cuda.graph.Exec = null,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    routed: []f32 = &.{},
    shared: []f32 = &.{},
    weights: []f32 = &.{},
    y: u64 = 0,
    tail: u64 = 0,
    wts: u64 = 0,
    slot: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    const vt = g.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = .{
            .name = if (self.bad) "control: GLM shared slot: omit shared" else "cuda GLM separate shared slot, captured fork/join",
            .accum = .f32,
            .depth = depth,
            .out = .f32,
            .replaces = "shared down to sy, put_slot, ordered combine",
            .nan = .{ .stated = "frozen combine's exceptional bytes and FP64 classes" },
            .tiles = .{ .{ .size = 1, .step = 1, .min = 1 }, .{ .size = 1024, .step = 8, .min = 8 }, .{} },
            .served = &served,
            .sums = .{ .exact = true, .why = "FP32 cancellation fixture, fixed FMA order from the old kernel" },
        }, .ctx = self, .vt = &vt, .control = if (self.bad) .shapes else null };
    }
    pub fn count(self: *const Case) usize {
        return self.shape.rows * self.shape.n;
    }
    pub fn deinit(self: *Case) void {
        self.rig.s.synchronize() catch {};
        self.side.synchronize() catch {};
        if (self.graph) |*v| v.deinit();
        self.join.deinit();
        self.fork.deinit();
        self.side.deinit();
        if (self.arena) |*v| v.deinit();
        self.rig.deinit();
    }
    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 32 or shape.n == 0 or shape.n > 6144 or shape.n % 8 != 0 or shape.k != 9) return false;
        try self.rig.s.synchronize();
        try self.side.synchronize();
        if (self.graph) |*v| v.deinit();
        self.graph = null;
        self.rig.reset();
        if (self.arena) |*v| v.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        const n = self.count();
        self.routed = try a.alloc(f32, n * 9);
        self.shared = try a.alloc(f32, n);
        self.weights = try a.alloc(f32, shape.rows * 9);
        var rng_ = std.Random.DefaultPrng.init(seed);
        const rng = rng_.random();
        for (self.routed) |*v| v.* = rng.float(f32) * 4 - 2;
        for (self.shared) |*v| v.* = rng.float(f32) * 4 - 2;
        for (self.weights) |*v| v.* = rng.float(f32) + 0.125;
        for (0..shape.rows) |r| {
            for (0..shape.n) |i| self.routed[(r * 9 + 8) * shape.n + i] = std.math.nan(f32);
            // A missed join or old interleaved slot read observes poison, never a previous successful result.
            if (fill == .stress) {
                for (0..8) |k| for (0..shape.n) |i| {
                    self.routed[(r * 9 + k) * shape.n + i] = if (k == 0) 1048576 else if (k == 1) -1047552 else 0;
                };
                @memset(self.shared[r * shape.n ..][0..shape.n], 2);
                @memset(self.weights[r * 9 ..][0..9], 1);
            } else {
                for (0..8) |k| self.routed[(r * 9 + k) * shape.n] = 0;
                self.shared[r * shape.n] = 2;
                self.weights[r * 9 + 8] = 1;
            }
        }
        if (fill == .nonfinite) {
            self.shared[0] = std.math.nan(f32);
            if (n > 8) self.shared[8] = std.math.inf(f32);
            if (n > 16) self.shared[16] = -std.math.inf(f32);
        }
        self.y = try self.rig.input(std.mem.sliceAsBytes(self.routed));
        self.tail = try self.rig.input(std.mem.sliceAsBytes(self.shared));
        self.wts = try self.rig.input(std.mem.sliceAsBytes(self.weights));
        self.slot = try self.rig.scratch(n * 4);
        self.base = try self.rig.scratch(n * 4);
        self.out = try self.rig.output(n * 4);
        return true;
    }
    fn launch(self: *Case, f: cuda.Function, y: u64, separate: bool, out: u64) !void {
        var args: cuda.Args = .{};
        args.add(y);
        if (separate) args.add(self.slot) else args.add(@as(c_int, 1));
        inline for (.{ self.wts, out, @as(i64, @intCast(self.shape.n)), @as(c_int, 9) }) |v| args.add(v);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast((self.shape.n + 1023) / 1024) }, .block = .{ .x = 128 } }, self.rig.s, &args);
    }
    pub fn run(self: *Case) !void {
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemsetD8Async(self.slot, 0xff, self.count() * 4, self.rig.s.handle), "cuMemsetD8Async");
        if (self.graph == null) {
            try cuda.graph.beginCapture(self.rig.s, .thread_local);
            var capturing = true;
            defer if (capturing) {
                if (cuda.graph.endCapture(self.rig.s)) |raw| {
                    var gg = raw;
                    gg.deinit();
                } else |_| {}
            };
            try self.fork.record(self.rig.s);
            try self.side.wait(self.fork);
            if (self.bad) {
                try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemsetD8Async(self.slot, 0, self.count() * 4, self.side.handle), "cuMemsetD8Async");
            } else try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(self.slot, self.tail, self.count() * 4, self.side.handle), "cuMemcpyDtoDAsync");
            try self.join.record(self.side);
            try self.rig.s.wait(self.join);
            try self.launch(self.fused, self.y, true, self.out);
            var graph = try cuda.graph.endCapture(self.rig.s);
            capturing = false;
            defer graph.deinit();
            self.graph = try graph.instantiate();
        }
        try self.graph.?.launchOn(self.rig.s);
        try self.rig.s.synchronize();
    }
    pub fn replaced(self: *Case) ![]const u8 {
        const y = try self.rig.scratch(self.routed.len * 4);
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(y, self.y, self.routed.len * 4, self.rig.s.handle), "cuMemcpyDtoDAsync");
        var args: cuda.Args = .{};
        inline for (.{ self.tail, y, @as(c_int, @intCast(self.shape.rows)), @as(c_int, @intCast(self.shape.n)), @as(c_int, 9), @as(c_int, 8), @as(c_int, 0) }) |v| args.add(v);
        try cuda.launch.launch(self.put, .{ .grid = .{ .x = @intCast((self.count() + 255) / 256) }, .block = .{ .x = 256 } }, self.rig.s, &args);
        try self.launch(self.raw, y, false, self.base);
        return self.rig.bytes(self.base, self.count() * 4);
    }
    fn terms(self: *const Case, at: usize) [9]f64 {
        const r = at / self.shape.n;
        const col = at % self.shape.n;
        var t: [9]f64 = undefined;
        for (&t, 0..) |*v, k| v.* = @as(f64, if (k == 8) self.shared[at] else self.routed[(r * 9 + k) * self.shape.n + col]) * self.weights[r * 9 + k];
        return t;
    }
    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*w, *m, i| {
            w.* = 0;
            m.* = 0;
            for (self.terms(i)) |v| {
                w.* += v;
                m.* += @abs(v);
            }
        }
    }
    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (out, 0..) |*v, i| {
            const t = self.terms(i);
            v.* = core.contract.rows.sumIn(acc, order, &t);
        }
    }
    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        if (gate != .nonfinite) return null;
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        if (!std.mem.eql(u8, got, try self.replaced())) return "shared exceptional bytes differ from frozen combine";
        for (0..self.count()) |i| {
            var want: f64 = 0;
            for (self.terms(i)) |v| want += v;
            if (c.classOf(c.read(.f32, got, i)) != c.classOf(want)) return "shared exceptional class differs from FP64";
        }
        return null;
    }
};
pub const Set = struct {
    mod: ?cuda.Module = null,
    ops: ?cuda.Module = null,
    cases: [2]Case = undefined,
    used: usize = 0,
    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, controls: cuda.Module, kernels: *std.ArrayList(g.Kernel)) !void {
        try kernels.ensureUnusedCapacity(gpu.gpa, self.cases.len);
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.glm_glue);
        self.ops = try cuda.Module.load(gpu.d, cuda.kernels.glm_ops);
        for (0..2) |i| {
            var side = try cuda.Stream.init(gpu.d, true);
            errdefer if (self.used == i) side.deinit();
            var fork = try cuda.Event.init(gpu.d, false);
            errdefer if (self.used == i) fork.deinit();
            var join = try cuda.Event.init(gpu.d, false);
            errdefer if (self.used == i) join.deinit();
            const x = &self.cases[i];
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .side = side, .fork = fork, .join = join, .raw = try controls.function("tf_ctl_glm_combine_base"), .fused = try self.mod.?.function("tf_glm_combine_shared"), .put = try self.ops.?.function("tf_glm_put_slot"), .bad = i == 1 };
            self.used += 1;
            kernels.appendAssumeCapacity(x.kernel());
        }
    }
    pub fn deinit(self: *Set) void {
        for (self.cases[0..self.used]) |*v| v.deinit();
        if (self.ops) |*m| m.unload();
        if (self.mod) |*m| m.unload();
    }
};
