//! Inkling 2's XPU experts: the activation over every bf16 gate and up, and the sum of a row's expert outputs.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const X = @import("inkling2_experts_xpu");
const rig_ = @import("contract_rig.zig");
const shim = @import("contract_inkling2_dev.zig");
const model = @import("contract_inkling2_experts_model.zig");
const probe_ = @import("contract_inkling2_experts_probe.zig");

const c = core.spec;
const g = core.gates;
const E = X.Experts(shim);

fn probeRun(ctx: *anyopaque, f: model.Fn, in: []const f32, out: []f32) anyerror!void {
    const rig: *rig_.Rig = @ptrCast(@alignCast(ctx));
    try probe_.run(rig, f, in, out);
}

fn depth(s: c.Shape) usize {
    return s.k / 16;
}

// ---- the activation: every bf16 value as gate, every one as up, against the others' fixed multiples ----

/// The (gate, up) weight pairs, as NVFP4 codes of columns 0 of rows 2p, 2p + 1 (e2m1 index, bit 3 the sign)
const pairs = [_][2]u8{
    .{ 2, 2 }, .{ 2, 1 }, .{ 2, 11 }, .{ 2, 7 }, .{ 2, 0 }, .{ 1, 2 }, .{ 11, 2 }, .{ 7, 2 }, .{ 0, 2 },
};
const sweep_k = 128;
const sweep_n = 32; // stored rows: 16 pairs, the first nine as above, the rest repeating the first

pub const Sweep = struct {
    rig: rig_.Rig,
    kern: E.Kernels,
    para: xpu.Kernel,
    arena: std.heap.ArenaAllocator,
    label: [160]u8 = undefined,
    msg: [200]u8 = undefined,
    rows: usize = 0,
    x: []u16 = &.{},
    d: struct { lay: X.Layer = undefined, grp: ?*anyopaque = null, x: ?*anyopaque = null, out: ?*anyopaque = null, junk: ?*anyopaque = null } = .{},

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev) !Sweep {
        var kern = try E.Kernels.load(&dev.ctx, rig_.blob(.experts), .{ .hidden = sweep_k, .inter = 128, .experts = 1, .topk = 1 });
        errdefer kern.unload();
        kern.geometry.inter = sweep_n / 2; // a launch's rows are its own: the sweep stores 16 pairs
        var para = try dev.kernel(.experts_controls, "tf_parasite", .{ 64, 1, 1 });
        errdefer para.deinit();
        return .{ .rig = .{ .a = a, .dev = dev }, .kern = kern, .para = para, .arena = .init(a) };
    }

    pub fn deinit(self: *Sweep) void {
        self.para.deinit();
        self.kern.unload();
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Sweep) g.Kernel {
        var s: c.Spec = .{ .name = "", .accum = .none, .depth = depth, .ops = 8, .out = .bf16, .served = &.{.{ .rows = 65536, .n = sweep_n, .k = sweep_k }} };
        s.tiles = .{ .{ .size = 8 }, .{}, .{} };
        s.name = std.fmt.bufPrint(&self.label, "inkling2 xpu experts SwiGLU over every bf16 gate and every bf16 up (65,536 values each), against the host model", .{}) catch "sweep";
        return .{ .spec = s, .ctx = self, .vt = &vt };
    }

    const vt = g.hooks(Sweep);

    pub fn count(self: *Sweep) usize {
        return self.rows * sweep_n / 2;
    }

    pub fn prepare(self: *Sweep, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        _ = seed;
        if (shape.n != sweep_n or shape.k != sweep_k or shape.rows == 0 or shape.rows % 8 != 0 or shape.rows > 65536) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.rows = shape.rows;
        // the weights: column 0 of each row holds the pair's code, scale 1, factor 1, the rest zero
        const codes = try a.alloc(u8, sweep_n * sweep_k / 2);
        @memset(codes, 0);
        for (0..sweep_n / 2) |p| {
            const pr = pairs[if (p < pairs.len) p else 0];
            codes[(2 * p) * (sweep_k / 2)] = pr[0];
            codes[(2 * p + 1) * (sweep_k / 2)] = pr[1];
        }
        const scales = try a.alloc(u8, sweep_n * sweep_k / 16);
        @memset(scales, 0x38);
        var fac = [1]f32{1.0};
        const pc = try a.alloc(u32, codes.len / 4);
        const ps = try a.alloc(u8, scales.len);
        try X.pack.pack(codes, scales, &fac, sweep_n, sweep_k, pc, ps);
        const m: X.Matrix = .{ .w = try self.rig.input(std.mem.sliceAsBytes(pc)), .s = try self.rig.input(ps), .f = try self.rig.input(std.mem.sliceAsBytes(&fac)) };
        self.d.lay = .{ .nvfp4 = true, .gate_up = m, .down = m };
        // the values: x row i is the bf16 pattern i * 8191 mod 65536 (a bijection over all 65,536 rows), in column 0
        self.x = try a.alloc(u16, self.rows * sweep_k);
        @memset(self.x, 0);
        for (0..self.rows) |i| self.x[i * sweep_k] = @truncate(i * 8191);
        if (fill == .nonfinite) for ([_]u16{ 0x7fc0, 0x7f80, 0xff80, 0x7f81 }, 0..) |v, i| {
            self.x[i * sweep_k] = v;
        };
        self.d.x = try self.rig.input(std.mem.sliceAsBytes(self.x));
        const grp = [2]u32{ 0, 0xff };
        self.d.grp = try self.rig.input(std.mem.sliceAsBytes(&grp));
        self.d.out = try self.rig.output(self.count() * 2);
        self.d.junk = try self.rig.scratch(4096);
        return true;
    }

    pub fn run(self: *Sweep) !void {
        const s = self.rig.dev.s;
        try shim.dispatch(self.para, s, .{ 64, 1, 1 }, .{ self.d.junk, @as(u32, 64) });
        for (0..self.rows / 8) |l| {
            try E.gateUp(&self.kern, s, self.d.lay, self.d.grp, X.at(self.d.x, l * 8 * sweep_k * 2), X.at(self.d.out, l * 8 * (sweep_n / 2) * 2), 1, 8, 1);
        }
        try s.synchronize();
    }

    const Job = struct {
        self: *Sweep,
        sums: []f32,
        first: usize,
        step: usize,

        pub fn run(j: *Job) void {
            const m = j.self;
            var w: [sweep_n][sweep_k]u16 = undefined;
            for (&w, 0..) |*row, r| {
                @memset(row, 0);
                const pr = pairs[if (r / 2 < pairs.len) r / 2 else 0];
                row[0] = model.nvWeight(pr[r % 2], 0x38, 1.0);
            }
            var i = j.first;
            while (i < j.sums.len) : (i += j.step) {
                const t = i / sweep_n;
                j.sums[i] = model.chain(m.x[t * sweep_k ..][0..sweep_k], &w[i % sweep_n]);
            }
        }
    };

    pub fn check(self: *Sweep, at: g.Gate) !?[]const u8 {
        const a = self.arena.allocator();
        const sums = try a.alloc(f32, self.rows * sweep_n);
        var jobs: [core.reference_threads.maximum]Job = undefined;
        const t = core.reference_threads.count(8, sums.len);
        for (jobs[0..t], 0..) |*j, w| j.* = .{ .self = self, .sums = sums, .first = w, .step = t };
        core.reference_threads.run(Job, jobs[0..t], .normal);
        const n = self.count();
        const gate = try a.alloc(f32, n);
        const up = try a.alloc(f32, n);
        for (0..n) |i| {
            gate[i] = sums[2 * i];
            up[i] = sums[2 * i + 1];
        }
        const want = try a.alloc(u16, n);
        try model.swiglu(a, .{ .ctx = &self.rig, .run = probeRun }, gate, up, want);
        const got = std.mem.bytesAsSlice(u16, try self.rig.outputBytes());
        var bad: usize = 0;
        for (want, got, 0..) |w, v, i| if (w != v) {
            if (bad == 0) _ = std.fmt.bufPrint(&self.msg, "output {d} (x row {d}) is 0x{x:0>4} where the host model gives 0x{x:0>4}", .{ i, i / (sweep_n / 2), v, w }) catch {};
            bad += 1;
        };
        if (bad > 0) return std.mem.sliceTo(&self.msg, 0);
        if (at == .nonfinite) {
            var planted: usize = 0;
            for (want) |w| if (!std.math.isFinite(model.bf32(w))) {
                planted += 1;
            };
            if (planted == 0) return "the planted values reach no output: no proof";
        }
        return null;
    }

    pub fn reference(self: *Sweep, want: []f64, mag: []f64) !void {
        _ = self;
        @memset(want, 0);
        @memset(mag, 0);
    }
};

// ---- the experts' sum of a row ----

pub const Combine = struct {
    rig: rig_.Rig,
    plant: bool,
    kern: E.Kernels,
    para: xpu.Kernel,
    arena: std.heap.ArenaAllocator,
    label: [160]u8 = undefined,
    msg: [200]u8 = undefined,
    shape: c.Shape = undefined,
    eo: []u16 = &.{},
    ew: []f32 = &.{},
    d: struct { eo: ?*anyopaque = null, ew: ?*anyopaque = null, out: ?*anyopaque = null, junk: ?*anyopaque = null } = .{},

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, plant: bool) !Combine {
        var kern = try E.Kernels.load(&dev.ctx, rig_.blob(if (plant) .experts_combine else .experts), .{ .hidden = 128, .inter = 128, .experts = 8, .topk = 8 });
        errdefer kern.unload();
        var para = try dev.kernel(.experts_controls, "tf_parasite", .{ 64, 1, 1 });
        errdefer para.deinit();
        return .{ .rig = .{ .a = a, .dev = dev }, .plant = plant, .kern = kern, .para = para, .arena = .init(a) };
    }

    pub fn deinit(self: *Combine) void {
        self.para.deinit();
        self.kern.unload();
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Combine) g.Kernel {
        var s: c.Spec = .{ .name = "", .accum = .none, .depth = depth, .ops = 8, .out = .bf16, .served = &served };
        s.tiles = .{ .{ .size = 8 }, .{}, .{} };
        s.name = std.fmt.bufPrint(&self.label, "{s}inkling2 xpu experts sum of a row's top-k outputs, slot by slot in fp32 from zero, against the host model", .{if (self.plant) "control: planted slots last to first: " else ""}) catch "combine";
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.plant) .shapes else null };
    }

    const vt = g.hooks(Combine);

    const served = [_]c.Shape{
        .{ .rows = 8, .n = 2304, .k = 8 }, .{ .rows = 1, .n = 2304, .k = 8 }, .{ .rows = 5, .n = 2304, .k = 8 },
        .{ .rows = 8, .n = 256, .k = 4 },  .{ .rows = 3, .n = 256, .k = 4 },  .{ .rows = 8, .n = 128, .k = 8 },
    };

    pub fn count(self: *Combine) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn prepare(self: *Combine, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 8 or shape.k == 0 or shape.k > 8 or shape.n % 128 != 0) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        self.eo = try a.alloc(u16, shape.rows * shape.k * shape.n);
        self.ew = try a.alloc(f32, shape.rows * shape.k);
        for (self.eo) |*v| v.* = model.toBf((rnd.float(f32) - 0.5) * 16);
        for (self.ew) |*v| v.* = rnd.float(f32) * 1.5;
        if (fill == .nonfinite) for ([_]u16{ 0x7fc0, 0x7f80, 0xff80, 0x7f80 }, 0..) |v, r| if (r < shape.rows) {
            self.eo[(r * shape.k + shape.k - 1) * shape.n] = v;
        };
        self.d.eo = try self.rig.input(std.mem.sliceAsBytes(self.eo));
        self.d.ew = try self.rig.input(std.mem.sliceAsBytes(self.ew));
        self.d.out = try self.rig.output(self.count() * 2);
        self.d.junk = try self.rig.scratch(4096);
        return true;
    }

    pub fn run(self: *Combine) !void {
        const s = self.rig.dev.s;
        try shim.dispatch(self.para, s, .{ 64, 1, 1 }, .{ self.d.junk, @as(u32, 64) });
        self.kern.geometry = .{ .hidden = @intCast(self.shape.n), .inter = 128, .experts = 8, .topk = @intCast(self.shape.k) };
        try E.combine(&self.kern, s, self.d.eo, self.d.ew, self.d.out, @intCast(self.shape.rows));
        try s.synchronize();
    }

    /// The kernel's sum rounded to bf16: a NaN quieted by its top mantissa bit, anything else to nearest even.
    fn roundOut(v: f32) u16 {
        const u: u32 = @bitCast(v);
        if (u & 0x7fffffff > 0x7f800000) return @truncate((u >> 16) | 0x40);
        return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
    }

    pub fn check(self: *Combine, at: g.Gate) !?[]const u8 {
        const sz = self.shape;
        const got = std.mem.bytesAsSlice(u16, try self.rig.outputBytes());
        var planted: usize = 0;
        for (got, 0..) |v, i| {
            const t = i / sz.n;
            const col = i % sz.n;
            var acc: f32 = 0;
            for (0..sz.k) |k| acc += self.ew[t * sz.k + k] * model.bf32(self.eo[(t * sz.k + k) * sz.n + col]);
            const want = roundOut(acc);
            if (!std.math.isFinite(model.bf32(want))) planted += 1;
            if (want != v) return std.fmt.bufPrint(&self.msg, "output {d} is 0x{x:0>4} where the host model gives 0x{x:0>4}", .{ i, v, want }) catch "differs";
        }
        if (at == .nonfinite and planted == 0) return "the planted values reach no output: no proof";
        return null;
    }

    pub fn reference(self: *Combine, want: []f64, mag: []f64) !void {
        _ = self;
        @memset(want, 0);
        @memset(mag, 0);
    }
};
