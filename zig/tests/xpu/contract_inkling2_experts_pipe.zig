//! Inkling 2's XPU experts as the forward calls them: picks to groups, gate_up, SwiGLU, down, scatter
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
const Fmt = model.Fmt;

/// Experts a fixture holds; every row picks `topk` distinct ones of them, so rows share experts.
const NE = 12;

fn probeRun(ctx: *anyopaque, f: model.Fn, in: []const f32, out: []f32) anyerror!void {
    const rig: *rig_.Rig = @ptrCast(@alignCast(ctx));
    try probe_.run(rig, f, in, out);
}

/// What the pipeline's rows are checked against: the host model, or each row alone through the same launches.
pub const Mode = enum { reference, one_row };
pub const PipeOptions = struct { fmt: Fmt, mode: Mode, plant: bool = false, window: bool = false };
pub const pipe_registrations = [_]PipeOptions{ .{ .fmt = .nvfp4, .mode = .reference }, .{ .fmt = .mxfp8, .mode = .reference }, .{ .fmt = .nvfp4, .mode = .one_row }, .{ .fmt = .mxfp8, .mode = .one_row }, .{ .fmt = .nvfp4, .mode = .reference, .plant = true } };

fn sh(rows: usize, hidden: usize, inter: usize) c.Shape {
    return .{ .rows = rows, .n = hidden, .k = inter };
}

const pipe_served = [_]c.Shape{ sh(8, 2304, 1152), sh(1, 2304, 1152), sh(2, 2304, 1152), sh(5, 2304, 1152), sh(8, 256, 256), sh(3, 256, 256), sh(8, 128, 128), sh(2, 128, 128) };

/// Mini picks 8 of its experts, the tiny Mini 4, the tiny checkpoint 8 (its fixtures' top-k).
fn topkOf(hidden: usize) u32 {
    return if (hidden == 256) 4 else 8;
}

fn depth(s: c.Shape) usize {
    return s.k / 16 + 32;
}

pub const Pipe = struct {
    rig: rig_.Rig,
    o: PipeOptions,
    kern: E.Kernels,
    para: xpu.Kernel,
    arena: std.heap.ArenaAllocator,
    label: [200]u8 = undefined,
    msg: [200]u8 = undefined,
    shape: c.Shape = undefined,
    geo: X.Geometry = undefined,
    x: []u16 = &.{},
    picks: []i32 = &.{},
    gu: Mat = .{},
    dn: Mat = .{},
    d: struct { gu: X.Matrix = .{ .w = null, .s = null, .f = null }, dn: X.Matrix = .{ .w = null, .s = null, .f = null }, pick: ?*anyopaque = null, x: ?*anyopaque = null, grp: ?*anyopaque = null, act: ?*anyopaque = null, down: ?*anyopaque = null, eo: ?*anyopaque = null, base: ?*anyopaque = null, junk: ?*anyopaque = null } = .{},

    /// One stored matrix of every expert: bytes and their bf16 weights.
    const Mat = struct { codes: []u8 = &.{}, scales: []u8 = &.{}, fac: []f32 = &.{}, w: []u16 = &.{} };

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, o: PipeOptions) !Pipe {
        var kern = try E.Kernels.load(&dev.ctx, rig_.blob(if (o.plant) .experts_scatter else .experts), .{ .hidden = 2304, .inter = 1152, .experts = NE, .topk = 8 });
        errdefer kern.unload();
        var para = try dev.kernel(.experts_controls, "tf_parasite", .{ 64, 1, 1 });
        errdefer para.deinit();
        return .{ .rig = .{ .a = a, .dev = dev }, .o = o, .kern = kern, .para = para, .arena = .init(a) };
    }

    pub fn deinit(self: *Pipe) void {
        self.para.deinit();
        self.kern.unload();
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Pipe) g.Kernel {
        var s: c.Spec = .{ .name = "", .accum = .none, .depth = depth, .ops = 8, .out = .bf16, .served = &pipe_served };
        s.tiles = .{ .{ .size = 8 }, .{}, .{} };
        s.sums = .{ .f16 = 0, .bf16 = 0, .why = "SwiGLU's output is not a sum" };
        const how = if (self.o.mode == .reference) "against the host model of the card's arithmetic" else "each row against the same row alone";
        if (self.o.mode == .one_row) s.replaces = "the same call on each row alone";
        s.name = std.fmt.bufPrint(&self.label, "{s}inkling2 xpu experts {s} picks to groups, gate_up, SwiGLU, down and scatter, {s}", .{ if (self.o.plant) "control: planted scatter reading the next row's slot: " else "", if (self.o.fmt == .nvfp4) "NVFP4" else "MXFP8", how }) catch "inkling2 xpu experts pipeline";
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.o.plant) .shapes else null };
    }

    const vt = g.hooks(Pipe);

    pub fn count(self: *Pipe) usize {
        return self.shape.rows * self.geo.topk * self.geo.hidden;
    }

    fn matrix(self: *Pipe, a: std.mem.Allocator, rnd: std.Random, m: *Mat, rows: usize, k: usize, fill: g.Fill) !void {
        const nv = self.o.fmt == .nvfp4;
        const rb = if (nv) k / 2 else k;
        const sb = if (nv) k / 16 else k / 32;
        m.codes = try a.alloc(u8, NE * rows * rb);
        m.scales = try a.alloc(u8, NE * rows * sb);
        m.fac = try a.alloc(f32, NE);
        m.w = try a.alloc(u16, NE * rows * k);
        rnd.bytes(m.codes);
        for (m.scales) |*v| v.* = if (nv) 0x30 + rnd.uintLessThan(u8, 16) else 118 + rnd.uintLessThan(u8, 10);
        for (m.fac) |*v| v.* = if (nv) 0.25 + rnd.float(f32) else 1.0;
        _ = fill;
        const t = core.reference_threads.count(8, NE * rows);
        var jobs: [core.reference_threads.maximum]WJob = undefined;
        for (jobs[0..t], 0..) |*j, w| j.* = .{ .o = self.o.fmt, .m = m, .rows = rows, .k = k, .first = w, .step = t };
        core.reference_threads.run(WJob, jobs[0..t], .normal);
    }

    const WJob = struct {
        o: Fmt,
        m: *Mat,
        rows: usize,
        k: usize,
        first: usize,
        step: usize,

        pub fn run(j: *WJob) void {
            var r = j.first;
            while (r < NE * j.rows) : (r += j.step) model.weightRow(j.o, j.m.codes, j.m.scales, j.m.fac, j.rows, r, j.k, j.m.w[r * j.k ..][0..j.k]);
        }
    };

    fn upload(self: *Pipe, a: std.mem.Allocator, m: *const Mat, rows: usize, k: usize) !X.Matrix {
        const pc = try a.alloc(u32, m.codes.len / 4);
        const ps = try a.alloc(u8, m.scales.len);
        if (self.o.fmt == .nvfp4) try X.pack.pack(m.codes, m.scales, m.fac, rows, k, pc, ps) else try X.pack.pack8(m.codes, m.scales, NE, rows, k, pc, ps);
        return .{ .w = try self.rig.input(std.mem.sliceAsBytes(pc)), .s = try self.rig.input(ps), .f = try self.rig.input(std.mem.sliceAsBytes(m.fac)) };
    }

    pub fn prepare(self: *Pipe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const rows = shape.rows;
        const hidden = shape.n;
        const inter = shape.k;
        if (rows == 0 or hidden % 128 != 0 or inter % 128 != 0) return false;
        self.geo = .{ .hidden = @intCast(hidden), .inter = @intCast(inter), .experts = NE, .topk = topkOf(hidden) };
        if (rows > self.geo.maxRows() and !self.o.window) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.shape = shape;
        self.kern.geometry = self.geo;
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        try self.matrix(a, rnd, &self.gu, 2 * inter, hidden, fill);
        try self.matrix(a, rnd, &self.dn, hidden, inter, fill);
        self.x = try a.alloc(u16, rows * hidden);
        for (self.x) |*v| v.* = model.toBf((rnd.float(f32) - 0.5) * 8);
        if (fill == .nonfinite) {
            for ([_]u16{ 0x7fc0, 0x7f80, 0xff80 }, 0..) |v, r| if (r < rows) {
                self.x[r * hidden] = v;
            };
        }
        const topk = self.geo.topk;
        self.picks = try a.alloc(i32, rows * topk);
        for (0..rows) |r| {
            var pool: [NE]i32 = undefined;
            for (&pool, 0..) |*p, i| p.* = @intCast(i);
            rnd.shuffle(i32, &pool);
            if (r % 2 == 1) std.mem.sort(i32, pool[0..topk], {}, std.sort.asc(i32)); // some rows list their experts in
            @memcpy(self.picks[r * topk ..][0..topk], pool[0..topk]);
        }
        self.d.gu = try self.upload(a, &self.gu, 2 * inter, hidden);
        self.d.dn = try self.upload(a, &self.dn, hidden, inter);
        self.d.pick = try self.rig.input(std.mem.sliceAsBytes(self.picks));
        self.d.x = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.d.eo = try self.rig.output(self.count() * 2);
        self.d.grp = try self.rig.scratch(X.group_words * 4);
        self.d.act = try self.rig.scratch(X.actBytes(self.geo, @intCast(rows)));
        self.d.down = try self.rig.scratch(X.downBytes(self.geo, @intCast(rows)));
        self.d.junk = try self.rig.scratch(4096);
        if (self.o.mode == .one_row) self.d.base = try self.rig.scratch(self.count() * 2);
        return true;
    }

    pub fn layer(self: *const Pipe) X.Layer {
        return .{ .nvfp4 = self.o.fmt == .nvfp4, .gate_up = self.d.gu, .down = self.d.dn };
    }

    fn call(self: *Pipe, rows: u32, pick: ?*anyopaque, x: ?*anyopaque, eo: ?*anyopaque) !void {
        try shim.dispatch(self.para, self.rig.dev.s, .{ 64, 1, 1 }, .{ self.d.junk, @as(u32, 64) });
        const sc: X.Scratch = .{ .grp = self.d.grp, .act = self.d.act, .down = self.d.down };
        try E.decode(&self.kern, self.rig.dev.s, self.layer(), sc, pick, x, eo, rows);
        try self.rig.dev.s.synchronize();
    }

    pub fn run(self: *Pipe) !void {
        try self.call(@intCast(self.shape.rows), self.d.pick, self.d.x, self.d.eo);
    }

    pub fn replaced(self: *Pipe) ![]const u8 {
        const h = self.geo.hidden;
        const k = self.geo.topk;
        for (0..self.shape.rows) |r| try self.call(1, X.at(self.d.pick, r * k * 4), X.at(self.d.x, r * h * 2), X.at(self.d.base, r * k * h * 2));
        return self.rig.bytes(self.d.base, self.count() * 2);
    }

    const Job = struct {
        self: *Pipe,
        act: []u16,
        eo: []u16,
        first: usize,
        step: usize,
        stage: u8,

        pub fn run(j: *Job) void {
            const p = j.self;
            const hidden = p.geo.hidden;
            const inter = p.geo.inter;
            const topk = p.geo.topk;
            var i = j.first;
            if (j.stage == 0) { // raw gate_up sums: act holds them as f32 bits in two halves, here only the sums
                const sums: []f32 = @alignCast(std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(j.act)));
                while (i < sums.len) : (i += j.step) {
                    const pr = i / (2 * inter);
                    const n = i % (2 * inter);
                    const r = pr / topk;
                    const e: usize = @intCast(p.picks[pr]);
                    sums[i] = model.chain(p.x[r * hidden ..][0..hidden], p.gu.w[(e * 2 * inter + n) * hidden ..][0..hidden]);
                }
            } else {
                while (i < j.eo.len) : (i += j.step) {
                    const pr = i / hidden;
                    const n = i % hidden;
                    const e: usize = @intCast(p.picks[pr]);
                    j.eo[i] = model.toBf(model.chain(j.act[pr * inter ..][0..inter], p.dn.w[(e * hidden + n) * inter ..][0..inter]));
                }
            }
        }
    };

    fn expected(self: *Pipe) ![]u8 {
        const a = self.arena.allocator();
        const prs = self.shape.rows * self.geo.topk;
        const inter = self.geo.inter;
        const sums = try a.alloc(f32, prs * 2 * inter);
        const act = try a.alloc(u16, prs * inter);
        const eo = try a.alloc(u16, prs * self.geo.hidden);
        var jobs: [core.reference_threads.maximum]Job = undefined;
        const t = core.reference_threads.count(8, sums.len);
        for (jobs[0..t], 0..) |*j, w| j.* = .{ .self = self, .act = @alignCast(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(sums))), .eo = eo, .first = w, .step = t, .stage = 0 };
        core.reference_threads.run(Job, jobs[0..t], .normal);
        const gate = try a.alloc(f32, prs * inter);
        const up = try a.alloc(f32, prs * inter);
        for (0..prs) |pr| for (0..inter) |j| {
            gate[pr * inter + j] = sums[pr * 2 * inter + 2 * j];
            up[pr * inter + j] = sums[pr * 2 * inter + 2 * j + 1];
        };
        try model.swiglu(a, .{ .ctx = &self.rig, .run = probeRun }, gate, up, act);
        const t2 = core.reference_threads.count(8, eo.len);
        for (jobs[0..t2], 0..) |*j, w| j.* = .{ .self = self, .act = act, .eo = eo, .first = w, .step = t2, .stage = 1 };
        core.reference_threads.run(Job, jobs[0..t2], .normal);
        return std.mem.sliceAsBytes(eo);
    }

    /// Gates 1 and 3 (the model arm): the card's bytes are the model's
    pub fn check(self: *Pipe, at: g.Gate) !?[]const u8 {
        const want = try self.expected();
        const got = try self.rig.outputBytes();
        if (std.mem.indexOfDiff(u8, want, got)) |i| return std.fmt.bufPrint(&self.msg, "eo byte {d} is 0x{x:0>2} where the host model gives 0x{x:0>2}", .{ i, got[i], want[i] }) catch "bytes differ";
        if (at == .nonfinite) {
            var bad: usize = 0;
            for (0..want.len / 2) |i| if (!std.math.isFinite(c.read(.bf16, want, i))) {
                bad += 1;
            };
            if (bad == 0 or bad == want.len / 2) return "the planted values reach no output, or every one: no proof";
        }
        return null;
    }

    pub fn reference(self: *Pipe, want: []f64, mag: []f64) !void {
        _ = self;
        @memset(want, 0);
        @memset(mag, 0);
    }
};
