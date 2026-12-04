//! Inkling 2's XPU experts under the contract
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

/// Experts a fixture holds, and the groups a call lists (distinct experts, in this order).
const NE = 3;
const NG = 3;
const expert_of = [NG]u32{ 2, 0, 1 };

/// Which matrix: gate_up (x shared by the groups) or down (each group its own x rows).
pub const Part = enum { gate_up, down };
/// What the kernel stores: the fp32 sums, SwiGLU of the (gate, up) pairs as bf16, or the sums as bf16.
pub const Out = enum { raw, act, bf16 };
/// What `replaced` runs: nothing (the host model decides), the frozen baseline kernels, or each row alone.
pub const Mode = enum { reference, frozen, one_row };
/// A control's planted fault: a kernel's own (the controls image), or the activation's (an image of its own).
pub const Plant = enum { none, nan, write, tail, half, order, trunc, mx_order, act_round, act_trunc, act_mid };
pub const Options = struct { fmt: Fmt, part: Part, out: Out, mode: Mode = .reference, plant: Plant = .none };

fn reg(fmt: Fmt, part: Part, out: Out, mode: Mode) Options {
    return .{ .fmt = fmt, .part = part, .out = out, .mode = mode };
}

fn ctl(fmt: Fmt, part: Part, out: Out, plant: Plant) Options {
    return .{ .fmt = fmt, .part = part, .out = out, .plant = plant };
}

/// Every registration: the host model, the frozen baseline, each row alone; then the planted faults.
pub const registrations = blk: {
    var list: []const Options = &.{};
    for ([_]Fmt{ .nvfp4, .mxfp8 }) |f| {
        for ([_]Mode{ .reference, .frozen }) |m| list = list ++ [_]Options{
            reg(f, .gate_up, .raw, m), reg(f, .gate_up, .act, m), reg(f, .down, .raw, m), reg(f, .down, .bf16, m),
        };
        list = list ++ [_]Options{ reg(f, .gate_up, .act, .one_row), reg(f, .down, .bf16, .one_row) };
    }
    list = list ++ [_]Options{
        ctl(.nvfp4, .gate_up, .raw, .nan),      ctl(.nvfp4, .gate_up, .raw, .write),     ctl(.nvfp4, .gate_up, .raw, .tail),
        ctl(.nvfp4, .gate_up, .raw, .half),     ctl(.nvfp4, .gate_up, .raw, .order),     ctl(.nvfp4, .gate_up, .raw, .trunc),
        ctl(.mxfp8, .gate_up, .raw, .mx_order), ctl(.nvfp4, .gate_up, .act, .act_round), ctl(.nvfp4, .gate_up, .act, .act_trunc),
        ctl(.nvfp4, .gate_up, .act, .act_mid),
    };
    break :blk list;
};

/// Mini's, the tiny Mini's and the tiny checkpoint's matrices: (rows, n = stored rows, k = inputs).
fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const gate_up_served = [_]c.Shape{ sh(8, 2304, 2304), sh(1, 2304, 2304), sh(4, 2304, 2304), sh(8, 512, 256), sh(3, 512, 256), sh(8, 256, 128), sh(2, 256, 128) };
const down_served = [_]c.Shape{ sh(8, 2304, 1152), sh(1, 2304, 1152), sh(5, 2304, 1152), sh(8, 256, 256), sh(3, 256, 256), sh(8, 128, 128), sh(2, 128, 128) };
const gate_up_mini = [_]c.Shape{ sh(8, 2304, 2304), sh(1, 2304, 2304), sh(4, 2304, 2304) };
const down_mini = [_]c.Shape{ sh(8, 2304, 1152), sh(1, 2304, 1152), sh(5, 2304, 1152) };

fn served(o: Options) []const c.Shape {
    if (o.mode == .frozen) return if (o.part == .gate_up) &gate_up_mini else &down_mini;
    return if (o.part == .gate_up) &gate_up_served else &down_served;
}

fn depth(s: c.Shape) usize {
    return s.k / 16 + 32;
}

fn fmtName(f: Fmt) []const u8 {
    return if (f == .nvfp4) "NVFP4" else "MXFP8";
}

fn partName(o: Options) []const u8 {
    return switch (o.out) {
        .raw => if (o.part == .gate_up) "gate_up sums" else "down sums",
        .act => "gate_up with SwiGLU",
        .bf16 => "down rounded to bf16",
    };
}

fn baseName(o: Options, buf: []u8) []const u8 {
    const how = switch (o.mode) {
        .reference => "against the host model of the card's arithmetic",
        .frozen => "against the frozen ink-xpu-baseline kernels",
        .one_row => "batched rows against each row alone",
    };
    return std.fmt.bufPrint(buf, "inkling2 xpu experts {s} {s}, grouped decode {s}", .{ fmtName(o.fmt), partName(o), how }) catch "inkling2 xpu experts";
}

fn plantName(p: Plant) []const u8 {
    return switch (p) {
        .none => "",
        .nan => "NaN-dropping x",
        .write => "a write into an input",
        .tail => "the last k group dropped",
        .half => "sums rounded to half precision",
        .order => "a step's four tiles summed last to first",
        .trunc => "weights cut to bf16 by truncation",
        .mx_order => "blocks of eight k groups summed last to first",
        .act_round => "gate and up not rounded to bf16 before the activation",
        .act_trunc => "the activation's result cut to bf16 by truncation",
        .act_mid => "the activation's first product rounded to bf16 before the last factor",
    };
}

/// The gate a planted fault must turn red.
fn plantedGate(p: Plant) ?g.Gate {
    return switch (p) {
        .none => null,
        .nan => .nonfinite,
        .write => .repeat,
        else => .shapes,
    };
}

pub fn spec(o: Options) c.Spec {
    var s: c.Spec = .{
        .name = "",
        .accum = if (o.out == .act) .none else .f32,
        .depth = depth,
        .ops = if (o.out == .act) 8 else 1,
        .mids = if (o.out == .act) 6 else 0, // gate and up round to bf16 first: a flipped rounding moves either by an
        .out = if (o.out == .raw) .f32 else .bf16,
        .served = served(o),
    };
    s.tiles = .{ .{ .size = 8 }, .{}, .{} };
    if (o.out == .act) s.sums = .{ .f16 = 0, .bf16 = 0, .why = "SwiGLU's output is not a sum" };
    s.replaces = switch (o.mode) {
        .reference => null,
        .frozen => "ink-xpu-baseline's decode kernels, frozen in contract_inkling2_experts_upstream.cl",
        .one_row => "the same kernel on each token row alone",
    };
    return s;
}

const frozen_names = [2][2][:0]const u8{ .{ "ink_nvfp4_gate_up", "ink_nvfp4_down" }, .{ "ink_mxfp8_gate_up", "ink_mxfp8_down" } };
const kernel_names = [2][2][:0]const u8{ .{ "ink2_nvfp4_gate_up", "ink2_nvfp4_down" }, .{ "ink2_mxfp8_gate_up", "ink2_mxfp8_down" } };

fn controlName(o: Options) [:0]const u8 {
    return switch (o.plant) {
        .nan => "tf_ctl_ink2_nvfp4_nan",
        .write => "tf_ctl_ink2_nvfp4_write",
        .tail => "tf_ctl_ink2_nvfp4_tail",
        .half => "tf_ctl_ink2_nvfp4_half",
        .order => "tf_ctl_ink2_nvfp4_order",
        .trunc => "tf_ctl_ink2_nvfp4_trunc",
        .mx_order => "tf_ctl_ink2_mxfp8_order",
        else => "",
    };
}

fn kernelImage(o: Options) rig_.Image {
    return switch (o.plant) {
        .act_round => .experts_act_round,
        .act_trunc => .experts_act_trunc,
        .act_mid => .experts_act_mid,
        else => .experts,
    };
}

/// The probes of the card's own tanh, sigmoid and divisions, as the model's callback.
fn probeRun(ctx: *anyopaque, f: model.Fn, in: []const f32, out: []f32) anyerror!void {
    const self: *Matrix = @ptrCast(@alignCast(ctx));
    try probe_.run(&self.rig, f, in, out);
}

pub const Matrix = struct {
    rig: rig_.Rig,
    o: Options,
    kern: E.Kernels,
    ctl: ?xpu.Kernel = null,
    up: ?xpu.Kernel = null,
    para: xpu.Kernel,
    arena: std.heap.ArenaAllocator,
    label: [200]u8 = undefined,
    msg: [200]u8 = undefined,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    fac: []f32 = &.{},
    x: []u16 = &.{},
    wbits: []u16 = &.{}, // [NE][nout][nin]: every weight as the kernel builds it
    masks: [NG]u32 = undefined,
    d: struct { w: ?*anyopaque = null, s: ?*anyopaque = null, f: ?*anyopaque = null, grp: ?*anyopaque = null, x: ?*anyopaque = null, out: ?*anyopaque = null, base: ?*anyopaque = null, junk: ?*anyopaque = null } = .{},
    alone: struct { x: ?*anyopaque = null, grp: ?*anyopaque = null, out: ?*anyopaque = null } = .{},

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, o: Options) !Matrix {
        const compiled: X.Geometry = .{ .hidden = 2304, .inter = 1152, .experts = NE, .topk = 1 };
        var kern = try E.Kernels.load(&dev.ctx, rig_.blob(kernelImage(o)), compiled);
        errdefer kern.unload();
        const name = controlName(o);
        var control: ?xpu.Kernel = if (name.len > 0) try dev.kernel(.experts_controls, name, .{ 64, 1, 1 }) else null;
        errdefer if (control) |*k| k.deinit();
        const f: usize = @backingInt(o.fmt);
        const p: usize = @backingInt(o.part);
        var up: ?xpu.Kernel = if (o.mode == .frozen) try dev.kernel(.experts_upstream, frozen_names[f][p], .{ 64, 1, 1 }) else null;
        errdefer if (up) |*k| k.deinit();
        var para = try dev.kernel(.experts_controls, "tf_parasite", .{ 64, 1, 1 });
        errdefer para.deinit();
        return .{ .rig = .{ .a = a, .dev = dev }, .o = o, .kern = kern, .ctl = control, .up = up, .para = para, .arena = .init(a) };
    }

    pub fn deinit(self: *Matrix) void {
        self.para.deinit();
        if (self.up) |*k| k.deinit();
        if (self.ctl) |*k| k.deinit();
        self.kern.unload();
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Matrix) g.Kernel {
        var s = spec(self.o);
        var b: [160]u8 = undefined;
        if (self.o.plant == .none) {
            s.name = baseName(self.o, &self.label);
        } else {
            const what = std.fmt.bufPrint(&b, "{s} {s}", .{ fmtName(self.o.fmt), partName(self.o) }) catch "";
            s.name = std.fmt.bufPrint(&self.label, "control: inkling2 xpu experts {s} with {s}", .{ what, plantName(self.o.plant) }) catch "control";
        }
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = plantedGate(self.o.plant) };
    }

    const vt = g.hooks(Matrix);

    fn ng(self: *const Matrix) usize {
        _ = self;
        return NG;
    }

    fn per(self: *const Matrix) usize {
        return if (self.o.out == .act) self.shape.n / 2 else self.shape.n;
    }

    pub fn count(self: *Matrix) usize {
        return NG * self.shape.rows * self.per();
    }

    fn elem(self: *const Matrix) usize {
        return if (self.o.out == .raw) 4 else 2;
    }

    fn xRows(self: *const Matrix) usize {
        return if (self.o.part == .gate_up) self.shape.rows else NG * self.shape.rows;
    }

    /// A weight row's source: the stored row `n` of fixture expert `e`.
    fn wrow(self: *const Matrix, e: usize, n: usize) []const u16 {
        const k = self.shape.k;
        return self.wbits[(e * self.shape.n + n) * k ..][0..k];
    }

    pub fn prepare(self: *Matrix, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const rows = shape.rows;
        const k = shape.k;
        const n = shape.n;
        if (rows == 0 or rows > 8 or k % 128 != 0 or n % 32 != 0) return false;
        if (self.o.mode == .frozen and (k != (if (self.o.part == .gate_up) @as(usize, 2304) else 1152) or n != 2304)) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.shape = shape;
        self.fill = fill;
        const nv = self.o.fmt == .nvfp4;
        const rb = if (nv) k / 2 else k;
        const sb = if (nv) k / 16 else k / 32;
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        self.codes = try a.alloc(u8, NE * n * rb);
        self.scales = try a.alloc(u8, NE * n * sb);
        self.fac = try a.alloc(f32, NE);
        rnd.bytes(self.codes);
        for (self.scales) |*v| v.* = if (nv) 0x30 + rnd.uintLessThan(u8, 16) else 118 + rnd.uintLessThan(u8, 10);
        for (self.fac) |*v| v.* = if (nv) 0.25 + rnd.float(f32) else 1.0;
        // the last element of every row carries a large term, so a lost tail group shows
        for (0..NE * n) |r| self.codes[r * rb + rb - 1] = if (nv) (self.codes[r * rb + rb - 1] & 0x0f) | 0x20 else 0x38;
        const xr = self.xRows();
        self.x = try a.alloc(u16, xr * k);
        for (self.x) |*v| v.* = model.toBf((rnd.float(f32) - 0.5) * 8);
        for (0..xr) |r| self.x[r * k + k - 1] = 0x4200;
        if (fill == .stress) {
            @memset(self.x, 0x4780);
            for (0..xr) |r| {
                self.x[r * k] = model.toBf(66048);
                for (k / 2..k) |i| self.x[r * k + i] |= 0x8000;
            }
            @memset(self.codes, if (nv) 0x22 else 0x38);
            @memset(self.scales, if (nv) 0x38 else 127);
            @memset(self.fac, 1.0);
        }
        if (fill == .nonfinite) {
            for ([_]u16{ 0x7fc0, 0x7f80, 0xff80, 0x7f80 }, 0..) |v, r| if (r < xr) {
                self.x[r * k] = v;
            };
            if (xr > 3) self.x[3 * k + 1] = 0xff80;
        }
        try self.decodeWeights();
        const full: u32 = (@as(u32, 1) << @intCast(rows)) - 1;
        self.masks = .{ full, full & 0x55, full & 0xaa };
        if (rows == 1 or fill == .stress) self.masks = @splat(full); // a lone row, and gate 4's float64 rows: every
        try self.upload(a);
        return true;
    }

    const Job = struct {
        self: *Matrix,
        first: usize,
        step: usize,
        items: usize,

        pub fn run(j: *Job) void {
            const m = j.self;
            const k = m.shape.k;
            const n = m.shape.n;
            const nv = m.o.fmt == .nvfp4;
            var i = j.first;
            while (i < j.items) : (i += j.step) {
                const e = i / n;
                const r = i;
                const out = m.wbits[r * k ..][0..k];
                if (nv) {
                    for (out, 0..) |*w, q| {
                        const byte = m.codes[r * (k / 2) + q / 2];
                        const code = if (q % 2 == 0) byte & 15 else byte >> 4;
                        w.* = model.nvWeight(code, m.scales[r * (k / 16) + q / 16], m.fac[e]);
                    }
                } else for (out, 0..) |*w, q| w.* = model.mxWeight(m.codes[r * k + q], m.scales[r * (k / 32) + q / 32]);
            }
        }
    };

    fn decodeWeights(self: *Matrix) !void {
        const a = self.arena.allocator();
        self.wbits = try a.alloc(u16, NE * self.shape.n * self.shape.k);
        const items = NE * self.shape.n;
        const t = core.reference_threads.count(8, items);
        var jobs: [core.reference_threads.maximum]Job = undefined;
        for (jobs[0..t], 0..) |*j, w| j.* = .{ .self = self, .first = w, .step = t, .items = items };
        core.reference_threads.run(Job, jobs[0..t], .normal);
    }

    /// The tiles the kernels read (the load path's layout), the lists, and the poisoned outputs and scratch.
    fn upload(self: *Matrix, a: std.mem.Allocator) !void {
        const k = self.shape.k;
        const n = self.shape.n;
        const nv = self.o.fmt == .nvfp4;
        const pc = try a.alloc(u32, self.codes.len / 4);
        const ps = try a.alloc(u8, self.scales.len);
        if (nv) try X.pack.pack(self.codes, self.scales, self.fac, n, k, pc, ps) else try X.pack.pack8(self.codes, self.scales, NE, n, k, pc, ps);
        const d = &self.d;
        d.w = try self.rig.input(std.mem.sliceAsBytes(pc));
        d.s = try self.rig.input(ps);
        d.f = try self.rig.input(std.mem.sliceAsBytes(self.fac));
        d.x = try self.rig.input(std.mem.sliceAsBytes(self.x));
        var grp: [2 * NG]u32 = undefined;
        for (0..NG) |i| {
            grp[2 * i] = expert_of[i];
            grp[2 * i + 1] = self.masks[i];
        }
        d.grp = try self.rig.input(std.mem.sliceAsBytes(&grp));
        d.out = try self.rig.output(self.count() * self.elem());
        d.junk = try self.rig.scratch(4096);
        if (self.o.mode != .reference) d.base = try self.rig.scratch(self.count() * self.elem());
        if (self.o.mode == .one_row) {
            const rows = self.shape.rows;
            const xper = if (self.o.part == .gate_up) k else NG * k;
            self.alone.x = try self.rig.scratch(rows * xper * 2);
            self.alone.grp = try self.rig.scratch(rows * 2 * NG * 4);
            self.alone.out = try self.rig.scratch(NG * self.per() * self.elem());
        }
    }

    /// A kernel that leaves NaN, infinity and denormal patterns in registers, run before every repetition
    fn parasite(self: *Matrix) !void {
        try shim.dispatch(self.para, self.rig.dev.s, .{ 64, 1, 1 }, .{ self.d.junk, @as(u32, 64) });
    }

    fn layer(self: *const Matrix) X.Layer {
        const m: X.Matrix = .{ .w = self.d.w, .s = self.d.s, .f = self.d.f };
        return .{ .nvfp4 = self.o.fmt == .nvfp4, .gate_up = m, .down = m };
    }

    fn geometry(self: *const Matrix) X.Geometry {
        const s = self.shape;
        return if (self.o.part == .gate_up)
            .{ .hidden = @intCast(s.k), .inter = @intCast(s.n / 2), .experts = NE, .topk = 1 }
        else
            .{ .hidden = @intCast(s.n), .inter = @intCast(s.k), .experts = NE, .topk = 1 };
    }

    fn epi(self: *const Matrix) u32 {
        return if (self.o.out == .raw) 0 else 1;
    }

    /// One launch of the plan's kernel (or the control's) on x at `x`, the list at `grp`, for `rows` rows into `out`.
    fn launch(self: *Matrix, x: ?*anyopaque, grp: ?*anyopaque, out: ?*anyopaque, rows: u32) !void {
        self.kern.geometry = self.geometry();
        const s = self.rig.dev.s;
        if (self.ctl) |kc| {
            const sz = self.shape;
            return shim.dispatch(kc, s, .{ X.pack.decode_groups, 1, 1 }, .{ self.d.w, self.d.s, self.d.f, grp, x, out, self.epi(), rows, @as(u32, NG), @as(u32, @intCast(sz.k)), @as(u32, @intCast(sz.n)) });
        }
        if (self.o.part == .gate_up) try E.gateUp(&self.kern, s, self.layer(), grp, x, out, self.epi(), rows, NG) else try E.down(&self.kern, s, self.layer(), grp, x, out, self.epi(), rows, NG);
    }

    pub fn run(self: *Matrix) !void {
        try self.parasite();
        try self.launch(self.d.x, self.d.grp, self.d.out, @intCast(self.shape.rows));
        try self.rig.dev.s.synchronize();
    }

    /// The baseline's bytes: the frozen kernels on the same tiles, or each row alone through the same kernel.
    pub fn replaced(self: *Matrix) ![]const u8 {
        const total = self.count() * self.elem();
        const a = self.arena.allocator();
        const poison = try a.alloc(u8, total);
        @memset(poison, 0xff);
        if (self.o.mode == .frozen) {
            try self.rig.put(self.d.base, poison);
            try self.parasite();
            const sz = self.shape;
            _ = sz;
            try shim.dispatch(self.up.?, self.rig.dev.s, .{ X.pack.decode_groups, 1, 1 }, .{ self.d.w, self.d.s, self.d.f, self.d.grp, self.d.x, self.d.base, self.epi(), @as(u32, @intCast(self.shape.rows)), @as(u32, NG) });
            try self.rig.dev.s.synchronize();
            return self.rig.bytes(self.d.base, total);
        }
        const k = self.shape.k;
        const rows = self.shape.rows;
        const pe = self.per() * self.elem(); // bytes of one (group, row) output
        for (0..rows) |t| {
            var grp: [2 * NG]u32 = undefined;
            for (0..NG) |i| {
                grp[2 * i] = expert_of[i];
                grp[2 * i + 1] = (self.masks[i] >> @intCast(t)) & 1;
            }
            try self.rig.put(self.alone.grp, std.mem.sliceAsBytes(&grp));
            if (self.o.part == .gate_up) {
                try self.rig.put(self.alone.x, std.mem.sliceAsBytes(self.x[t * k ..][0..k]));
            } else {
                const xs = try a.alloc(u16, NG * k);
                for (0..NG) |i| @memcpy(xs[i * k ..][0..k], self.x[(i * rows + t) * k ..][0..k]);
                try self.rig.put(self.alone.x, std.mem.sliceAsBytes(xs));
            }
            const fill = try a.alloc(u8, NG * pe);
            @memset(fill, 0xff);
            try self.rig.put(self.alone.out, fill);
            try self.parasite();
            try self.launch(self.alone.x, self.alone.grp, self.alone.out, 1);
            try self.rig.dev.s.synchronize();
            const got = try self.rig.bytes(self.alone.out, NG * pe);
            for (0..NG) |i| if ((self.masks[i] >> @intCast(t)) & 1 == 1) @memcpy(poison[(i * rows + t) * pe ..][0..pe], got[i * pe ..][0..pe]);
        }
        return poison;
    }

    const VJob = struct {
        self: *Matrix,
        vals: []f32,
        first: usize,
        step: usize,

        pub fn run(j: *VJob) void {
            const m = j.self;
            const sz = m.shape;
            const rows = sz.rows;
            var i = j.first;
            while (i < j.vals.len) : (i += j.step) {
                const gi = i / (rows * sz.n);
                const t = (i / sz.n) % rows;
                const n = i % sz.n;
                if ((m.masks[gi] >> @intCast(t)) & 1 == 0) continue;
                const xrow = if (m.o.part == .gate_up) m.x[t * sz.k ..][0..sz.k] else m.x[(gi * rows + t) * sz.k ..][0..sz.k];
                j.vals[i] = model.chain(xrow, m.wrow(expert_of[gi], n));
            }
        }
    };

    /// The bytes the card should write, from the model: untouched elements (a masked row) keep the output's poison.
    fn expected(self: *Matrix) ![]u8 {
        const a = self.arena.allocator();
        const sz = self.shape;
        const rows = sz.rows;
        const vals = try a.alloc(f32, NG * rows * sz.n);
        const t = core.reference_threads.count(8, vals.len);
        var jobs: [core.reference_threads.maximum]VJob = undefined;
        for (jobs[0..t], 0..) |*j, w| j.* = .{ .self = self, .vals = vals, .first = w, .step = t };
        core.reference_threads.run(VJob, jobs[0..t], .normal);
        const out = try a.alloc(u8, self.count() * self.elem());
        @memset(out, 0xff);
        if (self.o.out == .act) {
            const m = NG * rows * sz.n / 2;
            const gate = try a.alloc(f32, m);
            const up = try a.alloc(f32, m);
            const idx = try a.alloc(usize, m);
            const sw = try a.alloc(u16, m);
            var live: usize = 0;
            for (0..NG * rows) |r| if ((self.masks[r / rows] >> @intCast(r % rows)) & 1 == 1) {
                for (0..sz.n / 2) |j| {
                    gate[live] = vals[r * sz.n + 2 * j];
                    up[live] = vals[r * sz.n + 2 * j + 1];
                    idx[live] = r * (sz.n / 2) + j;
                    live += 1;
                }
            };
            try model.swiglu(a, .{ .ctx = self, .run = probeRun }, gate[0..live], up[0..live], sw[0..live]);
            for (idx[0..live], sw[0..live]) |i, v| std.mem.writeInt(u16, out[2 * i ..][0..2], v, .little);
            return out;
        }
        for (0..NG * rows) |r| if ((self.masks[r / rows] >> @intCast(r % rows)) & 1 == 1) {
            for (0..sz.n) |j| {
                const i = r * sz.n + j;
                if (self.o.out == .raw) std.mem.writeInt(u32, out[4 * i ..][0..4], @bitCast(vals[i]), .little) else std.mem.writeInt(u16, out[2 * i ..][0..2], model.toBf(vals[i]), .little);
            }
        };
        return out;
    }

    /// Gates 1 and 3: the card's bytes are the model's, and (gate 1) the planted values reach some outputs but not all.
    pub fn check(self: *Matrix, at: g.Gate) !?[]const u8 {
        const want = try self.expected();
        const got = try self.rig.outputBytes();
        if (std.mem.indexOfDiff(u8, want, got)) |i| {
            return std.fmt.bufPrint(&self.msg, "output byte {d} is 0x{x:0>2} where the host model gives 0x{x:0>2}", .{ i, got[i], want[i] }) catch "bytes differ";
        }
        if (at == .nonfinite) {
            var bad: usize = 0;
            const es = self.elem();
            const e: c.Elem = if (self.o.out == .raw) .f32 else .bf16;
            for (0..want.len / es) |i| {
                if (std.math.isFinite(c.read(e, want, i)) == false and want[es * i] != 0xff) bad += 1;
            }
            if (bad == 0) return "the planted values reach no output: no proof";
        }
        return null;
    }

    pub fn reference(self: *Matrix, want: []f64, mag: []f64) !void {
        const sz = self.shape;
        const rows = sz.rows;
        const k = sz.k;
        for (want, mag, 0..) |*w, *m, i| {
            const gi = i / (rows * self.per());
            const t = (i / self.per()) % rows;
            const j = i % self.per();
            const xrow = if (self.o.part == .gate_up) self.x[t * k ..][0..k] else self.x[(gi * rows + t) * k ..][0..k];
            const e = expert_of[gi];
            if (self.o.out != .act) {
                w.* = model.dot64(xrow, self.wrow(e, j), m);
                continue;
            }
            var mg: f64 = 0;
            var mu: f64 = 0;
            const gv = model.dot64(xrow, self.wrow(e, 2 * j), &mg);
            const uv = model.dot64(xrow, self.wrow(e, 2 * j + 1), &mu);
            w.* = model.swigluRef(@floatCast(gv), @floatCast(uv));
            m.* = 40 * mg + 4 * mu;
        }
    }

    /// The gate and up sums' error reaches SwiGLU through its slope (mag), and its tanh may flush denormals: add both.
    pub fn bounds(self: *Matrix, _: []const f64, mag: []const f64, allow: []f64) !void {
        if (self.o.out != .act) return;
        const gm = c.gamma(@floatFromInt(depth(self.shape)), 0x1p-24);
        for (allow, mag) |*l, m| l.* += gm * m + 0x1p-100;
    }

    pub fn simulate(self: *Matrix, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (self.o.out == .act) {
            @memset(out, 0);
            return;
        }
        const sz = self.shape;
        const t = try self.arena.allocator().alloc(f64, sz.k);
        for (out, 0..) |*v, i| {
            const gi = i / (sz.rows * sz.n);
            const r = (i / sz.n) % sz.rows;
            const j = i % sz.n;
            const xrow = if (self.o.part == .gate_up) self.x[r * sz.k ..][0..sz.k] else self.x[(gi * sz.rows + r) * sz.k ..][0..sz.k];
            const w = self.wrow(expert_of[gi], j);
            for (t, xrow, w) |*term, xv, wv| term.* = @as(f64, model.bf32(xv)) * model.bf32(wv);
            v.* = @as(f32, @floatCast(core.rows.sumIn(acc, order, t)));
        }
    }
};
