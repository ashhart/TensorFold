//! Numerical, 0-ULP replacement, and negative-control contracts for HIP exl3_hc kernels (HC down/up, w12f/w12p).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const Profile = @import("contract_entry.zig").Profile;

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const hc = hip.launches.exl3_hc;
const frag = hc.hc_frag;
const pre = hc.hc_pre;
const prologues = @import("contract_exl3_prologues.zig");

pub const Kind = enum {
    hc_down,
    hc_up,
    hc_down_bf16_replace,
    hc_up_bf16_replace,
    w12f_replace,
    w12p_replace,
};

pub const Reg = struct { kind: Kind, control: bool = false };

/// Portable exl3_hc registrations (all RDNA/CDNA GPUs) and their planted gate-3 negative controls.
pub const registrations = [_]Reg{
    .{ .kind = .hc_down },
    .{ .kind = .hc_down, .control = true },
    .{ .kind = .hc_up },
    .{ .kind = .hc_up, .control = true },
};

/// gfx12-only exl3_hc 0-ULP replacement registrations plus planted gate-3 negative controls.
pub const gfx12_registrations = [_]Reg{
    .{ .kind = .hc_down_bf16_replace },
    .{ .kind = .hc_down_bf16_replace, .control = true },
    .{ .kind = .hc_up_bf16_replace },
    .{ .kind = .hc_up_bf16_replace, .control = true },
    .{ .kind = .w12f_replace },
    .{ .kind = .w12f_replace, .control = true },
    .{ .kind = .w12p_replace },
    .{ .kind = .w12p_replace, .control = true },
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const hc_down_shapes = [_]c.Shape{ sh(5, 128, 256), sh(1, 128, 256), sh(17, 256, 256) };
const hc_up_shapes = [_]c.Shape{ sh(5, 256, 128), sh(1, 256, 128), sh(17, 256, 128) };
const hc_streams: usize = 4;

fn depth(s: c.Shape) usize {
    return s.k + 8;
}

fn name(r: Reg) []const u8 {
    if (r.control) return switch (r.kind) {
        .hc_down => "control: tf_exl3_hc_down_gates_f16 reads h one row late",
        .hc_up => "control: tf_exl3_hc_up_mix_rot_f16 reads act one row late",
        .hc_down_bf16_replace => "control: tf_exl3_hc_down_gates_w12_bf16 reads h one row late",
        .hc_up_bf16_replace => "control: tf_exl3_hc_up_mix_rot_w12_bf16 reads act one row late",
        .w12f_replace => "control: tf_exl3_hc_down_gates_w12f_f16 reads h one row late",
        .w12p_replace => "control: tf_exl3_hc_up_mix_rot_w12p_f16 reads act one row late",
    };
    return switch (r.kind) {
        .hc_down => "hip exl3_hc tf_exl3_hc_down_gates_f16 (normed h to fp16 silu act)",
        .hc_up => "hip exl3_hc tf_exl3_hc_up_mix_rot_f16 (act + normed h to bf16 mixed_out)",
        .hc_down_bf16_replace => "hip exl3_hc tf_exl3_hc_down_gates_w12_bf16 (replaces dense_wmma12 + fn_hc_gates)",
        .hc_up_bf16_replace => "hip exl3_hc tf_exl3_hc_up_mix_rot_w12_bf16 (replaces dense_wmma12 + fn_hc_mix)",
        .w12f_replace => "hip exl3_hc tf_exl3_hc_down_gates_w12f_f16 (replaces n128 k32 tile)",
        .w12p_replace => "hip exl3_hc tf_exl3_hc_up_mix_rot_w12p_f16 (replaces w12 up tile)",
    };
}

pub fn spec(r: Reg) c.Spec {
    const tiles: [3]c.Tile = .{ .{ .size = 16 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } };
    return switch (r.kind) {
        .hc_down => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f16, .tiles = tiles, .served = &hc_down_shapes },
        .hc_up => .{ .name = name(r), .accum = .none, .depth = depth, .out = .bf16, .tiles = tiles, .served = &hc_up_shapes },
        .hc_down_bf16_replace => .{
            .name = name(r),
            .accum = .none,
            .depth = depth,
            .out = .bf16,
            .tiles = tiles,
            .served = &hc_down_shapes,
            .replaces = "dense_wmma12_gemm + fn_hc_gates",
        },
        .hc_up_bf16_replace => .{
            .name = name(r),
            .accum = .none,
            .depth = depth,
            .out = .bf16,
            .tiles = tiles,
            .served = &hc_up_shapes,
            .replaces = "dense_wmma12_gemm + fn_hc_mix",
        },
        .w12f_replace => .{
            .name = name(r),
            .accum = .none,
            .depth = depth,
            .out = .f16,
            .tiles = tiles,
            .served = &hc_down_shapes,
            .replaces = "tf_exl3_hc_down_gates_n128_f16",
        },
        .w12p_replace => .{
            .name = name(r),
            .accum = .none,
            .depth = depth,
            .out = .bf16,
            .tiles = tiles,
            .served = &hc_up_shapes,
            .replaces = "tf_exl3_hc_up_mix_rot_w12_f16",
        },
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    reg: Reg,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    w: []u16 = &.{},
    h: []u16 = &.{},
    dx: u64 = 0,
    dw: u64 = 0,
    dh: u64 = 0,
    out: u64 = 0,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, reg: Reg) Case {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .reg = reg };
    }

    pub fn deinit(self: *Case) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Case) void {
        self.rig.a.free(self.x);
        self.rig.a.free(self.w);
        self.rig.a.free(self.h);
        self.x = &.{};
        self.w = &.{};
        self.h = &.{};
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.reg), .ctx = self, .vt = &vt, .control = if (self.reg.control) .shapes else null };
    }

    const vt = g.hooks(Case);

    fn fits(self: *const Case, s: c.Shape) bool {
        if (s.rows == 0 or s.n == 0 or s.k == 0) return false;
        return switch (self.reg.kind) {
            .hc_down, .hc_down_bf16_replace => s.n % 128 == 0 and s.k % 128 == 0,
            .w12f_replace => s.rows <= frag.max_rows and s.n % 128 == 0 and s.k % 128 == 0,
            .hc_up, .hc_up_bf16_replace, .w12p_replace => s.n % 128 == 0 and s.k % 128 == 0,
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!self.fits(shape)) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const extra: usize = @intFromBool(self.reg.control);
        switch (self.reg.kind) {
            .hc_down, .w12f_replace => {
                const sh_dim = hc_streams * shape.k;
                self.h = try a.alloc(u16, (shape.rows + extra) * sh_dim);
                self.w = try a.alloc(u16, shape.n * sh_dim);
                for (self.h) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
                for (self.w) |*v| v.* = @bitCast(@as(f16, @floatCast((rng.float(f32) * 2 - 1) * 0.25)));
                if (fill == .nonfinite and shape.rows > 2) {
                    self.h[1 * sh_dim + 3] = 0x7fc0;
                    self.h[2 * sh_dim + 5] = 0x7f80;
                    self.h[2 * sh_dim + 9] = 0xff80;
                }
                self.dh = try self.rig.input(std.mem.sliceAsBytes(self.h));
                self.dw = try self.rig.input(std.mem.sliceAsBytes(self.w));
                self.out = try self.rig.output(self.count() * 2);
            },
            .hc_down_bf16_replace => {
                const sh_dim = hc_streams * shape.k;
                self.h = try a.alloc(u16, (shape.rows + extra) * sh_dim);
                self.w = try a.alloc(u16, (shape.n + hc_streams) * sh_dim);
                for (self.h) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
                for (self.w) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
                if (fill == .nonfinite and shape.rows > 2) {
                    self.h[1 * sh_dim + 3] = 0x7fc0;
                    self.h[2 * sh_dim + 5] = 0x7f80;
                    self.h[2 * sh_dim + 9] = 0xff80;
                }
                self.dh = try self.rig.input(std.mem.sliceAsBytes(self.h));
                self.dw = try self.rig.input(std.mem.sliceAsBytes(self.w));
                self.out = try self.rig.output(self.count() * 2);
            },
            .hc_up, .w12p_replace => {
                const sh_dim = hc_streams * shape.n;
                self.x = try a.alloc(u16, (shape.rows + extra) * shape.k);
                self.w = try a.alloc(u16, sh_dim * shape.k);
                self.h = try a.alloc(u16, shape.rows * sh_dim);
                for (self.x) |*v| v.* = @bitCast(@as(f16, @floatCast((rng.float(f32) * 2 - 1) * 0.25)));
                for (self.w) |*v| v.* = @bitCast(@as(f16, @floatCast((rng.float(f32) * 2 - 1) * 0.25)));
                for (self.h) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
                if (fill == .nonfinite and shape.rows > 2) {
                    self.x[1 * shape.k + 3] = 0x7e00;
                    self.h[2 * sh_dim + 5] = 0x7f80;
                    self.h[2 * sh_dim + 9] = 0xff80;
                }
                self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dw = try self.rig.input(std.mem.sliceAsBytes(self.w));
                self.dh = try self.rig.input(std.mem.sliceAsBytes(self.h));
                self.out = try self.rig.output(self.count() * 2);
            },
            .hc_up_bf16_replace => {
                const sh_dim = hc_streams * shape.n;
                self.x = try a.alloc(u16, (shape.rows + extra) * shape.k);
                self.w = try a.alloc(u16, sh_dim * shape.k);
                self.h = try a.alloc(u16, shape.rows * sh_dim);
                for (self.x) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
                for (self.w) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
                for (self.h) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
                if (fill == .nonfinite and shape.rows > 2) {
                    self.x[1 * shape.k + 3] = 0x7fc0;
                    self.h[2 * sh_dim + 5] = 0x7f80;
                    self.h[2 * sh_dim + 9] = 0xff80;
                }
                self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dw = try self.rig.input(std.mem.sliceAsBytes(self.w));
                self.dh = try self.rig.input(std.mem.sliceAsBytes(self.h));
                self.out = try self.rig.output(self.count() * 2);
            },
        }
        return true;
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    fn downArgs(self: *const Case, fault: u64, out_ptr: u64) hc.HcDownArgs {
        const sh_dim: u64 = hc_streams * self.shape.k;
        return .{
            .h = self.dh + fault * sh_dim * 2,
            .part_sq = 0,
            .scale = 0,
            .rinv_out = 0,
            .w = self.dw,
            .act = out_ptr,
            .inject = 0,
            .kind = 2,
            .m = @intCast(self.shape.rows),
            .streams = @intCast(hc_streams),
            .hidden = @intCast(self.shape.k),
            .low = @intCast(self.shape.n),
            .nb_h = 0,
            .eps = 1e-6,
            .m0 = 0,
            .m_count = @intCast(self.shape.rows),
        };
    }

    fn upArgs(self: *const Case, fault: u64, out_ptr: u64) hc.HcUpMixRotArgs {
        return .{
            .act = self.dx + fault * self.shape.k * 2,
            .w_up = self.dw,
            .h = self.dh,
            .rinv = 0,
            .scale = 0,
            .mixed_out = out_ptr,
            .suh = .{ 0, 0, 0, 0 },
            .xh = .{ 0, 0, 0, 0 },
            .rot_count = 0,
            .kind = 2,
            .m = @intCast(self.shape.rows),
            .streams = @intCast(hc_streams),
            .hidden = @intCast(self.shape.n),
            .low = @intCast(self.shape.k),
            .m0 = 0,
            .m_count = @intCast(self.shape.rows),
        };
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s.handle;
        const fault: u64 = @intFromBool(self.reg.control);
        switch (self.reg.kind) {
            .hc_down => try hc.hcDownGatesK32(self.l, 1, self.downArgs(fault, self.out), s),
            .hc_up => try hc.hcUpMixRotK32(self.l, 1, self.upArgs(fault, self.out), s),
            .hc_down_bf16_replace => try hc.hcDownGates(self.l, 2, self.downArgs(fault, self.out), s),
            .hc_up_bf16_replace => try hc.hcUpMixRot(self.l, 2, self.upArgs(fault, self.out), s),
            .w12f_replace => try frag.launch(self.l, 1, self.downArgs(fault, self.out), s),
            .w12p_replace => try pre.launchUp(self.l, self.upArgs(fault, self.out), s),
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        const s = self.rig.s.handle;
        const len = self.count() * 2;
        const base = try self.rig.scratch(len);
        switch (self.reg.kind) {
            .hc_down_bf16_replace => {
                const n_down = self.shape.n + hc_streams;
                const sh_dim = hc_streams * self.shape.k;
                const dz = try self.rig.scratch(self.shape.rows * n_down * 4);
                const dinj = try self.rig.scratch(self.shape.rows * hc_streams * 2);
                try self.l.dense.gemm(self.rig.r, .wmma12, self.dh, self.dw, dz, 0, @intCast(self.shape.rows), @intCast(n_down), @intCast(sh_dim), s);
                try self.l.fn_hc_gates(@ptrFromInt(dz), @ptrFromInt(base), @ptrFromInt(dinj), 2, @intCast(self.shape.rows), @intCast(self.shape.n), @intCast(hc_streams), s);
            },
            .hc_up_bf16_replace => {
                const sh_dim = hc_streams * self.shape.n;
                const dz = try self.rig.scratch(self.shape.rows * sh_dim * 4);
                try self.l.dense.gemm(self.rig.r, .wmma12, self.dx, self.dw, dz, 0, @intCast(self.shape.rows), @intCast(sh_dim), @intCast(self.shape.k), s);
                try self.l.fn_hc_mix(@ptrFromInt(dz), @ptrFromInt(self.dh), @ptrFromInt(base), 2, @intCast(self.shape.rows), @intCast(hc_streams), @intCast(self.shape.n), s);
            },
            .w12f_replace => try hc.hcDownGatesK32(self.l, 1, self.downArgs(0, base), s),
            .w12p_replace => try hc.hcUpMixRot(self.l, 1, self.upArgs(0, base), s),
            else => unreachable,
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(base, len);
    }

    pub fn bounds(self: *Case, want: []const f64, _: []const f64, allow: []f64) !void {
        if (self.reg.kind == .hc_down or self.reg.kind == .hc_up) {
            for (allow, want) |*l, w| l.* = @max(2e-2, 2e-2 * @abs(w));
        }
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        switch (self.reg.kind) {
            .hc_down, .w12f_replace => hcDownRef(self.h, self.w, self.shape, false, want, mag),
            .hc_down_bf16_replace => hcDownRef(self.h, self.w, self.shape, true, want, mag),
            .hc_up, .w12p_replace => hcUpRef(self.x, self.w, self.h, self.shape, false, want, mag),
            .hc_up_bf16_replace => hcUpRef(self.x, self.w, self.h, self.shape, true, want, mag),
        }
    }
};

pub fn run(a: std.mem.Allocator, _: std.Io, _: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var l = try hip.Launcher.load(&r, .{}, hip.kernels.images);
    defer l.unload();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    var base: [registrations.len]Case = undefined;
    for (&base, registrations) |*m, reg| m.* = .init(a, &r, s, &l, reg);
    defer for (&base) |*m| m.deinit();
    for (&base) |*m| try kernels.append(a, m.kernel());
    var pro: [prologues.registrations.len]prologues.Case = undefined;
    for (&pro, prologues.registrations) |*m, reg| m.* = .init(a, &r, s, &l, reg);
    defer for (&pro) |*m| m.deinit();
    for (&pro) |*m| try kernels.append(a, m.kernel());
    var g12: [gfx12_registrations.len]Case = undefined;
    for (&g12, gfx12_registrations) |*m, reg| m.* = .init(a, &r, s, &l, reg);
    defer for (&g12) |*m| m.deinit();
    if (l.dense.wmma12) for (&g12) |*m| try kernels.append(a, m.kernel());
    var tally: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x6b63, &tally);
    return tally;
}

fn hcDownRef(h: []const u16, w: []const u16, s: c.Shape, bf16_w: bool, want: []f64, mag: []f64) void {
    const sh_dim = hc_streams * s.k;
    const inv_s: f64 = 1.0 / @as(f64, hc_streams);
    for (0..s.rows) |r| for (0..s.n) |j| {
        var sum: f64 = 0;
        var abs: f64 = 0;
        for (0..sh_dim) |q| {
            const wv = if (bf16_w) c.fromBf16(w[j * sh_dim + q]) else @as(f64, @as(f16, @bitCast(w[j * sh_dim + q])));
            const p = c.fromBf16(h[r * sh_dim + q]) * wv;
            sum += p;
            abs += @abs(p);
        }
        const v = sum * inv_s;
        want[r * s.n + j] = v / (1.0 + @exp(-v));
        mag[r * s.n + j] = abs * inv_s;
    };
}

fn hcUpRef(act: []const u16, w: []const u16, h: []const u16, s: c.Shape, bf16_aw: bool, want: []f64, mag: []f64) void {
    const sh_dim = hc_streams * s.n;
    const inv_s: f64 = 1.0 / @as(f64, hc_streams);
    for (0..s.rows) |r| for (0..s.n) |j| {
        var mix: f64 = 0;
        var abs: f64 = 0;
        for (0..hc_streams) |st| {
            const col = st * s.n + j;
            var dot: f64 = 0;
            for (0..s.k) |q| {
                const av = if (bf16_aw) c.fromBf16(act[r * s.k + q]) else @as(f64, @as(f16, @bitCast(act[r * s.k + q])));
                const wv = if (bf16_aw) c.fromBf16(w[col * s.k + q]) else @as(f64, @as(f16, @bitCast(w[col * s.k + q])));
                dot += av * wv;
            }
            const g_val = 1.0 / (1.0 + @exp(-dot));
            const term = g_val * c.fromBf16(h[r * sh_dim + col]);
            mix += term;
            abs += @abs(term);
        }
        want[r * s.n + j] = mix * inv_s;
        mag[r * s.n + j] = abs * inv_s;
    };
}

test "exl3_hc contract reference: float64 references and shifted-row negative controls diverge" {
    const a = std.testing.allocator;
    const s: c.Shape = .{ .rows = 2, .n = 4, .k = 4 };
    const sh_dim = hc_streams * s.k;
    var prng = std.Random.DefaultPrng.init(0x7898);
    const rng = prng.random();
    const h = try a.alloc(u16, 3 * sh_dim);
    defer a.free(h);
    const w = try a.alloc(u16, s.n * sh_dim);
    defer a.free(w);
    for (h) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
    for (w) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
    const want = try a.alloc(f64, s.rows * s.n);
    defer a.free(want);
    const shifted = try a.alloc(f64, s.rows * s.n);
    defer a.free(shifted);
    const mag = try a.alloc(f64, s.rows * s.n);
    defer a.free(mag);
    hcDownRef(h[0 .. s.rows * sh_dim], w, s, true, want, mag);
    hcDownRef(h[sh_dim .. (s.rows + 1) * sh_dim], w, s, true, shifted, mag);
    var diff: f64 = 0;
    for (want, shifted) |u, v| diff = @max(diff, @abs(u - v));
    try std.testing.expect(diff > 1e-3);
    for (registrations) |reg| try std.testing.expect(spec(reg).served.len > 0);
    for (gfx12_registrations) |reg| try std.testing.expect(spec(reg).served.len > 0);
}

test {
    _ = prologues;
}
