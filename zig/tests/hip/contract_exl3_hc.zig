//! Numerical, replacement, and negative-control contracts for HIP exl3_hc kernels (plain_wmma, HC down/up, w12f/w12p).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const hc = hip.launches.exl3_hc;
const frag = hc.hc_frag;
const pre = hc.hc_pre;

pub const Kind = enum { plain_wmma, hc_down, hc_up, w12f_replace, w12p_replace, plain_w12 };

pub const Reg = struct { kind: Kind, control: bool = false };

/// Portable exl3_hc registrations (all RDNA/CDNA GPUs) and their planted gate-3 negative controls.
pub const registrations = [_]Reg{
    .{ .kind = .plain_wmma },
    .{ .kind = .plain_wmma, .control = true },
    .{ .kind = .hc_down },
    .{ .kind = .hc_down, .control = true },
    .{ .kind = .hc_up },
    .{ .kind = .hc_up, .control = true },
};

/// gfx12-only exl3_hc replacement and wide-WMMA registrations plus planted gate-3 negative controls.
pub const gfx12_registrations = [_]Reg{
    .{ .kind = .w12f_replace },
    .{ .kind = .w12f_replace, .control = true },
    .{ .kind = .w12p_replace },
    .{ .kind = .w12p_replace, .control = true },
    .{ .kind = .plain_w12 },
    .{ .kind = .plain_w12, .control = true },
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const plain_shapes = [_]c.Shape{ sh(5, 128, 256), sh(1, 64, 128), sh(17, 192, 256) };
const hc_down_shapes = [_]c.Shape{ sh(5, 128, 256), sh(1, 128, 256), sh(17, 256, 256) };
const hc_up_shapes = [_]c.Shape{ sh(5, 256, 128), sh(1, 256, 128), sh(17, 256, 128) };
const hc_streams: usize = 4;

fn plainDepth(s: c.Shape) usize {
    return s.k + 8;
}

fn name(r: Reg) []const u8 {
    if (r.control) return switch (r.kind) {
        .plain_wmma => "control: tf_exl3_plain_wmma reads its input rows one row late",
        .hc_down => "control: tf_exl3_hc_down_gates_f16 reads h one row late",
        .hc_up => "control: tf_exl3_hc_up_mix_rot_f16 reads act one row late",
        .w12f_replace => "control: tf_exl3_hc_down_gates_w12f_f16 reads h one row late",
        .w12p_replace => "control: tf_exl3_hc_up_mix_rot_w12p_f16 reads act one row late",
        .plain_w12 => "control: tf_exl3_plain_w12_128 reads its input rows one row late",
    };
    return switch (r.kind) {
        .plain_wmma => "hip exl3_hc tf_exl3_plain_wmma (fp16 weights over bf16 rows, fp32 out)",
        .hc_down => "hip exl3_hc tf_exl3_hc_down_gates_f16 (normed h to bf16 silu act)",
        .hc_up => "hip exl3_hc tf_exl3_hc_up_mix_rot_f16 (act + normed h to bf16 mixed_out)",
        .w12f_replace => "hip exl3_hc tf_exl3_hc_down_gates_w12f_f16 (replaces n128 k32 tile)",
        .w12p_replace => "hip exl3_hc tf_exl3_hc_up_mix_rot_w12p_f16 (replaces w12 up tile)",
        .plain_w12 => "hip exl3_hc tf_exl3_plain_w12_128 (gfx12 BK=64 fp16 weights, fp32 out)",
    };
}

pub fn spec(r: Reg) c.Spec {
    return switch (r.kind) {
        .plain_wmma, .plain_w12 => .{
            .name = name(r),
            .accum = .f32,
            .depth = plainDepth,
            .out = .f32,
            .tiles = .{ .{ .size = 16 }, .{ .size = 64, .step = 64, .min = 64 }, .{ .size = 64, .step = 64, .min = 64 } },
            .served = &plain_shapes,
        },
        .hc_down => .{
            .name = name(r),
            .accum = .none,
            .depth = plainDepth,
            .out = .bf16,
            .tiles = .{ .{ .size = 16 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
            .served = &hc_down_shapes,
        },
        .hc_up => .{
            .name = name(r),
            .accum = .none,
            .depth = plainDepth,
            .out = .bf16,
            .tiles = .{ .{ .size = 16 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
            .served = &hc_up_shapes,
        },
        .w12f_replace => .{
            .name = name(r),
            .accum = .none,
            .depth = plainDepth,
            .out = .bf16,
            .tiles = .{ .{ .size = 16 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
            .served = &hc_down_shapes,
            .replaces = "tf_exl3_hc_down_gates_n128_f16",
        },
        .w12p_replace => .{
            .name = name(r),
            .accum = .none,
            .depth = plainDepth,
            .out = .bf16,
            .tiles = .{ .{ .size = 16 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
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
    base_bytes: []u8 = &.{},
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
        self.rig.a.free(self.base_bytes);
        self.x = &.{};
        self.w = &.{};
        self.h = &.{};
        self.base_bytes = &.{};
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.reg), .ctx = self, .vt = &vt, .control = if (self.reg.control) .shapes else null };
    }

    const vt = g.hooks(Case);

    fn fits(self: *const Case, s: c.Shape) bool {
        if (s.rows == 0 or s.n == 0 or s.k == 0) return false;
        return switch (self.reg.kind) {
            .plain_wmma => s.n % 64 == 0 and s.k % 64 == 0,
            .plain_w12 => s.n % 64 == 0 and s.k % 64 == 0,
            .hc_down => s.n % 128 == 0 and s.k % 128 == 0,
            .w12f_replace => s.rows <= frag.max_rows and s.n % 128 == 0 and s.k % 128 == 0,
            .hc_up, .w12p_replace => s.n % 128 == 0 and s.k % 128 == 0,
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
            .plain_wmma, .plain_w12 => {
                self.x = try a.alloc(u16, (shape.rows + extra) * shape.k);
                self.w = try a.alloc(u16, shape.n * shape.k);
                for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                for (self.w) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
                if (fill == .stress) {
                    @memset(self.x, c.toBf16(@as(f32, 4096)));
                    @memset(self.w, @bitCast(@as(f16, -0.6513671875)));
                } else if (fill == .nonfinite and shape.rows > 2) {
                    self.x[1 * shape.k + 3] = 0x7fc0;
                    self.x[2 * shape.k + 5] = 0x7f80;
                    self.x[2 * shape.k + 9] = 0xff80;
                }
                self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dw = try self.rig.input(std.mem.sliceAsBytes(self.w));
                self.out = try self.rig.output(self.count() * 4);
            },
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
            .hc_up, .w12p_replace => {
                const sh_dim = hc_streams * shape.n;
                self.x = try a.alloc(u16, (shape.rows + extra) * shape.k);
                self.w = try a.alloc(u16, sh_dim * shape.k);
                self.h = try a.alloc(u16, shape.rows * sh_dim);
                for (self.x) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
                for (self.w) |*v| v.* = @bitCast(@as(f16, @floatCast((rng.float(f32) * 2 - 1) * 0.25)));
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

    fn downArgs(self: *const Case, fault: u64) hc.HcDownArgs {
        const sh_dim: u64 = hc_streams * self.shape.k;
        return .{
            .h = self.dh + fault * sh_dim * 2,
            .part_sq = 0,
            .scale = 0,
            .rinv_out = 0,
            .w = self.dw,
            .act = self.out,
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

    fn upArgs(self: *const Case, fault: u64) hc.HcUpMixRotArgs {
        return .{
            .act = self.dx + fault * self.shape.k * 2,
            .w_up = self.dw,
            .h = self.dh,
            .rinv = 0,
            .scale = 0,
            .mixed_out = self.out,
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
            .plain_wmma, .plain_w12 => try hc.plainWmma(self.l, .{
                .x = self.dx + fault * self.shape.k * 2,
                .w1 = self.dw,
                .w2 = 0,
                .y1 = self.out,
                .y2 = 0,
                .x_kind = 2,
                .y_kind = 0,
                .m = @intCast(self.shape.rows),
                .k = @intCast(self.shape.k),
                .n1 = @intCast(self.shape.n),
                .n2 = 0,
                .m0 = 0,
                .m_count = @intCast(self.shape.rows),
            }, s),
            .hc_down => try hc.hcDownGatesK32(self.l, 1, self.downArgs(fault), s),
            .hc_up => try hc.hcUpMixRotK32(self.l, 1, self.upArgs(fault), s),
            .w12f_replace => try frag.launch(self.l, 1, self.downArgs(fault), s),
            .w12p_replace => try pre.launchUp(self.l, self.upArgs(fault), s),
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        const s = self.rig.s.handle;
        switch (self.reg.kind) {
            .w12f_replace => try hc.hcDownGatesK32(self.l, 1, self.downArgs(0), s),
            .w12p_replace => try hc.hcUpMixRot(self.l, 1, self.upArgs(0), s),
            else => unreachable,
        }
        try self.rig.s.synchronize();
        self.rig.a.free(self.base_bytes);
        self.base_bytes = try self.rig.a.dupe(u8, try self.rig.outputBytes());
        return self.base_bytes;
    }

    pub fn bounds(self: *Case, want: []const f64, _: []const f64, allow: []f64) !void {
        if (self.reg.kind == .hc_down or self.reg.kind == .hc_up) {
            for (allow, want) |*l, w| l.* = @max(2e-2, 2e-2 * @abs(w));
        }
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        switch (self.reg.kind) {
            .plain_wmma, .plain_w12 => try plainRef(self.rig.a, self.x, self.w, self.shape, want, mag, null, .sequential),
            .hc_down, .w12f_replace => hcDownRef(self.h, self.w, self.shape, want, mag),
            .hc_up, .w12p_replace => hcUpRef(self.x, self.w, self.h, self.shape, want, mag),
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        try plainRef(self.rig.a, self.x, self.w, self.shape, out, null, acc, order);
    }
};

fn plainRef(a: std.mem.Allocator, x: []const u16, w: []const u16, s: c.Shape, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
    const t = try a.alloc(f64, s.k);
    defer a.free(t);
    for (0..s.rows) |r| for (0..s.n) |j| {
        var abs: f64 = 0;
        for (t, 0..) |*e, q| {
            e.* = c.fromBf16(x[r * s.k + q]) * @as(f64, @as(f16, @bitCast(w[j * s.k + q])));
            abs += @abs(e.*);
        }
        want[r * s.n + j] = if (acc) |ac| contract.rows.sumIn(ac, order, t) else blk: {
            var sum: f64 = 0;
            for (t) |v| sum += v;
            break :blk sum;
        };
        if (mag) |m| m[r * s.n + j] = abs;
    };
}

fn hcDownRef(h: []const u16, w: []const u16, s: c.Shape, want: []f64, mag: []f64) void {
    const sh_dim = hc_streams * s.k;
    for (0..s.rows) |r| for (0..s.n) |j| {
        var sum: f64 = 0;
        var abs: f64 = 0;
        for (0..sh_dim) |q| {
            const p = c.fromBf16(h[r * sh_dim + q]) * @as(f64, @as(f16, @bitCast(w[j * sh_dim + q])));
            sum += p;
            abs += @abs(p);
        }
        want[r * s.n + j] = sum / (1.0 + @exp(-sum));
        mag[r * s.n + j] = abs;
    };
}

fn hcUpRef(act: []const u16, w: []const u16, h: []const u16, s: c.Shape, want: []f64, mag: []f64) void {
    const sh_dim = hc_streams * s.n;
    for (0..s.rows) |r| for (0..s.n) |j| {
        var mix: f64 = 0;
        var abs: f64 = 0;
        for (0..hc_streams) |st| {
            const col = st * s.n + j;
            var dot: f64 = 0;
            for (0..s.k) |q| dot += c.fromBf16(act[r * s.k + q]) * @as(f64, @as(f16, @bitCast(w[col * s.k + q])));
            const g_val = 1.0 / (1.0 + @exp(-dot));
            const term = g_val * c.fromBf16(h[r * sh_dim + col]);
            mix += term;
            abs += @abs(term);
        }
        want[r * s.n + j] = mix;
        mag[r * s.n + j] = abs;
    };
}

test "exl3_hc contract reference: float64 references and shifted-row negative controls diverge" {
    const a = std.testing.allocator;
    const s: c.Shape = .{ .rows = 2, .n = 4, .k = 4 };
    var prng = std.Random.DefaultPrng.init(0x7898);
    const rng = prng.random();
    const x = try a.alloc(u16, 3 * s.k);
    defer a.free(x);
    const w = try a.alloc(u16, s.n * s.k);
    defer a.free(w);
    for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
    for (w) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
    const want = try a.alloc(f64, s.rows * s.n);
    defer a.free(want);
    const shifted = try a.alloc(f64, s.rows * s.n);
    defer a.free(shifted);
    const mag = try a.alloc(f64, s.rows * s.n);
    defer a.free(mag);
    try plainRef(a, x[0 .. s.rows * s.k], w, s, want, mag, null, .sequential);
    try plainRef(a, x[s.k .. (s.rows + 1) * s.k], w, s, shifted, null, null, .sequential);
    var diff: f64 = 0;
    for (want, shifted) |u, v| diff = @max(diff, @abs(u - v));
    try std.testing.expect(diff > 1e-2);
    for (registrations) |reg| try std.testing.expect(spec(reg).served.len > 0);
    for (gfx12_registrations) |reg| try std.testing.expect(spec(reg).served.len > 0);
}
