//! Numerical, 0-ULP replacement, and negative-control contracts for gfx12 exact FP16 exl3_mul24 kernels (K=4, K=6).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const Profile = @import("contract_entry.zig").Profile;

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const fmt = core.exl3_format;
const exl3 = hip.launches.exl3;
const m24 = hip.launches.exl3_mul24;
const moe_k = @import("contract_exl3_mul24_moe.zig");

pub const Kind = enum { mm16_f16, mm16_group_replace, nb128_pack_replace, mm16_pr_replace, dense_f16_replace };

pub const Reg = struct { kind: Kind, halves: u32 = 8, control: bool = false };

/// gfx12 exact-activation exl3_mul24 numerical, 0-ULP replacement, and planted gate-3 negative-control registrations.
pub const registrations = [_]Reg{
    .{ .kind = .mm16_f16, .halves = 8 },
    .{ .kind = .mm16_f16, .halves = 12 },
    .{ .kind = .mm16_f16, .halves = 8, .control = true },
    .{ .kind = .mm16_group_replace, .halves = 8 },
    .{ .kind = .mm16_group_replace, .halves = 8, .control = true },
    .{ .kind = .nb128_pack_replace, .halves = 8 },
    .{ .kind = .nb128_pack_replace, .halves = 12 },
    .{ .kind = .nb128_pack_replace, .halves = 8, .control = true },
    .{ .kind = .mm16_pr_replace, .halves = 8 },
    .{ .kind = .mm16_pr_replace, .halves = 12 },
    .{ .kind = .mm16_pr_replace, .halves = 8, .control = true },
    .{ .kind = .dense_f16_replace, .halves = 8 },
    .{ .kind = .dense_f16_replace, .halves = 12 },
    .{ .kind = .dense_f16_replace, .halves = 8, .control = true },
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const shapes = [_]c.Shape{ sh(1, 256, 512), sh(5, 256, 512), sh(8, 256, 256) };
const blocks: c.Tile = .{ .size = 128, .step = 128, .min = 128 };

fn name(r: Reg) []const u8 {
    if (r.control) return switch (r.kind) {
        .mm16_f16 => "control: tf_exl3_m24_mm16_f16 reads its input rows one row late",
        .mm16_group_replace => "control: tf_exl3_m24_mm16_f16_group reads its input rows one row late",
        .nb128_pack_replace => "control: tf_exl3_m24_mm16_f16 (packMul24Nb) reads its input rows one row late",
        .mm16_pr_replace => "control: tf_exl3_m24_mm16_f16_pr_m32 reads its input rows one row late",
        .dense_f16_replace => "control: tf_exl3_m24_dense_f16 reads its input rows one row late",
    };
    return switch (r.kind) {
        .mm16_f16 => if (r.halves == 8) "hip exl3_mul24 tf_exl3_m24_mm16_f16_k8 (4-bit vs unpackMul24)" else "hip exl3_mul24 tf_exl3_m24_mm16_f16_k12 (6-bit vs unpackMul24)",
        .mm16_group_replace => "hip exl3_mul24 tf_exl3_m24_mm16_f16_group (replaces single mm16_f16)",
        .nb128_pack_replace => if (r.halves == 8) "hip exl3_mul24 packMul24Nb mm16_f16_k8 (replaces raw trellis)" else "hip exl3_mul24 packMul24Nb mm16_f16_k12 (replaces raw trellis)",
        .mm16_pr_replace => if (r.halves == 8) "hip exl3_mul24 rot_f16_group + mm16_f16_pr_m32_k8 (replaces mm16_f16)" else "hip exl3_mul24 rot_f16_group + mm16_f16_pr_m32_k12 (replaces mm16_f16)",
        .dense_f16_replace => if (r.halves == 8) "hip exl3_mul24 rot_in + dense_f16_k8 (replaces mm16_f16)" else "hip exl3_mul24 rot_in + dense_f16_k12 (replaces mm16_f16)",
    };
}

fn depth(s: c.Shape) usize {
    return s.k + 64;
}

pub fn spec(r: Reg) c.Spec {
    const replaces: ?[]const u8 = switch (r.kind) {
        .mm16_group_replace, .mm16_pr_replace, .dense_f16_replace => "tf_exl3_m24_mm16_f16",
        .nb128_pack_replace => "tf_exl3_m24_mm16_f16 (raw trellis)",
        .mm16_f16 => null,
    };
    return .{
        .name = name(r),
        .accum = .none,
        .depth = depth,
        .out = .bf16,
        .tiles = .{ .{ .size = 16 }, blocks, blocks },
        .served = &shapes,
        .replaces = replaces,
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    reg: Reg,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    suh: []u16 = &.{},
    svh: []u16 = &.{},
    trellis: []i16 = &.{},
    packed_t: []i16 = &.{},
    dx: u64 = 0,
    dsuh: u64 = 0,
    dsvh: u64 = 0,
    dt: u64 = 0,
    dt_pk: u64 = 0,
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
        self.rig.a.free(self.suh);
        self.rig.a.free(self.svh);
        self.rig.a.free(self.trellis);
        self.rig.a.free(self.packed_t);
        self.x = &.{};
        self.suh = &.{};
        self.svh = &.{};
        self.trellis = &.{};
        self.packed_t = &.{};
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.reg), .ctx = self, .vt = &vt, .control = if (self.reg.control) .shapes else null };
    }

    const vt = g.hooks(Case);

    fn fits(s: c.Shape) bool {
        return s.rows >= 1 and s.rows <= 16 and s.n >= 128 and s.n % 128 == 0 and s.k >= 128 and s.k % 128 == 0;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!fits(shape)) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const extra: usize = @intFromBool(self.reg.control);
        const w = fmt.Width{ .halves = @intCast(self.reg.halves) };
        self.x = try a.alloc(u16, (shape.rows + extra) * shape.k);
        self.suh = try a.alloc(u16, shape.k);
        self.svh = try a.alloc(u16, shape.n);
        self.trellis = try a.alloc(i16, (shape.k / 16) * (shape.n / 16) * w.tileWords());
        for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        for (self.suh) |*v| v.* = @bitCast(@as(f16, if (rng.boolean()) 1.0 else -1.0));
        for (self.svh) |*v| v.* = @bitCast(@as(f16, if (rng.boolean()) 1.0 else -1.0));
        rng.bytes(std.mem.sliceAsBytes(self.trellis));
        if (fill == .nonfinite and shape.rows > 2) {
            self.x[1 * shape.k + 3] = 0x7fc0;
            self.x[2 * shape.k + 5] = 0x7f80;
            self.x[2 * shape.k + 9] = 0xff80;
        }
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.dsuh = try self.rig.input(std.mem.sliceAsBytes(self.suh));
        self.dsvh = try self.rig.input(std.mem.sliceAsBytes(self.svh));
        self.dt = try self.rig.input(std.mem.sliceAsBytes(self.trellis));
        if (self.reg.kind == .nb128_pack_replace) {
            self.packed_t = try a.alloc(i16, self.trellis.len);
            core.quant.exl3.packMul24Nb(std.mem.sliceAsBytes(self.trellis), std.mem.sliceAsBytes(self.packed_t), shape.k, shape.n, @intCast(self.reg.halves));
            self.dt_pk = try self.rig.input(std.mem.sliceAsBytes(self.packed_t));
        }
        self.out = try self.rig.output(self.count() * 2);
        return true;
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    fn mmArgs(self: *const Case, fault: u64, packed_nb: bool, out_ptr: u64) m24.MmArgs {
        const st = exl3.stored(self.dt, self.reg.halves, self.shape.n);
        const mult: usize = if (self.reg.halves == 8) 16 else 24;
        return .{
            .x = self.dx + fault * self.shape.k * 2,
            .suh = self.dsuh,
            .t = if (packed_nb) self.dt_pk else st.words,
            .stride_k = if (packed_nb) @intCast(8 * 4 * @as(usize, self.reg.halves)) else @intCast(st.stride_k),
            .stride_nb = if (packed_nb) @intCast(self.shape.k * mult) else @intCast(st.stride_nb),
            .svh = self.dsvh,
            .y = out_ptr,
            .n = @intCast(self.shape.n),
            .x_kind = 2,
            .y_kind = 2,
            .m = @intCast(self.shape.rows),
            .k = @intCast(self.shape.k),
            .sk = 1,
            .rot = 1,
        };
    }

    fn groupArgs(self: *const Case, fault: u64) m24.GroupArgs {
        const st = exl3.stored(self.dt, self.reg.halves, self.shape.n);
        var mats: [m24.max_group]m24.GroupMat = @splat(.{});
        mats[0] = .{
            .suh = self.dsuh,
            .t = st.words,
            .stride_k = @intCast(st.stride_k),
            .stride_nb = @intCast(st.stride_nb),
            .svh = self.dsvh,
            .y = self.out,
            .n = @intCast(self.shape.n),
            .nb_off = 0,
            .k2 = @intCast(self.reg.halves),
        };
        return .{
            .x = self.dx + fault * self.shape.k * 2,
            .mats = mats,
            .count = 1,
            .x_kind = 2,
            .y_kind = 2,
            .m = @intCast(self.shape.rows),
            .k = @intCast(self.shape.k),
            .sk = 1,
        };
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s.handle;
        const fault: u64 = @intFromBool(self.reg.control);
        const nb = self.shape.n / 128;
        const st = exl3.stored(self.dt, self.reg.halves, self.shape.n);
        switch (self.reg.kind) {
            .mm16_f16 => try m24.mm16F16(self.l, self.reg.halves, self.mmArgs(fault, false, self.out), s),
            .mm16_group_replace => try m24.mm16F16Group(self.l, self.groupArgs(fault), nb, s),
            .nb128_pack_replace => try m24.mm16F16(self.l, self.reg.halves, self.mmArgs(fault, true, self.out), s),
            .mm16_pr_replace => {
                const dxh = try self.rig.scratch(self.shape.rows * self.shape.k * 2);
                try m24.rotF16Group(self.l, .{
                    .x = self.dx + fault * self.shape.k * 2,
                    .suh = .{ self.dsuh, 0, 0, 0 },
                    .xh = .{ dxh, 0, 0, 0 },
                    .count = 1,
                    .x_kind = 2,
                    .m = @intCast(self.shape.rows),
                    .k = @intCast(self.shape.k),
                }, s);
                try m24.mm16F16Pr(self.l, self.reg.halves, .{
                    .mat = .{
                        .xh = dxh,
                        .t = st.words,
                        .stride_k = @intCast(st.stride_k),
                        .stride_nb = @intCast(st.stride_nb),
                        .svh = self.dsvh,
                        .y = self.out,
                        .n = @intCast(self.shape.n),
                        .nb_off = 0,
                        .k2 = @intCast(self.reg.halves),
                    },
                    .y_kind = 2,
                    .m = @intCast(self.shape.rows),
                    .k = @intCast(self.shape.k),
                    .sk = 1,
                }, s);
            },
            .dense_f16_replace => {
                const dxh = try self.rig.scratch(self.shape.rows * self.shape.k * 2);
                try exl3.rotIn(self.l, self.dx + fault * self.shape.k * 2, 2, self.dsuh, dxh, self.shape.rows, self.shape.k, s);
                try m24.denseF16SubMs(self.l, self.reg.halves, .{
                    .xh = dxh,
                    .t = st.words,
                    .stride_k = @intCast(st.stride_k),
                    .stride_nb = @intCast(st.stride_nb),
                    .svh = self.dsvh,
                    .y = self.out,
                    .y_kind = 2,
                    .m = @intCast(self.shape.rows),
                    .k = @intCast(self.shape.k),
                    .n = @intCast(self.shape.n),
                    .m0 = 0,
                    .m_count = @intCast(self.shape.rows),
                    .nb0 = 0,
                }, s);
            },
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        const s = self.rig.s.handle;
        const len = self.count() * 2;
        const base = try self.rig.scratch(len);
        switch (self.reg.kind) {
            .mm16_group_replace, .nb128_pack_replace, .mm16_pr_replace, .dense_f16_replace => {
                try m24.mm16F16(self.l, self.reg.halves, self.mmArgs(0, false, base), s);
            },
            .mm16_f16 => unreachable,
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(base, len);
    }

    pub fn bounds(_: *Case, want: []const f64, mag: []const f64, allow: []f64) !void {
        const tol: f64 = 2e-2;
        for (allow, want, mag) |*l, w, m| l.* = @max(tol, tol * (@abs(w) + m * 0.05));
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        try mul24Ref(self.rig.a, .{ .halves = @intCast(self.reg.halves) }, self.trellis, self.suh, self.svh, self.x, self.shape, want, mag);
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
    var cases: [registrations.len]Case = undefined;
    for (&cases, registrations) |*m, reg| m.* = .init(a, &r, s, &l, reg);
    defer for (&cases) |*m| m.deinit();
    for (&cases) |*m| try kernels.append(a, m.kernel());
    var moe_cases: [moe_k.registrations.len]moe_k.Case = undefined;
    for (&moe_cases, moe_k.registrations) |*m, reg| m.* = .init(a, &r, s, &l, reg);
    defer for (&moe_cases) |*m| m.deinit();
    for (&moe_cases) |*m| try kernels.append(a, m.kernel());
    var tally: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x6b63, &tally);
    return tally;
}

fn mul24Ref(a: std.mem.Allocator, w: fmt.Width, trellis: []const i16, suh: []const u16, svh: []const u16, x: []const u16, s: c.Shape, want: []f64, mag: []f64) !void {
    const wq = try a.alloc(f16, s.k * s.n);
    defer a.free(wq);
    fmt.unpackMul24(w, trellis, s.k / 16, s.n / 16, wq);
    const xr = try a.alloc(f64, s.k);
    defer a.free(xr);
    const yr = try a.alloc(f64, s.n);
    defer a.free(yr);
    const ma = try a.alloc(f64, s.n);
    defer a.free(ma);
    const had_scale: f64 = 1.0 / @sqrt(@as(f64, 128.0));
    for (0..s.rows) |r| {
        for (0..s.k) |q| xr[q] = c.fromBf16(x[r * s.k + q]) * @as(f64, @as(f16, @bitCast(suh[q])));
        var bk: usize = 0;
        while (bk < s.k) : (bk += 128) {
            fwht128(xr[bk .. bk + 128]);
            for (xr[bk .. bk + 128]) |*v| v.* *= had_scale;
        }
        for (0..s.n) |j| {
            var sum: f64 = 0;
            var abs: f64 = 0;
            for (0..s.k) |q| {
                const p = xr[q] * @as(f64, wq[q * s.n + j]);
                sum += p;
                abs += @abs(p);
            }
            yr[j] = sum;
            ma[j] = abs;
        }
        var bn: usize = 0;
        while (bn < s.n) : (bn += 128) {
            fwht128(yr[bn .. bn + 128]);
            for (0..128) |j| {
                want[r * s.n + bn + j] = yr[bn + j] * had_scale * @as(f64, @as(f16, @bitCast(svh[bn + j])));
                mag[r * s.n + bn + j] = ma[bn + j];
            }
        }
    }
}

fn fwht128(v: []f64) void {
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
}

test "exl3_mul24 contract reference: unpackMul24, packMul24Nb bijection, and shifted-row negative control" {
    const a = std.testing.allocator;
    const s: c.Shape = .{ .rows = 2, .n = 128, .k = 128 };
    const w = fmt.Width{ .halves = 8 };
    var prng = std.Random.DefaultPrng.init(0x7898);
    const rng = prng.random();
    const x = try a.alloc(u16, 3 * s.k);
    defer a.free(x);
    const suh = try a.alloc(u16, s.k);
    defer a.free(suh);
    const svh = try a.alloc(u16, s.n);
    defer a.free(svh);
    const trellis = try a.alloc(i16, (s.k / 16) * (s.n / 16) * w.tileWords());
    defer a.free(trellis);
    const packed_t = try a.alloc(i16, trellis.len);
    defer a.free(packed_t);
    for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
    for (suh) |*v| v.* = @bitCast(@as(f16, 1.0));
    for (svh) |*v| v.* = @bitCast(@as(f16, 1.0));
    rng.bytes(std.mem.sliceAsBytes(trellis));
    core.quant.exl3.packMul24Nb(std.mem.sliceAsBytes(trellis), std.mem.sliceAsBytes(packed_t), s.k, s.n, 8);
    try std.testing.expectEqual(trellis.len, packed_t.len);
    const want = try a.alloc(f64, s.rows * s.n);
    defer a.free(want);
    const shifted = try a.alloc(f64, s.rows * s.n);
    defer a.free(shifted);
    const mag = try a.alloc(f64, s.rows * s.n);
    defer a.free(mag);
    try mul24Ref(a, w, trellis, suh, svh, x[0 .. s.rows * s.k], s, want, mag);
    try mul24Ref(a, w, trellis, suh, svh, x[s.k .. (s.rows + 1) * s.k], s, shifted, mag);
    var diff: f64 = 0;
    for (want, shifted) |u, v| diff = @max(diff, @abs(u - v));
    try std.testing.expect(diff > 1e-2);
    for (registrations) |reg| try std.testing.expect(spec(reg).served.len > 0);
}

test {
    _ = moe_k;
}
