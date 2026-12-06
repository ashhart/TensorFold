//! Bit-exact fused Gated DeltaNet step contract: compares fn_gdn_step_{1,mr}_exact against stock 4-launch sequence.
const std = @import("std");
const core = @import("core");
const xpu = @import("xpu");
const device = @import("contract_rig.zig");
const c = core.spec;
const g = core.gates;

const eps: f32 = 1e-6;
const ratio: usize = 2;

fn toBf(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return 0x7fc0;
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn depth(_: c.Shape) usize {
    return 0;
}

pub const Variant = enum { step_1, step_mr, control_inplace };

pub const GdnExact = struct {
    rig: device.Rig,
    k_step1: xpu.Kernel,
    k_stepmr: xpu.Kernel,
    k_front: xpu.Kernel,
    k_rows: xpu.Kernel,
    k_norm: xpu.Kernel,
    k_shift: xpu.Kernel,
    variant: Variant,
    arena: std.heap.ArenaAllocator,
    rows: usize = 0,
    nk: usize = 0,
    nv: usize = 0,
    p: ?*anyopaque = null,
    cw: ?*anyopaque = null,
    a_log: ?*anyopaque = null,
    dt_bias: ?*anyopaque = null,
    norm_w: ?*anyopaque = null,
    state_in: ?*anyopaque = null,
    conv_ref: ?*anyopaque = null,
    conv_got: ?*anyopaque = null,
    state_ref: ?*anyopaque = null,
    state_got: ?*anyopaque = null,
    out_ref: ?*anyopaque = null,
    out_got: ?*anyopaque = null,
    gq: ?*anyopaque = null,
    gk: ?*anyopaque = null,
    gv: ?*anyopaque = null,
    ggb: ?*anyopaque = null,
    ys: ?*anyopaque = null,
    conv_bytes: usize = 0,
    state_bytes: usize = 0,
    out_bytes: usize = 0,
    conv_init: []const u8 = &.{},

    pub fn init(a: std.mem.Allocator, dev: *device.Dev, variant: Variant) !GdnExact {
        return .{
            .rig = .{ .a = a, .dev = dev },
            .k_step1 = try dev.kernel(.flashnext35_gdnexact, "fn_gdn_step_1_exact", .{ 512, 1, 1 }),
            .k_stepmr = try dev.kernel(.flashnext35_gdnexact, "fn_gdn_step_mr_exact", .{ 512, 1, 1 }),
            .k_front = try dev.kernel(.flashnext_fp8, "fn_gdn_front", .{ 256, 1, 1 }),
            .k_rows = try dev.kernel(.flashnext_fp8, "fn_gdn_rows", .{ 16, 1, 1 }),
            .k_norm = try dev.kernel(.flashnext_fp8, "fn_gdn_norm", .{ 128, 1, 1 }),
            .k_shift = try dev.kernel(.flashnext_fp8, "fn_shift_window", .{ 256, 1, 1 }),
            .variant = variant,
            .arena = .init(a),
        };
    }

    pub fn deinit(self: *GdnExact) void {
        self.k_shift.deinit();
        self.k_norm.deinit();
        self.k_rows.deinit();
        self.k_front.deinit();
        self.k_stepmr.deinit();
        self.k_step1.deinit();
        self.arena.deinit();
        self.rig.deinit();
    }

    const served_1 = [_]c.Shape{ .{ .rows = 1, .n = 2, .k = 128 }, .{ .rows = 1, .n = 8, .k = 128 } };
    const served_mr = [_]c.Shape{ .{ .rows = 4, .n = 2, .k = 128 }, .{ .rows = 16, .n = 4, .k = 128 } };
    const vt = g.hooks(GdnExact);

    pub fn kernel(self: *GdnExact) g.Kernel {
        const name = switch (self.variant) {
            .step_1 => "Flash Next fused GDN step (R=1)",
            .step_mr => "Flash Next fused GDN step (R=2..16)",
            .control_inplace => "Flash Next fused GDN step skipping conv shift",
        };
        return .{ .ctx = self, .vt = &vt, .control = if (self.variant == .control_inplace) .shapes else null, .spec = .{
            .name = name,
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .nan = .{ .stated = "exact bit-for-bit replacement of fn_gdn_front + fn_gdn_rows + fn_gdn_norm + fn_shift_window" },
            .served = if (self.variant == .step_1) &served_1 else &served_mr,
            .tiles = .{ .{ .size = 16 }, .{}, .{} },
        } };
    }

    pub fn prepare(self: *GdnExact, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n == 0 or shape.n > 16) return false;
        if (self.variant == .step_1 and fill != .nonfinite and shape.rows != 1) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.rows = if (self.variant == .step_1) 1 else shape.rows;
        self.nk = shape.n;
        self.nv = shape.n * ratio;
        const c_dim = 2 * self.nk * 128 + self.nv * 128;
        const pw = c_dim + self.nv * 128 + 2 * self.nv;
        self.conv_bytes = 3 * c_dim * 2;
        self.state_bytes = self.nv * 128 * 128 * 4;
        self.out_bytes = self.rows * self.nv * 128 * 2;

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const p_h = try a.alloc(u16, self.rows * pw);
        for (p_h) |*x| x.* = toBf((rng.float(f32) - 0.5) * 1.5);
        if (fill == .nonfinite and p_h.len >= 3) {
            p_h[0] = 0x7fc0;
            p_h[1] = 0x7f80;
            p_h[2] = 0xff80;
        }
        const conv_h = try a.alloc(u16, 3 * c_dim);
        for (conv_h) |*x| x.* = toBf((rng.float(f32) - 0.5) * 1.5);
        self.conv_init = std.mem.sliceAsBytes(conv_h);
        const cw_h = try a.alloc(u16, c_dim * 4);
        for (cw_h) |*x| x.* = toBf((rng.float(f32) - 0.5) * 0.5);
        const a_h = try a.alloc(f32, self.nv);
        const dt_h = try a.alloc(f32, self.nv);
        for (0..self.nv) |i| {
            a_h[i] = -1.5 + rng.float(f32);
            dt_h[i] = -0.5 + rng.float(f32);
        }
        const nw_h = try a.alloc(u16, 128);
        for (nw_h) |*x| x.* = toBf(0.5 + rng.float(f32));
        const st_h = try a.alloc(f32, self.nv * 128 * 128);
        for (st_h) |*x| x.* = (rng.float(f32) - 0.5) * 0.25;

        self.p = try self.rig.input(std.mem.sliceAsBytes(p_h));
        self.cw = try self.rig.input(std.mem.sliceAsBytes(cw_h));
        self.a_log = try self.rig.input(std.mem.sliceAsBytes(a_h));
        self.dt_bias = try self.rig.input(std.mem.sliceAsBytes(dt_h));
        self.norm_w = try self.rig.input(std.mem.sliceAsBytes(nw_h));
        self.state_in = try self.rig.input(std.mem.sliceAsBytes(st_h));
        self.conv_ref = try self.rig.scratch(self.conv_bytes);
        self.conv_got = try self.rig.scratch(self.conv_bytes);
        try self.rig.put(self.conv_ref, std.mem.sliceAsBytes(conv_h));
        try self.rig.put(self.conv_got, std.mem.sliceAsBytes(conv_h));
        self.gq = try self.rig.scratch(self.rows * self.nk * 128 * 4);
        self.gk = try self.rig.scratch(self.rows * self.nk * 128 * 4);
        self.gv = try self.rig.scratch(self.rows * self.nv * 128 * 4);
        self.ggb = try self.rig.scratch(self.rows * self.nv * 2 * 4);
        self.ys = try self.rig.scratch(self.rows * self.nv * 128 * 4);
        self.state_ref = try self.rig.scratch(self.state_bytes);
        self.out_ref = try self.rig.scratch(self.out_bytes);
        self.state_got = try self.rig.output(self.state_bytes);
        self.out_got = try self.rig.output(self.out_bytes);
        return true;
    }

    pub fn run(self: *GdnExact) !void {
        try self.rig.put(self.conv_ref, self.conv_init);
        try self.rig.put(self.conv_got, self.conv_init);
        const nk_i: i32 = @intCast(self.nk);
        const nv_i: i32 = @intCast(self.nv);
        const r_i: i32 = @intCast(self.rows);
        const c_dim: i32 = @intCast(2 * self.nk * 128 + self.nv * 128);
        const pw: i64 = @intCast(2 * self.nk * 128 + 2 * self.nv * 128 + 2 * self.nv);
        try self.rig.launch(self.k_front, .{ @intCast(self.rows), @intCast(self.nk + self.nv), 1 }, .{
            self.p, self.conv_ref, self.cw, self.a_log, self.dt_bias, self.gq, self.gk, self.gv, self.ggb, nk_i, nv_i,
        });
        try self.rig.launch(self.k_rows, .{ 16, @intCast(self.nv), 1 }, .{
            self.gq, self.gk, self.gv, self.ggb, self.state_in, self.state_ref, r_i, self.ys, nk_i, nv_i,
        });
        try self.rig.launch(self.k_norm, .{ @intCast(self.rows), @intCast(self.nv), 1 }, .{
            self.ys, self.p, self.norm_w, eps, self.out_ref, nk_i, nv_i,
        });
        try self.rig.launch(self.k_shift, .{ @intCast((@as(usize, @intCast(c_dim)) + 255) / 256), 1, 1 }, .{
            self.conv_ref, self.p, pw, r_i, @as(i32, 3), c_dim,
        });
        const inplace: i32 = if (self.variant == .control_inplace) 0 else 1;
        if (self.variant == .step_1) {
            try self.rig.launch(self.k_step1, .{ @intCast(self.nk), 1, 1 }, .{
                self.p, self.conv_got, self.cw, self.a_log, self.dt_bias, self.norm_w, self.state_in, self.state_got, self.out_got, eps, inplace, nk_i, nv_i,
            });
        } else {
            try self.rig.launch(self.k_stepmr, .{ @intCast(self.nk), 1, 1 }, .{
                self.p, self.conv_got, self.cw, self.a_log, self.dt_bias, self.norm_w, self.state_in, self.state_got, self.out_got, eps, r_i, inplace, nk_i, nv_i,
            });
        }
    }

    pub fn count(self: *GdnExact) usize {
        return self.state_bytes / 4 + self.out_bytes / 2;
    }

    pub fn reference(_: *GdnExact, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *GdnExact, _: g.Gate) !?[]const u8 {
        const a = self.arena.allocator();
        const got_out = try self.rig.outputBytes();
        const ref_st = try a.dupe(u8, try self.rig.bytes(self.state_ref, self.state_bytes));
        const ref_out = try a.dupe(u8, try self.rig.bytes(self.out_ref, self.out_bytes));
        const ref_cv = try a.dupe(u8, try self.rig.bytes(self.conv_ref, self.conv_bytes));
        const got_cv = try a.dupe(u8, try self.rig.bytes(self.conv_got, self.conv_bytes));
        if (!std.mem.eql(u8, got_out[0..self.state_bytes], ref_st)) return "fused GDN state differs from stock";
        if (!std.mem.eql(u8, got_out[self.state_bytes..][0..self.out_bytes], ref_out)) return "fused GDN output differs from stock";
        if (!std.mem.eql(u8, got_cv, ref_cv)) return "fused GDN conv window differs from stock";
        return null;
    }
};
