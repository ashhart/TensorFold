//! CUDA contract cases for NemoChonk vision RMSNorm, fused add+RMSNorm, and 2D RoPE pack kernels.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows_mod = core.contract.rows;

const NormArgs = extern struct { rows: u32, D: u32, eps: f32 };
const RopeArgs = extern struct { N: u32, H: u32, gw: u32, half_mode: u32, theta: f32 };

pub const Op = enum { rmsnorm, add_rmsnorm, rope2d_pack };
pub const Fault = enum { none, omit_block, wrong_mode, drop_nan, fp16_sum };

pub const Desc = struct {
    op: Op,
    fault: Fault = .none,
};

pub const descs = [_]Desc{
    .{ .op = .rmsnorm },
    .{ .op = .rmsnorm, .fault = .omit_block },
    .{ .op = .rmsnorm, .fault = .drop_nan },
    .{ .op = .rmsnorm, .fault = .fp16_sum },
    .{ .op = .add_rmsnorm },
    .{ .op = .add_rmsnorm, .fault = .omit_block },
    .{ .op = .rope2d_pack },
    .{ .op = .rope2d_pack, .fault = .omit_block },
    .{ .op = .rope2d_pack, .fault = .wrong_mode },
};

const norm_why = "a bf16 output follows the sum of squares as ss^-1/2: a bf16 sum's error is a few output ulps";
const head_dim: usize = 128;

fn normDepth(sh: c.Shape) usize {
    return (sh.k + 255) / 256 + 12;
}

fn flatDepth(_: c.Shape) usize {
    return 1;
}

pub const Case = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    func: cuda.Function,
    desc: Desc,
    shape: c.Shape = undefined,
    eps: f32 = 1e-5,
    theta: f32 = 10000.0,
    x: []u16 = &.{},
    upd: []u16 = &.{},
    w: []u16 = &.{},
    p_a: u64 = 0,
    p_b: u64 = 0,
    p_c: u64 = 0,
    p_o0: u64 = 0,
    p_o1: u64 = 0,
    p_o2: u64 = 0,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, mod: cuda.Module, ctl: cuda.Module, desc: Desc) !Case {
        const sym: [:0]const u8 = switch (desc.fault) {
            .drop_nan => "tf_ctl_nc_vis_rmsnorm_drop_nan",
            .fp16_sum => "tf_ctl_nc_vis_rmsnorm_fp16_sum",
            else => switch (desc.op) {
                .rmsnorm => "nc_vis_rmsnorm",
                .add_rmsnorm => "nc_vis_add_rmsnorm",
                .rope2d_pack => "nc_vis_rope2d_pack",
            },
        };
        const m = if (desc.fault == .drop_nan or desc.fault == .fp16_sum) ctl else mod;
        return .{
            .rig = .{ .gpu = gpu, .s = s },
            .arena = .init(gpu.gpa),
            .func = try m.function(sym),
            .desc = desc,
        };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.desc.op) {
            .rmsnorm => switch (self.desc.fault) {
                .none => "nc_vision nc_vis_rmsnorm",
                .omit_block => "control nc_vision nc_vis_rmsnorm skips final row",
                .drop_nan => "control nc_vision nc_vis_rmsnorm drops nonfinite",
                .fp16_sum => "control nc_vision nc_vis_rmsnorm sums in fp16",
                .wrong_mode => unreachable,
            },
            .add_rmsnorm => switch (self.desc.fault) {
                .none => "nc_vision nc_vis_add_rmsnorm",
                .omit_block => "control nc_vision nc_vis_add_rmsnorm skips final row",
                else => unreachable,
            },
            .rope2d_pack => switch (self.desc.fault) {
                .none => "nc_vision nc_vis_rope2d_pack",
                .omit_block => "control nc_vision nc_vis_rope2d_pack omits final head",
                .wrong_mode => "control nc_vision nc_vis_rope2d_pack uses wrong half_mode",
                else => unreachable,
            },
        };
        return switch (self.desc.op) {
            .rmsnorm => .{
                .name = name,
                .accum = .f32,
                .depth = normDepth,
                .ops = 8,
                .out = .bf16,
                .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{}, .{ .size = 1024, .step = 8, .min = 8 } },
                .served = &.{
                    .{ .rows = 16, .n = 2048, .k = 2048 },
                    .{ .rows = 220, .n = 2048, .k = 2048 },
                    .{ .rows = 5724, .n = 2048, .k = 2048 },
                    .{ .rows = 12100, .n = 2048, .k = 2048 },
                    .{ .rows = 220, .n = 8192, .k = 8192 },
                },
                .sums = .{ .bf16 = 0, .why = norm_why },
            },
            .add_rmsnorm => .{
                .name = name,
                .accum = .f32,
                .depth = normDepth,
                .ops = 8,
                .mids = 1,
                .out = .bf16,
                .in_place = true,
                .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{}, .{ .size = 1024, .step = 8, .min = 8 } },
                .served = &.{
                    .{ .rows = 16, .n = 2048, .k = 2048 },
                    .{ .rows = 220, .n = 2048, .k = 2048 },
                    .{ .rows = 5724, .n = 2048, .k = 2048 },
                    .{ .rows = 12100, .n = 2048, .k = 2048 },
                    .{ .rows = 220, .n = 8192, .k = 8192 },
                },
                .sums = .{ .bf16 = 0, .why = norm_why },
            },
            .rope2d_pack => .{
                .name = name,
                .accum = .none,
                .depth = flatDepth,
                .ops = 16,
                .out = .bf16,
                .tiles = .{ .{ .size = 4, .step = 1, .min = 1 }, .{ .size = 4, .step = 1, .min = 1 }, .{} },
                .served = &.{
                    .{ .rows = 16, .n = 16, .k = 4 },
                    .{ .rows = 220, .n = 16, .k = 2 },
                    .{ .rows = 220, .n = 16, .k = 110 },
                    .{ .rows = 5724, .n = 16, .k = 54 },
                    .{ .rows = 12100, .n = 16, .k = 110 },
                    .{ .rows = 220, .n = 64, .k = 110 },
                },
            },
        };
    }

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        const ctl_gate: ?g.Gate = switch (self.desc.fault) {
            .none => null,
            .omit_block, .wrong_mode => .shapes,
            .drop_nan => .nonfinite,
            .fp16_sum => .sums,
        };
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = ctl_gate };
    }

    pub fn count(self: *Case) usize {
        return switch (self.desc.op) {
            .rmsnorm => self.shape.rows * self.shape.k,
            .add_rmsnorm => 2 * self.shape.rows * self.shape.k,
            .rope2d_pack => 3 * self.shape.n * self.shape.rows * head_dim,
        };
    }

    pub fn prepare(self: *Case, sh: c.Shape, fill: g.Fill, seed: u64) !bool {
        switch (self.desc.op) {
            .rmsnorm, .add_rmsnorm => if (sh.rows == 0 or sh.k == 0 or (sh.k % 4) != 0 or sh.k > 8192) return false,
            .rope2d_pack => if (sh.rows == 0 or sh.n == 0 or sh.k == 0) return false,
        }
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        self.shape = sh;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        switch (self.desc.op) {
            .rmsnorm, .add_rmsnorm => {
                const d = sh.k;
                self.x = try a.alloc(u16, sh.rows * d);
                self.w = try a.alloc(u16, d);
                for (self.x, 0..) |*v, i| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * (if (i % 64 == 7) @as(f32, 16.0) else 1.0));
                for (self.w) |*v| v.* = c.toBf16(0.5 + rng.float(f32));
                if (self.desc.op == .add_rmsnorm) {
                    self.upd = try a.alloc(u16, sh.rows * d);
                    for (self.upd) |*v| v.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
                } else self.upd = &.{};
                if (fill == .stress) {
                    for (0..sh.rows) |r| {
                        for (0..d) |j| self.x[r * d + j] = c.toBf16(if (j == 0) 256.0 else 2.0);
                    }
                    if (self.upd.len > 0) @memset(self.upd, 0);
                    @memset(self.w, c.toBf16(1.0));
                } else if (fill == .nonfinite) {
                    self.x[0 * d + d / 3] = c.toBf16(std.math.nan(f32));
                    if (sh.rows > 1) self.x[1 * d + d / 2] = c.toBf16(std.math.inf(f32));
                    if (sh.rows > 2) self.x[2 * d + d - 1] = c.toBf16(-std.math.inf(f32));
                    if (sh.rows > 3 and self.upd.len > 0) {
                        self.x[3 * d + 0] = c.toBf16(std.math.inf(f32));
                        self.upd[3 * d + 0] = c.toBf16(-std.math.inf(f32));
                    }
                }
                self.p_a = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.p_b = if (self.upd.len > 0) try self.rig.input(std.mem.sliceAsBytes(self.upd)) else 0;
                self.p_c = try self.rig.input(std.mem.sliceAsBytes(self.w));
                self.p_o0 = try self.rig.output(sh.rows * d * 2);
                if (self.desc.op == .add_rmsnorm) self.p_o1 = try self.rig.output(sh.rows * d * 2);
            },
            .rope2d_pack => {
                const n = sh.rows;
                const h = sh.n;
                self.x = try a.alloc(u16, n * 3 * h * head_dim);
                for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 4.0 - 2.0);
                if (fill == .nonfinite) {
                    const hd = h * head_dim;
                    self.x[0] = c.toBf16(std.math.nan(f32));
                    self.x[hd + 2] = c.toBf16(std.math.inf(f32));
                    self.x[2 * hd + 4] = c.toBf16(-std.math.inf(f32));
                    if (n > 1) {
                        self.x[3 * hd + 0] = c.toBf16(std.math.inf(f32));
                        self.x[3 * hd + 1] = c.toBf16(-std.math.inf(f32));
                    }
                }
                self.p_a = try self.rig.input(std.mem.sliceAsBytes(self.x));
                const part_bytes = h * n * head_dim * 2;
                self.p_o0 = try self.rig.output(part_bytes);
                self.p_o1 = try self.rig.output(part_bytes);
                self.p_o2 = try self.rig.output(part_bytes);
            },
        }
        return true;
    }

    pub fn run(self: *Case) !void {
        const omit = (self.desc.fault == .omit_block);
        var args = cuda.Args{};
        switch (self.desc.op) {
            .rmsnorm => {
                const rows_u: u32 = @intCast(self.shape.rows);
                const d_u: u32 = @intCast(self.shape.k);
                const gx: u32 = if (omit and rows_u > 1) rows_u - 1 else rows_u;
                args.add(self.p_a);
                args.add(self.p_c);
                args.add(self.p_o0);
                args.add(NormArgs{ .rows = rows_u, .D = d_u, .eps = self.eps });
                try cuda.launch.launch(self.func, .{ .grid = .{ .x = gx }, .block = .{ .x = 256 } }, self.rig.s, &args);
            },
            .add_rmsnorm => {
                const rows_u: u32 = @intCast(self.shape.rows);
                const d_u: u32 = @intCast(self.shape.k);
                const nbytes = self.shape.rows * self.shape.k * 2;
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.p_o0, .len = nbytes }).copyFrom(0, self.p_a, nbytes, self.rig.s.handle);
                const gx: u32 = if (omit and rows_u > 1) rows_u - 1 else rows_u;
                args.add(self.p_o0);
                args.add(self.p_b);
                args.add(self.p_c);
                args.add(self.p_o1);
                args.add(NormArgs{ .rows = rows_u, .D = d_u, .eps = self.eps });
                try cuda.launch.launch(self.func, .{ .grid = .{ .x = gx }, .block = .{ .x = 256 } }, self.rig.s, &args);
            },
            .rope2d_pack => {
                const n_u: u32 = @intCast(self.shape.rows);
                const h_u: u32 = @intCast(self.shape.n);
                const gw_u: u32 = @intCast(self.shape.k);
                var gx: u32 = n_u;
                var gy: u32 = h_u;
                if (omit) {
                    if (gy > 1) gy -= 1 else gx -= 1;
                }
                const hm: u32 = if (self.desc.fault == .wrong_mode) 1 else 0;
                args.add(self.p_a);
                args.add(self.p_o0);
                args.add(self.p_o1);
                args.add(self.p_o2);
                args.add(RopeArgs{ .N = n_u, .H = h_u, .gw = gw_u, .half_mode = hm, .theta = self.theta });
                try cuda.launch.launch(self.func, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 64 } }, self.rig.s, &args);
            },
        }
        try self.rig.s.synchronize();
    }

    fn evalNorm(self: *Case, out: []f64, mag: ?[]f64, acc: c.Accum, order: g.Order) !void {
        const d = self.shape.k;
        const fused = (self.desc.op == .add_rmsnorm);
        const sq = try self.rig.gpu.gpa.alloc(f64, d);
        defer self.rig.gpu.gpa.free(sq);
        const xv = try self.rig.gpu.gpa.alloc(f64, d);
        defer self.rig.gpu.gpa.free(xv);
        const y_base: usize = if (fused) self.shape.rows * d else 0;
        for (0..self.shape.rows) |r| {
            for (0..d) |j| {
                const x0: f64 = c.fromBf16(self.x[r * d + j]);
                const v: f64 = if (fused) blk: {
                    const sum: f64 = x0 + @as(f64, c.fromBf16(self.upd[r * d + j]));
                    const rounded: f64 = c.fromBf16(c.toBf16(@floatCast(sum)));
                    out[r * d + j] = rounded;
                    if (mag) |m| m[r * d + j] = 0;
                    break :blk rounded;
                } else x0;
                xv[j] = v;
                sq[j] = v * v;
            }
            const tot = if (acc == .none) blk: {
                var s: f64 = 0;
                for (sq) |t| s += t;
                break :blk s;
            } else rows_mod.sumIn(acc, order, sq);
            const inv = 1.0 / @sqrt(tot / @as(f64, @floatFromInt(d)) + self.eps);
            for (0..d) |j| {
                const y = xv[j] * inv * @as(f64, c.fromBf16(self.w[j]));
                out[y_base + r * d + j] = y;
                if (mag) |m| m[y_base + r * d + j] = @abs(y) * 0.5;
            }
        }
    }

    fn ropeFreqs(theta: f32) [64]f64 {
        var freqs: [64]f64 = undefined;
        for (0..64) |j| {
            const exp_v: f64 = if (j < 32)
                -@as(f64, @floatFromInt(4 * j)) / 128.0
            else
                -@as(f64, @floatFromInt(4 * (j - 32) + 2)) / 128.0;
            freqs[j] = std.math.pow(f64, theta, exp_v);
        }
        return freqs;
    }

    fn evalRope(self: *Case, want: []f64, mag: []f64) void {
        @memset(mag, 0);
        const n = self.shape.rows;
        const h = self.shape.n;
        const gw = self.shape.k;
        const hd = h * head_dim;
        const part = h * n * head_dim;
        const freqs = ropeFreqs(self.theta);
        for (0..n) |r| {
            const py: f64 = @floatFromInt(r / gw);
            const px: f64 = @floatFromInt(r % gw);
            for (0..64) |j| {
                const angle = (if (j < 32) py else px) * freqs[j];
                const sn = @sin(angle);
                const cs = @cos(angle);
                const c0 = 2 * j;
                const c1 = 2 * j + 1;
                for (0..h) |hi| {
                    const rb = r * 3 * hd + hi * head_dim;
                    const dst = (hi * n + r) * head_dim;
                    const q0: f64 = c.fromBf16(self.x[rb + c0]);
                    const q1: f64 = c.fromBf16(self.x[rb + c1]);
                    want[dst + c0] = q0 * cs - q1 * sn;
                    want[dst + c1] = q0 * sn + q1 * cs;
                    const k0: f64 = c.fromBf16(self.x[rb + hd + c0]);
                    const k1: f64 = c.fromBf16(self.x[rb + hd + c1]);
                    want[part + dst + c0] = k0 * cs - k1 * sn;
                    want[part + dst + c1] = k0 * sn + k1 * cs;
                    want[2 * part + dst + c0] = c.fromBf16(self.x[rb + 2 * hd + c0]);
                    want[2 * part + dst + c1] = c.fromBf16(self.x[rb + 2 * hd + c1]);
                }
            }
        }
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        switch (self.desc.op) {
            .rmsnorm, .add_rmsnorm => try self.evalNorm(want, mag, .none, .sequential),
            .rope2d_pack => self.evalRope(want, mag),
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        switch (self.desc.op) {
            .rmsnorm, .add_rmsnorm => try self.evalNorm(out, null, acc, order),
            .rope2d_pack => return error.NoSums,
        }
    }

    pub fn bounds(self: *Case, _: []const f64, _: []const f64, allow: []f64) !void {
        if (self.desc.op == .rope2d_pack) {
            // FP32 powf + sincosf angle error scales with (1 + |angle|) * 2^-21 * (|x0| + |x1|).
            const n = self.shape.rows;
            const h = self.shape.n;
            const gw = self.shape.k;
            const hd = h * head_dim;
            const part = h * n * head_dim;
            const freqs = ropeFreqs(self.theta);
            for (0..n) |r| {
                const py: f64 = @floatFromInt(r / gw);
                const px: f64 = @floatFromInt(r % gw);
                for (0..64) |j| {
                    const angle = (if (j < 32) py else px) * freqs[j];
                    const eps = (1.0 + @abs(angle)) * 0x1p-21;
                    const c0 = 2 * j;
                    const c1 = 2 * j + 1;
                    for (0..h) |hi| {
                        const rb = r * 3 * hd + hi * head_dim;
                        const dst = (hi * n + r) * head_dim;
                        const qm = @abs(@as(f64, c.fromBf16(self.x[rb + c0]))) + @abs(@as(f64, c.fromBf16(self.x[rb + c1])));
                        const km = @abs(@as(f64, c.fromBf16(self.x[rb + hd + c0]))) + @abs(@as(f64, c.fromBf16(self.x[rb + hd + c1])));
                        if (std.math.isFinite(qm)) {
                            allow[dst + c0] += eps * qm;
                            allow[dst + c1] += eps * qm;
                        }
                        if (std.math.isFinite(km)) {
                            allow[part + dst + c0] += eps * km;
                            allow[part + dst + c1] += eps * km;
                        }
                    }
                }
            }
        }
    }
};
