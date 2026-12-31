//! Numerical, replacement and negative-control contracts for opt-in gfx12 DFlash2 4-bit MLX WMMA operators.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const kit = @import("contract_kit.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const draft = hip.launches.draft;
const affine_l = hip.launches.affine;
const aw12 = hip.launches.affine_wmma12;

const conv_group = 16;
const block = 8;
const rms_max_d = 2048;
const eps: f32 = 1e-6;

pub const Kind = enum {
    affine_wmma12,
    affine_wmma12_pair,
    affine_wmma12_dynconv,
    affine_wmma12_rms_dynconv,
    affine_wmma12_n1_rms_dynconv,
};

pub const Reg = struct { kind: Kind, control: bool = false };

/// Opt-in gfx12 WMMA DFlash2 drafter replacements and planted gate-3 controls (TF_HIP_DRAFT_WMMA=1).
pub const gfx12_registrations = [_]Reg{
    .{ .kind = .affine_wmma12 },                .{ .kind = .affine_wmma12, .control = true },
    .{ .kind = .affine_wmma12_pair },           .{ .kind = .affine_wmma12_pair, .control = true },
    .{ .kind = .affine_wmma12_dynconv },        .{ .kind = .affine_wmma12_dynconv, .control = true },
    .{ .kind = .affine_wmma12_rms_dynconv },    .{ .kind = .affine_wmma12_rms_dynconv, .control = true },
    .{ .kind = .affine_wmma12_n1_rms_dynconv }, .{ .kind = .affine_wmma12_n1_rms_dynconv, .control = true },
};

fn none(_: c.Shape) usize {
    return 0;
}

fn affineDepth(s: c.Shape) usize {
    return @min(s.k, 128) + 2 * (s.k / 32) + 8;
}

const exact_rule = "every output matches the replaced baseline bytes; NaN wherever the baseline gives NaN";
const tile_shapes = [_]c.Shape{ .{ .rows = 8, .n = 256, .k = 1024 }, .{ .rows = 24, .n = 512, .k = 1024 } };
const pair_shapes = [_]c.Shape{ .{ .rows = 8, .n = 256, .k = 1024 }, .{ .rows = 24, .n = 256, .k = 1024 } };
const dyn_shapes = [_]c.Shape{ .{ .rows = 8, .n = 256, .k = 1024 }, .{ .rows = 16, .n = 256, .k = 1024 } };

fn label(r: Reg) []const u8 {
    if (r.control) return switch (r.kind) {
        .affine_wmma12 => "control: tf_affine_wmma12 reads input x shifted by one row",
        .affine_wmma12_pair => "control: tf_affine_wmma12_pair swaps gate and up projections",
        .affine_wmma12_dynconv => "control: tf_affine_wmma12_m1_dynconv uses branch-1 base for branch-0",
        .affine_wmma12_rms_dynconv => "control: tf_affine_wmma12_m1_rms_dynconv drops the residual",
        .affine_wmma12_n1_rms_dynconv => "control: tf_affine_wmma12_m1_n1_rms_dynconv drops the residual",
    };
    return switch (r.kind) {
        .affine_wmma12 => "hip tf_affine_wmma12 (opt-in gfx12 4-bit MLX tile + packed_w12)",
        .affine_wmma12_pair => "hip tf_affine_wmma12_pair (replaces group affine_wmma12 + tf_silu_mul)",
        .affine_wmma12_dynconv => "hip tf_affine_wmma12_m1_dynconv (replaces conv proj + tf_draft_dyn_conv)",
        .affine_wmma12_rms_dynconv => "hip tf_affine_wmma12_m1_rms_dynconv (cooperative fused conv+rms+dynconv)",
        .affine_wmma12_n1_rms_dynconv => "hip tf_affine_wmma12_m1_n1_rms_dynconv (cooperative fused n1+rms+dynconv)",
    };
}

pub fn spec(r: Reg) c.Spec {
    return switch (r.kind) {
        .affine_wmma12 => .{ .name = label(r), .accum = .f32, .depth = affineDepth, .out = .f32, .served = &tile_shapes, .tiles = .{ .{ .size = 16, .min = 1 }, .{ .size = 16, .step = 16, .min = 16 }, .{ .size = 1024, .step = 64, .min = 512 } } },
        .affine_wmma12_pair => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_silu_mul", .nan = .{ .stated = exact_rule }, .served = &pair_shapes },
        .affine_wmma12_dynconv => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_draft_dyn_conv", .nan = .{ .stated = exact_rule }, .served = &dyn_shapes },
        .affine_wmma12_rms_dynconv => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_draft_dyn_conv_rms", .nan = .{ .stated = exact_rule }, .served = &dyn_shapes },
        .affine_wmma12_n1_rms_dynconv => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_affine_wmma12_m1_rms_dynconv_g64", .nan = .{ .stated = exact_rule }, .served = &dyn_shapes },
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    reg: Reg,
    k: kit.Kind,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    f: ?contract.affine.Affine = null,
    arg: affine_l.Arg = undefined,
    arg2: affine_l.Arg = undefined,
    sides: affine_l.StreamSides = .{},
    in: [6]u64 = @splat(0),
    ref_out: u64 = 0,
    got_out: u64 = 0,
    out_bytes: usize = 0,
    scratch: u64 = 0,
    msg: [200]u8 = undefined,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, reg: Reg) Case {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .reg = reg, .k = kit.act(), .arena = .init(a) };
    }

    pub fn deinit(self: *Case) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Case) g.Kernel {
        const vt = switch (self.reg.kind) {
            .affine_wmma12 => &vt_affine,
            else => &vt_replace,
        };
        return .{ .spec = spec(self.reg), .ctx = self, .vt = vt, .control = if (self.reg.control) .shapes else null };
    }

    const vt_affine = blk: {
        var v = g.hooks(Case);
        v.check = null;
        v.replaced = null;
        break :blk v;
    };
    const vt_replace = blk: {
        var v = g.hooks(Case);
        v.simulate = null;
        break :blk v;
    };

    fn uploadKind(self: *Case, rng: std.Random, n: usize, lo: f64, hi: f64, fill: g.Fill) !u64 {
        const a = self.arena.allocator();
        const v, const b = try kit.values(a, rng, self.k, n, lo, hi);
        _ = v;
        if (fill == .nonfinite and n > 0) kit.put(self.k, b, n / 2, std.math.nan(f64));
        return self.rig.input(b);
    }

    fn uploadF32(self: *Case, rng: std.Random, n: usize, lo: f64, hi: f64) !u64 {
        const a = self.arena.allocator();
        const vals = try kit.floats(a, rng, n, lo, hi);
        return self.rig.input(try kit.f32Bytes(a, vals));
    }

    fn uploadMlx4(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !affine_l.Arg {
        const a = self.arena.allocator();
        const f = try contract.affine.Affine.init(a, shape, 4, 64);
        try f.fill(fill, seed);
        const words = try a.alloc(u32, shape.n * shape.k * 4 / 32);
        f.words(words);
        return .{ .x = 0, .words = try self.rig.input(std.mem.sliceAsBytes(words)), .scale = .{ .p = try self.rig.input(std.mem.sliceAsBytes(f.scales)), .kind = 1 }, .bias = .{ .p = try self.rig.input(std.mem.sliceAsBytes(f.biases)), .kind = 1 }, .out = 0, .m = @intCast(shape.rows), .n = @intCast(shape.n), .k = @intCast(shape.k), .bits = 4, .group = 64, .fp16 = 0 };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.f = null;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const a = self.arena.allocator();
        switch (self.reg.kind) {
            .affine_wmma12 => {
                if (shape.rows > aw12.most_rows or shape.k % 64 != 0 or shape.k < 512) return false;
                const f = try contract.affine.Affine.init(a, shape, 4, 64);
                try f.fill(fill, seed);
                self.f = f;
                const words = try a.alloc(u32, shape.n * shape.k * 4 / 32);
                f.words(words);
                const x_pad = try a.alloc(u16, (shape.rows + 1) * shape.k);
                @memcpy(x_pad[0 .. shape.rows * shape.k], f.x);
                @memcpy(x_pad[shape.rows * shape.k ..][0..shape.k], f.x[0..shape.k]);
                const x_dev = try self.rig.input(std.mem.sliceAsBytes(x_pad));
                self.out_bytes = f.outputs() * 4;
                self.got_out = try self.rig.output(self.out_bytes);
                self.arg = .{ .x = if (self.reg.control) x_dev + shape.k * 2 else x_dev, .words = try self.rig.input(std.mem.sliceAsBytes(words)), .scale = .{ .p = try self.rig.input(std.mem.sliceAsBytes(f.scales)), .kind = 1 }, .bias = .{ .p = try self.rig.input(std.mem.sliceAsBytes(f.biases)), .kind = 1 }, .out = self.got_out, .m = @intCast(shape.rows), .n = @intCast(shape.n), .k = @intCast(shape.k), .bits = 4, .group = 64, .fp16 = 0 };
            },
            .affine_wmma12_pair => {
                if (shape.rows > aw12.pair_rows or shape.k % 64 != 0 or shape.k < 512) return false;
                const x_dev = try self.uploadKind(rng, shape.rows * shape.k, -1, 1, fill);
                const g_arg = try self.uploadMlx4(shape, .random, seed ^ 1);
                const u_arg = try self.uploadMlx4(shape, .random, seed ^ 2);
                self.out_bytes = shape.rows * shape.n * 2;
                self.scratch = try self.rig.scratch(2 * self.out_bytes);
                self.ref_out = try self.rig.scratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
                self.arg = g_arg;
                self.arg.x = x_dev;
                self.arg2 = u_arg;
                self.arg2.x = x_dev;
                self.sides = .{ .count = 2, .out_half = 1, .words = .{ g_arg.words, u_arg.words, 0, 0 }, .scale = .{ g_arg.scale.p, u_arg.scale.p, 0, 0 }, .bias = .{ g_arg.bias.p, u_arg.bias.p, 0, 0 }, .out = .{ self.got_out, self.got_out, 0, 0 }, .n = .{ g_arg.n, u_arg.n, 0, 0 } };
            },
            .affine_wmma12_dynconv, .affine_wmma12_rms_dynconv, .affine_wmma12_n1_rms_dynconv => {
                if (shape.rows > 16 or shape.rows % block != 0 or shape.k % 64 != 0 or shape.k < 512 or shape.k > rms_max_d) return false;
                const dyn_n = 4 * (shape.k / conv_group);
                self.in[0] = try self.uploadKind(rng, shape.rows * shape.k, -1, 1, .random);
                self.in[1] = try self.uploadKind(rng, shape.rows * dyn_n, -0.5, 0.5, .random);
                self.in[2] = try self.uploadF32(rng, 4 * shape.k, -0.4, 0.4);
                self.in[3] = try self.uploadKind(rng, shape.rows * shape.k, -1, 1, .random);
                self.in[4] = try self.uploadF32(rng, shape.k, 0.5, 1.5);
                self.in[5] = try self.uploadF32(rng, 4 * shape.k, -0.4, 0.4);
                self.arg = try self.uploadMlx4(.{ .rows = shape.rows, .n = dyn_n, .k = shape.k }, .random, seed ^ 3);
                self.arg2 = try self.uploadMlx4(.{ .rows = shape.rows, .n = shape.k, .k = shape.k }, .random, seed ^ 4);
                self.out_bytes = shape.rows * shape.k * 2;
                self.scratch = try self.rig.scratch(6 * self.out_bytes + 4 * shape.rows * dyn_n * 2);
                self.ref_out = try self.rig.scratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
        }
        return true;
    }

    pub fn run(self: *Case) !void {
        const s = self.shape;
        const st = self.rig.s.handle;
        const fs = &(self.l.affine.wmma12 orelse return error.Invalid);
        switch (self.reg.kind) {
            .affine_wmma12 => {
                try fs.go(self.l.r, self.arg, .{}, st);
            },
            .affine_wmma12_pair => {
                var ga = self.arg;
                ga.out16 = self.scratch;
                var ua = self.arg2;
                ua.out16 = self.scratch + self.out_bytes;
                try fs.go(self.l.r, ga, .{}, st);
                try fs.go(self.l.r, ua, .{}, st);
                try self.l.tf_silu_mul(@ptrFromInt(ga.out16), @ptrFromInt(ua.out16), @ptrFromInt(self.ref_out), @backingInt(self.k), @intCast(s.rows * s.n), st);
                var sides = self.sides;
                if (self.reg.control) {
                    std.mem.swap(u64, &sides.words[0], &sides.words[1]);
                    std.mem.swap(u64, &sides.scale[0], &sides.scale[1]);
                    std.mem.swap(u64, &sides.bias[0], &sides.bias[1]);
                }
                try fs.goPair(self.l.r, self.arg, sides, st);
            },
            .affine_wmma12_dynconv => {
                const dyn_n = 4 * (s.k / conv_group);
                const dyn_b = s.rows * dyn_n * 2;
                var ca = self.arg;
                ca.x = self.in[0];
                ca.out16 = self.scratch;
                try fs.go(self.l.r, ca, .{}, st);
                try draft.dynConv(self.l, self.in[0], ca.out16, self.in[5], 0, self.ref_out, 2, s.rows, s.k, conv_group, 0, block, st);
                ca.out16 = self.scratch + dyn_b;
                const base = if (self.reg.control) self.in[5] + 2 * s.k * 4 else self.in[5];
                try fs.goDynConv(self.l.r, ca, base, self.got_out, conv_group, block, st);
            },
            .affine_wmma12_rms_dynconv => {
                const dyn_n = 4 * (s.k / conv_group);
                const dyn_b = s.rows * dyn_n * 2;
                const h_ref = self.scratch;
                const x_ref = h_ref + self.out_bytes;
                const x_got = x_ref + self.out_bytes;
                const dyn_ref = x_got + self.out_bytes;
                const dyn_got = dyn_ref + dyn_b;
                try draft.dynConvRms(self.l, self.in[0], self.in[1], self.in[2], self.in[3], self.in[4], h_ref, x_ref, s.rows, s.k, conv_group, block, eps, st);
                var ca = self.arg;
                ca.x = x_ref;
                ca.out16 = dyn_ref;
                try fs.goDynConv(self.l.r, ca, self.in[5], self.ref_out, conv_group, block, st);
                ca.x = x_got;
                ca.out16 = dyn_got;
                const prev: aw12.RmsDynConvPrev = .{ .x = self.in[0], .dyn = self.in[1], .base = self.in[2], .res = if (self.reg.control) 0 else self.in[3], .norm_w = self.in[4], .h_out = 0, .flags = fs.flags, .eps = eps };
                try fs.goRmsDynConv(self.l.r, ca, prev, self.in[5], self.got_out, conv_group, block, st);
            },
            .affine_wmma12_n1_rms_dynconv => {
                const dyn_n = 4 * (s.k / conv_group);
                const dyn_b = s.rows * dyn_n * 2;
                const p_ref = self.scratch;
                const p_got = p_ref + self.out_bytes;
                const h_ref = p_got + self.out_bytes;
                const x_ref = h_ref + self.out_bytes;
                const x_got = x_ref + self.out_bytes;
                const dyn_ref = x_got + self.out_bytes;
                const dyn_got = dyn_ref + dyn_b;
                var pa = self.arg2;
                pa.x = self.in[0];
                pa.out16 = p_ref;
                try fs.go(self.l.r, pa, .{}, st);
                try draft.dynConvRms(self.l, p_ref, self.in[1], self.in[2], self.in[3], self.in[4], h_ref, x_ref, s.rows, s.k, conv_group, block, eps, st);
                var ca = self.arg;
                ca.x = x_ref;
                ca.out16 = dyn_ref;
                try fs.goDynConv(self.l.r, ca, self.in[5], self.ref_out, conv_group, block, st);
                pa.out16 = p_got;
                ca.x = x_got;
                ca.out16 = dyn_got;
                const prev: aw12.RmsDynConvPrev = .{ .x = p_got, .dyn = self.in[1], .base = self.in[2], .res = if (self.reg.control) 0 else self.in[3], .norm_w = self.in[4], .h_out = 0, .flags = fs.flags, .eps = eps };
                try fs.goN1RmsDynConv(self.l.r, pa, ca, prev, self.in[5], self.got_out, conv_group, block, st);
            },
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return if (self.reg.kind == .affine_wmma12) self.f.?.outputs() else self.out_bytes / 2;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (self.reg.kind == .affine_wmma12) return self.f.?.reference(want, mag);
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (self.reg.kind == .affine_wmma12) return self.f.?.simulate(acc, order, out);
    }

    pub fn replaced(self: *Case) ![]const u8 {
        if (self.ref_out == 0) return error.Invalid;
        return self.rig.bytes(self.ref_out, self.out_bytes);
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const ref = try self.arena.allocator().dupe(u8, try self.rig.bytes(self.ref_out, self.out_bytes));
        const got = try self.rig.bytes(self.got_out, self.out_bytes);
        if (std.mem.eql(u8, ref, got)) return null;
        for (ref, got, 0..) |a, b, i| if (a != b) return try std.fmt.bufPrint(&self.msg, "byte {d} differs: got 0x{x:0>2}, baseline 0x{x:0>2}", .{ i, b, a });
        return null;
    }
};

test {
    _ = @import("contract_draft_wmma12_test.zig");
}
