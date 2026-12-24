//! 0-ULP replacement and negative-control contracts for the 5 EXL3 prologue/epilogue kernels.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const exl3 = hip.launches.exl3;
const hc = hip.launches.exl3_hc;
const pre = hc.hc_pre;

pub const Kind = enum {
    gnorm_rot,
    attn_gate_rot,
    rms_rot_group,
    moe_combine_hc,
    hc_embed_sq,
};

pub const Reg = struct { kind: Kind, control: bool = false };

/// Portable 0-ULP replacement registrations for all 5 EXL3 prologues plus planted gate-3 negative controls.
pub const registrations = [_]Reg{
    .{ .kind = .gnorm_rot },
    .{ .kind = .gnorm_rot, .control = true },
    .{ .kind = .attn_gate_rot },
    .{ .kind = .attn_gate_rot, .control = true },
    .{ .kind = .rms_rot_group },
    .{ .kind = .rms_rot_group, .control = true },
    .{ .kind = .moe_combine_hc },
    .{ .kind = .moe_combine_hc, .control = true },
    .{ .kind = .hc_embed_sq },
    .{ .kind = .hc_embed_sq, .control = true },
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const rot_shapes = [_]c.Shape{ sh(5, 256, 128), sh(1, 256, 128), sh(17, 512, 128) };
const rms_shapes = [_]c.Shape{ sh(5, 256, 256), sh(1, 512, 512), sh(9, 2048, 2048) };
const hc_shapes = [_]c.Shape{ sh(5, 128, 256), sh(1, 128, 256), sh(9, 128, 256) };
const hc_streams: usize = 4;
const hc_top_k: usize = 4;
const embed_vocab: usize = 64;
const eps: f32 = 1e-6;
const had_scale: f64 = 1.0 / @sqrt(@as(f64, 128.0));

fn depth(s: c.Shape) usize {
    return s.n + s.k + 16;
}

fn name(r: Reg) []const u8 {
    if (r.control) return switch (r.kind) {
        .gnorm_rot => "control: tf_exl3_gnorm_rot_in reads y one row late",
        .attn_gate_rot => "control: tf_exl3_attn_gate_rot_in reads att one row late",
        .rms_rot_group => "control: tf_exl3_rms_rot_in_group reads x one row late",
        .moe_combine_hc => "control: tf_exl3_moe_combine_hc reads y one row late",
        .hc_embed_sq => "control: tf_exl3_hc_embed_sq reads ids one row late",
    };
    return switch (r.kind) {
        .gnorm_rot => "hip exl3_hc tf_exl3_gnorm_rot_in (replaces tf_gnorm_out + exl3.rotIn)",
        .attn_gate_rot => "hip exl3_hc tf_exl3_attn_gate_rot_in (replaces tf_attn_gate + exl3.rotIn)",
        .rms_rot_group => "hip exl3_hc tf_exl3_rms_rot_in_group (replaces tf_add + tf_rms + exl3.rotIn)",
        .moe_combine_hc => "hip exl3_hc tf_exl3_moe_combine_hc (replaces tf_moe_combine_gate + fn_hc_norm)",
        .hc_embed_sq => "hip exl3_hc tf_exl3_hc_embed_sq (replaces tf_embed_bf16 + fn_hc_norm)",
    };
}

pub fn spec(r: Reg) c.Spec {
    const blk: c.Tile = .{ .size = 128, .step = 128, .min = 128 };
    const row_tiles: [3]c.Tile = .{ .{ .size = 16 }, blk, .{} };
    const hc_tiles: [3]c.Tile = .{ .{ .size = 16 }, blk, blk };
    return switch (r.kind) {
        .gnorm_rot => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f16, .tiles = row_tiles, .served = &rot_shapes, .replaces = "tf_gnorm_out + exl3.rotIn" },
        .attn_gate_rot => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f16, .tiles = row_tiles, .served = &rot_shapes, .replaces = "tf_attn_gate + exl3.rotIn" },
        .rms_rot_group => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f16, .tiles = row_tiles, .served = &rms_shapes, .replaces = "tf_add + tf_rms + exl3.rotIn" },
        .moe_combine_hc => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f16, .tiles = hc_tiles, .served = &hc_shapes, .replaces = "tf_moe_combine_gate + fn_hc_norm + hc_down_k32" },
        .hc_embed_sq => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f16, .tiles = hc_tiles, .served = &hc_shapes, .replaces = "tf_embed_bf16 + fn_hc_norm + hc_down_k32" },
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    reg: Reg,
    shape: c.Shape = undefined,
    f_a: []f32 = &.{},
    f_b: []f32 = &.{},
    f_c: []f32 = &.{},
    u_a: []u16 = &.{},
    u_b: []u16 = &.{},
    u_c: []u16 = &.{},
    u_w: []u16 = &.{},
    ids: []i32 = &.{},
    da: u64 = 0,
    db: u64 = 0,
    dc: u64 = 0,
    dua: u64 = 0,
    dub: u64 = 0,
    duc: u64 = 0,
    duw: u64 = 0,
    dids: u64 = 0,
    dwork: u64 = 0,
    dpart: u64 = 0,
    out: u64 = 0,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, reg: Reg) Case {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .reg = reg };
    }

    pub fn deinit(self: *Case) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Case) void {
        const a = self.rig.a;
        inline for (.{ "f_a", "f_b", "f_c", "u_a", "u_b", "u_c", "u_w", "ids" }) |field| {
            a.free(@field(self, field));
            @field(self, field) = &.{};
        }
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.reg), .ctx = self, .vt = &vt, .control = if (self.reg.control) .shapes else null };
    }

    const vt = g.hooks(Case);

    fn fits(self: *const Case, s: c.Shape) bool {
        if (s.rows == 0 or s.n == 0 or s.n % 128 != 0) return false;
        return switch (self.reg.kind) {
            .gnorm_rot, .attn_gate_rot => true,
            .rms_rot_group => s.n <= 8192,
            .moe_combine_hc => s.k > 0 and s.k % 128 == 0,
            .hc_embed_sq => s.k > 0 and s.k % 128 == 0 and s.rows + 1 <= embed_vocab,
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
            .gnorm_rot => {
                self.f_a = try a.alloc(f32, (shape.rows + extra) * shape.n);
                self.f_b = try a.alloc(f32, 128);
                self.u_a = try a.alloc(u16, shape.rows * shape.n);
                self.u_b = try a.alloc(u16, shape.n);
                for (self.f_a) |*v| v.* = (rng.float(f32) * 2 - 1) * 0.5;
                for (self.f_b) |*v| v.* = rng.float(f32) + 0.5;
                for (self.u_a) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.5);
                for (self.u_b) |*v| v.* = @bitCast(@as(f16, if (rng.boolean()) 1.0 else -1.0));
                poisonF32(self.f_a, shape.rows, shape.n, fill);
                self.da = try self.rig.input(std.mem.sliceAsBytes(self.f_a));
                self.db = try self.rig.input(std.mem.sliceAsBytes(self.f_b));
                self.dua = try self.rig.input(std.mem.sliceAsBytes(self.u_a));
                self.dub = try self.rig.input(std.mem.sliceAsBytes(self.u_b));
                self.out = try self.rig.output(self.count() * 2);
            },
            .attn_gate_rot => {
                self.f_a = try a.alloc(f32, (shape.rows + extra) * shape.n);
                self.u_a = try a.alloc(u16, shape.rows * 2 * shape.n);
                self.u_b = try a.alloc(u16, shape.n);
                for (self.f_a) |*v| v.* = (rng.float(f32) * 2 - 1) * 0.5;
                for (self.u_a) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.5);
                for (self.u_b) |*v| v.* = @bitCast(@as(f16, if (rng.boolean()) 1.0 else -1.0));
                poisonF32(self.f_a, shape.rows, shape.n, fill);
                self.da = try self.rig.input(std.mem.sliceAsBytes(self.f_a));
                self.dua = try self.rig.input(std.mem.sliceAsBytes(self.u_a));
                self.dub = try self.rig.input(std.mem.sliceAsBytes(self.u_b));
                self.out = try self.rig.output(self.count() * 2);
            },
            .rms_rot_group => {
                self.u_a = try a.alloc(u16, (shape.rows + extra) * shape.n);
                self.u_c = try a.alloc(u16, shape.rows * shape.n);
                self.f_b = try a.alloc(f32, shape.n);
                self.u_b = try a.alloc(u16, shape.n);
                for (self.u_a) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.5);
                for (self.u_c) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
                for (self.f_b) |*v| v.* = rng.float(f32) + 0.5;
                for (self.u_b) |*v| v.* = @bitCast(@as(f16, if (rng.boolean()) 1.0 else -1.0));
                poisonBf16(self.u_a, shape.rows, shape.n, fill);
                self.dua = try self.rig.input(std.mem.sliceAsBytes(self.u_a));
                self.duc = try self.rig.input(std.mem.sliceAsBytes(self.u_c));
                self.db = try self.rig.input(std.mem.sliceAsBytes(self.f_b));
                self.dub = try self.rig.input(std.mem.sliceAsBytes(self.u_b));
                self.dwork = try self.rig.scratch(shape.rows * shape.n * 2);
                self.out = try self.rig.output(self.count() * 2);
            },
            .moe_combine_hc => {
                const d = shape.k;
                const sh_dim = hc_streams * d;
                const slots = hc_top_k + 1;
                const nb_h = @min(d, 1024) / 32;
                self.f_a = try a.alloc(f32, (shape.rows + extra) * hc_top_k * d);
                self.f_b = try a.alloc(f32, shape.rows * slots);
                self.f_c = try a.alloc(f32, shape.rows * d + sh_dim);
                self.u_a = try a.alloc(u16, shape.rows * sh_dim);
                self.u_b = try a.alloc(u16, shape.rows * hc_streams);
                self.u_w = try a.alloc(u16, shape.n * sh_dim);
                for (self.f_a) |*v| v.* = (rng.float(f32) * 2 - 1) * 0.25;
                for (self.f_b) |*v| v.* = rng.float(f32) * 0.5;
                for (self.f_c[0 .. shape.rows * d]) |*v| v.* = (rng.float(f32) * 2 - 1) * 0.25;
                for (self.f_c[shape.rows * d ..]) |*v| v.* = rng.float(f32) + 0.5;
                for (self.u_a) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
                for (self.u_b) |*v| v.* = c.toBf16(rng.float(f32) * 0.5 + 0.25);
                for (self.u_w) |*v| v.* = @bitCast(@as(f16, @floatCast((rng.float(f32) * 2 - 1) * 0.25)));
                poisonF32(self.f_a, shape.rows, hc_top_k * d, fill);
                self.da = try self.rig.input(std.mem.sliceAsBytes(self.f_a));
                self.db = try self.rig.input(std.mem.sliceAsBytes(self.f_b));
                self.dc = try self.rig.input(std.mem.sliceAsBytes(self.f_c[0 .. shape.rows * d]));
                self.duc = try self.rig.input(std.mem.sliceAsBytes(self.f_c[shape.rows * d ..]));
                self.dua = try self.rig.input(std.mem.sliceAsBytes(self.u_a));
                self.dub = try self.rig.input(std.mem.sliceAsBytes(self.u_b));
                self.duw = try self.rig.input(std.mem.sliceAsBytes(self.u_w));
                self.dwork = try self.rig.scratch(shape.rows * sh_dim * 2);
                self.dpart = try self.rig.scratch(shape.rows * hc_streams * nb_h * 4);
                self.out = try self.rig.output(self.count() * 2);
            },
            .hc_embed_sq => {
                const d = shape.k;
                const sh_dim = hc_streams * d;
                const nb_h = @min(d, 1024) / 32;
                self.u_a = try a.alloc(u16, embed_vocab * d);
                self.ids = try a.alloc(i32, (shape.rows + extra) * hc_streams);
                self.f_b = try a.alloc(f32, sh_dim);
                self.u_w = try a.alloc(u16, shape.n * sh_dim);
                for (self.u_a) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.25);
                for (0..shape.rows + extra) |r| for (0..hc_streams) |st| {
                    self.ids[r * hc_streams + st] = @intCast(r % embed_vocab);
                };
                for (self.f_b) |*v| v.* = rng.float(f32) + 0.5;
                for (self.u_w) |*v| v.* = @bitCast(@as(f16, @floatCast((rng.float(f32) * 2 - 1) * 0.25)));
                poisonBf16(self.u_a, shape.rows, d, fill);
                self.dua = try self.rig.input(std.mem.sliceAsBytes(self.u_a));
                self.dids = try self.rig.input(std.mem.sliceAsBytes(self.ids));
                self.db = try self.rig.input(std.mem.sliceAsBytes(self.f_b));
                self.duw = try self.rig.input(std.mem.sliceAsBytes(self.u_w));
                self.dwork = try self.rig.scratch(shape.rows * sh_dim * 2);
                self.dpart = try self.rig.scratch(shape.rows * hc_streams * nb_h * 4);
                self.out = try self.rig.output(self.count() * 2);
            },
        }
        return true;
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s.handle;
        const fault: usize = @intFromBool(self.reg.control);
        switch (self.reg.kind) {
            .gnorm_rot => try hc.gnormRotIn(self.l, .{
                .y = self.da + fault * self.shape.n * 4,
                .weight = self.db,
                .z = self.dua,
                .suh = self.dub,
                .xh = self.out,
                .kind = 2,
                .m = @intCast(self.shape.rows),
                .heads = @intCast(self.shape.n / 128),
                .eps = eps,
                .sigmoid_gate = 0,
                .m0 = 0,
            }, self.shape.rows, s),
            .attn_gate_rot => try hc.attnGateRotIn(self.l, .{
                .att = self.da + fault * self.shape.n * 4,
                .qg = self.dua,
                .suh = self.dub,
                .xh = self.out,
                .kind = 2,
                .m = @intCast(self.shape.rows),
                .heads = @intCast(self.shape.n / 128),
                .d = 128,
                .rows_major = 1,
                .m0 = 0,
            }, self.shape.rows, s),
            .rms_rot_group => {
                try self.rig.put(self.dwork, std.mem.sliceAsBytes(self.u_a[fault * self.shape.n ..][0 .. self.shape.rows * self.shape.n]));
                try hc.rmsRotInGroup(self.l, .{
                    .x = self.dwork,
                    .residual = self.duc,
                    .weight = self.db,
                    .suh = .{ self.dub, 0, 0, 0 },
                    .xh = .{ self.out, 0, 0, 0 },
                    .count = 1,
                    .kind = 2,
                    .m = @intCast(self.shape.rows),
                    .k = @intCast(self.shape.n),
                    .eps = eps,
                    .m0 = 0,
                }, self.shape.rows, s);
            },
            .moe_combine_hc => {
                const d = self.shape.k;
                const nb_h = @min(d, 1024) / 32;
                try self.rig.put(self.dwork, std.mem.sliceAsBytes(self.u_a));
                try hc.moeCombineHc(self.l, .{ .y = self.da + fault * hc_top_k * d * 4, .y_kind = 0, .wts = self.db, .shared = self.dc, .h = self.dwork, .inject = self.dub, .part_sq = self.dpart, .kind = 2, .m = @intCast(self.shape.rows), .top_k = @intCast(hc_top_k), .wts_stride = @intCast(hc_top_k + 1), .d = @intCast(d), .streams = @intCast(hc_streams), .m0 = 0, .shared_kind = 0 }, self.shape.rows, s);
                try runHcDown(self.l, self.dwork, self.dpart, self.duc, self.duw, self.out, self.shape, @intCast(nb_h), s);
            },
            .hc_embed_sq => {
                const d = self.shape.k;
                const nb_h = @min(d, 1024) / 32;
                try pre.embedSq(self.l, self.dua, self.dids + fault * hc_streams * 4, self.dwork, self.dpart, self.shape.rows, hc_streams, d, .{}, s);
                try runHcDown(self.l, self.dwork, self.dpart, self.db, self.duw, self.out, self.shape, @intCast(nb_h), s);
            },
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        const s = self.rig.s.handle;
        const len = self.count() * 2;
        const base = try self.rig.scratch(len);
        switch (self.reg.kind) {
            .gnorm_rot => {
                const dtmp = try self.rig.scratch(len);
                const heads = self.shape.n / 128;
                try self.l.tf_gnorm_out(@ptrFromInt(self.da), @ptrFromInt(self.db), @ptrFromInt(self.dua), @ptrFromInt(dtmp), 2, @intCast(self.shape.rows * heads), 128, eps, 0, s);
                try exl3.rotIn(self.l, dtmp, 2, self.dub, base, self.shape.rows, self.shape.n, s);
            },
            .attn_gate_rot => {
                const dtmp = try self.rig.scratch(len);
                try self.l.tf_attn_gate(@ptrFromInt(self.da), @ptrFromInt(self.dua), @ptrFromInt(dtmp), 2, @intCast(self.shape.rows), @intCast(self.shape.n / 128), 128, 1, s);
                try exl3.rotIn(self.l, dtmp, 2, self.dub, base, self.shape.rows, self.shape.n, s);
            },
            .rms_rot_group => {
                const dx = try self.rig.scratch(len);
                const dtmp = try self.rig.scratch(len);
                try self.rig.put(dx, std.mem.sliceAsBytes(self.u_a[0 .. self.shape.rows * self.shape.n]));
                try self.l.tf_add(@ptrFromInt(dx), @ptrFromInt(self.duc), @ptrFromInt(dx), 2, @intCast(self.shape.rows * self.shape.n), s);
                try self.l.tf_rms(@ptrFromInt(dx), @ptrFromInt(self.db), @ptrFromInt(dtmp), 2, @intCast(self.shape.rows), @intCast(self.shape.n), eps, s);
                try exl3.rotIn(self.l, dtmp, 2, self.dub, base, self.shape.rows, self.shape.n, s);
            },
            .moe_combine_hc => {
                const d = self.shape.k;
                const sh_dim = hc_streams * d;
                const slots = hc_top_k + 1;
                const y_sl = try self.rig.a.alloc(f32, self.shape.rows * slots * d);
                defer self.rig.a.free(y_sl);
                @memset(y_sl, 0);
                for (0..self.shape.rows) |r| for (0..hc_top_k) |ki| {
                    @memcpy(y_sl[(r * slots + ki) * d ..][0..d], self.f_a[(r * hc_top_k + ki) * d ..][0..d]);
                };
                const dy_sl = try self.rig.scratch(y_sl.len * 4);
                try self.rig.put(dy_sl, std.mem.sliceAsBytes(y_sl));
                const dbr = try self.rig.scratch(self.shape.rows * d * 2);
                const dh = try self.rig.scratch(self.shape.rows * sh_dim * 2);
                const dxn = try self.rig.scratch(self.shape.rows * sh_dim * 2);
                try self.rig.put(dh, std.mem.sliceAsBytes(self.u_a));
                try self.l.tf_moe_combine_gate(@ptrFromInt(dy_sl), @ptrFromInt(self.db), @ptrFromInt(self.dc), @ptrFromInt(dbr), 2, @intCast(self.shape.rows), @intCast(slots), @intCast(d), null, -1, s);
                try self.l.fn_hc_norm(@ptrFromInt(dh), @ptrFromInt(dbr), @ptrFromInt(self.dub), @ptrFromInt(dh), @ptrFromInt(dxn), @ptrFromInt(self.duc), 2, @intCast(self.shape.rows), @intCast(hc_streams), @intCast(d), eps, s);
                try runHcDown(self.l, dxn, 0, 0, self.duw, base, self.shape, 0, s);
            },
            .hc_embed_sq => {
                const d = self.shape.k;
                const sh_dim = hc_streams * d;
                const dh = try self.rig.scratch(self.shape.rows * sh_dim * 2);
                const dxn = try self.rig.scratch(self.shape.rows * sh_dim * 2);
                const ops: hip.ops.Ops = .{ .l = self.l, .bf16 = true, .stream = s, .arena = undefined };
                try hip.dense_text.embed(ops, self.dua, self.dids, .{ .ptr = dh, .kind = .bf16 }, self.shape.rows * hc_streams, d, embed_vocab);
                try self.l.fn_hc_norm(@ptrFromInt(dh), null, null, null, @ptrFromInt(dxn), @ptrFromInt(self.db), 2, @intCast(self.shape.rows), @intCast(hc_streams), @intCast(d), eps, s);
                try runHcDown(self.l, dxn, 0, 0, self.duw, base, self.shape, 0, s);
            },
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(base, len);
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        switch (self.reg.kind) {
            .gnorm_rot => gnormRotRef(self.f_a, self.f_b, self.u_a, self.u_b, self.shape, want, mag),
            .attn_gate_rot => attnGateRotRef(self.f_a, self.u_a, self.u_b, self.shape, want, mag),
            .rms_rot_group => rmsRotRef(self.u_a, self.u_c, self.f_b, self.u_b, self.shape, want, mag),
            .moe_combine_hc => try moeCombineDownRef(self.rig.a, self.f_a, self.f_b, self.f_c, self.u_a, self.u_b, self.u_w, self.shape, want, mag),
            .hc_embed_sq => try embedDownRef(self.rig.a, self.u_a, self.ids, self.f_b, self.u_w, self.shape, want, mag),
        }
    }
};

fn runHcDown(l: *const hip.Launcher, h: u64, part_sq: u64, scale: u64, w: u64, act: u64, s: c.Shape, nb_h: c_int, st: anytype) !void {
    try hc.hcDownGatesK32(l, 1, .{ .h = h, .part_sq = part_sq, .scale = scale, .rinv_out = 0, .w = w, .act = act, .inject = 0, .kind = 2, .m = @intCast(s.rows), .streams = @intCast(hc_streams), .hidden = @intCast(s.k), .low = @intCast(s.n), .nb_h = nb_h, .eps = eps, .m0 = 0, .m_count = @intCast(s.rows) }, st);
}

fn poisonF32(buf: []f32, rows: usize, stride: usize, fill: g.Fill) void {
    if (fill != .nonfinite or rows <= 2) return;
    buf[1 * stride + 3] = std.math.nan(f32);
    buf[2 * stride + 5] = std.math.inf(f32);
    buf[2 * stride + 9] = -std.math.inf(f32);
}

fn poisonBf16(buf: []u16, rows: usize, stride: usize, fill: g.Fill) void {
    if (fill != .nonfinite or rows <= 2) return;
    buf[1 * stride + 3] = 0x7fc0;
    buf[2 * stride + 5] = 0x7f80;
    buf[2 * stride + 9] = 0xff80;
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

fn rotRow(vals: []f64, suh: []const u16, want: []f64, mag: []f64) void {
    var b: usize = 0;
    while (b < vals.len) : (b += 128) {
        var abs: f64 = 0;
        for (0..128) |j| {
            vals[b + j] *= @as(f64, @as(f16, @bitCast(suh[b + j])));
            abs += @abs(vals[b + j]);
        }
        fwht128(vals[b .. b + 128]);
        for (0..128) |j| {
            want[b + j] = vals[b + j] * had_scale;
            mag[b + j] = abs * had_scale;
        }
    }
}

fn gnormRotRef(y: []const f32, w: []const f32, z: []const u16, suh: []const u16, s: c.Shape, want: []f64, mag: []f64) void {
    const heads = s.n / 128;
    var buf: [128]f64 = undefined;
    for (0..s.rows) |r| for (0..heads) |h| {
        const base = (r * heads + h) * 128;
        var sum: f64 = 0;
        for (0..128) |j| sum += @as(f64, y[base + j]) * @as(f64, y[base + j]);
        const inv = 1.0 / @sqrt(sum / 128.0 + @as(f64, eps));
        for (0..128) |j| {
            const zv = c.fromBf16(z[base + j]);
            const gate = zv / (1.0 + @exp(-zv));
            buf[j] = (@as(f64, y[base + j]) * inv * @as(f64, w[j])) * gate;
        }
        rotRow(&buf, suh[h * 128 ..][0..128], want[base..][0..128], mag[base..][0..128]);
    };
}

fn attnGateRotRef(att: []const f32, qg: []const u16, suh: []const u16, s: c.Shape, want: []f64, mag: []f64) void {
    const heads = s.n / 128;
    var buf: [128]f64 = undefined;
    for (0..s.rows) |r| for (0..heads) |h| {
        const base = (r * heads + h) * 128;
        const qg_base = (r * heads + h) * 256 + 128;
        for (0..128) |j| {
            const gv = c.fromBf16(qg[qg_base + j]);
            buf[j] = @as(f64, att[base + j]) / (1.0 + @exp(-gv));
        }
        rotRow(&buf, suh[h * 128 ..][0..128], want[base..][0..128], mag[base..][0..128]);
    };
}

fn rmsRotRef(x: []const u16, res: []const u16, w: []const f32, suh: []const u16, s: c.Shape, want: []f64, mag: []f64) void {
    var buf: [128]f64 = undefined;
    for (0..s.rows) |r| {
        const base = r * s.n;
        var sum: f64 = 0;
        for (0..s.n) |j| {
            const v = c.fromBf16(x[base + j]) + c.fromBf16(res[base + j]);
            sum += v * v;
        }
        const inv = 1.0 / @sqrt(sum / @as(f64, @floatFromInt(s.n)) + @as(f64, eps));
        var b: usize = 0;
        while (b < s.n) : (b += 128) {
            for (0..128) |j| {
                const v = c.fromBf16(x[base + b + j]) + c.fromBf16(res[base + b + j]);
                buf[j] = (v * inv) * @as(f64, w[b + j]);
            }
            rotRow(&buf, suh[b..][0..128], want[base + b ..][0..128], mag[base + b ..][0..128]);
        }
    }
}

fn hcNormDownRef(normed: []const f64, w_f16: []const u16, s: c.Shape, want: []f64, mag: []f64) void {
    const sh_dim = hc_streams * s.k;
    const inv_s: f64 = 1.0 / @as(f64, hc_streams);
    for (0..s.rows) |r| for (0..s.n) |j| {
        var sum: f64 = 0;
        var abs: f64 = 0;
        for (0..sh_dim) |q| {
            const p = normed[r * sh_dim + q] * @as(f64, @as(f16, @bitCast(w_f16[j * sh_dim + q])));
            sum += p;
            abs += @abs(p);
        }
        const v = sum * inv_s;
        want[r * s.n + j] = v / (1.0 + @exp(-v));
        mag[r * s.n + j] = abs * inv_s;
    };
}

fn moeCombineDownRef(a: std.mem.Allocator, y: []const f32, wts: []const f32, sh_sc: []const f32, h: []const u16, inj: []const u16, w_dn: []const u16, s: c.Shape, want: []f64, mag: []f64) !void {
    const d = s.k;
    const sh_dim = hc_streams * d;
    const slots = hc_top_k + 1;
    const shared = sh_sc[0 .. s.rows * d];
    const scale = sh_sc[s.rows * d ..];
    const normed = try a.alloc(f64, s.rows * sh_dim);
    defer a.free(normed);
    for (0..s.rows) |r| for (0..hc_streams) |st| {
        const g_v = c.fromBf16(inj[r * hc_streams + st]);
        var sum: f64 = 0;
        for (0..d) |j| {
            var acc: f64 = 0;
            for (0..hc_top_k) |ki| acc += @as(f64, y[(r * hc_top_k + ki) * d + j]) * @as(f64, wts[r * slots + ki]);
            acc += @as(f64, shared[r * d + j]) * @as(f64, wts[r * slots + hc_top_k]);
            const v = c.fromBf16(h[(r * hc_streams + st) * d + j]) + acc * g_v;
            normed[(r * hc_streams + st) * d + j] = v;
            sum += v * v;
        }
        const inv = 1.0 / @sqrt(sum / @as(f64, @floatFromInt(d)) + @as(f64, eps));
        for (0..d) |j| normed[(r * hc_streams + st) * d + j] = (normed[(r * hc_streams + st) * d + j] * inv) * @as(f64, scale[st * d + j]);
    };
    hcNormDownRef(normed, w_dn, s, want, mag);
}

fn embedDownRef(a: std.mem.Allocator, table: []const u16, ids: []const i32, scale: []const f32, w_dn: []const u16, s: c.Shape, want: []f64, mag: []f64) !void {
    const d = s.k;
    const sh_dim = hc_streams * d;
    const normed = try a.alloc(f64, s.rows * sh_dim);
    defer a.free(normed);
    for (0..s.rows) |r| {
        const id: usize = @intCast(ids[r * hc_streams]);
        var sum: f64 = 0;
        for (0..d) |j| {
            const v = c.fromBf16(table[id * d + j]);
            sum += v * v;
        }
        const inv = 1.0 / @sqrt(sum / @as(f64, @floatFromInt(d)) + @as(f64, eps));
        for (0..hc_streams) |st| for (0..d) |j| {
            normed[(r * hc_streams + st) * d + j] = (c.fromBf16(table[id * d + j]) * inv) * @as(f64, scale[st * d + j]);
        };
    }
    hcNormDownRef(normed, w_dn, s, want, mag);
}

test "exl3_prologues contract reference: float64 refs and shifted-row negative controls diverge" {
    const a = std.testing.allocator;
    const s: c.Shape = .{ .rows = 2, .n = 128, .k = 128 };
    var prng = std.Random.DefaultPrng.init(0x7898);
    const rng = prng.random();
    const y = try a.alloc(f32, 3 * s.n);
    defer a.free(y);
    const w = try a.alloc(f32, 128);
    defer a.free(w);
    const z = try a.alloc(u16, s.rows * s.n);
    defer a.free(z);
    const suh = try a.alloc(u16, s.n);
    defer a.free(suh);
    for (y) |*v| v.* = (rng.float(f32) * 2 - 1) * 0.5;
    for (w) |*v| v.* = rng.float(f32) + 0.5;
    for (z) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.5);
    for (suh) |*v| v.* = @bitCast(@as(f16, 1.0));
    const w0 = try a.alloc(f64, s.rows * s.n);
    defer a.free(w0);
    const w1 = try a.alloc(f64, s.rows * s.n);
    defer a.free(w1);
    const mag = try a.alloc(f64, s.rows * s.n);
    defer a.free(mag);
    gnormRotRef(y[0 .. s.rows * s.n], w, z, suh, s, w0, mag);
    gnormRotRef(y[s.n .. (s.rows + 1) * s.n], w, z, suh, s, w1, mag);
    var diff: f64 = 0;
    for (w0, w1) |u, v| diff = @max(diff, @abs(u - v));
    try std.testing.expect(diff > 1e-3);
    for (registrations) |reg| try std.testing.expect(spec(reg).served.len > 0);
}
