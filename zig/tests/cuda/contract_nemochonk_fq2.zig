//! Contract gates 1-4 and planted controls for NemoChonk FITQ 2.0 (fq3 dense + fq2p5 MoE) CUDA kernels.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_nemochonk_fq2_ref.zig");
const ops = @import("contract_nemochonk_fq2_ops.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const Kind = enum { rot_out, relu2_rot, small, p64, dense_dispatch, moe_dec, moe_pre };
const Control = enum { none, drop_srow, drop_splits, moe_no_mask };

const Entry = struct {
    name: []const u8,
    kind: Kind,
    ctl: Control = .none,
};

const entries = [_]Entry{
    .{ .name = "cuda nemochonk nc_fq2_rot_out", .kind = .rot_out },
    .{ .name = "cuda nemochonk nc_fq2_rot_out_relu2_rot_in", .kind = .relu2_rot },
    .{ .name = "cuda nemochonk nc_fq2_k3_small (m4/m8/m16, split-K 1/2/4)", .kind = .small },
    .{ .name = "cuda nemochonk nc_fq2_k3_p64 (64-row exact split-K 1/2/4)", .kind = .p64 },
    .{ .name = "cuda nemochonk nc_fq2_k3_dense_dispatch (<=16/17..48/>48 seam)", .kind = .dense_dispatch },
    .{ .name = "cuda nemochonk nc_xp_fq2 pruned MoE decode (fq2p5)", .kind = .moe_dec },
    .{ .name = "cuda nemochonk nc_xp_fq2 pruned MoE prefill (fq2p5)", .kind = .moe_pre },
    .{ .name = "control: nemochonk nc_fq2_rot_out dropping srow", .kind = .rot_out, .ctl = .drop_srow },
    .{ .name = "control: nemochonk nc_fq2_k3_small launching 1 split when splits > 1", .kind = .small, .ctl = .drop_splits },
    .{ .name = "control: nemochonk nc_xp_fq2 pruned MoE decode ignoring active_i mask", .kind = .moe_dec, .ctl = .moe_no_mask },
    .{ .name = "control: nemochonk nc_xp_fq2 pruned MoE prefill ignoring active_i mask", .kind = .moe_pre, .ctl = .moe_no_mask },
};

const s_rot = [_]c.Shape{ .{ .rows = 4, .n = 768, .k = 768 }, .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 17, .n = 3072, .k = 12288 }, .{ .rows = 49, .n = 12288, .k = 3072 } };
const s_small = [_]c.Shape{ .{ .rows = 4, .n = 128, .k = 256 }, .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 4, .n = 768, .k = 3072 }, .{ .rows = 5, .n = 3072, .k = 768 }, .{ .rows = 16, .n = 768, .k = 768 }, .{ .rows = 1, .n = 12288, .k = 3072 } };
const s_p64 = [_]c.Shape{ .{ .rows = 49, .n = 768, .k = 768 }, .{ .rows = 1, .n = 128, .k = 12288 }, .{ .rows = 17, .n = 768, .k = 3072 }, .{ .rows = 64, .n = 3072, .k = 3072 }, .{ .rows = 65, .n = 768, .k = 768 }, .{ .rows = 49, .n = 12288, .k = 3072 } };
const s_dispatch = [_]c.Shape{ .{ .rows = 48, .n = 768, .k = 768 }, .{ .rows = 1, .n = 128, .k = 3072 }, .{ .rows = 16, .n = 768, .k = 768 }, .{ .rows = 17, .n = 768, .k = 768 }, .{ .rows = 49, .n = 768, .k = 768 }, .{ .rows = 49, .n = 3072, .k = 768 } };
const s_moe_dec = [_]c.Shape{ .{ .rows = 4, .n = 768, .k = 768 }, .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 5, .n = 768, .k = 768 }, .{ .rows = 9, .n = 768, .k = 768 }, .{ .rows = 16, .n = 768, .k = 768 } };
const s_moe_pre = [_]c.Shape{ .{ .rows = 17, .n = 768, .k = 768 }, .{ .rows = 33, .n = 768, .k = 768 }, .{ .rows = 49, .n = 768, .k = 768 }, .{ .rows = 64, .n = 768, .k = 768 }, .{ .rows = 65, .n = 768, .k = 768 } };

fn depthRot(_: c.Shape) usize {
    return 15;
}
fn depthSmall(s: c.Shape) usize {
    return s.k / ref.chooseSplits(s.n, s.k) + 16;
}
fn depthDense(s: c.Shape) usize {
    return s.k + 64;
}
fn depthMoe(s: c.Shape) usize {
    return s.k + ref.moe_max_pad;
}

fn specOf(e: Entry) c.Spec {
    const no: c.Tile = .{};
    const t256: c.Tile = .{ .size = 256, .step = 128, .min = 128 };
    const t512: c.Tile = .{ .size = 512, .step = 128, .min = 128 };
    const f16_only: c.Sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = "FP32 accumulation proven against FP16 overflow/drift on stress inputs" };
    const f16_bf16: c.Sums = .{ .f16 = 4, .bf16 = 4, .exact = false, .why = "FP32 accumulation proven against FP16 and BF16 drift on stress inputs" };
    return switch (e.kind) {
        .rot_out => .{ .name = e.name, .accum = .f32, .depth = depthRot, .ops = 6, .out = .bf16, .tiles = .{ .{ .size = 16, .min = 1 }, t512, no }, .served = &s_rot, .sums = f16_bf16 },
        .relu2_rot => .{ .name = e.name, .accum = .f32, .depth = depthRot, .ops = 24, .mids = 2, .out = .f16, .store = .bf16, .nan = .{ .stated = "nc_clamped_relu2 maps x <= 0 and NaN to 0; post-activation suh_w2 propagates NaN" }, .tiles = .{ .{ .size = 16, .min = 1 }, t512, no }, .served = &s_rot, .sums = f16_bf16 },
        .small => .{ .name = e.name, .accum = .f32, .depth = depthSmall, .ops = 4, .out = .f32, .tiles = .{ .{ .size = 16, .min = 1 }, t256, t256 }, .served = &s_small, .sums = f16_bf16 },
        .p64 => .{ .name = e.name, .accum = .f32, .depth = depthSmall, .ops = 4, .out = .f32, .tiles = .{ .{ .size = 64, .min = 1 }, t256, t256 }, .served = &s_p64, .sums = f16_bf16 },
        .dense_dispatch => .{ .name = e.name, .accum = .f32, .depth = depthDense, .ops = 12, .mids = 1, .out = .bf16, .tiles = .{ .{ .size = 48, .min = 1 }, no, no }, .served = &s_dispatch, .sums = f16_only },
        .moe_dec => .{ .name = e.name, .accum = .f32, .depth = depthMoe, .ops = 48, .mids = 2, .out = .f32, .store = .bf16, .nan = .{ .stated = "nc_clamped_relu2 maps x <= 0 and NaN to 0; router weights propagate NaN and infinities" }, .tiles = .{ .{ .size = 16, .min = 1 }, no, t256 }, .served = &s_moe_dec, .sums = f16_only },
        .moe_pre => .{ .name = e.name, .accum = .f32, .depth = depthMoe, .ops = 48, .mids = 2, .out = .f32, .store = .bf16, .nan = .{ .stated = "nc_clamped_relu2 maps x <= 0 and NaN to 0; router weights propagate NaN and infinities" }, .tiles = .{ .{ .size = 64, .min = 17 }, no, t256 }, .served = &s_moe_pre, .sums = f16_only },
    };
}

fn randSignF16(rng: std.Random, out: []f16) void {
    for (out) |*v| v.* = if (rng.boolean()) 1.0 else -1.0;
}

const Case = struct {
    rig: rig_.Rig,
    entry: Entry,
    fns: *const ops.Fns,
    shape: c.Shape = undefined,
    x_bf16: []u16 = &.{},
    x_f16: []f16 = &.{},
    x_f32: []f32 = &.{},
    srow: []f32 = &.{},
    suh: []f16 = &.{},
    svh: []f16 = &.{},
    streams: []u8 = &.{},
    moe_tids: []u32 = &.{},
    moe_tw: []f32 = &.{},
    moe_w1_raw: [ref.moe_e][]u8 = @splat(&.{}),
    moe_w2_raw: [ref.moe_e][]u8 = @splat(&.{}),
    moe_w1_svh: [ref.moe_e][]f32 = @splat(&.{}),
    moe_w2_suh: [ref.moe_e][]f16 = @splat(&.{}),
    moe_w2_svh: [ref.moe_e][]f32 = @splat(&.{}),
    moe_bf_mag: []f64 = &.{},
    d_in: [6]u64 = @splat(0),
    d_scr: [10]u64 = @splat(0),
    d_out: u64 = 0,
    splits: u32 = 1,

    fn deinit(self: *Case) void {
        self.drop();
        self.rig.deinit();
    }

    fn drop(self: *Case) void {
        const a = self.rig.gpu.gpa;
        a.free(self.x_bf16);
        a.free(self.x_f16);
        a.free(self.x_f32);
        a.free(self.srow);
        a.free(self.suh);
        a.free(self.svh);
        a.free(self.streams);
        a.free(self.moe_tids);
        a.free(self.moe_tw);
        a.free(self.moe_bf_mag);
        for (0..ref.moe_e) |i| {
            a.free(self.moe_w1_raw[i]);
            a.free(self.moe_w2_raw[i]);
            a.free(self.moe_w1_svh[i]);
            a.free(self.moe_w2_suh[i]);
            a.free(self.moe_w2_svh[i]);
            self.moe_w1_raw[i] = &.{};
            self.moe_w2_raw[i] = &.{};
            self.moe_w1_svh[i] = &.{};
            self.moe_w2_suh[i] = &.{};
            self.moe_w2_svh[i] = &.{};
        }
        self.x_bf16 = &.{};
        self.x_f16 = &.{};
        self.x_f32 = &.{};
        self.srow = &.{};
        self.suh = &.{};
        self.svh = &.{};
        self.streams = &.{};
        self.moe_tids = &.{};
        self.moe_tw = &.{};
        self.moe_bf_mag = &.{};
        self.rig.reset();
    }

    const vt = g.hooks(Case);

    fn kernel(self: *Case) g.Kernel {
        return .{
            .spec = specOf(self.entry),
            .ctx = self,
            .vt = &vt,
            .control = if (self.entry.ctl != .none) .shapes else null,
        };
    }

    pub fn count(self: *Case) usize {
        return switch (self.entry.kind) {
            .moe_dec, .moe_pre => self.shape.rows * self.shape.k,
            .rot_out, .relu2_rot, .dense_dispatch => self.shape.rows * self.shape.n,
            .small, .p64 => self.splits * self.shape.rows * self.shape.n,
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        switch (self.entry.kind) {
            .rot_out, .relu2_rot => if (shape.rows == 0 or shape.n == 0 or shape.n % 128 != 0) return false,
            .small => if (shape.rows == 0 or shape.rows > 16 or shape.n == 0 or shape.k == 0 or shape.n % 128 != 0 or shape.k % 128 != 0) return false,
            .p64, .dense_dispatch => if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.n % 128 != 0 or shape.k % 128 != 0) return false,
            .moe_dec => if (shape.rows == 0 or shape.rows > 16 or shape.k == 0 or shape.k % 128 != 0) return false,
            .moe_pre => if (shape.rows == 0 or shape.rows > 128 or shape.k == 0 or shape.k % 128 != 0) return false,
        }
        self.drop();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x5EED_F202);
        const rng = prng.random();

        switch (self.entry.kind) {
            .rot_out, .relu2_rot => {
                self.splits = ref.chooseSplits(shape.n, shape.k);
                self.x_f32 = try a.alloc(f32, self.splits * shape.rows * shape.n);
                self.srow = try a.alloc(f32, shape.n);
                self.svh = try a.alloc(f16, shape.n);
                self.suh = try a.alloc(f16, shape.n);
                const slice_len = shape.rows * shape.n;
                for (0..slice_len) |i| {
                    const base = rng.float(f32) * 2 - 1;
                    const base_q: f32 = @floor(rng.float(f32) * 16.0 - 8.0) * 0.25;
                    self.x_f32[i] = if (fill == .stress and self.splits >= 2) 65536.0 + base_q else base;
                    for (1..self.splits) |sp| {
                        self.x_f32[sp * slice_len + i] = if (fill == .stress and sp == 1) -65536.0 else if (fill == .stress) 0.0 else rng.float(f32) * 2 - 1;
                    }
                }
                for (self.srow) |*v| v.* = if (fill == .stress) 1.0 else (0.5 + rng.float(f32));
                randSignF16(rng, self.svh);
                randSignF16(rng, self.suh);
                if (fill == .nonfinite) {
                    if (self.entry.kind == .relu2_rot) {
                        self.x_f32[0] = std.math.nan(f32);
                        self.suh[0] = std.math.nan(f16);
                    } else {
                        self.x_f32[0] = std.math.nan(f32);
                        if (shape.rows > 1) self.x_f32[shape.n + 5] = std.math.inf(f32);
                    }
                }
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_f32));
                if (self.entry.ctl == .drop_srow) {
                    const ones = try a.alloc(f32, shape.n);
                    defer a.free(ones);
                    @memset(ones, 1.0);
                    self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(ones));
                } else {
                    self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(self.srow));
                }
                self.d_in[2] = try self.rig.input(std.mem.sliceAsBytes(self.svh));
                self.d_in[3] = try self.rig.input(std.mem.sliceAsBytes(self.suh));
                self.d_out = try self.rig.output(slice_len * 2);
            },
            .small, .p64 => {
                self.splits = ref.chooseSplits(shape.n, shape.k);
                self.x_f16 = try a.alloc(f16, shape.rows * shape.k);
                self.streams = try a.alloc(u8, (shape.k / 16) * (shape.n / 16) * 96);
                for (self.x_f16, 0..) |*v, idx| {
                    if (fill == .stress) {
                        const sgn: f32 = if (rng.boolean()) 1.0 else -1.0;
                        v.* = @floatCast(if (idx % 16 == 0) sgn * 8192.0 else sgn * 4.0);
                    } else v.* = @floatCast(rng.float(f32) * 2 - 1);
                }
                rng.bytes(self.streams);
                if (fill == .nonfinite) {
                    self.x_f16[0] = std.math.nan(f16);
                    if (shape.rows > 1 and self.splits > 1) {
                        const k_split1 = ((shape.k / 16) / self.splits) * 16;
                        self.x_f16[shape.k + k_split1] = std.math.nan(f16);
                    }
                }
                const paired = try ref.pairWordsBuffer(a, self.streams, 24, 16);
                defer a.free(paired);
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_f16));
                self.d_in[1] = try self.rig.input(paired);
                self.d_out = try self.rig.output(self.splits * shape.rows * shape.n * 4);
            },
            .dense_dispatch => {
                self.splits = ref.chooseSplits(shape.n, shape.k);
                self.x_bf16 = try a.alloc(u16, shape.rows * shape.k);
                self.suh = try a.alloc(f16, shape.k);
                self.srow = try a.alloc(f32, shape.n);
                self.svh = try a.alloc(f16, shape.n);
                self.streams = try a.alloc(u8, (shape.k / 16) * (shape.n / 16) * 96);
                const scale: f32 = if (fill == .stress) 8192.0 else 1.0;
                for (self.x_bf16) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * scale);
                randSignF16(rng, self.suh);
                for (self.srow) |*v| v.* = if (fill == .stress) 0.00390625 else (0.02 + 0.04 * rng.float(f32));
                randSignF16(rng, self.svh);
                rng.bytes(self.streams);
                if (fill == .nonfinite) {
                    self.x_bf16[0] = 0x7FC0;
                    if (shape.rows > 1) self.x_bf16[shape.k + 3] = 0x7F80;
                }
                const paired = try ref.pairWordsBuffer(a, self.streams, 24, 16);
                defer a.free(paired);
                const sums_rows = @min(@max(shape.rows, 16) * self.splits, @as(usize, ops.prefill_f32_strip));
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_bf16));
                self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(self.suh));
                self.d_in[2] = try self.rig.input(std.mem.sliceAsBytes(self.srow));
                self.d_in[3] = try self.rig.input(std.mem.sliceAsBytes(self.svh));
                self.d_in[4] = try self.rig.input(paired);
                self.d_scr[0] = try self.rig.scratch(shape.rows * shape.k * 2);
                self.d_scr[2] = try self.rig.scratch(sums_rows * shape.n * 4);
                self.d_out = try self.rig.output(shape.rows * shape.n * 2);
            },
            .moe_dec, .moe_pre => {
                const L = shape.k;
                const pairs = shape.rows * ref.moe_topk;
                self.x_bf16 = try a.alloc(u16, shape.rows * L);
                self.suh = try a.alloc(f16, L);
                self.moe_tids = try a.alloc(u32, pairs);
                self.moe_tw = try a.alloc(f32, pairs);
                self.moe_bf_mag = try a.alloc(f64, shape.rows * L);
                @memset(self.moe_bf_mag, 0);
                for (self.x_bf16) |*v| v.* = c.toBf16((rng.float(f32) * 1.5 - 0.75) * (if (fill == .stress) @as(f32, 2048.0) else 1.0));
                randSignF16(rng, self.suh);
                for (0..shape.rows) |r| {
                    self.moe_tids[r * ref.moe_topk + 0] = ref.moe_e - 1;
                    self.moe_tids[r * ref.moe_topk + 1] = @intCast(r % (ref.moe_e - 1));
                    self.moe_tw[r * ref.moe_topk + 0] = 0.6;
                    self.moe_tw[r * ref.moe_topk + 1] = 0.4;
                }
                if (fill == .nonfinite) {
                    self.moe_tw[0] = std.math.nan(f32);
                    if (shape.rows > 1) {
                        self.moe_tw[1 * ref.moe_topk + 0] = std.math.inf(f32);
                        self.moe_tw[1 * ref.moe_topk + 1] = 0.0;
                    }
                }
                const tile_b: usize = 80;
                var descs: [ref.moe_e]ops.MoeExpert = undefined;
                for (0..ref.moe_e) |ei| {
                    const pad: usize = ref.moe_pad[ei];
                    self.moe_w1_raw[ei] = try a.alloc(u8, (L / 16) * (pad / 16) * tile_b);
                    self.moe_w2_raw[ei] = try a.alloc(u8, (pad / 16) * (L / 16) * tile_b);
                    self.moe_w1_svh[ei] = try a.alloc(f32, pad);
                    self.moe_w2_suh[ei] = try a.alloc(f16, pad);
                    self.moe_w2_svh[ei] = try a.alloc(f32, L);
                    rng.bytes(self.moe_w1_raw[ei]);
                    rng.bytes(self.moe_w2_raw[ei]);
                    for (self.moe_w1_svh[ei]) |*v| v.* = (if (rng.boolean()) @as(f32, 1.0) else -1.0) * (0.015 + 0.015 * rng.float(f32));
                    randSignF16(rng, self.moe_w2_suh[ei]);
                    for (self.moe_w2_svh[ei]) |*v| v.* = (if (rng.boolean()) @as(f32, 1.0) else -1.0) * (0.015 + 0.015 * rng.float(f32));
                    const rep1 = try ref.pairRepackFq2(a, self.moe_w1_raw[ei], L / 16, pad / 16, 20, 20);
                    defer a.free(rep1);
                    const rep2 = try ref.pairRepackFq2(a, self.moe_w2_raw[ei], pad / 16, L / 16, 20, 20);
                    defer a.free(rep2);
                    descs[ei] = .{
                        .w1_tr = try self.rig.input(rep1),
                        .w2_tr = try self.rig.input(rep2),
                        .w1_svh = try self.rig.input(std.mem.sliceAsBytes(self.moe_w1_svh[ei])),
                        .w2_suh = try self.rig.input(std.mem.sliceAsBytes(self.moe_w2_suh[ei])),
                        .w2_svh = try self.rig.input(std.mem.sliceAsBytes(self.moe_w2_svh[ei])),
                        .active_i = if (self.entry.ctl == .moe_no_mask) @intCast(pad) else ref.moe_act[ei],
                        .padded_i = @intCast(pad),
                        .w1_ns = (L / 16) * tile_b * 2,
                        .w2_ns = (pad / 16) * tile_b * 2,
                    };
                }
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_bf16));
                self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(self.suh));
                self.d_in[2] = try self.rig.input(std.mem.sliceAsBytes(self.moe_tids));
                self.d_in[3] = try self.rig.input(std.mem.sliceAsBytes(self.moe_tw));
                self.d_in[4] = try self.rig.input(std.mem.sliceAsBytes(&descs));
                self.d_scr[0] = try self.rig.scratch(shape.rows * L * 2);
                self.d_scr[1] = try self.rig.scratch(pairs * L * 2);
                self.d_scr[2] = try self.rig.scratch(@max(pairs * ref.moe_max_pad, pairs * L) * 4);
                self.d_scr[3] = try self.rig.scratch(pairs * ref.moe_max_pad * 2);
                self.d_scr[4] = try self.rig.scratch(pairs * L * 2);
                self.d_scr[5] = try self.rig.scratch((ref.moe_e + pairs / 8 + 64) * 16);
                self.d_scr[6] = try self.rig.scratch(pairs * 4);
                self.d_scr[7] = try self.rig.scratch(pairs * 4);
                self.d_scr[8] = try self.rig.scratch(64);
                self.d_out = try self.rig.output(shape.rows * L * 4);
            },
        }
        return true;
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s;
        const sh = self.shape;
        const f = self.fns;
        switch (self.entry.kind) {
            .rot_out => try ops.launchFq2RotOut(f, s, self.d_in[0], self.d_in[1], self.d_in[2], self.d_out, @intCast(sh.rows), @intCast(sh.n), self.splits),
            .relu2_rot => {
                var a: cuda.Args = .{};
                for ([_]u64{ self.d_in[0], self.d_in[1], self.d_in[2], self.d_in[3], self.d_out }) |p| a.add(p);
                a.add(ops.Relu2RotArgs{ .rows = @intCast(sh.rows), .n = @intCast(sh.n), .splits = self.splits, .clamp_scale = 16.0 });
                try cuda.launch.launch(f.fq2_relu2_rot, .{ .grid = .{ .x = @intCast(((sh.n >> 7) + 3) / 4), .y = @intCast(sh.rows) }, .block = .{ .x = 128 } }, s, &a);
            },
            .small => {
                const gz: u32 = if (self.entry.ctl == .drop_splits) 1 else self.splits;
                try ops.launchFq2Small(f, s, self.d_in[0], self.d_in[1], self.d_out, @intCast(sh.rows), @intCast(sh.n), @intCast(sh.k), self.splits, gz);
            },
            .p64 => try ops.launchFq2P64(f, s, self.d_in[0], self.d_in[1], self.d_out, @intCast(sh.rows), @intCast(sh.n), @intCast(sh.k), self.splits),
            .dense_dispatch => try ops.launchFq2DenseDispatch(f, s, self.d_in, self.d_scr, self.d_out, @intCast(sh.rows), @intCast(sh.n), @intCast(sh.k)),
            .moe_dec, .moe_pre => try ops.launchFq2Moe(f, s, self.entry.kind == .moe_pre, self.d_in, self.d_scr, self.d_out, @intCast(sh.rows), @intCast(sh.k)),
        }
        try s.synchronize();
    }

    fn moeSlices(self: *Case) struct { w1: [ref.moe_e][]const u8, w2: [ref.moe_e][]const u8, s1: [ref.moe_e][]const f32, u2: [ref.moe_e][]const f16, s2: [ref.moe_e][]const f32 } {
        var r: struct { w1: [ref.moe_e][]const u8, w2: [ref.moe_e][]const u8, s1: [ref.moe_e][]const f32, u2: [ref.moe_e][]const f16, s2: [ref.moe_e][]const f32 } = undefined;
        for (0..ref.moe_e) |i| {
            r.w1[i] = self.moe_w1_raw[i];
            r.w2[i] = self.moe_w2_raw[i];
            r.s1[i] = self.moe_w1_svh[i];
            r.u2[i] = self.moe_w2_suh[i];
            r.s2[i] = self.moe_w2_svh[i];
        }
        return r;
    }

    pub fn reference(self: *Case, out: []f64, cond: []f64) !void {
        const a = self.rig.gpu.gpa;
        const sh = self.shape;
        switch (self.entry.kind) {
            .rot_out => ref.refFq2RotOut(self.x_f32, self.srow, self.svh, self.suh, sh.rows, sh.n, self.splits, false, out, cond),
            .relu2_rot => ref.refFq2RotOut(self.x_f32, self.srow, self.svh, self.suh, sh.rows, sh.n, self.splits, true, out, cond),
            .small, .p64 => try ref.refFq2Small(a, self.x_f16, self.streams, sh.rows, sh.n, sh.k, self.splits, out, cond),
            .dense_dispatch => try ref.refFq2Dense(a, self.x_bf16, self.suh, self.srow, self.svh, self.streams, sh.rows, sh.n, sh.k, out, cond),
            .moe_dec, .moe_pre => {
                const m = self.moeSlices();
                try ref.evalFq2Moe(a, self.x_bf16, self.suh, self.moe_tids, self.moe_tw, m.w1, m.w2, m.s1, m.u2, m.s2, sh.rows, sh.k, null, .sequential, out, cond, self.moe_bf_mag);
            },
        }
    }

    pub fn bounds(self: *Case, _: []const f64, mag: []const f64, allow: []f64) !void {
        switch (self.entry.kind) {
            .relu2_rot => for (allow, mag) |*l, m| {
                if (std.math.isFinite(m)) l.* += 0x1p-9 * m;
            },
            .moe_dec, .moe_pre => for (allow, mag, self.moe_bf_mag) |*l, m, bm| {
                if (std.math.isFinite(m)) l.* += 0x1p-12 * m;
                if (std.math.isFinite(bm)) l.* += 0x1p-7 * bm;
            },
            else => {},
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.rig.gpu.gpa;
        const sh = self.shape;
        switch (self.entry.kind) {
            .rot_out => ref.simFq2RotOut(self.x_f32, self.srow, self.svh, self.suh, sh.rows, sh.n, self.splits, false, acc, order, out),
            .relu2_rot => ref.simFq2RotOut(self.x_f32, self.srow, self.svh, self.suh, sh.rows, sh.n, self.splits, true, acc, order, out),
            .small, .p64 => try ref.simFq2Small(a, self.x_f16, self.streams, sh.rows, sh.n, sh.k, self.splits, acc, order, out),
            .dense_dispatch => try ref.simFq2Dense(a, self.x_bf16, self.suh, self.srow, self.svh, self.streams, sh.rows, sh.n, sh.k, acc, order, out),
            .moe_dec, .moe_pre => {
                const m = self.moeSlices();
                try ref.evalFq2Moe(a, self.x_bf16, self.suh, self.moe_tids, self.moe_tw, m.w1, m.w2, m.s1, m.u2, m.s2, sh.rows, sh.k, acc, order, out, null, null);
            },
        }
    }
};

pub const Set = struct {
    gpa: std.mem.Allocator,
    mods: [3]cuda.Module,
    fns: ops.Fns,
    cases: [entries.len]Case,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const self = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(self);
        const lim = @import("contract_limits.zig");
        var loaded: usize = 0;
        errdefer for (self.mods[0..loaded]) |*m| m.unload();
        for ([_][]const u8{ "nc_exl3_dense", "nc_exl3_moe_dec", "nc_exl3_moe_prefill" }, 0..) |name, i| {
            self.mods[i] = try cuda.Module.load(gpu.d, try lim.image(name));
            loaded += 1;
        }
        self.gpa = gpu.gpa;
        self.fns = try ops.Fns.load(self.mods[0], self.mods[1], self.mods[2]);
        for (&self.cases, entries) |*cs, e| cs.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .fns = &self.fns };
        for (&self.cases) |*cs| try list.append(a, cs.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.cases) |*cs| cs.deinit();
        for (&self.mods) |*m| m.unload();
        self.gpa.destroy(self);
    }
};
