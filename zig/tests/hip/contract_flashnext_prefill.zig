//! Numerical replacement and planted gate-3 negative-control contracts for HIP Flash Next prefill & EXL3 kernels.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const kit = @import("contract_kit.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const fmt = core.exl3_format;
const exl3 = hip.launches.exl3;
const pre = hip.launches.exl3_prefill;
const fus = hip.launches.exl3_dense_fused;
const w4a8 = hip.launches.exl3_w4a8;
const ptw1 = hip.launches.exl3_w4a8_ptw1;
const fp8 = hip.launches.exl3_fp8;
const qsa = hip.launches.flashnext_qsa;

pub const Kind = enum {
    exl3_rot_group,
    exl3_dense,
    exl3_dense_fused,
    exl3_moe_route,
    exl3_w4a8_quant,
    exl3_fp8_rot,
    qsa_rope_q16,
    exl3_w4a8_dense,
    exl3_w4a8_ptw1,
    exl3_fp8_dense,
};

pub const Reg = struct { kind: Kind, control: bool = false };

/// Portable prefill/EXL3 replacements (all RDNA/CDNA GPUs) and their planted gate-3 negative controls.
pub const registrations = [_]Reg{
    .{ .kind = .exl3_rot_group },   .{ .kind = .exl3_rot_group, .control = true },
    .{ .kind = .exl3_dense },       .{ .kind = .exl3_dense, .control = true },
    .{ .kind = .exl3_dense_fused }, .{ .kind = .exl3_dense_fused, .control = true },
    .{ .kind = .exl3_moe_route },   .{ .kind = .exl3_moe_route, .control = true },
    .{ .kind = .exl3_w4a8_quant },  .{ .kind = .exl3_w4a8_quant, .control = true },
    .{ .kind = .exl3_fp8_rot },     .{ .kind = .exl3_fp8_rot, .control = true },
};

/// Opt-in gfx12 WMMA/W4A8/FP8 prefill replacements and their planted gate-3 negative controls.
pub const gfx12_registrations = [_]Reg{
    .{ .kind = .qsa_rope_q16 },    .{ .kind = .qsa_rope_q16, .control = true },
    .{ .kind = .exl3_w4a8_dense }, .{ .kind = .exl3_w4a8_dense, .control = true },
    .{ .kind = .exl3_w4a8_ptw1 },  .{ .kind = .exl3_w4a8_ptw1, .control = true },
    .{ .kind = .exl3_fp8_dense },  .{ .kind = .exl3_fp8_dense, .control = true },
};

const blocks: c.Tile = .{ .size = 128, .step = 128, .min = 128 };
const rot_shapes = [_]c.Shape{ .{ .rows = 16, .n = 256, .k = 128 }, .{ .rows = 32, .n = 512, .k = 128 } };
const dense_shapes = [_]c.Shape{ .{ .rows = 16, .n = 128, .k = 256 }, .{ .rows = 32, .n = 256, .k = 512 } };
const route_shapes = [_]c.Shape{ .{ .rows = 64, .n = 16, .k = 4 }, .{ .rows = 128, .n = 32, .k = 4 } };
const rope_shapes = [_]c.Shape{ .{ .rows = 16, .n = 4, .k = 128 }, .{ .rows = 32, .n = 4, .k = 256 } };

const exact_rule = "every output matches the replaced baseline bytes; NaN wherever the baseline gives NaN";
const w4a8_why = "opt-in TF_HIP_EXL3_INT8=on: bounded 2-LSB uint8 weight and per-row int8 activation quantization (rel_l2 < 0.025 vs FP16)";
const fp8_why = "opt-in TF_HIP_EXL3_FP8=on: per-128-K FP8 E4M3FN activation and weight quantization (rel_l2 < 0.04 vs FP16)";
const dense_why = "FP16 WMMA / fdot2 dense prefill tile matches tf_exl3_linear_k8 within fp32 accumulation order (max_abs < 1e-2)";

fn none(_: c.Shape) usize {
    return 0;
}

fn denseDepth(s: c.Shape) usize {
    return s.k + 64;
}

fn label(r: Reg) []const u8 {
    if (r.control) return switch (r.kind) {
        .exl3_rot_group => "control: tf_exl3_rot_in_group reads shifted suh block",
        .exl3_dense => "control: tf_exl3_dense_k8 reads xh one row late",
        .exl3_dense_fused => "control: tf_exl3_dense_fused_k8 reads residual one row late",
        .exl3_moe_route => "control: tf_exl3_w4a8_route_scatter reads shifted pick",
        .exl3_w4a8_quant => "control: tf_exl3_w4a8_quant_rows reads src one row late",
        .exl3_fp8_rot => "control: tf_exl3_rot_in_group_fp8 reads shifted suh block",
        .qsa_rope_q16 => "control: tf_fn_qk_rope_q16_bf16 shifts position by one",
        .exl3_w4a8_dense => "control: tf_exl3_w4a8_dense_k8 reads xq one row late",
        .exl3_w4a8_ptw1 => "control: tf_exl3_w4a8_ptw1_dense_k8 reads xq one row late",
        .exl3_fp8_dense => "control: tf_exl3_dense_fp8_k8 reads xh_fp8 one row late",
    };
    return switch (r.kind) {
        .exl3_rot_group => "hip exl3_prefill tf_exl3_rot_in_group (replaces tf_exl3_rot_in)",
        .exl3_dense => "hip exl3_prefill tf_exl3_dense_k8 (replaces tf_exl3_linear_k8)",
        .exl3_dense_fused => "hip exl3_dense_fused tf_exl3_dense_fused_k8 (replaces dense + residual add)",
        .exl3_moe_route => "hip exl3_w4a8 3-pass route (replaces tf_exl3_moe_route)",
        .exl3_w4a8_quant => "hip exl3_w4a8 tf_exl3_w4a8_quant_rows (replaces host int8 quant)",
        .exl3_fp8_rot => "hip exl3_dense_fp8 tf_exl3_rot_in_group_fp8 (replaces rot_in + quant_xh_group)",
        .qsa_rope_q16 => "hip flashnext tf_fn_qk_rope_q16_bf16 (replaces tf_qk_rope + cast)",
        .exl3_w4a8_dense => "hip exl3_w4a8 tf_exl3_w4a8_dense_k8 (opt-in TF_HIP_EXL3_INT8=on)",
        .exl3_w4a8_ptw1 => "hip exl3_w4a8_ptw1 tf_exl3_w4a8_ptw1_dense_k8 (replaces tf_exl3_w4a8_dense_k8)",
        .exl3_fp8_dense => "hip exl3_dense_fp8 tf_exl3_dense_fp8_k8 (opt-in TF_HIP_EXL3_FP8=on)",
    };
}

pub fn spec(r: Reg) c.Spec {
    return switch (r.kind) {
        .exl3_rot_group => .{
            .name = label(r),
            .accum = .none,
            .depth = none,
            .out = .raw,
            .tiles = .{ .{ .size = 16 }, blocks, blocks },
            .served = &rot_shapes,
            .replaces = "tf_exl3_rot_in",
            .nan = .{ .stated = exact_rule },
        },
        .exl3_dense => .{
            .name = label(r),
            .accum = .f32,
            .depth = denseDepth,
            .out = .raw,
            .tiles = .{ .{ .size = 16 }, blocks, blocks },
            .served = &dense_shapes,
            .replaces = "tf_exl3_linear_k8",
            .nan = .{ .stated = dense_why },
            .sums = .{ .f16 = 0, .bf16 = 0, .why = dense_why, .exact = false },
        },
        .exl3_dense_fused => .{
            .name = label(r),
            .accum = .none,
            .depth = none,
            .out = .raw,
            .tiles = .{ .{ .size = 16 }, blocks, blocks },
            .served = &dense_shapes,
            .replaces = "tf_exl3_dense_k8 + residual add",
            .nan = .{ .stated = exact_rule },
        },
        .exl3_moe_route => .{
            .name = label(r),
            .accum = .none,
            .depth = none,
            .out = .raw,
            .tiles = .{ .{ .size = 64 }, .{ .size = 16, .step = 16, .min = 16 }, .{ .size = 4 } },
            .served = &route_shapes,
            .replaces = "tf_exl3_moe_route",
            .nan = .{ .stated = exact_rule },
        },
        .exl3_w4a8_quant => .{
            .name = label(r),
            .accum = .none,
            .depth = none,
            .out = .raw,
            .tiles = .{ .{ .size = 16 }, blocks, blocks },
            .served = &rot_shapes,
            .replaces = "host per-row int8 quantization",
            .nan = .{ .stated = exact_rule },
        },
        .exl3_fp8_rot => .{
            .name = label(r),
            .accum = .none,
            .depth = none,
            .out = .raw,
            .tiles = .{ .{ .size = 16 }, blocks, blocks },
            .served = &rot_shapes,
            .replaces = "tf_exl3_rot_in + tf_exl3_quant_xh_group_fp8",
            .nan = .{ .stated = exact_rule },
        },
        .qsa_rope_q16 => .{
            .name = label(r),
            .accum = .none,
            .depth = none,
            .out = .raw,
            .tiles = .{ .{ .size = 16 }, .{ .size = 4, .step = 4, .min = 4 }, blocks },
            .served = &rope_shapes,
            .replaces = "tf_qk_rope + f32->bf16 cast",
            .nan = .{ .stated = exact_rule },
        },
        .exl3_w4a8_dense => .{
            .name = label(r),
            .accum = .f32,
            .depth = denseDepth,
            .out = .raw,
            .tiles = .{ .{ .size = 16 }, blocks, blocks },
            .served = &dense_shapes,
            .replaces = "tf_exl3_dense_k8",
            .nan = .{ .stated = w4a8_why },
            .sums = .{ .f16 = 0, .bf16 = 0, .why = w4a8_why, .exact = false },
        },
        .exl3_w4a8_ptw1 => .{
            .name = label(r),
            .accum = .none,
            .depth = none,
            .out = .raw,
            .tiles = .{ .{ .size = 16 }, blocks, blocks },
            .served = &dense_shapes,
            .replaces = "tf_exl3_w4a8_dense_k8",
            .nan = .{ .stated = exact_rule },
        },
        .exl3_fp8_dense => .{
            .name = label(r),
            .accum = .f32,
            .depth = denseDepth,
            .out = .raw,
            .tiles = .{ .{ .size = 16 }, blocks, blocks },
            .served = &dense_shapes,
            .replaces = "tf_exl3_dense_k8",
            .nan = .{ .stated = fp8_why },
            .sums = .{ .f16 = 0, .bf16 = 0, .why = fp8_why, .exact = false },
        },
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    l: *const hip.Launcher,
    reg: Reg,
    shape: c.Shape = undefined,
    in: [6]u64 = @splat(0),
    scratch: [8]u64 = @splat(0),
    ref_out: u64 = 0,
    got_out: u64 = 0,
    out_bytes: usize = 0,
    host_ref: []u8 = &.{},
    msg: [192]u8 = undefined,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, reg: Reg) Case {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .arena = .init(a), .l = l, .reg = reg };
    }

    pub fn deinit(self: *Case) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{
            .spec = spec(self.reg),
            .ctx = self,
            .vt = &vt_replace,
            .control = if (self.reg.control) .shapes else null,
        };
    }

    const vt_replace = blk: {
        var v = g.hooks(Case);
        v.simulate = null;
        break :blk v;
    };

    fn randBf16(a: std.mem.Allocator, rng: std.Random, n: usize, fill: g.Fill) ![]u16 {
        const out = try a.alloc(u16, n);
        for (out) |*v| v.* = c.toBf16(rng.float(f32) - 0.5);
        if (fill == .nonfinite and n > 7) out[5] = 0x7fc0;
        return out;
    }

    fn randF16(a: std.mem.Allocator, rng: std.Random, n: usize, fill: g.Fill) ![]u16 {
        const out = try a.alloc(u16, n);
        for (out) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) - 0.5)));
        if (fill == .nonfinite and n > 7) out[5] = 0x7e00;
        return out;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.host_ref = &.{};
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const a = self.arena.allocator();
        const extra: usize = @intFromBool(self.reg.control);
        switch (self.reg.kind) {
            .exl3_rot_group, .exl3_fp8_rot => {
                if (!exl3.fits(shape.rows, shape.n, 128)) return false;
                const x = try randBf16(a, rng, shape.rows * shape.n, fill);
                const suh = try randF16(a, rng, shape.n + extra * 128, .random);
                self.in[0] = try self.rig.input(std.mem.sliceAsBytes(x));
                self.in[1] = try self.rig.input(std.mem.sliceAsBytes(suh));
                if (self.reg.kind == .exl3_rot_group) {
                    self.out_bytes = shape.rows * shape.n * 2;
                } else {
                    self.scratch[0] = try self.rig.scratch(shape.rows * shape.n * 2);
                    self.scratch[1] = try self.rig.scratch(shape.rows * (shape.n / 128) * 4);
                    self.scratch[2] = try self.rig.scratch(shape.rows * (shape.n / 128) * 4);
                    self.out_bytes = shape.rows * shape.n;
                }
                self.ref_out = try self.rig.scratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
            .exl3_dense, .exl3_dense_fused, .exl3_w4a8_dense, .exl3_w4a8_ptw1, .exl3_fp8_dense => {
                if (!exl3.fits(shape.rows, shape.k, shape.n)) return false;
                const w = fmt.Width{ .halves = 8 };
                const tr = try a.alloc(i16, (shape.k / 16) * (shape.n / 16) * w.tileWords());
                rng.bytes(std.mem.sliceAsBytes(tr));
                const svh = try randF16(a, rng, shape.n, .random);
                const x = try randBf16(a, rng, (shape.rows + extra) * shape.k, fill);
                const suh = try randF16(a, rng, shape.k, .random);
                self.in[0] = try self.rig.input(std.mem.sliceAsBytes(x));
                self.in[1] = try self.rig.input(std.mem.sliceAsBytes(suh));
                self.in[2] = try self.rig.input(std.mem.sliceAsBytes(tr));
                self.in[3] = try self.rig.input(std.mem.sliceAsBytes(svh));
                if (self.reg.kind == .exl3_dense_fused) {
                    const res = try kit.floats(a, rng, (shape.rows + extra) * shape.n, -1, 1);
                    self.in[4] = try self.rig.input(try kit.f32Bytes(a, res));
                }
                self.scratch[0] = try self.rig.scratch((shape.rows + extra) * shape.k * 2);
                self.scratch[1] = try self.rig.scratch((shape.rows + extra) * shape.k);
                self.scratch[2] = try self.rig.scratch((shape.rows + extra) * (shape.k / 128) * 4);
                self.scratch[3] = try self.rig.scratch((shape.rows + extra) * 4);
                self.out_bytes = shape.rows * shape.n * 4;
                self.ref_out = try self.rig.scratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
            .exl3_moe_route => {
                const pairs = shape.rows * shape.k;
                const pick = try a.alloc(i32, pairs + extra);
                for (pick) |*p| p.* = @intCast(rng.uintLessThan(usize, shape.n));
                const cap = pre.moeCapacity(pairs, shape.n, w4a8.moe_tile);
                self.in[0] = try self.rig.input(std.mem.sliceAsBytes(pick));
                self.scratch[0] = try self.rig.scratch(w4a8.routeScratchBytes(shape.n));
                self.scratch[1] = try self.rig.scratch(cap * 3 * 4);
                self.scratch[2] = try self.rig.scratch(4);
                self.scratch[3] = try self.rig.scratch(cap * 3 * 4);
                self.scratch[4] = try self.rig.scratch(4);
                self.out_bytes = pairs * 4;
                self.ref_out = try self.rig.scratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
            .exl3_w4a8_quant => {
                if (!exl3.fits(shape.rows, shape.n, 128)) return false;
                const src = try randBf16(a, rng, (shape.rows + extra) * shape.n, .random);
                self.in[0] = try self.rig.input(std.mem.sliceAsBytes(src));
                self.scratch[0] = try self.rig.scratch(shape.rows * 4);
                self.scratch[1] = try self.rig.scratch(shape.rows * 4);
                self.out_bytes = shape.rows * shape.n;
                self.host_ref = try quantRowsCpu(a, src[0 .. shape.rows * shape.n], shape.rows, shape.n);
                self.got_out = try self.rig.output(self.out_bytes);
            },
            .qsa_rope_q16 => {
                if (shape.k != 128 and shape.k != 256) return false;
                const w = shape.n * shape.k;
                const x = try randBf16(a, rng, shape.rows * w, fill);
                const nw = try kit.floats(a, rng, shape.k, 0.5, 1.5);
                const pos = try a.alloc(i32, shape.rows + extra);
                for (pos, 0..) |*p, i| p.* = @intCast(17 + i);
                self.in[0] = try self.rig.input(std.mem.sliceAsBytes(x));
                self.in[1] = try self.rig.input(try kit.f32Bytes(a, nw));
                self.in[2] = try self.rig.input(std.mem.sliceAsBytes(pos));
                self.scratch[0] = try self.rig.scratch(shape.rows * w * 4);
                self.out_bytes = shape.rows * w * 2;
                self.ref_out = try self.rig.scratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
        }
        return true;
    }

    pub fn run(self: *Case) !void {
        const st = self.rig.s.handle;
        const s = self.shape;
        const fault: u64 = @intFromBool(self.reg.control);
        switch (self.reg.kind) {
            .exl3_rot_group => {
                try exl3.rotIn(self.l, self.in[0], 2, self.in[1], self.ref_out, s.rows, s.n, st);
                try pre.rotInGroup(self.l, .{ .x = self.in[0], .x_kind = 2, .suh = .{ self.in[1] + fault * 128 * 2, 0, 0, 0 }, .xh = .{ self.got_out, 0, 0, 0 }, .count = 1, .m = @intCast(s.rows), .k = @intCast(s.n), .m0 = 0 }, s.rows, st);
            },
            .exl3_fp8_rot => {
                try exl3.rotIn(self.l, self.in[0], 2, self.in[1], self.scratch[0], s.rows, s.n, st);
                try fp8.quantXhGroup(self.l, .{ .xh = .{ self.scratch[0], 0, 0, 0 }, .xh_fp8 = .{ self.ref_out, 0, 0, 0 }, .xa_blk = .{ self.scratch[1], 0, 0, 0 }, .count = 1, .m = @intCast(s.rows), .k = @intCast(s.n), .m0 = 0 }, s.rows, st);
                try fp8.rotInGroup(self.l, .{ .x = self.in[0], .x_kind = 2, .suh = .{ self.in[1] + fault * 128 * 2, 0, 0, 0 }, .xh_fp8 = .{ self.got_out, 0, 0, 0 }, .xa_blk = .{ self.scratch[2], 0, 0, 0 }, .count = 1, .m = @intCast(s.rows), .k = @intCast(s.n), .m0 = 0 }, s.rows, st);
            },
            .exl3_dense => {
                const tr = exl3.stored(self.in[2], 8, s.n);
                try exl3.rotIn(self.l, self.in[0], 2, self.in[1], self.scratch[0], s.rows + @as(usize, @intCast(fault)), s.k, st);
                try exl3.linear(self.l, self.scratch[0], tr, self.in[3], self.ref_out, 0, s.rows, s.k, s.n, st);
                try pre.dense(self.l, 8, .{ .mat = .{ .xh = self.scratch[0] + fault * s.k * 2, .t = tr.words, .stride_k = @intCast(tr.stride_k), .stride_nb = @intCast(tr.stride_nb), .svh = self.in[3], .y = self.got_out, .y_kind = 0, .n = @intCast(s.n) }, .m = @intCast(s.rows), .k = @intCast(s.k), .m0 = 0, .m_count = @intCast(s.rows), .nb0 = 0 }, s.n / 128, st);
            },
            .exl3_dense_fused => {
                const tr = exl3.stored(self.in[2], 8, s.n);
                try exl3.rotIn(self.l, self.in[0], 2, self.in[1], self.scratch[0], s.rows, s.k, st);
                try pre.dense(self.l, 8, .{ .mat = .{ .xh = self.scratch[0], .t = tr.words, .stride_k = @intCast(tr.stride_k), .stride_nb = @intCast(tr.stride_nb), .svh = self.in[3], .y = self.ref_out, .y_kind = 0, .n = @intCast(s.n) }, .m = @intCast(s.rows), .k = @intCast(s.k), .m0 = 0, .m_count = @intCast(s.rows), .nb0 = 0 }, s.n / 128, st);
                try self.l.tf_add(@ptrFromInt(self.in[4]), @ptrFromInt(self.ref_out), @ptrFromInt(self.ref_out), 0, @intCast(s.rows * s.n), st);
                try fus.denseFused(self.l, 8, .{ .xh = self.scratch[0], .t = tr.words, .stride_k = @intCast(tr.stride_k), .stride_nb = @intCast(tr.stride_nb), .svh = self.in[3], .rinv = 0, .out = self.got_out, .aux = self.in[4] + fault * s.n * 4, .row_gate = 0, .part_sq = 0, .kind = 0, .epi_mode = 0, .streams = 1, .gate_stride = 0, .gate_off = 0, .m = @intCast(s.rows), .k = @intCast(s.k), .n = @intCast(s.n), .m0 = 0, .m_count = @intCast(s.rows), .nb0 = 0 }, s.n / 128, st);
            },
            .exl3_moe_route => {
                const pairs = s.rows * s.k;
                const cap = pre.moeCapacity(pairs, s.n, w4a8.moe_tile);
                try pre.moeRoute(self.l, self.in[0], pairs, s.n, w4a8.moe_tile, self.ref_out, self.scratch[1], self.scratch[2], cap, st);
                try w4a8.moeRouteFast(self.l, self.in[0] + fault * 4, pairs, s.n, w4a8.moe_tile, self.scratch[0], self.got_out, self.scratch[3], self.scratch[4], cap, st);
            },
            .exl3_w4a8_quant => {
                try w4a8.quantRows(self.l, self.in[0] + fault * s.n * 2, 2, self.got_out, self.scratch[0], self.scratch[1], s.rows, s.n, st);
            },
            .qsa_rope_q16 => {
                const w = s.n * s.k;
                try self.l.tf_qk_rope(@ptrFromInt(self.in[0]), 2, @intCast(w), @intCast(s.k), @ptrFromInt(self.in[1]), 1e-6, @intCast(s.rows), @intCast(s.n), @intCast(s.k), 64, 1e6, @ptrFromInt(self.in[2]), @ptrFromInt(self.scratch[0]), null, 0, st);
                try self.l.tf_cast(@ptrFromInt(self.scratch[0]), 0, @ptrFromInt(self.ref_out), 2, @intCast(s.rows * w), st);
                try qsa.qkRopeQ16(self.l, @ptrFromInt(self.in[0]), 2, @intCast(w), @intCast(s.k), @ptrFromInt(self.in[1]), 1e-6, @intCast(s.rows), @intCast(s.n), @intCast(s.k), 1e6, @ptrFromInt(self.in[2] + fault * 4), @ptrFromInt(self.got_out), 0, st);
            },
            .exl3_w4a8_dense, .exl3_w4a8_ptw1 => {
                const tr = exl3.stored(self.in[2], 8, s.n);
                const rows_in = s.rows + @as(usize, @intCast(fault));
                try w4a8.rotInGroup(self.l, .{ .x = self.in[0], .x_kind = 2, .suh = .{ self.in[1], 0, 0, 0 }, .xq = .{ self.scratch[1], 0, 0, 0 }, .x_scale = .{ self.scratch[2], 0, 0, 0 }, .x_sum = .{ self.scratch[3], 0, 0, 0 }, .count = 1, .m = @intCast(rows_in), .k = @intCast(s.k), .m0 = 0 }, rows_in, st);
                if (self.reg.kind == .exl3_w4a8_dense) {
                    try exl3.rotIn(self.l, self.in[0], 2, self.in[1], self.scratch[0], s.rows, s.k, st);
                    try pre.dense(self.l, 8, .{ .mat = .{ .xh = self.scratch[0], .t = tr.words, .stride_k = @intCast(tr.stride_k), .stride_nb = @intCast(tr.stride_nb), .svh = self.in[3], .y = self.ref_out, .y_kind = 0, .n = @intCast(s.n) }, .m = @intCast(s.rows), .k = @intCast(s.k), .m0 = 0, .m_count = @intCast(s.rows), .nb0 = 0 }, s.n / 128, st);
                    try w4a8.dense(self.l, 8, .{ .mat = .{ .xq = self.scratch[1] + fault * s.k, .x_scale = self.scratch[2] + fault * 4, .x_sum = self.scratch[3] + fault * 4, .t = tr.words, .stride_k = @intCast(tr.stride_k), .stride_nb = @intCast(tr.stride_nb), .svh = self.in[3], .y = self.got_out, .y_kind = 0, .n = @intCast(s.n) }, .m = @intCast(s.rows), .k = @intCast(s.k), .m0 = 0, .m_count = @intCast(s.rows), .nb0 = 0 }, s.n / 128, st);
                } else {
                    try w4a8.dense(self.l, 8, .{ .mat = .{ .xq = self.scratch[1], .x_scale = self.scratch[2], .x_sum = self.scratch[3], .t = tr.words, .stride_k = @intCast(tr.stride_k), .stride_nb = @intCast(tr.stride_nb), .svh = self.in[3], .y = self.ref_out, .y_kind = 0, .n = @intCast(s.n) }, .m = @intCast(s.rows), .k = @intCast(s.k), .m0 = 0, .m_count = @intCast(s.rows), .nb0 = 0 }, s.n / 128, st);
                    try ptw1.dense(self.l, 8, .{ .mat = .{ .xq = self.scratch[1] + fault * s.k, .x_scale = self.scratch[2] + fault * 4, .x_sum = self.scratch[3] + fault * 4, .t = tr.words, .stride_k = @intCast(tr.stride_k), .stride_nb = @intCast(tr.stride_nb), .svh = self.in[3], .y = self.got_out, .y_kind = 0, .n = @intCast(s.n) }, .m = @intCast(s.rows), .k = @intCast(s.k), .m0 = 0, .m_count = @intCast(s.rows), .nb0 = 0 }, s.n / 128, st);
                }
            },
            .exl3_fp8_dense => {
                const tr = exl3.stored(self.in[2], 8, s.n);
                const rows_in = s.rows + @as(usize, @intCast(fault));
                try exl3.rotIn(self.l, self.in[0], 2, self.in[1], self.scratch[0], s.rows, s.k, st);
                try pre.dense(self.l, 8, .{ .mat = .{ .xh = self.scratch[0], .t = tr.words, .stride_k = @intCast(tr.stride_k), .stride_nb = @intCast(tr.stride_nb), .svh = self.in[3], .y = self.ref_out, .y_kind = 0, .n = @intCast(s.n) }, .m = @intCast(s.rows), .k = @intCast(s.k), .m0 = 0, .m_count = @intCast(s.rows), .nb0 = 0 }, s.n / 128, st);
                try fp8.rotInGroup(self.l, .{ .x = self.in[0], .x_kind = 2, .suh = .{ self.in[1], 0, 0, 0 }, .xh_fp8 = .{ self.scratch[1], 0, 0, 0 }, .xa_blk = .{ self.scratch[2], 0, 0, 0 }, .count = 1, .m = @intCast(rows_in), .k = @intCast(s.k), .m0 = 0 }, rows_in, st);
                try fp8.dense(self.l, 8, .{ .mat = .{ .xh_fp8 = self.scratch[1] + fault * s.k, .xa_blk = self.scratch[2], .t = tr.words, .stride_k = @intCast(tr.stride_k), .stride_nb = @intCast(tr.stride_nb), .svh = self.in[3], .y = self.got_out, .y_kind = 0, .n = @intCast(s.n) }, .m = @intCast(s.rows), .k = @intCast(s.k), .m0 = 0, .m_count = @intCast(s.rows), .nb0 = 0 }, s.n / 128, st);
            },
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return self.out_bytes / 4;
    }

    pub fn reference(_: *Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const ref = if (self.host_ref.len > 0) self.host_ref else try self.arena.allocator().dupe(u8, try self.rig.bytes(self.ref_out, self.out_bytes));
        const got = try self.rig.bytes(self.got_out, self.out_bytes);
        if (self.reg.kind == .exl3_dense or self.reg.kind == .exl3_w4a8_dense or self.reg.kind == .exl3_fp8_dense) {
            const rf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, ref));
            const gf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, got));
            var d2: f64 = 0;
            var r2: f64 = 0;
            var worst: f32 = 0;
            for (rf, gf, 0..) |a, b, i| {
                if (std.math.isNan(a) and std.math.isNan(b)) continue;
                if (std.math.isNan(a) != std.math.isNan(b)) return try std.fmt.bufPrint(&self.msg, "non-finite mismatch at {d}", .{i});
                const diff = @as(f64, b) - @as(f64, a);
                d2 += diff * diff;
                r2 += @as(f64, a) * @as(f64, a);
                worst = @max(worst, @abs(b - a));
            }
            const rel = if (r2 > 0) @sqrt(d2 / r2) else @sqrt(d2);
            const lim: f64 = switch (self.reg.kind) {
                .exl3_dense => 1e-2,
                .exl3_w4a8_dense => 0.025,
                .exl3_fp8_dense => 0.04,
                else => unreachable,
            };
            if (rel > lim) return try std.fmt.bufPrint(&self.msg, "rel_l2 {e:.4} exceeds {e:.4} (max_abs={e:.3})", .{ rel, lim, worst });
            return null;
        }
        if (std.mem.eql(u8, ref, got)) return null;
        for (ref, got, 0..) |a, b, i| if (a != b) return try std.fmt.bufPrint(&self.msg, "byte {d} differs: got 0x{x:0>2}, ref 0x{x:0>2}", .{ i, b, a });
        return null;
    }
};

fn quantRowsCpu(a: std.mem.Allocator, src: []const u16, rows: usize, n: usize) ![]u8 {
    const out = try a.alloc(u8, rows * n);
    for (0..rows) |r| {
        var amax: f32 = 0;
        for (0..n) |j| amax = @max(amax, @abs(@as(f32, @floatCast(c.fromBf16(src[r * n + j])))));
        const inv: f32 = if (amax > 0) 127.0 / amax else 0;
        for (0..n) |j| {
            const v: f32 = @floatCast(c.fromBf16(src[r * n + j]));
            const q: i8 = @intFromFloat(@round(v * inv));
            out[r * n + j] = @bitCast(q);
        }
    }
    return out;
}

test "flashnext prefill contract: every portable and gfx12 operator pairs a replacement target and negative control" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 12), registrations.len);
    try t.expectEqual(@as(usize, 8), gfx12_registrations.len);
    for (registrations ++ gfx12_registrations) |r| {
        const s = spec(r);
        try t.expect(s.replaces != null);
        try t.expect(s.served.len > 0);
        if (r.control) {
            try t.expect(std.mem.startsWith(u8, s.name, "control: "));
        } else {
            try t.expect(std.mem.startsWith(u8, s.name, "hip "));
        }
    }
}

test "flashnext prefill contract: host quantRows oracle and shifted-row negative control diverge" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7890);
    const rng = prng.random();
    const src = try a.alloc(u16, 17 * 128);
    defer a.free(src);
    for (src) |*v| v.* = c.toBf16(rng.float(f32) - 0.5);
    const ref = try quantRowsCpu(a, src[0 .. 16 * 128], 16, 128);
    defer a.free(ref);
    const shifted = try quantRowsCpu(a, src[128 .. 17 * 128], 16, 128);
    defer a.free(shifted);
    try std.testing.expect(!std.mem.eql(u8, ref, shifted));
}

test "flashnext prefill contract: native wave64 logical32 subwave_id and (wa, wn) cover all 8 tiles without collision" {
    var fixed_tiles: [8]u32 = @splat(0);
    var buggy_tiles: [8]u32 = @splat(0);
    for (0..256) |tid| {
        // Wave64 hw wave groups [0..63],[64..127],[128..191],[192..255]; readfirstlane returns wave 0's value.
        const fixed_wave = tid >> 5;
        const fixed_wa = fixed_wave >> 2;
        const fixed_wn = fixed_wave & 3;
        fixed_tiles[fixed_wa * 4 + fixed_wn] += 1;

        const hw_first = (tid / 64) * 64;
        const buggy_wave = hw_first >> 5;
        const buggy_wa = buggy_wave >> 2;
        const buggy_wn = buggy_wave & 3;
        buggy_tiles[buggy_wa * 4 + buggy_wn] += 1;
    }
    for (fixed_tiles) |cnt| try std.testing.expectEqual(@as(u32, 32), cnt);
    var missing_cols: usize = 0;
    for (buggy_tiles) |cnt| if (cnt == 0) {
        missing_cols += 1;
    };
    try std.testing.expectEqual(@as(usize, 4), missing_cols);
}
