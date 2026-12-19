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
const ext = @import("contract_flashnext_prefill_ext.zig");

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
    gdn_wy_out,
    gdn_wy_state,
    qsa_idx_fused,
    qsa_idx_prefill,
    qsa_dense_attn,
    qsa_sparse_attn,
    qsa_sparse_pair,
    qsa_sparse_union8,
    qsa_sparse_union8_fp8,

    pub fn isApprox(k: Kind) bool {
        return switch (k) {
            .exl3_dense, .exl3_w4a8_dense, .exl3_fp8_dense, .gdn_wy_out, .gdn_wy_state, .qsa_dense_attn, .qsa_sparse_attn, .qsa_sparse_pair, .qsa_sparse_union8, .qsa_sparse_union8_fp8 => true,
            else => false,
        };
    }
};

pub const Fault = enum { none, shifted, inf_mismatch };

pub const Reg = struct {
    kind: Kind,
    control: bool = false,
    fault: Fault = .none,

    pub fn activeFault(r: Reg) Fault {
        return if (r.fault != .none) r.fault else if (r.control) .shifted else .none;
    }
};

/// Portable prefill/EXL3 replacements (all RDNA/CDNA GPUs) and their planted gate-3 negative controls.
pub const registrations = [_]Reg{
    .{ .kind = .exl3_rot_group },                                      .{ .kind = .exl3_rot_group, .control = true },
    .{ .kind = .exl3_dense },                                          .{ .kind = .exl3_dense, .control = true },
    .{ .kind = .exl3_dense, .control = true, .fault = .inf_mismatch }, .{ .kind = .exl3_dense_fused },
    .{ .kind = .exl3_dense_fused, .control = true },                   .{ .kind = .exl3_moe_route },
    .{ .kind = .exl3_moe_route, .control = true },                     .{ .kind = .exl3_w4a8_quant },
    .{ .kind = .exl3_w4a8_quant, .control = true },                    .{ .kind = .exl3_fp8_rot },
    .{ .kind = .exl3_fp8_rot, .control = true },
};

/// Opt-in gfx12 WMMA/W4A8/FP8 prefill replacements and their planted gate-3 negative controls.
pub const gfx12_registrations = [_]Reg{
    .{ .kind = .qsa_rope_q16 },          .{ .kind = .qsa_rope_q16, .control = true },
    .{ .kind = .exl3_w4a8_dense },       .{ .kind = .exl3_w4a8_dense, .control = true },
    .{ .kind = .exl3_w4a8_ptw1 },        .{ .kind = .exl3_w4a8_ptw1, .control = true },
    .{ .kind = .exl3_fp8_dense },        .{ .kind = .exl3_fp8_dense, .control = true },
    .{ .kind = .gdn_wy_out },            .{ .kind = .gdn_wy_out, .control = true },
    .{ .kind = .gdn_wy_state },          .{ .kind = .gdn_wy_state, .control = true },
    .{ .kind = .qsa_idx_fused },         .{ .kind = .qsa_idx_fused, .control = true },
    .{ .kind = .qsa_idx_prefill },       .{ .kind = .qsa_idx_prefill, .control = true },
    .{ .kind = .qsa_dense_attn },        .{ .kind = .qsa_dense_attn, .control = true },
    .{ .kind = .qsa_sparse_attn },       .{ .kind = .qsa_sparse_attn, .control = true },
    .{ .kind = .qsa_sparse_pair },       .{ .kind = .qsa_sparse_pair, .control = true },
    .{ .kind = .qsa_sparse_union8 },     .{ .kind = .qsa_sparse_union8, .control = true },
    .{ .kind = .qsa_sparse_union8_fp8 }, .{ .kind = .qsa_sparse_union8_fp8, .control = true },
};

const blocks: c.Tile = .{ .size = 128, .step = 128, .min = 128 };
const rot_shapes = [_]c.Shape{ .{ .rows = 16, .n = 256, .k = 128 }, .{ .rows = 32, .n = 512, .k = 128 } };
const dense_shapes = [_]c.Shape{ .{ .rows = 16, .n = 128, .k = 256 }, .{ .rows = 32, .n = 256, .k = 512 } };
const route_shapes = [_]c.Shape{ .{ .rows = 64, .n = 16, .k = 4 }, .{ .rows = 128, .n = 32, .k = 4 } };
const rope_shapes = [_]c.Shape{ .{ .rows = 16, .n = 4, .k = 128 }, .{ .rows = 32, .n = 4, .k = 256 } };
const wy_shapes = [_]c.Shape{ .{ .rows = 64, .n = 4, .k = 2 }, .{ .rows = 77, .n = 4, .k = 2 } };
const idx_shapes = [_]c.Shape{ .{ .rows = 16, .n = 4, .k = 128 }, .{ .rows = 24, .n = 4, .k = 128 } };
const attn_shapes = [_]c.Shape{ .{ .rows = 16, .n = 16, .k = 256 }, .{ .rows = 24, .n = 16, .k = 384 } };

const exact_rule = "every output matches the replaced baseline bytes; NaN wherever the baseline gives NaN";
const w4a8_why = "opt-in TF_HIP_EXL3_INT8=on: bounded uint8/int8 quantization (rel_l2 <= 0.025 vs FP16)";
const fp8_why = "opt-in TF_HIP_EXL3_FP8=on: per-128-K FP8 E4M3FN quantization (rel_l2 <= 0.04 vs FP16)";
const dense_why = "FP16 WMMA / fdot2 dense prefill vs tf_exl3_linear_k8 (rel_l2 <= 1e-2, class parity)";
const wy_out_why = "opt-in TF_HIP_PREFILL_WMMA=1: chunked WY GDN output vs upstream HIP chain (rel_l2 <= 5e-3)";
const wy_state_why = "opt-in TF_HIP_PREFILL_WMMA=1: chunked WY GDN state vs upstream HIP chain (rel_l2 <= 2e-3)";
const attn_why = "opt-in TF_HIP_PREFILL_WMMA=1: WMMA12 QSA attention vs scalar sparse attention (rel_l2 <= 5e-3)";
const attn_fp8_why = "opt-in TF_HIP_QSA_FP8=1: FP8 E4M3FN union8 vs 16-bit WMMA12 union8 (rel_l2 <= 0.05)";

fn none(_: c.Shape) usize {
    return 0;
}

fn denseDepth(s: c.Shape) usize {
    return s.k + 64;
}

fn label(r: Reg) []const u8 {
    if (r.activeFault() == .inf_mismatch) return "control: tf_exl3_dense_k8 plants +Inf against finite 0 baseline";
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
        .gdn_wy_out => "control: tf_gdn_wy output reads qkv one row late",
        .gdn_wy_state => "control: tf_gdn_wy state reads qkv one row late",
        .qsa_idx_fused => "control: tf_fn_idx_prefill_wmma12 reads q one row late",
        .qsa_idx_prefill => "control: tf_fn_idx_keys_select reads q one row late",
        .qsa_dense_attn => "control: tf_fn_dense_attn_wmma12 reads q one row late",
        .qsa_sparse_attn => "control: tf_fn_sparse_attn_wmma12 reads q one row late",
        .qsa_sparse_pair => "control: tf_fn_sparse_pair_wmma12 reads q one row late",
        .qsa_sparse_union8 => "control: tf_fn_sparse_union8_wmma12 reads q one row late",
        .qsa_sparse_union8_fp8 => "control: tf_fn_sparse_union8_wmma12_fp8 reads q one row late",
    };
    return switch (r.kind) {
        .exl3_rot_group => "hip exl3_prefill tf_exl3_rot_in_group (replaces tf_exl3_rot_in)",
        .exl3_dense => "hip exl3_prefill tf_exl3_dense_k8 (approx vs tf_exl3_linear_k8)",
        .exl3_dense_fused => "hip exl3_dense_fused tf_exl3_dense_fused_k8 (replaces dense + residual add)",
        .exl3_moe_route => "hip exl3_w4a8 3-pass route (replaces tf_exl3_moe_route)",
        .exl3_w4a8_quant => "hip exl3_w4a8 tf_exl3_w4a8_quant_rows (replaces host int8 quant)",
        .exl3_fp8_rot => "hip exl3_dense_fp8 tf_exl3_rot_in_group_fp8 (replaces rot_in + quant_xh_group)",
        .qsa_rope_q16 => "hip flashnext tf_fn_qk_rope_q16_bf16 (replaces tf_qk_rope + cast)",
        .exl3_w4a8_dense => "hip exl3_w4a8 tf_exl3_w4a8_dense_k8 (opt-in TF_HIP_EXL3_INT8=on)",
        .exl3_w4a8_ptw1 => "hip exl3_w4a8_ptw1 tf_exl3_w4a8_ptw1_dense_k8 (replaces tf_exl3_w4a8_dense_k8)",
        .exl3_fp8_dense => "hip exl3_dense_fp8 tf_exl3_dense_fp8_k8 (opt-in TF_HIP_EXL3_FP8=on)",
        .gdn_wy_out => "hip gdn_wy prefill output (opt-in TF_HIP_PREFILL_WMMA=1)",
        .gdn_wy_state => "hip gdn_wy prefill state (opt-in TF_HIP_PREFILL_WMMA=1)",
        .qsa_idx_fused => "hip flashnext tf_fn_idx_prefill_wmma12 (replaces idx_scores + idx_select)",
        .qsa_idx_prefill => "hip flashnext tf_fn_idx_keys + select (replaces idx_prefill_wmma12)",
        .qsa_dense_attn => "hip flashnext tf_fn_dense_attn_wmma12 (opt-in TF_HIP_PREFILL_WMMA=1)",
        .qsa_sparse_attn => "hip flashnext tf_fn_sparse_attn_wmma12 (opt-in TF_HIP_PREFILL_WMMA=1)",
        .qsa_sparse_pair => "hip flashnext tf_fn_sparse_pair_wmma12 (opt-in TF_HIP_PREFILL_WMMA=1)",
        .qsa_sparse_union8 => "hip flashnext tf_fn_sparse_union8_wmma12 (opt-in TF_HIP_PREFILL_WMMA=1)",
        .qsa_sparse_union8_fp8 => "hip flashnext tf_fn_sparse_union8_wmma12_fp8 (opt-in TF_HIP_QSA_FP8=1)",
    };
}

fn exactSpec(r: Reg, served: []const c.Shape, tiles: [3]c.Tile, rep: []const u8) c.Spec {
    return .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .tiles = tiles, .served = served, .replaces = rep, .nan = .{ .stated = exact_rule } };
}

fn approxSpec(r: Reg, served: []const c.Shape, tiles: [3]c.Tile, depth_fn: *const fn (c.Shape) usize, why: []const u8) c.Spec {
    // Approximate rel_l2 + class-parity check; scalar/exact baseline contracts test fp32 sums separately.
    return .{ .name = label(r), .accum = .none, .depth = depth_fn, .out = .raw, .tiles = tiles, .served = served, .nan = .{ .stated = why }, .sums = .{ .f16 = 0, .bf16 = 0, .why = why, .exact = false } };
}

pub fn spec(r: Reg) c.Spec {
    const t16: [3]c.Tile = .{ .{ .size = 16 }, blocks, blocks };
    const no_t: [3]c.Tile = .{ .{}, .{}, .{} };
    return switch (r.kind) {
        .exl3_rot_group => exactSpec(r, &rot_shapes, t16, "tf_exl3_rot_in"),
        .exl3_dense => approxSpec(r, &dense_shapes, t16, denseDepth, dense_why),
        .exl3_dense_fused => exactSpec(r, &dense_shapes, t16, "tf_exl3_dense_k8 + residual add"),
        .exl3_moe_route => exactSpec(r, &route_shapes, .{ .{ .size = 64 }, .{ .size = 16, .step = 16, .min = 16 }, .{ .size = 4 } }, "tf_exl3_moe_route"),
        .exl3_w4a8_quant => exactSpec(r, &rot_shapes, t16, "host per-row int8 quantization"),
        .exl3_fp8_rot => exactSpec(r, &rot_shapes, t16, "tf_exl3_rot_in + tf_exl3_quant_xh_group_fp8"),
        .qsa_rope_q16 => exactSpec(r, &rope_shapes, .{ .{ .size = 16 }, .{ .size = 4, .step = 4, .min = 4 }, blocks }, "tf_qk_rope + f32->bf16 cast"),
        .exl3_w4a8_dense => approxSpec(r, &dense_shapes, t16, denseDepth, w4a8_why),
        .exl3_w4a8_ptw1 => exactSpec(r, &dense_shapes, t16, "tf_exl3_w4a8_dense_k8"),
        .exl3_fp8_dense => approxSpec(r, &dense_shapes, t16, denseDepth, fp8_why),
        .gdn_wy_out => approxSpec(r, &wy_shapes, no_t, none, wy_out_why),
        .gdn_wy_state => approxSpec(r, &wy_shapes, no_t, none, wy_state_why),
        .qsa_idx_fused => exactSpec(r, &idx_shapes, no_t, "tf_fn_idx_scores + tf_fn_idx_select"),
        .qsa_idx_prefill => exactSpec(r, &idx_shapes, no_t, "tf_fn_idx_prefill_wmma12_bf16"),
        .qsa_dense_attn => approxSpec(r, &attn_shapes, no_t, none, attn_why),
        .qsa_sparse_attn => approxSpec(r, &attn_shapes, no_t, none, attn_why),
        .qsa_sparse_pair => approxSpec(r, &attn_shapes, no_t, none, attn_why),
        .qsa_sparse_union8 => approxSpec(r, &attn_shapes, no_t, none, attn_why),
        .qsa_sparse_union8_fp8 => approxSpec(r, &attn_shapes, no_t, none, attn_fp8_why),
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    l: *const hip.Launcher,
    reg: Reg,
    shape: c.Shape = undefined,
    in: [12]u64 = @splat(0),
    scratch: [16]u64 = @splat(0),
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
        const vt = if (self.reg.kind.isApprox()) &vt_approx else &vt_replace;
        return .{ .spec = spec(self.reg), .ctx = self, .vt = vt, .control = if (self.reg.activeFault() != .none) .shapes else null };
    }

    const vt_replace = blk: {
        var v = g.hooks(Case);
        v.simulate = null;
        break :blk v;
    };
    const vt_approx = blk: {
        var v = g.hooks(Case);
        v.simulate = null;
        v.replaced = null;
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
        const extra: usize = @intFromBool(self.reg.activeFault() == .shifted);
        self.ref_out = 0;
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
            else => return ext.prepare(self, shape, fill, rng),
        }
        return true;
    }

    pub fn run(self: *Case) !void {
        const st = self.rig.s.handle;
        const s = self.shape;
        const fault: u64 = @intFromBool(self.reg.activeFault() == .shifted);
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
            else => try ext.run(self),
        }
        if (self.reg.activeFault() == .inf_mismatch and self.out_bytes >= 4) {
            var z: [4]u8 = undefined;
            var inf: [4]u8 = undefined;
            std.mem.writeInt(u32, &z, @bitCast(@as(f32, 0.0)), .little);
            std.mem.writeInt(u32, &inf, @bitCast(std.math.inf(f32)), .little);
            try self.rig.put(self.ref_out, &z);
            try self.rig.put(self.got_out, &inf);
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

    pub fn replaced(self: *Case) ![]const u8 {
        if (self.host_ref.len > 0) return self.host_ref;
        if (self.ref_out == 0) return error.Invalid;
        return self.rig.bytes(self.ref_out, self.out_bytes);
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const ref = if (self.host_ref.len > 0) self.host_ref else try self.arena.allocator().dupe(u8, try self.rig.bytes(self.ref_out, self.out_bytes));
        const got = try self.rig.bytes(self.got_out, self.out_bytes);
        if (self.reg.kind.isApprox()) {
            const elem: c.Elem = if (self.reg.kind == .gdn_wy_out) .bf16 else .f32;
            const lim: f64 = switch (self.reg.kind) {
                .exl3_dense => 1e-2,
                .exl3_w4a8_dense => 0.025,
                .exl3_fp8_dense => 0.04,
                .gdn_wy_out, .qsa_dense_attn, .qsa_sparse_attn, .qsa_sparse_pair, .qsa_sparse_union8 => 5e-3,
                .gdn_wy_state => 2e-3,
                .qsa_sparse_union8_fp8 => 0.05,
                else => unreachable,
            };
            return checkRelL2Elem(elem, ref, got, lim, &self.msg);
        }
        if (std.mem.eql(u8, ref, got)) return null;
        for (ref, got, 0..) |a, b, i| if (a != b) return try std.fmt.bufPrint(&self.msg, "byte {d} differs: got 0x{x:0>2}, ref 0x{x:0>2}", .{ i, b, a });
        return null;
    }
};

pub fn checkRelL2Elem(elem: c.Elem, ref: []const u8, got: []const u8, lim: f64, msg: *[192]u8) !?[]const u8 {
    const stride = c.size(elem);
    if (ref.len != got.len or ref.len % stride != 0) return try std.fmt.bufPrint(msg, "byte length mismatch: got {d}, ref {d}", .{ got.len, ref.len });
    const n = ref.len / stride;
    var d2: f64 = 0;
    var r2: f64 = 0;
    var worst: f64 = 0;
    for (0..n) |i| {
        const a = c.read(elem, ref, i);
        const b = c.read(elem, got, i);
        const ca = c.classOf(a);
        const cb = c.classOf(b);
        if (ca != cb) return try std.fmt.bufPrint(msg, "class mismatch at {d}: got {t}, ref {t}", .{ i, cb, ca });
        if (ca != .finite) continue;
        const diff = b - a;
        d2 += diff * diff;
        r2 += a * a;
        worst = @max(worst, @abs(diff));
    }
    if (!std.math.isFinite(d2) or !std.math.isFinite(r2)) return try std.fmt.bufPrint(msg, "non-finite norm: d2={e:.4}, r2={e:.4}", .{ d2, r2 });
    const rel = if (r2 > 0) @sqrt(d2 / r2) else @sqrt(d2);
    if (!std.math.isFinite(rel) or !(rel <= lim)) return try std.fmt.bufPrint(msg, "rel_l2 {e:.4} exceeds {e:.4} (max_abs={e:.3})", .{ rel, lim, worst });
    return null;
}

pub fn quantRowsCpu(a: std.mem.Allocator, src: []const u16, rows: usize, n: usize) ![]u8 {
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

test {
    _ = @import("contract_flashnext_prefill_test.zig");
}
