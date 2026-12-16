//! Metal kernel contract probes, replacement baselines and controls for `tfq5_moe_down_rmsnorm_sum_bf16`.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const mlx_k = @import("mlx_tf_kernels");
const rig_ = @import("rig.zig");
const ref = @import("metal_tfq5_moe_ref.zig");

const c = contract.spec;
const g = contract.gates;

pub const tfq5_opts = mtl.CompileOptions{
    .math_mode = .safe,
    .math_functions = .fast,
    .language = mtl.types.languageVersion(3, 1),
};

const ergo_opts = mtl.CompileOptions{
    .math_mode = .safe,
    .math_functions = .precise,
    .language = mtl.types.languageVersion(3, 1),
};

const split_baseline_name = "tfq5_moe_down_f32 + ergo_expert_rmsnorm_weighted_sum_f32";
const residual_baseline_name = split_baseline_name ++ " storing onto the residual (test-only store)";
const comb_fn = "kernel void ergo_expert_rmsnorm_weighted_sum_f32(";
const comb_store = "dst[c] = bfloat(acc);";
const comb_store_res = "dst[c] = bfloat(float(dst[c]) + acc);";

const Tfq5MoeParams = extern struct {
    rows: u32,
    top_k: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    add_res: u32,
    eps: f32,
};

const ErgoExpertCombineParams = extern struct {
    rows: u32,
    hidden: u32,
    top_k: u32,
    eps: f32,
};

pub const Kind = enum { uniform, mixed, mixed_residual, mixed_residual_bytes, mixed_zero_residual, act_in_clamp };

pub const Mutation = enum {
    none,
    drop_slot_accum,
    drop_cross_lane_rms,
    perturb_baseline_k4096,
    drop_add_res,
    round_before_res,
};

const moe_served = [_]c.Shape{
    .{ .rows = 2, .n = 256, .k = 256 },
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 3, .n = 192, .k = 192 },
    .{ .rows = 4, .n = 320, .k = 256 },
    .{ .rows = 2, .n = 512, .k = 256 },
    .{ .rows = 1, .n = 8192, .k = 128 },
    .{ .rows = 2, .n = 256, .k = 4096 },
};

const act_clamp_served = [_]c.Shape{
    .{ .rows = 2, .n = 256, .k = 256 },
    .{ .rows = 2, .n = 256, .k = 4096 },
};

const moe_tiles = [3]c.Tile{
    .{ .size = 4, .step = 1, .min = 1 },
    .{ .size = 256, .step = 64, .min = 128 },
    .{ .size = 128, .step = 64, .min = 128 },
};

const Inputs = struct {
    w: rig_.Ref,
    sc: rig_.Ref,
    susv: rig_.Ref,
    lut: rig_.Ref,
    rbr: rig_.Ref,
    rbw: rig_.Ref,
    desc: rig_.Ref,
    act: rig_.Ref,
    inds: rig_.Ref,
    wts: rig_.Ref,
    nsc: rig_.Ref,

    fn upload(rig: *rig_.Rig, d: ref.Data) !Inputs {
        return .{
            .w = try rig.input(std.mem.sliceAsBytes(d.words)),
            .sc = try rig.input(std.mem.sliceAsBytes(d.scales)),
            .susv = try rig.input(std.mem.sliceAsBytes(d.su_sv)),
            .lut = try rig.input(std.mem.sliceAsBytes(ref.lut_fp16)),
            .rbr = try rig.input(std.mem.sliceAsBytes(d.rb_rates)),
            .rbw = try rig.input(std.mem.sliceAsBytes(d.rb_woffs)),
            .desc = try rig.input(std.mem.sliceAsBytes(d.descs)),
            .act = try rig.input(std.mem.sliceAsBytes(d.act_in)),
            .inds = try rig.input(std.mem.sliceAsBytes(d.expert_inds)),
            .wts = try rig.input(std.mem.sliceAsBytes(d.expert_weights)),
            .nsc = try rig.input(std.mem.sliceAsBytes(d.norm_scales)),
        };
    }

    fn bindCommon(self: Inputs, e: mtl.ComputeEncoder) void {
        e.setBuffer(self.w.buf, self.w.off, 0);
        e.setBuffer(self.sc.buf, self.sc.off, 1);
        e.setBuffer(self.susv.buf, self.susv.off, 2);
        e.setBuffer(self.lut.buf, self.lut.off, 3);
        e.setBuffer(self.rbr.buf, self.rbr.off, 4);
        e.setBuffer(self.rbw.buf, self.rbw.off, 5);
        e.setBuffer(self.desc.buf, self.desc.off, 6);
        e.setBuffer(self.act.buf, self.act.off, 7);
        e.setBuffer(self.inds.buf, self.inds.off, 8);
    }

    fn dispatchFused(self: Inputs, e: mtl.ComputeEncoder, pipe: mtl.Pipeline, yscr: rig_.Ref, out: rig_.Ref, params: Tfq5MoeParams) void {
        e.setPipeline(pipe);
        self.bindCommon(e);
        e.setBuffer(self.wts.buf, self.wts.off, 9);
        e.setBuffer(self.nsc.buf, self.nsc.off, 10);
        e.setBuffer(yscr.buf, yscr.off, 11);
        e.setBuffer(out.buf, out.off, 12);
        e.setValue(params, 13);
        e.dispatchGroups(mtl.Size.of(1, params.rows, 1), mtl.Size.of(256, 1, 1));
    }
};

fn cfgFor(kind: Kind) ref.Config {
    return switch (kind) {
        .uniform => .{ .top_k = 4, .n_experts = 8, .is_mixed = false, .add_res = false, .rate_x2 = 6 },
        .mixed => .{ .top_k = 8, .n_experts = 12, .is_mixed = true, .add_res = false, .rate_x2 = 0 },
        .mixed_residual, .mixed_residual_bytes => .{ .top_k = 8, .n_experts = 12, .is_mixed = true, .add_res = true, .rate_x2 = 0 },
        .mixed_zero_residual => .{ .top_k = 8, .n_experts = 12, .is_mixed = true, .add_res = true, .rate_x2 = 0, .zero_res = true },
        .act_in_clamp => .{ .top_k = 2, .n_experts = 4, .is_mixed = false, .add_res = false, .rate_x2 = 6, .plant_act_nan = true },
    };
}

/// What a kind is held bit-equal to: the separate kernels, or for a nonzero residual their test-only residual store.
fn baseline(kind: Kind) ?[]const u8 {
    return switch (kind) {
        .uniform, .mixed, .mixed_zero_residual => split_baseline_name,
        .mixed_residual_bytes => residual_baseline_name,
        .mixed_residual, .act_in_clamp => null,
    };
}

pub fn specFor(kind: Kind, mut: Mutation) c.Spec {
    const name: []const u8 = switch (kind) {
        .uniform => switch (mut) {
            .none => "metal mlx_tf tfq5 uniform tfq5_moe_down_rmsnorm_sum_bf16",
            .drop_slot_accum => "control: metal mlx_tf tfq5 uniform tfq5_moe_down_rmsnorm_sum_bf16 drops slot accumulation",
            .drop_cross_lane_rms => "control: metal mlx_tf tfq5 uniform tfq5_moe_down_rmsnorm_sum_bf16 drops cross-lane rms",
            else => unreachable,
        },
        .mixed => switch (mut) {
            .none => "metal mlx_tf tfq5 mixed tfq5_moe_down_rmsnorm_sum_bf16",
            .perturb_baseline_k4096 => "control: metal mlx_tf tfq5 mixed tfq5_moe_down_rmsnorm_sum_bf16 perturbs baseline bit at k4096",
            else => unreachable,
        },
        .mixed_residual => switch (mut) {
            .none => "metal mlx_tf tfq5 mixed residual tfq5_moe_down_rmsnorm_sum_bf16",
            .drop_add_res => "control: metal mlx_tf tfq5 mixed residual tfq5_moe_down_rmsnorm_sum_bf16 drops add_res",
            else => unreachable,
        },
        .mixed_residual_bytes => switch (mut) {
            .none => "metal mlx_tf tfq5 mixed residual bytes tfq5_moe_down_rmsnorm_sum_bf16",
            .drop_add_res => "control: metal mlx_tf tfq5 mixed residual bytes tfq5_moe_down_rmsnorm_sum_bf16 drops add_res",
            .round_before_res => "control: metal mlx_tf tfq5 mixed residual bytes tfq5_moe_down_rmsnorm_sum_bf16 rounds before add_res",
            else => unreachable,
        },
        .mixed_zero_residual => switch (mut) {
            .none => "metal mlx_tf tfq5 mixed zero residual tfq5_moe_down_rmsnorm_sum_bf16",
            .perturb_baseline_k4096 => "control: metal mlx_tf tfq5 mixed zero residual tfq5_moe_down_rmsnorm_sum_bf16 perturbs baseline bit at k4096",
            else => unreachable,
        },
        .act_in_clamp => "metal mlx_tf tfq5 act_in clamp tfq5_moe_down_rmsnorm_sum_bf16",
    };
    return .{
        .name = name,
        .accum = .f32,
        .depth = ref.depth,
        .ops = 24,
        .mids = 1,
        .out = .bf16,
        .in_place = cfgFor(kind).add_res,
        .replaces = baseline(kind),
        .tiles = moe_tiles,
        .served = if (kind == .act_in_clamp) &act_clamp_served else &moe_served,
        .sums = .{ .f16 = 100, .bf16 = 100, .exact = true },
        .known = if (kind == .act_in_clamp) .{
            .gate = .nonfinite,
            .finding = "tfq5_rowblk_dot_fused clamp(vx, -65504, 65504) drops NaN in ACT_IN to a finite half",
        } else null,
    };
}

fn mutatedSource(a: std.mem.Allocator, mut: Mutation) ![]const u8 {
    const base = mlx_k.tfq5;
    if (mut == .none or mut == .perturb_baseline_k4096) return base;
    const Edit = struct { from: []const u8, to: []const u8 };
    const e: Edit = switch (mut) {
        .none, .perturb_baseline_k4096 => unreachable,
        .drop_slot_accum => .{
            .from = "float prev = (slot == 0u) ? 0.0f : acc_buf[c];",
            .to = "float prev = 0.0f;",
        },
        .drop_cross_lane_rms => .{
            .from = "float total_sq = simd_sum(sq_part);",
            .to = "float total_sq = sq_part;",
        },
        .drop_add_res => .{
            .from = "out_row[c] = (P.add_res != 0u) ? bfloat(float(out_row[c]) + next) : bfloat(next);",
            .to = "out_row[c] = bfloat(next);",
        },
        .round_before_res => .{
            .from = "bfloat(float(out_row[c]) + next)",
            .to = "bfloat(float(out_row[c]) + float(bfloat(next)))",
        },
    };
    if (std.mem.indexOf(u8, base, e.from) == null) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, base, e.from, e.to);
}

/// The separate kernels the fused one replaces, and a test-only copy of the combine that stores onto a residual.
pub const Split = struct {
    down: mtl.Pipeline,
    comb: mtl.Pipeline,
    comb_res: mtl.Pipeline,

    pub fn init(a: std.mem.Allocator, device: mtl.Device) !Split {
        const at = std.mem.indexOf(u8, mlx_k.ergo, comb_fn) orelse return error.ControlEditMissing;
        const store = std.mem.indexOfPos(u8, mlx_k.ergo, at, comb_store) orelse return error.ControlEditMissing;
        const src = try std.mem.concat(a, u8, &.{ mlx_k.ergo[0..store], comb_store_res, mlx_k.ergo[store + comb_store.len ..] });
        defer a.free(src);
        const down = try rig_.pipelineWith(device, mlx_k.tfq5, "tfq5_moe_down_f32", tfq5_opts);
        errdefer down.deinit();
        const comb = try rig_.pipelineWith(device, mlx_k.ergo, "ergo_expert_rmsnorm_weighted_sum_f32", ergo_opts);
        errdefer comb.deinit();
        const comb_res = try rig_.pipelineWith(device, src, "ergo_expert_rmsnorm_weighted_sum_f32", ergo_opts);
        return .{ .down = down, .comb = comb, .comb_res = comb_res };
    }

    pub fn deinit(self: Split) void {
        self.comb_res.deinit();
        self.comb.deinit();
        self.down.deinit();
    }
};

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    kind: Kind,
    mut: Mutation,
    pipe: mtl.Pipeline,
    split: ?Split = null,
    v: g.VTable,
    data: ?ref.Data = null,
    tie_buf: ?[]f64 = null,
    split_bytes: ?[]u8 = null,
    ins: Inputs = undefined,
    yscr_ref: rig_.Ref = undefined,
    out_ref: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, mut: Mutation, split: ?Split) !Probe {
        const src = try mutatedSource(a, mut);
        const owned_src = (mut != .none and mut != .perturb_baseline_k4096);
        defer if (owned_src) a.free(src);
        const pipe = try rig_.pipelineWith(device, src, "tfq5_moe_down_rmsnorm_sum_bf16", tfq5_opts);
        errdefer pipe.deinit();
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .kind = kind,
            .mut = mut,
            .pipe = pipe,
            .split = split,
            .v = g.hooks(Probe),
        };
    }

    pub fn drop(self: *Probe) void {
        if (self.data) |d| d.deinit();
        self.data = null;
        if (self.tie_buf) |tb| self.a.free(tb);
        self.tie_buf = null;
        if (self.split_bytes) |sb| self.a.free(sb);
        self.split_bytes = null;
        self.rig.reset();
    }

    pub fn deinit(self: *Probe) void {
        self.drop();
        self.rig.deinit();
        self.pipe.deinit();
    }

    pub fn kernel(self: *Probe) g.Kernel {
        return .{
            .spec = specFor(self.kind, self.mut),
            .ctx = self,
            .vt = &self.v,
            .control = if (self.mut == .none) null else .shapes,
        };
    }

    pub fn prepare(self: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 128 or shape.k < 128) return false;
        if (fill == .stress and shape.k < 512) return false;
        self.drop();
        const d = try ref.Data.init(self.a, shape, cfgFor(self.kind), fill, seed);
        errdefer d.deinit();
        errdefer self.rig.reset();

        self.ins = try Inputs.upload(&self.rig, d);
        self.yscr_ref = try self.rig.scratch(d.shape.rows * 2 * d.shape.n * 4);
        self.out_ref = try self.rig.output(d.outputs() * 2);
        self.data = d;
        return true;
    }

    fn moeParams(d: ref.Data) Tfq5MoeParams {
        return .{
            .rows = @intCast(d.shape.rows),
            .top_k = @intCast(d.cfg.top_k),
            .n = @intCast(d.n_pad),
            .k = @intCast(d.k_pad),
            .orig_n = @intCast(d.shape.n),
            .orig_k = @intCast(d.shape.k),
            .add_res = @intFromBool(d.cfg.add_res),
            .eps = ref.ergo_eps,
        };
    }

    pub fn run(self: *Probe) !void {
        const d = self.data.?;
        if (d.cfg.add_res) {
            @memcpy(self.rig.bytes(self.out_ref, d.outputs() * 2), std.mem.sliceAsBytes(d.out_init));
        } else {
            @memset(self.rig.bytes(self.out_ref, d.outputs() * 2), 0xff);
        }
        const p = self.rig.begin();
        self.ins.dispatchFused(p.e, self.pipe, self.yscr_ref, self.out_ref, moeParams(d));
        try self.rig.finish(p);
    }

    pub fn replaced(self: *Probe) ![]const u8 {
        const d = self.data.?;
        const split = self.split orelse return error.MissingSplitBaseline;
        const onto_res = self.kind == .mixed_residual_bytes;
        const out_bytes = d.outputs() * 2;
        const yf32_bytes = d.shape.rows * d.cfg.top_k * d.shape.n * 4;
        const yf32_buf = try self.rig.device.buffer(yf32_bytes, mtl.ResourceOptions.shared);
        defer yf32_buf.deinit();
        const split_buf = try self.rig.device.buffer(out_bytes, mtl.ResourceOptions.shared);
        defer split_buf.deinit();
        if (onto_res) {
            @memcpy(split_buf.contents()[0..out_bytes], std.mem.sliceAsBytes(d.out_init));
        } else {
            @memset(split_buf.contents()[0..out_bytes], 0xff);
        }

        const moe_p = moeParams(d);
        const comb_p = ErgoExpertCombineParams{
            .rows = @intCast(d.shape.rows),
            .hidden = @intCast(d.shape.n),
            .top_k = @intCast(d.cfg.top_k),
            .eps = ref.ergo_eps,
        };
        const p = self.rig.begin();
        p.e.setPipeline(split.down);
        self.ins.bindCommon(p.e);
        p.e.setBuffer(yf32_buf, 0, 9);
        p.e.setValue(moe_p, 10);
        p.e.dispatchGroups(mtl.Size.of(d.n_pad / 128, d.cfg.top_k, d.shape.rows), mtl.Size.of(256, 1, 1));
        p.e.barrier();
        p.e.setPipeline(if (onto_res) split.comb_res else split.comb);
        p.e.setBuffer(yf32_buf, 0, 0);
        p.e.setBuffer(self.ins.inds.buf, self.ins.inds.off, 1);
        p.e.setBuffer(self.ins.wts.buf, self.ins.wts.off, 2);
        p.e.setBuffer(self.ins.nsc.buf, self.ins.nsc.off, 3);
        p.e.setBuffer(split_buf, 0, 4);
        p.e.setValue(comb_p, 5);
        p.e.dispatchGroups(mtl.Size.of(1, d.shape.rows, 1), mtl.Size.of(256, 1, 1));
        try self.rig.finish(p);

        if (self.split_bytes) |sb| {
            self.a.free(sb);
            self.split_bytes = null;
        }
        const copy = try self.a.dupe(u8, split_buf.contents()[0..out_bytes]);
        if (self.mut == .perturb_baseline_k4096 and d.shape.k == 4096) copy[0] ^= 1;
        self.split_bytes = copy;
        return copy;
    }

    pub fn count(self: *Probe) usize {
        return self.data.?.outputs();
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        const d = self.data.?;
        if (self.tie_buf) |tb| {
            self.a.free(tb);
            self.tie_buf = null;
        }
        const tb = try self.a.alloc(f64, d.outputs());
        errdefer self.a.free(tb);
        try d.reference(want, mag, tb);
        self.tie_buf = tb;
    }

    pub fn bounds(self: *Probe, _: []const f64, _: []const f64, allow: []f64) !void {
        const tb = self.tie_buf orelse return;
        if (tb.len != allow.len) return error.InvalidErrorBound;
        for (allow, tb) |*a, t| a.* += t;
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.data.?.simulate(acc, order, out);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    split: ?Split = null,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .device = device };
        errdefer s.destroy();
        const Entry = struct { kind: Kind, mut: Mutation };
        const entries = [_]Entry{
            .{ .kind = .uniform, .mut = .none },
            .{ .kind = .uniform, .mut = .drop_slot_accum },
            .{ .kind = .uniform, .mut = .drop_cross_lane_rms },
            .{ .kind = .mixed, .mut = .none },
            .{ .kind = .mixed, .mut = .perturb_baseline_k4096 },
            .{ .kind = .mixed_residual, .mut = .none },
            .{ .kind = .mixed_residual, .mut = .drop_add_res },
            .{ .kind = .mixed_residual_bytes, .mut = .none },
            .{ .kind = .mixed_residual_bytes, .mut = .drop_add_res },
            .{ .kind = .mixed_residual_bytes, .mut = .round_before_res },
            .{ .kind = .mixed_zero_residual, .mut = .none },
            .{ .kind = .mixed_zero_residual, .mut = .perturb_baseline_k4096 },
            .{ .kind = .act_in_clamp, .mut = .none },
        };
        for (entries) |en| {
            const sp = specFor(en.kind, en.mut);
            if (only) |needle| if (std.mem.indexOf(u8, sp.name, needle) == null) continue;
            if (s.split == null) s.split = try Split.init(a, device);
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, en.kind, en.mut, s.split);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    /// The registered unmutated probe of a kind, or null when `--only` left it out.
    pub fn probe(self: *Suite, kind: Kind) ?*Probe {
        for (self.probes.items) |cand| if (cand.kind == kind and cand.mut == .none) return cand;
        return null;
    }

    pub fn destroy(self: *Suite) void {
        for (self.probes.items) |p| {
            p.deinit();
            self.a.destroy(p);
        }
        self.probes.deinit(self.a);
        if (self.split) |sp| sp.deinit();
        self.a.destroy(self);
    }
};
