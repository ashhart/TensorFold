//! The opt-in grouped FP16 MMA TFQ3 routed MoE (TF_FLASHNEXT_TFQ3_MMA) under the CUDA contract: all six entry points.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_tfq3_mma_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const mma = cuda.tfq3.moe_mma;

/// An entry point at its tile; `drop` is the control whose plan omits each full tile's last pair.
pub const Entry = struct { kind: ref.Kind, tile: mma.Tile, drop: bool = false };

pub const entries = [_]Entry{
    .{ .kind = .gate_up, .tile = .m16 },               .{ .kind = .gate_up, .tile = .m32 },            .{ .kind = .gate_up, .tile = .m64 },
    .{ .kind = .down, .tile = .m16 },                  .{ .kind = .down, .tile = .m32 },               .{ .kind = .down, .tile = .m64 },
    .{ .kind = .gate_up, .tile = .m16, .drop = true }, .{ .kind = .down, .tile = .m16, .drop = true },
};

const gate_up_rule = "a NaN or infinite X_rot value makes every act_rot value of its row's pairs non-finite; other routed pairs stay finite; skip-id and unowned pairs are never written";
const down_rule = "a NaN or infinite act_rot value makes every output of its pair non-finite; other routed pairs stay finite; skip-id and unowned pairs are never written";

/// Flash Next's 2560 x 640 layer at the rows tileFor gives each tile: BM=16 to 256 rows, BM=32 to 2047, BM=64 above.
fn served(kind: ref.Kind, tile: mma.Tile) []const c.Shape {
    return switch (kind) {
        inline else => |k| switch (tile) {
            .m16 => flashNext(k, &.{ 1, 16, 256 }),
            .m32 => flashNext(k, &.{ 257, 1024 }),
            .m64 => flashNext(k, &.{2048}),
        },
    };
}

fn flashNext(comptime kind: ref.Kind, comptime rows: []const usize) []const c.Shape {
    const out = comptime blk: {
        var list: [rows.len]c.Shape = undefined;
        for (&list, rows) |*s, r| s.* = if (kind == .gate_up) .{ .rows = r, .n = 640, .k = 2560 } else .{ .rows = r, .n = 2560, .k = 640 };
        break :blk list;
    };
    return &out;
}

pub fn name(e: Entry) []const u8 {
    if (e.drop) return if (e.kind == .gate_up) "control: tfq3 moe mma gate+up BM=16, a plan dropping each full tile's last pair" else "control: tfq3 moe mma down BM=16, a plan dropping each full tile's last pair";
    return switch (e.kind) {
        .gate_up => switch (e.tile) {
            .m16 => "cuda tfq3 moe mma gate+up tf_tfq3_moe_gu_swiglu_mma16 (opt-in TF_FLASHNEXT_TFQ3_MMA; FP16 inputs, FP32 sums)",
            .m32 => "cuda tfq3 moe mma gate+up tf_tfq3_moe_gu_swiglu_mma32 (opt-in TF_FLASHNEXT_TFQ3_MMA; FP16 inputs, FP32 sums)",
            .m64 => "cuda tfq3 moe mma gate+up tf_tfq3_moe_gu_swiglu_mma64 (opt-in TF_FLASHNEXT_TFQ3_MMA; FP16 inputs, FP32 sums)",
        },
        .down => switch (e.tile) {
            .m16 => "cuda tfq3 moe mma down tf_tfq3_moe_down_mma16 (opt-in TF_FLASHNEXT_TFQ3_MMA; FP16 inputs, FP32 sums)",
            .m32 => "cuda tfq3 moe mma down tf_tfq3_moe_down_mma32 (opt-in TF_FLASHNEXT_TFQ3_MMA; FP16 inputs, FP32 sums)",
            .m64 => "cuda tfq3 moe mma down tf_tfq3_moe_down_mma64 (opt-in TF_FLASHNEXT_TFQ3_MMA; FP16 inputs, FP32 sums)",
        },
    };
}

/// No `replaces`: the opt-in reorders the scalar kernels' sums, so it meets FP64 intervals, not their bytes.
pub fn spec(e: Entry) c.Spec {
    const bm: usize = @backingInt(e.tile);
    const edge: c.Tile = .{ .size = 128, .step = 128, .min = 128 };
    return .{
        .name = name(e),
        .accum = .f32,
        .depth = ref.depth,
        .ops = 1,
        .out = if (e.kind == .gate_up) .f16 else .f32,
        .nan = .{ .stated = if (e.kind == .gate_up) gate_up_rule else down_rule },
        .tiles = .{ .{ .size = bm }, edge, edge },
        .served = served(e.kind, e.tile),
    };
}

/// One entry point's launch on its own: the mixed 3/4/5-bit experts, a host plan, FP16 inputs, poisoned outputs.
pub const Case = struct {
    rig: rig_.Rig,
    entry: Entry,
    fns: *const mma.Kernels,
    model: ref.Model,
    in: [8]u64 = @splat(0), // words, scales, metas, tables, X_rot or act_rot, items, counts, members
    out: u64 = 0,
    msg: [256]u8 = undefined,

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.drop) .shapes else null };
    }

    pub fn deinit(self: *Case) void {
        self.model.deinit();
        self.rig.deinit();
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        const m = &self.model;
        if (!try m.prepare(shape, fill, seed)) return false;
        const mixed = &m.w.mixed.?;
        self.in = .{
            try self.rig.input(std.mem.sliceAsBytes(mixed.words)),
            try self.rig.input(std.mem.sliceAsBytes(mixed.scales)),
            try self.rig.input(std.mem.asBytes(&mixed.metas)),
            try self.rig.input(&m.w.tables),
            try self.rig.input(std.mem.sliceAsBytes(m.x)),
            try self.rig.input(std.mem.sliceAsBytes(m.items)),
            try self.rig.input(std.mem.asBytes(&m.counts)),
            try self.rig.input(std.mem.sliceAsBytes(m.members)),
        };
        self.out = try self.rig.output(m.outBytes());
        return true;
    }

    /// The served call's arguments: act_mode 1 with no clamp, the skip id, FP32 rows from down.
    pub fn run(self: *Case) !void {
        const m = &self.model;
        const layer: cuda.tfq3.MoeLayer = .{ .weights = self.in[0], .scales = self.in[1], .metas = self.in[2], .tables = self.in[3], .experts = ref.experts, .dims = m.dims, .inter = m.inter };
        const plan: cuda.grouped.Plan = .{ .members = self.in[7], .items = self.in[5], .counts = self.in[6], .rank = 0, .hist = 0 };
        switch (m.kind) {
            .gate_up => try self.fns.launchGateUp(self.entry.tile, self.rig.s, layer, self.in[4], plan, m.max_items, self.out, m.stride, ref.skip, 0.0, 1),
            .down => try self.fns.launchDown(self.entry.tile, self.rig.s, layer, self.in[4], plan, m.max_items, self.out, m.stride, m.stride, ref.skip, true),
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return self.model.outputs();
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        return self.model.reference(want, mag);
    }

    pub fn bounds(self: *Case, want: []const f64, _: []const f64, allow: []f64) !void {
        return self.model.bounds(want, allow);
    }

    pub fn intervals(self: *Case, low: []f64, high: []f64) !void {
        return self.model.intervals(low, high);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.model.simulate(acc, order, out);
    }

    /// Gate 1: the stated rule; gate 3: every routed output inside its FP64 interval, unrouted bytes still poison.
    pub fn check(self: *Case, at: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        return self.model.verify(out, at == .nonfinite, &self.msg);
    }
};

/// The six entry points, then the two planted plan controls; the decoded weights are shared and rebuilt per shape.
pub const Set = struct {
    gpa: std.mem.Allocator,
    mod: cuda.Module,
    fns: mma.Kernels,
    weights: ref.Weights,
    cases: [entries.len]Case,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.gpa = gpu.gpa;
        set.mod = try cuda.Module.load(gpu.d, cuda.kernels.tfq3_moe);
        errdefer set.mod.unload();
        set.fns = try mma.Kernels.resolve(set.mod);
        set.weights = try ref.Weights.init(gpu.gpa);
        errdefer set.weights.deinit();
        for (&set.cases, entries) |*x, e| x.* = .{
            .rig = .{ .gpu = gpu, .s = s },
            .entry = e,
            .fns = &set.fns,
            .model = .{ .a = gpu.gpa, .kind = e.kind, .tile = @backingInt(e.tile), .drop = e.drop, .w = &set.weights },
        };
        errdefer for (&set.cases) |*x| x.deinit();
        for (&set.cases) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.cases) |*x| x.deinit();
        set.weights.deinit();
        set.mod.unload();
        set.gpa.destroy(set);
    }
};
