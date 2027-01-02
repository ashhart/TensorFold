//! oQh v2 linear and expert dispatch. Routed pairs stay in token / selection order throughout.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const Pipelines = struct {
    linear: mtl.Pipeline,
    act: mtl.Pipeline,
    sum: mtl.Pipeline,
    aux: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.dsv41.oqh, mtl.CompileOptions.mlxPrecise());
        defer lib.deinit();
        const linear = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh", false);
        errdefer linear.deinit();
        const act = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_act", false);
        errdefer act.deinit();
        const sum = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_sum", false);
        errdefer sum.deinit();
        return .{ .linear = linear, .act = act, .sum = sum, .aux = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_aux", false) };
    }

    pub fn deinit(p: *Pipelines) void {
        p.linear.deinit();
        p.act.deinit();
        p.sum.deinit();
        p.aux.deinit();
    }
};

const Args = extern struct { k: u32, n: u32, width: u32, rot: u32, topk: u32, broadcast: u32, shared_sign: u32, fp32: u32 };

pub fn dense(p: ?Pipelines, e: mtl.ComputeEncoder, mat: anytype, in: anytype, out: @TypeOf(in), rows: u32, fp32: bool) !void {
    try project(p orelse return error.OqhPipelinesMissing, e, mat, in, out, rows, fp32, 0, in, in, false);
}

fn project(p: Pipelines, e: mtl.ComputeEncoder, mat: anytype, in: anytype, out: @TypeOf(in), rows: u32, fp32: bool, topk: u32, ids: @TypeOf(in), scores: @TypeOf(in), broadcast: bool) !void {
    if (rows == 0) return;
    if (mat.k == 0 or mat.n == 0 or mat.n % 128 != 0 or mat.rot < 32 or mat.rot > 4096 or !std.math.isPowerOfTwo(mat.rot) or mat.k % mat.rot != 0) return error.BadOqhShape;
    switch (mat.w) {
        16, 20, 24, 48 => {},
        else => return error.BadOqhCode,
    }
    const args: Args = .{ .k = mat.k, .n = mat.n, .width = mat.w, .rot = mat.rot, .topk = topk, .broadcast = @intFromBool(broadcast), .shared_sign = @intFromBool(mat.shared_isign), .fp32 = @intFromBool(fp32) };
    e.setPipeline(p.linear);
    inline for (.{ in, mat.words, mat.rscale, mat.isign, mat.osign, ids, out }, 0..) |b, j| e.setBuffer(b.buf, b.off, j);
    e.setValue(args, 7);
    e.setBuffer(scores.buf, scores.off, 8);
    e.dispatchGroups(mtl.Size.of(mat.n / 128, rows, 1), mtl.Size.of(128, 1, 1));
}

pub fn routed(pipes: ?Pipelines, e: mtl.ComputeEncoder, mats: anytype, in: anytype, ids: @TypeOf(in), scores: @TypeOf(in), act: @TypeOf(in), tmp: @TypeOf(in), out: @TypeOf(in), rows: u32, topk: u32, hidden: u32, inter: u32, limit: f32) !void {
    if (rows == 0) return;
    const p = pipes orelse return error.OqhPipelinesMissing;
    if (topk == 0 or hidden == 0 or hidden % 128 != 0 or inter == 0 or inter > hidden / 2 or mats[0].k != hidden or mats[0].n != 2 * inter or mats[1].k != inter or mats[1].n != hidden or inter % 128 != 0) return error.BadOqhShape;
    const pairs = std.math.mul(u32, rows, topk) catch return error.BadOqhShape;
    try project(p, e, mats[0], in, tmp, pairs, true, topk, ids, scores, true);
    e.barrier();
    e.setPipeline(p.act);
    e.setBuffer(tmp.buf, tmp.off, 0);
    e.setBuffer(act.buf, act.off, 1);
    e.setValue(inter, 2);
    e.setValue(limit, 3);
    e.dispatchGroups(mtl.Size.of(inter / 128, pairs, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
    try project(p, e, mats[1], act, tmp, pairs, false, topk, ids, scores, false);
    e.barrier();
    e.setPipeline(p.sum);
    e.setBuffer(tmp.buf, tmp.off, 0);
    e.setBuffer(out.buf, out.off, 2);
    e.setValue(hidden, 3);
    e.setValue(topk, 4);
    e.dispatchGroups(mtl.Size.of(hidden / 128, rows, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
}

pub fn aux(pipes: ?Pipelines, e: mtl.ComputeEncoder, in: anytype, w: @TypeOf(in), scales: @TypeOf(in), out: @TypeOf(in), rows: u32, groups: u32, k: u32, n: u32) !void {
    const p = pipes orelse return error.OqhPipelinesMissing;
    if (rows == 0 or k == 0 or n == 0 or (groups == 0 and k % 32 != 0)) return error.BadOqhShape;
    e.setPipeline(p.aux);
    inline for (.{ in, w, scales, out }, 0..) |b, j| e.setBuffer(b.buf, b.off, j);
    inline for (.{ k, n, rows, groups }, 4..) |v, j| e.setValue(v, j);
    e.dispatchGroups(mtl.Size.of(n, rows, @max(groups, 1)), mtl.Size.of(32, 1, 1));
}
