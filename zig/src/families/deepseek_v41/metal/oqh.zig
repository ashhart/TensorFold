//! oQh v2 linear and expert dispatch. Tiled experts scatter to original slots before reduction.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const Pipelines = struct {
    share_rotation: bool,
    tile_width: u32 = 16,
    wide: mtl.Pipeline,
    tile_min: u32 = 256,
    tiles: mtl.Pipeline,
    tile: mtl.Pipeline,
    dense16_min: u32 = 128,
    dense16: mtl.Pipeline,
    quad_min: u32 = 24,
    quad: mtl.Pipeline,
    rotate_on: bool = true,
    rotate: mtl.Pipeline,
    linear: mtl.Pipeline,
    paired: mtl.Pipeline,
    act: mtl.Pipeline,
    sum: mtl.Pipeline,
    aux: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.dsv41.oqh, mtl.CompileOptions.mlxPrecise());
        defer lib.deinit();
        const wide = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_wide", false);
        errdefer wide.deinit();
        const tiles = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_tiles", false);
        errdefer tiles.deinit();
        const tile = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_tile", false);
        errdefer tile.deinit();
        const dense16 = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_dense16", false);
        errdefer dense16.deinit();
        const quad = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_quad", false);
        errdefer quad.deinit();
        const rotate = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_rotate", false);
        errdefer rotate.deinit();
        const linear = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh", false);
        errdefer linear.deinit();
        const paired = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_pair", false);
        errdefer paired.deinit();
        const act = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_act", false);
        errdefer act.deinit();
        const sum = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_sum", false);
        errdefer sum.deinit();
        return .{ .dense16 = dense16, .wide = wide, .tiles = tiles, .tile = tile, .rotate = rotate, .quad = quad, .share_rotation = linear.maxThreads() >= 256 and paired.maxThreads() >= 256, .linear = linear, .paired = paired, .act = act, .sum = sum, .aux = try mtl.Pipeline.init(device, lib, "tf_dsv41_oqh_aux", false) };
    }

    pub fn deinit(p: *Pipelines) void {
        p.wide.deinit();
        p.tiles.deinit();
        p.tile.deinit();
        p.dense16.deinit();
        p.quad.deinit();
        p.rotate.deinit();
        p.linear.deinit();
        p.paired.deinit();
        p.act.deinit();
        p.sum.deinit();
        p.aux.deinit();
    }
};

const Args = extern struct { k: u32, n: u32, width: u32, rot: u32, topk: u32, broadcast: u32, shared_sign: u32, fp32: u32 };

pub fn dense(p: ?Pipelines, e: mtl.ComputeEncoder, mat: anytype, in: anytype, out: @TypeOf(in), rows: u32, fp32: bool) !void {
    try project(p orelse return error.OqhPipelinesMissing, e, mat, in, out, rows, fp32, 0, in, in, 0, null, 4);
}

// One token exposes few expert pairs; use more independent groups instead of sharing rotations.
pub fn groupThreads(n: u32, pairs: u32, topk: u32, share: bool) u32 {
    if (!share or n % 256 != 0 or (topk != 0 and pairs == topk)) return 128;
    return 256;
}

fn project(p: Pipelines, e: mtl.ComputeEncoder, mat: anytype, in: anytype, out: @TypeOf(in), rows: u32, fp32: bool, topk: u32, ids: @TypeOf(in), scores: @TypeOf(in), broadcast: u32, plan: ?@TypeOf(in), span: u32) !void {
    if (rows == 0) return;
    if (span == 16 and (plan == null or mat.n % 256 != 0)) return error.BadOqhShape;
    if (mat.k == 0 or mat.n == 0 or mat.n % 128 != 0 or mat.rot < 32 or mat.rot > 4096 or !std.math.isPowerOfTwo(mat.rot) or mat.k % mat.rot != 0) return error.BadOqhShape;
    switch (mat.w) {
        16, 20, 24, 48 => {},
        else => return error.BadOqhCode,
    }
    const args: Args = .{ .k = mat.k, .n = mat.n, .width = mat.w, .rot = mat.rot, .topk = topk, .broadcast = broadcast, .shared_sign = @intFromBool(mat.shared_isign), .fp32 = @intFromBool(fp32) };
    const paired = topk == 0 and rows > 1;
    const quad = paired and rows >= p.quad_min and mat.rot <= 1024 and p.quad.maxThreads() >= 256;
    const dense16 = quad and mat.w == 48 and mat.rot == 256 and (mat.n == 32768 or mat.n == 5120) and rows >= p.dense16_min and p.dense16.maxThreads() >= 256;
    e.setPipeline(if (plan != null and span > 4) p.wide else if (plan != null) p.tile else if (dense16) p.dense16 else if (quad) p.quad else if (paired) p.paired else p.linear);
    inline for (.{ in, mat.words, mat.rscale, mat.isign, mat.osign, ids, out }, 0..) |b, j| e.setBuffer(b.buf, b.off, j);
    e.setValue(args, 7);
    e.setBuffer(scores.buf, scores.off, 8);
    if (paired or plan != null) e.setValue(rows, 9);
    if (plan) |v| e.setBuffer(v.buf, v.off, 10);
    const groups = if (plan != null) if (span == 16) @min(rows / 13, (rows + 1152) / 16) else (rows + 1155) / 4 else if (dense16) rows / 16 + @as(u32, @intFromBool(rows % 16 != 0)) else if (quad) rows / 4 + @as(u32, @intFromBool(rows % 4 != 0)) else if (paired) rows / 2 + rows % 2 else rows;
    const threads: u32 = if (plan != null and span > 4) 256 else groupThreads(mat.n, rows, topk, p.share_rotation);
    if (groups > 0) e.dispatchGroups(mtl.Size.of(mat.n / threads, groups, 1), mtl.Size.of(threads, 1, 1));
    if (span == 16) {
        const v = plan.?;
        e.setPipeline(p.tile);
        e.setBuffer(v.buf, v.off + groups * 64, 10);
        e.dispatchGroups(mtl.Size.of(mat.n / 256, @min(1152, (rows + 1155) / 4), 1), mtl.Size.of(256, 1, 1));
    }
}

pub fn routed(pipes: ?Pipelines, e: mtl.ComputeEncoder, mats: anytype, in: anytype, ids: @TypeOf(in), scores: @TypeOf(in), act: @TypeOf(in), tmp: @TypeOf(in), out: @TypeOf(in), rows: u32, topk: u32, hidden: u32, inter: u32, limit: f32, experts: u32) !void {
    if (rows == 0) return;
    const p = pipes orelse return error.OqhPipelinesMissing;
    if (topk == 0 or hidden == 0 or hidden % 128 != 0 or inter == 0 or inter > hidden / 2 or mats[0].k != hidden or mats[0].n != 2 * inter or mats[1].k != inter or mats[1].n != hidden or inter % 128 != 0) return error.BadOqhShape;
    const pairs = try std.math.mul(u32, rows, topk);
    const cache = p.rotate_on and rows >= 8 and mats[0].shared_isign and mats[0].rot <= 1024 and @as(u64, topk) * inter > @as(u64, hidden) and p.rotate.maxThreads() >= 256;
    // The output is dead until the expert sum. Keep the padded plan there across both projections.
    const plan: ?@TypeOf(in) = if (cache and experts <= 384 and rows >= p.tile_min and hidden == 5120 and inter == 2304 and topk == 6 and rows <= 4096 and mats[1].rot <= 1024 and p.tiles.maxThreads() >= 512 and p.tile.maxThreads() >= 256 and out.off % 16 == 0) out else null;
    const span: u32 = if (plan != null and p.tile_width == 16 and mats[1].rot == 256 and mats[0].w != 48 and mats[1].w != 48 and p.wide.maxThreads() >= 256) 16 else 4;
    if (plan) |v| {
        e.setPipeline(p.tiles);
        e.setBuffer(ids.buf, ids.off, 0);
        e.setBuffer(v.buf, v.off, 1);
        e.setValue(pairs, 2);
        e.setValue(span, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(512, 1, 1));
        e.barrier();
    }
    if (cache) {
        const mat = mats[0];
        if (mat.rot < 32 or !std.math.isPowerOfTwo(mat.rot) or hidden % mat.rot != 0) return error.BadOqhShape;
        const args: Args = .{ .k = hidden, .n = mat.n, .width = mat.w, .rot = mat.rot, .topk = topk, .broadcast = 1, .shared_sign = 1, .fp32 = 1 };
        e.setPipeline(p.rotate);
        e.setBuffer(in.buf, in.off, 0);
        e.setBuffer(mat.isign.buf, mat.isign.off, 1);
        e.setBuffer(act.buf, act.off, 2);
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
    }
    try project(p, e, mats[0], if (cache) act else in, tmp, pairs, true, topk, ids, scores, if (cache) 2 else 1, plan, span);
    e.barrier();
    e.setPipeline(p.act);
    e.setBuffer(tmp.buf, tmp.off, 0);
    e.setBuffer(act.buf, act.off, 1);
    e.setValue(inter, 2);
    e.setValue(limit, 3);
    e.dispatchGroups(mtl.Size.of(inter / 128, pairs, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
    try project(p, e, mats[1], act, tmp, pairs, false, topk, ids, scores, 0, plan, span);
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
