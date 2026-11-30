//! Metal pipeline loader and dispatch wrappers for 0-TG GQA 3:1 Inkling 2 Mini tree-verify attention.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const ap = @import("attention_plan.zig");
const df2_tree = @import("../dflash2_tree.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

pub const Pipelines = struct {
    lib: mtl.Library,
    prep_tree: mtl.Pipeline,
    static_kv_conv_prep_tree: mtl.Pipeline,
    attn_tree_gqa: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        var lib = try mtl.Library.fromSource(device, src.tree_attention, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const names = [_][]const u8{
            "tf_ink2_prep_tree",
            "tf_ink2_static_kv_conv_prep_tree",
            "tf_ink2_attn_tree_gqa",
        };
        var pipes: [3]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |p| p.deinit();
        for (names, &pipes) |name, *p| {
            p.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }
        return .{
            .lib = lib,
            .prep_tree = pipes[0],
            .static_kv_conv_prep_tree = pipes[1],
            .attn_tree_gqa = pipes[2],
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.attn_tree_gqa.deinit();
        p.static_kv_conv_prep_tree.deinit();
        p.prep_tree.deinit();
        p.lib.deinit();
        p.* = undefined;
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref, first: usize) void {
    for (refs, first..) |r, slot| e.setBuffer(r.buf, r.off, slot);
}

fn useTargets(e: mtl.ComputeEncoder, kvs: []const [2]mtl.Buffer, usage: usize) void {
    for (kvs) |pair| {
        e.useResource(pair[0], usage);
        if (pair[1].id != pair[0].id) e.useResource(pair[1], usage);
    }
}

/// Multi-segment tree prep: Q/Rel at logical rpos[row], K/V scattered to (base_pos + local_r) % ring.
pub fn prepTree(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    r: ap.Rows,
    tau: bool,
    skip_rel: bool,
    c: ap.Prep,
    rpos: Ref,
    tree_segs: Ref,
    targets: []const ap.KvTarget,
    kv_bufs: []const [2]mtl.Buffer,
    raw: [4]Ref,
    scales: [2]Ref,
    q_out: Ref,
    rel_out: Ref,
) void {
    std.debug.assert(targets.len > 0 and targets.len <= ap.max_kv_targets);
    useTargets(e, kv_bufs, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
    const gflags: u32 = @as(u32, @intFromBool(tau)) | (@as(u32, @intFromBool(skip_rel)) << 1);
    e.setPipeline(p.prep_tree);
    bind(e, &raw, 0);
    bind(e, &scales, 4);
    bind(e, &.{ rpos, tree_segs }, 6);
    e.setBytes(std.mem.sliceAsBytes(targets), 8);
    bind(e, &.{ q_out, rel_out }, 9);
    e.setValue(df2_tree.PrepTreeArgs{
        .heads = r.heads,
        .kv_heads = r.kv_heads,
        .n_segs = @intCast(targets.len),
        .global = gflags,
        .qk_clip = c.qk_clip,
        .rel_clip = c.rel_clip,
        .floor_pos = c.floor,
        .alpha = c.alpha,
        .eps = c.eps,
    }, 11);
    e.dispatchGroups(mtl.Size.of(r.rows, r.heads + 2 * r.kv_heads, 1), mtl.Size.of(32, 1, 1));
}

/// Fused tree static K/V ancestor short-conv + distinct-slot KV write + Q/Rel prep (0 B TG).
pub fn staticKvConvPrepTree(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    r: ap.Rows,
    tau: bool,
    write_rel: bool,
    c: ap.Prep,
    conv_segs: Ref,
    kv_weights: [2]Ref,
    q_raw: Ref,
    rel_raw: Ref,
    scales: [2]Ref,
    rpos: Ref,
    tree_segs: Ref,
    q_out: Ref,
    rel_out: Ref,
    targets: []const ap.KvTarget,
    kv_bufs: []const [2]mtl.Buffer,
) void {
    std.debug.assert(targets.len > 0 and targets.len <= ap.max_kv_targets);
    useTargets(e, kv_bufs, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
    e.setPipeline(p.static_kv_conv_prep_tree);
    bind(e, &.{ conv_segs, kv_weights[0], kv_weights[1], q_raw, rel_raw, scales[0], scales[1], rpos, tree_segs, q_out, rel_out }, 0);
    e.setBytes(std.mem.sliceAsBytes(targets), 11);
    e.setValue(df2_tree.StaticKvConvPrepTreeArgs{
        .heads = r.heads,
        .kv_heads = r.kv_heads,
        .global = @intFromBool(tau),
        .write_rel = @intFromBool(write_rel),
        .n_segs = @intCast(targets.len),
        .qk_clip = c.qk_clip,
        .rel_clip = c.rel_clip,
        .floor_pos = c.floor,
        .alpha = c.alpha,
        .eps = c.eps,
    }, 12);
    e.dispatchGroups(mtl.Size.of(r.heads + 2 * r.kv_heads, targets.len, 1), mtl.Size.of(32, 1, 1));
}

/// Computes the exact active chunk count for tree-verify GQA attention across 1..64 segments.
pub fn treeGridChunks(segs: []const df2_tree.TreeSeg, window: u32, layer_chunk: u32, stride: u32, chunk_max: u32) !u32 {
    var best: u32 = 1;
    const cmax: u32 = if (window == 0) chunk_max else 0;
    for (segs) |seg| {
        for (0..seg.rows) |r| {
            const pos = seg.base_pos + seg.depths[r];
            const layer = ap.Layer{ .window = window, .ring = 1, .chunk = layer_chunk, .tau = window == 0 };
            if (ap.slotsFor(layer, @as(usize, pos) + 1) > stride) return error.Inkling2Partials;
            best = @max(best, ap.rowActiveChunks(pos, window, layer_chunk, stride, cmax));
        }
    }
    return @min(best, stride);
}

/// Exact 0-ULP 0-TG 3:1 GQA tree attention partials across 1..64 segments; feeds tf_ink2_merge unchanged.
pub fn partialsTreeGqa(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    total_rows: u32,
    heads: u32,
    kv_heads: u32,
    window: u32,
    layer_chunk: u32,
    stride: u32,
    decode_chunk_max: u32,
    host_segs: []const df2_tree.TreeSeg,
    tree_segs: Ref,
    targets: []const ap.KvTarget,
    kv_bufs: []const [2]mtl.Buffer,
    q: Ref,
    tab: Ref,
    part_o: Ref,
    part_ml: Ref,
) !void {
    std.debug.assert(targets.len > 0 and targets.len <= ap.max_kv_targets and heads == 3 * kv_heads);
    const grid_chunks = try treeGridChunks(host_segs, window, layer_chunk, stride, decode_chunk_max);
    useTargets(e, kv_bufs, mtl.ResourceUsage.read);
    const scale: f32 = 1.0 / @sqrt(@as(f32, ap.head_dim));
    const cmax: u32 = if (window == 0) decode_chunk_max else 0;
    e.setPipeline(p.attn_tree_gqa);
    bind(e, &.{ q, tab, tree_segs }, 0);
    e.setBytes(std.mem.sliceAsBytes(targets), 3);
    bind(e, &.{ part_o, part_ml }, 4);
    e.setValue(df2_tree.AttnTreeGqaArgs{
        .heads = heads,
        .kv_heads = kv_heads,
        .n_segs = @intCast(targets.len),
        .window = window,
        .chunk = if (window == 0) 0 else layer_chunk,
        .chunks = stride,
        .scale = scale,
        .rows = total_rows,
        .chunk_max = cmax,
    }, 6);
    e.dispatchGroups(mtl.Size.of(total_rows * kv_heads, grid_chunks, 1), mtl.Size.of(ap.gqa3_threads, 1, 1));
}
