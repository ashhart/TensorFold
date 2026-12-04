//! Inkling 2 Mini Metal pipeline loader and dispatch wrappers for 0-TG tree-verify conv and path commit.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const state = @import("state.zig");
const df2_tree = @import("../dflash2_tree.zig");

pub const Ref = state.Ref;

pub const Pipelines = struct {
    lib: mtl.Library,
    stage_conv_static: mtl.Pipeline,
    stage_conv_mlp_partial: mtl.Pipeline,
    stage_conv_attn_partial: mtl.Pipeline,
    conv_dynamic: mtl.Pipeline,
    commit_histories: mtl.Pipeline,
    commit_kv: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        var lib = try mtl.Library.fromSource(device, src.tree_ops, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const names = [_][]const u8{
            "tf_ink2_stage_conv_static_tree",
            "tf_ink2_stage_conv_mlp_partial_tree",
            "tf_ink2_stage_conv_attn_partial_tree",
            "tf_ink2_conv_dynamic_tree",
            "tf_ink2_commit_tree_histories",
            "tf_ink2_commit_tree_kv",
        };
        var pipes: [6]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |p| p.deinit();
        for (names, &pipes) |name, *p| {
            p.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }
        return .{
            .lib = lib,
            .stage_conv_static = pipes[0],
            .stage_conv_mlp_partial = pipes[1],
            .stage_conv_attn_partial = pipes[2],
            .conv_dynamic = pipes[3],
            .commit_histories = pipes[4],
            .commit_kv = pipes[5],
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.commit_kv.deinit();
        p.commit_histories.deinit();
        p.conv_dynamic.deinit();
        p.stage_conv_attn_partial.deinit();
        p.stage_conv_mlp_partial.deinit();
        p.stage_conv_static.deinit();
        p.lib.deinit();
        p.* = undefined;
    }
};

pub fn stageConvStaticTree(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    segs: Ref,
    tree_segs: Ref,
    weight0: Ref,
    weight1: Ref,
    n_segs: usize,
    width: usize,
    pairs: usize,
) void {
    std.debug.assert(pairs == 1 or pairs == 2);
    e.setPipeline(p.stage_conv_static);
    e.setBuffer(segs.buf, segs.off, 0);
    e.setBuffer(tree_segs.buf, tree_segs.off, 1);
    e.setBuffer(weight0.buf, weight0.off, 2);
    e.setBuffer(weight1.buf, weight1.off, 3);
    e.setValue(df2_tree.StageConvStaticTreeArgs{ .width = @intCast(width), .n_segs = @intCast(n_segs), .pairs = @intCast(pairs) }, 4);
    e.dispatchThreads(mtl.Size.of(pairs * width, n_segs, 1), mtl.Size.of(256, 1, 1));
}

pub fn stageConvMlpPartialTree(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    segs: Ref,
    tree_segs: Ref,
    weight: Ref,
    raw_base: Ref,
    partial: Ref,
    p_out: Ref,
    n_segs: usize,
    width: usize,
) void {
    e.setPipeline(p.stage_conv_mlp_partial);
    e.setBuffer(segs.buf, segs.off, 0);
    e.setBuffer(tree_segs.buf, tree_segs.off, 1);
    e.setBuffer(weight.buf, weight.off, 2);
    e.setBuffer(partial.buf, partial.off, 3);
    e.setBuffer(p_out.buf, p_out.off, 4);
    e.setValue(df2_tree.PostConvTreeArgs{
        .raw_base = raw_base.buf.gpuAddress() + raw_base.off,
        .width = @intCast(width),
        .n_segs = @intCast(n_segs),
        .boundary = 0,
    }, 5);
    e.dispatchThreads(mtl.Size.of(width, n_segs, 1), mtl.Size.of(256, 1, 1));
}

pub fn stageConvAttnPartialTree(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    segs: Ref,
    tree_segs: Ref,
    weight: Ref,
    raw_base: Ref,
    p_in: Ref,
    blocks: Ref,
    partial: Ref,
    n_segs: usize,
    width: usize,
    boundary: usize,
) void {
    e.setPipeline(p.stage_conv_attn_partial);
    e.setBuffer(segs.buf, segs.off, 0);
    e.setBuffer(tree_segs.buf, tree_segs.off, 1);
    e.setBuffer(weight.buf, weight.off, 2);
    e.setBuffer(p_in.buf, p_in.off, 3);
    e.setBuffer(blocks.buf, blocks.off, 4);
    e.setBuffer(partial.buf, partial.off, 5);
    e.setValue(df2_tree.PostConvTreeArgs{
        .raw_base = raw_base.buf.gpuAddress() + raw_base.off,
        .width = @intCast(width),
        .n_segs = @intCast(n_segs),
        .boundary = @intCast(boundary),
    }, 6);
    e.dispatchThreads(mtl.Size.of(width, n_segs, 1), mtl.Size.of(256, 1, 1));
}

pub fn convDynamicTree(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    k_segs: Ref,
    k_static_w: Ref,
    k_projection: Ref,
    v_segs: Ref,
    v_static_w: Ref,
    v_projection: Ref,
    tree_segs: Ref,
    n_segs: u32,
    total_rows: u32,
    channels: u32,
) void {
    e.setPipeline(p.conv_dynamic);
    e.setBuffer(k_segs.buf, k_segs.off, 0);
    e.setBuffer(k_static_w.buf, k_static_w.off, 1);
    e.setBuffer(k_projection.buf, k_projection.off, 2);
    e.setBuffer(v_segs.buf, v_segs.off, 3);
    e.setBuffer(v_static_w.buf, v_static_w.off, 4);
    e.setBuffer(v_projection.buf, v_projection.off, 5);
    e.setBuffer(tree_segs.buf, tree_segs.off, 6);
    e.setValue(df2_tree.ConvDynamicTreeArgs{ .n_segs = n_segs, .total_rows = total_rows, .channels = channels }, 7);
    e.dispatchGroups(mtl.Size.of(total_rows, 2, 1), mtl.Size.of(32, 1, 1));
}

pub fn commitTreeHistories(p: *const Pipelines, e: mtl.ComputeEncoder, cache: *const state.Cache, idx: [3]u32) void {
    e.setPipeline(p.commit_histories);
    e.setBuffer(cache.taps, 0, 0);
    e.setBuffer(cache.conv, 0, 1);
    e.setValue(df2_tree.CommitTreeHistoriesArgs{
        .idx0 = idx[0],
        .idx1 = idx[1],
        .idx2 = idx[2],
        .slots = @intCast(cache.visits),
        .tap_rows = 3 + state.window_rows,
    }, 2);
    e.dispatchThreads(mtl.Size.of(cache.visits * 3 * state.conv_row_values, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn commitTreeKv(p: *const Pipelines, e: mtl.ComputeEncoder, cache: *const state.Cache, base_pos: u32, path: []const u32) void {
    std.debug.assert(path.len > 0 and path.len <= df2_tree.max_width and cache.visits <= df2_tree.max_visits);
    var args: df2_tree.CommitTreeKvArgs = .{
        .base_pos = base_pos,
        .path_len = @intCast(path.len),
        .visits = @intCast(cache.visits),
        .kv_width = state.kv_width,
        .path = @splat(0),
        .key_off = @splat(0),
        .val_off = @splat(0),
        .rings = @splat(1),
    };
    for (path, 0..) |r, i| args.path[i] = r;
    for (0..cache.visits) |v| {
        std.debug.assert((cache.key_at[v] & 1) == 0 and (cache.value_at[v] & 1) == 0 and cache.rings[v] < 0x80000000);
        args.key_off[v] = cache.key_at[v] / 2;
        args.val_off[v] = cache.value_at[v] / 2;
        args.rings[v] = @intCast(cache.rings[v]);
    }
    e.setPipeline(p.commit_kv);
    e.setBuffer(cache.kv, 0, 0);
    e.setValue(args, 1);
    e.dispatchThreads(mtl.Size.of(state.kv_width, cache.visits, 2), mtl.Size.of(256, 1, 1));
}
