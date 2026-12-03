//! High-grid decode exact tree post-conv + partial fusion.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const state = @import("state.zig");
const df2_tree = @import("../dflash2_tree.zig");

pub const max_rows: u32 = 64;
pub const max_tree_seg_rows: u32 = df2_tree.max_width;
pub const Ref = state.Ref;

const PostArgs = df2_tree.PostConvTreeArgs;

pub fn canTreePost(seg_rows: []const u32, total_rows: usize, is_ordered: bool) bool {
    if (total_rows == 0 or total_rows > max_rows or seg_rows.len == 0 or is_ordered) return false;
    for (seg_rows) |sr| if (sr == 0 or sr > max_tree_seg_rows) return false;
    return true;
}

pub const Pipelines = struct {
    post_lib: mtl.Library,
    stage_conv_mlp_partial_tree: mtl.Pipeline,
    stage_conv_attn_partial_tree: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const post_lib = try mtl.Library.fromSource(device, src.decode_tree_post_w10, mtl.CompileOptions.mlx());
        errdefer post_lib.deinit();
        const mlp_p = try initPipe(device, post_lib, "tf_ink2_w10_stage_conv_mlp_partial_tree", 32);
        errdefer mlp_p.deinit();
        const attn_p = try initPipe(device, post_lib, "tf_ink2_w10_stage_conv_attn_partial_tree", 32);
        errdefer attn_p.deinit();
        return .{
            .post_lib = post_lib,
            .stage_conv_mlp_partial_tree = mlp_p,
            .stage_conv_attn_partial_tree = attn_p,
        };
    }

    pub fn loadIf(device: mtl.Device, on: bool) !?Pipelines {
        if (!on) return null;
        const p = try load(device);
        std.log.info("inkling2: decode W10 tree post-conv enabled (32-thr high-grid post_conv)", .{});
        return p;
    }

    fn initPipe(device: mtl.Device, lib: mtl.Library, name: [:0]const u8, min_threads: usize) !mtl.Pipeline {
        const p = try mtl.Pipeline.init(device, lib, name, false);
        errdefer p.deinit();
        if (p.maxThreads() < min_threads) return error.Inkling2GlueThreads;
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.stage_conv_attn_partial_tree.deinit();
        p.stage_conv_mlp_partial_tree.deinit();
        p.post_lib.deinit();
        p.* = undefined;
    }

    pub fn encodeStageConvMlpPartialTree(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        segs: Ref,
        tsegs: Ref,
        weight: Ref,
        raw_base: Ref,
        partial: Ref,
        p_out: Ref,
        n_segs: usize,
        width: usize,
    ) void {
        std.debug.assert(n_segs > 0 and width == state.hidden);
        e.setPipeline(p.stage_conv_mlp_partial_tree);
        inline for (.{ segs, tsegs, weight, partial, p_out }, 0..) |ref, idx| e.setBuffer(ref.buf, ref.off, idx);
        e.setValue(PostArgs{ .raw_base = raw_base.buf.gpuAddress() + raw_base.off, .width = @intCast(width), .n_segs = @intCast(n_segs), .boundary = 0 }, 5);
        e.dispatchGroups(mtl.Size.of(width / 32, n_segs, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn encodeStageConvAttnPartialTree(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        segs: Ref,
        tsegs: Ref,
        weight: Ref,
        raw_base: Ref,
        p_in: Ref,
        blocks: Ref,
        partial: Ref,
        n_segs: usize,
        width: usize,
        boundary: usize,
    ) void {
        std.debug.assert(n_segs > 0 and width == state.hidden);
        e.setPipeline(p.stage_conv_attn_partial_tree);
        inline for (.{ segs, tsegs, weight, p_in, blocks, partial }, 0..) |ref, idx| e.setBuffer(ref.buf, ref.off, idx);
        e.setValue(PostArgs{ .raw_base = raw_base.buf.gpuAddress() + raw_base.off, .width = @intCast(width), .n_segs = @intCast(n_segs), .boundary = @intCast(boundary) }, 6);
        e.dispatchGroups(mtl.Size.of(width / 32, n_segs, 1), mtl.Size.of(32, 1, 1));
    }
};
