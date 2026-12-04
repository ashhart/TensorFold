//! Inkling 2 Mini Metal pipelines and encoders for bitwise-exact small-kernel fusions.
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");
pub const plan = @import("../small_fuse_plan.zig");
const Ref = @import("inkling2_metal_ref").Ref;

pub const Flags = plan.Flags;
pub const max_rows = plan.max_rows;
pub const max_group_pairs = plan.max_group_pairs;

pub const Pipelines = struct {
    stage_conv_mlp_partial: ?mtl.Pipeline = null,
    stage_conv_attn_partial: ?mtl.Pipeline = null,
    conv_static_mlp_partial: ?mtl.Pipeline = null,
    conv_static_attn_partial: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device, flags: Flags) !Pipelines {
        return loadSources(device, sources.small_fuse_post, flags);
    }

    pub fn loadSources(device: mtl.Device, post_text: []const u8, flags: Flags) !Pipelines {
        var out: Pipelines = .{};
        errdefer out.deinit();
        if (flags.wantsPostLib()) {
            const lib = try mtl.Library.fromSource(device, post_text, mtl.CompileOptions.mlx());
            defer lib.deinit();
            if (flags.mlp_post) {
                out.stage_conv_mlp_partial = try mtl.Pipeline.init(device, lib, "tf_ink2_stage_conv_mlp_partial", false);
                out.stage_conv_attn_partial = try mtl.Pipeline.init(device, lib, "tf_ink2_stage_conv_attn_partial", false);
                out.conv_static_mlp_partial = try mtl.Pipeline.init(device, lib, "tf_ink2_conv_static_mlp_partial", false);
                out.conv_static_attn_partial = try mtl.Pipeline.init(device, lib, "tf_ink2_conv_static_attn_partial", false);
            }
        }
        return out;
    }

    pub fn deinit(p: *Pipelines) void {
        inline for (.{
            "stage_conv_mlp_partial", "stage_conv_attn_partial", "conv_static_mlp_partial", "conv_static_attn_partial",
        }) |name| {
            if (@field(p, name)) |pipe| pipe.deinit();
        }
        p.* = undefined;
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
}

pub fn stageConvMlpPartial(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    segs: Ref,
    weight: Ref,
    raw_base: Ref,
    partial: Ref,
    p_out: Ref,
    n_segs: usize,
    width: usize,
) void {
    e.setPipeline(p.stage_conv_mlp_partial.?);
    bind(e, &.{ segs, weight, partial, p_out });
    e.setValue(plan.PostConvSegsArgs{
        .raw_base = raw_base.buf.gpuAddress() + raw_base.off,
        .width = @intCast(width),
        .n_segs = @intCast(n_segs),
        .boundary = 0,
    }, 4);
    e.dispatchThreads(mtl.Size.of(width, n_segs, 1), mtl.Size.of(256, 1, 1));
}

pub fn stageConvAttnPartial(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    segs: Ref,
    weight: Ref,
    raw_base: Ref,
    p_in: Ref,
    blocks: Ref,
    partial: Ref,
    n_segs: usize,
    width: usize,
    boundary: usize,
) void {
    e.setPipeline(p.stage_conv_attn_partial.?);
    bind(e, &.{ segs, weight, p_in, blocks, partial });
    e.setValue(plan.PostConvSegsArgs{
        .raw_base = raw_base.buf.gpuAddress() + raw_base.off,
        .width = @intCast(width),
        .n_segs = @intCast(n_segs),
        .boundary = @intCast(boundary),
    }, 5);
    e.dispatchThreads(mtl.Size.of(width, n_segs, 1), mtl.Size.of(256, 1, 1));
}

pub fn convStaticMlpPartial(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    taps: Ref,
    weight: Ref,
    partial: Ref,
    p_out: Ref,
    rows: u32,
    channels: u32,
) void {
    e.setPipeline(p.conv_static_mlp_partial.?);
    bind(e, &.{ taps, weight, partial, p_out });
    e.setValue(plan.PostConvStaticArgs{ .rows = rows, .channels = channels, .boundary = 0 }, 4);
    e.dispatchThreads(mtl.Size.of(channels, rows, 1), mtl.Size.of(32, 1, 1));
}

pub fn convStaticAttnPartial(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    taps: Ref,
    weight: Ref,
    p_in: Ref,
    blocks: Ref,
    partial: Ref,
    rows: u32,
    channels: u32,
    boundary: u32,
) void {
    e.setPipeline(p.conv_static_attn_partial.?);
    bind(e, &.{ taps, weight, p_in, blocks, partial });
    e.setValue(plan.PostConvStaticArgs{ .rows = rows, .channels = channels, .boundary = boundary }, 5);
    e.dispatchThreads(mtl.Size.of(channels, rows, 1), mtl.Size.of(32, 1, 1));
}
