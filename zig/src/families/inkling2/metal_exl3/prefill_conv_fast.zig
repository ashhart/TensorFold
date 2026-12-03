//! Direct 2D prefill conv and fused static KV conv+prep pipelines.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const state = @import("state.zig");

pub const Ref = state.Ref;

pub const DirectConvArgs = extern struct {
    rows: u32,
    channels: u32,
    boundary: u32,
    pad: u32 = 0,
};

pub const CommitHistArgs = extern struct {
    rows: u32,
    width: u32,
    pairs: u32,
    pad: u32 = 0,
};

pub const Stage2dArgs = extern struct {
    rows: u32,
    width: u32,
    pairs: u32,
    pad: u32 = 0,
};

pub const StaticKvPrepArgs = extern struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    ring: u32,
    global: u32,
    write_rel: u32,
    p0: u32,
    persist_lo: u32,
    swa_stride: u32,
    use_swa: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    qk_clip: f32,
    rel_clip: f32,
    floor_pos: f32,
    alpha: f32,
    eps: f32,
    pad2: f32 = 0,
};

comptime {
    if (@sizeOf(DirectConvArgs) != 16 or @sizeOf(CommitHistArgs) != 16 or @sizeOf(Stage2dArgs) != 16)
        @compileError("prefill_conv_fast ABI drift");
    if (@sizeOf(StaticKvPrepArgs) != 72)
        @compileError("prefill_conv_fast prep ABI drift");
}

/// First key position that must persist in cache.kv for a sliding window chunk; null when rows <= window.
pub fn swaPersistLo(p0: usize, rows: usize, window: usize) ?u32 {
    if (window == 0 or rows <= window) return null;
    const lo = p0 + rows - window;
    if (lo > std.math.maxInt(u32)) return null;
    return @intCast(lo);
}

pub const Pipelines = struct {
    lib: mtl.Library,
    conv_direct_mlp_partial: mtl.Pipeline,
    conv_direct_attn_partial: mtl.Pipeline,
    commit_conv_hist: mtl.Pipeline,
    stage_conv_2d: mtl.Pipeline,
    conv_direct_static_kv_prep: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        var lib = try mtl.Library.fromSource(device, src.prefill_conv_fast, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const names = [_][]const u8{
            "tf_ink2_conv_direct_mlp_partial",
            "tf_ink2_conv_direct_attn_partial",
            "tf_ink2_commit_conv_hist",
            "tf_ink2_stage_conv_2d",
            "tf_ink2_conv_direct_static_kv_prep",
        };
        var pipes: [names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |p| p.deinit();
        for (names, &pipes) |name, *p| {
            p.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }
        return .{
            .lib = lib,
            .conv_direct_mlp_partial = pipes[0],
            .conv_direct_attn_partial = pipes[1],
            .commit_conv_hist = pipes[2],
            .stage_conv_2d = pipes[3],
            .conv_direct_static_kv_prep = pipes[4],
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.conv_direct_static_kv_prep.deinit();
        p.stage_conv_2d.deinit();
        p.commit_conv_hist.deinit();
        p.conv_direct_attn_partial.deinit();
        p.conv_direct_mlp_partial.deinit();
        p.lib.deinit();
        p.* = undefined;
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

pub fn convDirectMlpPartial(p: *const Pipelines, e: mtl.ComputeEncoder, hist: Ref, raw: Ref, weight: Ref, partial: Ref, p_out: Ref, rows: u32, channels: u32) void {
    e.setPipeline(p.conv_direct_mlp_partial);
    bind(e, &.{ hist, raw, weight, partial, p_out });
    e.setValue(DirectConvArgs{ .rows = rows, .channels = channels, .boundary = 0 }, 5);
    e.dispatchThreads(mtl.Size.of(channels, rows, 1), mtl.Size.of(64, 4, 1));
}

pub fn convDirectAttnPartial(p: *const Pipelines, e: mtl.ComputeEncoder, hist: Ref, raw: Ref, weight: Ref, p_in: Ref, blocks: Ref, partial: Ref, rows: u32, channels: u32, boundary: u32) void {
    e.setPipeline(p.conv_direct_attn_partial);
    bind(e, &.{ hist, raw, weight, p_in, blocks, partial });
    e.setValue(DirectConvArgs{ .rows = rows, .channels = channels, .boundary = boundary }, 6);
    e.dispatchThreads(mtl.Size.of(channels, rows, 1), mtl.Size.of(64, 4, 1));
}

pub fn commitConvHist(p: *const Pipelines, e: mtl.ComputeEncoder, hist0: Ref, raw0: Ref, hist1: Ref, raw1: Ref, rows: u32, width: u32, pairs: u32) void {
    std.debug.assert(rows >= 3 and (pairs == 1 or pairs == 2));
    e.setPipeline(p.commit_conv_hist);
    bind(e, &.{ hist0, raw0, hist1, raw1 });
    e.setValue(CommitHistArgs{ .rows = rows, .width = width, .pairs = pairs }, 4);
    e.dispatchThreads(mtl.Size.of(pairs * 3 * width, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn stageConv2d(p: *const Pipelines, e: mtl.ComputeEncoder, hist0: Ref, raw0: Ref, staged0: Ref, hist1: Ref, raw1: Ref, staged1: Ref, rows: u32, width: u32, pairs: u32) void {
    std.debug.assert(rows > 0 and (pairs == 1 or pairs == 2));
    e.setPipeline(p.stage_conv_2d);
    bind(e, &.{ hist0, raw0, staged0, hist1, raw1, staged1 });
    e.setValue(Stage2dArgs{ .rows = rows, .width = width, .pairs = pairs }, 6);
    e.dispatchThreads(mtl.Size.of(pairs * width, rows + 3, 1), mtl.Size.of(64, 4, 1));
}

pub fn convDirectStaticKvPrep(p: *const Pipelines, e: mtl.ComputeEncoder, k_hist: Ref, v_hist: Ref, k_raw: Ref, v_raw: Ref, k_weight: Ref, v_weight: Ref, q_raw: Ref, rel_raw: Ref, q_scale: Ref, rel_scale: Ref, rpos: Ref, q_out: Ref, rel_out: Ref, kc: Ref, vc: Ref, swa_k: Ref, swa_v: Ref, args: StaticKvPrepArgs) void {
    e.setPipeline(p.conv_direct_static_kv_prep);
    bind(e, &.{ k_hist, v_hist, k_raw, v_raw, k_weight, v_weight, q_raw, rel_raw, q_scale, rel_scale, rpos, q_out, rel_out, kc, vc, swa_k, swa_v });
    e.setValue(args, 17);
    e.dispatchGroups(mtl.Size.of(args.rows, args.heads + 2 * args.kv_heads, 1), mtl.Size.of(32, 1, 1));
}
