//! Fused direct static attn-conv + partial + AR (+ ungated norm) prefill pipelines.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");

pub const Ref = @import("inkling2_metal_ref").Ref;
pub const max_rows: u32 = 4096;

pub const Args = extern struct {
    rows: u32,
    sources: u32,
    boundary: u32,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(Args) != 16) @compileError("prefill_conv_res_fuse ABI drift");
}

pub const Pipelines = struct {
    attn_partial_ar_norm: mtl.Pipeline,
    attn_partial_ar: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.prefill_conv_res_fuse, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const attn_partial_ar_norm = try mtl.Pipeline.init(device, lib, "tf_ink2_conv_direct_attn_partial_ar_norm", false);
        errdefer attn_partial_ar_norm.deinit();
        const attn_partial_ar = try mtl.Pipeline.init(device, lib, "tf_ink2_conv_direct_attn_partial_ar", false);
        errdefer attn_partial_ar.deinit();
        if (attn_partial_ar_norm.maxThreads() < 256 or attn_partial_ar.maxThreads() < 256)
            return error.GlueThreads;
        return .{
            .attn_partial_ar_norm = attn_partial_ar_norm,
            .attn_partial_ar = attn_partial_ar,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.attn_partial_ar.deinit();
        p.attn_partial_ar_norm.deinit();
        p.* = undefined;
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, slot| e.setBuffer(r.buf, r.off, slot);
}

pub fn attnPartialArNorm(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    hist: Ref,
    raw: Ref,
    conv_w: Ref,
    p_in: Ref,
    blocks: Ref,
    partial: Ref,
    query: Ref,
    norm_w: Ref,
    norm_out: Ref,
    rows: u32,
    sources_n: u32,
    boundary: u32,
) void {
    std.debug.assert(rows > 0 and rows <= max_rows and sources_n >= 1 and sources_n <= 5);
    e.setPipeline(p.attn_partial_ar_norm);
    bind(e, &.{ hist, raw, conv_w, p_in, blocks, partial, query, norm_w, norm_out });
    e.setValue(Args{ .rows = rows, .sources = sources_n, .boundary = boundary }, 9);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn attnPartialAr(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    hist: Ref,
    raw: Ref,
    conv_w: Ref,
    p_in: Ref,
    blocks: Ref,
    partial: Ref,
    query: Ref,
    ar_out: Ref,
    rows: u32,
    sources_n: u32,
    boundary: u32,
) void {
    std.debug.assert(rows > 0 and rows <= max_rows and sources_n >= 1 and sources_n <= 5);
    e.setPipeline(p.attn_partial_ar);
    bind(e, &.{ hist, raw, conv_w, p_in, blocks, partial, query, ar_out });
    e.setValue(Args{ .rows = rows, .sources = sources_n, .boundary = boundary }, 8);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}
