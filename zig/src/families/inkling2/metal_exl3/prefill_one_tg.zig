//! Single-TG register-cached AR, fused AR+RMSNorm, 3-way F32 norm, and wide router prefill pipelines.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");

pub const Ref = @import("inkling2_metal_ref").Ref;
pub const max_rows: u32 = 4096;

pub const ArArgs = extern struct { sources: u32, queries: u32, rows: u32 };
pub const NormArgs = extern struct { rows: u32, roles: u32 };
pub const RouteArgs = extern struct { rows: u32 };

comptime {
    if (@sizeOf(ArArgs) != 12 or @sizeOf(NormArgs) != 8 or @sizeOf(RouteArgs) != 4)
        @compileError("prefill_one_tg ABI drift");
}

pub const Pipelines = struct {
    ar_reg: mtl.Pipeline,
    ar_bf16_reg: mtl.Pipeline,
    ar_bf16_norm_reg: mtl.Pipeline,
    norm_f32_reg: mtl.Pipeline,
    router_scores_wide16: mtl.Pipeline,
    router_scores_8x32: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.prefill_one_tg, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const ar_reg = try mtl.Pipeline.init(device, lib, "tf_inkling2_ar_reg", false);
        errdefer ar_reg.deinit();
        const ar_bf16_reg = try mtl.Pipeline.init(device, lib, "tf_inkling2_ar_bf16_reg", false);
        errdefer ar_bf16_reg.deinit();
        const ar_bf16_norm_reg = try mtl.Pipeline.init(device, lib, "tf_inkling2_ar_bf16_norm_reg", false);
        errdefer ar_bf16_norm_reg.deinit();
        const norm_f32_reg = try mtl.Pipeline.init(device, lib, "tf_inkling2_norm_f32_reg", false);
        errdefer norm_f32_reg.deinit();
        const router_scores_wide16 = try mtl.Pipeline.init(device, lib, "tf_inkling2_router_scores_wide16", false);
        errdefer router_scores_wide16.deinit();
        const router_scores_8x32 = try mtl.Pipeline.init(device, lib, "tf_inkling2_router_scores_8x32", false);
        errdefer router_scores_8x32.deinit();
        if (ar_reg.maxThreads() < 256 or ar_bf16_reg.maxThreads() < 256 or
            ar_bf16_norm_reg.maxThreads() < 256 or norm_f32_reg.maxThreads() < 256 or
            router_scores_wide16.maxThreads() < 256 or router_scores_8x32.maxThreads() < 256)
            return error.GlueThreads;
        return .{
            .ar_reg = ar_reg,
            .ar_bf16_reg = ar_bf16_reg,
            .ar_bf16_norm_reg = ar_bf16_norm_reg,
            .norm_f32_reg = norm_f32_reg,
            .router_scores_wide16 = router_scores_wide16,
            .router_scores_8x32 = router_scores_8x32,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.router_scores_8x32.deinit();
        p.router_scores_wide16.deinit();
        p.norm_f32_reg.deinit();
        p.ar_bf16_norm_reg.deinit();
        p.ar_bf16_reg.deinit();
        p.ar_reg.deinit();
        p.* = undefined;
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
}

pub fn ar(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    blocks: Ref,
    partial: Ref,
    queries: Ref,
    out: Ref,
    sources_n: u32,
    n_queries: u32,
    rows: u32,
    bf16_partial: bool,
) void {
    std.debug.assert(rows > 0 and rows <= max_rows and sources_n >= 1 and sources_n <= 5 and n_queries >= 1 and n_queries <= 3);
    e.setPipeline(if (bf16_partial) p.ar_bf16_reg else p.ar_reg);
    bind(e, &.{ blocks, partial, queries, out });
    e.setValue(ArArgs{ .sources = sources_n, .queries = n_queries, .rows = rows }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn arBf16Norm(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    blocks: Ref,
    partial: Ref,
    queries: Ref,
    nws: [3]Ref,
    outs: [3]Ref,
    sources_n: u32,
    n_queries: u32,
    rows: u32,
) void {
    std.debug.assert(rows > 0 and rows <= max_rows and sources_n >= 1 and sources_n <= 5 and n_queries >= 1 and n_queries <= 3);
    e.setPipeline(p.ar_bf16_norm_reg);
    bind(e, &.{ blocks, partial, queries, nws[0], nws[1], nws[2], outs[0], outs[1], outs[2] });
    e.setValue(ArArgs{ .sources = sources_n, .queries = n_queries, .rows = rows }, 9);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn normF32(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    xs: [3]Ref,
    nws: [3]Ref,
    outs: [3]Ref,
    roles: u32,
    rows: u32,
) void {
    std.debug.assert(rows > 0 and rows <= max_rows and roles >= 1 and roles <= 3);
    e.setPipeline(p.norm_f32_reg);
    bind(e, &.{ xs[0], xs[1], xs[2], nws[0], nws[1], nws[2], outs[0], outs[1], outs[2] });
    e.setValue(NormArgs{ .rows = rows, .roles = roles }, 9);
    e.dispatchGroups(mtl.Size.of(roles, rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn routerScoresWide16(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x: Ref,
    weight: Ref,
    scores: Ref,
    rows: u32,
) void {
    std.debug.assert(rows > 0 and rows <= max_rows);
    e.setPipeline(p.router_scores_8x32);
    bind(e, &.{ x, weight, scores });
    e.setValue(RouteArgs{ .rows = rows }, 3);
    e.dispatchGroups(mtl.Size.of(4, (rows + 7) / 8, 1), mtl.Size.of(256, 1, 1));
}
