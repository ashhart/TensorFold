//! Fused 1-pass prefill router (scores + top-8 pick) and vec4 paired gate/up EXL3 input rotation (0-ULP exact).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");

pub const Ref = @import("inkling2_metal_ref").Ref;
pub const max_rows: u32 = 4096;
pub const router_threads: usize = 512;
pub const rotate_threads: usize = 256;
pub const rotate_rows_per_tg: u32 = 32;

pub const RotPairArgs = extern struct {
    rows: u32,
    k: u32,
    signs: u32,
    pad: u32 = 0,
};

pub const RouterFusedArgs = extern struct {
    rows: u32,
};

comptime {
    if (@sizeOf(RotPairArgs) != 16 or @sizeOf(RouterFusedArgs) != 4)
        @compileError("router_prefill ABI drift");
}

pub const Pipelines = struct {
    router_fused: mtl.Pipeline,
    rotate_in_pair: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.router_prefill, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const router_fused = try mtl.Pipeline.init(device, lib, "tf_inkling2_router_fused_8x128", false);
        errdefer router_fused.deinit();
        const rotate_in_pair = try mtl.Pipeline.init(device, lib, "tf_inkling2_rotate_in_pair_vec4", false);
        errdefer rotate_in_pair.deinit();
        if (router_fused.maxThreads() < router_threads or rotate_in_pair.maxThreads() < rotate_threads)
            return error.GlueThreads;
        return .{
            .router_fused = router_fused,
            .rotate_in_pair = rotate_in_pair,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.rotate_in_pair.deinit();
        p.router_fused.deinit();
        p.* = undefined;
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
}

pub fn routerFused(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x: Ref,
    weight: Ref,
    bias: Ref,
    ids: Ref,
    weights: Ref,
    rows: u32,
) void {
    std.debug.assert(rows > 0 and rows <= max_rows);
    e.setPipeline(p.router_fused);
    bind(e, &.{ x, weight, bias, ids, weights });
    e.setValue(RouterFusedArgs{ .rows = rows }, 5);
    e.dispatchGroups(mtl.Size.of((rows + 7) / 8, 1, 1), mtl.Size.of(router_threads, 1, 1));
}

pub fn rotateInPair(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x: Ref,
    su_g: Ref,
    su_u: Ref,
    rot_g: Ref,
    rot_u: Ref,
    rows: u32,
    k: u32,
    signs: bool,
) void {
    std.debug.assert(rows > 0 and rows <= max_rows and k > 0 and k % 128 == 0);
    e.setPipeline(p.rotate_in_pair);
    bind(e, &.{ x, su_g, su_u, rot_g, rot_u });
    e.setValue(RotPairArgs{ .rows = rows, .k = k, .signs = @intFromBool(signs) }, 5);
    e.dispatchGroups(
        mtl.Size.of(k / 128, (rows + rotate_rows_per_tg - 1) / rotate_rows_per_tg, 1),
        mtl.Size.of(rotate_threads, 1, 1),
    );
}

test "router_prefill ABI sizes" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(RotPairArgs));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(RouterFusedArgs));
}
