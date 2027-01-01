//! TF_FLASHNEXT_HEAD_MXFP8 CUDA routing: keeps exact BF16 dense head and refuses runtime requantization.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const head = @import("head_mxfp8.zig");
const projection = @import("cuda_projection.zig");
const shards = @import("cuda_head.zig");
const geom = @import("cuda_shape.zig");
const Tensor = core.safetensors.Tensor;

/// The admission model of a CUDA Flash Next shape, as `head.plan` takes it.
pub fn model(comptime S: geom.Shape) head.Model {
    return .{ .qwen4_35b = geom.isQwen4Moe(S), .vocab = S.vocab, .hidden = S.dims };
}

/// A BF16 head's plan, and the rows this rank keeps: the whole head, or its TF_FLASHNEXT_SHARD_HEAD part.
pub const Route = struct { plan: head.Plan, part: Tensor };

/// The plan for the BF16 head `t`, then the engine's own shard expression; runtime re-coding (`on = true`) refuses.
pub fn route(on: bool, m: head.Model, t: Tensor, world: usize, rank: usize) !Route {
    const rows: u64 = if (t.rank == 2) t.dim(0) else 0;
    const cols: u64 = if (t.rank == 2) t.dim(1) else 0;
    const p = head.plan(on, m, .bf16, rows, cols) catch |err| {
        if (!@import("builtin").is_test) std.log.err("{s}", .{head.why(err)});
        return err;
    };
    return .{ .plan = p, .part = if (try shards.enabled()) try shards.shard(t, world, rank) else t };
}

/// The BF16 lm_head as the engine loads it: exact dense load when off, refused when on.
pub fn loadBf16(
    gpa: std.mem.Allocator,
    driver: *const cuda.Driver,
    on: bool,
    m: head.Model,
    t: Tensor,
    world: usize,
    rank: usize,
) !projection.Projection {
    const r = try route(on, m, t, world, rank);
    return projection.dense(gpa, driver, r.part);
}
