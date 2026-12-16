//! TF_FLASHNEXT_HEAD_MXFP8's re-code: a BF16 lm_head as the codes and scales a checkpoint MXFP8 head stores.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const head = @import("head_mxfp8.zig");
const drafter = @import("cuda_mtp_mxfp8.zig");
const projection = @import("cuda_projection.zig");
const shards = @import("cuda_head.zig");
const geom = @import("cuda_shape.zig");
const Tensor = core.safetensors.Tensor;

/// Row-major E4M3 codes [rows * cols] and UE8M0 scales [rows * cols / 32], the layout projection.mxfp8 packs.
pub const Codes = struct {
    codes: []u8,
    scales: []u8,

    pub fn deinit(c: Codes, gpa: std.mem.Allocator) void {
        gpa.free(c.scales);
        gpa.free(c.codes);
    }
};

/// Re-codes BF16 `weights` [rows, cols] by the drafter's no-saturation scale rule; non-finite weights refuse.
pub fn encode(gpa: std.mem.Allocator, weights: []const u8, rows: usize, cols: usize) !Codes {
    if (rows == 0 or cols == 0 or cols % head.k_tile != 0) return error.HeadMxfp8Geometry;
    const n = try std.math.mul(usize, rows, cols);
    if (weights.len != try std.math.mul(usize, n, 2)) return error.HeadMxfp8Geometry;
    for (0..n) |i| {
        const bits = std.mem.readInt(u16, weights[i * 2 ..][0..2], .little);
        if (bits & 0x7f80 == 0x7f80) return error.HeadMxfp8NonFinite;
    }
    const codes = try gpa.alloc(u8, n);
    errdefer gpa.free(codes);
    const scales = try gpa.alloc(u8, n / head.group);
    drafter.encode(weights, rows, cols, codes, scales);
    return .{ .codes = codes, .scales = scales };
}

/// The admission model of a CUDA Flash Next shape, as `head.plan` takes it.
pub fn model(comptime S: geom.Shape) head.Model {
    return .{ .qwen4_35b = geom.isQwen4Moe(S), .vocab = S.vocab, .hidden = S.dims };
}

/// A BF16 head's plan, and the rows this rank keeps: the whole head, or its TF_FLASHNEXT_SHARD_HEAD part.
pub const Route = struct { plan: head.Plan, part: Tensor };

/// The plan for the BF16 head `t`, then the engine's own shard expression; a refused plan logs `head.why`.
pub fn route(on: bool, m: head.Model, t: Tensor, world: usize, rank: usize) !Route {
    const rows: u64 = if (t.rank == 2) t.dim(0) else 0;
    const cols: u64 = if (t.rank == 2) t.dim(1) else 0;
    const p = head.plan(on, m, .bf16, rows, cols) catch |err| {
        if (!@import("builtin").is_test) std.log.err("{s}", .{head.why(err)});
        return err;
    };
    return .{ .plan = p, .part = if (try shards.enabled()) try shards.shard(t, world, rank) else t };
}

/// The two tensors a checkpoint MXFP8 projection stores for these codes: E4M3 `weight` and UE8M0 `weight_scale`.
pub fn planes(c: Codes, rows: usize, cols: usize) struct { w: Tensor, s: Tensor } {
    return .{
        .w = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ rows, cols, 1, 1, 1 }, .bytes = c.codes },
        .s = .{ .dtype = .u8, .rank = 2, .shape = .{ rows, cols / head.group, 1, 1, 1 }, .bytes = c.scales },
    };
}

/// Re-codes BF16 rows and uploads them through projection.mxfp8, the packer a checkpoint MXFP8 head loads through.
pub fn project(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: Tensor) !projection.Projection {
    if (t.rank != 2 or t.dtype != .bf16) return error.HeadMxfp8Geometry;
    const rows = t.dim(0);
    const cols = t.dim(1);
    const c = try encode(gpa, t.bytes, rows, cols);
    defer c.deinit(gpa);
    const p = planes(c, rows, cols);
    const out = try projection.mxfp8(gpa, driver, p.w, p.s);
    const was = (try head.bf16Bytes(rows, cols)) >> 20;
    const now = (try head.mxfp8Bytes(rows, cols)) >> 20;
    const line = "flashnext: {s}=1 re-coded the BF16 lm_head's {d} rows to MXFP8: {d} MiB, not {d}";
    std.log.info(line, .{ head.name, rows, now, was });
    return out;
}

/// The BF16 lm_head as the engine loads it: today's dense head off, the same rows re-coded to MXFP8 under `on`.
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
    if (r.plan != .mxfp8) return projection.dense(gpa, driver, r.part);
    return project(gpa, driver, r.part);
}
