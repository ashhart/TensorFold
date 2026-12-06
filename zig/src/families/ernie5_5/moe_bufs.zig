//! The MoE half's device rows for a model's calls (Model.init's, in a file of its own past lean's 600 lines).
const std = @import("std");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const forward = @import("forward.zig");
const Model = @import("model.zig").Model;

/// The MoE half's rows for `rows` rows: every expert's plan, the owners' partials, the shared expert's halves.
pub fn alloc(m: *Model, c: *const Config, rows: usize) !forward.MoeBufs {
    const mo = c.moe;
    const hidden: usize = c.hidden;
    const pairs = rows * mo.topk;
    const items = cuda.grouped.maxItems(pairs, mo.experts, cuda.experts.promptTile(.mxfp4));
    const ones = [2]f32{ 1, 1 };
    return .{
        .logits = try m.buf(rows * 2 * @as(usize, mo.experts) * 4),
        .ids = try m.buf(pairs * 4),
        .wts = try m.buf(pairs * 4),
        .own = try m.buf(pairs * 4),
        .wm = try m.buf(2 * pairs * 4),
        .lat = try m.buf(rows * @as(usize, mo.latent) * 2),
        .up = try m.buf(pairs * @as(usize, mo.inter) * (if (forward.routed_act_fp32) 4 else 2)),
        .y = try m.buf(pairs * @as(usize, mo.latent) * 4),
        .halves = try m.buf(2 * rows * @as(usize, mo.latent) * 4),
        .rsum = try m.buf(rows * @as(usize, mo.latent) * 2),
        .ln = try m.buf(rows * @as(usize, mo.latent) * 2),
        .pair = try m.buf(2 * rows * hidden * 2),
        .sg = try m.buf(rows * @as(usize, mo.inter) * 2),
        .su = try m.buf(rows * @as(usize, mo.inter) * 2),
        .sa = try m.buf(rows * @as(usize, mo.inter) * 2),
        .shalves = try m.buf(2 * rows * hidden * 4),
        .ones = try m.put(std.mem.sliceAsBytes(&ones)),
        .plan = .{ .members = try m.buf(pairs * 4), .items = try m.buf(items * 12), .counts = try m.buf(8), .rank = try m.buf(pairs * 4), .hist = try m.buf((pairs + 1023) / 1024 * mo.experts * 4) },
    };
}
