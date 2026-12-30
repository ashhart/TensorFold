//! Qwen3.8-27B-class on Metal priced by serve's own startup charge (qwen27Budget), read once and charged per candidate.
const std = @import("std");
const core = @import("tensorfold");
const fit_contract = core.fit_contract;
const reserve = @import("qwen27_reserve.zig");
const memory = core.qwen27.prompt_memory;

const Quote = struct {
    start: reserve.Start,
    weights: u64,

    fn extra(ctx: *const anyopaque, context: u32, streams: u32) error{MemoryAccountingOverflow}!u64 {
        const q: *const Quote = @ptrCast(@alignCast(ctx));
        const b = reserve.charge(q.start, context, streams, true) catch return error.MemoryAccountingOverflow;
        return b.total - q.weights;
    }
};

/// A Qwen3.8-27B-class checkpoint on this Mac; null for every checkpoint qwen27Budget does not price.
pub fn family(a: std.mem.Allocator, io: std.Io, dir: []const u8, meta: core.fit_checkpoint.Metadata) !?fit_contract.Family {
    if (!@import("qwen27_engine.zig").ownsQwen27(a, io, meta.model_type, dir)) return null;
    const weights = try @import("fit_llama.zig").resident(a, io, dir);
    const q = try a.create(Quote);
    q.* = .{ .start = undefined, .weights = weights };
    q.start = reserve.start(a, io, dir, weights, 1) catch |err| {
        if (err == error.OutOfMemory) return err;
        if (err == error.InvalidEnvironment) return fit_contract.unpriced("Qwen3.8-27B Metal", meta.trained_context, "TF_Q27_STACK_ROWS or TF_Q27_FIVE_BYTES is not 0 or 1, so serve refuses this start");
        return fit_contract.unpriced("Qwen3.8-27B Metal", meta.trained_context, try std.fmt.allocPrint(a, "the Qwen3.8-27B startup charge cannot read this checkpoint ({s})", .{@errorName(err)}));
    };
    const trained: u32 = @min(q.start.c.max_position, 262144);
    const windows = std.math.divCeil(u32, trained, 256) catch unreachable;
    const streams: u32 = @intCast(std.math.clamp(core.low_memory_plan.max_cells / windows, 1, 8));
    var id: [32]u8 = undefined;
    var cost_id = std.crypto.hash.sha2.Sha256.init(.{});
    cost_id.update("qwen27-metal-startup-v2");
    cost_id.update(&.{ @intFromBool(q.start.scratch.stack_rows), @intFromBool(q.start.scratch.five_bytes) });
    cost_id.update(std.mem.asBytes(&q.start.scratch.staged));
    cost_id.final(&id);
    return .{
        .name = "Qwen3.8-27B Metal",
        .limits = .{
            .trained_context = trained,
            .default_context = @min(trained, 32768),
            .max_streams = streams,
            .cache_target = 1 << 30,
            .cache_floor = 0,
            .zero_context_refused = true,
        },
        .load_limit = q.start.working_set -| memory.margin(q.start.working_set),
        .costs = .{ .model = .{
            .checkpoint = meta.identity,
            .weight_bytes = weights,
            .max_context = trained,
            .max_streams = streams,
            .kv = .{},
            .extra = .{ .id = id, .ctx = q, .device = Quote.extra },
        }, .placements = try a.dupe(core.low_memory_plan.Placement, &.{.{ .name = "resident", .checkpoint = meta.identity, .target = .{ .device = weights } }}) },
    };
}
