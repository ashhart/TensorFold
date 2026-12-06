//! Explicit component geometry for the Maxwell RFC, without an inferred checkpoint schema or serving registration.
const std = @import("std");
const sparse = @import("core").sparse_index;

pub const Components = struct {
    hidden: usize,
    heads: usize,
    head_dim: usize,
    experts: usize,
    topk: usize,
    expert_width: usize,
    streams: usize,
    block_tokens: usize,
    selection: sparse.Policy,

    pub fn validate(c: Components) !void {
        const attention_width = std.math.mul(usize, c.heads, c.head_dim) catch return error.BadMaxwellComponents;
        if (c.hidden == 0 or c.heads == 0 or c.head_dim == 0 or attention_width != c.hidden or
            c.experts == 0 or c.experts > 4096 or c.topk == 0 or c.topk > c.experts or c.expert_width == 0 or
            c.streams < 2 or c.streams > 8 or c.block_tokens == 0 or c.selection.block != c.block_tokens or
            c.selection.topk == 0 or c.selection.key_heads == 0 or c.selection.keys_nvfp4 != null or
            c.selection.queries_nvfp4 != null or c.selection.summary_nvfp4 != null or
            !std.math.isFinite(c.selection.scale) or c.selection.scale <= 0)
            return error.BadMaxwellComponents;
        const experts = std.math.mul(usize, c.experts, c.expert_width) catch return error.BadMaxwellComponents;
        const wide = std.math.mul(usize, c.hidden, c.streams) catch return error.BadMaxwellComponents;
        for ([_][2]usize{ .{ c.hidden, c.hidden }, .{ experts, c.hidden }, .{ wide, c.streams * (c.streams + 2) } }) |pair| {
            const elements = std.math.mul(usize, pair[0], pair[1]) catch return error.BadMaxwellComponents;
            _ = std.math.mul(usize, elements, 4) catch return error.BadMaxwellComponents;
        }
    }
};
