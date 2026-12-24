//! The B16 matmul shapes a GLM rank launches, which size its buffers' split-K partials.
const std = @import("std");
const b16 = @import("cuda_b16.zig");
const weights = @import("cuda_weights.zig");

/// A rank's B16 matmul shapes ([n, k]) whose split-K partials the buffers hold.
pub fn b16Shapes(w: *const weights.Weights) [12][2]usize {
    const c = &w.config;
    const s = &w.share;
    const n = s.kda.len() * c.kda_dim;
    const kw = @import("cuda_kda_block.zig").rowWidth(s.kda.len()); // TF_GLM_KDA_PAD
    const row = c.latentRow(); // kv_a: the latent, then its roped key columns
    const qh = c.nope + c.rope; // a q head
    return .{
        .{ kw, c.hidden },                  .{ n, c.kda_dim },                    .{ c.hidden, n },
        .{ c.q_lora + row, c.hidden },      .{ s.mla.len() * qh, c.q_lora },      .{ c.i_dim + c.i_heads, c.hidden },
        .{ c.i_heads * c.i_dim, c.q_lora }, .{ c.hidden, s.mla.len() * c.v_dim }, .{ 2 * s.shared.len(), c.hidden },
        .{ c.hidden, 2 * c.hidden }, // the MTP head's eh_proj
        if (c.exl3) .{ 2 * s.dense.len(), c.hidden } else .{ c.hidden, 2 * c.hidden }, // bf16 dense layers: [gate | up]
        if (c.exl3) .{ c.hidden, s.dense.len() } else .{ c.hidden, 2 * c.hidden }, // and down
    };
}

test "GLM TP3: existing scratch covers raw projections through the 127-row split-K boundary" {
    const c = @import("config.zig").Config{};
    const Share = @import("cuda_shard.zig").Share;
    for (0..3) |rank| {
        const w: weights.Weights = .{ .gpa = std.testing.allocator, .config = c, .share = try Share.of(&c, rank, 3) };
        const shapes = b16Shapes(&w);
        for ([_]usize{ 1, 17, 64, 65, 127, 128, 2066 }) |rows| {
            var planned: usize = 4;
            for (shapes) |shape| planned = @max(planned, b16.partBytes(@min(rows, b16.rows_from - 1), shape[0], shape[1]));
            for (shapes[0..2]) |shape| try std.testing.expect(b16.partBytes(rows, shape[0], shape[1]) <= planned);
        }
    }
}
