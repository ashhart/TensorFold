//! A round through one node's layers: embedding on the first stage, the layers, drafter taps, head on the last.
const std = @import("std");
const mtl = @import("metal");
const weights = @import("weights.zig");
const layer = @import("layer.zig");
const Tensor = @import("store.zig").Tensor;
const kernels = @import("kernels.zig");
const taps_mod = @import("taps.zig");

/// Layers whose output (the residual block's prefix sum) a drafter reads, one bf16 plane of rows each (taps.zig).
pub const Taps = struct {
    layout: taps_mod.Layout,
    out: mtl.Buffer,

    pub const dspark = taps_mod.dspark;
    pub const dflash2 = taps_mod.dflash2;
};

/// A node's pipeline stage: layers [first, last) present in `layers` (indexed by layer), the head on the last stage.
pub const Stage = struct {
    first: u32,
    last: u32,
    layers: []const weights.Layer,
    head: ?*const weights.Head = null,
    embed: ?Tensor = null,

    /// The round's rows through this stage; a later stage takes over prefix, delta and the block planes.
    pub fn encode(s: Stage, x: layer.Ctx, e: mtl.ComputeEncoder, taps: ?Taps) !void {
        try x.c.validateAttnRes();
        if (s.first > s.last or s.last > x.c.layers or s.layers.len < s.last - s.first)
            return error.AttnResBlockOutOfRange;
        if (s.head != null) _ = try x.c.headAttnResBlocks(s.last);
        const sc = x.sc;
        if (x.c.dsa != null) for (sc.mrows.slice(kernels.MlaRow, sc.rows)) |r| try x.c.checkEnd(r.pos, 1);
        if (taps) |t| if (t.layout.rows_max != sc.rows_max or t.layout.hidden != x.c.hidden) return error.KimiTapLayout;
        if (s.first == 0) x.k.embedRows(e, sc.ref("ids"), (s.embed orelse return error.NoEmbedding).ref, sc.ref("prefix"), sc.rows, x.c.hidden);
        for (s.first..s.last) |li| {
            const i: u32 = @intCast(li);
            try layer.encode(x, e, i, &s.layers[i - s.first]);
            const t = taps orelse continue;
            if (t.layout.slot(i)) |j| x.k.add(e, sc.ref("prefix"), sc.ref("delta"), .{ .buf = t.out, .off = t.layout.offset(j) }, sc.rows * x.c.hidden);
        }
        if (s.head) |h| {
            layer.head(x, e, h, s.last);
            x.k.greedy(e, sc.ref("logits"), sc.ref("tokens"), sc.rows, x.c.vocab);
        }
    }
};

test {
    std.testing.refAllDecls(@This());
}
