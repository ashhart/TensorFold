//! Inkling 2's XPU forward scratch: every device buffer a pass over `rows` rows touches, sized from the config.
const std = @import("std");
const config = @import("config.zig");
const glue = @import("xpu_glue.zig");
const attention = @import("xpu_attention.zig");
const loop = @import("xpu_loop.zig");

pub const Ptr = glue.Ptr;

/// Streams one call carries at most (the segment and tile tables are sized for them).
pub const max_streams = 16;

/// The widest head: its logits rows in one launch.
pub const head_rows = glue.logit_rows;

/// What a scratch is sized for: the call's rows at most, and the chunk partials' entries (rows x heads x stride).
pub const Sizes = struct { rows: u32, entries: usize };

/// Chunk partials of a call of `rows` rows: a prompt runs windows of `window_rows` at most, a decode call one pass.
pub fn partialEntries(rows: u32, heads: u32, stride: u32) usize {
    return @as(usize, @max(attention.decode_rows, @min(rows, attention.window_rows))) * heads * stride;
}

/// Counts what `Scratch.init` asks of `a`, each buffer at least 256 bytes as the device bump gives it.
const Count = struct {
    total: u64 = 0,

    pub fn alloc(c: *Count, n: usize) !Ptr {
        c.total += @max(n, 256);
        return null;
    }
};

/// Device bytes a scratch of `s` takes.
pub fn bytes(c: config.Text, s: Sizes) !u64 {
    var n: Count = .{};
    _ = try Scratch.init(&n, c, s);
    return n.total;
}

/// Prompt chunk widths tried from the widest, halved down to this many rows, which every card has room for.
pub const min_rows = 64;

/// A chunk of at most `wanted` rows when `streams` streams share the card: a chunk stalls the others' decode rounds.
pub fn shareRows(wanted: u32, streams: u32) u32 {
    return @min(wanted, @max(min_rows, std.math.floorPowerOfTwo(u32, @max(1, wanted / @max(1, streams)))));
}

/// The widest chunk, `wanted` rows or the halves of it down to `min_rows`, whose `cost.bytes(rows)` fit in `budget`.
pub fn fitRows(wanted: u32, budget: u64, cost: anytype) u32 {
    var rows = wanted;
    while (rows > min_rows and cost.bytes(rows) > budget) rows = @max(min_rows, rows / 2);
    return rows;
}

/// The buffers of one pass; `a` gives device memory (`alloc(bytes) !Ptr`), and a failure frees nothing here.
pub const Scratch = struct {
    rows: u32,
    entries: usize,
    ids: Ptr,
    pos: Ptr,
    seg_of: Ptr,
    segs: [2]Ptr, // the attention tables of a global and of a sliding layer
    csegs: Ptr,
    tiles: Ptr,
    partial: [2]Ptr, // the residual stream, bf16: the visit's input and its output
    blocks: Ptr, // the finished blocks, bf16 [max_blocks][rows][hidden]
    prelude: Ptr,
    bank: [2]Ptr, // the last block and the output of the previous pass, the messages' states
    raw: Ptr, // fp32 [3][rows][hidden]: the mixed rows before the gates
    rinv: Ptr,
    hp: Ptr, // fp32 [3][rows][hidden]: the gates' outputs
    gout: Ptr, // bf16 [3][rows][rank]: the down projections of a visit's attention, key and value gates
    msg: Ptr, // fp32 [core layers][4][rows][hidden]
    mrinv: Ptr,
    t: Ptr, // fp32 [rows][hidden]: the attention conv's residual
    xn: Ptr, // bf16 [3][rows][hidden]: the normed inputs
    pj: Ptr,
    k_conv: Ptr, // the value conv's out follows the key's, at the same size
    v_conv: Ptr,
    q: Ptr,
    rel: Ptr,
    tab: Ptr,
    part_o: Ptr,
    part_ml: Ptr,
    aout: Ptr,
    oout: Ptr,
    scores: Ptr,
    pick: Ptr,
    wts: Ptr,
    eo: Ptr,
    hidden: Ptr,
    logits: Ptr,
    capped: Ptr,
    best: Ptr,
    best_id: Ptr,
    top_v: Ptr,
    top_id: Ptr,
    norm3: [config.max_layers]Ptr = @splat(null), // each global layer's three input norms in a row, set by stackNorms

    pub fn init(a: anytype, c: config.Text, s: Sizes) !Scratch {
        const lp = c.loop orelse return error.Inkling2LoopRequired;
        const g = try glue.Geometry.fromText(c);
        const r: usize = s.rows;
        const h: usize = g.hidden;
        const hb = r * h * 2;
        const core: usize = lp.core_end - lp.core_start;
        const chunks: usize = g.headChunks();
        var o: Scratch = undefined;
        o.rows = s.rows;
        o.entries = s.entries;
        o.ids = try a.alloc(r * 4);
        o.pos = try a.alloc(r * 4);
        o.seg_of = try a.alloc(r * 4);
        for (&o.segs) |*p| p.* = try a.alloc(max_streams * @sizeOf(attention.Seg));
        o.csegs = try a.alloc(max_streams * @sizeOf(glue.ConvSeg));
        o.tiles = try a.alloc((r + max_streams) * @sizeOf(attention.Tile));
        for (&o.partial) |*p| p.* = try a.alloc(hb);
        o.blocks = try a.alloc(config.max_blocks * hb);
        o.prelude = try a.alloc(hb);
        for (&o.bank) |*p| p.* = try a.alloc(hb);
        o.raw = try a.alloc(3 * r * h * 4);
        o.rinv = try a.alloc(3 * r * 4);
        o.hp = try a.alloc(3 * r * h * 4);
        o.gout = try a.alloc(3 * r * loop.rank * 2);
        o.msg = try a.alloc(core * loop.per_layer * r * h * 4);
        o.mrinv = try a.alloc(core * loop.per_layer * r * 4);
        o.t = try a.alloc(r * h * 4);
        o.xn = try a.alloc(3 * hb);
        o.pj = try a.alloc(glue.Slices.of(g, r).end);
        o.k_conv = try a.alloc(r * g.kvWidth() * 2);
        o.v_conv = try a.alloc(r * g.kvWidth() * 2);
        o.q = try a.alloc(r * g.queryWidth() * 2);
        o.rel = try a.alloc(r * g.heads * config.d_rel * 2);
        o.tab = try a.alloc(r * g.heads * @max(c.window, c.rel_extent) * 2);
        o.part_o = try a.alloc(s.entries * config.head_dim * 4);
        o.part_ml = try a.alloc(s.entries * 8);
        o.aout = try a.alloc(r * g.queryWidth() * 2);
        o.oout = try a.alloc(hb);
        o.scores = try a.alloc(r * g.experts * 4);
        o.pick = try a.alloc(r * g.topk * 4);
        o.wts = try a.alloc(r * g.topk * 4);
        o.eo = try a.alloc(r * g.topk * h * 2);
        o.hidden = try a.alloc(hb);
        o.logits = try a.alloc(head_rows * g.vocab * 2);
        o.capped = try a.alloc(head_rows * g.unpadded_vocab * 4);
        o.best = try a.alloc(head_rows * chunks * 4);
        o.best_id = try a.alloc(head_rows * chunks * 4);
        o.top_v = try a.alloc(head_rows * 4);
        o.top_id = try a.alloc(head_rows * 4);
        return o;
    }
};
