//! Kolibri's opt-in execution counters (TENSORFOLD_KOLIBRI_COUNTERS) and a check's taps between a forward's stages.
const std = @import("std");
const config = @import("config.zig");

/// A launch kind, counted per layer as it is enqueued (graphs stay off while counting, so replays count too).
pub const Op = enum {
    embed,
    proj_qkv, // q, k and v (or q alone) projected
    proj_cols, // columns those projections wrote, summed over rows
    qk_rows, // q and k normed (RoPE'd on sliding layers), k and v into the cache
    q_only, // q alone normed: a layer reading another's cache
    rope_rows,
    cache_rows, // k and v rows written into this layer's cache (rows kernel or pages)
    fp4_rows, // k and v rows rounded to NVFP4
    attn_prompt_all, // prompt rows over every key before them
    attn_prompt_window, // prompt rows over a sliding window
    attn_decode_window,
    attn_decode_tree, // decode rows over every committed key and their chain
    attn_sparse, // rows attending their selected lists
    index_scores, // rows scored by an indexer
    proj_o,
    router, // the router GEMM
    topk,
    route, // grouped plan over the picks
    experts_up,
    experts_down,
    combine,
    head,
};

const ops = @backingInt(Op.head) + 1; // head: the last kind
/// Rows of the table: one a layer, then the head's (the embed counts there too).
pub const rows = config.max_layers + 1;

pub const Counts = struct {
    calls: [rows][ops]u64 = @splat(@splat(0)),
    rows: [rows][ops]u64 = @splat(@splat(0)),
    layer: usize = config.max_layers, // the layer launches go to now (max_layers: embed and head)
    most_rows: usize = 0, // the most rows one forward took (scratch touched)

    pub fn get(c: *const Counts, layer: usize, op: Op) u64 {
        return c.rows[layer][@backingInt(op)];
    }

    pub fn callsOf(c: *const Counts, layer: usize, op: Op) u64 {
        return c.calls[layer][@backingInt(op)];
    }
};

/// On: TENSORFOLD_KOLIBRI_COUNTERS=1 at the kernels' load, or a check setting it. Off: one load a launch.
pub var enabled: bool = false;
pub var counts: Counts = .{};

/// The env switch, read once where the kernels load.
pub fn readSwitch() !void {
    if (try @import("sys").environment.read(bool, "TENSORFOLD_KOLIBRI_COUNTERS", false)) enabled = true;
}

pub fn note(op: Op, n: usize) void {
    if (!enabled) return;
    counts.calls[counts.layer][@backingInt(op)] += 1;
    counts.rows[counts.layer][@backingInt(op)] += n;
}

pub fn reset() void {
    counts = .{};
}

/// Where a forward stands: a layer's input (res, x), after its attention (o, res, q, k, v), after its MLP (mo, res).
pub const Point = enum { input, attn, out };

/// A check's hook at each point of a prompt or decode forward (null in serving: nothing runs).
pub const Tap = struct {
    ctx: *anyopaque,
    at: *const fn (ctx: *anyopaque, m: *anyopaque, layer: usize, rows: usize, p: Point) anyerror!void,
};

/// The counters' layer and the tap, if any, at `p` of layer `layer` over `n` rows (after the last `.out`: the head's).
pub fn at(m: anytype, layer: usize, n: usize, p: Point) !void {
    if (enabled) counts.layer = if (p == .out and layer + 1 == m.w.layers.len) config.max_layers else layer;
    if (enabled) counts.most_rows = @max(counts.most_rows, n);
    if (m.tap) |t| try t.at(t.ctx, m, layer, n, p);
}

test "counters: off counts nothing, on counts calls and rows by layer" {
    reset();
    defer reset();
    note(.router, 5);
    try std.testing.expectEqual(@as(u64, 0), counts.get(config.max_layers, .router));
    enabled = true;
    defer enabled = false;
    counts.layer = 3;
    note(.router, 5);
    note(.router, 2);
    try std.testing.expectEqual(@as(u64, 7), counts.get(3, .router));
    try std.testing.expectEqual(@as(u64, 2), counts.callsOf(3, .router));
}
