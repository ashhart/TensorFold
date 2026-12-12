//! ERNIE 5.5's head kernels (ernie5_5/head.cu): MultiMax in place, DSpark's pick and its halves, the target's draw.
const std = @import("std");
const cuda = @import("cuda");
pub const multimax = @import("multimax.zig");

pub const threads = 256;
/// The pick's one block, and the draw's a row.
pub const pick_threads = 1024;
/// The join's one block: a thread a Markov rank entry.
pub const join_threads = 256;
/// A half's slot words for the join: its greatest output's bits, its index in the half, its fault.
pub const slot_words = 3;

pub const Head = struct {
    mod: cuda.Module,
    multimax_fn: cuda.Function,
    pick_fn: cuda.Function,
    draw_fn: cuda.Function,
    half_fn: cuda.Function,
    join_fn: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Head {
        var mod = try cuda.Module.load(d, cuda.kernels.ernie5_5_head);
        errdefer mod.unload();
        return .{ .mod = mod, .multimax_fn = try mod.function("tf_ernie55_multimax"), .pick_fn = try mod.function("tf_ernie55_dsp_pick"), .draw_fn = try mod.function("tf_ernie55_draw"), .half_fn = try mod.function("tf_ernie55_dsp_pick_half"), .join_fn = try mod.function("tf_ernie55_dsp_join") };
    }

    pub fn unload(h: *Head) void {
        h.mod.unload();
    }

    /// MultiMax over n fp32 logits at x, in place.
    pub fn apply(h: *const Head, s: cuda.Stream, x: u64, n: usize, k: multimax.Coeffs) !void {
        try launch(h.multimax_fn, s, x, n, k);
    }

    /// A draft row's pick of MultiMax(logits + bias) to p.out, p.fault 1 if any is not finite, w1's row of it to p.ev.
    pub fn pick(h: *const Head, s: cuda.Stream, p: Pick) !void {
        try launchPick(h.pick_fn, s, p);
    }

    /// Each fp32 logits row's lowest greatest index to p.out (0 and p.fault 1 if any is not finite).
    pub fn draw(h: *const Head, s: cuda.Stream, p: Draw) !void {
        try launchDraw(h.draw_fn, s, p);
    }

    /// A rank's half of a draft row: MultiMax(logits + bias) over its half, its slot for the join.
    pub fn pickHalf(h: *const Head, s: cuda.Stream, p: PickHalf) !void {
        try launchPickHalf(h.half_fn, s, p);
    }

    /// The halves' slots joined into the row's pick and fault, w1's row of it to p.ev.
    pub fn join(h: *const Head, s: cuda.Stream, p: Join) !void {
        try launchJoin(h.join_fn, s, p);
    }
};

/// The pick's buffers and sizes.
pub const Pick = struct { logits: u64, bias: u64, vocab: usize, k: multimax.Coeffs, w1: u64, rank: usize, ev: u64, out: u64, fault: u64 };

/// A half's pick: its logits and bias over `vocab` (the half's), its slot (i32 [slot_words]).
pub const PickHalf = struct { logits: u64, bias: u64, vocab: usize, k: multimax.Coeffs, slot: u64 };

/// The join: the halves' slots (i32 [2][slot_words]), the lower half's width, w1 and its rank, the row's outputs.
pub const Join = struct { slots: u64, half: usize, w1: u64, rank: usize, ev: u64, out: u64, fault: u64 };

/// The draw's buffers: `rows` fp32 rows of `vocab`; a row's pick and fault (i32) and its logit (0: none).
pub const Draw = struct { logits: u64, vocab: usize, rows: usize, out: u64, fault: u64, top: u64 = 0 };

/// `f`, tf_ernie55_multimax or an entry of the image with its arguments, over n logits at x.
pub fn launch(f: cuda.Function, s: cuda.Stream, x: u64, n: usize, k: multimax.Coeffs) !void {
    if (n == 0) return;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(n)));
    for (k.ranges) |r| a.add(r);
    for (k.ts) |t| a.add(t);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((n + threads - 1) / threads) }, .block = .{ .x = threads } }, s, &a);
}

/// `f`, tf_ernie55_dsp_pick or a control, one block.
pub fn launchPick(f: cuda.Function, s: cuda.Stream, p: Pick) !void {
    if (p.vocab == 0) return error.PickShape;
    var a: cuda.Args = .{};
    a.add(p.logits);
    a.add(p.bias);
    a.add(@as(i64, @intCast(p.vocab)));
    for (p.k.ranges) |r| a.add(r);
    for (p.k.ts) |t| a.add(t);
    a.add(p.w1);
    a.add(@as(i32, @intCast(p.rank)));
    a.add(p.ev);
    a.add(p.out);
    a.add(p.fault);
    try cuda.launch.launch(f, .{ .grid = .{ .x = 1 }, .block = .{ .x = pick_threads } }, s, &a);
}

/// `f`, tf_ernie55_draw or a control, a block a row.
pub fn launchDraw(f: cuda.Function, s: cuda.Stream, p: Draw) !void {
    if (p.vocab == 0 or p.vocab > std.math.maxInt(i32) or p.rows == 0) return error.DrawShape;
    var a: cuda.Args = .{};
    a.add(p.logits);
    a.add(@as(i64, @intCast(p.vocab)));
    a.add(p.out);
    a.add(p.fault);
    a.add(p.top);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(p.rows) }, .block = .{ .x = pick_threads } }, s, &a);
}

/// `f`, tf_ernie55_dsp_pick_half or a control, one block.
pub fn launchPickHalf(f: cuda.Function, s: cuda.Stream, p: PickHalf) !void {
    if (p.vocab == 0 or p.vocab > std.math.maxInt(i32)) return error.PickShape;
    var a: cuda.Args = .{};
    a.add(p.logits);
    a.add(p.bias);
    a.add(@as(i64, @intCast(p.vocab)));
    for (p.k.ranges) |r| a.add(r);
    for (p.k.ts) |t| a.add(t);
    a.add(p.slot);
    try cuda.launch.launch(f, .{ .grid = .{ .x = 1 }, .block = .{ .x = pick_threads } }, s, &a);
}

/// `f`, tf_ernie55_dsp_join or a control, one block.
pub fn launchJoin(f: cuda.Function, s: cuda.Stream, p: Join) !void {
    if (p.half == 0 or p.half > std.math.maxInt(i32) / 2 or p.rank == 0) return error.PickShape;
    var a: cuda.Args = .{};
    a.add(p.slots);
    a.add(@as(i32, @intCast(p.half)));
    a.add(p.w1);
    a.add(@as(i32, @intCast(p.rank)));
    a.add(p.ev);
    a.add(p.out);
    a.add(p.fault);
    try cuda.launch.launch(f, .{ .grid = .{ .x = 1 }, .block = .{ .x = join_threads } }, s, &a);
}
