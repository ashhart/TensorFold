//! Inkling 2 Mini's opt-in CUDA `--kv-cache fp8` pages: 64-row tiles of a visit's rows and the rows a pass reads.
const std = @import("std");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const kl = @import("cuda_kv8_layout.zig");

/// The rows a page holds: the ring's 64-row tile, so every ring is a whole number of pages.
pub const page_rows: u32 = 64;
/// The most rows one prompt pass writes before it attends (loop_engine.prompt_rows): the local ring's slack.
pub const pass_rows: u32 = 2048;

pub const Error = kl.Error || error{KvPassOutOfRange};

/// One head's page on one side: `page_rows * dim` contiguous code bytes and `page_rows` contiguous FP32 scales.
pub const Page = struct {
    codes: u64, // the page's first code byte in the stream cache
    scales: u64, // the page's first scale byte in the stream cache
    row: u32, // the page's first ring row
};

/// The pages one head holds on one side.
pub fn count(s: kl.Slot) u32 {
    return s.ring / page_rows;
}

/// Page `i` of `side` for `head`; its rows are exactly the rows kl.Slot.row places at ring rows [row, row + 64).
pub fn page(s: kl.Slot, side: kl.Side, head: u32, i: u32) Error!Page {
    if (i >= count(s)) return error.KvRowOutOfRange;
    const ring_row = i * page_rows;
    const r = try s.row(side, head, ring_row);
    return .{ .codes = r.codes, .scales = r.scale, .row = ring_row };
}

/// A position's page and its row inside that page.
pub const At = struct { page: u32, row: u32 };

/// The page and the row inside it that hold `pos`, on either side and for any head.
pub fn pageOf(s: kl.Slot, pos: u32) At {
    const ring_row = pos % s.ring;
    return .{ .page = ring_row / page_rows, .row = ring_row % page_rows };
}

/// The keys a visit's rows attend: 0 for a global layer (all), else the local layers' sliding window.
pub fn windowOf(c: *const config.Text, p: *const plan_.Plan, visit: u32) Error!u32 {
    if (visit >= p.n_visits) return error.KvRowOutOfRange;
    return if (p.layers[p.visits[visit].layer].kind == .global) 0 else c.window;
}

/// The first position a row at `pos` reads (attn.first): `window` 0 reads from position 0.
pub fn first(window: u32, pos: u32) u32 {
    return if (window > 0 and pos + 1 > window) pos + 1 - window else 0;
}

/// A pass of `n` rows from `p0` writes its rows, then attends: no ring row may hold two positions it still reads.
pub fn pass(l: *const kl.Layout, window: u32, visit: u32, p0: u32, n: u32) Error!void {
    const s = try l.at(visit);
    if (n == 0 or n > pass_rows or p0 >= l.context or n > l.context - p0) return error.KvPassOutOfRange;
    const live = @as(u64, p0 + n - 1) - first(window, p0) + 1;
    if (live > s.ring) return error.KvPassOutOfRange;
}

/// A contiguous run of ring rows.
pub const Run = struct { row: u32, n: u32 };

/// The ring rows positions [lo, hi] occupy, in position order: one run, or two when the span wraps the ring.
pub fn runs(s: kl.Slot, lo: u32, hi: u32) Error![2]Run {
    if (lo > hi or @as(u64, hi) - lo + 1 > s.ring) return error.KvPassOutOfRange;
    const a = lo % s.ring;
    const n = hi - lo + 1;
    if (n <= s.ring - a) return .{ .{ .row = a, .n = n }, .{ .row = 0, .n = 0 } };
    return .{ .{ .row = a, .n = s.ring - a }, .{ .row = 0, .n = n - (s.ring - a) } };
}

/// The rows a row at `pos` reads on `side`, dequantized in position order into `out` ([keys][dim]); the key count.
pub fn gather(cache: []const u8, l: *const kl.Layout, visit: u32, side: kl.Side, head: u32, window: u32, pos: u32, out: []f32) !u32 {
    const s = try l.at(visit);
    if (pos >= l.context) return error.KvRowOutOfRange;
    const lo = first(window, pos);
    const keys = pos - lo + 1;
    if (keys > s.ring or out.len != @as(u64, keys) * s.dim) return error.KvPassOutOfRange;
    for (0..keys) |k| try kl.load(cache, l, visit, side, head, lo + @as(u32, @intCast(k)), out[k * s.dim ..][0..s.dim]);
    return keys;
}
