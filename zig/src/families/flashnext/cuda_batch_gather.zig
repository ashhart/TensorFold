//! The batched pass's host n-gram gather, kept in a separate module without changing its operation order.
const std = @import("std");
const gather_lanes = @import("cuda_ple_gather_lanes.zig");
const dims = @import("cuda_prompt_wt.zig").dims;

pub fn main(g: anytype) void {
    const t0 = std.Io.Clock.awake.now(g.io).toNanoseconds();
    defer g.ns = std.Io.Clock.awake.now(g.io).toNanoseconds() - t0;
    if (g.lanes.len == 0) {
        g.ngram.rows(g.history, g.ids, g.emb, g.xs) catch |err| {
            g.failed = err;
        };
        return;
    }
    if (gather_lanes.early(g)) return;
    var row0: usize = 0;
    for (g.lanes) |l| {
        g.ngram.rows(l.seq.history[0..], g.ids[row0..][0..l.rows], g.emb[row0 * dims ..][0 .. l.rows * dims], g.xs[row0 * (dims / 32) ..][0 .. l.rows * (dims / 32)]) catch |err| {
            g.failed = err;
            return;
        };
        row0 += l.rows;
    }
}
