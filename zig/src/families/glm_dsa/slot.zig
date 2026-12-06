//! Per-stream slot state and verify/draft request shapes for GLM-5.3 decode rounds.
const std = @import("std");
const mtl = @import("metal");
const kn = @import("kernels.zig");
const gpu = @import("gpu.zig");
const tr = @import("tree.zig");

const R = gpu.max_rows;

/// Drafts a round at most (r=1..8 full block; GPU early-stop gate skips low-confidence tail steps).
pub const max_depth = 7;

/// A verify window: its slot and input tokens (the pending token, then the drafts).
pub const Win = struct { slot: u32, tokens: []const u32 };

/// A draft request: the kept rows (`prompt`: the prompt's last row) and the tokens after them, then a chain.
pub const Draft = struct { slot: u32, prompt: bool, follow: []const u32, depth: u32, path: []const u32 = &.{} };

pub const Slot = struct {
    used: bool = false,
    draft_enabled: bool = true,
    /// Cache rows written (the stream's tokens so far).
    len: u32 = 0,
    prompt: std.ArrayList(u32) = .empty,
    /// The last window's first row here, its rows not yet settled (kept unless a keep says), the last settle's rows.
    win_row: u32 = 0,
    win_tok0: u32 = 0,
    open: u32 = 0,
    kept: u32 = 0,
    held: [max_depth]u32 = @splat(0),
    held_probs: [max_depth]f32 = @splat(0),
    held_top4_ids: [4]u32 = @splat(0),
    held_top4_p: [4]f32 = @splat(0),
    held_probs_valid: bool = false,
    held_n: u32 = 0,
    fused_start: u32 = 0,
    fused_depth: u32 = 0,
    fused_valid: bool = false,
    fused_b1: bool = false,
    cal0_scale: f64 = 1.0,
    cal_scale: f64 = 1.0,
    fused_picks: [R]u32 = @splat(0),
    fused_path: [8]u32 = .{ 0, 1, 2, 3, 4, 5, 6, 7 },
    tree: tr.Plan = .{},
};

/// Fast decode-kernel path for tiny prompt chunks (`n <= 8`, e.g. trailing 3-token assistant turns: -100 ms, 0-ULP!).
pub fn chunkSmall(e: anytype, i: u32, at: u32, n: u32, last: bool) !?u32 {
    const s = &e.slots[i];
    const hid = e.m.c.hidden;
    const toks = s.prompt.items;
    const q = &e.q;
    for (0..n) |r| {
        e.pass[0].ids.slice(u32, R)[r] = toks[at + r];
        e.setRow(0, r, i, at + @as(u32, @intCast(r)));
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const s0 = e.scratch(0);
    var cb = e.queue.commandBuffer();
    var enc = cb.compute(e.win_dispatch);
    const tap_d = if (e.dflash2) |d| (if (at + n > toks.len -| @min(d.c.window, 2048)) d else null) else null;
    try e.m.backboneTap(&s0, enc, n, at + n - 1, .{ .buf = e.pass[0].ids }, tap_d);
    if (last) try e.m.pick(enc, .{ .buf = s0.x, .off = @as(usize, n - 1) * hid * 4 }, 1, .{ .buf = q.picks, .off = @as(usize, n - 1) * 4 });
    if (e.hasMtp()) {
        const carry: u32 = @intFromBool(at > 0);
        const mr = carry + n - 1;
        if (mr > 0) {
            for (0..mr) |r| {
                const pos: u32 = at - carry + @as(u32, @intCast(r));
                e.pass[1].ids.slice(u32, R)[r] = toks[pos + 1];
                e.setRow(1, r, i, pos);
            }
            e.pass[1].idx.slice(u32, 1)[0] = 2 * R + i;
            if (carry == 1) kn.gather(&e.m.K.k, enc, .{ .buf = e.xs }, .{ .buf = e.pass[1].idx }, hid, hid, hid, .{ .buf = e.m.head.prev }, 1);
            if (n > 1) kn.gather(&e.m.K.k, enc, .{ .buf = s0.x }, .{ .buf = q.idx }, hid, hid, hid, .{ .buf = e.m.head.prev, .off = @as(usize, carry) * hid * 4 }, n - 1);
            enc.barrier();
        }
        e.pass[3].idx.slice(u32, 1)[0] = n - 1;
        kn.gather(&e.m.K.k, enc, .{ .buf = s0.x }, .{ .buf = e.pass[3].idx }, hid, hid, hid, .{ .buf = e.xs, .off = (2 * R + @as(usize, i)) * hid * 4 }, 1);
        enc.barrier();
        if (mr > 0) {
            const s1 = e.scratch(1);
            try e.m.draft(&s1, enc, mr, at + n - 2, .{ .buf = e.pass[1].ids }, .{ .buf = e.m.head.prev });
        }
    }
    if (tap_d) |d| {
        enc.barrier();
        const tl = d.promptTail(n);
        d.absorb(e.pair, e.queue, &cb, &enc, e.win_dispatch, i, at + tl.off, 0, tl.len, null, false);
    }
    enc.end();
    try e.finish(cb);
    s.len = at + n;
    return if (last) q.picks.slice(u32, n)[n - 1] else null;
}
