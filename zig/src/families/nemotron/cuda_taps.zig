//! A drafter's taps on the Nemotron forward: tapped layers' residual rows into each stream's ring, or the one shared.
const std = @import("std");
const cuda = @import("cuda");
const state = @import("cuda_state.zig");
const fwd = @import("cuda_forward.zig");
const Engine = @import("cuda_engine.zig").Engine;

/// Taps with a ring for each sequence: the engine's own now, before its graphs record them, every other's when made.
pub fn arm(e: *Engine, taps: []const u32, ring_rows: usize) !void {
    if (e.bound != &e.own or e.tap_rings) return error.TapsSet;
    e.tap_rings = true;
    e.tap_rows = ring_rows;
    e.n_draft_taps = taps.len; // tapBytes reads both
    const ring = cuda.DeviceBuffer.alloc(e.ctx.d, e.tapBytes());
    e.n_draft_taps = 0; // setTaps arms them
    e.own.taps = ring catch |err| {
        e.tap_rings = false;
        return err;
    };
    e.b.tap_ring = e.own.taps.?.ptr;
    try e.setTaps(taps, e.b.tap_ring, ring_rows); // a failure ends the load: the engine's close frees the ring
    return sampledWindows(e);
}

/// The sampled windows' graphs with the taps inside: setTaps drops both draw modes' and records the greedy ones alone.
pub fn sampledWindows(e: anytype) !void {
    if (e.windows[0][1] == null) return; // no graphs before the taps, none after
    try e.setSampling(.{ .seed = 0, .temperature = 1.0 }); // a placeholder rule, as at the load
    try e.captureWindows();
    try e.setSampling(null);
}

/// A sequence made after `arm`: its ring, freed with it.
pub fn give(e: *const Engine, s: *state.Seq) !void {
    if (e.tap_rings) s.taps = try cuda.DeviceBuffer.alloc(e.ctx.d, e.tapBytes());
}

/// The zero rows a mixture's tap adds, as many as a prompt pass runs.
pub fn zeros(e: *Engine) !void {
    if (e.tap_zero != null) return;
    e.tap_zero = try cuda.DeviceBuffer.alloc(e.ctx.d, state.pass_rows * e.c.hidden * 2);
    try e.tap_zero.?.fill8(0, e.stream.handle);
}

/// Layer `layer`'s residual x + r of a window's rows, into each stream's ring at its rows' positions.
pub fn window(f: anytype, layer: usize, x: u64, r: u64, segs: anytype) !void {
    const row = f.c.hidden * 2;
    for (f.draft_taps[0..f.n_draft_taps], 0..) |t, slot| if (t == layer) for (segs) |s| {
        const ring = if (s.b.tap_ring != 0) s.b.tap_ring else f.tap_ring;
        try f.ops.draftTap(x + s.row0 * row, r + s.row0 * row, ring, s.b.meta, f.tap_rows, f.n_draft_taps, slot, 0, s.rows, @min(s.rows, f.tap_rows), f.c.hidden);
    };
}

/// A prompt chunk's rows of a mixture `layer`, w.x the residual the norm after it made by adding its experts' slots.
pub fn folded(f: anytype, w: *const fwd.Walk, layer: usize) !void {
    for (f.draft_taps[0..f.n_draft_taps], 0..) |t, slot| if (t == layer) {
        try f.ops.fill32(f.b.p_meta, @intCast(w.pos), 1);
        try f.ops.draftTap(w.x, f.tap_zero, f.tap_ring, f.b.p_meta, f.tap_rows, f.n_draft_taps, slot, 0, w.rows, @min(w.rows, f.tap_rows), f.c.hidden);
    };
}

/// The block whose norm holds tapped layer `t`'s residual whole: the next one for a mixture whose slots it adds.
pub fn reach(f: anytype, t: usize) usize {
    return t + @intFromBool(f.tap_zero != 0 and f.w.blocks[t].kind == .moe);
}

test {
    _ = @import("cuda_taps_test.zig");
}
