//! The target's taps ring: each slot's committed rows of every target layer's hidden, the drafter's context.
const host = @import("dsv41");
const Config = host.config.Config;
const Target = @import("target.zig").Target;
const Slot = @import("target_slot.zig").Slot;

/// The taps ring's rows: the drafter's context window.
pub fn ringRows(c: *const Config) u32 {
    return c.window;
}
/// Values in a taps row: every target layer's hidden.
pub fn tapWidth(c: *const Config) usize {
    return c.dspark_targets.len * c.hidden;
}

/// One row of taps at position `pos` into the slot's ring.
pub fn ringPut(t: *const Target, s: *Slot, pos: u64, row: []const u16) void {
    const w = tapWidth(t.env.c);
    if (w == 0) return;
    const at: usize = @intCast(pos % ringRows(t.env.c));
    @memcpy(s.ring[at * w ..][0..w], row);
}

/// The taps of the prompt's last rows (the ring's, up to `ring rows`) in order, for `taps` after a prefill.
pub fn fillPromptTaps(t: *const Target, s: *Slot, n: u32) void {
    const c = t.env.c;
    const w = tapWidth(c);
    s.after_prompt = true;
    s.ptaps_rows = if (w == 0) 0 else @min(n, ringRows(c));
    const out = s.ptaps.slice(u16, @as(usize, s.ptaps_rows) * w);
    for (0..s.ptaps_rows) |i| {
        const pos = n - s.ptaps_rows + i;
        @memcpy(out[i * w ..][0..w], s.ring[(pos % ringRows(c)) * w ..][0..w]);
    }
}

/// The ring takes the first `m` rows of the slot's last window (its kept rows); rows not kept never land in it.
pub fn commitTaps(t: *const Target, s: *Slot, m: u32) void {
    const tb = s.kv.taps orelse return;
    const w = tapWidth(t.env.c);
    for (0..m) |r| ringPut(t, s, s.base + r, tb.slice(u16, @as(usize, s.rows) * w)[r * w ..][0..w]);
}

/// Commits tree rows `path` into the taps ring in order (reading s.kv.taps only).
pub fn commitTapsPath(t: *const Target, s: *Slot, path: []const u32) void {
    const tb = s.kv.taps orelse return;
    const w = tapWidth(t.env.c);
    const all = tb.slice(u16, @as(usize, s.rows) * w);
    for (path, 0..) |r, d| ringPut(t, s, s.base + d, all[r * w ..][0..w]);
}
