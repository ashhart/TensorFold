//! Slot-agnostic and power-of-two bucketed HIP decode graph keys for Flash Next window rounds.
const std = @import("std");
const anchor = @import("anchor.zig");
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const gdn = @import("gdn_replay.zig");
const mixers = @import("mixers.zig");
const model = @import("model.zig");

/// A round's shape: either slot-agnostic `(count, total_rows, anchored, m8)` or per-slot `(slots, rows)`.
pub const Key = struct {
    count: u32 = 0,
    slots: [forward.max_segs]u32 = @splat(0),
    rows: [forward.max_segs]u8 = @splat(0),
    tree: bool = false,
    anchored: bool = false,
    slot_agnostic: bool = false,
    total_rows: u16 = 0,
    m8: bool = false,
};

/// Whether a multi-stream window round has slot-agnostic launches across QSA, GDN, PLE, and taps.
pub fn canSlotAgnostic(m: *const model.Model, segs: []const forward.Seg, total_rows: usize, is_tree: bool, anchored: bool) bool {
    const d = m.dims;
    if (is_tree or segs.len < 2 or total_rows == 0 or total_rows > mixers.slice_rows) return false;
    if (m.anchor == null or m.act != .bf16) return false;
    if ((d.wide() & 7) != 0 or d.ple_taps == 0 or d.ngram == 0) return false;
    if (d.head_dim != 256 or d.index_dim != 128 or d.rotary != 64 or d.index_heads != 4 or d.heads != d.kv_heads * 8) return false;
    if (m.layers.len == 0 or m.ple.layer >= m.layers.len) return false;
    for (segs) |g| {
        if (!forward.qsaBatchSeg(d, g) or (g.c.mem.base() & 15) != 0) return false;
        if (g.tokens.len == 0 or g.tokens.len > cache.max_window or (g.c.tail() & 15) != 0) return false;
        if (anchored and ((g.c.cin.base() & 15) != 0 or g.c.layout.tail_rows > 16)) return false;
        if (!anchored and g.tokens.len != 1) return false;
    }
    return true;
}

/// Build the graph cache key for `segs`, collapsing eligible multi-stream rounds to slot-agnostic bucketed keys.
pub fn build(m: *const model.Model, st_opt: ?*const anchor.State, segs: []const forward.Seg, is_tree: bool) Key {
    const anchored = if (st_opt) |st| !is_tree and (!gdn.allSingle(segs) or (segs.len <= anchor.eager_slot_cap and st.anyPending(segs))) else false;
    var total_rows: usize = 0;
    var max_steps: usize = 0;
    for (segs) |g| {
        total_rows += g.tokens.len;
        max_steps = @max(max_steps, g.tokens.len);
        if (anchored) if (st_opt) |st| if (g.c.id < st.slots.len) {
            max_steps = @max(max_steps, st.slots[g.c.id].pending_kept);
        };
    }
    var k: Key = .{ .count = @intCast(segs.len), .tree = is_tree, .anchored = anchored };
    if (canSlotAgnostic(m, segs, total_rows, is_tree, anchored)) {
        k.slot_agnostic = true;
        if (anchored) k.count = @intCast(anchor.State.slotBucket(segs.len));
        k.total_rows = @intCast(total_rows);
        k.m8 = max_steps <= 8;
        return k;
    }
    for (segs, 0..) |g, i| {
        k.slots[i] = g.c.id;
        k.rows[i] = @intCast(g.tokens.len);
    }
    return k;
}
