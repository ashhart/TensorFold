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
    greedy_screen: bool = false,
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

test "slotBucket collapses anchored multi-stream counts to 1/2/4/8 and preserves >8" {
    try std.testing.expectEqual(@as(usize, 0), anchor.State.slotBucket(0));
    try std.testing.expectEqual(@as(usize, 1), anchor.State.slotBucket(1));
    try std.testing.expectEqual(@as(usize, 2), anchor.State.slotBucket(2));
    try std.testing.expectEqual(@as(usize, 4), anchor.State.slotBucket(3));
    try std.testing.expectEqual(@as(usize, 4), anchor.State.slotBucket(4));
    for ([_]usize{ 5, 6, 7, 8 }) |n| try std.testing.expectEqual(@as(usize, 8), anchor.State.slotBucket(n));
    try std.testing.expectEqual(@as(usize, 9), anchor.State.slotBucket(9));
    try std.testing.expectEqual(@as(usize, 48), anchor.State.slotBucket(48));
    try std.testing.expectEqual(@as(usize, 63), anchor.State.slotBucket(63));
}

test "graph_key collapses slot IDs, buckets anchored 3->4 and 5..7->8, tracks pending_kept for m8, and clears >8 allSingle" {
    var layers: [4]model.Layer = undefined;
    var m: model.Model = undefined;
    m.dims = .{
        .hidden = 256,
        .streams = 4,
        .low = 2,
        .vocab = 16,
        .layers = 3,
        .eps = 1e-6,
        .heads = 16,
        .kv_heads = 2,
        .head_dim = 256,
        .rotary = 64,
        .theta = 10000,
        .key_heads = 1,
        .value_heads = 1,
        .key_dim = 2,
        .value_dim = 2,
        .conv = 3,
        .index_heads = 4,
        .index_dim = 128,
        .index_ratio = 4,
        .index_top = 512,
        .ple_dim = 8,
        .ple_taps = 4,
        .ngram = 4,
        .vocab_rows = 16,
        .gate = .sigmoid,
    };
    m.act = .bf16;
    m.layers = &layers;
    m.ple.layer = 1;
    var slots_buf: [12]anchor.StreamBuf = @splat(.{});
    var st: anchor.State = undefined;
    st.slots = &slots_buf;
    m.anchor = &st;

    var cs: [10]cache.Caches = undefined;
    for (&cs, 0..) |*c, i| {
        c.* = undefined;
        c.id = @intCast(i);
        c.layout = std.mem.zeroes(cache.Layout);
        c.layout.cap = 256;
        c.layout.tail_rows = 12;
        c.mem = .{ .r = undefined, .ptr = @ptrFromInt(4096 + i * 4096), .len = 4096 };
        c.cin = .{ .r = undefined, .ptr = @ptrFromInt(65536 + i * 4096), .len = 4096 };
    }
    const t1 = [_]u32{1};
    const t2 = [_]u32{ 1, 2 };
    const t3 = [_]u32{ 1, 2, 3 };
    const t5 = [_]u32{ 1, 2, 3, 4, 5 };

    // 3 anchored slots (2+2+2=6) and 4 slots on other IDs (1+1+1+3=6) share bucket=4, rows=6, m8=true.
    const seg3 = [_]forward.Seg{
        .{ .c = &cs[0], .tokens = &t2, .pos = 10 },
        .{ .c = &cs[1], .tokens = &t2, .pos = 20 },
        .{ .c = &cs[2], .tokens = &t2, .pos = 30 },
    };
    const seg4 = [_]forward.Seg{
        .{ .c = &cs[4], .tokens = &t1, .pos = 10 },
        .{ .c = &cs[5], .tokens = &t1, .pos = 20 },
        .{ .c = &cs[6], .tokens = &t1, .pos = 30 },
        .{ .c = &cs[7], .tokens = &t3, .pos = 40 },
    };
    const k3 = build(&m, &st, &seg3, false);
    const k4 = build(&m, &st, &seg4, false);
    try std.testing.expect(k3.slot_agnostic and k3.anchored and k3.m8);
    try std.testing.expectEqual(@as(u32, 4), k3.count);
    try std.testing.expectEqual(@as(u16, 6), k3.total_rows);
    try std.testing.expect(std.meta.eql(k3, k4));

    // Pending kept > 8 flips m8 to false so gdn_conv_anchor (16-step) never reuses m8 graph
    slots_buf[0].pending_kept = 9;
    const k3_wide = build(&m, &st, &seg3, false);
    try std.testing.expect(!k3_wide.m8);

    // >8 allSingle streams with stale pending_kept stay non-anchored (Engine.round flushes pending first)
    var seg9: [9]forward.Seg = undefined;
    for (&seg9, 0..) |*s, i| s.* = .{ .c = &cs[i], .tokens = &t1, .pos = 10 };
    const k9 = build(&m, &st, &seg9, false);
    try std.testing.expect(k9.slot_agnostic and !k9.anchored);
    try std.testing.expectEqual(@as(u32, 9), k9.count);

    // Tree and 1-stream rounds stay per-slot
    const k_tree = build(&m, &st, &seg3, true);
    try std.testing.expect(!k_tree.slot_agnostic and k_tree.tree);
    const seg1 = [_]forward.Seg{.{ .c = &cs[3], .tokens = &t5, .pos = 10 }};
    const k1 = build(&m, &st, &seg1, false);
    try std.testing.expect(!k1.slot_agnostic);
}
