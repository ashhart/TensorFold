//! Pure absorption geometry, separate from verification and head-depth budgets; no execution or activation.
const std = @import("std");
const r = @import("shared_mtp_records.zig");
pub const Span = struct { at: u64, shift: u64, offset: usize, rows: usize, done: usize = 0 };
pub const Segment = struct { index: u8, key: r.Key, at: u64, head_at: u64, offset: usize, rows: u8 };
pub const Wave = struct {
    ticket: u64 = 0,
    items: [8]Segment = undefined,
    count: u8 = 0,
    rows: u16 = 0,
    next_cursor: usize = 0,
};
/// Preview only: at most eight distinct lanes, each one's next contiguous 1..16 rows, at most 128 total.
pub fn plan(selected: []const r.SelectedLane, spans: []const Span, cursor: usize) !Wave {
    if (selected.len != spans.len or selected.len > 128) return error.InvalidPlan;
    if (selected.len == 0) return .{};
    if (cursor >= selected.len) return error.InvalidPlan;
    var seen: [128]bool = @splat(false);
    for (selected, spans) |s, v| {
        if (s.key.slot >= 128 or seen[s.key.slot] or v.done > v.rows or v.shift > v.at) return error.InvalidPlan;
        seen[s.key.slot] = true;
        const end = try std.math.add(u64, v.at, @intCast(v.rows));
        _ = try std.math.add(usize, v.offset, v.rows);
        if (end > s.context) return error.InvalidPlan;
    }
    var w: Wave = .{};
    for (0..selected.len) |j| {
        const i = (cursor + j) % selected.len;
        const v = spans[i];
        if (v.done == v.rows) continue;
        const n: u8 = @intCast(@min(16, v.rows - v.done, 128 - w.rows));
        const at = v.at + v.done;
        w.items[w.count] = .{ .index = @intCast(i), .key = selected[i].key, .at = at, .head_at = at - v.shift, .offset = v.offset + v.done, .rows = n };
        w.count += 1;
        w.rows += n;
        w.next_cursor = (i + 1) % selected.len;
        if (w.count == 8) break;
    }
    return w;
}
