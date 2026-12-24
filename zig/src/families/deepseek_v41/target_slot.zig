//! A GpuTarget slot's per-prompt state: its first token's grammar bits and a hand-off's armed export point.
const iface = @import("draft/iface.zig");
const gg = @import("grammar_gpu.zig");
const GpuTarget = @import("target.zig").GpuTarget;

/// The slot's first token's bits, once (empty: none).
pub fn takeFirst(t: *GpuTarget, slot: u32) []const u32 {
    if (slot >= t.first_bits.len) return &.{};
    defer t.first_bits[slot] = &.{};
    return t.first_bits[slot];
}

/// Rank 0, before a forward's picks: its masked rows; none clears what an earlier forward staged.
pub fn stage(t: *GpuTarget, rows: []const gg.Row) !void {
    const g = t.grammar orelse return if (rows.len > 0) error.StructuresUnsupported else {};
    try g.stage(rows);
}

/// Before a prompt's pick: its last row `row` drawn among `bits` (empty: unmasked).
pub fn stageLast(t: *GpuTarget, row: u32, bits: []const u32) !void {
    return t.stage(if (bits.len > 0) &.{.{ .row = row, .bits = bits }} else &.{});
}

pub fn arm(p: *anyopaque, slot: u32, cut: ?iface.Target.Cut) void {
    const t: *GpuTarget = @ptrCast(@alignCast(p));
    if (slot < t.cut.len) t.cut[slot] = cut;
}

/// The slot's armed export point, once: it stands after the prompt's tokens but the last (a hand-off's cut).
pub fn runCut(t: *GpuTarget, slot: u32) void {
    if (slot >= t.cut.len) return;
    const c = t.cut[slot] orelse return;
    t.cut[slot] = null;
    c.run(c.ptr);
}

/// A hand-off's armed cut hears of each prompt segment the GPU finishes, so its export streams while the rest prefills.
pub fn listenCut(t: *GpuTarget, slot: u32) void {
    if (slot < t.cut.len) if (t.cut[slot]) |c| if (c.progress) |progress| {
        t.f.segment_done = .{ .ptr = c.ptr, .run = progress };
    };
}
