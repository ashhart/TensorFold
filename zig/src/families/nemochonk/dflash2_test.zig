//! Host unit tests for NemoChonk DFlash2 drafter facts, open lifecycle, and snapshot sizing.
const std = @import("std");
const lanes = @import("lanes");
const st = @import("dflash2_state.zig");
const Drafter = @import("dflash2.zig").Drafter;

const Stream = lanes.Stream;

test "NemoChonk DFlash2 Drafter facts expose fixed 15-token block, resumable cache, and calibrated verify costs" {
    const t = std.testing;
    var d: Drafter = .{
        .gpa = t.allocator,
        .device = undefined,
        .queue = undefined,
        .k = undefined,
        .target = undefined,
        .loaded = .{ .gpa = t.allocator, .arena = std.heap.ArenaAllocator.init(t.allocator), .config = .{}, .owned = .{ .gpa = t.allocator }, .weights = undefined },
        .pipes = undefined,
        .scratch = undefined,
        .step_ms = 0.10,
    };
    defer d.loaded.arena.deinit();
    const iface = d.drafter();
    try t.expect(!iface.fresh_only);
    try t.expect(iface.vtable.draft_round != null and iface.vtable.tree != null);
    try t.expectEqualSlices(u32, &.{ 0, 10, 19, 29, 39 }, iface.taps());
    const f = iface.facts();
    try t.expect(f.fixed_block and f.prefill_warm_last_row and !f.plain_guard);
    try t.expectEqual(@as(u32, 15), f.depth);
    try t.expectEqual(@as(u32, 15), f.tree_nodes);
    try t.expect(f.window_costs.len >= 5);
    var fake_stream: Stream = undefined;
    const restored = try t.allocator.create(st.Lane);
    restored.* = .{ .from = 0, .end = 43, .opened_early = true };
    try d.lanes.put(t.allocator, &fake_stream, restored);
    defer {
        if (d.lanes.fetchRemove(&fake_stream)) |e| t.allocator.destroy(e.value);
        d.lanes.deinit(t.allocator);
    }
    try iface.vtable.open(&d, &fake_stream);
    try t.expect(!restored.opened_early);
    try t.expectError(error.DraftStreamOpen, iface.vtable.open(&d, &fake_stream));
    try t.expectEqual(@as(u64, 43 * 5 * 2048 * 2), d.snapBytes(43));
}
