const std = @import("std");
const lanes = @import("lanes");
const mtl = @import("metal");
const Metal = @import("backend.zig").Metal;
const prefill = @import("backend_prefill.zig");
const snapshot = @import("snapshot.zig");
const State = @import("state.zig").State;
const Config = @import("config.zig").Config;

test "idle prefix: cold reclaim clears written rows after eviction" {
    try checkReclaim(.eviction);
}

test "idle prefix: cold reclaim clears written rows after cancelled release" {
    try checkReclaim(.cancelled);
}

fn checkReclaim(cause: enum { eviction, cancelled }) !void {
    const t = std.testing;
    const a = t.allocator;
    const cap = 6;
    const high = 4;
    const ids = [_]u32{ 1, 2, 3 };
    var recorder: mtl.Record = .{ .gpa = a };
    defer recorder.deinit();
    const device = recorder.device();
    const c: Config = .{
        .hidden = 2,
        .vocab = 4,
        .num_gdp = 1,
        .num_dsa = 1,
        .gdp_heads = 1,
        .gdp_qk_dim = 2,
        .gdp_v_dim = 2,
        .gdp_conv = 2,
        .gdp_householder = 1,
    };
    var state = try State.init(a, device, c, .{ .slots = 2, .max_ctx = cap }, true);
    defer state.deinit();
    const last = try device.buffer(2 * c.vocab * @sizeOf(f32), 0);
    defer last.deinit();
    const hidden = try device.buffer(2 * c.hidden * @sizeOf(u16), 0);
    defer hidden.deinit();
    var graph: @import("graph.zig").Graph = undefined;
    graph.c = c;
    var slots: [2]@import("backend.zig").Slot = @splat(.{});
    defer for (slots) |slot| {
        if (slot.prefix) |prefix| prefix.deinit(a);
    };
    var m: Metal = .{
        .a = a,
        .graph = &graph,
        .device = device,
        .queue = recorder.queue(),
        .k = undefined,
        .state = state,
        .scratch = undefined,
        .slots = &slots,
        .use_mtp = true,
        .last = last,
        .slot_h_last = hidden,
        .slot_verify_h = undefined,
        .resident = null,
        .draft_ev = undefined,
        .values = &.{},
    };

    var old = try lanes.Stream.init(a, .{ .id = "old", .prompt = &ids, .max_new = 1 });
    defer old.deinit(a);
    var neighbor = try lanes.Stream.init(a, .{ .id = "neighbor", .prompt = &.{2}, .max_new = 1 });
    defer neighbor.deinit(a);
    const slot = try m.acquire(&old);
    try t.expectEqual(@as(u32, 0), slot);
    try t.expectEqual(@as(u32, 1), try m.acquire(&neighbor));

    const target = m.state.dsa[0];
    const mtp = m.state.mtp_dsa.?;
    const buffers = [_]mtl.Buffer{ target.kv, target.ix, mtp.kv, mtp.ix };
    const widths = [_]usize{ 1024, 256, 1024, 256 };
    for (buffers, widths) |buf, width| {
        const all = buf.slice(u8, 2 * cap * width);
        @memset(all, 0xa5);
        @memset(all[0 .. high * width], 0x5a);
    }
    m.state.streams[slot].pos = ids.len;
    slots[slot].high = high;
    slots[slot].prefix = try snapshot.saveBoundary(a, &m.state, slot, .{ .ids = &ids, .identity = .{} }, m.hLastBytes(slot), m.logits(slot), 0);

    old.finished = true;
    old.reason = if (cause == .eviction) .stop else .cancelled;
    prefill.release(&m, &old);
    if (cause == .eviction) {
        try t.expect(slots[slot].prefix != null);
        m.trimIdle(0);
    }
    try t.expect(slots[slot].stream == null and slots[slot].prefix == null);
    try t.expectEqual(@as(u32, high), slots[slot].high);

    var fresh = try lanes.Stream.init(a, .{ .id = "fresh", .prompt = &.{3}, .max_new = 1 });
    defer fresh.deinit(a);
    try t.expectEqual(slot, try m.acquire(&fresh));
    for (buffers, widths) |buf, width| {
        const all = buf.slice(u8, 2 * cap * width);
        try t.expect(std.mem.allEqual(u8, all[0 .. high * width], 0));
        try t.expect(std.mem.allEqual(u8, all[high * width ..], 0xa5));
    }
    try t.expectEqual(@as(u32, 0), slots[slot].high);
    try t.expectEqual(@as(u32, 0), m.state.streams[slot].pos);
    try t.expect(slots[1].stream == &neighbor);
}
