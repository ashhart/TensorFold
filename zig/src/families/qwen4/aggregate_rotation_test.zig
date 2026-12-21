const std = @import("std");
const L = @import("core").lanes;
const numeric = @import("numeric_engine_test.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const E = @import("engine.zig").Engine(n.G);
const D = @import("numeric_lanes_test.zig").D;
const A = @import("lanes_adapter.zig").Adapter(E, D, L);
const t = std.testing;
const a = t.allocator;
test "Qwen4 aggregate prefill: split frames retain unallocated rollback projections through prompt chunks" {
    var f = try numeric.Fixture.openFrameRotation();
    defer f.deinit();
    var drawer: D = .{};
    var adapter = try A.init(a, f.e, &drawer);
    defer adapter.deinitDrained();
    adapter.aggregate_prefill = true;
    f.e.plan.rows = 16;
    var ids: [25]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 7 + 1) % f.e.c.vocab);
    var left = try L.Stream.init(a, .{ .id = "left", .prompt = ids[0..25], .max_new = 4 });
    defer left.deinit(a);
    var right = try L.Stream.init(a, .{ .id = "right", .prompt = ids[3..20], .max_new = 4 });
    defer right.deinit(a);
    const b = adapter.backend();
    defer b.release(&left);
    defer b.release(&right);
    const pending = try f.e.pendingDeviceReservation();
    try t.expect(pending > 0);
    const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
    try t.expect(try many(b.ptr, &.{ &left, &right }));
    try t.expectEqual(pending, try f.e.pendingDeviceReservation());
    for ([_]*L.Stream{ &left, &right }) |stream| {
        const lane = try adapter.find(stream);
        try t.expectEqual(stream.prompt_len, lane.slot.?.state.pos);
        try t.expect(lane.slot.?.state.frameRotation().?.rollback_projections == null);
        try t.expect(lane.slot.?.has_logits);
    }
}
