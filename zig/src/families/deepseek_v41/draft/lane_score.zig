//! Decision scoring borrows a free serving slot on the lane thread.
const ln = @import("lanes.zig");
const Backend = @import("lanes").backend.Backend;
const retire = @import("lane_retire.zig");

pub fn table(comptime base: Backend.VTable, enabled: bool) *const Backend.VTable {
    const tables = struct {
        const plain = base;
        const scored = blk: {
            var result = base;
            result.score = score;
            break :blk result;
        };
    };
    return if (enabled) &tables.scored else &tables.plain;
}

fn score(ptr: *anyopaque, ids: []const u32, labels: []const u32, logits: []f64, mass: bool) anyerror!f64 {
    const x: *ln.Lanes = @ptrCast(@alignCast(ptr));
    const run = x.target.vtable.score orelse return error.Unsupported;
    retire.recover(x);
    const slot = x.free.pop() orelse return error.NoSlot;
    const state = x.gpa.create(ln.St) catch |err| {
        x.free.appendAssumeCapacity(slot);
        return err;
    };
    state.* = .{ .slot = slot };
    x.by_slot[slot] = state;
    x.retired[slot] = true;
    defer _ = retire.retire(x, state);
    try x.settle();
    return run(x.target.ptr, slot, ids, labels, logits, mass);
}

test "DeepSeek decisions: borrow only a free slot and retire a failed read" {
    const std = @import("std");
    const lanes = @import("lanes");
    const twin = @import("twin.zig");
    const a = std.testing.allocator;
    const t = try twin.Twin.init(a, .{}, 2);
    defer t.deinit();
    const d = try twin.Drafter.init(a, t, 2);
    defer d.deinit();
    var costs = try @import("costs.zig").defaults(a, 64);
    defer costs.deinit(a);

    const plain = t.target();
    var vt = plain.vtable.*;
    vt.score = struct {
        fn run(p: *anyopaque, slot: u32, ids: []const u32, labels: []const u32, logits: []f64, mass: bool) !f64 {
            const model: *twin.Twin = @ptrCast(@alignCast(p));
            _ = try model.target().prefill(slot, ids, null, ids.len);
            if (ids[0] == 9) return error.PlantedReadFailure;
            var values: [48]f32 = undefined;
            const taps = model.target().taps(slot);
            const hidden: [*]const f32 = @ptrFromInt(taps.address);
            const last = (ids.len - 1) * model.dims.dim;
            model.logits(hidden[last..][0..model.dims.dim], ids[ids.len - 1], &values);
            return @import("../logprob_pipe.zig").labels(&values, labels, logits, mass);
        }
    }.run;
    const x = try ln.Lanes.init(a, .{ .ptr = plain.ptr, .vtable = &vt }, d.pass(), costs, .{ .shape = d.shape, .slots = 2 });
    defer x.deinit();
    var live = try lanes.Stream.init(a, .{ .id = "live-chat", .prompt = &.{ 1, 2 }, .max_new = 4 });
    defer live.deinit(a);
    try ln.Lanes.prefill(x, &live);
    defer ln.Lanes.release(x, &live);

    const active = x.state(&live).?;
    const first = active.first;
    const available = x.free.items[0];
    var out: [2]f64 = undefined;
    const scorer = x.backend().vtable.score.?;
    try std.testing.expectError(error.PlantedReadFailure, scorer(x, &.{9}, &.{ 2, 4 }, &out, false));
    try std.testing.expectEqualSlices(u32, &.{available}, x.free.items);
    try std.testing.expect(x.by_slot[available] == null);
    _ = try scorer(x, &.{ 2, 3 }, &.{ 2, 4 }, &out, true);
    try std.testing.expect(std.math.isFinite(out[0]) and std.math.isFinite(out[1]));
    try std.testing.expectEqualSlices(u32, &.{available}, x.free.items);
    try std.testing.expectEqual(first, x.state(&live).?.first);
}
