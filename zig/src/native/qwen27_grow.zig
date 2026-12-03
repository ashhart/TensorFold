//! Backend.grow for the paged Qwen 27B slots: a stream whose next rows find no KV page ends before its round.
const std = @import("std");
const lanes = @import("tensorfold").lanes;
const Metal = @import("qwen27_lanes.zig").Metal;
const promoteDue = @import("qwen27_slots.zig").promoteDue;

/// Backend.grow: a paged slot holds the pages of every row `w` writes, its tree's included; false ends its stream.
pub fn grow(ptr: *anyopaque, w: lanes.backend.Window) bool {
    const b: *Metal = @ptrCast(@alignCast(ptr));
    if (b.runner.kv == null) return true;
    b.settle() catch return true; // verify meets the same failure and reports it as it does today
    promoteDue(b); // as verify would: the slot the round writes
    const slot = b.slotFor(w.stream) catch return true;
    const from = b.runner.offsets[slot];
    const to = from + @as(u32, @intCast(w.rows()));
    b.runner.cover(slot, to) catch |err| {
        b.outgrown += 1;
        std.log.warn("qwen27: slot {d} found no KV pages for rows {d}..{d} ({s}); its stream ends with length ({d} so far)", .{ slot, from, to, @errorName(err), b.outgrown });
        return false;
    };
    return true;
}
