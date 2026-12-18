//! Compile the Metal 4 encoder, model init, and forward paths for aarch64-macos without linking frameworks.
const std = @import("std");
const mtl = @import("metal4.zig");
const model = @import("model.zig");

export fn checkModelForwardMacos(ctx: *mtl.Context, dir: [*]const u8, len: usize, rows: u32) void {
    var m = model.Model.init(std.heap.page_allocator, ctx, dir[0..len], .{}) catch return;
    defer m.deinit();
    m.executeForward(rows, true, true, false, false, false, 0, 0.0) catch return;
}

const drafter = @import("drafter.zig");

export fn checkDrafterMacos(d: *drafter.Drafter, tree: *drafter.DraftTree, slot: u32, pos: u32, rows: u32) void {
    d.flushBacklog() catch return;
    d.runContextAppend(slot, pos, rows) catch return;
    d.propose(0, 15, tree) catch return;
}
