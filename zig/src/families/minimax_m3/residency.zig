//! One initial inventory and a stable follow hook for every served MiniMax-M3 cache and saved state.
const std = @import("std");
const mtl = @import("metal");
const Inventory = mtl.resident.streams.Inventory("minimax_m3", false, appendFamily);

/// Weights and scratches in one residency set for the keepalive, if the 70% limit holds them.
pub const hold = Inventory.hold;
pub const drop = Inventory.drop;

fn appendFamily(h: anytype, list: *std.ArrayList(mtl.Buffer)) !void {
    const m = h.model;
    if (m.vision) |v| try list.appendSlice(h.gpa, &v.buffers());
    try mtl.resident.fields.append(h.gpa, list, &h.metal.scratch);
    try mtl.resident.fields.append(h.gpa, list, &h.metal.prompt);
}
