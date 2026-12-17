//! One initial inventory and a stable follow hook for every served Step5 cache and saved state.
const std = @import("std");
const mtl = @import("metal");
const Inventory = mtl.resident.streams.Inventory("step5", false, appendFamily);

/// Weights, routers, scratches and tower buffers in one residency set for the keepalive, if the 70% limit holds them.
pub const hold = Inventory.hold;
pub const drop = Inventory.drop;

fn appendFamily(h: anytype, list: *std.ArrayList(mtl.Buffer)) !void {
    const m = h.model;
    for (m.weights.layers) |l| if (l.ffn == .moe) try list.append(h.gpa, l.ffn.moe.router);
    try mtl.resident.fields.append(h.gpa, list, &h.metal.scratch);
    try mtl.resident.fields.append(h.gpa, list, &h.metal.prompt);
    if (m.vision) |v| try list.appendSlice(h.gpa, &.{ v.owned, v.scratch, v.patches.buf });
}
