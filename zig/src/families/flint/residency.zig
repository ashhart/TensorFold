//! One initial inventory and a stable follow hook for every served Flint cache and saved state.
const std = @import("std");
const mtl = @import("metal");
const Inventory = mtl.resident.streams.Inventory("flint", true, appendFamily);

/// Weights, routers and scratches in one residency set for the keepalive, if the 70% limit holds them.
pub const hold = Inventory.hold;
pub const drop = Inventory.drop;

fn appendFamily(h: anytype, list: *std.ArrayList(mtl.Buffer)) !void {
    const m = h.model;
    for (m.weights.layers) |l| if (l.ffn == .moe) try list.append(h.gpa, l.ffn.moe.router);
    try list.append(h.gpa, m.weights.no_bias);
    try list.appendSlice(h.gpa, m.weights.stacked.items);
    try mtl.resident.fields.append(h.gpa, list, &h.metal.scratch);
    try mtl.resident.fields.append(h.gpa, list, &h.metal.prompt);
    if (h.drafter) |d| try d.buffers(list);
}
