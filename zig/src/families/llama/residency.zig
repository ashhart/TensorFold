//! One initial inventory and a stable follow hook for every served Llama cache and saved state on Metal.
const std = @import("std");
const mtl = @import("metal");
const Inventory = mtl.resident.streams.Inventory("llama", true, appendFamily);

/// Weights, tables and scratches, the drafter's too, in one residency set for the keepalive, under the 70% limit.
pub const hold = Inventory.hold;
pub const drop = Inventory.drop;

fn appendFamily(h: anytype, list: *std.ArrayList(mtl.Buffer)) !void {
    const m = h.model;
    if (m.tfq5_store) |*s| {
        try list.append(h.gpa, s.tables);
        for (s.buffers.items) |buf| try list.append(h.gpa, buf);
    }
    try list.append(h.gpa, m.inv);
    try mtl.resident.fields.append(h.gpa, list, &h.metal.scratch);
    try mtl.resident.fields.append(h.gpa, list, &h.metal.prompt);
    if (h.drafter) |d| {
        for (d.model.checkpoint.shards.items) |sh| try list.append(h.gpa, sh.buffer);
        try list.append(h.gpa, d.model.inv);
        try list.append(h.gpa, d.tokens);
        try mtl.resident.fields.append(h.gpa, list, &d.scratch);
        try mtl.resident.fields.append(h.gpa, list, &d.prompt);
    }
}
