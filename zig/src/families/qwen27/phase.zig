const std = @import("std");
const mtl = @import("metal");
pub const Table = @import("rope_freq").phase.device.MetalTable(mtl);
pub fn init(a: std.mem.Allocator, d: mtl.Device, c: anytype) !Table {
    const on = try @import("sys").environment.read(bool, "TF_DRAFT_ROPE_EXACT", false);
    return switch (c.rope) {
        .plain => Table.init(a, d, c.max_position + 512, c.rope_dims, c.rope_theta, on),
        .yarn => |y| Table.initFrequencies(a, d, c.max_position + 512, &y.freq, on),
    };
}
