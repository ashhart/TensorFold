const std = @import("std");
const mtl = @import("metal");
const common = @import("metal_dense.zig");
pub fn upload(b: *common.Buffers, positions: u32, frequencies: anytype) !?mtl.Buffer {
    if (!try @import("sys").environment.read(bool, "TF_DRAFT_ROPE_EXACT", false)) return null;
    const words = try @import("rope_freq").phase.tableFrequencies(b.a, @as(usize, positions) + 512, &frequencies, 1);
    defer b.a.free(words);
    return try b.upload(std.mem.sliceAsBytes(words));
}
