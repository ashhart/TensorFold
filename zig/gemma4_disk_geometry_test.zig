//! The native disk layout on the served geometries: owning layers only, the bytes snapshot.bytes counts.
const std = @import("std");
const cfg = @import("src/families/gemma4/config.zig");
const layout = @import("src/native/gemma4_disk_layout.zig");

test "Gemma disk: E4B, 12B and 31B states count their owning heads and their bytes" {
    const Part = struct { bytes: u64, row: u32 };
    var out: std.ArrayList(Part) = .empty;
    defer out.deinit(std.testing.allocator);
    for ([_]cfg.Geometry{ cfg.e4b, cfg.unified12b, cfg.dense31b }) |geo| for ([_]u32{ 1, 600, 1600, 4096 }) |at| {
        out.clearRetainingCapacity();
        const total = try layout.append(cfg, geo, at, &out, std.testing.allocator);
        // snapshot.bytes' sum: K and V of every head of every owning layer, all positions global, the window sliding.
        var want: u64 = 0;
        var heads: usize = 0;
        for (0..geo.cacheLayers()) |i| {
            const rows: u64 = if (cfg.global(i)) at else @min(at, cfg.window);
            want += 2 * geo.kvHeads(i) * rows * cfg.headDim(i) * 2;
            heads += 2 * geo.kvHeads(i);
        }
        try std.testing.expectEqual(want, total);
        try std.testing.expectEqual(heads, out.items.len);
    };
    // E4B at position 1: 20 sliding and 4 global owners, 57,344 bytes (42 layers would be 100,352).
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u64, 57344), try layout.append(cfg, cfg.e4b, 1, &out, std.testing.allocator));
}
