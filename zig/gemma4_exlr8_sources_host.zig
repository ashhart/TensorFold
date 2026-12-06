//! Check actual source geometry without linking the device constructors.
const std = @import("std");
const g = @import("core").gemma4;

test "Gemma EXLR8 source geometry preserves separate global K and V and legacy source bytes" {
    const t = std.testing;
    const a = t.allocator;
    const src = try g.kernels.glueSource(a, g.config.e4b, true, false, 16);
    defer a.free(src);
    for ([_][]const u8{ "#define D 2560\n", "#define NK 2\n", "#define VK 0\n", "#define W 6144\n", "#define EB 16\n" }) |part| try t.expect(std.mem.indexOf(u8, src, part) != null);
    const legacy = try g.kernels.glueSource(a, g.config.dense31b, true, false, 4);
    defer a.free(legacy);
    for ([_][]const u8{ "#define VK 1\n", "#define W 18432\n", "#define EB 4\n" }) |part| try t.expect(std.mem.indexOf(u8, legacy, part) != null);
}
