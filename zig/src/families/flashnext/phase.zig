const std = @import("std");
const sources = @import("kernel_sources");
const rotary = @import("rotary_config.zig");
pub fn enabled() bool {
    return @import("sys").environment.read(bool, "TF_DRAFT_ROPE_EXACT", false) catch false;
}
pub fn source(a: std.mem.Allocator, text: []const u8) ![]const u8 {
    return sourceMode(a, text, enabled());
}
pub fn sourceMode(a: std.mem.Allocator, text: []const u8, on: bool) ![]const u8 {
    if (!on or std.mem.indexOf(u8, text, "tf_rotary_scalar") == null) return text;
    const old = sources.flashnext_rotary_scalar;
    if (std.mem.count(u8, text, old) != 1) return error.RotarySourceMismatch;
    const body = std.mem.indexOf(u8, old, ") {") orelse return error.RotarySourceMismatch;
    const replacement = try std.mem.concat(a, u8, &.{
        old[0 .. body + 3],
        "\n  const ulong at = 35ul + ulong(position) * 64ul + 2ul * uint(i);\n" ++
            "  const float co = LOG2BASE[at], si = LOG2BASE[at + 1ul];\n" ++
            "  const float scale = LOG2BASE[2];\n" ++
            "  return {0.0f, 0.0f, co, si, co * scale, si * scale};\n}\n",
    });
    defer a.free(replacement);
    const changed = try std.mem.replaceOwned(u8, a, text, old, replacement);
    defer a.free(changed);
    const first = try std.mem.replaceOwned(u8, a, changed, "const constant float* LOG2BASE", "const device float* LOG2BASE");
    defer a.free(first);
    return std.mem.replaceOwned(u8, a, first, "constant float* LOG2BASE", "device const float* LOG2BASE");
}
pub fn words(a: std.mem.Allocator, positions: usize, log2base: f32, factor: f64, trained: usize) ![]f32 {
    const header = rotary.table(log2base, factor, trained);
    var freq: [32]f32 = undefined;
    for (&freq, 0..) |*f, i| f.* = if (header[1] != 0) header[3 + i] else @floatCast(std.math.pow(f64, 2, -@as(f64, @floatFromInt(i)) / 32 * @as(f64, log2base)));
    const table = try @import("rope_freq").phase.tableFrequencies(a, positions, &freq, 1);
    defer a.free(table);
    const out = try a.alloc(f32, rotary.words + table.len);
    @memcpy(out[0..rotary.words], &header);
    @memcpy(out[rotary.words..], table);
    return out;
}
