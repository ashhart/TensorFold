//! The manifest path validates the original Gemma geometry while leaving legacy affine admission unchanged.
const std = @import("std");
pub fn parse(comptime cfg: type, a: std.mem.Allocator, bytes: []const u8) !cfg.Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadGemmaConfig;
    const alloc = parsed.arena.allocator();
    const quant = try std.json.parseFromSliceLeaky(std.json.Value, alloc, "{\"bits\":4,\"group_size\":64}", .{});
    try parsed.value.object.put(alloc, "quantization", quant);
    _ = parsed.value.object.swapRemove("quantization_config");
    const scaffold = try std.json.Stringify.valueAlloc(a, parsed.value, .{});
    defer a.free(scaffold);
    const c = try cfg.parse(a, scaffold);
    if (!std.mem.eql(u8, c.geo.name, cfg.e4b.name)) return error.GemmaExlr8Geometry;
    return c;
}
pub fn read(comptime cfg: type, a: std.mem.Allocator, io: std.Io, dir: []const u8) !cfg.Config {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(bytes);
    return parse(cfg, a, bytes);
}
