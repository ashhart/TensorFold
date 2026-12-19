const std = @import("std");
const Allocator = std.mem.Allocator;

/// Validates Mistral 5 / NemoChonk params.json and returns a synthetic config.json for family admission.
pub fn syntheticConfig(a: Allocator, err_out: *std.Io.Writer, repo: []const u8, params_bytes: []const u8) !?[]const u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, a, params_bytes, .{}) catch {
        try err_out.print("{s}: params.json must be a JSON object; refusing\n", .{repo});
        return null;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try err_out.print("{s}: params.json must be a JSON object; refusing\n", .{repo});
        return null;
    }
    const obj = parsed.value.object;
    if (obj.get("hybrid_layer_pattern") != null and obj.get("gdp") != null) {
        return "{\"model_type\":\"mistral_large5\"}";
    }
    try err_out.print("{s}: params.json is not a supported Mistral 5 checkpoint; refusing\n", .{repo});
    return null;
}
