//! Checkpoints a family reads the config of and does not serve yet: the sentence every command refuses them with.
const std = @import("std");

/// Why `model_type` is recognized and not served, or null when no such family is known.
pub fn why(model_type: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, model_type, "glm_loop"))
        return "GLM-5.4 (glm_loop) is recognized and not served yet: running its middle layers twice, its three-axis image positions and its image tower are missing";
    return null;
}

/// The line `info`, `plan` and `pull` print for `model` when no registered family serves its `model_type`.
pub fn print(w: *std.Io.Writer, model: []const u8, model_type: []const u8) !void {
    if (why(model_type)) |reason| return w.print("{s}: {s}\n", .{ model, reason });
    try w.print("{s}: no registered Zig family serves model_type {s}; the 0.6 line may: tensorfold@0.6\n", .{ model, model_type });
}

test "unserved: GLM-5.4 is named with what is missing; any other type keeps the registry's line" {
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try print(&w, "org/m", "glm_loop");
    try std.testing.expectStringStartsWith(w.buffered(), "org/m: GLM-5.4 (glm_loop) is recognized and not served yet:");
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "0.6") == null);
    w.end = 0;
    try print(&w, "org/m", "gemma3n");
    try std.testing.expectEqualStrings("org/m: no registered Zig family serves model_type gemma3n; the 0.6 line may: tensorfold@0.6\n", w.buffered());
    for ([_][]const u8{ "glm_moe_dsa", "glm5_next", "glm_loop_text", "" }) |t| try std.testing.expect(why(t) == null);
}
