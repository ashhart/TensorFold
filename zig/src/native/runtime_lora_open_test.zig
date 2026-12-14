//! Device openers refuse TF_RUNTIME_LORA_UNMERGED=1 and malformed text by name, before checkpoint or device work.
const std = @import("std");
const api = @import("engine_api");
const name = "TF_RUNTIME_LORA_UNMERGED";

/// `open` over `o` with the setting at 1, malformed, 0 and unset; `later` begins the refusal `o` earns past the check.
pub fn check(comptime open: anytype, o: api.Open, later: []const u8) !void {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const setters = @import("sys").env;
    const gpa = std.testing.allocator;
    const saved: ?[:0]u8 = if (std.c.getenv(name)) |v| try gpa.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved) |v| {
        _ = setters.setenv(name, v, 1);
        gpa.free(v);
    } else {
        _ = setters.unsetenv(name);
    };
    for ([_]?[:0]const u8{ "1", "", " ", "2", "01", "true", "on", "0", null }) |raw| {
        if (raw) |v| try std.testing.expectEqual(@as(c_int, 0), setters.setenv(name, v, 1)) else _ = setters.unsetenv(name);
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        var why: []const u8 = "";
        try std.testing.expect((try open(arena.allocator(), gpa, std.testing.io, o, &why)) == null);
        errdefer std.debug.print("{s} with {s}={?s}: {s}\n", .{ o.model_type, name, raw, why });
        const value = raw orelse "0";
        if (std.mem.eql(u8, value, "1")) {
            try std.testing.expectEqualStrings(@import("sys").runtime_lora.unwired, why);
        } else if (std.mem.eql(u8, value, "0")) {
            try std.testing.expect(std.mem.startsWith(u8, why, later));
            try std.testing.expect(std.mem.indexOf(u8, why, name) == null);
        } else {
            try std.testing.expect(std.mem.startsWith(u8, why, name ++ "="));
            try std.testing.expect(!std.mem.eql(u8, why, @import("sys").runtime_lora.unwired));
        }
    }
}
