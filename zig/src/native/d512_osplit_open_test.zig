//! Openers refuse TF_CUDA_PREFILL_D512_OSPLIT by name where no CUDA MLA prompt tiles run; 0 and unset change nothing.
const std = @import("std");
const api = @import("engine_api");
const name = "TF_CUDA_PREFILL_D512_OSPLIT";

/// `open` at 1, malformed, 0 and unset: 1 earns `one` (null: passes, as 0 does) and past the check `later` begins.
pub fn check(comptime open: anytype, o: api.Open, one: ?[]const u8, later: []const u8) !void {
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
        if (std.mem.eql(u8, value, "1") and one != null) {
            try std.testing.expectEqualStrings(one.?, why);
        } else if (std.mem.eql(u8, value, "0") or std.mem.eql(u8, value, "1")) {
            try std.testing.expect(std.mem.startsWith(u8, why, later));
            try std.testing.expect(std.mem.indexOf(u8, why, name) == null);
        } else {
            try std.testing.expect(std.mem.startsWith(u8, why, name ++ "=\""));
        }
    }
}
