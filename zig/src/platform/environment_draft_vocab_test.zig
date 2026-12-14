//! Strict startup validation before model or device work.
const std = @import("std");
const e = @import("environment.zig");
const One = struct {
    name: []const u8,
    raw: ?[]const u8,
    pub fn get(s: @This(), key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, s.name, key)) s.raw else null;
    }
};
test "environment: registered candidate setting rejects blank and malformed startup input" {
    const a = std.testing.allocator;
    {
        const name = "TF_DFLASH2_PRUNED_VOCAB";
        for ([_]?[]const u8{ null, "0", "1", "65536", "98304", "131072" }) |raw| try std.testing.expect((try e.refusal(a, One{ .name = name, .raw = raw }, .{ .metal = true })) == null);
        for ([_][]const u8{ "", " ", "\t", "-1", "true", " 1", "1 ", "4294967296", "1.0" }) |raw| {
            try std.testing.expectError(error.InvalidEnvironment, e.parse(name, raw));
            const why = (try e.refusal(a, One{ .name = name, .raw = raw }, .{ .metal = true })).?;
            defer a.free(why);
            try std.testing.expect(std.mem.indexOf(u8, why, name) != null);
        }
    }
    {
        const name = "TF_DRAFTER_VOCAB_SLICE";
        try std.testing.expectEqual(@as(?[]const u8, null), try e.path(name, null));
        try std.testing.expectEqual(@as(?[]const u8, null), try e.path(name, ""));
        try std.testing.expectEqualStrings("slices/top32k.tfdvsl", (try e.path(name, "slices/top32k.tfdvsl")).?);
        for ([_]?[]const u8{ null, "", "slices/top32k.tfdvsl" }) |raw| {
            try std.testing.expect((try e.refusal(a, One{ .name = name, .raw = raw }, .{ .metal = true })) == null);
            try std.testing.expect((try e.refusal(a, One{ .name = name, .raw = raw }, .{ .cuda = true })) == null);
        }
        for ([_][]const u8{ "bad\npath", "bad\x01path" }) |raw| {
            try std.testing.expectError(error.InvalidEnvironment, e.path(name, raw));
            const why = (try e.refusal(a, One{ .name = name, .raw = raw }, .{ .cuda = true })).?;
            defer a.free(why);
            try std.testing.expect(std.mem.indexOf(u8, why, name) != null);
        }
    }
}

test "environment: TF_DRAFTER_VOCAB_SLICE=0 passes startup, and the shared path parser still reads 0 as text" {
    const a = std.testing.allocator;
    const name = "TF_DRAFTER_VOCAB_SLICE";
    try std.testing.expectEqualStrings("0", (try e.path(name, "0")).?);
    try std.testing.expectEqualStrings("0", (try e.path("TF_X_PROBE_CACHE_DIR", "0")).?);
    for ([_]e.Flags{ .{ .metal = true }, .{ .cuda = true } }) |flags| {
        try std.testing.expect((try e.refusal(a, One{ .name = name, .raw = "0" }, flags)) == null);
    }
}
