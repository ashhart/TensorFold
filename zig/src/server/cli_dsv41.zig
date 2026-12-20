//! DeepSeek-V4.1's start-up inputs as serve flags, so `--confidential` (no `TF_*` environment) can start it.
const std = @import("std");
const cli = @import("cli.zig");
const sys = @import("sys");

const Args = cli.Args;
const Usage = cli.Usage;
const fail = cli.fail;
const Allocator = std.mem.Allocator;

/// Every build parses them: a build without DeepSeek hands the same argv to tensorfold-dsv41 (dsv41_handoff.zig).
pub const flags = [_]cli.Flag{
    .{ .name = "--dsv41-assets", .path = true, .native = true },
    .{ .name = "--dsv41-engram-dir", .path = true, .native = true },
    .{ .name = "--experimental", .choices = &.{"deepseek"}, .native = true },
};

/// The setting each flag stands for, in `flags` order.
pub const settings = [_][:0]const u8{ "TF_DSV41_ASSETS", "TF_DSV41_ENGRAM_DIR", "TF_EXPERIMENTAL" };

/// The flags' values on `out`, each also set as its setting (the flag wins, as --rank-secret's); false for others.
pub fn flag(a: Allocator, out: *Args, name: []const u8, v: []const u8, u: *Usage) error{ Usage, OutOfMemory }!bool {
    const i = for (flags, 0..) |f, k| {
        if (std.mem.eql(u8, f.name, name)) break k;
    } else return false;
    if (flags[i].path and (v.len == 0 or !printable(v))) return fail(u, a, "argument {s}: a directory path without control characters: '{s}'", .{ name, v });
    const value = try a.dupeSentinel(u8, v, 0);
    if (sys.env.setenv(settings[i], value, 1) != 0) return fail(u, a, "argument {s}: the environment could not be set", .{name});
    switch (i) {
        0 => out.dsv41_assets = value,
        1 => out.dsv41_engram_dir = value,
        else => out.experimental = value,
    }
    return true;
}

fn printable(v: []const u8) bool {
    for (v) |c| if (c < 0x20 or c == 0x7f) return false;
    return true;
}

test "confidential: DeepSeek's start-up flags each set their setting, the last value wins, a control character is refused" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var out: Args = .{};
    var u: Usage = .{};
    const saved = if (sys.getenv("TF_DSV41_ENGRAM_DIR")) |v| try a.dupeSentinel(u8, v, 0) else null;
    defer {
        _ = if (saved) |v| sys.env.setenv("TF_DSV41_ENGRAM_DIR", v, 1) else sys.env.unsetenv("TF_DSV41_ENGRAM_DIR");
        if (saved) |v| a.free(v);
    }
    try std.testing.expectEqual(flags.len, settings.len);
    try std.testing.expect(!try flag(arena.allocator(), &out, "--tp", "1", &u));
    try std.testing.expect(try flag(arena.allocator(), &out, "--dsv41-engram-dir", "/srv/engram", &u));
    try std.testing.expectEqualStrings("/srv/engram", out.dsv41_engram_dir.?);
    try std.testing.expectEqualStrings("/srv/engram", sys.getenv("TF_DSV41_ENGRAM_DIR").?);
    try std.testing.expect(try flag(arena.allocator(), &out, "--dsv41-engram-dir", "/srv/other", &u));
    try std.testing.expectEqualStrings("/srv/other", sys.getenv("TF_DSV41_ENGRAM_DIR").?);
    try std.testing.expectError(error.Usage, flag(arena.allocator(), &out, "--dsv41-assets", "/srv/a\nb", &u));
    try std.testing.expectError(error.Usage, flag(arena.allocator(), &out, "--dsv41-assets", "", &u));
    try std.testing.expect(std.mem.indexOf(u8, u.message, "without control characters") != null);
}
