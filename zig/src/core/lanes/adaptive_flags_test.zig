const std = @import("std");
const sys = @import("sys");
const Config = @import("config.zig").Config;
const a = std.testing.allocator;

fn reader(comptime name: [:0]const u8) !void {
    const old = if (sys.environment.rawText(name)) |raw| try a.dupeSentinel(u8, raw, 0) else null;
    defer {
        if (old) |raw| {
            _ = sys.env.setenv(name.ptr, raw.ptr, 1);
            a.free(raw);
        } else _ = sys.env.unsetenv(name.ptr);
    }
    for ([_]?[:0]const u8{ null, "0", "1" }) |raw| {
        if (raw) |value| {
            _ = sys.env.setenv(name.ptr, value.ptr, 1);
        } else _ = sys.env.unsetenv(name.ptr);
        var cfg = try Config.init(a, .{}, 8, 7);
        defer cfg.deinit(a);
        const enabled = if (comptime std.mem.eql(u8, name, "TF_EDIT_CACHE")) cfg.edit_cache else if (comptime std.mem.eql(u8, name, "TF_SUFFIX_VOTE")) cfg.suffix_vote else if (comptime std.mem.eql(u8, name, "TF_INDEXED_SUFFIX")) cfg.indexed_suffix else if (comptime std.mem.eql(u8, name, "TF_EDIT_COPY_DRAFT")) cfg.edit_copy_draft else if (comptime std.mem.eql(u8, name, "TF_ENTROPY_DRAFT_GOV")) cfg.k.entropy_depth else cfg.k.adaptive_depth;
        try std.testing.expectEqual(raw != null and std.mem.eql(u8, raw.?, "1"), enabled);
    }
    for ([_][:0]const u8{ "", " ", "\t", "\n", "2", "true", " 1" }) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, sys.environment.value(bool, name, raw, false));
        const message = try sys.environment.describe(a, name, raw);
        defer a.free(message);
        try std.testing.expect(std.mem.indexOf(u8, message, name) != null);
        try std.testing.expect(std.mem.indexOf(u8, message, "0 or 1") != null);
        // Windows' CRT removes a variable when its value is set to empty.
        if (sys.windows and raw.len == 0) continue;
        _ = sys.env.setenv(name.ptr, raw.ptr, 1);
        if (Config.init(a, .{}, 8, 7)) |value| {
            var cfg = value;
            cfg.deinit(a);
            return error.AcceptedInvalidAdaptiveSetting;
        } else |err| try std.testing.expectEqual(error.InvalidEnvironment, err);
    }
}

test "adaptive flags: TF_EDIT_CACHE production reader" {
    try reader("TF_EDIT_CACHE");
}

test "adaptive flags: TF_SUFFIX_VOTE production reader" {
    try reader("TF_SUFFIX_VOTE");
}

test "adaptive flags: TF_ADAPTIVE_DEPTH production reader" {
    try reader("TF_ADAPTIVE_DEPTH");
}

test "adaptive flags: TF_ENTROPY_DRAFT_GOV production reader" {
    try reader("TF_ENTROPY_DRAFT_GOV");
}

test "adaptive flags: TF_Q27_PATH_BOUND and TF_Q27_PATH_ROWS accept their values and refuse the rest by name" {
    try std.testing.expectEqual(false, try sys.environment.value(bool, "TF_Q27_PATH_BOUND", null, false));
    try std.testing.expectEqual(true, try sys.environment.value(bool, "TF_Q27_PATH_BOUND", "1", false));
    try std.testing.expectEqual(@as(u32, 0), try sys.environment.value(u32, "TF_Q27_PATH_ROWS", null, 0));
    for (0..4) |n| {
        const raw = [_]u8{'0' + @as(u8, @intCast(n))};
        try std.testing.expectEqual(@as(u32, @intCast(n)), try sys.environment.value(u32, "TF_Q27_PATH_ROWS", &raw, 0));
    }
    for ([_][]const u8{ "", " ", "2", "true", " 1", "1 " }) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, sys.environment.value(bool, "TF_Q27_PATH_BOUND", raw, false));
    }
    for ([_][]const u8{ "", " ", "4", "-1", "1.0", " 2", "3 ", "0x1" }) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, sys.environment.value(u32, "TF_Q27_PATH_ROWS", raw, 0));
        const message = try sys.environment.describe(a, "TF_Q27_PATH_ROWS", raw);
        defer a.free(message);
        try std.testing.expect(std.mem.indexOf(u8, message, "TF_Q27_PATH_ROWS") != null);
    }
}

test "indexed suffix: default-off strict production setting" {
    try reader("TF_INDEXED_SUFFIX");
}

test "edit copy draft: default-off strict production setting" {
    try reader("TF_EDIT_COPY_DRAFT");
}
