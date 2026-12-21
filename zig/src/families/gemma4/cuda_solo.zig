//! TF_GEMMA4_CHUNK_SOLO: whole grid chunks a solo prompt pass takes, on lanes.solo_chunk's rule.
const std = @import("std");
const solo_chunk = @import("lanes").solo_chunk;

/// The grid chunk (a pass beside a decode), and the widest solo pass: the rings and the prompt scratch grow with it.
pub const limits: solo_chunk.Limits = .{ .busy = grid, .most = 4096, .grid = grid };
const grid = @import("cuda_forward.zig").prompt_rows;

/// Default solo prompt chunk rows for a GPU capability: 2048 on sm_120 (RTX 5090), 512 elsewhere.
pub fn defaultRows(cap: u32) usize {
    return if (cap == 120) 2048 else grid;
}

pub fn rows() !usize {
    return solo_chunk.rows("TF_GEMMA4_CHUNK_SOLO", limits);
}

/// Explicit TF_GEMMA4_CHUNK_SOLO wins (and is validated); unset or blank takes `defaultRows(cap)`.
pub fn rowsFor(cap: u32) !usize {
    return readFor(@import("sys").environment.rawText("TF_GEMMA4_CHUNK_SOLO"), cap);
}

pub fn readFor(raw: ?[]const u8, cap: u32) !usize {
    const set = @import("sys").environment.parse("TF_GEMMA4_CHUNK_SOLO", raw) catch return error.BadChunkSolo;
    if (set == null) return defaultRows(cap);
    return solo_chunk.parse(raw, limits);
}

test "TF_GEMMA4_CHUNK_SOLO takes whole grid chunks up to 4096" {
    try std.testing.expectEqual(@as(usize, 512), try solo_chunk.parse(null, limits));
    try std.testing.expectEqual(@as(usize, 2048), try solo_chunk.parse("2048", limits));
    try std.testing.expectError(error.BadChunkSolo, solo_chunk.parse("1000", limits));
    try std.testing.expectError(error.BadChunkSolo, solo_chunk.parse("8192", limits));
}

test "TF_GEMMA4_CHUNK_SOLO reads through environment.zig: unset and empty off, a grid value kept, the rest refused" {
    const env = @import("sys").env;
    const name = "TF_GEMMA4_CHUNK_SOLO";
    defer _ = env.unsetenv(name);
    _ = env.unsetenv(name);
    try std.testing.expectEqual(@as(usize, 512), try rows());
    for ([_]struct { [*:0]const u8, ?usize }{ .{ "", 512 }, .{ " \t", 512 }, .{ "2048", 2048 }, .{ "1000", null }, .{ "8192", null }, .{ "2k", null } }) |c| {
        try std.testing.expectEqual(@as(c_int, 0), env.setenv(name, c[0], 1));
        if (c[1]) |n| try std.testing.expectEqual(n, try rows()) else try std.testing.expectError(error.BadChunkSolo, rows());
    }
    const why = "TF_GEMMA4_CHUNK_SOLO: a solo prompt pass's rows, a multiple of 512 up to 4096";
    try std.testing.expectEqualStrings(why, @import("cuda_native.zig").explain(null, error.BadChunkSolo).?);
}

test "TF_GEMMA4_CHUNK_SOLO keeps the old reader's verdict on every nonblank text; blank text is unset" {
    const name = "TF_GEMMA4_CHUNK_SOLO";
    for ([_][]const u8{ "512", "1024", "2048", "4096", "+2048", "002048", "2_048", "1000", "256", "0", "4608", "8192", "-1", "-0", "2k", " 2048", "2048 ", "0x800", "+", "18446744073709551616", "1\nwrong" }) |v| {
        const old = solo_chunk.parse(v, limits) catch null;
        if (old) |n| try std.testing.expectEqual(n, try solo_chunk.read(name, v, limits)) else try std.testing.expectError(error.BadChunkSolo, solo_chunk.read(name, v, limits));
    }
    for ([_][]const u8{ "", " ", "\t \n" }) |v| {
        try std.testing.expectError(error.BadChunkSolo, solo_chunk.parse(v, limits));
        try std.testing.expectEqual(@as(usize, 512), try solo_chunk.read(name, v, limits));
    }
    try std.testing.expectEqual(@as(usize, 512), try solo_chunk.read(name, null, limits));
}

test "sm_120 defaults solo prompt chunk to 2048 while preserving explicit TF_GEMMA4_CHUNK_SOLO overrides" {
    try std.testing.expectEqual(@as(usize, 2048), defaultRows(120));
    try std.testing.expectEqual(@as(usize, 512), defaultRows(121));
    try std.testing.expectEqual(@as(usize, 512), defaultRows(89));
    try std.testing.expectEqual(@as(usize, 512), defaultRows(80));
    try std.testing.expectEqual(@as(usize, 2048), try readFor(null, 120));
    try std.testing.expectEqual(@as(usize, 2048), try readFor("  ", 120));
    try std.testing.expectEqual(@as(usize, 512), try readFor("512", 120));
    try std.testing.expectEqual(@as(usize, 4096), try readFor("4096", 120));
    try std.testing.expectEqual(@as(usize, 512), try readFor(null, 121));
    try std.testing.expectEqual(@as(usize, 1024), try readFor("1024", 121));
    try std.testing.expectError(error.BadChunkSolo, readFor("777", 120));
}
