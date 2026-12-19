//! Metal prefill stays on the existing exact path unless replay is requested.
const std = @import("std");
const environment = @import("sys").environment;
const default_mode: u32 = 0;

pub fn replay(raw: ?[]const u8) environment.Error!bool {
    return (try environment.value(u32, "TF_DSV41_PREFILL", raw, default_mode)) == 1;
}

pub fn read() environment.Error!bool {
    return (try environment.read(u32, "TF_DSV41_PREFILL", default_mode)) == 1;
}

test "dsv41 prefill: replay is default off and full preserves the same selection" {
    try std.testing.expect(!try replay(null));
    try std.testing.expect(!try replay(""));
    try std.testing.expect(!try replay("full"));
    try std.testing.expect(try replay(" replay "));
    for ([_][]const u8{ "1", "ced", "Full" }) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, replay(raw));
    }
}

test "dsv41 prefill: default-off decoder bounds equal legacy cone and replay refuses short prompts" {
    const host = @import("dsv41");
    const prompt = @import("prompt.zig");
    const c: host.config.Config = .{};
    var p: prompt.Prompt = undefined;
    p.o = .{ .replay = try replay(null) };
    for ([_]u32{ 1, 127, 128, 129, 4096, 8192 }) |n| {
        try prompt.checkReplayLen(&c, p.o, n);
        for ([_]u32{ 0, n / 2 }) |f| {
            for (20..c.layers) |layer| {
                const L: u32 = @intCast(layer);
                const rows = try host.ced.layerRows(&c, prompt.keptOf(&c, .{}), L);
                try std.testing.expectEqual(@max(f, n -| (rows + c.window - 1)), p.keyStart(&c, n, f, L));
                try std.testing.expectEqual(@max(f, n -| rows), p.outStart(&c, n, f, L));
            }
        }
    }
    const rep: prompt.Opts = .{ .replay = true };
    for ([_]usize{ 0, 1, 100, 127 }) |n| try std.testing.expectError(error.ReplayPromptTooShort, prompt.checkReplayLen(&c, rep, n));
    for ([_]usize{ 128, 129, 4096 }) |n| try prompt.checkReplayLen(&c, rep, n);
    try std.testing.expectEqual(try host.ced.suffixRows(&c, prompt.keptOf(&c, .{})), try prompt.tailRows(&c, p.o));
}
