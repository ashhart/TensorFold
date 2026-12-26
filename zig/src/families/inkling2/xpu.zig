//! Inkling 2 Mini on the Intel GPU (XPU backend): the open's refusals and the engine the native build serves.
const std = @import("std");
pub const config = @import("config.zig");
/// The forward, state and lane backend (the native build gives the module the xpu package and the images).
pub const run = @import("xpu_run.zig");
/// The fixtures the open's refusal tests read.
pub const fixtures = if (@import("builtin").is_test) @import("config_test.zig") else struct {};

/// config.json's model_type for the looped Mini, the same as the CUDA and Metal columns.
pub const model_type = "inkling2_loop";

/// The refusal in a build without the engine, and when its allocator fails: the open stops before the driver.
pub const unavailable = model_type ++ ": this Intel GPU build has no Inkling 2 Mini engine (it needs -Dxpu-dpas=true); serve it on CUDA or Metal";

/// The refusal when the engine is built and an allocation fails while reading or parsing config.json.
pub const no_memory = model_type ++ ": out of memory while reading config.json";

/// The refusal for a config.json the engine cannot serve: the host parser's own reason; null for a looped Mini.
pub fn configRefusal(a: std.mem.Allocator, json: []const u8) std.mem.Allocator.Error!?[]const u8 {
    var why: config.Why = .{};
    const c = config.parse(a, json, &why) catch return try std.fmt.allocPrint(a, "{s}: {s}", .{ model_type, why.text() });
    if (c.text.loop == null) return try std.fmt.allocPrint(a, "{s}: config.json is not a looped Inkling 2 Mini", .{model_type});
    return null;
}

/// The refusal in a build without the engine: `configRefusal`, else `unavailable`.
pub fn refusal(a: std.mem.Allocator, json: []const u8) std.mem.Allocator.Error![]const u8 {
    return (try configRefusal(a, json)) orelse try a.dupe(u8, unavailable);
}

test "refusal: a Mini config is refused by name when the build has no engine" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const text = try refusal(arena.allocator(), fixtures.mini);
    try std.testing.expect(std.mem.startsWith(u8, text, "inkling2_loop: this Intel GPU build has no Inkling 2 Mini engine"));
}

test "refusal: a config that is not Mini's keeps the host parser's reason" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectEqualStrings("inkling2_loop: config.json is not JSON", try refusal(arena.allocator(), "{"));
    for ([_][]const u8{ fixtures.real, fixtures.tiny }) |json| {
        try std.testing.expectEqualStrings("inkling2_loop: config.json is not a looped Inkling 2 Mini", try refusal(arena.allocator(), json));
    }
}
