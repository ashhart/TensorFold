//! Hy4-flash's --context on Metal
const std = @import("std");
const api = @import("engine_api");
const most_context = @import("tensorfold").hy4_flash.cache_slots.most_context;
const modelContext = @import("cuda_window.zig").modelContext; // the window from config.json, as CUDA reads it
const default_context: u32 = 131072;

/// The window to serve: --context, at most the engine's own limit and the checkpoint's max_position_embeddings.
pub fn contextFor(a: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?u32 {
    const trained = modelContext(a, io, o.dir); // 0 when the config names none
    const most = if (trained > 0) @min(most_context, trained) else most_context;
    const asked = o.context orelse @min(default_context, most);
    if (asked < 4096 or asked > most) {
        const why = if (most < most_context) ", this checkpoint's max_position_embeddings" else "";
        problem.* = try std.fmt.allocPrint(a, "--context {d}: the native Hy4-flash engine serves 4,096 to {d} tokens{s}", .{ asked, most, why });
        return null;
    }
    return @intCast(asked);
}

test "hy4 startup: --context stops at the checkpoint's window, or the engine's when that is smaller" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const Case = struct { trained: ?u32, context: ?i64, window: ?u32 = null, limit: []const u8 = "" };
    for ([_]Case{
        .{ .trained = 65536, .context = 65537, .limit = "4,096 to 65536 tokens, this checkpoint's max_position_embeddings" },
        .{ .trained = 65536, .context = 65536, .window = 65536 },
        .{ .trained = 65536, .context = null, .window = 65536 },
        .{ .trained = 2097152, .context = 1048577, .limit = "4,096 to 1048576 tokens" },
        .{ .trained = 2097152, .context = 1048576, .window = 1048576 },
        .{ .trained = 2097152, .context = null, .window = default_context },
        .{ .trained = null, .context = 1048576, .window = 1048576 }, // the config names no window
        .{ .trained = null, .context = null, .window = default_context },
    }) |c| {
        const config = if (c.trained) |n| try std.fmt.allocPrint(a, "{{\"text_config\": {{\"max_position_embeddings\": {d}}}}}", .{n}) else "{\"text_config\": {}}";
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = config });
        var problem: []const u8 = "";
        const o: api.Open = .{ .model_type = "hy_v4_flash", .dir = dir, .context = c.context };
        try std.testing.expectEqual(c.window, try contextFor(a, std.testing.io, o, &problem));
        if (c.window == null) try std.testing.expect(std.mem.endsWith(u8, problem, c.limit)) else try std.testing.expectEqualStrings("", problem);
    }
}
