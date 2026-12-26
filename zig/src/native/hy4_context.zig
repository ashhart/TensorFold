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
        problem.* = try std.fmt.allocPrint(a, "--context {d}: the native Hy4-flash engine serves 4,096 to {d} tokens", .{ asked, most });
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
    const Case = struct { trained: u32, context: ?i64, window: ?u32 = null, most: u32 = 0 };
    for ([_]Case{
        .{ .trained = 65536, .context = 65537, .most = 65536 },
        .{ .trained = 65536, .context = 65536, .window = 65536 },
        .{ .trained = 65536, .context = null, .window = 65536 },
        .{ .trained = 2097152, .context = 1048577, .most = 1048576 },
        .{ .trained = 2097152, .context = 1048576, .window = 1048576 },
        .{ .trained = 2097152, .context = null, .window = default_context },
    }) |c| {
        const config = try std.fmt.allocPrint(a, "{{\"text_config\": {{\"max_position_embeddings\": {d}}}}}", .{c.trained});
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = config });
        var problem: []const u8 = "";
        const o: api.Open = .{ .model_type = "hy_v4_flash", .dir = dir, .context = c.context };
        try std.testing.expectEqual(c.window, try contextFor(a, std.testing.io, o, &problem));
        const limit = try std.fmt.allocPrint(a, "4,096 to {d} tokens", .{c.most});
        try std.testing.expectEqual(c.window == null, std.mem.endsWith(u8, problem, limit));
    }
}
