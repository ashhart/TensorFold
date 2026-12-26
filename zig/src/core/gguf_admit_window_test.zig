//! GGUF hybrid windows: attention.sliding_window_pattern's booleans name the sliding layers, one a layer.
const std = @import("std");
const g = @import("gguf.zig");
const admit = g.admit;
const fixture = @import("gguf_admit_test.zig");
const t = std.testing;

const Case = struct { window: ?u32, items: ?[]const u32, kind: g.MetadataKind = .boolean, keys: ?u32 = null, full: u4 = 0 };

fn inspect(arena: std.mem.Allocator, arch: []const u8, c: Case, problem: *[]const u8) !admit.Admitted {
    const bytes = try fixture.buildDenseGguf(t.allocator, .{
        .arch = arch,
        .layers = 4,
        .context = 512,
        .qk_norm = std.mem.eql(u8, arch, "qwen3"),
        .sliding_window = if (c.window) |w| .{ .uint32 = w } else null,
        .pattern_items = c.items,
        .pattern_kind = c.kind,
    });
    defer t.allocator.free(bytes);
    return admit.inspectBytes(arena, t.allocator, bytes, problem);
}

test "GGUF hybrid window: the pattern's false layers read every key and its true layers the window's" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const cases = [_]Case{
        .{ .window = 4, .items = &.{ 1, 1, 1, 0 }, .keys = 4, .full = 0b1000 },
        .{ .window = 4, .items = &.{ 0, 1, 0, 1 }, .keys = 4, .full = 0b0101 },
        .{ .window = 4, .items = &.{ 1, 1, 1, 1 }, .keys = 4 },
        .{ .window = 4, .items = null, .keys = 4 },
        .{ .window = 511, .items = &.{ 0, 0, 0, 1 }, .keys = 511, .full = 0b0111 },
        .{ .window = 4, .items = &.{ 0, 0, 0, 0 } },
        .{ .window = 512, .items = &.{ 1, 1, 1, 0 } },
        .{ .window = 0, .items = &.{ 1, 1, 1, 0 } },
        .{ .window = null, .items = &.{ 1, 1, 1, 0 } },
    };
    for ([_][]const u8{ "llama", "mistral", "qwen2", "qwen3" }) |arch| for (cases) |c| {
        var problem: []const u8 = "";
        const info = try inspect(arena.allocator(), arch, c, &problem);
        try t.expectEqual(c.keys, info.sliding_window);
        var full: u4 = 0;
        for (0..4) |l| {
            if (info.full_layers.isSet(l)) full |= @as(u4, 1) << @intCast(l);
            const sliding = c.keys != null and full & (@as(u4, 1) << @intCast(l)) == 0;
            try t.expectEqual(@as(usize, 0), info.firstKey(l, 0));
            try t.expectEqual(@as(usize, if (sliding) 601 - c.keys.? else 0), info.firstKey(l, 600));
        }
        try t.expectEqual(c.full, full);
        try t.expectEqual(@as(usize, 0), info.full_layers.count() - @popCount(full));
    };
}

test "GGUF hybrid window: a pattern of the wrong length or element type is refused by its key" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const cases = [_]Case{
        .{ .window = 4, .items = &.{ 1, 1, 0 } },
        .{ .window = 4, .items = &.{ 1, 1, 1, 0, 1 } },
        .{ .window = 4, .items = &.{ 1, 1, 1, 0 }, .kind = .uint32 },
    };
    for (cases) |c| {
        var problem: []const u8 = "";
        try t.expectError(error.Refused, inspect(arena.allocator(), "llama", c, &problem));
        try t.expect(std.mem.indexOf(u8, problem, "llama.attention.sliding_window_pattern must hold 4 booleans") != null);
    }
}
