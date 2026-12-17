//! Production image-row ownership checked with allocator-backed recording Metal buffers.
const std = @import("std");
const metal = @import("metal");
const lanes = @import("lanes");
const images = @import("src/families/inkling2/metal/images.zig");
const hidden = @import("src/families/inkling2/metal/state.zig").hidden;
const t = std.testing;

const Tower = struct {
    record: *metal.Record,
    calls: usize = 0,
    short_at: ?usize = null,
    fail_at: ?usize = null,

    fn encoder(tower: *Tower) images.Encoder {
        return .{ .ctx = tower, .encode = encode };
    }

    fn encode(ctx: *anyopaque, image: lanes.stream.Image) !metal.Buffer {
        const tower: *Tower = @ptrCast(@alignCast(ctx));
        const call = tower.calls;
        tower.calls += 1;
        if (tower.fail_at == call) return error.TowerFailed;
        const bytes = @as(usize, image.tokens) * hidden * 2;
        return tower.record.device().buffer(if (tower.short_at == call) bytes - 1 else bytes, 0);
    }
};

fn stream() !lanes.Stream {
    return lanes.Stream.init(t.allocator, .{
        .id = "image-rows",
        .prompt = &.{ 0, 0 },
        .max_new = 1,
        .images = &.{
            .{ .pixels = &.{}, .gh = 1, .gw = 1, .at = 0, .tokens = 1 },
            .{ .pixels = &.{}, .gh = 1, .gw = 1, .at = 1, .tokens = 1 },
        },
    });
}

test "image rows safety: a short first or later tower buffer and all earlier buffers are freed" {
    var s = try stream();
    defer s.deinit(t.allocator);
    for (0..2) |short_at| {
        var record: metal.Record = .{ .gpa = t.allocator };
        defer record.deinit();
        var tower: Tower = .{ .record = &record, .short_at = short_at };
        try t.expectError(error.BadInklingImageRows, images.Rows.init(t.allocator, tower.encoder(), &s, 0));
        try t.expectEqual(short_at + 1, tower.calls);
        try record.allFreed();
    }
}

test "image rows safety: a later encode error releases the previously accepted rows" {
    var s = try stream();
    defer s.deinit(t.allocator);
    var record: metal.Record = .{ .gpa = t.allocator };
    defer record.deinit();
    var tower: Tower = .{ .record = &record, .fail_at = 1 };
    try t.expectError(error.TowerFailed, images.Rows.init(t.allocator, tower.encoder(), &s, 0));
    try t.expectEqual(@as(usize, 2), tower.calls);
    try record.allFreed();
}

test "image rows safety: valid rows retain their buffer and restored prefix rows are skipped" {
    var s = try stream();
    defer s.deinit(t.allocator);
    var record: metal.Record = .{ .gpa = t.allocator };
    defer record.deinit();
    var tower: Tower = .{ .record = &record };
    {
        var rows = try images.Rows.init(t.allocator, tower.encoder(), &s, 1);
        defer rows.deinit();
        try t.expectEqual(@as(usize, 1), tower.calls);
        const chunk = rows.chunk(1, 2);
        try t.expectEqual(@as(usize, 1), chunk.len);
        try t.expectEqual(@as(u32, 0), chunk[0].row);
        try t.expectEqual(@as(u32, 1), chunk[0].rows);
        try t.expectEqual(@as(usize, 0), chunk[0].off);
        try t.expectEqual(hidden * 2, chunk[0].buf.length());
        try t.expectEqualSlices(u8, &@as([hidden * 2]u8, @splat(0)), chunk[0].buf.slice(u8, hidden * 2));
    }
    try record.allFreed();
}
