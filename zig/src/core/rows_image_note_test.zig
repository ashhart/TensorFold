//! Image conversations stay in RAM: their states are never queued for disk, and the log says so.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const fake = @import("rows_fake.zig");
const notes = @import("prompt_cache_note.zig");
const testing = std.testing;
const a = std.testing.allocator;

test "image note: one notice a conversation, along its marks and warm keeps; another prefix gets its own" {
    for ([_]bool{ false, true }) |sync| for (0..3) |kind| {
        const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else ".";
        const root = try std.fmt.allocPrint(a, "{s}/tf-image-note-{any}-{d}-{d}", .{ tmp, sync, kind, platform.c.getpid() });
        defer a.free(root);
        defer @import("prompt_imprint_test.zig").rmTree(root);
        var f: fake.Fake = .{ .gpa = a };
        var s = pc.Store.init(a, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0 }, 1 << 30);
        const r = try rows.attach(a, &s, .{ .root = root, .identity = 7, .cap = 1 << 30, .daily = 1 << 30, .floor = 0, .lookahead = 1, .sync_writes = sync });
        defer r.deinit();
        defer s.deinit();
        var tokens: [16]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 1);
        if (kind == 2) tokens[0] = 0x8000_0001;
        f.prompt = &tokens;
        f.at = 8;
        const Image = @import("lanes").stream.Image;
        const picture: Image = .{ .pixels = &.{}, .gh = 1, .gw = 1, .at = 1, .tokens = 1, .hash = 17 };
        var heard: notes.Heard = .{};
        notes.sink = &heard;
        defer notes.sink = null;
        try std.testing.expect(s.keepBornFrame(&tokens, 8, 8, null, &.{}, &.{}, if (kind == 0) &.{picture} else &.{}, if (kind == 1) 7 else 0));
        try std.testing.expectEqual(@as(usize, 1), s.entries.items.len);
        try std.testing.expectEqual(@as(u64, 1), s.counts.kept);
        try std.testing.expectEqual(@as(usize, 0), r.queue.items.len);
        try std.testing.expect(!rows.write.pending(r));
        try std.testing.expectEqual(@as(usize, 0), f.gathered);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, heard.text(), "ImageConversation"));
        // A later mark and its repeated warm keep extend the same conversation.
        s.most = 1; // carrying the notice must survive eviction of its only earlier entry
        f.at = 12;
        for (0..2) |_| try std.testing.expect(s.keepBornFrame(&tokens, 12, 12, null, &.{}, &.{}, if (kind == 0) &.{picture} else &.{}, if (kind == 1) 7 else 0));
        try std.testing.expectEqual(@as(u64, 2), s.counts.kept);
        try std.testing.expectEqual(@as(usize, 1), s.entries.items.len);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, heard.text(), "ImageConversation"));
        // A different token prefix is a different conversation, even with the same image.
        tokens[1] = 99;
        try std.testing.expect(s.keepBornFrame(&tokens, 12, 12, null, &.{}, &.{}, if (kind == 0) &.{picture} else &.{}, if (kind == 1) 7 else 0));
        try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, heard.text(), "ImageConversation"));
        try std.testing.expectEqual(@as(usize, 0), r.queue.items.len);
        try std.testing.expect(!rows.write.pending(r));
        try std.testing.expectEqual(@as(usize, 0), f.gathered);
    };
}

test "cache consolidation retires a queued target-only row and carries lifecycle metadata to the full row" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
    defer a.free(root);
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var f: fake.Fake = .{ .gpa = a, .prompt = &tokens, .at = 4, .draftable = false };
    var s = pc.Store.init(a, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1 << 30);
    const r = try rows.attach(a, &s, .{ .root = root, .identity = 6546, .cap = 1 << 30, .daily = 1 << 30, .floor = 0, .lookahead = 1 });
    r.second_sight = .{ .configured = true, .enabled = false };
    defer r.deinit();
    defer s.deinit();
    s.disk = r;

    try testing.expect(s.keepBorn(&tokens, 8, 4, null, &.{}, &.{}));
    const target_only = s.entries.items[0];
    target_only.shared = true;
    target_only.branched = true;
    target_only.rewind = true;
    target_only.intermediate = true;
    target_only.image_noted = true;
    try testing.expectEqual(@as(usize, 1), r.queue.items.len);
    try testing.expectEqual(target_only, r.queue.items[0].entry);

    f.draftable = true;
    s.draft_query = true;
    try testing.expect(s.keepBorn(&tokens, 8, 4, null, &.{}, &.{}));
    const full = s.findFor(&tokens, &.{}, &.{}, true) orelse return error.MissingFullRow;
    try testing.expectEqual(@as(usize, 1), s.entries.items.len);
    try testing.expectEqual(@as(usize, 1), r.queue.items.len);
    try testing.expectEqual(full, r.queue.items[0].entry);
    try testing.expect(full.shared and full.branched and full.rewind and full.intermediate and full.image_noted);
    try testing.expectEqual(full.bytes, s.held);
}
