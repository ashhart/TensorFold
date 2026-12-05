//! An OverCap skip says why: the sums under --learn-gib, and the other identity the sweep could not size or remove.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const fake = @import("rows_fake.zig");
const note = @import("prompt_cache_note.zig");
const t = std.testing;
const a = t.allocator;
const other = "0123456789abcdef";

/// A save of 1,400 tokens beside an other identity of 128 MiB (sparse) under a 64 MiB cap; what the log heard.
fn save(root: []const u8, heard: *note.Heard, sync: bool) !*rows.Rows {
    var prompt: [1500]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = @intCast(13 + i * 7);
    var f: fake.Fake = .{ .gpa = a, .prompt = &prompt, .at = 1400 };
    const r = try rows.Rows.open(a, f.snapshots(), .{ .sync_writes = sync, .root = root, .identity = 6193, .cap = 64 << 20, .floor = 0, .daily = 1 << 30, .lookahead = 1, .reclaim_others = true });
    errdefer r.deinit();
    var s = pc.Store.init(a, f.snapshots(), .{ .min_prompt = 0, .min_gap = 1, .lookahead = 1 }, 1 << 30);
    defer s.deinit();
    s.disk = r;
    note.sink = heard;
    defer note.sink = null;
    try t.expect(s.keep(&prompt, f.at, null, &.{}, &.{}));
    while (rows.write.step(r)) {}
    try t.expectEqual(@as(usize, 0), r.states.items.len);
    try t.expectEqual(@as(u64, 1), r.counts.skipped);
    return r;
}

fn sibling(tmp: *t.TmpDir) !void {
    try tmp.dir.createDirPath(t.io, other);
    const file = try tmp.dir.createFile(t.io, other ++ "/blob", .{});
    defer file.close(t.io);
    try file.setLength(t.io, 128 << 20);
}

test "OverCap: the skip names the sums and the other identity the sweep could not remove" {
    // Windows: no directory mode stops a file's removal, and win_c has no geteuid or chmod.
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    if (builtin.os.tag != .windows) {
        if (platform.c.geteuid() == 0) return error.SkipZigTest; // root unlinks in a read-only directory
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        defer a.free(root);
        try sibling(&tmp);
        var buf: [1200]u8 = undefined;
        const dir = try std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ root, other }, 0);
        try t.expectEqual(@as(c_int, 0), platform.c.chmod(dir, 0o500)); // its files cannot be unlinked
        defer _ = platform.c.chmod(dir, 0o700);
        for ([_]bool{ true, false }) |sync| { // the synchronous writer and the staged one
            var heard: note.Heard = .{};
            const r = try save(root, &heard, sync);
            defer r.deinit();
            const text = heard.text();
            try t.expect(std.mem.indexOf(u8, text, " (OverCap: 128 MiB in other identities, 0 MiB of this one's and ") != null);
            try t.expect(std.mem.indexOf(u8, text, " MiB new are over the 64 MiB cap; other identity " ++ other ++ " was not removed (LearnedUnlink); this identity has no state of its own left to evict)\n") != null);
            try t.expect(r.over.refused != null and r.over.empty);
        }
    }
}

test "OverCap: the skip names the other identity that could not be sized" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    try sibling(&tmp);
    try tmp.dir.createDirPath(t.io, other ++ "/parts"); // a directory in an identity: never sized, never removed
    for ([_]bool{ true, false }) |sync| {
        var heard: note.Heard = .{};
        const r = try save(root, &heard, sync);
        defer r.deinit();
        try t.expect(std.mem.endsWith(u8, heard.text(), " (OverCap: the other identities under the root could not be sized: " ++ other ++ " (LearnedDirectoryType))\n"));
    }
}

test "OverCap: a save larger than the cap alone still names the sums it was weighed against" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    try sibling(&tmp);
    var prompt = [_]u32{ 13, 20 };
    var f: fake.Fake = .{ .gpa = a, .prompt = &prompt, .at = 2 };
    const r = try rows.Rows.open(a, f.snapshots(), .{ .root = root, .identity = 6193, .cap = 64 << 20, .floor = 0, .daily = 1 << 30, .lookahead = 1, .reclaim_others = true });
    defer r.deinit();
    try t.expect(!r.room(r.cap + (1 << 20)));
    var buf: [200]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "{f}", .{r.over});
    try t.expectEqualStrings("128 MiB in other identities, 0 MiB of this one's and 65 MiB new are over the 64 MiB cap", text);
}
