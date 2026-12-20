//! --learn-gib charges a store's own identity directory; other identities count and go only with the opt-in.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const fake = @import("rows_fake.zig");
const dirs = @import("lanes").learned_dirs;
const t = std.testing;
const a = t.allocator;
const MiB = 1 << 20;
const rules: pc.Rules = .{ .min_prompt = 0, .min_gap = 1, .lookahead = 1 };

fn options(root: []const u8, cap: u64, reclaim: bool) rows.Options {
    return .{ .sync_writes = true, .root = root, .identity = 853, .cap = cap, .floor = 0, .daily = 1 << 40, .lookahead = 1, .reclaim_others = reclaim };
}

/// Another identity's directory under `root` holding one sparse file of `bytes`.
fn other(tmp: *t.TmpDir, name: []const u8, bytes: u64) !void {
    try tmp.dir.createDir(t.io, name, .default_dir);
    var buf: [64]u8 = undefined;
    const file = try tmp.dir.createFile(t.io, try std.fmt.bufPrint(&buf, "{s}/blob", .{name}), .{});
    defer file.close(t.io);
    markSparse(file);
    try file.setLength(t.io, bytes);
}

fn present(tmp: *t.TmpDir, name: []const u8) bool {
    var buf: [64]u8 = undefined;
    const file = tmp.dir.openFile(t.io, std.fmt.bufPrint(&buf, "{s}/blob", .{name}) catch return false, .{}) catch return false;
    file.close(t.io);
    return true;
}

test "learn cap: a fresh identity saves under the cap whatever an older identity holds, and leaves it in place" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    try other(&tmp, "0123456789abcdef", 2048 * MiB); // a retired build's store, twice the cap
    var prompt: [3000]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = @intCast(29 + i % 983);
    var f: fake.Fake = .{ .gpa = a, .prompt = &prompt };
    const r = try rows.Rows.open(a, f.snapshots(), options(root, 1024 * MiB, false)); // the default
    defer r.deinit();
    var s = pc.Store.init(a, f.snapshots(), rules, 1 << 30);
    defer s.deinit();
    s.disk = r;
    f.at = 2000;
    try t.expect(s.keep(&prompt, 2000, null, &.{}, &.{}));
    while (rows.write.step(r)) {}
    try t.expectEqual(@as(usize, 1), r.states.items.len); // saved: the other identity is not charged
    try t.expectEqual(@as(u64, 0), r.counts.skipped);
    try t.expect(present(&tmp, "0123456789abcdef")); // and nothing outside the own directory was removed
}

test "learn cap: only with the opt-in do other identities count and go; one it could not remove is named" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    try other(&tmp, "000000000000000a", 50 * MiB);
    try other(&tmp, "000000000000000b", 1100 * MiB);
    var held_buf: [1200]u8 = undefined;
    const held_dir = try std.fmt.bufPrintSentinel(&held_buf, "{s}/000000000000000b", .{root}, 0);
    const lease = (try dirs.lockIdentity(held_dir, false)).?; // a live server learns into b
    defer lease.release();
    var f: fake.Fake = .{ .gpa = a, .prompt = &.{} };
    {
        const r = try rows.Rows.open(a, f.snapshots(), options(root, 1024 * MiB, false));
        defer r.deinit();
        try t.expect(r.room(MiB)); // off: neither is charged
        try t.expect(present(&tmp, "000000000000000a") and present(&tmp, "000000000000000b"));
    }
    const r = try rows.Rows.open(a, f.snapshots(), options(root, 1024 * MiB, true));
    defer r.deinit();
    try t.expect(!r.room(MiB)); // a went; b is held, and this store has no state to give
    try t.expect(!present(&tmp, "000000000000000a"));
    try t.expect(present(&tmp, "000000000000000b"));
    try t.expectEqual(@as(?u64, 0xb), r.over.refused.?.id); // the sweep's refusal is kept for the skip line (#6218)
    var buf: [400]u8 = undefined;
    const why = try std.fmt.bufPrint(&buf, "{f}", .{r.over.why(error.OverCap)});
    try t.expectEqualStrings("OverCap: 1150 MiB in other identities, 0 MiB of this one's and 1 MiB new are over the 1024 MiB cap; other identity 000000000000000b was not removed (LearnedBusy); this identity has no state of its own left to evict", why);
}

test "learn cap: the learned-prefix store fits a save beside an older identity's larger directory and leaves it" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    try other(&tmp, "0123456789abcdef", 2048 * MiB);
    var m = try @import("prompt_imprint.zig").Imprint.open(a, root, 853, 1024 * MiB);
    defer m.deinit();
    try t.expectEqual(@as(u64, 0), m.others);
    try t.expect(m.fits(MiB));
    try t.expect(present(&tmp, "0123456789abcdef"));
}

// Windows requires FSCTL_SET_SPARSE before extending a file across unwritten GiB ranges on NTFS.
fn markSparse(file: std.Io.File) void {
    if (@import("builtin").os.tag == .windows) {
        const w = std.os.windows;
        const api = struct {
            extern "kernel32" fn DeviceIoControl(
                handle: w.HANDLE,
                control: w.DWORD,
                input: ?*const anyopaque,
                input_bytes: w.DWORD,
                output: ?*anyopaque,
                output_bytes: w.DWORD,
                returned_bytes: *w.DWORD,
                overlapped: ?*anyopaque,
            ) callconv(.winapi) w.BOOL;
        };
        const FSCTL_SET_SPARSE: w.DWORD = 0x000900c4;
        var returned: w.DWORD = 0;
        _ = api.DeviceIoControl(file.handle, FSCTL_SET_SPARSE, null, 0, null, 0, &returned, null);
    }
}
