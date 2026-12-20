//! A worker reserves the existing root-wide daily ledger durably before writing an eviction image.
const std = @import("std");
const platform = @import("sys");
const file = @import("rows_file.zig");
extern "c" fn flock(fd: c_int, operation: c_int) c_int;
const Day = extern struct { day: u64, bytes: u64 };

pub fn reserve(root: [:0]const u8, cap: u64, bytes: u64, now_s: i64, io: file.IO) !c_int {
    if (now_s < 0) return error.SpillClock;
    var buf: [1200]u8 = undefined;
    const lock_path = try std.fmt.bufPrintSentinel(&buf, "{s}/.eviction-daily-owner", .{root}, 0);
    const lock_fd = platform.c.open(lock_path, .{ .ACCMODE = .RDWR, .CREAT = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0o600));
    if (lock_fd < 0) return error.SpillDailyLedger;
    errdefer _ = platform.c.close(lock_fd);
    if (flock(lock_fd, 2 | 4) != 0) return error.SpillDailyBusy;
    const directory = platform.c.opendir(root) orelse return error.SpillDailyLedger;
    defer _ = platform.c.closedir(directory);
    while (platform.c.readdir(directory)) |entry| {
        const name = std.mem.sliceTo(&entry.name, 0);
        if (!std.mem.startsWith(u8, name, "written.") or !std.mem.endsWith(u8, name, ".part")) continue;
        const stale = try std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ root, name }, 0);
        try io.unlink(io.ctx, stale);
    }
    const today: u64 = @intCast(@divTrunc(now_s, 86400));
    var ledger: Day = .{ .day = today, .bytes = 0 };
    const path = try std.fmt.bufPrintSentinel(&buf, "{s}/written", .{root}, 0);
    const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    if (fd >= 0) {
        defer _ = platform.c.close(fd);
        var old: Day = undefined;
        if (platform.c.pread(fd, std.mem.asBytes(&old), @sizeOf(Day), 0) != @sizeOf(Day)) return error.SpillDailyLedger;
        if (old.day == today) ledger = old;
    } else if (platform.c.errno(fd) != .NOENT) return error.SpillDailyLedger;
    if (bytes > cap -| ledger.bytes) return error.SpillDailyBudget;
    ledger.bytes += bytes;
    const nonce: u64 = @truncate(@as(u128, @intCast(@import("rows_write.zig").nowNs())));
    var writer = try file.Writer.openUnique(root, "written", "", nonce);
    writer.io = io;
    defer writer.abort();
    try writer.append(std.mem.asBytes(&ledger));
    // The legacy reader consumes the first Day; the trailer permits an atomic checked publication here.
    _ = try writer.finish(.{ .kind = @backingInt(file.Kind.state), .payload = 0, .payload_hash = 0, .name = @splat(0) }, &.{}, true);
    try @import("eviction_spill_data.zig").syncDir(root);
    return lock_fd;
}
