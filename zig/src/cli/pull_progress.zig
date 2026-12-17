//! Byte-only pull progress; no repository, cache path or credential reaches this writer.
const std = @import("std");

pub const Status = struct {
    writer: *std.Io.Writer,
    tty: bool = false,
    shown: bool = false,
    cancelled: ?*const fn () bool = null,
    observe: ?*const fn (done: u64, total: u64) void = null,

    pub fn update(self: *Status, done: u64, total: u64, elapsed_ns: i96) void {
        if (self.observe) |observe| observe(done, total);
        const valid_done = @min(done, total);
        const filled: usize = @intCast(if (total == 0) 20 else (@as(u128, valid_done) * 20) / @as(u128, total));
        var bar: [20]u8 = @splat('-');
        @memset(bar[0..filled], '#');
        const seconds = @as(f64, @floatFromInt(@max(0, elapsed_ns))) / std.time.ns_per_s;
        const rate = if (seconds > 0) @as(f64, @floatFromInt(valid_done)) / seconds else 0;
        const percent: u8 = @intCast(if (total == 0) 100 else (@as(u128, valid_done) * 100) / @as(u128, total));
        const done_gib = @as(f64, @floatFromInt(valid_done)) / (1 << 30);
        const total_gib = @as(f64, @floatFromInt(total)) / (1 << 30);
        const prefix = if (self.tty) "\r\x1b[K" else "";
        self.writer.print("{s}  [{s}] {d:>3}% {d:.2}/{d:.2} GiB, {d:.1} MiB/s, ETA ", .{
            prefix, &bar, percent, done_gib, total_gib, rate / (1 << 20),
        }) catch return;
        if (rate > 0) {
            const remaining = total - valid_done;
            self.writer.print("{d:.0}s", .{@as(f64, @floatFromInt(remaining)) / rate}) catch return;
        } else self.writer.writeAll("--") catch return;
        if (!self.tty) self.writer.writeByte('\n') catch return;
        self.writer.flush() catch {};
        self.shown = true;
    }

    pub fn finish(self: *Status) void {
        if (self.tty and self.shown) {
            self.writer.writeByte('\n') catch {};
            self.writer.flush() catch {};
            self.shown = false;
        }
    }
};

test "pull progress: numeric status has ETA and terminal updates stay on one line" {
    var lines: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer lines.deinit();
    var status: Status = .{ .writer = &lines.writer };
    status.update(2 << 30, 4 << 30, 10 * std.time.ns_per_s);
    try std.testing.expect(std.mem.indexOf(u8, lines.written(), "[##########----------]  50%") != null);
    try std.testing.expect(std.mem.indexOf(u8, lines.written(), "ETA 10s\n") != null);
    lines.clearRetainingCapacity();
    status.update(5 << 30, 4 << 30, 10 * std.time.ns_per_s);
    try std.testing.expect(std.mem.indexOf(u8, lines.written(), "100% 4.00/4.00 GiB") != null);
    lines.clearRetainingCapacity();
    status = .{ .writer = &lines.writer, .tty = true };
    status.update(2 << 30, 4 << 30, 10 * std.time.ns_per_s);
    status.update(4 << 30, 4 << 30, 20 * std.time.ns_per_s);
    status.finish();
    try std.testing.expect(std.mem.startsWith(u8, lines.written(), "\r\x1b[K"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, lines.written(), "\n"));
    try std.testing.expect(std.mem.indexOf(u8, lines.written(), "ETA 0s") != null);
}

test "pull progress: a nearly complete maximum-size transfer stays below 100 percent" {
    var lines: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer lines.deinit();
    var status: Status = .{ .writer = &lines.writer };
    const total = std.math.maxInt(u64);
    status.update(total - 1, total, std.time.ns_per_s);
    try std.testing.expect(std.mem.indexOf(u8, lines.written(), "[###################-]  99%") != null);
    lines.clearRetainingCapacity();
    status.update(0, 0, 0);
    try std.testing.expect(std.mem.indexOf(u8, lines.written(), "[####################] 100%") != null);
}
