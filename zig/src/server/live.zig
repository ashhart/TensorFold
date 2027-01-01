//! The live status line (connections, decode and prefill tok/s), redrawn in a terminal, and /health's copy of it.
const std = @import("std");
const platform = @import("sys");
const api = @import("engine_api");
const json = @import("json");
const log = @import("log.zig");
const Allocator = std.mem.Allocator;

/// Python's ``round(x, 1)``.
fn round1(x: f64) f64 {
    var buf: [64]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "{d:.1}", .{x}) catch return x;
    return std.fmt.parseFloat(f64, text) catch x;
}

/// /health's ``live``: open requests, how many wait, decode and prefill tokens a second.
pub fn snapshot(a: Allocator, status: api.Status) Allocator.Error!json.Value {
    const o = try json.newObject(a);
    if (status.failure) |why| try o.put(a, "failure", .{ .string = why });
    try o.put(a, "connections", try json.intValue(a, status.running + status.waiting));
    try o.put(a, "waiting", try json.intValue(a, status.waiting));
    try o.put(a, "decode_tokens_per_second", .{ .float = round1(status.decode_tokens_per_second) });
    try o.put(a, "prefill_tokens_per_second", .{ .float = round1(status.prefill_tokens_per_second) });
    return .{ .object = o };
}

/// ``[tensorfold] 3 connections (1 waiting) · decode 142 tok/s · prefill 1,210 tok/s``.
pub fn line(buf: []u8, status: api.Status) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    const open = status.running + status.waiting;
    w.print("[tensorfold] {d} connection{s}", .{ open, if (open == 1) "" else "s" }) catch {};
    if (status.waiting > 0) w.print(" ({d} waiting)", .{status.waiting}) catch {};
    var d: [32]u8 = undefined;
    var p: [32]u8 = undefined;
    w.print(" \u{b7} decode {s} tok/s \u{b7} prefill {s} tok/s", .{ grouped(&d, round1(status.decode_tokens_per_second)), grouped(&p, round1(status.prefill_tokens_per_second)) }) catch {};
    if (status.failure) |why| w.print(" · pair unavailable: {s}", .{why}) catch {};
    return w.buffered();
}

/// ``f"{x:,.0f}"``: rounded half to even, thousands separated by commas.
fn grouped(buf: []u8, x: f64) []const u8 {
    if (!std.math.isFinite(x) or x <= 0) return commas(buf, 0);
    const rounded = @round(x) - @as(f64, if (@abs(x - @trunc(x)) == 0.5 and @mod(@trunc(x), 2) == 0) 1 else 0);
    if (!std.math.isFinite(rounded) or rounded <= 0) return commas(buf, 0);
    if (rounded >= 0x1p64) return commas(buf, std.math.maxInt(u64));
    return commas(buf, @intFromFloat(rounded));
}

/// ``f"{n:,}"``: thousands separated by commas, any size (128 stays ``128``). ``buf`` holds at least 27 bytes.
pub fn commas(buf: []u8, n: u64) []const u8 {
    var digits: [24]u8 = undefined;
    const text = std.fmt.bufPrint(&digits, "{d}", .{n}) catch return "0";
    var w: std.Io.Writer = .fixed(buf);
    for (text, 0..) |ch, i| {
        if (i > 0 and (text.len - i) % 3 == 0) w.writeByte(',') catch {};
        w.writeByte(ch) catch {};
    }
    return w.buffered();
}

/// Redraws the line every half second while the server runs in a terminal.
pub const Ticker = struct {
    /// Reads the CURRENT engine's status each tick (the idle unload swaps engines; a captured handle would dangle).
    read_status: *const fn (ctx: *anyopaque, out: *api.Status, stream_tokens: []u32) void,
    ctx: *anyopaque,
    stop: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    pub fn start(t: *Ticker) void {
        t.thread = std.Thread.spawn(.{}, run, .{t}) catch null;
    }

    fn run(t: *Ticker) void {
        while (!t.stop.load(.acquire)) {
            std.Io.sleep(log.io(), .fromMilliseconds(500), .awake) catch {};
            if (t.stop.load(.acquire)) break;
            var status: api.Status = .{};
            t.read_status(t.ctx, &status, &.{});
            var buf: [256]u8 = undefined;
            log.status(line(&buf, status), columns());
        }
    }

    pub fn finish(t: *Ticker) void {
        t.stop.store(true, .release);
        if (t.thread) |th| th.join();
        log.clearStatus();
    }
};

const Winsize = extern struct { row: u16, col: u16, xpixel: u16, ypixel: u16 };

/// The terminal's width (``COLUMNS``, then the tty), else 100.
pub var columns_env: ?[]const u8 = null;

fn columns() usize {
    if (columns_env) |c| if (std.fmt.parseInt(usize, c, 10)) |n| return n else |_| {};
    var ws: Winsize = .{ .row = 0, .col = 0, .xpixel = 0, .ypixel = 0 };
    const os = @import("builtin").os.tag;
    if (os == .linux) {
        if (std.os.linux.ioctl(1, std.os.linux.T.IOCGWINSZ, @intFromPtr(&ws)) == 0 and ws.col > 0) return ws.col;
    } else if (os.isDarwin()) {
        if (platform.c.ioctl(1, @bitCast(@as(u32, 0x40087468)), &ws) == 0 and ws.col > 0) return ws.col;
    }
    return 100;
}

/// Whether to draw: stdout is a terminal and TENSORFOLD_NO_LIVE is not 1.
pub fn wanted(io: std.Io, no_live: bool) bool {
    if (no_live) return false;
    return std.Io.File.stdout().isTty(io) catch false;
}

test "status line" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("[tensorfold] 3 connections (1 waiting) \u{b7} decode 142 tok/s \u{b7} prefill 1,210 tok/s", line(&buf, .{ .running = 2, .waiting = 1, .decode_tokens_per_second = 142.2, .prefill_tokens_per_second = 1210.4 }));
}

test "commas" {
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("0", commas(&buf, 0));
    try std.testing.expectEqualStrings("128", commas(&buf, 128));
    try std.testing.expectEqualStrings("1,000", commas(&buf, 1000));
    try std.testing.expectEqualStrings("2,048", commas(&buf, 2048));
    try std.testing.expectEqualStrings("1,234,567", commas(&buf, 1234567));
}

test "security: live status line handles non-finite and huge rates without panicking" {
    var buf: [256]u8 = undefined;
    const got = line(&buf, .{
        .running = 1,
        .waiting = 0,
        .decode_tokens_per_second = std.math.inf(f64),
        .prefill_tokens_per_second = std.math.nan(f64),
    });
    try std.testing.expect(std.mem.indexOf(u8, got, "decode 0 tok/s") != null);
    try std.testing.expect(std.mem.indexOf(u8, got, "prefill 0 tok/s") != null);
    const huge = line(&buf, .{
        .running = 1,
        .waiting = 0,
        .decode_tokens_per_second = 1e30,
        .prefill_tokens_per_second = -5.0,
    });
    try std.testing.expect(std.mem.indexOf(u8, huge, "decode 18,446,744,073,709,551,615 tok/s") != null);
    try std.testing.expect(std.mem.indexOf(u8, huge, "prefill 0 tok/s") != null);
}
