//! --trace-boot and TF_BOOT_TRACE: a cold start's phase times, printed once serving and again at the first token.
const std = @import("std");
const boot = @import("profile").boot_profile;
const log = @import("log.zig");

const Form = enum { line, json };
var form: Form = .line; // written before the recorder starts, and read only by a report it made

/// What the flag and TF_BOOT_TRACE's word (0, 1 or json, by index) ask for; null keeps the recorder off.
fn wanted(flag: bool, setting: u32) ?Form {
    return switch (setting) {
        0 => if (flag) .line else null,
        1 => .line,
        else => .json,
    };
}

/// Starts the recorder when asked to; `entry` is main's first clock reading.
pub fn start(io: std.Io, entry: i96, flag: bool, setting: u32) void {
    form = wanted(flag, setting) orelse return;
    boot.enable(io, entry);
}

pub fn stop() void {
    boot.disable();
}

/// The server accepts connections on `port` (0 on a Unix socket).
pub fn ready(port: u16) void {
    emit(boot.ready() orelse return, port);
}

/// Reports the first token any reply got; returns `landed`, so the reply's stamp and the report are one reading.
pub fn firstToken(received: i96, landed: i96) i96 {
    if (boot.firstToken(received, landed)) |report| emit(report, null);
    return landed;
}

fn emit(report: boot.Report, port: ?u16) void {
    var bytes: [boot.max_bytes]u8 = undefined;
    var w: std.Io.Writer = .fixed(&bytes);
    switch (form) {
        .line => {
            report.line(&w) catch return;
            log.line("{f}", .{log.Safe{ .text = w.buffered() }}); // fixed words and numbers, never request text
        },
        .json => {
            report.json(&w, port) catch return;
            std.debug.print("boot-trace {s}\n", .{w.buffered()});
        },
    }
}

const Seen = struct {
    lines: usize = 0,
    first: [160]u8 = undefined,
    len: usize = 0,

    fn line(ctx: *anyopaque, text: []const u8) void {
        const s: *Seen = @ptrCast(@alignCast(ctx));
        if (s.lines == 0) {
            s.len = @min(text.len, s.first.len);
            @memcpy(s.first[0..s.len], text[0..s.len]);
        }
        s.lines += 1;
    }
};

test "boot profile: the flag and the setting pick a line or JSON, and neither by default" {
    try std.testing.expectEqual(@as(?Form, null), wanted(false, 0));
    try std.testing.expectEqual(@as(?Form, .line), wanted(true, 0));
    for ([_]bool{ false, true }) |flag| {
        try std.testing.expectEqual(@as(?Form, .line), wanted(flag, 1));
        try std.testing.expectEqual(@as(?Form, .json), wanted(flag, 2));
    }
}

test "boot profile: off, the server prints nothing and a first token keeps its time" {
    var seen: Seen = .{};
    log.Test.sink = .{ .ctx = &seen, .call = Seen.line };
    defer log.Test.sink = null;
    start(std.testing.io, 0, false, 0);
    ready(8080);
    try std.testing.expectEqual(@as(i96, 42), firstToken(7, 42));
    try std.testing.expectEqual(@as(usize, 0), seen.lines);
}

test "boot profile: on, one ready line and one first-token line, however often they are asked for" {
    var seen: Seen = .{};
    log.Test.sink = .{ .ctx = &seen, .call = Seen.line };
    defer log.Test.sink = null;
    const entry = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
    start(std.testing.io, entry, true, 0);
    defer stop();
    for (0..2) |_| ready(8080);
    try std.testing.expectEqual(@as(usize, 1), seen.lines);
    try std.testing.expect(std.mem.indexOf(u8, seen.first[0..seen.len], "[tensorfold] boot ") != null);
    for (0..2) |_| _ = firstToken(entry + 10, entry + 20);
    try std.testing.expectEqual(@as(usize, 2), seen.lines);
}

test "boot profile: serve reads --trace-boot, and capabilities lists the flag and the setting" {
    const cli = @import("cli.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    try std.testing.expect(!(try cli.parse(a, &.{"m"}, &u)).trace_boot);
    try std.testing.expect((try cli.parse(a, &.{ "m", "--trace-boot" }, &u)).trace_boot);
    var out: std.Io.Writer.Allocating = .init(a);
    try cli.capabilities(&out.writer, .{ .version = "0.0.0" });
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"--trace-boot\": {}") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"TF_BOOT_TRACE\"") != null);
}
