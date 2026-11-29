//! TF_INK2_ROUND_TRACE=1: one stack-buffered receipt per committed lane round; inference is unchanged.
const std = @import("std");

var state: std.atomic.Value(u8) = .init(0); // 0: unread, 1: off, 2: on

fn enabled() bool {
    const cached = state.load(.monotonic);
    if (cached != 0) return cached == 2;
    const raw = std.mem.span(std.c.getenv("TF_INK2_ROUND_TRACE") orelse {
        state.store(1, .monotonic);
        return false;
    });
    const on = std.mem.eql(u8, raw, "1");
    state.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn ids(w: *std.Io.Writer, values: []const u32) !void {
    try w.writeByte('{');
    for (values, 0..) |value, i| {
        if (i != 0) try w.writeByte(',');
        try w.print("{d}", .{value});
    }
    try w.writeByte('}');
}

pub fn write(
    w: *std.Io.Writer,
    stream: []const u8,
    kind: []const u8,
    window: []const u32,
    sampled: []const u32,
    path: []const u32,
    got: []const u32,
) !void {
    try w.print("INK2_ROUND stream={s} kind={s} window=", .{ stream, kind });
    try ids(w, window);
    try w.writeAll(" sampled=");
    try ids(w, sampled);
    try w.writeAll(" path=");
    try ids(w, path);
    try w.writeAll(" got=");
    try ids(w, got);
}

pub fn emit(stream: []const u8, kind: []const u8, window: []const u32, sampled: []const u32, path: []const u32, got: []const u32) void {
    if (!enabled()) return;
    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    write(&w, stream, kind, window, sampled, path, got) catch |e| {
        std.log.warn("TF_INK2_ROUND_TRACE: receipt dropped ({t})", .{e});
        return;
    };
    std.debug.print("{s}\n", .{buf[0..w.end]});
}

test "round receipt reports the actual accepted path and committed tokens" {
    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try write(&w, "request-7", "head", &.{ 10, 11, 12, 13 }, &.{ 20, 21, 22, 23 }, &.{ 0, 1 }, &.{20});
    try std.testing.expectEqualStrings(
        "INK2_ROUND stream=request-7 kind=head window={10,11,12,13} sampled={20,21,22,23} path={0,1} got={20}",
        buf[0..w.end],
    );
}
