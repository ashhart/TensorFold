//! The actual decode fork/join schedule, including the failure path before shared scratch may be reused.
const std = @import("std");
pub fn run(w: anytype) !void {
    try w.fork();
    var joined = false;
    errdefer if (!joined) w.recover();
    try w.shared();
    try w.ready();
    try w.routed();
    try w.join();
    joined = true;
    try w.combine();
}
const Recording = struct {
    trace: [9]u8 = undefined,
    used: usize = 0,
    fail: u8 = 0,
    fn emit(w: *Recording, tag: u8) !void {
        w.trace[w.used] = tag;
        w.used += 1;
        if (w.fail == tag) return error.Planted;
    }
    pub fn fork(w: *Recording) !void {
        try w.emit('F');
    }
    pub fn shared(w: *Recording) !void {
        try w.emit('S');
    }
    pub fn ready(w: *Recording) !void {
        try w.emit('E');
    }
    pub fn routed(w: *Recording) !void {
        try w.emit('R');
    }
    pub fn join(w: *Recording) !void {
        try w.emit('J');
    }
    pub fn combine(w: *Recording) !void {
        try w.emit('C');
    }
    pub fn recover(w: *Recording) void {
        w.fail = 0;
        w.ready() catch unreachable;
        w.join() catch unreachable;
    }
};
test "GLM shared expert: production schedule joins success and every partially queued failure" {
    var ok: Recording = .{};
    try run(&ok);
    try std.testing.expectEqualStrings("FSERJC", ok.trace[0..ok.used]);
    for ("SERJ") |tag| {
        var bad: Recording = .{ .fail = tag };
        try std.testing.expectError(error.Planted, run(&bad));
        try std.testing.expect(std.mem.endsWith(u8, bad.trace[0..bad.used], "EJ"));
        try std.testing.expect(std.mem.indexOfScalar(u8, bad.trace[0..bad.used], 'C') == null);
    }
    var after: Recording = .{ .fail = 'C' };
    try std.testing.expectError(error.Planted, run(&after));
    try std.testing.expectEqualStrings("FSERJC", after.trace[0..after.used]);
}
