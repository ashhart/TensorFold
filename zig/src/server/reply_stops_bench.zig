//! Time the streaming stop scan and fingerprint the visible length at each chunk boundary.
const std = @import("std");
const Stops = @import("reply_stops.zig").Stops;
const Sha256 = std.crypto.hash.sha2.Sha256;

const Fixture = struct { name: []const u8, chunk: usize, stops: []const []const u8 };
const short = "<END>";
const long = repeated("<END>", 15) ++ "!";
const fixtures = [_]Fixture{
    .{ .name = "none", .chunk = 4, .stops = &.{} },
    .{ .name = "short", .chunk = 4, .stops = &.{short} },
    .{ .name = "mixed", .chunk = 4, .stops = &.{ "<E>", "<DONE>", "日本語", long } },
    .{ .name = "mixed", .chunk = 13, .stops = &.{ "<E>", "<DONE>", "日本語", long } },
    .{ .name = "long", .chunk = 4, .stops = &.{long} },
};
const reply = repeated("The small reply keeps growing. Some literal markers <EN are not full stops. ", 96) ++
    "<END> between markers <E>" ++ long ++ "after the stop";

fn repeated(comptime part: []const u8, comptime count: usize) [part.len * count]u8 {
    var out: [part.len * count]u8 = undefined;
    for (0..count) |i| @memcpy(out[i * part.len ..][0..part.len], part);
    return out;
}

noinline fn scan(f: Fixture, text: []const u8, hash: ?*Sha256) usize {
    var state: Stops.Scan = .{};
    const stops: Stops = .{ .strings = f.stops };
    var total: usize = 0;
    var end: usize = 0;
    while (end < text.len) {
        end = @min(end + f.chunk, text.len);
        const visible = stops.visibleScan(text[0..end], true, &state).len;
        if (hash) |h| h.update(std.mem.asBytes(&visible));
        total += visible;
    }
    return total;
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.ExpectedRepetitions;
    const reps = try std.fmt.parseInt(u16, args[1], 10);
    if (reps == 0) return error.ExpectedRepetitions;
    const a = init.gpa;
    const text = try a.dupe(u8, reply);
    defer a.free(text);
    for (fixtures) |f| {
        var hash: Sha256 = .init(.{});
        if (scan(f, text, &hash) == 0) return error.EmptyScan;
        const digest = std.fmt.bytesToHex(hash.finalResult(), .lower);
        const start = std.Io.Clock.cpu_thread.now(init.io);
        for (0..reps) |_| std.mem.doNotOptimizeAway(scan(f, text, null));
        const elapsed = start.durationTo(std.Io.Clock.cpu_thread.now(init.io)).nanoseconds;
        std.debug.print("{s},{d},{d},{d},{s}\n", .{ f.name, f.chunk, f.stops.len, @divTrunc(elapsed, reps), &digest });
    }
}
