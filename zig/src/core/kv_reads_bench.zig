//! Time ordered sparse KV cursor traversal without an attention kernel.
const std = @import("std");
const reads = @import("kv_reads.zig");

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) return error.ExpectedCaseAndIterations;
    const lanes: usize, const shared: bool = if (std.mem.eql(u8, args[1], "large")) .{ reads.cap, false } else if (std.mem.eql(u8, args[1], "shared")) .{ reads.cap, true } else if (std.mem.eql(u8, args[1], "single")) .{ 1, true } else return error.UnknownCase;
    const iterations = try std.fmt.parseInt(usize, args[2], 10);
    if (iterations == 0) return error.ExpectedPositiveIterations;
    const keys = 8192;
    var entries: [reads.cap]reads.Selection = undefined;
    for (entries[0..lanes], 0..) |*entry, lane| {
        var slots: std.ArrayList(u32) = .empty;
        for (0..keys) |slot| {
            if (shared or slot % 4 == 0 or (slot / 4 + slot % 4) % lanes == lane) try slots.append(a, @intCast(slot));
        }
        entry.* = .{ .lane = @intCast(lane), .slots = slots.items };
    }
    const initial = try reads.Cursor.init(entries[0..lanes], lanes, keys, keys, null);
    var digest: u64 = 0;
    const start = std.Io.Clock.awake.now(init.io);
    for (0..iterations) |_| {
        var cursor = initial;
        var count: usize = 0;
        while (cursor.next()) |read| {
            digest = (digest *% 31) +% (@as(u64, read.slot) << 16 | read.queries);
            count += 1;
        }
        if (count != keys) return error.WrongReadCount;
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds;
    std.debug.print("{d} {d} {x}\n", .{ ns, keys, digest });
}
