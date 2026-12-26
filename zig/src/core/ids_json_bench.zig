//! Time token-ID serialization and report wall and thread CPU nanoseconds plus the output digest.
const std = @import("std");
const ids_json = @import("ids_json.zig");

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) return error.ExpectedTokenCountExclusiveUpperBoundAndIterations;
    const len = try std.fmt.parseInt(usize, args[1], 10);
    const limit = try std.fmt.parseInt(u32, args[2], 10);
    const count = try std.fmt.parseInt(usize, args[3], 10);
    if (len > 1000000 or count == 0) return error.InvalidBenchmarkArguments;
    const ids = try a.alloc(u32, len);
    defer a.free(ids);
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const random = prng.random();
    for (ids) |*id| id.* = if (limit == 0) random.int(u32) else random.uintLessThan(u32, limit);
    for (0..3) |_| a.free(try ids_json.write(a, ids));
    const start = std.Io.Clock.awake.now(init.io);
    const cpu_start = std.Io.Clock.cpu_thread.now(init.io);
    for (0..count) |_| {
        const bytes = try ids_json.write(a, ids);
        std.mem.doNotOptimizeAway(bytes.ptr);
        a.free(bytes);
    }
    const cpu_ns = cpu_start.durationTo(std.Io.Clock.cpu_thread.now(init.io)).nanoseconds;
    const ns = start.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds;
    const bytes = try ids_json.write(a, ids);
    defer a.free(bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    std.debug.print("{d} {d} {s}\n", .{ ns, cpu_ns, &std.fmt.bytesToHex(digest, .lower) });
}
