//! Time indexed checkpoint planning without opening shards, and fingerprint its ordered results.
const std = @import("std");
const Plan = @import("checkpoint_plan.zig").Plan;
const Sha256 = std.crypto.hash.sha2.Sha256;

fn addBytes(hash: *Sha256, value: []const u8) void {
    const len = value.len;
    hash.update(std.mem.asBytes(&len));
    hash.update(value);
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedModelDirectoryAndIterationCount;
    const iterations = try std.fmt.parseInt(usize, args[2], 10);
    if (iterations == 0) return error.InvalidIterationCount;

    const expected = blk: {
        var plan = try Plan.read(a, io, args[1]);
        defer plan.deinit();
        const map = plan.map orelse return error.ExpectedWeightMap;
        var hash = Sha256.init(.{});
        for (plan.names, plan.paths) |name, path| {
            addBytes(&hash, name);
            addBytes(&hash, path);
        }
        for (map.keys(), map.values()) |tensor, shard| {
            addBytes(&hash, tensor);
            addBytes(&hash, shard.string);
        }
        break :blk .{ hash.finalResult(), map.count(), plan.names.len };
    };
    const start = std.Io.Clock.awake.now(io);
    for (0..iterations) |_| {
        var plan = try Plan.read(a, io, args[1]);
        defer plan.deinit();
        std.mem.doNotOptimizeAway(plan.names.ptr);
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    std.debug.print("{d} {s} {d} {d}\n", .{ ns, &std.fmt.bytesToHex(expected[0], .lower), expected[1], expected[2] });
}
