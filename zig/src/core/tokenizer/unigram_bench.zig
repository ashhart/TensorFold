//! Measure SentencePiece Unigram segmentation from normalized UTF-8; vocabulary loading is outside the timed loop.
const std = @import("std");
const spiece = @import("spiece_load.zig");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const a = init.gpa;
    const scratch = init.arena.allocator();
    const args = try init.minimal.args.toSlice(scratch);
    if (args.len != 4) return error.ExpectedModelTextAndIterations;
    const iterations = try std.fmt.parseInt(usize, args[3], 10);
    const cwd = std.Io.Dir.cwd();
    const model = try cwd.readFileAlloc(io, args[1], scratch, .limited(64 * 1024 * 1024));
    const text = try cwd.readFileAlloc(io, args[2], scratch, .limited(64 * 1024 * 1024));
    const load_start = std.Io.Clock.awake.now(io);
    const parts = try spiece.parse(scratch, scratch, model);
    const load_ns = load_start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    const u = parts.model.unigram.?;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    for (0..8) |_| {
        ids.clearRetainingCapacity();
        try u.encode(a, text, &ids);
    }
    const start = std.Io.Clock.awake.now(io);
    const cpu_start = std.Io.Clock.cpu_thread.now(io);
    for (0..iterations) |_| {
        ids.clearRetainingCapacity();
        try u.encode(a, text, &ids);
        std.mem.doNotOptimizeAway(ids.items);
    }
    const cpu_ns = cpu_start.durationTo(std.Io.Clock.cpu_thread.now(io)).nanoseconds;
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    for (ids.items) |id| {
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, id, .little);
        hash.update(&bytes);
    }
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    std.debug.print("{d} {d} {d} {d} {d} {s}\n", .{ ns, cpu_ns, load_ns, text.len, ids.items.len, &std.fmt.bytesToHex(digest, .lower) });
}
