//! Time first-frame GIF decode with input already in memory and fingerprint the decoded RGBA bytes.
const std = @import("std");
const gif = @import("gif.zig");
const picture = @import("picture.zig");

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedGifPathAndIterationCount;
    const iterations = try std.fmt.parseInt(usize, args[2], 10);
    if (iterations == 0) return error.ExpectedPositiveIterationCount;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[1], a, .limited(32 << 20));
    defer a.free(bytes);
    const limits: picture.Limits = .{};

    const sample = try gif.decodeWithLimits(a, bytes, limits);
    defer a.free(sample.data);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(sample.data, &digest, .{});

    const wall_start = std.Io.Clock.awake.now(io);
    const cpu_start = std.Io.Clock.cpu_process.now(io);
    for (0..iterations) |_| {
        const frame = try gif.decodeWithLimits(a, bytes, limits);
        std.mem.doNotOptimizeAway(frame.data.ptr);
        a.free(frame.data);
    }
    const cpu_ns = cpu_start.durationTo(std.Io.Clock.cpu_process.now(io)).nanoseconds;
    const wall_ns = wall_start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    std.debug.print("{d} {d} {d}x{d} {d} {d} {s}\n", .{
        cpu_ns, wall_ns, sample.width, sample.height, sample.channels, sample.orientation, &std.fmt.bytesToHex(digest, .lower),
    });
}
