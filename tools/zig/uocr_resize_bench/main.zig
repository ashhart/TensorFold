//! Time only the production BF16 position-table resize; print its output fingerprint after timing.
const std = @import("std");
const resize = @import("resize");

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedSamOrClipAndIterationCount;
    const shape = if (std.mem.eql(u8, args[1], "sam"))
        .{ @as(usize, 64), @as(usize, 40), @as(usize, 768) }
    else if (std.mem.eql(u8, args[1], "clip"))
        .{ @as(usize, 16), @as(usize, 10), @as(usize, 1024) }
    else
        return error.ExpectedSamOrClipAndIterationCount;
    const n_in, const n_out, const channels = shape;
    const iterations = try std.fmt.parseInt(usize, args[2], 10);
    if (iterations == 0) return error.ExpectedPositiveIterationCount;
    const src = try init.gpa.alloc(u16, n_in * n_in * channels);
    defer init.gpa.free(src);
    const out = try init.gpa.alloc(u16, n_out * n_out * channels);
    defer init.gpa.free(out);
    var prng = std.Random.DefaultPrng.init(217);
    const random = prng.random();
    for (src) |*v| v.* = resize.bf16(random.float(f32) * 2 - 1);
    try resize.bicubicGrid(init.gpa, src, n_in, n_out, channels, out);
    const start = std.Io.Clock.awake.now(init.io);
    for (0..iterations) |_| {
        try resize.bicubicGrid(init.gpa, src, n_in, n_out, channels, out);
        std.mem.doNotOptimizeAway(out.ptr);
    }
    const elapsed = start.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds;
    const fingerprint = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(out));
    std.debug.print("{d} {x}\n", .{ elapsed, fingerprint });
}
