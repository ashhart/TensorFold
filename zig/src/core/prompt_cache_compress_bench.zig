//! Benchmark encodeCompressed on `.auto` chunks whose fp32-split trial loses; prints `ns stored digest ok` on stderr.
const std = @import("std");
const comp = @import("prompt_cache_compress.zig");

const Rng = struct {
    state: u64,
    fn next(self: *Rng) u64 {
        var s = self.state;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.state = s;
        return s;
    }
};

fn fillMixed(raw: []u8, rng: *Rng) void {
    for (0..raw.len / 2) |i| {
        const w: u16 = if (rng.next() % 3 == 0) @truncate(rng.next()) else 0x3d00 | @as(u16, @truncate(rng.next()));
        std.mem.writeInt(u16, raw[2 * i ..][0..2], w, .little);
    }
}

fn digest64(bytes: []const u8) u64 {
    var h: u64 = 0xcbf2_9ce4_8422_2325;
    for (bytes) |b| h = (h ^ b) *% 0x0000_0100_0000_01b3;
    return h;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    var arena: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) return error.ExpectedSizeAndIterationCount;
    const size = try std.fmt.parseInt(usize, args[1], 10);
    const iterations = try std.fmt.parseInt(usize, args[2], 10);
    if (size < comp.min_compress_bytes or size % 4 != 0) return error.BadSize;

    const raw = try a.alloc(u8, size);
    var rng: Rng = .{ .state = 0x5eed_c0de };
    fillMixed(raw, &rng);

    const gpa = init.gpa;
    var stored: usize = 0;
    var digest: u64 = 0;
    if (try comp.encodeCompressed(gpa, raw, .auto)) |first| {
        stored = first.len;
        digest = digest64(first);
        gpa.free(first);
    } else return error.Incompressible;

    const start = std.Io.Clock.awake.now(io);
    for (0..iterations) |_| {
        const encoded = (try comp.encodeCompressed(gpa, raw, .auto)).?;
        defer gpa.free(encoded);
        if (encoded.len != stored or digest64(encoded) != digest) return error.ParityMismatch;
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    try std.Io.File.stderr().writeStreamingAll(io, try std.fmt.allocPrint(a, "{d} {d} {x:0>16} ok\n", .{ ns, stored, digest }));
}
