//! Time GGUF tokenizer JSON export and fingerprint every emitted byte.
const std = @import("std");
const gguf = @import("gguf.zig");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedGgufPathAndIterationCount;
    const iterations = try std.fmt.parseInt(usize, args[2], 10);
    var file = try gguf.File.open(a, io, args[1], .{});
    defer file.close(io);
    const doc = &file.document;
    const exportJson = gguf.tokenizer_codec.toHfTokenizerJson;

    const sample = (try exportJson(a, doc)) orelse return error.NoJsonTokenizer;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(sample, &digest, .{});
    const expected_len = sample.len;
    a.free(sample);
    const start = std.Io.Clock.awake.now(io);
    for (0..iterations) |_| {
        const bytes = (try exportJson(a, doc)) orelse return error.NoJsonTokenizer;
        defer a.free(bytes);
        if (bytes.len != expected_len) return error.JsonLengthChanged;
        std.mem.doNotOptimizeAway(bytes.ptr);
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    std.debug.print("{d} {s} {d}\n", .{ ns, &std.fmt.bytesToHex(digest, .lower), doc.data_offset });
}
