//! Time short pre-split ByteLevel pieces with a deterministic merge table.
const std = @import("std");
const bpe = @import("fast_bpe.zig");
const models = @import("model.zig");

const chunks = [_][]const u8{ "the", "ing", "urn", "abc", "ret", "ell", "you", "and" };

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) return error.ExpectedCorpusAndIterations;
    const width: usize = if (std.mem.eql(u8, args[1], "short")) 2 else if (std.mem.eql(u8, args[1], "dense")) 7 else return error.UnknownCorpus;
    const iterations = try std.fmt.parseInt(usize, args[2], 10);
    if (iterations == 0) return error.ExpectedPositiveIterations;
    const fast: bpe.FastPath = .{ .split = .o200k, .byte_ids = @bitCast(std.simd.iota(u32, 256)) };
    const vocab = std.StringHashMap(u32).init(a);
    var model: models.Model = .{ .kind = .bpe };
    for (chunks, 0..) |word, i| {
        const id: u32 = @intCast(256 + 2 * i);
        try model.merges.put(a, @as(u64, word[0]) << 32 | word[1], .{ .rank = id - 256, .id = id });
        try model.merges.put(a, @as(u64, id) << 32 | word[2], .{ .rank = id - 255, .id = id + 1 });
    }

    const spans = try a.alloc([2]usize, if (width == 2) 64 else 16384);
    const text = try a.alloc(u8, spans.len * width * 3);
    for (spans, 0..) |*span, i| {
        const start = i * width * 3;
        span.* = .{ start, start + width * 3 };
        var key = i;
        for (0..width) |j| {
            @memcpy(text[start + j * 3 ..][0..3], chunks[key % chunks.len]);
            key /= chunks.len;
        }
    }
    var out: std.ArrayList(u32) = .empty;
    try out.ensureTotalCapacity(a, text.len);
    try bpe.encodeSpans(&fast, &model, &vocab, a, text, spans, &out);
    const count = out.items.len;
    const start = std.Io.Clock.awake.now(init.io);
    for (0..iterations) |_| {
        out.clearRetainingCapacity();
        try bpe.encodeSpans(&fast, &model, &vocab, a, text, spans, &out);
        if (out.items.len != count) return error.TokenCountChanged;
        std.mem.doNotOptimizeAway(out.items.ptr);
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds;
    const digest = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(out.items));
    std.debug.print("{d} {d} {x}\n", .{ ns, count, digest });
}
