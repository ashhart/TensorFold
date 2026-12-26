//! Resource and token parity regression for reusable general BPE scratch.
const std = @import("std");
const tokenizer = @import("tokenizer.zig");
const steps = @import("steps.zig");

test "BPE reuses bounded word scratch without retaining symbols or merge candidates" {
    const a = std.testing.allocator;
    var t = try tokenizer.parse(a,
        \\{"model":{"type":"BPE","continuing_subword_prefix":"##",
        \\"vocab":{"a":0,"##a":1,"##b":2,"ab":3,"##ab":4,"b":5,"abab":6},
        \\"merges":[["a","##b"],["##a","##b"],["ab","##ab"]]}}
    );
    defer t.deinit();

    var storage: [4096]u8 = undefined;
    var scratch = std.heap.FixedBufferAllocator.init(&storage);
    const bounded = scratch.allocator();
    var ctx = steps.Context{ .a = bounded, .matcher = .{ .a = bounded } };
    var output: [64]u32 = undefined;
    var ids: std.ArrayList(u32) = .initBuffer(&output);
    const long_word: [48]u8 = @splat('b');
    var long_ids: [48]u32 = @splat(2);
    long_ids[0] = 5;
    try t.model.tokenize(&ctx, &t.vocab, &long_word, &ids);
    try std.testing.expectEqualSlices(u32, &long_ids, ids.items);
    ids.clearRetainingCapacity();

    for (0..512) |_| {
        try t.model.tokenize(&ctx, &t.vocab, "ababab", &ids);
        try std.testing.expectEqualSlices(u32, &.{ 6, 4 }, ids.items);
        ids.clearRetainingCapacity();

        try t.model.tokenize(&ctx, &t.vocab, "bba", &ids);
        try std.testing.expectEqualSlices(u32, &.{ 5, 2, 1 }, ids.items);
        ids.clearRetainingCapacity();
    }
}
