//! The prompt runner's own checks: the cone's rows under the release config, and a saved chunk's one release.
const std = @import("std");
const prompt = @import("prompt.zig");

const Config = @import("dsv41").config.Config;
const Opts = prompt.Opts;
const Prompt = prompt.Prompt;
const Chunk = prompt.Chunk;
const keptOf = prompt.keptOf;
const tailRows = prompt.tailRows;
const check = prompt.check;

test "the cone's rows by layer under the release config: kept 128, the ring's spare rows" {
    const c: Config = .{};
    const o: Opts = .{};
    try std.testing.expectEqual(@as(u32, 128), keptOf(&c, o));
    try std.testing.expectEqual(@as(u32, 17), keptOf(&c, .{ .kept = 1 }));
    try std.testing.expectEqual(@as(u32, 128 + 20 * 127), try tailRows(&c, o));
    try std.testing.expectEqual(@as(u32, 128), try tailRows(&c, .{ .replay = true }));
    try std.testing.expectEqual(@as(u32, 20), try check(&c));
    _ = @import("prefill_mode.zig");
    _ = @import("prompt_steps.zig");
}

test "a saved chunk is let go exactly once, on the wait, the clear, the restart and the close" {
    // Buffers are Metal objects a host test cannot count (its build owns its slots): this checks the bookkeeping.
    var pr: Prompt = .{ .o = .{ .chunk = 8 }, .max_chunk = 8, .active_chunk = 8, .d = 0, .s = undefined, .b = undefined, .ix = &.{} };
    for (&pr.last) |*saved| saved.* = .{ .n = 0 };
    try Chunk.settle(&pr.last, 0); // a wait takes its set's record and leaves the other
    try std.testing.expect(pr.last[0] == null and pr.last[1] != null);
    pr.held[1].ids = 8;
    pr.rewind(); // the restart takes both, and the hold with them
    try std.testing.expect(pr.last[0] == null and pr.last[1] == null and pr.held[1].ids == 0);
    for (&pr.last) |*saved| saved.* = .{ .n = 0 };
    Chunk.settleAll(&pr.last); // a failed encode settles what it left; a second close finds nothing to take twice
    Chunk.settleAll(&pr.last);
    Chunk.releaseAll(&pr.last);
    try std.testing.expect(pr.last[0] == null and pr.last[1] == null);
    pr.stage = .{ .tail = @ptrFromInt(0x1000), .a = 0, .b = 8, .set = 0 }; // only its own slot's prepared chunk
    pr.forget(@ptrFromInt(0x2000));
    try std.testing.expect(pr.stage != null);
    pr.forget(@ptrFromInt(0x1000));
    try std.testing.expect(pr.stage == null);
    // the slot and range a hold names are its chunk: another slot's or another range's is written whole
    pr.held[0].ids = 8;
    pr.held[0].key = .{ .tail = @ptrFromInt(0x1000), .a = 0, .n = 8 };
    try std.testing.expect(pr.held[0].isChunk(.{ .tail = @ptrFromInt(0x1000), .a = 0, .n = 8 }));
    try std.testing.expect(!pr.held[0].isChunk(.{ .tail = @ptrFromInt(0x2000), .a = 0, .n = 8 }));
    try std.testing.expect(!pr.held[0].isChunk(.{ .tail = @ptrFromInt(0x1000), .a = 8, .n = 8 }));
}
