//! A patched variant found again costs the run arena nothing: its lookup key is not left there on a hit.
const std = @import("std");
const replay = @import("replay.zig");
const variants = @import("variants.zig");

test "Flash Next memory: a patched variant found again takes no run arena bytes" {
    const gpa = std.testing.allocator;
    const backing = try gpa.alloc(u8, 1 << 16);
    defer gpa.free(backing);
    var arena: std.heap.FixedBufferAllocator = .init(backing);
    var r: replay.Run = undefined;
    r.arena = arena.allocator();
    r.variants = .empty;
    r.objects = .{};
    r.fsr = null;
    r.sb_index = false;
    r.device = .{};
    var v: replay.Variant = .{ .inputs = &.{}, .outputs = &.{}, .meta = &.{}, .pipe = .{}, .name = "qa_hc_down_rows", .text = "constexpr int BITS = 6;\nconstexpr int GS = 32;\nkernel void qa_hc_down_rows() {}\n" };
    const consts = [_]variants.Const{ .{ .name = "BITS", .value = 4 }, .{ .name = "GS", .value = 64 } };
    const key = "qa_hc_down_rows|BITS=4|GS=64"; // the key the insert writes

    const first = try variants.patched(&r, &v, &consts); // a miss: compiled and kept under its key
    try std.testing.expect(r.variants.get(key) == first);
    arena.buffer = backing[0 .. arena.end_index + key.len - 1]; // fewer bytes left than one key
    const used = arena.end_index;
    const again = try variants.patched(&r, &v, &consts);
    try std.testing.expectEqual(first, again);
    try std.testing.expectEqual(used, arena.end_index);
}
