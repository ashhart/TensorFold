//! Real mesh entry methods over a recording Metal encoder, without a device or shader compiler.
const std = @import("std");
const mtl = @import("metal");
const mesh = @import("src/core/pair_mesh.zig");
const wire = @import("src/core/pair_wire.zig");

test "pair wire: default TP and PP enqueue every FP32 payload byte and disable producer packing" {
    var bytes: [4096]u32 = @splat(0);
    var pipe_bytes: [4096]u32 = @splat(0);
    var storage: [256]u8 align(256) = @splat(0);
    var p: mesh.Pair = .{ .rank = 0, .ranks = 4, .peer = 1, .tp = 4, .pp = 2, .tp_rank = 0, .pp_rank = 0, .last_stage_rank0 = 2, .cfg = undefined, .l = undefined, .win = &.{}, .wbuf = undefined, .pipes = undefined, .bytes = undefined, .pipe_bytes = undefined, .pick_bytes = undefined };
    inline for (@typeInfo(@TypeOf(p.pipes)).@"struct".field_names) |name| @field(p.pipes, name) = .{};
    p.wire_mode = try wire.parse(null);
    p.tp = 4;
    p.ranks = 4;
    p.pp = 2;
    p.q8_min_rows = 0;
    p.bytes = &bytes;
    p.pipe_bytes = &pipe_bytes;
    p.wbuf = .{ .id = 1, .data = &storage };
    p.l = .{ .slot = 4096, .tp = 4, .pp = 2, .ranks = 4 };
    p.next_stage_peer = 1;
    const ref = mesh.Ref{ .buf = p.wbuf };
    const enc: mtl.ComputeEncoder = .{};
    try std.testing.expectEqual(@as(u32, 1), p.packTarget().info[1]);
    for ([_]u32{ 1, 16, 32, 64 }) |rows| {
        p.addRms(enc, ref, ref, ref, rows, 64, 1e-6);
        try std.testing.expectEqual(rows * 64 * 4, bytes[p.x]);
        p.pipeSend(enc, ref, rows, 64);
        try std.testing.expectEqual(rows * 64 * 4, pipe_bytes[p.pipe_tx]);
    }
}

test "pair wire: a silent mesh peer fails and stays quarantined, without a link or GPU" {
    const alive = @import("src/core/pair_mesh_alive.zig");
    const layout = @import("src/core/pair_layout.zig");
    var p: mesh.Pair = .{ .rank = 0, .ranks = 2, .peer = 1, .tp = 2, .pp = 1, .tp_rank = 0, .pp_rank = 0, .last_stage_rank0 = 0, .cfg = .{ .rank = 0, .library = "", .links = &.{.{ .peer = 1, .device = "fixture", .via = "fixture", .port = 7490, .name = "fixture" }} }, .l = .{ .slot = 4096, .tp = 2, .pp = 1, .ranks = 2 }, .win = undefined, .wbuf = undefined, .pipes = undefined, .bytes = undefined, .pipe_bytes = undefined, .pick_bytes = undefined, .silent_ms = 0 };
    const words = try std.testing.allocator.alloc(u64, p.l.window() / 8);
    defer std.testing.allocator.free(words);
    @memset(words, 0);
    p.win = std.mem.sliceAsBytes(words);
    @atomicStore(u64, p.word64(p.l.flags() + alive.beatFlag(1)), 1, .release);
    const off = p.l.flags() + layout.CMD_FLAG;
    try std.testing.expectError(error.PairPeerSilent, alive.wait(&p, off, 1, false));
    try std.testing.expect(p.failed.load(.acquire));
    @atomicStore(u64, p.word64(off), 1, .release);
    try std.testing.expectError(error.PairPeerSilent, alive.wait(&p, off, 1, false));
}
