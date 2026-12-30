//! Semi-AR kernel ABI: the layouts the shaders bind, and the carry and selector arguments each pass needs.
const std = @import("std");
const t = std.testing;
const abi = @import("semiar_abi.zig");

test "Semi-AR ABI: the key, the arguments and the landing header keep the layout the shaders are compiled against" {
    try t.expectEqual(@as(usize, 32), @sizeOf(abi.DraftKey));
    try t.expectEqual(@as(usize, 16), @alignOf(abi.DraftKey));
    try t.expectEqual(@as(usize, 12), @offsetOf(abi.DraftKey, "pos"));
    try t.expectEqual(@as(usize, 16), @offsetOf(abi.DraftKey, "law"));
    try t.expectEqual(@as(usize, 20), @offsetOf(abi.DraftKey, "top_p"));
    try t.expectEqual(@as(usize, 80), @sizeOf(abi.Args));
    try t.expectEqual(@as(usize, 16), @alignOf(abi.Args));
    inline for ([_]struct { name: []const u8, at: usize }{
        .{ .name = "which", .at = 8 },        .{ .name = "pass_idx", .at = 12 },
        .{ .name = "src_stride", .at = 16 },  .{ .name = "src_off", .at = 20 },
        .{ .name = "dst_rows", .at = 24 },    .{ .name = "skip_slot0", .at = 28 },
        .{ .name = "layer", .at = 32 },       .{ .name = "side", .at = 36 },
        .{ .name = "in_buf", .at = 40 },      .{ .name = "out_buf", .at = 44 },
        .{ .name = "walk_stride", .at = 48 }, .{ .name = "add", .at = 52 },
        .{ .name = "eps", .at = 56 },         .{ .name = "cap", .at = 60 },
        .{ .name = "layers_n", .at = 64 },    .{ .name = "bypass_slot0_selector", .at = 68 },
    }) |field| try t.expectEqual(field.at, @offsetOf(abi.Args, field.name));
    try t.expectEqual(@as(usize, 160), @sizeOf(abi.CalibrationHeader));
    try t.expectEqual(@as(usize, 16), @alignOf(abi.CalibrationHeader));
    inline for ([_]struct { name: []const u8, at: usize }{
        .{ .name = "observed", .at = 0 }, .{ .name = "landed", .at = 64 },     .{ .name = "tau1", .at = 128 },
        .{ .name = "tau2", .at = 132 },   .{ .name = "blocks", .at = 136 },    .{ .name = "depth", .at = 140 },
        .{ .name = "pass", .at = 144 },   .{ .name = "continues", .at = 148 }, .{ .name = "reach", .at = 152 },
        .{ .name = "held", .at = 156 },
    }) |field| try t.expectEqual(field.at, @offsetOf(abi.CalibrationHeader, field.name));
}

test "Semi-AR ABI: fresh arguments name this drafter's geometry, and one walk holds a whole proposal's words" {
    const args = abi.Args{};
    try t.expectEqual(@as(u32, 2304), args.hidden);
    try t.expectEqual(@as(u32, 144), args.groups);
    try t.expectEqual(@as(u32, 8), args.dst_rows);
    try t.expectEqual(@as(u32, abi.proposal_rows), args.walk_stride);
    try t.expectEqual(@as(i32, -1), args.in_buf);
    try t.expectEqual(@as(i32, -1), args.out_buf);
    try t.expectEqual(@as(f32, 1e-6), args.eps);
    try t.expectEqual(@as(f32, 30), args.cap);
    try t.expectEqual(@as(u32, 5), args.layers_n);
    try t.expectEqual(@as(usize, 24), abi.proposal_rows);
    try t.expectEqual(@as(usize, 23), abi.proposal_depth);
    try t.expectEqual(@as(usize, 784), abi.walk_words);
    try t.expectEqual(@as(usize, 3136), abi.walk_bytes);
}

test "Semi-AR ABI: a second pass saves the carry a third reads, and only when a third pass can follow" {
    const write = abi.carryArgs(4, 3, 1, 3, 256_000);
    const read = abi.carryArgs(4, 3, 2, 3, 256_000);
    try t.expectEqual(@as(i32, 0), write.out_buf);
    try t.expectEqual(@as(i32, -1), write.in_buf);
    try t.expectEqual(write.out_buf, read.in_buf);
    try t.expectEqual(@as(i32, -1), read.out_buf);
    try t.expectEqual(@as(u32, 1), write.which);
    try t.expectEqual(@as(u32, 1), write.add);
    try t.expectEqual(@as(u32, 4), write.layer);
    try t.expectEqual(@as(u32, 3), write.side);
    try t.expectEqual(@as(u32, 256_000), write.src_stride);
    const plain = abi.carryArgs(4, 2, 1, 3, 256_000);
    try t.expectEqual(@as(u32, 0), plain.which);
    try t.expectEqual(@as(u32, 0), plain.add);
    const short = abi.carryArgs(4, 3, 1, 2, 256_000);
    try t.expectEqual(@as(i32, -1), short.out_buf);
}

test "Semi-AR ABI: the selector draws with the key only when asked, and carries the slot-zero bypass" {
    const keyed = abi.selectorArgs(2, true, false);
    try t.expectEqual(@as(u32, 2), keyed.pass_idx);
    try t.expectEqual(@as(u32, 1), keyed.add);
    try t.expectEqual(@as(u32, 0), keyed.bypass_slot0_selector);
    const bypassed = abi.selectorArgs(0, false, true);
    try t.expectEqual(@as(u32, 0), bypassed.pass_idx);
    try t.expectEqual(@as(u32, 0), bypassed.add);
    try t.expectEqual(@as(u32, 1), bypassed.bypass_slot0_selector);
}
