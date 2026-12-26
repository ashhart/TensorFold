//! Host tests for exl3_lane scratch sizing, chunk caps and load-option defaults.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const lane = @import("exl3_lane.zig");
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = lane.x3_fast;

test "an EXL3 config's scratch holds its widest launch and the release's takes none" {
    var c: Config = .{};
    try std.testing.expectEqual(@as(usize, 0), try lane.scratchBytes(&.{ .format = .release_fp8 }));
    try lane.check(&c);
    try std.testing.expectEqual(@as(u32, 18), lane.fastMaxRows(6));
    try std.testing.expectEqual(@as(u32, 14), lane.fastMaxRows(8));
    try std.testing.expect((try lane.scratchBytes(&c)) >= 16 * 5120 * 2 + 16 * @as(usize, c.vocab) * 4);
    try std.testing.expect((try lane.scratchBytes(&c)) >= try x3_fast.moeScratchBytes(c.hidden, c.expert_width, 18 * 6));
    c.q_lora = 1200;
    try std.testing.expectError(error.UnsupportedExl3Shape, lane.check(&c));
    try std.testing.expectError(error.UnsupportedExl3Shape, lane.scratchBytes(&c));
}

test "EXL3 scratch caps the vocab head and exact experts at 16 rows" {
    const c: Config = .{};
    try std.testing.expectEqual(lane.Mode.off, (lane.LoadOptions{}).prefill_tensorops);
    try std.testing.expectEqual(true, (lane.LoadOptions{}).fast_decode);
    const bytes = try lane.scratchBytes(&c);
    try std.testing.expectEqual(@as(usize, 34_209_792), bytes);
    try std.testing.expect(bytes < 40 * 1024 * 1024);
    try std.testing.expect(bytes < try x3.scratchBytes(c.hidden, c.vocab, lane.max_rows));
    try std.testing.expectEqual(lane.max_rows, try lane.chunkRows(c.hidden, c.expert_width, lane.max_rows, bytes));
    try std.testing.expectEqual(lane.head_max_rows, try lane.chunkRows(c.hidden, c.vocab, lane.max_rows, bytes));
    const one_row = try x3.scratchBytes(c.hidden, c.vocab, 1);
    try std.testing.expectEqual(@as(u32, 1), try lane.chunkRows(c.hidden, c.vocab, 1, one_row));
    try std.testing.expectEqual(lane.head_max_rows, try lane.chunkRows(c.hidden, c.vocab, 32, try x3.scratchBytes(c.hidden, c.vocab, 16)));
    try std.testing.expectError(error.ScratchTooSmall, lane.chunkRows(c.hidden, c.vocab, lane.max_rows, 0));
}

test "EXL3 fast decode default is on and 0 opts out" {
    try std.testing.expect((lane.LoadOptions{}).fast_decode);
    try std.testing.expect(!(lane.LoadOptions{ .fast_decode = false }).fast_decode);
}

test "exl3 lane: small-row ozaki loads independently of prefill_tensorops while CRT stays null" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    for ([_]lane.Mode{ .twosum, .turbo }) |mode| {
        var pipes = try lane.Pipes.loadWith(device, .{ .prefill_tensorops = mode, .prefill_ozaki = true });
        defer pipes.deinit();
        try std.testing.expect(pipes.ozaki == null);
        try std.testing.expect(pipes.ozaki_moe == null);
        try std.testing.expect(pipes.ozaki_small != null);
        try std.testing.expect(pipes.ozaki_moe_small != null);
        try std.testing.expect(pipes.ozakiSmall() != null);
        try std.testing.expect(pipes.ozakiMoeSmall() != null);
    }
    var off = try lane.Pipes.loadWith(device, .{ .prefill_tensorops = .twosum, .prefill_ozaki = false });
    defer off.deinit();
    try std.testing.expect(off.ozaki == null);
    try std.testing.expect(off.ozaki_moe == null);
    try std.testing.expect(off.ozaki_small == null);
    try std.testing.expect(off.ozaki_moe_small == null);
}
