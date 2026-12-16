const std = @import("std");
const shard = @import("tfq5_shard.zig");
const format = @import("tfq5_format.zig");
const page_size = format.page_size;
const Tfp5Header = format.Tfp5Header;
const Tfp5TensorMeta = format.Tfp5TensorMeta;
const parseTfp5Bytes = shard.parseTfp5Bytes;

test "tfq5 TFP5 header: range checks refuse fields whose sums wrap u64" {
    const a = std.testing.allocator;
    const buf = try a.alloc(u8, 4 * page_size);
    defer a.free(buf);
    @memset(buf, 0);

    const good = Tfp5Header{
        .off_meta = @sizeOf(Tfp5Header),
        .off_scales = page_size,
        .off_su_sv = page_size,
        .off_weights = 3 * page_size,
        .total_weight_words = page_size / @sizeOf(u32),
    };
    @memcpy(buf[0..@sizeOf(Tfp5Header)], std.mem.asBytes(&good));
    _ = try parseTfp5Bytes(buf, false);

    const cases = [_]Tfp5Header{
        // off_meta + meta_bytes wraps to below off_scales
        .{ .num_tensors = 1, .off_meta = std.math.maxInt(u64) - @sizeOf(Tfp5TensorMeta) + 1, .off_scales = page_size, .off_su_sv = page_size, .off_weights = 3 * page_size, .total_weight_words = page_size / @sizeOf(u32) },
        // total_scale_halfs * 2 wraps to zero
        .{ .off_meta = @sizeOf(Tfp5Header), .off_scales = page_size, .off_su_sv = page_size, .off_weights = 3 * page_size, .total_scale_halfs = @as(u64, 1) << 63, .total_weight_words = page_size / @sizeOf(u32) },
        // total_weight_words * 4 wraps to zero
        .{ .off_meta = @sizeOf(Tfp5Header), .off_scales = page_size, .off_su_sv = page_size, .off_weights = 3 * page_size, .total_weight_words = @as(u64, 1) << 62 },
        // off_weights + w_bytes wraps to a small value inside the file
        .{ .off_meta = @sizeOf(Tfp5Header), .off_scales = page_size, .off_su_sv = page_size, .off_weights = std.math.maxInt(u64) - page_size + 1, .total_weight_words = 2 * page_size / @sizeOf(u32) },
    };
    for (cases) |hdr| {
        @memcpy(buf[0..@sizeOf(Tfp5Header)], std.mem.asBytes(&hdr));
        try std.testing.expectError(error.Tfq5BadBounds, parseTfp5Bytes(buf, false));
    }
}

test "tfq5 TFP5 header: parseMoeShardMetas and writeTfp5ShardBytes refuse overflows and sparse DoS" {
    const a = std.testing.allocator;
    var m_up = Tfp5TensorMeta{ .R = 128, .C = 128, .orig_R = 128, .orig_C = 128, .rate_x2 = 6 };
    try m_up.setName("e4294967295.up");
    var m_dn = Tfp5TensorMeta{ .R = 128, .C = 128, .orig_R = 128, .orig_C = 128, .rate_x2 = 6 };
    try m_dn.setName("e0.down");
    const ovf_metas = [_]Tfp5TensorMeta{ m_up, m_dn };
    const ovf_shard = shard.ParsedTfp5Shard{
        .hdr = .{},
        .raw = &.{},
        .metas = &ovf_metas,
        .scales = &.{},
        .su_sv = &.{},
        .weights = &.{},
    };
    try std.testing.expectError(error.Tfq5InvalidMoeLayout, shard.parseMoeShardMetas(a, ovf_shard));

    try m_up.setName("e1000000000.up");
    const sparse_metas = [_]Tfp5TensorMeta{ m_up, m_dn };
    const sparse_shard = shard.ParsedTfp5Shard{
        .hdr = .{},
        .raw = &.{},
        .metas = &sparse_metas,
        .scales = &.{},
        .su_sv = &.{},
        .weights = &.{},
    };
    try std.testing.expectError(error.Tfq5InvalidMoeLayout, shard.parseMoeShardMetas(a, sparse_shard));

    var m_bad_w = Tfp5TensorMeta{
        .R = 128,
        .C = 128,
        .orig_R = 128,
        .orig_C = 128,
        .rate_x2 = 6,
        .word_off = std.math.maxInt(usize) - 3,
        .word_count = 8,
    };
    try m_bad_w.setName("e0.up");
    const dummy_words: [16]u32 = @splat(0);
    try std.testing.expectError(
        error.Tfq5BadBounds,
        shard.writeTfp5ShardBytes(a, &.{m_bad_w}, &.{0}, &.{}, &dummy_words, &.{}, &.{}),
    );

    var m_ok_up = Tfp5TensorMeta{ .R = 128, .C = 128, .orig_R = 128, .orig_C = 128, .rate_x2 = 6, .word_off = 0, .word_count = 256 * 6 };
    try m_ok_up.setName("e000.up");
    var m_ok_dn = Tfp5TensorMeta{ .R = 128, .C = 128, .orig_R = 128, .orig_C = 128, .rate_x2 = 6, .word_off = 256 * 6, .word_count = 256 * 6 };
    try m_ok_dn.setName("e000.down");
    const ok_metas = [_]Tfp5TensorMeta{ m_ok_up, m_ok_dn };
    const ok_shard = shard.ParsedTfp5Shard{
        .hdr = .{},
        .raw = &.{},
        .metas = &ok_metas,
        .scales = &.{},
        .su_sv = &.{},
        .weights = &.{},
    };
    const layout = try shard.parseMoeShardMetas(a, ok_shard);
    defer a.free(layout.metas);
    try std.testing.expectEqual(@as(u32, 1), layout.num_experts);
    try std.testing.expect(!layout.has_gate);
}
