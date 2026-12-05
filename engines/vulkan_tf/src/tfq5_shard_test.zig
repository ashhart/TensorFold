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
