//! Compare the synchronized Qwen4 MTP FP8 expert layer with the split checkpoint, one projection at a time.
const std = @import("std");
const testing = @import("check.zig");

const experts = 256;
const hidden = 2048;
const width = 512;
const codes = hidden * width;
const blocks = (hidden / 128) * (width / 128);
const scales = blocks * @sizeOf(f32);
const Projection = enum { gate_proj, up_proj, down_proj };

pub fn check(a: std.mem.Allocator, reader: anytype, layer: anytype) !void {
    try testing.expect(layer.view.format == .fp8g, "QWEN4_MTP expected FP8 experts", .{});
    inline for (.{ "up", "down", "up_scale", "down_scale" }, .{ 2 * codes, codes, 2 * scales, scales }) |name, stride| {
        const buffer = @field(layer.*, name);
        try testing.expect(buffer.len == experts * stride, "QWEN4_MTP {s} has {d} bytes, expected {d}", .{
            name, buffer.len, experts * stride,
        });
        try testing.expect(buffer.ptr == @field(layer.view, name), "QWEN4_MTP {s} view pointer differs from the loaded buffer", .{name});
    }

    const weights = try a.alloc(u8, 2 * codes);
    defer a.free(weights);
    var scale_bytes: [2 * scales]u8 = undefined;
    var checked: usize = 0;
    for (0..experts) |expert| {
        try layer.up.download(expert * 2 * codes, weights);
        try layer.up_scale.download(expert * 2 * scales, &scale_bytes);
        try projection(reader, expert, .gate_proj, weights, scale_bytes[0..scales]);
        try projection(reader, expert, .up_proj, weights, scale_bytes[scales..]);
        checked += weights.len + scale_bytes.len;

        try layer.down.download(expert * codes, weights[0..codes]);
        try layer.down_scale.download(expert * scales, scale_bytes[0..scales]);
        try projection(reader, expert, .down_proj, weights[0..codes], scale_bytes[0..scales]);
        checked += codes + scales;
    }
    try testing.expect(checked == 805_502_976, "QWEN4_MTP checked {d} bytes, expected 805502976", .{checked});
    testing.pass("QWEN4_MTP cuda FP8 expert bytes exact layers=1 experts={d} bytes={d}", .{ experts, checked });
}

fn projection(reader: anytype, expert: usize, comptime proj: Projection, weights: []const u8, scale_bytes: []const u8) !void {
    const mark = if (reader.lazy) reader.checkpoint.lazyMark() else 0;
    defer if (reader.lazy) reader.checkpoint.unmapLazy(mark);

    const n = if (proj == .down_proj) hidden else width;
    const k = if (proj == .down_proj) width else hidden;
    const count = if (proj == .down_proj) 1 else 2;
    const slot = if (proj == .up_proj) 1 else 0;
    var buf: [128]u8 = undefined;
    const scale_name = try std.fmt.bufPrint(&buf, "mtp.layers.0.mlp.experts.{d}.{s}.weight_scale_inv", .{ expert, @tagName(proj) });
    const name = scale_name[0 .. scale_name.len - "_scale_inv".len];
    const w = try reader.get(name);
    try testing.expect(w.is(.f8_e4m3, &.{ n, k }) and w.bytes.len == codes, "{s} expected FP8 [{d},{d}] ({d} bytes), got {d} bytes", .{
        name, n, k, codes, w.bytes.len,
    });

    // Map source words to [n/32][k/32][projection][lane][half][tile] independently of the loader's packers.
    const src = std.mem.bytesAsSlice(u32, w.bytes);
    const dst = std.mem.bytesAsSlice(u32, weights);
    for (0..n) |row| for (0..k / 4) |word| {
        const block = row / 32 * (k / 32) + word / 8;
        const lane = row % 8 * 4 + word % 4;
        const at = ((block * count + slot) * 32 + lane) * 8 + (word / 4 % 2) * 4 + row / 8 % 4;
        const i = row * (k / 4) + word;
        if (dst[at] != src[i]) {
            return testing.expect(false, "{s} packed word {d} got 0x{x:0>8}, expected source word {d} 0x{x:0>8}", .{
                name, at, dst[at], i, src[i],
            });
        }
    };

    const s = try reader.get(scale_name);
    try testing.expect(s.is(s.dtype, &.{ n / 128, k / 128 }), "{s} expected shape [{d},{d}]", .{ scale_name, n / 128, k / 128 });
    switch (s.dtype) {
        .f32 => try testing.sameBytes(scale_name, scale_bytes, s.bytes),
        .bf16 => {
            try testing.expect(s.bytes.len == blocks * 2, "{s} has {d} bytes, expected {d}", .{ scale_name, s.bytes.len, blocks * 2 });
            // A little-endian BF16 supplies the upper two bytes of each F32.
            var widened: [scales]u8 = @splat(0);
            for (0..blocks) |i| @memcpy(widened[4 * i + 2 ..][0..2], s.bytes[2 * i ..][0..2]);
            try testing.sameBytes(scale_name, scale_bytes, &widened);
        },
        else => try testing.expect(false, "{s} expected BF16 or F32, got {s}", .{ scale_name, @tagName(s.dtype) }),
    }
}
