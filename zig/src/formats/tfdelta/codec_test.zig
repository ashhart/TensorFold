//! The block coder against the README's worked bodies, every shape it takes, and damaged frames and bodies.
const std = @import("std");
const codec = @import("codec.zig");
const t = std.testing;

const Coder = struct {
    encoder: *codec.Encoder,
    decoder: *codec.Decoder,

    fn init() !Coder {
        const encoder = try t.allocator.create(codec.Encoder);
        errdefer t.allocator.destroy(encoder);
        return .{ .encoder = encoder, .decoder = try t.allocator.create(codec.Decoder) };
    }

    fn deinit(self: Coder) void {
        t.allocator.destroy(self.encoder);
        t.allocator.destroy(self.decoder);
    }

    fn roundTrip(self: Coder, x: []const u8, stride: u8) !codec.Block {
        const block = self.encoder.encode(x, stride);
        const frame = try codec.Frame.read(block.frame(), x.len);
        try t.expectEqual(block.mode, frame.mode);
        try t.expectEqual(block.body.len, frame.len);
        const out = try t.allocator.alloc(u8, x.len);
        defer t.allocator.free(out);
        try self.decoder.decode(frame.mode, block.body, stride, out);
        try t.expectEqualSlices(u8, x, out);
        return block;
    }

    fn expectBody(self: Coder, mode: codec.Mode, body: []const u8, x: []const u8, stride: u8) !void {
        const block = try self.roundTrip(x, stride);
        try t.expectEqual(mode, block.mode);
        try t.expectEqualSlices(u8, body, block.body);
    }
};

/// Sixteen two-byte elements whose only change is in number 5.
const one_change_body = [_]u8{ 5, 1, 0x21, 15, 1, 0x43, 10, 0 };

test "the README's bodies come out byte for byte" {
    const coder = try Coder.init();
    defer coder.deinit();
    var x: [32]u8 = @splat(0);
    try coder.expectBody(.zero, &.{}, &x, 2);
    x[10] = 0x21;
    x[11] = 0x43;
    try coder.expectBody(.bytes, &one_change_body, &x, 2);
    try t.expectEqualSlices(u8, &.{ 0x82, 0, 0, 0 }, &coder.encoder.encode(&x, 2).frame());
    // Every element's lowest bit flipped: one full bit plane, then fifteen empty ones.
    for (&x, 0..) |*byte, i| byte.* = if (i % 2 == 0) 1 else 0;
    try coder.expectBody(.bits, &.{ 0, 2, 0xff, 0xff, 30, 0 }, &x, 2);
    try coder.expectBody(.raw, &.{ 7, 9 }, &.{ 7, 9 }, 2);
}

test "one changed byte in a full block costs nine bytes" {
    const coder = try Coder.init();
    defer coder.deinit();
    const x = try t.allocator.alloc(u8, codec.block_bytes);
    defer t.allocator.free(x);
    @memset(x, 0);
    x[2 * 300_000 + 1] = 0x80;
    try coder.expectBody(.bytes, &.{ 0xe0, 0xa7, 0x32, 1, 0x80, 0x9f, 0xd8, 0x0d, 0 }, x, 2);
}

test "every width, length and density decodes to the same bytes, never longer than raw" {
    const coder = try Coder.init();
    defer coder.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    const random = prng.random();
    var buffer: [8 * 200]u8 = undefined;
    var modes: [4]usize = @splat(0);
    for ([_]u8{ 1, 2, 4, 8 }) |stride| {
        for ([_]usize{ 1, 2, 3, 7, 8, 9, 16, 31, 64, 65, 200 }) |elements| {
            for ([_]u8{ 0, 1, 20, 128, 255 }) |density| {
                for ([_]u8{ 0x01, 0x07, 0xff }) |mask| {
                    const x = buffer[0 .. elements * stride];
                    for (x) |*byte| byte.* = if (random.int(u8) < density) random.int(u8) & mask else 0;
                    const block = try coder.roundTrip(x, stride);
                    try t.expect(block.body.len <= x.len);
                    modes[@backingInt(block.mode)] += 1;
                }
            }
        }
    }
    for (modes) |count| try t.expect(count > 0);
}

test "frames that lie about their body are refused" {
    const words = [_]u32{
        (0 << 4) | 4, // no such mode
        (1 << 4) | 0, // a zero block with a body
        (31 << 4) | 1, // raw bytes short of the block
        (33 << 4) | 1, // raw bytes past the block
        (0 << 4) | 2, // planes without a body
        (32 << 4) | 2, // planes no shorter than raw
        (32 << 4) | 3,
        0xffff_fff2,
    };
    for (words) |value| {
        var word: [codec.frame_bytes]u8 = undefined;
        std.mem.writeInt(u32, &word, value, .little);
        try t.expectError(error.CorruptPack, codec.Frame.read(word, 32));
    }
}

test "damaged plane bodies are refused" {
    const coder = try Coder.init();
    defer coder.deinit();
    var out: [32]u8 = undefined;
    for (0..one_change_body.len) |len| {
        try t.expectError(error.CorruptPack, coder.decoder.decode(.bytes, one_change_body[0..len], 2, &out));
    }
    const bodies = [_][]const u8{
        &.{ 5, 1, 0x21, 15, 1, 0x43, 10, 0, 0 }, // a byte left over
        &.{ 0x85, 0, 1, 0x21, 15, 1, 0x43, 10, 0 }, // a count longer than it needs to be
        &.{ 0x80, 0x80, 0x80, 1, 0 }, // a count of four bytes
        &.{ 33, 0 }, // zeros past the block
        &.{ 0, 33, 1 }, // literals past the block
        &.{ 0, 9, 1, 2 }, // literals past the body
        &.{ 0, 0, 32, 0 }, // a pair that adds nothing
    };
    for (bodies) |body| try t.expectError(error.CorruptPack, coder.decoder.decode(.bytes, body, 2, &out));
    // Three elements cannot fill a bit plane's byte.
    try t.expectError(error.CorruptPack, coder.decoder.decode(.bits, &.{ 6, 0 }, 2, out[0..6]));
}

test "a short base leaves the bytes past its end alone" {
    var x = [_]u8{ 1, 2, 3, 4 };
    codec.mix(&x, &.{ 1, 1 });
    try t.expectEqualSlices(u8, &.{ 0, 3, 3, 4 }, &x);
}
