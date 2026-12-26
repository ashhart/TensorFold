//! A packed image gives back its exact bytes, and a damaged one is an error rather than other bytes.
const std = @import("std");
const image = @import("image.zig");
const built = @import("built");
const t = std.testing;

/// Twenty kernel signatures deflated by zlib at level 9: a stream this module's own packer did not write.
const signatures = "TFIMAGE\x01" ++
    "\xea\x01\x00\x00\x00\x00\x00\x00\x96\xb6\xb8\x1b\xdf\xe6\xc7\x16" ++
    "\x75\xcf\xbd\x0a\x80\x20\x00\x85\xd1\xdd\xa7\x70\xb4\xad\x6b\xff\xf8\x30\x2e\x19\x84" ++
    "\x91\x20\x51\xaf\x1f\xb4\xc6\xb7\x9e\xed\xe4\x54\xcf\x74\xd8\xbb\xec\xab\xbd\xb6\x58" ++
    "\xcb\x13\x5b\xd7\x04\x93\xff\x2e\x70\x0f\xde\x81\xf7\xe0\x03\xf8\x08\x3e\x81\xcf\xe0" ++
    "\x0b\xbd\x30\x4c\x63\x51\x59\x74\x16\xa5\x45\x6b\x51\x5b\xf4\x16\xc5\xf5\xcd\x5f";

fn roundTrip(plain: []const u8) !void {
    const packed_bytes = try image.pack(t.allocator, plain);
    defer t.allocator.free(packed_bytes);
    try t.expect(image.isPacked(packed_bytes) and !image.isPacked(plain));
    const back = try image.unpack(t.allocator, packed_bytes);
    defer t.allocator.free(back);
    try t.expectEqualSlices(u8, plain, back);
}

test "boot diet: nothing, one byte, noise, copies from nearly a window back and one long run come back exactly" {
    var plain: [100_003]u8 = undefined;
    var prng: std.Random.DefaultPrng = .init(11);
    prng.random().bytes(&plain);
    try roundTrip("");
    try roundTrip(plain[0..1]);
    try roundTrip(&plain);
    for (plain[30_000..], 0..) |*x, i| x.* = plain[i];
    try roundTrip(&plain);
    @memset(&plain, 0);
    try roundTrip(&plain);
}

test "boot diet: zlib's stream unpacks, and every flipped bit, cut or extra byte is refused" {
    const a = t.allocator;
    var text: std.Io.Writer.Allocating = .init(a);
    defer text.deinit();
    for (0..20) |i| try text.writer.print("kernel void tf_row_{d}();\n", .{i});
    const back = try image.unpack(a, signatures);
    defer a.free(back);
    try t.expectEqualStrings(text.written(), back);

    var bad: [signatures.len + 1]u8 = (signatures ++ "\x00").*;
    try t.expectError(error.DamagedImage, image.unpack(a, &bad));
    for (0..signatures.len) |n| try t.expectError(error.DamagedImage, image.unpack(a, bad[0..n]));
    // the stream ends one bit before its last byte does, so that bit alone carries nothing
    for (0..signatures.len * 8 - 1) |bit| {
        const flip = @as(u8, 1) << @intCast(bit % 8);
        bad[bit / 8] ^= flip;
        try t.expectError(error.DamagedImage, image.unpack(a, bad[0..signatures.len]));
        bad[bit / 8] ^= flip;
    }
}

test "boot diet: a length its stream cannot reach is refused before allocating, and no memory is not damage" {
    var long: [signatures.len]u8 = signatures.*;
    long[image.header_len - 9] = 0x7f;
    try t.expectError(error.DamagedImage, image.unpack(t.failing_allocator, &long));
    try t.expectError(error.OutOfMemory, image.unpack(t.failing_allocator, signatures));
}

test "boot diet: the build's packed kernel is smaller than its source and unpacks to it" {
    try t.expect(image.isPacked(built.image));
    try t.expect(built.image.len < built.plain.len);
    const back = try image.unpack(t.allocator, built.image);
    defer t.allocator.free(back);
    try t.expectEqualSlices(u8, built.plain, back);
}
