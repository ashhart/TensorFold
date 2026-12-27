const std = @import("std");
const builtin = @import("builtin");
const standard = std.base64.standard;

const pairs = blk: {
    @setEvalBranchQuota(30_000);
    var out: [4096]u16 = undefined;
    for (&out, 0..) |*pair, i| {
        pair.* = @as(u16, standard.alphabet_chars[i >> 6]) | (@as(u16, standard.alphabet_chars[i & 63]) << 8);
    }
    break :blk out;
};

pub fn encode(a: std.mem.Allocator, values: []const f32) (std.mem.Allocator.Error || error{Overflow})![]const u8 {
    const size = try std.math.mul(usize, values.len, @sizeOf(f32));
    const out = try a.alloc(u8, standard.Encoder.calcSize(size));
    errdefer a.free(out);
    if (comptime builtin.target.cpu.arch.endian() == .big) {
        const le = try a.alloc(u8, size);
        defer a.free(le);
        for (values, 0..) |v, i| std.mem.writeInt(u32, le[i * 4 ..][0..4], @bitCast(v), .little);
        return standard.Encoder.encode(out, le);
    }
    const bytes = std.mem.sliceAsBytes(values);
    var src: usize = 0;
    var dst: usize = 0;
    while (bytes.len - src >= 3) : ({
        src += 3;
        dst += 4;
    }) {
        const bits = std.mem.readInt(u24, bytes[src..][0..3], .big);
        std.mem.writeInt(u16, out[dst..][0..2], pairs[bits >> 12], .little);
        std.mem.writeInt(u16, out[dst + 2 ..][0..2], pairs[bits & 4095], .little);
    }
    _ = standard.Encoder.encode(out[dst..], bytes[src..]);
    return out;
}

test "embeddings protocol: base64 matches the standard little-endian wire bytes and padding" {
    const a = std.testing.allocator;
    var input: [257]f32 = undefined;
    var raw: [input.len * 4]u8 = undefined;
    var reference: [standard.Encoder.calcSize(raw.len)]u8 = undefined;
    var rng = std.Random.DefaultPrng.init(0xb453);
    for (&input, 0..) |*value, i| {
        const bits = rng.random().int(u32);
        value.* = @bitCast(bits);
        std.mem.writeInt(u32, raw[i * 4 ..][0..4], bits, .little);
    }
    for (0..input.len + 1) |n| {
        const got = try encode(a, input[0..n]);
        defer a.free(got);
        try std.testing.expectEqualStrings(standard.Encoder.encode(&reference, raw[0 .. n * 4]), got);
    }
}
