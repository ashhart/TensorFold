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

/// Independent scalar reference implementing the tfdelta v1 wire specification byte for byte.
const Oracle = struct {
    planes: [codec.block_bytes]u8,
    byte_body: [codec.block_bytes]u8,
    bit_body: [codec.block_bytes]u8,

    fn transpose(word: u64) u64 {
        var v = word;
        var m = (v ^ (v >> 7)) & 0x00AA00AA00AA00AA;
        v ^= m ^ (m << 7);
        m = (v ^ (v >> 14)) & 0x0000CCCC0000CCCC;
        v ^= m ^ (m << 14);
        m = (v ^ (v >> 28)) & 0x00000000F0F0F0F0;
        return v ^ m ^ (m << 28);
    }

    fn countBytes(value: usize) usize {
        return if (value < 1 << 7) 1 else if (value < 1 << 14) 2 else 3;
    }

    fn putCount(out: []u8, value: usize) usize {
        const n = countBytes(value);
        for (out[0..n], 0..) |*byte, k| {
            const digit: u8 = @truncate((value >> @intCast(7 * k)) & 0x7f);
            byte.* = if (k + 1 < n) digit | 0x80 else digit;
        }
        return n;
    }

    fn zeroRun(bytes: []const u8) usize {
        var n: usize = 0;
        while (n < bytes.len and bytes[n] == 0) n += 1;
        return n;
    }

    fn pack(planes: []const u8, out: []u8, limit: usize) ?[]const u8 {
        var used: usize = 0;
        var i: usize = 0;
        while (i < planes.len) {
            const zeros = zeroRun(planes[i..]);
            const start = i + zeros;
            i = start;
            while (i < planes.len) {
                if (planes[i] != 0) {
                    i += 1;
                    continue;
                }
                const run = zeroRun(planes[i..]);
                if (run >= codec.min_run) break;
                i += run;
            }
            const literals = planes[start..i];
            if (countBytes(zeros) + countBytes(literals.len) + literals.len >= limit - used) return null;
            used += putCount(out[used..], zeros);
            used += putCount(out[used..], literals.len);
            @memcpy(out[used..][0..literals.len], literals);
            used += literals.len;
        }
        return out[0..used];
    }

    fn encode(self: *Oracle, x: []const u8, stride: u8) codec.Block {
        if (std.mem.allEqual(u8, x, 0)) return .{ .mode = .zero, .body = &.{} };
        var best: codec.Block = .{ .mode = .raw, .body = x };
        const planes = self.planes[0..x.len];
        const nb = x.len / stride;
        for (0..stride) |b| {
            for (planes[b * nb ..][0..nb], 0..) |*p, i| p.* = x[i * stride + b];
        }
        if (pack(planes, &self.byte_body, best.body.len)) |body| best = .{ .mode = .bytes, .body = body };
        if (x.len % (8 * @as(usize, stride)) == 0) {
            const ng = x.len / (8 * @as(usize, stride));
            for (0..ng) |g| {
                for (0..stride) |b| {
                    var word: u64 = 0;
                    for (0..8) |i| word |= @as(u64, x[(8 * g + i) * stride + b]) << @intCast(8 * i);
                    word = transpose(word);
                    for (0..8) |k| planes[(8 * b + k) * ng + g] = @truncate(word >> @intCast(8 * k));
                }
            }
            if (pack(planes, &self.bit_body, best.body.len)) |body| best = .{ .mode = .bits, .body = body };
        }
        return best;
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

test "SIMD encode and decode match the scalar oracle across tile and tail boundaries" {
    const coder = try Coder.init();
    defer coder.deinit();
    const oracle = try t.allocator.create(Oracle);
    defer t.allocator.destroy(oracle);
    var prng = std.Random.DefaultPrng.init(0x5446_0017);
    const random = prng.random();
    const lengths = [_]usize{ 0, 1, 2, 7, 8, 24, 31, 32, 33, 64, 504, 512, 520, 544, 552, 1032, 1056 };
    const buf = try t.allocator.alloc(u8, 8 * 1056);
    defer t.allocator.free(buf);
    const out = try t.allocator.alloc(u8, 8 * 1056);
    defer t.allocator.free(out);
    for ([_]u8{ 1, 2, 4, 8 }) |stride| {
        for (lengths) |elements| {
            for ([_]u8{ 0, 5, 48, 160, 250 }) |density| {
                const x = buf[0 .. elements * stride];
                for (x, 0..) |*byte, idx| {
                    const lane = idx % stride;
                    const mask: u8 = if (lane == 0) 0x07 else if (lane == 1) 0x03 else 0xff;
                    byte.* = if (random.int(u8) < density) random.int(u8) & mask else 0;
                }
                const want = oracle.encode(x, stride);
                const got = coder.encoder.encode(x, stride);
                try t.expectEqual(want.mode, got.mode);
                try t.expectEqualSlices(u8, &want.frame(), &got.frame());
                try t.expectEqualSlices(u8, want.body, got.body);
                @memset(out[0..x.len], 0xa5);
                try coder.decoder.decode(got.mode, got.body, stride, out[0..x.len]);
                try t.expectEqualSlices(u8, x, out[0..x.len]);
            }
        }
    }
}

test "SIMD zero-run scanner matches scalar across 32-byte boundaries and limit edges" {
    const coder = try Coder.init();
    defer coder.deinit();
    const oracle = try t.allocator.create(Oracle);
    defer t.allocator.destroy(oracle);
    var x: [96]u8 = undefined;
    for (0..68) |pos| {
        for ([_]usize{ 1, 2, 3, 4, 5, 7, 32, 33 }) |run_len| {
            if (pos + run_len > x.len) continue;
            for (&x, 0..) |*b, i| b.* = @intCast((i % 251) + 1);
            @memset(x[pos..][0..run_len], 0);
            const want = oracle.encode(&x, 1);
            const got = coder.encoder.encode(&x, 1);
            try t.expectEqual(want.mode, got.mode);
            try t.expectEqualSlices(u8, want.body, got.body);
            var out: [96]u8 = @splat(0x5a);
            try coder.decoder.decode(got.mode, got.body, 1, &out);
            try t.expectEqualSlices(u8, &x, &out);
        }
    }
    // Exact budget edge: a 4-zero run at the final fitting literal offset must still beat raw.
    var edge: [40]u8 = undefined;
    for (&edge, 0..) |*b, i| b.* = @intCast((i % 200) + 1);
    @memset(edge[35..39], 0);
    const want_edge = oracle.encode(&edge, 1);
    const got_edge = coder.encoder.encode(&edge, 1);
    try t.expectEqual(want_edge.mode, got_edge.mode);
    try t.expectEqualSlices(u8, want_edge.body, got_edge.body);
}

test "full 1 MiB blocks match scalar oracle across all strides and modes" {
    const coder = try Coder.init();
    defer coder.deinit();
    const oracle = try t.allocator.create(Oracle);
    defer t.allocator.destroy(oracle);
    const x = try t.allocator.alloc(u8, codec.block_bytes);
    defer t.allocator.free(x);
    const out = try t.allocator.alloc(u8, codec.block_bytes);
    defer t.allocator.free(out);
    var prng = std.Random.DefaultPrng.init(0x9e37_79b9);
    const random = prng.random();
    const cases = [_]struct { stride: u8, kind: u8 }{
        .{ .stride = 1, .kind = 0 },
        .{ .stride = 2, .kind = 1 },
        .{ .stride = 2, .kind = 2 },
        .{ .stride = 4, .kind = 0 },
        .{ .stride = 8, .kind = 1 },
        .{ .stride = 4, .kind = 3 },
    };
    var seen: [4]usize = @splat(0);
    for (cases) |cs| {
        @memset(x, 0);
        switch (cs.kind) {
            0 => for (x) |*b| {
                if (random.int(u8) < 16) b.* = random.int(u8);
            },
            1 => {
                var i: usize = 0;
                while (i + cs.stride <= x.len) : (i += cs.stride) {
                    if (random.int(u8) < 120) x[i] = random.int(u8) & 0x03;
                }
            },
            2 => for (x) |*b| {
                b.* = random.int(u8);
            },
            else => {},
        }
        const want = oracle.encode(x, cs.stride);
        const got = coder.encoder.encode(x, cs.stride);
        try t.expectEqual(want.mode, got.mode);
        try t.expectEqualSlices(u8, want.body, got.body);
        seen[@backingInt(got.mode)] += 1;
        @memset(out, 0xaa);
        try coder.decoder.decode(got.mode, got.body, cs.stride, out);
        try t.expectEqualSlices(u8, x, out);
    }
    for (seen) |count| try t.expect(count > 0);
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
        &.{ 0x80, 0x80, 0, 0 }, // overlong 3-byte count ending in zero
    };
    for (bodies) |body| try t.expectError(error.CorruptPack, coder.decoder.decode(.bytes, body, 2, &out));
    // Three elements cannot fill a bit plane's byte.
    try t.expectError(error.CorruptPack, coder.decoder.decode(.bits, &.{ 6, 0 }, 2, out[0..6]));
    // Consecutive zero-only pairs decode cleanly when total equals block size.
    var z_out: [64]u8 = @splat(0x77);
    try coder.decoder.decode(.bytes, &.{ 10, 0, 54, 0 }, 1, &z_out);
    try t.expect(std.mem.allEqual(u8, &z_out, 0));
}

test "mix matches scalar XOR across SIMD and tail lengths and preserves untouched tail" {
    var x: [97]u8 = undefined;
    var ref: [97]u8 = undefined;
    var base: [97]u8 = undefined;
    for (0..97) |len| {
        for (0..97) |i| {
            x[i] = @truncate(i *% 37 +% 11);
            ref[i] = x[i];
            base[i] = @truncate(i *% 73 +% 5);
        }
        codec.mix(&x, base[0..len]);
        for (ref[0..len], base[0..len]) |*dst, b| dst.* ^= b;
        try t.expectEqualSlices(u8, &ref, &x);
    }
}
