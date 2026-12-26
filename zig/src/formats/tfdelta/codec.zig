//! Block coder for patches: bytes split into byte or bit planes, with runs of zeros counted instead of stored.
const std = @import("std");

pub const Error = error{CorruptPack};

pub const block_bytes = 1 << 20;
pub const frame_bytes = 4;
/// Shorter runs stay literal: a run this long always pays for the two counts it adds.
pub const min_run = 4;

pub const Mode = enum(u8) {
    zero = 0,
    raw = 1,
    bytes = 2,
    bits = 3,
};

/// One coded block. `raw` borrows the encoder's input and the plane modes its work area, until its next block.
pub const Block = struct {
    mode: Mode,
    body: []const u8,

    /// The little-endian word stored before the body: its length above the four mode bits.
    pub fn frame(self: Block) [frame_bytes]u8 {
        var word: [frame_bytes]u8 = undefined;
        std.mem.writeInt(u32, &word, (@as(u32, @intCast(self.body.len)) << 4) | @backingInt(self.mode), .little);
        return word;
    }
};

pub const Frame = struct {
    mode: Mode,
    len: usize,

    /// `room` is the block's decoded length, which no body exceeds.
    pub fn read(word: [frame_bytes]u8, room: usize) Error!Frame {
        const value = std.mem.readInt(u32, &word, .little);
        const mode = std.enums.fromInt(Mode, @as(u8, @truncate(value & 15))) orelse return error.CorruptPack;
        const len: usize = value >> 4;
        const sized = switch (mode) {
            .zero => len == 0,
            .raw => len == room,
            .bytes, .bits => len > 0 and len < room,
        };
        if (!sized) return error.CorruptPack;
        return .{ .mode = mode, .len = len };
    }
};

/// Strides are element widths. A part's length is always a whole number of them.
pub fn validStride(stride: u8, len: u64) bool {
    return switch (stride) {
        1, 2, 4, 8 => len % stride == 0,
        else => false,
    };
}

/// XORs `base` over the front of `x`: a base shorter than the target reads as zeros past its end.
pub fn mix(x: []u8, base: []const u8) void {
    for (x[0..base.len], base) |*out, b| out.* ^= b;
}

/// Work areas of one encoder: too large for the stack, so callers allocate it.
pub const Encoder = struct {
    planes: [block_bytes]u8,
    byte_body: [block_bytes]u8,
    bit_body: [block_bytes]u8,

    /// The shortest coding of `x`, at most one block of whole `stride` elements; ties keep the simpler mode.
    pub fn encode(self: *Encoder, x: []const u8, stride: u8) Block {
        if (std.mem.allEqual(u8, x, 0)) return .{ .mode = .zero, .body = &.{} };
        var best: Block = .{ .mode = .raw, .body = x };
        const planes = self.planes[0..x.len];
        splitBytes(x, stride, planes);
        if (pack(planes, &self.byte_body, best.body.len)) |body| best = .{ .mode = .bytes, .body = body };
        if (wholeGroups(x.len, stride)) {
            splitBits(x, stride, planes);
            if (pack(planes, &self.bit_body, best.body.len)) |body| best = .{ .mode = .bits, .body = body };
        }
        return best;
    }
};

pub const Decoder = struct {
    planes: [block_bytes]u8,

    /// Rebuilds exactly `out.len` bytes from a body whose frame `Frame.read` accepted for that length.
    pub fn decode(self: *Decoder, mode: Mode, body: []const u8, stride: u8, out: []u8) Error!void {
        const planes = self.planes[0..out.len];
        switch (mode) {
            .zero => @memset(out, 0),
            .raw => @memcpy(out, body),
            .bytes => {
                try unpack(body, planes);
                joinBytes(planes, stride, out);
            },
            .bits => {
                if (!wholeGroups(out.len, stride)) return error.CorruptPack;
                try unpack(body, planes);
                joinBits(planes, stride, out);
            },
        }
    }
};

/// Bit planes gather eight elements into each plane byte, so they need whole groups of eight.
fn wholeGroups(len: usize, stride: usize) bool {
    return len % (8 * stride) == 0;
}

fn splitBytes(x: []const u8, stride: usize, planes: []u8) void {
    const n = x.len / stride;
    for (0..stride) |b| {
        for (planes[b * n ..][0..n], 0..) |*p, i| p.* = x[i * stride + b];
    }
}

fn joinBytes(planes: []const u8, stride: usize, x: []u8) void {
    const n = x.len / stride;
    for (0..stride) |b| {
        for (planes[b * n ..][0..n], 0..) |p, i| x[i * stride + b] = p;
    }
}

fn splitBits(x: []const u8, stride: usize, planes: []u8) void {
    const n = x.len / (8 * stride);
    for (0..n) |g| {
        for (0..stride) |b| {
            var word: u64 = 0;
            for (0..8) |i| word |= @as(u64, x[(8 * g + i) * stride + b]) << @intCast(8 * i);
            word = transpose(word);
            for (0..8) |k| planes[(8 * b + k) * n + g] = @truncate(word >> @intCast(8 * k));
        }
    }
}

fn joinBits(planes: []const u8, stride: usize, x: []u8) void {
    const n = x.len / (8 * stride);
    for (0..n) |g| {
        for (0..stride) |b| {
            var word: u64 = 0;
            for (0..8) |k| word |= @as(u64, planes[(8 * b + k) * n + g]) << @intCast(8 * k);
            word = transpose(word);
            for (0..8) |i| x[(8 * g + i) * stride + b] = @truncate(word >> @intCast(8 * i));
        }
    }
}

/// Swaps bit k of byte i with bit i of byte k, so it undoes itself.
fn transpose(word: u64) u64 {
    var v = word;
    var t = (v ^ (v >> 7)) & 0x00AA00AA00AA00AA;
    v ^= t ^ (t << 7);
    t = (v ^ (v >> 14)) & 0x0000CCCC0000CCCC;
    v ^= t ^ (t << 14);
    t = (v ^ (v >> 28)) & 0x00000000F0F0F0F0;
    return v ^ t ^ (t << 28);
}

/// Pairs of counts, zeros then literals, with the literals after each; null unless the body is under `limit`.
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
            if (run >= min_run) break;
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

fn unpack(body: []const u8, planes: []u8) Error!void {
    var at: usize = 0;
    var filled: usize = 0;
    while (filled < planes.len) {
        const zeros = try takeCount(body, &at);
        if (zeros > planes.len - filled) return error.CorruptPack;
        @memset(planes[filled..][0..zeros], 0);
        filled += zeros;
        const literals = try takeCount(body, &at);
        if (literals > planes.len - filled or literals > body.len - at) return error.CorruptPack;
        if (zeros + literals == 0) return error.CorruptPack;
        @memcpy(planes[filled..][0..literals], body[at..][0..literals]);
        filled += literals;
        at += literals;
    }
    if (at != body.len) return error.CorruptPack;
}

fn zeroRun(bytes: []const u8) usize {
    var n: usize = 0;
    while (bytes.len - n >= 8 and std.mem.readInt(u64, bytes[n..][0..8], .little) == 0) n += 8;
    while (n < bytes.len and bytes[n] == 0) n += 1;
    return n;
}

/// Counts are little-endian base-128 numbers in as few bytes as hold them: a block's never need more than three.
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

fn takeCount(body: []const u8, at: *usize) Error!usize {
    var value: usize = 0;
    for (0..3) |k| {
        if (at.* == body.len) return error.CorruptPack;
        const byte = body[at.*];
        at.* += 1;
        value |= @as(usize, byte & 0x7f) << @intCast(7 * k);
        if (byte < 0x80) return if (byte == 0 and k > 0) error.CorruptPack else value;
    }
    return error.CorruptPack;
}
