//! Block coder for patches: bytes split into byte or bit planes, with runs of zeros counted instead of stored.
const std = @import("std");
const builtin = @import("builtin");

pub const Error = error{CorruptPack};

pub const block_bytes = 1 << 20;
pub const frame_bytes = 4;
/// Shorter runs stay literal: a run this long always pays for the two counts it adds.
pub const min_run = 4;

const native_little = builtin.cpu.arch.endian() == .little;
const Vec32 = @Vector(32, u8);
const zero32: Vec32 = @splat(0);
const tile_groups: usize = 64;
const tile_subs: usize = tile_groups / 4;

fn pairMask(comptime parity: i32) [32]i32 {
    var idx: [32]i32 = undefined;
    for (0..16) |i| {
        const lane: i32 = @intCast(2 * i);
        idx[i] = lane + parity;
        idx[16 + i] = ~(lane + parity);
    }
    return idx;
}

fn zipMask(comptime base: i32) [32]i32 {
    var idx: [32]i32 = undefined;
    for (0..16) |i| {
        const lane: i32 = base + @as(i32, @intCast(i));
        idx[2 * i] = lane;
        idx[2 * i + 1] = ~lane;
    }
    return idx;
}

const even32 = pairMask(0);
const odd32 = pairMask(1);
const zip_lo32 = zipMask(0);
const zip_hi32 = zipMask(16);

const bcast4_to_32 = blk: {
    var idx: [32]i32 = undefined;
    for (0..32) |i| idx[i] = @intCast(i >> 3);
    break :blk idx;
};

const bit_masks32: Vec32 = .{
    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
};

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
    const dst = x[0..base.len];
    var i: usize = 0;
    while (i + 32 <= base.len) : (i += 32) {
        const a: Vec32 = dst[i..][0..32].*;
        const b: Vec32 = base[i..][0..32].*;
        dst[i..][0..32].* = a ^ b;
    }
    while (i < base.len) : (i += 1) dst[i] ^= base[i];
}

/// Work areas of one encoder: too large for the stack, so callers allocate it.
pub const Encoder = struct {
    planes: [block_bytes]u8,
    byte_body: [block_bytes]u8,
    bit_body: [block_bytes]u8,

    /// The shortest coding of `x`, at most one block of whole `stride` elements; ties keep the simpler mode.
    pub fn encode(self: *Encoder, x: []const u8, stride: u8) Block {
        if (zeroRun(x) == x.len) return .{ .mode = .zero, .body = &.{} };
        var best: Block = .{ .mode = .raw, .body = x };
        const planes = self.planes[0..x.len];
        if (stride == 1) {
            if (pack(x, &self.byte_body, best.body.len)) |body| best = .{ .mode = .bytes, .body = body };
        } else {
            splitBytes(x, stride, planes);
            if (pack(planes, &self.byte_body, best.body.len)) |body| best = .{ .mode = .bytes, .body = body };
        }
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
                if (stride == 1) return unpack(body, out);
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

inline fn deinterleave32(comptime stride: usize, src: *const [32 * stride]u8) [stride]Vec32 {
    if (stride == 1) return .{src.*};
    const half = stride / 2;
    const a = deinterleave32(half, src[0 .. 16 * stride]);
    const b = deinterleave32(half, src[16 * stride .. 32 * stride]);
    var out: [stride]Vec32 = undefined;
    inline for (0..half) |k| {
        out[k] = @shuffle(u8, a[k], b[k], even32);
        out[k + half] = @shuffle(u8, a[k], b[k], odd32);
    }
    return out;
}

inline fn interleave32(comptime stride: usize, l: [stride]Vec32, dst: *[32 * stride]u8) void {
    if (stride == 1) {
        dst.* = l[0];
        return;
    }
    const half = stride / 2;
    var lo: [half]Vec32 = undefined;
    var hi: [half]Vec32 = undefined;
    inline for (0..half) |k| {
        lo[k] = @shuffle(u8, l[k], l[k + half], zip_lo32);
        hi[k] = @shuffle(u8, l[k], l[k + half], zip_hi32);
    }
    interleave32(half, lo, dst[0 .. 16 * stride]);
    interleave32(half, hi, dst[16 * stride .. 32 * stride]);
}

fn splitBytesFixed(comptime stride: usize, x: []const u8, planes: []u8) void {
    const n = x.len / stride;
    var i: usize = 0;
    while (i + 32 <= n) : (i += 32) {
        const lanes = deinterleave32(stride, x[i * stride ..][0 .. 32 * stride]);
        inline for (0..stride) |b| planes[b * n + i ..][0..32].* = lanes[b];
    }
    while (i < n) : (i += 1) {
        inline for (0..stride) |b| planes[b * n + i] = x[i * stride + b];
    }
}

fn splitBytes(x: []const u8, stride: usize, planes: []u8) void {
    switch (stride) {
        1 => @memcpy(planes, x),
        2 => splitBytesFixed(2, x, planes),
        4 => splitBytesFixed(4, x, planes),
        8 => splitBytesFixed(8, x, planes),
        else => {
            const n = x.len / stride;
            for (0..stride) |b| {
                for (planes[b * n ..][0..n], 0..) |*p, i| p.* = x[i * stride + b];
            }
        },
    }
}

fn joinBytesFixed(comptime stride: usize, planes: []const u8, x: []u8) void {
    const n = x.len / stride;
    var i: usize = 0;
    while (i + 32 <= n) : (i += 32) {
        var lanes: [stride]Vec32 = undefined;
        inline for (0..stride) |b| lanes[b] = planes[b * n + i ..][0..32].*;
        interleave32(stride, lanes, x[i * stride ..][0 .. 32 * stride]);
    }
    while (i < n) : (i += 1) {
        inline for (0..stride) |b| x[i * stride + b] = planes[b * n + i];
    }
}

fn joinBytes(planes: []const u8, stride: usize, x: []u8) void {
    switch (stride) {
        1 => @memcpy(x, planes),
        2 => joinBytesFixed(2, planes, x),
        4 => joinBytesFixed(4, planes, x),
        8 => joinBytesFixed(8, planes, x),
        else => {
            const n = x.len / stride;
            for (0..stride) |b| {
                for (planes[b * n ..][0..n], 0..) |p, i| x[i * stride + b] = p;
            }
        },
    }
}

inline fn packBitPlanes32(v_in: Vec32) [8]u32 {
    var out: [8]u32 = undefined;
    var v = v_in;
    const zero_i8: @Vector(32, i8) = @splat(0);
    inline for (0..8) |step| {
        out[7 - step] = @bitCast(@as(@Vector(32, i8), @bitCast(v)) < zero_i8);
        v = v +% v;
    }
    return out;
}

inline fn unpackBitPlanes32(chunks: [8][4]u8) Vec32 {
    const all_ones: Vec32 = @splat(0xff);
    var acc: Vec32 = zero32;
    inline for (0..8) |step| {
        const chunk: @Vector(4, u8) = chunks[7 - step];
        const bcast = @shuffle(u8, chunk, @as(@Vector(4, u8), undefined), bcast4_to_32);
        const mask = @select(u8, (bcast & bit_masks32) == bit_masks32, all_ones, zero32);
        acc = (acc +% acc) -% mask;
    }
    return acc;
}

fn splitBitsScalar(x: []const u8, stride: usize, planes: []u8, g0: usize) void {
    const n = x.len / (8 * stride);
    for (g0..n) |g| {
        for (0..stride) |b| {
            var word: u64 = 0;
            for (0..8) |i| word |= @as(u64, x[(8 * g + i) * stride + b]) << @intCast(8 * i);
            word = transpose(word);
            for (0..8) |k| planes[(8 * b + k) * n + g] = @truncate(word >> @intCast(8 * k));
        }
    }
}

fn splitBitsFixed(comptime stride: usize, x: []const u8, planes: []u8) void {
    const n = x.len / (8 * stride);
    var g0: usize = 0;
    if (comptime native_little) {
        var tile: [stride][8][tile_groups]u8 = undefined;
        while (g0 + tile_groups <= n) : (g0 += tile_groups) {
            for (0..tile_subs) |sub| {
                const lanes = deinterleave32(stride, x[(g0 + sub * 4) * (8 * stride) ..][0 .. 32 * stride]);
                inline for (0..stride) |b| {
                    const masks = packBitPlanes32(lanes[b]);
                    inline for (0..8) |k| std.mem.writeInt(u32, tile[b][k][sub * 4 ..][0..4], masks[k], .little);
                }
            }
            inline for (0..stride) |b| {
                inline for (0..8) |k| @memcpy(planes[(8 * b + k) * n + g0 ..][0..tile_groups], &tile[b][k]);
            }
        }
        while (g0 + 4 <= n) : (g0 += 4) {
            const lanes = deinterleave32(stride, x[g0 * (8 * stride) ..][0 .. 32 * stride]);
            inline for (0..stride) |b| {
                const masks = packBitPlanes32(lanes[b]);
                inline for (0..8) |k| std.mem.writeInt(u32, planes[(8 * b + k) * n + g0 ..][0..4], masks[k], .little);
            }
        }
    }
    splitBitsScalar(x, stride, planes, g0);
}

fn splitBits(x: []const u8, stride: usize, planes: []u8) void {
    switch (stride) {
        1 => splitBitsFixed(1, x, planes),
        2 => splitBitsFixed(2, x, planes),
        4 => splitBitsFixed(4, x, planes),
        8 => splitBitsFixed(8, x, planes),
        else => splitBitsScalar(x, stride, planes, 0),
    }
}

fn joinBitsScalar(planes: []const u8, stride: usize, x: []u8, g0: usize) void {
    const n = x.len / (8 * stride);
    for (g0..n) |g| {
        for (0..stride) |b| {
            var word: u64 = 0;
            for (0..8) |k| word |= @as(u64, planes[(8 * b + k) * n + g]) << @intCast(8 * k);
            word = transpose(word);
            for (0..8) |i| x[(8 * g + i) * stride + b] = @truncate(word >> @intCast(8 * i));
        }
    }
}

fn joinBitsFixed(comptime stride: usize, planes: []const u8, x: []u8) void {
    const n = x.len / (8 * stride);
    var g0: usize = 0;
    var tile: [stride][8][tile_groups]u8 = undefined;
    while (g0 + tile_groups <= n) : (g0 += tile_groups) {
        inline for (0..stride) |b| {
            inline for (0..8) |k| @memcpy(&tile[b][k], planes[(8 * b + k) * n + g0 ..][0..tile_groups]);
        }
        for (0..tile_subs) |sub| {
            var lanes: [stride]Vec32 = undefined;
            inline for (0..stride) |b| {
                var chunks: [8][4]u8 = undefined;
                inline for (0..8) |k| chunks[k] = tile[b][k][sub * 4 ..][0..4].*;
                lanes[b] = unpackBitPlanes32(chunks);
            }
            interleave32(stride, lanes, x[(g0 + sub * 4) * (8 * stride) ..][0 .. 32 * stride]);
        }
    }
    while (g0 + 4 <= n) : (g0 += 4) {
        var lanes: [stride]Vec32 = undefined;
        inline for (0..stride) |b| {
            var chunks: [8][4]u8 = undefined;
            inline for (0..8) |k| chunks[k] = planes[(8 * b + k) * n + g0 ..][0..4].*;
            lanes[b] = unpackBitPlanes32(chunks);
        }
        interleave32(stride, lanes, x[g0 * (8 * stride) ..][0 .. 32 * stride]);
    }
    joinBitsScalar(planes, stride, x, g0);
}

fn joinBits(planes: []const u8, stride: usize, x: []u8) void {
    switch (stride) {
        1 => joinBitsFixed(1, planes, x),
        2 => joinBitsFixed(2, planes, x),
        4 => joinBitsFixed(4, planes, x),
        8 => joinBitsFixed(8, planes, x),
        else => joinBitsScalar(planes, stride, x, 0),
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

/// Scans literals from `start` until a run of `min_run` zeros or `planes.len`; null if length reaches `max_lits`.
fn scanLiterals(planes: []const u8, start: usize, max_lits: usize) ?usize {
    var i = start;
    const limit_pos = @min(planes.len, start + max_lits);
    while (i < limit_pos) {
        if (comptime native_little) {
            if (i + 32 <= planes.len) {
                const v: Vec32 = planes[i..][0..32].*;
                const zmask: u32 = @bitCast(v == zero32);
                if (zmask == 0) {
                    i += 32;
                    continue;
                }
                const z4 = zmask & (zmask >> 1) & (zmask >> 2) & (zmask >> 3);
                if (z4 != 0) {
                    const hit = i + @ctz(z4);
                    return if (hit - start < max_lits) hit else null;
                }
                if ((zmask & 0x8000_0000) == 0) {
                    i += 32;
                    continue;
                }
                const cand = i + 32 - @clz(~zmask);
                const run = zeroRun(planes[cand..]);
                if (run >= min_run) return if (cand - start < max_lits) cand else null;
                i = cand + run;
                continue;
            }
        }
        if (planes[i] != 0) {
            i += 1;
            continue;
        }
        const run = zeroRun(planes[i..]);
        if (run >= min_run) return i;
        i += run;
    }
    return if (i - start < max_lits) i else null;
}

/// Pairs of counts, zeros then literals, with the literals after each; null unless the body is under `limit`.
fn pack(planes: []const u8, out: []u8, limit: usize) ?[]const u8 {
    var used: usize = 0;
    var i: usize = 0;
    while (i < planes.len) {
        const zeros = zeroRun(planes[i..]);
        const start = i + zeros;
        const zero_hdr = countBytes(zeros);
        if (zero_hdr + 1 >= limit - used) return null;
        const max_lits = limit - used - zero_hdr - 1;
        const end = scanLiterals(planes, start, max_lits) orelse return null;
        const n = end - start;
        if (zero_hdr + countBytes(n) + n >= limit - used) return null;
        used += putCount(out[used..], zeros);
        used += putCount(out[used..], n);
        if (n <= 32 and used + 32 <= out.len and start + 32 <= planes.len) {
            out[used..][0..32].* = planes[start..][0..32].*;
        } else if (n > 0) {
            @memcpy(out[used..][0..n], planes[start..][0..n]);
        }
        used += n;
        i = end;
    }
    return out[0..used];
}

fn unpack(body: []const u8, planes: []u8) Error!void {
    var at: usize = 0;
    var filled: usize = 0;
    while (filled < planes.len) {
        const zeros = try takeCount(body, &at);
        if (zeros > planes.len - filled) return error.CorruptPack;
        if (zeros > 0) {
            if (zeros <= 32 and filled + 32 <= planes.len) {
                planes[filled..][0..32].* = zero32;
            } else {
                @memset(planes[filled..][0..zeros], 0);
            }
            filled += zeros;
        }
        const literals = try takeCount(body, &at);
        if (literals > planes.len - filled or literals > body.len - at) return error.CorruptPack;
        if (zeros + literals == 0) return error.CorruptPack;
        if (literals > 0) {
            if (literals <= 32 and filled + 32 <= planes.len and at + 32 <= body.len) {
                planes[filled..][0..32].* = body[at..][0..32].*;
            } else {
                @memcpy(planes[filled..][0..literals], body[at..][0..literals]);
            }
            filled += literals;
            at += literals;
        }
    }
    if (at != body.len) return error.CorruptPack;
}

fn zeroRun(bytes: []const u8) usize {
    var n: usize = 0;
    if (comptime native_little) {
        while (n + 32 <= bytes.len) {
            const v: Vec32 = bytes[n..][0..32].*;
            const nz_mask: u32 = @bitCast(v != zero32);
            if (nz_mask != 0) return n + @ctz(nz_mask);
            n += 32;
        }
        while (n + 8 <= bytes.len) {
            const w = std.mem.readInt(u64, bytes[n..][0..8], .little);
            if (w != 0) return n + (@ctz(w) >> 3);
            n += 8;
        }
    } else {
        while (n + 8 <= bytes.len and std.mem.readInt(u64, bytes[n..][0..8], .little) == 0) n += 8;
    }
    while (n < bytes.len and bytes[n] == 0) n += 1;
    return n;
}

/// Counts are little-endian base-128 numbers in as few bytes as hold them: a block's never need more than three.
inline fn countBytes(value: usize) usize {
    return if (value < 1 << 7) 1 else if (value < 1 << 14) 2 else 3;
}

inline fn putCount(out: []u8, value: usize) usize {
    if (value < 1 << 7) {
        out[0] = @truncate(value);
        return 1;
    }
    if (value < 1 << 14) {
        out[0] = @as(u8, @truncate(value & 0x7f)) | 0x80;
        out[1] = @truncate(value >> 7);
        return 2;
    }
    out[0] = @as(u8, @truncate(value & 0x7f)) | 0x80;
    out[1] = @as(u8, @truncate((value >> 7) & 0x7f)) | 0x80;
    out[2] = @truncate(value >> 14);
    return 3;
}

inline fn takeCount(body: []const u8, at: *usize) Error!usize {
    const p = at.*;
    if (p >= body.len) return error.CorruptPack;
    const b0 = body[p];
    if (b0 < 0x80) {
        at.* = p + 1;
        return b0;
    }
    if (p + 1 >= body.len) return error.CorruptPack;
    const b1 = body[p + 1];
    if (b1 < 0x80) {
        if (b1 == 0) return error.CorruptPack;
        at.* = p + 2;
        return @as(usize, b0 & 0x7f) | (@as(usize, b1) << 7);
    }
    if (p + 2 >= body.len) return error.CorruptPack;
    const b2 = body[p + 2];
    if (b2 == 0 or b2 >= 0x80) return error.CorruptPack;
    at.* = p + 3;
    return @as(usize, b0 & 0x7f) | (@as(usize, b1 & 0x7f) << 7) | (@as(usize, b2) << 14);
}
