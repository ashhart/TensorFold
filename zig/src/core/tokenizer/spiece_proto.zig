//! A minimal pure-Zig reader for SentencePiece's ModelProto wire format: pieces, trainer spec and normalizer spec.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{ TruncatedProtobuf, BadProtobufTag, BadWireType, BadVarint, LengthOverflow, InvalidUtf8, BadPieceType, NoPieces };

/// ModelProto.SentencePiece.Type, the enum a piece's field 3 carries.
pub const Kind = enum(u8) { normal = 1, unknown = 2, control = 3, user_defined = 4, unused = 5, byte = 6 };

pub const Piece = struct { piece: []const u8 = "", score: f32 = 0, kind: Kind = .normal };

pub const Trainer = struct {
    model_type: u8 = 1, // UNIGRAM
    byte_fallback: bool = false,
    unk_id: i32 = 0,
    bos_id: i32 = 1,
    eos_id: i32 = 2,
    pad_id: i32 = -1,
    unk_piece: []const u8 = "<unk>",
    bos_piece: []const u8 = "<s>",
    eos_piece: []const u8 = "</s>",
    pad_piece: []const u8 = "<pad>",
};

pub const Normalizer = struct {
    name: []const u8 = "",
    charsmap: []const u8 = "",
    add_dummy_prefix: bool = true,
    remove_extra_whitespaces: bool = true,
    escape_whitespaces: bool = true,
};

pub const Model = struct {
    pieces: []const Piece = &.{},
    trainer: Trainer = .{},
    normalizer: Normalizer = .{},

    pub fn deinit(m: *const Model, a: Allocator) void {
        a.free(m.pieces);
    }
};

const Tag = struct { field: u32, wire: u3 };

const simd_lanes = 16;
const SimdVec = @Vector(simd_lanes, u8);

fn isAscii(s: []const u8) bool {
    var i: usize = 0;
    while (s.len - i >= simd_lanes) : (i += simd_lanes) {
        const blk: SimdVec = s[i..][0..simd_lanes].*;
        if ((@reduce(.Or, blk) & 0x80) != 0) return false;
    }
    var tail: u8 = 0;
    for (s[i..]) |b| tail |= b;
    return (tail & 0x80) == 0;
}

const Reader = struct {
    b: []const u8,
    i: usize = 0,

    fn remaining(r: *const Reader) usize {
        return r.b.len - r.i;
    }

    fn varint(r: *Reader) Error!u64 {
        if (r.i >= r.b.len) return error.TruncatedProtobuf;
        const first = r.b[r.i];
        r.i += 1;
        if (first < 0x80) return first;
        var value: u64 = first & 0x7f;
        var shift: u6 = 7;
        while (true) {
            if (r.i >= r.b.len) return error.TruncatedProtobuf;
            const byte = r.b[r.i];
            r.i += 1;
            if (shift == 63 and byte > 1) return error.BadVarint;
            value |= @as(u64, byte & 0x7f) << shift;
            if (byte & 0x80 == 0) return value;
            if (shift > 56) return error.BadVarint;
            shift += 7;
        }
    }

    fn tag(r: *Reader) Error!Tag {
        const value = try r.varint();
        const raw = value >> 3;
        if (raw == 0 or raw > 0x1fffffff) return error.BadProtobufTag;
        const field: u32 = @intCast(raw);
        const wire: u3 = @intCast(value & 7);
        if (wire > 5) return error.BadWireType;
        return .{ .field = field, .wire = wire };
    }

    fn bytes(r: *Reader) Error![]const u8 {
        const n = try r.varint();
        if (n > r.remaining()) return error.LengthOverflow;
        const at: usize = @intCast(n);
        const out = r.b[r.i..][0..at];
        r.i += at;
        return out;
    }

    fn skip(r: *Reader, wire: u3) Error!void {
        switch (wire) {
            0 => _ = try r.varint(),
            1 => try r.take(8),
            2 => _ = try r.bytes(),
            5 => try r.take(4),
            else => return error.BadWireType,
        }
    }

    fn take(r: *Reader, n: usize) Error!void {
        if (r.remaining() < n) return error.TruncatedProtobuf;
        r.i += n;
    }

    fn float(r: *Reader) Error!f32 {
        if (r.remaining() < 4) return error.TruncatedProtobuf;
        const bits = std.mem.readInt(u32, r.b[r.i..][0..4], .little);
        r.i += 4;
        return @bitCast(bits);
    }

    fn int32(r: *Reader) Error!i32 {
        const wide: i64 = @bitCast(try r.varint());
        if (wide < std.math.minInt(i32) or wide > std.math.maxInt(i32)) return error.BadVarint;
        return @intCast(wide);
    }

    fn boolean(r: *Reader) Error!bool {
        return (try r.varint()) != 0;
    }

    fn text(r: *Reader) Error![]const u8 {
        const s = try r.bytes();
        if (!isAscii(s) and !std.unicode.utf8ValidateSlice(s)) return error.InvalidUtf8;
        return s;
    }
};

/// Parses a whole ModelProto; every returned slice points into `bytes`, which the caller keeps alive.
pub fn parse(a: Allocator, bytes: []const u8) (Error || Allocator.Error)!Model {
    var pieces: std.ArrayList(Piece) = .empty;
    errdefer pieces.deinit(a);
    if (bytes.len >= 64) try pieces.ensureTotalCapacity(a, @min(bytes.len / 20 + 16, 262144));
    var model = Model{};
    var r = Reader{ .b = bytes };
    while (r.i < bytes.len) {
        const tag = try r.tag();
        switch (tag.field) {
            1 => {
                if (tag.wire != 2) return error.BadWireType;
                try pieces.append(a, try parsePiece(try r.bytes()));
            },
            2 => {
                if (tag.wire != 2) return error.BadWireType;
                try mergeTrainer(&model.trainer, try r.bytes());
            },
            3 => {
                if (tag.wire != 2) return error.BadWireType;
                try mergeNormalizer(&model.normalizer, try r.bytes());
            },
            else => try r.skip(tag.wire),
        }
    }
    if (pieces.items.len == 0) return error.NoPieces;
    model.pieces = try pieces.toOwnedSlice(a);
    return model;
}

fn parsePiece(bytes: []const u8) Error!Piece {
    var piece = Piece{};
    var r = Reader{ .b = bytes };
    while (r.i < bytes.len) {
        const tag = try r.tag();
        switch (tag.field) {
            1 => {
                if (tag.wire != 2) return error.BadWireType;
                piece.piece = try r.text();
            },
            2 => {
                if (tag.wire != 5) return error.BadWireType;
                piece.score = try r.float();
            },
            3 => {
                if (tag.wire != 0) return error.BadWireType;
                const value = try r.varint();
                const byte = std.math.cast(u8, value) orelse return error.BadPieceType;
                piece.kind = std.enums.fromInt(Kind, byte) orelse return error.BadPieceType;
            },
            else => try r.skip(tag.wire),
        }
    }
    return piece;
}

fn mergeTrainer(t: *Trainer, bytes: []const u8) Error!void {
    var r = Reader{ .b = bytes };
    while (r.i < bytes.len) {
        const tag = try r.tag();
        switch (tag.field) {
            3 => {
                if (tag.wire != 0) return error.BadWireType;
                t.model_type = std.math.cast(u8, try r.varint()) orelse return error.BadVarint;
            },
            35 => {
                if (tag.wire != 0) return error.BadWireType;
                t.byte_fallback = try r.boolean();
            },
            40, 41, 42, 43 => {
                if (tag.wire != 0) return error.BadWireType;
                const value = try r.int32();
                switch (tag.field) {
                    40 => t.unk_id = value,
                    41 => t.bos_id = value,
                    42 => t.eos_id = value,
                    else => t.pad_id = value,
                }
            },
            45, 46, 47, 48 => {
                if (tag.wire != 2) return error.BadWireType;
                const value = try r.text();
                switch (tag.field) {
                    45 => t.unk_piece = value,
                    46 => t.bos_piece = value,
                    47 => t.eos_piece = value,
                    else => t.pad_piece = value,
                }
            },
            else => try r.skip(tag.wire),
        }
    }
}

fn mergeNormalizer(n: *Normalizer, bytes: []const u8) Error!void {
    var r = Reader{ .b = bytes };
    while (r.i < bytes.len) {
        const tag = try r.tag();
        switch (tag.field) {
            1 => {
                if (tag.wire != 2) return error.BadWireType;
                n.name = try r.text();
            },
            2 => {
                if (tag.wire != 2) return error.BadWireType;
                n.charsmap = try r.bytes();
            },
            3, 4, 5 => {
                if (tag.wire != 0) return error.BadWireType;
                const value = try r.boolean();
                switch (tag.field) {
                    3 => n.add_dummy_prefix = value,
                    4 => n.remove_extra_whitespaces = value,
                    else => n.escape_whitespaces = value,
                }
            },
            else => try r.skip(tag.wire),
        }
    }
}
