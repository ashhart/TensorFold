//! Builds synthetic SentencePiece ModelProto messages for tests and fixtures: pieces, trainer and normalizer.
const std = @import("std");
const Allocator = std.mem.Allocator;

const Builder = struct {
    bytes: std.ArrayList(u8) = .empty,

    fn varint(a: Allocator, out: *std.ArrayList(u8), value: u64) !void {
        var rest = value;
        while (true) {
            const byte: u8 = @truncate(rest & 0x7f);
            rest >>= 7;
            if (rest == 0) {
                try out.append(a, byte);
                return;
            }
            try out.append(a, byte | 0x80);
        }
    }

    fn tag(self: *Builder, a: Allocator, field: u32, wire: u3) !void {
        try varint(a, &self.bytes, @as(u64, field) << 3 | wire);
    }

    fn intField(self: *Builder, a: Allocator, field: u32, value: u64) !void {
        try self.tag(a, field, 0);
        try varint(a, &self.bytes, value);
    }

    fn bytesField(self: *Builder, a: Allocator, field: u32, value: []const u8) !void {
        try self.tag(a, field, 2);
        try varint(a, &self.bytes, value.len);
        try self.bytes.appendSlice(a, value);
    }

    fn floatField(self: *Builder, a: Allocator, field: u32, value: f32) !void {
        try self.tag(a, field, 5);
        var buf: [4]u8 = undefined;
        std.mem.writeInt(u32, &buf, @bitCast(value), .little);
        try self.bytes.appendSlice(a, &buf);
    }
};

pub const Piece = struct { text: []const u8, score: f32 = 0, kind: u8 = 1 };

pub const Trainer = struct {
    model_type: u8 = 1,
    byte_fallback: bool = false,
    unk_id: i32 = 0,
    bos_id: i32 = 1,
    eos_id: i32 = 2,
    pad_id: i32 = -1,
};

pub const Normalizer = struct {
    name: []const u8 = "nmt_nfkc",
    charsmap: []const u8 = "",
    add_dummy_prefix: bool = true,
    remove_extra_whitespaces: bool = true,
    escape_whitespaces: bool = true,
};

fn signed(value: i32) u64 {
    return @bitCast(@as(i64, value));
}

fn buildPiece(a: Allocator, p: Piece) ![]u8 {
    var b = Builder{};
    try b.bytesField(a, 1, p.text);
    try b.floatField(a, 2, p.score);
    try b.intField(a, 3, p.kind);
    return b.bytes.toOwnedSlice(a);
}

fn buildTrainer(a: Allocator, t: Trainer) ![]u8 {
    var b = Builder{};
    try b.intField(a, 3, t.model_type);
    try b.intField(a, 35, @intFromBool(t.byte_fallback));
    try b.intField(a, 40, signed(t.unk_id));
    try b.intField(a, 41, signed(t.bos_id));
    try b.intField(a, 42, signed(t.eos_id));
    try b.intField(a, 43, signed(t.pad_id));
    try b.bytesField(a, 45, "<unk>");
    try b.bytesField(a, 46, "<s>");
    try b.bytesField(a, 47, "</s>");
    try b.bytesField(a, 48, "<pad>");
    return b.bytes.toOwnedSlice(a);
}

fn buildNormalizer(a: Allocator, n: Normalizer) ![]u8 {
    var b = Builder{};
    try b.bytesField(a, 1, n.name);
    try b.bytesField(a, 2, n.charsmap);
    try b.intField(a, 3, @intFromBool(n.add_dummy_prefix));
    try b.intField(a, 4, @intFromBool(n.remove_extra_whitespaces));
    try b.intField(a, 5, @intFromBool(n.escape_whitespaces));
    return b.bytes.toOwnedSlice(a);
}

/// A complete ModelProto: every repeated piece, then the trainer and normalizer specs.
pub fn buildModel(a: Allocator, pieces: []const Piece, trainer: Trainer, normalizer: Normalizer) ![]u8 {
    var b = Builder{};
    for (pieces) |p| {
        const encoded = try buildPiece(a, p);
        defer a.free(encoded);
        try b.bytesField(a, 1, encoded);
    }
    const trainer_bytes = try buildTrainer(a, trainer);
    defer a.free(trainer_bytes);
    try b.bytesField(a, 2, trainer_bytes);
    const normalizer_bytes = try buildNormalizer(a, normalizer);
    defer a.free(normalizer_bytes);
    try b.bytesField(a, 3, normalizer_bytes);
    return b.bytes.toOwnedSlice(a);
}
