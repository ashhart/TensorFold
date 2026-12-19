//! Pure-Zig SentencePiece Unigram tokenizer for MusicCoCa's spm.model (16k vocab + byte fallback).
const std = @import("std");

pub const PieceType = enum(u32) {
    normal = 1,
    unknown = 2,
    control = 3,
    user_defined = 4,
    unused = 5,
    byte = 6,
};

pub const Piece = struct {
    text: []const u8,
    score: f32,
    kind: PieceType,
};

pub const Tokenizer = struct {
    gpa: std.mem.Allocator,
    raw: []u8,
    pieces: []Piece,
    map: std.StringHashMapUnmanaged(u32),
    byte_ids: [256]u32,
    max_piece_len: usize,
    unk_id: u32 = 0,
    bos_id: u32 = 1,

    fn readVarint(buf: []const u8, pos: *usize) !u64 {
        var val: u64 = 0;
        var shift: u6 = 0;
        while (pos.* < buf.len) {
            const b = buf[pos.*];
            pos.* += 1;
            val |= @as(u64, b & 0x7f) << shift;
            if ((b & 0x80) == 0) return val;
            if (shift >= 57) return error.BadProtobuf;
            shift += 7;
        }
        return error.BadProtobuf;
    }

    fn parseByteToken(txt: []const u8) ?u8 {
        if (txt.len != 6 or !std.mem.startsWith(u8, txt, "<0x") or txt[5] != '>') return null;
        return std.fmt.parseInt(u8, txt[3..5], 16) catch null;
    }

    /// Load a SentencePiece ModelProto (.model) from bytes; takes ownership of a copy of `bytes`.
    pub fn initFromBytes(gpa: std.mem.Allocator, bytes: []const u8) !Tokenizer {
        const raw = try gpa.dupe(u8, bytes);
        errdefer gpa.free(raw);
        var list: std.ArrayList(Piece) = .empty;
        errdefer list.deinit(gpa);
        var map: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer map.deinit(gpa);
        var byte_ids: [256]u32 = @splat(0);
        var max_len: usize = 0;
        var unk_id: u32 = 0;
        var bos_id: u32 = 1;

        var i: usize = 0;
        while (i < raw.len) {
            const tag = try readVarint(raw, &i);
            const fn_id = tag >> 3;
            const wt = tag & 7;
            switch (wt) {
                0 => _ = try readVarint(raw, &i),
                1 => {
                    if (i + 8 > raw.len) return error.BadProtobuf;
                    i += 8;
                },
                5 => {
                    if (i + 4 > raw.len) return error.BadProtobuf;
                    i += 4;
                },
                2 => {
                    const ln: usize = @intCast(try readVarint(raw, &i));
                    if (i + ln > raw.len) return error.BadProtobuf;
                    const sub = raw[i..][0..ln];
                    i += ln;
                    if (fn_id == 1) {
                        var j: usize = 0;
                        var txt: []const u8 = "";
                        var score: f32 = 0;
                        var kind: PieceType = .normal;
                        while (j < sub.len) {
                            const t2 = try readVarint(sub, &j);
                            const f2 = t2 >> 3;
                            const w2 = t2 & 7;
                            switch (w2) {
                                0 => {
                                    const v = try readVarint(sub, &j);
                                    if (f2 == 3 and v >= 1 and v <= 6) kind = @fromBackingInt(@intCast(@as(u32, @intCast(v))));
                                },
                                2 => {
                                    const l2: usize = @intCast(try readVarint(sub, &j));
                                    if (j + l2 > sub.len) return error.BadProtobuf;
                                    if (f2 == 1) txt = sub[j..][0..l2];
                                    j += l2;
                                },
                                5 => {
                                    if (j + 4 > sub.len) return error.BadProtobuf;
                                    if (f2 == 2) score = @bitCast(std.mem.readInt(u32, sub[j..][0..4], .little));
                                    j += 4;
                                },
                                1 => {
                                    if (j + 8 > sub.len) return error.BadProtobuf;
                                    j += 8;
                                },
                                else => return error.BadProtobuf,
                            }
                        }
                        const id: u32 = @intCast(list.items.len);
                        try list.append(gpa, .{ .text = txt, .score = score, .kind = kind });
                        if (kind == .unknown) unk_id = id;
                        if (std.mem.eql(u8, txt, "<s>")) bos_id = id;
                        if (kind == .byte) {
                            if (parseByteToken(txt)) |bv| byte_ids[bv] = id;
                        } else if (kind == .normal or kind == .user_defined) {
                            try map.put(gpa, txt, id);
                            if (txt.len > max_len) max_len = txt.len;
                        }
                    }
                },
                else => return error.BadProtobuf,
            }
        }
        return .{
            .gpa = gpa,
            .raw = raw,
            .pieces = try list.toOwnedSlice(gpa),
            .map = map,
            .byte_ids = byte_ids,
            .max_piece_len = max_len,
            .unk_id = unk_id,
            .bos_id = bos_id,
        };
    }

    pub fn loadFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Tokenizer {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 * 1024 * 1024));
        defer gpa.free(bytes);
        return initFromBytes(gpa, bytes);
    }

    pub fn deinit(self: *Tokenizer) void {
        self.map.deinit(self.gpa);
        self.gpa.free(self.pieces);
        self.gpa.free(self.raw);
    }

    /// Lowercase text, normalize whitespace to metaspace (U+2581), and run exact Viterbi Unigram encoding.
    pub fn encode(self: *const Tokenizer, gpa: std.mem.Allocator, text: []const u8) ![]u32 {
        var norm: std.ArrayList(u8) = .empty;
        defer norm.deinit(gpa);
        var prev_space = true;
        for (text) |ch| {
            if (ch == ' ' or ch == '\t' or ch == '\n' or ch == '\r') {
                prev_space = true;
            } else {
                if (prev_space) try norm.appendSlice(gpa, "\xe2\x96\x81");
                prev_space = false;
                try norm.append(gpa, std.ascii.toLower(ch));
            }
        }
        const s = norm.items;
        if (s.len == 0) return try gpa.alloc(u32, 0);

        const n = s.len;
        const best_score = try gpa.alloc(f64, n + 1);
        defer gpa.free(best_score);
        const best_prev = try gpa.alloc(usize, n + 1);
        defer gpa.free(best_prev);
        const best_id = try gpa.alloc(u32, n + 1);
        defer gpa.free(best_id);
        @memset(best_score, -std.math.inf(f64));
        best_score[0] = 0.0;

        for (0..n) |pos| {
            if (best_score[pos] == -std.math.inf(f64)) continue;
            const limit = @min(n, pos + self.max_piece_len);
            var matched = false;
            var end = pos + 1;
            while (end <= limit) : (end += 1) {
                if (self.map.get(s[pos..end])) |id| {
                    const cand = best_score[pos] + @as(f64, self.pieces[id].score);
                    if (cand > best_score[end]) {
                        best_score[end] = cand;
                        best_prev[end] = pos;
                        best_id[end] = id;
                    }
                    matched = true;
                }
            }
            // Byte fallback (or <unk>) if no vocab piece starts here.
            if (!matched or best_score[pos + 1] == -std.math.inf(f64)) {
                const bid = if (self.byte_ids[s[pos]] != 0) self.byte_ids[s[pos]] else self.unk_id;
                const cand = best_score[pos] - 100.0;
                if (cand > best_score[pos + 1]) {
                    best_score[pos + 1] = cand;
                    best_prev[pos + 1] = pos;
                    best_id[pos + 1] = bid;
                }
            }
        }

        var rev: std.ArrayList(u32) = .empty;
        defer rev.deinit(gpa);
        var cur = n;
        while (cur > 0) {
            try rev.append(gpa, best_id[cur]);
            cur = best_prev[cur];
        }
        std.mem.reverse(u32, rev.items);
        return try rev.toOwnedSlice(gpa);
    }
};

test "spm protobuf parser and Viterbi Unigram encoder" {
    const t = std.testing;
    // Build a minimal valid SentencePiece ModelProto with <unk>, <s>, and two pieces.
    var proto: std.ArrayList(u8) = .empty;
    defer proto.deinit(t.allocator);
    const addPiece = struct {
        fn f(a: std.mem.Allocator, out: *std.ArrayList(u8), txt: []const u8, score: f32, kind: u8) !void {
            var sub: std.ArrayList(u8) = .empty;
            defer sub.deinit(a);
            try sub.append(a, 0x0a);
            try sub.append(a, @intCast(txt.len));
            try sub.appendSlice(a, txt);
            try sub.append(a, 0x15);
            try sub.appendSlice(a, std.mem.asBytes(&score));
            try sub.append(a, 0x18);
            try sub.append(a, kind);
            try out.append(a, 0x0a);
            try out.append(a, @intCast(sub.items.len));
            try out.appendSlice(a, sub.items);
        }
    }.f;
    try addPiece(t.allocator, &proto, "<unk>", 0.0, 2);
    try addPiece(t.allocator, &proto, "<s>", 0.0, 3);
    try addPiece(t.allocator, &proto, "\xe2\x96\x81disco", -2.0, 1);
    try addPiece(t.allocator, &proto, "\xe2\x96\x81funk", -2.5, 1);
    var tok = try Tokenizer.initFromBytes(t.allocator, proto.items);
    defer tok.deinit();
    const ids = try tok.encode(t.allocator, "Disco Funk");
    defer t.allocator.free(ids);
    try t.expectEqualSlices(u32, &.{ 2, 3 }, ids);
}
