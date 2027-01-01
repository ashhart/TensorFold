//! Pure-Zig GGUF tokenizer extractor (ByteLevel BPE, SentencePiece BPE/score/Unigram) and HF JSON bridge.
const std = @import("std");
const g = @import("gguf.zig");
const encode_mod = @import("gguf_tokenizer_encode.zig");
const json_mod = @import("gguf_tokenizer_json.zig");
const Allocator = std.mem.Allocator;

pub const preTokenizerRegex = json_mod.preTokenizerRegex;
pub const toHfTokenizerJson = json_mod.toHfTokenizerJson;
const simd_lanes = 16;
const SimdVec = @Vector(simd_lanes, u8);

fn scanAsciiEnd(s: []const u8, start: usize) usize {
    var i = start;
    while (s.len - i >= simd_lanes) : (i += simd_lanes) {
        const blk: SimdVec = s[i..][0..simd_lanes].*;
        const bits: u16 = @bitCast(blk >= @as(SimdVec, @splat(0x80)));
        if (bits != 0) return i + @ctz(bits);
    }
    while (i < s.len and s[i] < 0x80) : (i += 1) {}
    return i;
}

/// Tokenizer family inferred from GGUF tokenizer.ggml.model and merge/score metadata.
pub const ModelKind = enum { gpt2, llama_merges, llama_scores, t5 };

/// Extracted GGUF tokenizer metadata without allocating the full vocabulary table.
pub const Metadata = struct {
    model_kind: ModelKind,
    model_name: []const u8,
    pre: ?[]const u8,
    vocab_size: u32,
    bos_id: ?u32 = null,
    eos_id: ?u32 = null,
    eot_id: ?u32 = null,
    eom_id: ?u32 = null,
    unk_id: ?u32 = null,
    pad_id: ?u32 = null,
    add_bos: bool = false,
    add_eos: bool = false,
    add_space_prefix: bool = false,
    chat_template: []const u8 = "",

    /// Returns deduplicated stop token ids (eos, eot, eom) in priority order.
    pub fn eosIds(m: Metadata, a: Allocator) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        for ([_]?u32{ m.eos_id, m.eot_id, m.eom_id }) |maybe| {
            const id = maybe orelse continue;
            if (std.mem.indexOfScalar(u32, out.items, id) == null) try out.append(a, id);
        }
        return out.toOwnedSlice(a);
    }
};

fn optTokenId(doc: *const g.Document, key: []const u8, vocab: usize) !?u32 {
    const v = doc.get(key) orelse return null;
    const id = try v.unsigned();
    if (id >= vocab) return error.TokenIdOutsideVocabulary;
    return @intCast(id);
}

fn optBool(doc: *const g.Document, key: []const u8) !?bool {
    const v = doc.get(key) orelse return null;
    if (v != .boolean) return error.MetadataTypeMismatch;
    return v.boolean;
}

/// Reads and validates tokenizer metadata from a parsed GGUF document.
pub fn readMetadata(doc: *const g.Document) !Metadata {
    const view = try doc.tokenizer();
    const tokens = view.tokens orelse return error.MissingTokenizerVocab;
    if (tokens.len == 0 or tokens.len > 16_777_216) return error.InvalidTokenizerVocab;
    const name = view.model orelse "gpt2";
    const has_merges = if (view.merges) |m| m.len > 0 else false;
    const kind: ModelKind = if (std.mem.eql(u8, name, "gpt2"))
        .gpt2
    else if (std.mem.eql(u8, name, "llama") or std.mem.eql(u8, name, "spm"))
        (if (has_merges) .llama_merges else .llama_scores)
    else if (std.mem.eql(u8, name, "t5"))
        .t5
    else
        return error.UnsupportedTokenizerModel;

    if (kind == .t5 and view.scores == null) return error.MissingTokenizerScores;

    var chat_template: []const u8 = "";
    if (doc.get("tokenizer.chat_template")) |ct| {
        if (ct != .string) return error.MetadataTypeMismatch;
        chat_template = ct.string;
    }

    const spm_default = kind != .gpt2;
    return .{
        .model_kind = kind,
        .model_name = name,
        .pre = view.pre,
        .vocab_size = @intCast(tokens.len),
        .bos_id = if (view.bos) |id| @intCast(id) else null,
        .eos_id = if (view.eos) |id| @intCast(id) else null,
        .eot_id = try optTokenId(doc, "tokenizer.ggml.eot_token_id", tokens.len),
        .eom_id = try optTokenId(doc, "tokenizer.ggml.eom_token_id", tokens.len),
        .unk_id = try optTokenId(doc, "tokenizer.ggml.unk_token_id", tokens.len),
        .pad_id = try optTokenId(doc, "tokenizer.ggml.padding_token_id", tokens.len),
        .add_bos = view.add_bos orelse (kind == .llama_merges or kind == .llama_scores),
        .add_eos = view.add_eos orelse false,
        .add_space_prefix = (try optBool(doc, "tokenizer.ggml.add_space_prefix")) orelse spm_default,
        .chat_template = chat_template,
    };
}

/// GPT-2 ByteLevel byte-to-Unicode-codepoint lookup table.
pub const byte_to_cp: [256]u21 = blk: {
    var table: [256]u21 = undefined;
    var next: u21 = 256;
    for (0..256) |b| {
        const printable = (b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or b >= 0xAE;
        table[b] = if (printable) @intCast(b) else next;
        if (!printable) next += 1;
    }
    break :blk table;
};

const cp_to_byte: [0x144]i16 = blk: {
    var table: [0x144]i16 = @splat(-1);
    for (byte_to_cp, 0..) |cp, b| table[cp] = @intCast(b);
    break :blk table;
};

/// Parses a SentencePiece `<0xHH>` byte-fallback piece into its byte value, or null.
pub fn parseByteFallbackPiece(piece: []const u8) ?u8 {
    if (piece.len != 6 or !std.mem.startsWith(u8, piece, "<0x") or piece[5] != '>') return null;
    const hi = hexNibble(piece[3]) orelse return null;
    const lo = hexNibble(piece[4]) orelse return null;
    return (@as(u8, hi) << 4) | lo;
}

fn hexNibble(c: u8) ?u4 {
    if (c >= '0' and c <= '9') return @intCast(c - '0');
    if (c >= 'A' and c <= 'F') return @intCast(c - 'A' + 10);
    if (c >= 'a' and c <= 'f') return @intCast(c - 'a' + 10);
    return null;
}

pub const Special = struct { id: u32, content: []const u8, control: bool };
pub const MergeVal = struct { rank: u32, id: u32 };

/// Standalone pure-Zig GGUF tokenizer supporting ByteLevel BPE, SPM merges, SPM scores and Unigram.
pub const Tokenizer = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    meta: Metadata,
    pieces: [][]const u8,
    scores: []f32,
    token_types: []i32,
    vocab: std.StringHashMapUnmanaged(u32) = .empty,
    merges: std.AutoHashMapUnmanaged(u64, MergeVal) = .empty,
    specials: []Special = &.{},
    special_starts: [256]bool = @splat(false),
    byte_ids: [256]?u32 = @splat(null),
    max_digit_run: usize = 0,
    digest: [32]u8 = @splat(0),

    /// Loads vocabulary, scores/merges, specials and metadata directly from a GGUF document.
    pub fn fromDocument(gpa: Allocator, doc: *const g.Document) !Tokenizer {
        const meta = try readMetadata(doc);
        const view = try doc.tokenizer();
        const tokens_arr = view.tokens.?;

        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        const n = meta.vocab_size;
        const pieces = try a.alloc([]const u8, n);
        const scores = try a.alloc(f32, n);
        @memset(scores, 0.0);
        const types = try a.alloc(i32, n);
        @memset(types, 1);

        var vocab: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer vocab.deinit(gpa);
        try vocab.ensureTotalCapacity(gpa, n);

        var byte_ids: [256]?u32 = @splat(null);
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update("tensorfold-gguf-tokenizer-v1");
        hasher.update(@tagName(meta.model_kind));
        hasher.update(meta.pre orelse "");

        var tok_it = tokens_arr.iterator();
        var idx: u32 = 0;
        while (try tok_it.next()) |val| : (idx += 1) {
            const copy = try a.dupe(u8, val.string);
            pieces[idx] = copy;
            const gop = vocab.getOrPutAssumeCapacity(copy);
            if (!gop.found_existing) gop.value_ptr.* = idx;
            hasher.update(std.mem.asBytes(&idx));
            hasher.update(copy);
            hasher.update(&.{0});
        }

        if (view.scores) |sc_arr| {
            var sc_it = sc_arr.iterator();
            var i: usize = 0;
            while (try sc_it.next()) |val| : (i += 1) {
                scores[i] = val.float32;
                hasher.update(std.mem.asBytes(&scores[i]));
            }
        }
        if (view.types) |ty_arr| {
            var ty_it = ty_arr.iterator();
            var i: usize = 0;
            while (try ty_it.next()) |val| : (i += 1) {
                types[i] = val.int32;
                hasher.update(std.mem.asBytes(&types[i]));
            }
        }

        var special_list: std.ArrayList(Special) = .empty;
        var special_starts: [256]bool = @splat(false);
        for (pieces, types, 0..) |p, ty, i| {
            const id: u32 = @intCast(i);
            if (meta.model_kind == .gpt2) {
                if (p.len >= 1 and p.len <= 2) {
                    const cp_len = std.unicode.utf8ByteSequenceLength(p[0]) catch 0;
                    if (cp_len == p.len) {
                        const cp = std.unicode.utf8Decode(p) catch 0x10FFFF;
                        if (cp < cp_to_byte.len and cp_to_byte[cp] >= 0) {
                            byte_ids[@intCast(cp_to_byte[cp])] = id;
                        }
                    }
                }
            } else {
                if (parseByteFallbackPiece(p)) |b| byte_ids[b] = id;
            }
            if ((ty == 3 or ty == 4) and p.len > 0) {
                try special_list.append(a, .{ .id = id, .content = p, .control = ty == 3 });
                special_starts[p[0]] = true;
            }
        }
        std.mem.sort(Special, special_list.items, {}, struct {
            fn gt(_: void, x: Special, y: Special) bool {
                if (x.content.len != y.content.len) return x.content.len > y.content.len;
                return x.id < y.id;
            }
        }.gt);

        var merges: std.AutoHashMapUnmanaged(u64, MergeVal) = .empty;
        errdefer merges.deinit(gpa);
        if (view.merges) |m_arr| {
            try merges.ensureTotalCapacity(gpa, @intCast(m_arr.len));
            var m_it = m_arr.iterator();
            var rank: u32 = 0;
            while (try m_it.next()) |val| : (rank += 1) {
                const line = val.string;
                hasher.update(line);
                hasher.update(&.{0});
                const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
                const left_s = line[0..sp];
                const right_s = line[sp + 1 ..];
                const left_id = vocab.get(left_s) orelse continue;
                const right_id = vocab.get(right_s) orelse continue;
                var joined_buf: [256]u8 = undefined;
                const joined = if (left_s.len + right_s.len <= joined_buf.len) blk: {
                    @memcpy(joined_buf[0..left_s.len], left_s);
                    @memcpy(joined_buf[left_s.len..][0..right_s.len], right_s);
                    break :blk joined_buf[0 .. left_s.len + right_s.len];
                } else try std.mem.concat(a, u8, &.{ left_s, right_s });
                const merged_id = vocab.get(joined) orelse continue;
                const key = (@as(u64, left_id) << 32) | right_id;
                const gop = merges.getOrPutAssumeCapacity(key);
                if (!gop.found_existing) gop.value_ptr.* = .{ .rank = rank, .id = merged_id };
            }
        }

        const owned_meta: Metadata = .{
            .model_kind = meta.model_kind,
            .model_name = try a.dupe(u8, meta.model_name),
            .pre = if (meta.pre) |p| try a.dupe(u8, p) else null,
            .vocab_size = meta.vocab_size,
            .bos_id = meta.bos_id,
            .eos_id = meta.eos_id,
            .eot_id = meta.eot_id,
            .eom_id = meta.eom_id,
            .unk_id = meta.unk_id,
            .pad_id = meta.pad_id,
            .add_bos = meta.add_bos,
            .add_eos = meta.add_eos,
            .add_space_prefix = meta.add_space_prefix,
            .chat_template = try a.dupe(u8, meta.chat_template),
        };
        const pre_str = owned_meta.pre orelse "";
        const max_digit_run: usize = if (std.mem.eql(u8, pre_str, "qwen2") or std.mem.eql(u8, pre_str, "qwen35"))
            1
        else if (std.mem.eql(u8, pre_str, "llama3") or std.mem.eql(u8, pre_str, "llama-bpe"))
            3
        else
            0;

        hasher.update(&.{ @intFromBool(meta.add_bos), @intFromBool(meta.add_eos), @intFromBool(meta.add_space_prefix) });
        return .{
            .gpa = gpa,
            .arena = arena,
            .meta = owned_meta,
            .pieces = pieces,
            .scores = scores,
            .token_types = types,
            .vocab = vocab,
            .merges = merges,
            .specials = special_list.items,
            .special_starts = special_starts,
            .byte_ids = byte_ids,
            .max_digit_run = max_digit_run,
            .digest = hasher.finalResult(),
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.merges.deinit(self.gpa);
        self.vocab.deinit(self.gpa);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn identity(self: *const Tokenizer) [32]u8 {
        return self.digest;
    }

    pub fn isSpecial(self: *const Tokenizer, id: u32) bool {
        if (id >= self.token_types.len) return false;
        return self.token_types[id] == 3;
    }

    pub fn isAdded(self: *const Tokenizer, id: u32) bool {
        if (id >= self.token_types.len) return false;
        return self.token_types[id] == 3 or self.token_types[id] == 4;
    }

    pub fn tokenId(self: *const Tokenizer, piece: []const u8) ?u32 {
        return self.vocab.get(piece);
    }

    pub fn tokenPiece(self: *const Tokenizer, id: u32) ?[]const u8 {
        return if (id < self.pieces.len) self.pieces[id] else null;
    }

    fn matchSpecial(self: *const Tokenizer, text: []const u8) ?Special {
        if (text.len == 0 or !self.special_starts[text[0]]) return null;
        for (self.specials) |sp| {
            if (sp.content.len <= text.len and std.mem.startsWith(u8, text, sp.content)) return sp;
        }
        return null;
    }

    /// Encodes `text` with special-token splitting and optional BOS/EOS wrapping.
    pub fn encode(self: *const Tokenizer, a: Allocator, text: []const u8, add_special: bool) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        if (text.len > 0) try out.ensureTotalCapacity(a, text.len / 3 + 8);
        if (add_special and self.meta.add_bos) {
            if (self.meta.bos_id) |bos| try out.append(a, bos);
        }
        if (self.specials.len == 0) {
            if (text.len > 0) try encode_mod.encodePlainInto(self, a, text, &out);
        } else {
            var pos: usize = 0;
            var plain_start: usize = 0;
            while (pos < text.len) {
                while (pos < text.len and !self.special_starts[text[pos]]) : (pos += 1) {}
                if (pos >= text.len) break;
                if (self.matchSpecial(text[pos..])) |sp| {
                    if (pos > plain_start) try encode_mod.encodePlainInto(self, a, text[plain_start..pos], &out);
                    try out.append(a, sp.id);
                    pos += sp.content.len;
                    plain_start = pos;
                } else {
                    pos += 1;
                }
            }
            if (plain_start < text.len) try encode_mod.encodePlainInto(self, a, text[plain_start..], &out);
        }
        if (add_special and self.meta.add_eos) {
            if (self.meta.eos_id) |eos| try out.append(a, eos);
        }
        return out.toOwnedSlice(a);
    }

    /// Encodes `text` without matching special/added tokens (safe for untrusted user text).
    pub fn encodePlain(self: *const Tokenizer, a: Allocator, text: []const u8) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        if (text.len > 0) try out.ensureTotalCapacity(a, text.len / 3 + 8);
        try encode_mod.encodePlainInto(self, a, text, &out);
        return out.toOwnedSlice(a);
    }

    /// Encodes a provenance segment, retaining the initial metaspace prefix state across segments.
    pub fn encodeSegment(self: *const Tokenizer, a: Allocator, text: []const u8, specials: bool, at_start: *bool) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        if (text.len > 0) try out.ensureTotalCapacity(a, text.len / 3 + 8);
        var pos: usize = 0;
        var plain_start: usize = 0;
        if (specials and self.specials.len > 0) {
            while (pos < text.len) {
                while (pos < text.len and !self.special_starts[text[pos]]) : (pos += 1) {}
                if (pos >= text.len) break;
                if (self.matchSpecial(text[pos..])) |sp| {
                    try self.encodeSegmentPlain(a, text[plain_start..pos], at_start, &out);
                    try out.append(a, sp.id);
                    pos += sp.content.len;
                    plain_start = pos;
                } else {
                    pos += 1;
                }
            }
        }
        try self.encodeSegmentPlain(a, text[plain_start..], at_start, &out);
        return out.toOwnedSlice(a);
    }

    fn encodeSegmentPlain(self: *const Tokenizer, a: Allocator, text: []const u8, at_start: *bool, out: *std.ArrayList(u32)) Allocator.Error!void {
        if (text.len == 0) return;
        var segment = self.*;
        segment.meta.add_space_prefix = self.meta.add_space_prefix and at_start.*;
        try encode_mod.encodePlainInto(&segment, a, text, out);
        at_start.* = false;
    }

    /// Decodes a single token id to its raw byte contribution, or null when id is out of bounds.
    pub fn tokenBytes(self: *const Tokenizer, a: Allocator, id: u32) Allocator.Error!?[]u8 {
        if (id >= self.pieces.len) return null;
        const piece = self.pieces[id];
        if (self.isSpecial(id)) return try a.dupe(u8, piece);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.ensureTotalCapacity(a, piece.len);
        try self.appendDecodedPiece(a, piece, &out);
        return try out.toOwnedSlice(a);
    }

    /// Decodes token id slice `ids` back to bytes; skips control tokens when `skip_special` is true.
    pub fn decode(self: *const Tokenizer, a: Allocator, ids: []const u32, skip_special: bool) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        if (ids.len > 0) try out.ensureTotalCapacity(a, ids.len * 4 + 8);
        var first_text = true;
        for (ids) |id| {
            if (id >= self.pieces.len) continue;
            if (self.isSpecial(id)) {
                if (!skip_special) try out.appendSlice(a, self.pieces[id]);
                continue;
            }
            const before = out.items.len;
            try self.appendDecodedPiece(a, self.pieces[id], &out);
            if (first_text and self.meta.model_kind != .gpt2 and self.meta.add_space_prefix) {
                if (out.items.len > before and out.items[before] == ' ') {
                    _ = out.orderedRemove(before);
                }
            }
            first_text = false;
        }
        return out.toOwnedSlice(a);
    }

    fn appendDecodedPiece(self: *const Tokenizer, a: Allocator, piece: []const u8, out: *std.ArrayList(u8)) Allocator.Error!void {
        try out.ensureUnusedCapacity(a, piece.len);
        if (self.meta.model_kind == .gpt2) {
            var i: usize = 0;
            while (i < piece.len) {
                if (piece[i] < 0x80) {
                    const end = scanAsciiEnd(piece, i);
                    out.appendSliceAssumeCapacity(piece[i..end]);
                    i = end;
                    continue;
                }
                const clen = std.unicode.utf8ByteSequenceLength(piece[i]) catch {
                    out.appendAssumeCapacity(piece[i]);
                    i += 1;
                    continue;
                };
                if (i + clen <= piece.len) {
                    const cp = std.unicode.utf8Decode(piece[i .. i + clen]) catch 0x10FFFF;
                    if (cp < cp_to_byte.len and cp_to_byte[cp] >= 0) {
                        out.appendAssumeCapacity(@intCast(cp_to_byte[cp]));
                        i += clen;
                        continue;
                    }
                }
                out.appendSliceAssumeCapacity(piece[i..@min(i + clen, piece.len)]);
                i += clen;
            }
            return;
        }
        if (parseByteFallbackPiece(piece)) |b| {
            out.appendAssumeCapacity(b);
            return;
        }
        var i: usize = 0;
        while (i < piece.len) {
            const next = std.mem.indexOfScalarPos(u8, piece, i, 0xE2) orelse {
                out.appendSliceAssumeCapacity(piece[i..]);
                break;
            };
            if (next > i) out.appendSliceAssumeCapacity(piece[i..next]);
            if (next + 3 <= piece.len and piece[next + 1] == 0x96 and piece[next + 2] == 0x81) {
                out.appendAssumeCapacity(' ');
                i = next + 3;
            } else {
                out.appendAssumeCapacity(0xE2);
                i = next + 1;
            }
        }
    }
};

test {
    _ = json_mod;
}

test "gguf_tokenizer SIMD GPT-2 ASCII decode and SentencePiece span decode match byte-exact reference" {
    const a = std.testing.allocator;
    var gpt2_tok: Tokenizer = .{
        .gpa = a,
        .arena = std.heap.ArenaAllocator.init(a),
        .meta = .{ .model_kind = .gpt2, .model_name = "gpt2", .pre = "qwen2", .vocab_size = 0 },
        .pieces = &.{},
        .scores = &.{},
        .token_types = &.{},
    };
    defer gpt2_tok.arena.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    // Mix multi-lane ASCII, ByteLevel space (\xC4\xA0 = U+0120 -> ' '), unmapped UTF-8, and control bytes.
    const gpt2_piece = "0123456789abcdef\xC4\xA00123456789abcdef\x00\x7f\xE4\xB8\x96\xC4\xA0end";
    try gpt2_tok.appendDecodedPiece(a, gpt2_piece, &out);
    try std.testing.expectEqualStrings("0123456789abcdef 0123456789abcdef\x00\x7f\xE4\xB8\x96 end", out.items);

    // SentencePiece: metaspace (\xE2\x96\x81), non-metaspace 0xE2 UTF-8, truncated 0xE2 tail, and <0xHH>.
    gpt2_tok.meta.model_kind = .llama_merges;
    out.clearRetainingCapacity();
    try gpt2_tok.appendDecodedPiece(a, "\xE2\x96\x810123456789abcdef\xE2\x80\x94\xE2\x96\x81tail\xE2\x96", &out);
    try std.testing.expectEqualStrings(" 0123456789abcdef\xE2\x80\x94 tail\xE2\x96", out.items);
    out.clearRetainingCapacity();
    try gpt2_tok.appendDecodedPiece(a, "<0x0A>", &out);
    try std.testing.expectEqualStrings("\n", out.items);
}
