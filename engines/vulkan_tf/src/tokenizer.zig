// Native Zig ByteLevel and Metaspace BPE tokenizer for HuggingFace tokenizer.json.
pub const std = @import("std");
pub const os = @import("os.zig");
pub const gguf = @import("gguf.zig");
const added = @import("tokenizer_added.zig");

pub const SpecialToken = struct {
    content: []const u8,
    id: u32,
};

pub const ChatStyle = enum { qwen, llama3, mistral, mistral5, gemma, gemma4, deepseek, glm, lfm2, inkling2 };

pub fn packPair(left_id: u32, right_id: u32) u64 {
    return (@as(u64, left_id) << 32) | @as(u64, right_id);
}

pub fn isExplicitInkling2Special(piece: []const u8) bool {
    return std.mem.eql(u8, piece, "<|message_system|>") or
        std.mem.eql(u8, piece, "<|message_user|>") or
        std.mem.eql(u8, piece, "<|message_model|>") or
        std.mem.eql(u8, piece, "<|message_tool|>") or
        std.mem.eql(u8, piece, "<|content_text|>") or
        std.mem.eql(u8, piece, "<|content_thinking|>") or
        std.mem.eql(u8, piece, "<|content_xml|>") or
        std.mem.eql(u8, piece, "<|content_invoke_tool_json|>") or
        std.mem.eql(u8, piece, "<|content_invoke_tool_text|>") or
        std.mem.eql(u8, piece, "<|content_tool_error|>") or
        std.mem.eql(u8, piece, "<|content_image|>") or
        std.mem.eql(u8, piece, "<|end_message|>") or
        std.mem.eql(u8, piece, "<|content_model_end_sampling|>");
}

pub const Tokenizer = struct {
    a: std.mem.Allocator,
    vocab_size: usize,
    max_digit_run: u8 = 1,
    is_metaspace: bool = false,
    add_prefix_space: bool = true,
    chat_style: ChatStyle = .qwen,
    has_think_token: bool = false,
    bos_id: ?u32 = null,
    eos_id: ?u32 = null,
    id_to_bytes: [][]u8,
    scores: []f32 = &.{},
    piece_to_id: std.StringHashMapUnmanaged(u32) = .empty,
    merges: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    specials: std.ArrayList(SpecialToken) = .empty,
    added_index: added.AddedIndex = .{},
    byte_to_u8: [256][2]u8 = undefined,
    byte_to_len: [256]u8 = undefined,
    byte_token_id: [256]u32 = @splat(0),
    cp_to_byte: [512]u8 = @splat(0),
    cp_valid: [512]bool = @splat(false),

    pub const max_vocab_size: usize = 16 * 1024 * 1024;
    pub const loadTekkenJson = @import("tokenizer_tekken.zig").loadTekkenJson;

    pub fn load(a: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
        const path = try std.fs.path.join(a, &.{ model_dir, "tokenizer.json" });
        defer a.free(path);
        const raw = os.mapFile(a, path) catch |err| {
            const tpath = try std.fs.path.join(a, &.{ model_dir, "tekken.json" });
            defer a.free(tpath);
            const traw = os.mapFile(a, tpath) catch return err;
            defer os.unmapFile(traw);
            return loadTekkenJson(a, traw);
        };
        defer os.unmapFile(raw);
        return loadFromSlice(a, raw);
    }

    pub fn loadFromSlice(a: std.mem.Allocator, raw: []const u8) !Tokenizer {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidTokenizer;
        const root = parsed.value.object;
        const model = jsonObj(root.get("model")) orelse return error.InvalidTokenizer;
        const vocab_obj = jsonObj(model.get("vocab")) orelse return error.InvalidTokenizer;

        var max_id: usize = vocab_obj.count();
        for (vocab_obj.values()) |value| {
            const id = jsonUint(value, u32) orelse return error.InvalidTokenizer;
            const next = std.math.add(usize, id, 1) catch return error.InvalidTokenizer;
            if (next > max_vocab_size) return error.InvalidTokenizer;
            if (next > max_id) max_id = next;
        }
        if (root.get("added_tokens")) |at| {
            if (at == .array) {
                for (at.array.items) |item| {
                    const iobj = jsonObj(item) orelse return error.InvalidTokenizer;
                    const id = jsonUint(iobj.get("id"), u32) orelse return error.InvalidTokenizer;
                    const next = std.math.add(usize, id, 1) catch return error.InvalidTokenizer;
                    if (next > max_vocab_size) return error.InvalidTokenizer;
                    if (next > max_id) max_id = next;
                }
            }
        }
        if (max_id > max_vocab_size) return error.InvalidTokenizer;

        const is_metaspace = try usesMetaspace(a, root, vocab_obj);

        var tok = Tokenizer{
            .a = a,
            .vocab_size = max_id,
            .max_digit_run = if (std.mem.indexOf(u8, raw, "\\p{N}{1,3}") != null) 3 else 1,
            .is_metaspace = is_metaspace,
            .id_to_bytes = try a.alloc([]u8, max_id),
        };
        for (tok.id_to_bytes) |*slot| slot.* = &.{};
        errdefer tok.deinit();

        tok.initByteTables();
        const vocab_cap = std.math.cast(u32, vocab_obj.count()) orelse return error.InvalidTokenizer;
        try tok.piece_to_id.ensureTotalCapacity(a, vocab_cap);

        // Load vocab entries and precompute raw UTF-8 decoding table
        var vit = vocab_obj.iterator();
        while (vit.next()) |entry| {
            const piece = entry.key_ptr.*;
            const id: u32 = jsonUint(entry.value_ptr.*, u32) orelse return error.InvalidTokenizer;
            if (tok.piece_to_id.getPtr(piece)) |existing| {
                existing.* = id;
            } else {
                const piece_copy = try a.dupe(u8, piece);
                tok.piece_to_id.putNoClobber(a, piece_copy, id) catch |err| {
                    a.free(piece_copy);
                    return err;
                };
            }
            if (id < max_id) {
                const decoded = if (tok.is_metaspace)
                    try tok.decodeMetaspace(piece)
                else
                    try tok.decodeByteLevel(piece);
                if (tok.id_to_bytes[id].len > 0) a.free(tok.id_to_bytes[id]);
                tok.id_to_bytes[id] = decoded;
            }
        }

        // Map single bytes to vocab IDs for ByteLevel or SentencePiece byte fallback
        if (tok.is_metaspace) {
            for (0..256) |b| {
                var hx: [6]u8 = undefined;
                const tag = std.fmt.bufPrint(&hx, "<0x{X:0>2}>", .{b}) catch unreachable;
                if (tok.piece_to_id.get(tag)) |id| {
                    tok.byte_token_id[b] = id;
                } else {
                    const one = [1]u8{@intCast(b)};
                    if (tok.piece_to_id.get(&one)) |id| tok.byte_token_id[b] = id;
                }
            }
        } else {
            for (0..256) |b| {
                const s = tok.byte_to_u8[b][0..tok.byte_to_len[b]];
                if (tok.piece_to_id.get(s)) |id| {
                    tok.byte_token_id[b] = id;
                }
            }
        }

        // Load added special tokens and auto-detect chat template style
        if (root.get("added_tokens")) |at| {
            if (at == .array) {
                for (at.array.items) |item| {
                    const iobj = jsonObj(item) orelse return error.InvalidTokenizer;
                    const id: u32 = jsonUint(iobj.get("id"), u32) orelse return error.InvalidTokenizer;
                    const text = jsonStr(iobj.get("content")) orelse return error.InvalidTokenizer;
                    try tok.specials.ensureUnusedCapacity(a, 1);
                    const content = try a.dupe(u8, text);
                    tok.specials.appendAssumeCapacity(.{ .content = content, .id = id });
                    if (std.mem.eql(u8, content, "<|start_header_id|>")) tok.chat_style = .llama3;
                    if (std.mem.eql(u8, content, "<start_of_turn>")) tok.chat_style = .gemma;
                    if (std.mem.eql(u8, content, "<|turn>")) tok.chat_style = .gemma4;
                    if (std.mem.eql(u8, content, "[INST]")) tok.chat_style = .mistral;
                    if (std.mem.eql(u8, content, "<\xEF\xBD\x9CUser\xEF\xBD\x9C>")) tok.chat_style = .deepseek;
                    if (std.mem.eql(u8, content, "<|user|>")) tok.chat_style = .glm;
                    if (std.mem.eql(u8, content, "<|startoftext|>") and tok.chat_style == .qwen) tok.chat_style = .lfm2;
                    if (std.mem.eql(u8, content, "<|message_user|>")) tok.chat_style = .inkling2;
                    if (std.mem.eql(u8, content, "<think>") or std.mem.eql(u8, content, "<|content_thinking|>")) tok.has_think_token = true;
                    if (std.mem.eql(u8, content, "<|begin_of_text|>") or std.mem.eql(u8, content, "<s>") or std.mem.eql(u8, content, "<bos>") or std.mem.eql(u8, content, "<|startoftext|>") or std.mem.eql(u8, content, "<\xEF\xBD\x9Cbegin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>")) {
                        tok.bos_id = id;
                    }
                    if (id < max_id) {
                        const decoded = try a.dupe(u8, content);
                        if (tok.id_to_bytes[id].len > 0) a.free(tok.id_to_bytes[id]);
                        tok.id_to_bytes[id] = decoded;
                    }
                }
                try tok.indexSpecials();
            }
        }

        // Load BPE merge ranks
        if (model.get("merges")) |mv| {
            if (mv == .array) {
                const merges_arr = mv.array.items;
                const merges_cap = std.math.cast(u32, merges_arr.len) orelse return error.InvalidTokenizer;
                try tok.merges.ensureTotalCapacity(a, merges_cap);
                for (merges_arr, 0..) |item, rank| {
                    var left_s: []const u8 = undefined;
                    var right_s: []const u8 = undefined;
                    switch (item) {
                        .array => |pair| {
                            if (pair.items.len < 2) continue;
                            if (pair.items[0] != .string or pair.items[1] != .string) continue;
                            left_s = pair.items[0].string;
                            right_s = pair.items[1].string;
                        },
                        .string => |line| {
                            const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
                            left_s = line[0..sp];
                            right_s = line[sp + 1 ..];
                        },
                        else => continue,
                    }
                    const lid = tok.piece_to_id.get(left_s) orelse continue;
                    const rid = tok.piece_to_id.get(right_s) orelse continue;
                    const key = packPair(lid, rid);
                    if (!tok.merges.contains(key)) {
                        try tok.merges.put(a, key, @intCast(rank));
                    }
                }
            }
        }

        return tok;
    }

    pub fn loadAuto(a: std.mem.Allocator, path: []const u8) !Tokenizer {
        if (gguf.isGgufPath(path)) {
            var gf = try gguf.GgufFile.open(a, path);
            defer gf.close();
            return loadFromGguf(a, &gf);
        }
        return load(a, path);
    }

    pub const loadFromGguf = @import("tokenizer_gguf.zig").Methods.loadFromGguf;

    /// Orders added tokens longest first (stable, so equal lengths keep load order) and indexes them for encode.
    pub fn indexSpecials(self: *Tokenizer) !void {
        std.mem.sort(SpecialToken, self.specials.items, {}, struct {
            fn lessThan(_: void, lhs: SpecialToken, rhs: SpecialToken) bool {
                return lhs.content.len > rhs.content.len;
            }
        }.lessThan);
        self.added_index.deinit(self.a);
        self.added_index = .{};
        self.added_index = try added.AddedIndex.build(self.a, self.specials.items);
    }
    /// The id of a model.vocab piece, else of an added-token literal; piece_to_id stays the BPE vocabulary alone.
    pub fn tokenId(self: *const Tokenizer, piece: []const u8) ?u32 {
        return self.piece_to_id.get(piece) orelse self.added_index.by_content.get(piece);
    }

    pub fn deinit(self: *Tokenizer) void {
        var it = self.piece_to_id.keyIterator();
        while (it.next()) |k| self.a.free(k.*);
        self.piece_to_id.deinit(self.a);
        self.merges.deinit(self.a);
        for (self.specials.items) |s| self.a.free(s.content);
        self.added_index.deinit(self.a);
        self.specials.deinit(self.a);
        for (self.id_to_bytes) |b| if (b.len > 0) self.a.free(b);
        self.a.free(self.id_to_bytes);
        if (self.scores.len > 0) self.a.free(self.scores);
    }

    pub fn initByteTables(self: *Tokenizer) void {
        var direct: [256]bool = @splat(false);
        for (33..127) |b| direct[b] = true;
        for (161..173) |b| direct[b] = true;
        for (174..256) |b| direct[b] = true;

        var extra: u21 = 256;
        for (0..256) |b| {
            const cp: u21 = if (direct[b]) @intCast(b) else blk: {
                const c = extra;
                extra += 1;
                break :blk c;
            };
            self.cp_to_byte[cp] = @intCast(b);
            self.cp_valid[cp] = true;
            var tmp: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &tmp) catch unreachable;
            self.byte_to_len[b] = @intCast(n);
            self.byte_to_u8[b][0] = tmp[0];
            self.byte_to_u8[b][1] = if (n > 1) tmp[1] else 0;
        }
    }

    pub fn decodeByteLevel(self: *const Tokenizer, piece: []const u8) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.a);
        var i: usize = 0;
        while (i < piece.len) {
            const seq_len = std.unicode.utf8ByteSequenceLength(piece[i]) catch {
                try out.append(self.a, piece[i]);
                i += 1;
                continue;
            };
            if (i + seq_len > piece.len) {
                try out.append(self.a, piece[i]);
                i += 1;
                continue;
            }
            const cp = std.unicode.utf8Decode(piece[i .. i + seq_len]) catch {
                try out.append(self.a, piece[i]);
                i += 1;
                continue;
            };
            if (cp < 512 and self.cp_valid[cp]) {
                try out.append(self.a, self.cp_to_byte[cp]);
            } else {
                try out.appendSlice(self.a, piece[i .. i + seq_len]);
            }
            i += seq_len;
        }
        return out.toOwnedSlice(self.a);
    }

    pub fn decodeMetaspace(self: *const Tokenizer, piece: []const u8) ![]u8 {
        if (piece.len == 6 and std.mem.startsWith(u8, piece, "<0x") and piece[5] == '>') {
            if (std.fmt.parseInt(u8, piece[3..5], 16)) |bv| {
                const out = try self.a.alloc(u8, 1);
                out[0] = bv;
                return out;
            } else |_| {}
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.a);
        var i: usize = 0;
        while (i < piece.len) {
            if (i + 3 <= piece.len and piece[i] == 0xE2 and piece[i + 1] == 0x96 and piece[i + 2] == 0x81) {
                try out.append(self.a, ' ');
                i += 3;
            } else {
                try out.append(self.a, piece[i]);
                i += 1;
            }
        }
        return out.toOwnedSlice(self.a);
    }

    pub fn decodeToken(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= self.id_to_bytes.len) return "";
        return self.id_to_bytes[id];
    }

    pub fn decode(self: *const Tokenizer, a: std.mem.Allocator, ids: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (ids) |id| {
            try out.appendSlice(a, self.decodeToken(id));
        }
        return out.toOwnedSlice(a);
    }

    pub const turnEndToken = @import("tokenizer_chat.zig").Methods.turnEndToken;
    pub const formatChat = @import("tokenizer_chat.zig").Methods.formatChat;
    pub const formatChatPrompt = @import("tokenizer_chat.zig").Methods.formatChatPrompt;
    pub fn specialId(self: *const Tokenizer, name: []const u8) ?u32 {
        for (self.specials.items) |sp| {
            if (std.mem.eql(u8, sp.content, name)) return sp.id;
        }
        return null;
    }

    pub const ChatMessage = struct {
        role: []const u8,
        content: []const u8,
        tool_call_id: []const u8 = "",
    };

    pub const formatChatStyleMessages = @import("tokenizer_chat.zig").Methods.formatChatStyleMessages;
    pub const formatChatMessages = @import("tokenizer_chat.zig").Methods.formatChatMessages;
    pub const encode = @import("tokenizer_encode.zig").Methods.encode;
    pub const encodePlain = @import("tokenizer_encode.zig").Methods.encodePlain;
    pub const encodeMetaspaceBpe = @import("tokenizer_encode.zig").Methods.encodeMetaspaceBpe;
    pub const encodeChunkBpe = @import("tokenizer_encode.zig").Methods.encodeChunkBpe;
};

pub const isAsciiLetter = @import("tokenizer_pretoken.zig").isAsciiLetter;
pub const isLetterByte = @import("tokenizer_pretoken.zig").isLetterByte;
pub const isDigit = @import("tokenizer_pretoken.zig").isDigit;
pub const isWs = @import("tokenizer_pretoken.zig").isWs;
pub const isNewline = @import("tokenizer_pretoken.zig").isNewline;
pub const nextPreToken = @import("tokenizer_pretoken.zig").nextPreToken;
pub const testAppendInt = @import("tokenizer_test.zig").testAppendInt;
pub const testAppendGgufStr = @import("tokenizer_test.zig").testAppendGgufStr;
test {
    _ = @import("tokenizer_test.zig");
}

fn usesMetaspace(a: std.mem.Allocator, root: std.json.ObjectMap, vocab: std.json.ObjectMap) !bool {
    var pending: std.ArrayList(std.json.Value) = .empty;
    defer pending.deinit(a);
    var byte_level = false;
    inline for (.{ "pre_tokenizer", "decoder" }, .{ "pretokenizers", "decoders" }) |field, sequence| {
        if (root.get(field)) |component| try pending.append(a, component);
        while (pending.pop()) |value| {
            const obj = jsonObj(value) orelse continue;
            const kind = jsonStr(obj.get("type")) orelse continue;
            if (std.mem.eql(u8, kind, "Metaspace")) return true;
            if (std.mem.eql(u8, kind, "ByteLevel")) byte_level = true;
            if (!std.mem.eql(u8, kind, "Sequence")) continue;
            const children = obj.get(sequence) orelse continue;
            if (children == .array) try pending.appendSlice(a, children.array.items);
        }
    }
    if (byte_level) return false;

    // SentencePiece exports can omit both components and store the space marker only in the vocabulary.
    for (vocab.keys()) |piece| {
        if (std.mem.indexOf(u8, piece, "▁") != null) return true;
    }
    return false;
}

pub fn jsonObj(v: ?std.json.Value) ?std.json.ObjectMap {
    const x = v orelse return null;
    return if (x == .object) x.object else null;
}

pub fn jsonStr(v: ?std.json.Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

pub fn jsonUint(v: ?std.json.Value, comptime T: type) ?T {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| std.math.cast(T, i),
        else => null,
    };
}

test {
    _ = @import("tokenizer_test.zig");
}

test "sparse vocabulary IDs keep their decoding entries" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.loadFromSlice(a, "{\"model\":{\"vocab\":{\"a\":0,\"b\":7},\"merges\":[]}}");
    defer tok.deinit();
    try std.testing.expectEqual(@as(u32, 7), tok.piece_to_id.get("b").?);
    try std.testing.expectEqual(@as(usize, 8), tok.vocab_size);
    try std.testing.expectEqualStrings("a", tok.decodeToken(0));
    try std.testing.expectEqualStrings("b", tok.decodeToken(7));
    const text = try tok.decode(a, &.{ 0, 7 });
    defer a.free(text);
    try std.testing.expectEqualStrings("ab", text);
    const too_wide = "{\"model\":{\"vocab\":{\"a\":16777216},\"merges\":[]}}";
    try std.testing.expectError(error.InvalidTokenizer, Tokenizer.loadFromSlice(a, too_wide));
}

test "duplicate BPE merges keep earliest rank and decodeByteLevel preserves truncated UTF-8 tails" {
    const a = std.testing.allocator;
    const json =
        \\{"model":{"vocab":{"a":0,"b":1,"c":2,"ab":3,"bc":4},
        \\"merges":["a b","b c","a b"]}}
    ;
    var tok = try Tokenizer.loadFromSlice(a, json);
    defer tok.deinit();

    // Earliest rank (0) must win for "a b" so "abc" merges "ab"+"c" instead of "a"+"bc".
    try std.testing.expectEqual(@as(u32, 0), tok.merges.get(packPair(0, 1)).?);
    const ids = try tok.encode(a, "abc");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 3, 2 }, ids);

    // Truncated trailing UTF-8 sequence bytes must be preserved raw instead of dropped.
    const trunc = try tok.decodeByteLevel("a\xE2\x96");
    defer a.free(trunc);
    try std.testing.expectEqualSlices(u8, "a\xE2\x96", trunc);

    const valid = try tok.decodeByteLevel("\xC4\xA0ab");
    defer a.free(valid);
    try std.testing.expectEqualStrings(" ab", valid);
}

fn loadAddedOnlyTokens(a: std.mem.Allocator, raw: []const u8) !void {
    var tok = try Tokenizer.loadFromSlice(a, raw);
    defer tok.deinit();
    try std.testing.expectEqual(@as(u32, 5), tok.piece_to_id.count());
    try std.testing.expectEqual(@as(?u32, null), tok.piece_to_id.get("\xC4\xA0ab"));
    try std.testing.expectEqual(@as(?u32, 6), tok.tokenId(tok.turnEndToken()));
    try std.testing.expectEqual(@as(?u32, 5), tok.tokenId("\xC4\xA0ab"));
    try std.testing.expectEqual(@as(?u32, 3), tok.tokenId("ab"));
    try std.testing.expectEqual(@as(?u32, null), tok.tokenId("abc"));
    const cases = [_]struct { text: []const u8, want: []const u32 }{
        .{ .text = " ab", .want = &.{ 0, 3 } },
        .{ .text = " abc", .want = &.{ 0, 3, 4 } },
        .{ .text = "\xC4\xA0ab", .want = &.{5} },
        .{ .text = "ab<|im_end|> ab", .want = &.{ 3, 6, 0, 3 } },
    };
    for (cases) |c| {
        const ids = try tok.encode(a, c.text);
        defer a.free(ids);
        try std.testing.expectEqualSlices(u32, c.want, ids);
        const text = try tok.decode(a, ids);
        defer a.free(text);
        try std.testing.expectEqualStrings(c.text, text);
    }
}

test "added tokens outside model.vocab resolve by tokenId and never enter the BPE vocabulary" {
    // The added "Ġab" is the ByteLevel spelling of " ab", so as a vocab entry it would replace the ids of " ab".
    const raw = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"\xC4\xA0\":0,\"a\":1,\"b\":2,\"ab\":3,\"c\":4}," ++
        "\"merges\":[\"a b\",\"\xC4\xA0 ab\"]},\"pre_tokenizer\":{\"type\":\"ByteLevel\"}," ++
        "\"added_tokens\":[{\"id\":5,\"content\":\"\xC4\xA0ab\",\"special\":true}," ++
        "{\"id\":6,\"content\":\"<|im_end|>\",\"special\":true}]}";
    try loadAddedOnlyTokens(std.testing.allocator, raw);
    try std.testing.checkAllAllocationFailures(std.testing.allocator, loadAddedOnlyTokens, .{raw});
}
